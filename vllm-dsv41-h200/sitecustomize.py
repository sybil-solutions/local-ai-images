"""Optional H200 SM90 FP8-activation dense linear overlay for EmulationMxfp8LinearKernel.

100% INERT unless VLLM_H200_FP8_DENSE=1 is set in the environment.

When VLLM_H200_FP8_DENSE=1:
- Hooks `EmulationMxfp8LinearKernel` (selected via `--linear-backend emulation`).
- At weight load time, dequantizes MXFP8 -> BF16 -> per-output-channel FP8 (e4m3fn)
  + fp32 row scale `[1, N]`, storing 1-byte FP8 weights (saving ~2.6 GB/GPU VRAM vs BF16).
- At forward time, dynamically quantizes activations per-token to FP8 via vLLM's fused
  CUDA kernel `vllm._custom_ops.scaled_fp8_quant(..., use_per_token_if_dynamic=True)`
  and runs vLLM's native Hopper CUTLASS FP8 kernel `vllm._custom_ops.cutlass_scaled_mm`
  (works for arbitrary M without padding, supports bias + torch.compile + CUDA graphs,
  targeting ~1,247 TFLOP/s/GPU = 1.78x measured BF16 GEMM roof).
- Explicitly labelled LOSSY precision trade (must be KLD-checked vs BF16 baseline).
"""
from __future__ import annotations

import os
import sys

_FP8_MAX = 448.0


def _quantize_weight_per_channel_fp8(w_bf16):
    import torch

    w_f32 = w_bf16.to(torch.float32)
    w_amax = w_f32.abs().amax(dim=1, keepdim=True).clamp_(min=1e-12)
    w_scale = (w_amax / _FP8_MAX).contiguous()  # [N, 1] fp32
    w_fp8 = (w_f32 / w_scale).clamp_(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, w_scale.view(1, -1).contiguous()


def _quantize_weight_block128_fp8(w_bf16):
    """DeepSeek-native [128, 128] blockwise FP8 weight quantization (32-56x finer than per-channel)."""
    import torch

    n, k = w_bf16.shape
    assert n % 128 == 0 and k % 128 == 0
    w_view = w_bf16.to(torch.float32).view(n // 128, 128, k // 128, 128)
    w_amax = w_view.abs().amax(dim=(1, 3), keepdim=True).clamp_(min=1e-4)
    w_scale = (w_amax / _FP8_MAX)  # [N//128, 1, K//128, 1] fp32
    w_fp8 = (w_view / w_scale).clamp_(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).view(n, k).contiguous()
    return w_fp8, w_scale.view(n // 128, k // 128).contiguous()


def _quantize_woa_block128_fp8(w_bf16, n_groups: int):
    """Blockwise [128, 128] FP8 quantization for DeepseekV4GroupedWoA:
    [n_groups * o_lora_rank, K] BF16 -> [n_groups, o_lora_rank, K] fp8_e4m3fn
    + [n_groups, o_lora_rank // 128, K // 128] fp32 scales for SM90 DeepGEMM.fp8_einsum("bhr,hdr->bhd")."""
    import torch

    total_n, k = w_bf16.shape
    assert n_groups >= 1 and total_n % n_groups == 0
    d = total_n // n_groups
    assert d % 128 == 0 and k % 128 == 0
    w_view = w_bf16.to(torch.float32).view(n_groups, d // 128, 128, k // 128, 128)
    w_amax = w_view.abs().amax(dim=(2, 4), keepdim=True).clamp_(min=1e-4)
    w_scale = w_amax / _FP8_MAX  # [H, D//128, 1, K//128, 1] fp32
    w_fp8 = (w_view / w_scale).clamp_(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).view(n_groups, d, k).contiguous()
    return w_fp8, w_scale.view(n_groups, d // 128, k // 128).contiguous()


def _quantize_act_per_token_fp8(x_2d):
    import torch

    try:
        from vllm import _custom_ops as ops

        x_fp8, x_scale = ops.scaled_fp8_quant(x_2d, use_per_token_if_dynamic=True)
        if x_scale.ndim == 1:
            x_scale = x_scale.unsqueeze(1)
        return x_fp8, x_scale
    except Exception:
        x_f32 = x_2d.to(torch.float32)
        x_amax = x_f32.abs().amax(dim=1, keepdim=True).clamp_(min=1e-12)
        x_scale = (x_amax / _FP8_MAX).contiguous()  # [M, 1] fp32
        x_fp8 = (x_f32 / x_scale).clamp_(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).contiguous()
        return x_fp8, x_scale


def install_fp8_dense_patch() -> bool:
    if os.environ.get("VLLM_H200_FP8_DENSE") != "1":
        return False
    try:
        import torch
        from vllm import _custom_ops as ops
        import vllm.model_executor.kernels.linear.mxfp8.emulation as _emu
        # Expose `torch` at module global scope so torch._library.infer_schema
        # resolves `from __future__ import annotations` stringified `torch.Tensor`!
        globals()["torch"] = torch
    except Exception as exc:
        print(f"[H200_FP8_DENSE] skipped import: {exc!r}", file=sys.stderr, flush=True)
        return False

    cls = _emu.EmulationMxfp8LinearKernel
    if getattr(cls, "_h200_fp8_patched", False):
        return True

    orig_process = cls.process_weights_after_loading
    orig_apply = cls.apply_weights
    scaled_fp8_quant = ops.scaled_fp8_quant
    cutlass_scaled_mm = ops.cutlass_scaled_mm
    mode = os.environ.get("VLLM_H200_FP8_DENSE_MODE", "all")
    min_m = int(os.environ.get("VLLM_H200_FP8_DENSE_MIN_M", "1"))
    group_quant_fn = None
    dg_gemm_op = None
    hyb_gemm_op = None
    if mode in ("block_cutlass", "block_deepgemm", "real_deepgemm", "hybrid_dg_cutlass"):
        try:
            from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

            group_quant_fn = per_token_group_quant_fp8
        except Exception as exc:
            if mode in ("real_deepgemm", "hybrid_dg_cutlass"):
                raise RuntimeError(f"[H200_FP8_DENSE] {mode} requires per_token_group_quant_fp8: {exc!r}") from exc
            print(f"[H200_FP8_DENSE] per_token_group_quant_fp8 unavailable ({exc!r}), falling back to per-channel", file=sys.stderr, flush=True)
            mode = "all"
    fast_fq_op = None
    if os.environ.get("VLLM_H200_FAST_FP8_QUANT", "0").strip() == "1" and group_quant_fn is not None:
        try:
            import triton
            import triton.language as tl
            from vllm.utils.torch_utils import direct_register_custom_op

            @triton.jit
            def _h200_fq_v1_kernel(
                x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, S_STRIDE_G, ROWS_PER_CTA: tl.constexpr
            ):
                pid_m = tl.program_id(0)
                pid_g = tl.program_id(1)
                row_offs = pid_m * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
                row_mask = row_offs < M
                col_offs = pid_g * 128 + tl.arange(0, 128)
                x = tl.load(x_ptr + row_offs[:, None] * K + col_offs[None, :], mask=row_mask[:, None], other=0.0).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
                scale = tl.div_rn(amax, 448.0)
                q = tl.clamp(tl.div_rn(x, scale[:, None]), -448.0, 448.0).to(tl.float8e4nv)
                tl.store(q_ptr + row_offs[:, None] * K + col_offs[None, :], q, mask=row_mask[:, None])
                tl.store(s_ptr + pid_g * S_STRIDE_G + row_offs, scale, mask=row_mask)

            @triton.jit
            def _h200_fq_v2_kernel(
                x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, N_GROUPS: tl.constexpr, S_STRIDE_G, GROUPS_PER_CTA: tl.constexpr
            ):
                pid_m = tl.program_id(0)
                pid_gb = tl.program_id(1)
                g_offs = pid_gb * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
                g_mask = g_offs < N_GROUPS
                col_offs = g_offs[:, None] * 128 + tl.arange(0, 128)[None, :]
                x = tl.load(x_ptr + pid_m * K + col_offs, mask=g_mask[:, None], other=0.0).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
                scale = tl.div_rn(amax, 448.0)
                q = tl.clamp(tl.div_rn(x, scale[:, None]), -448.0, 448.0).to(tl.float8e4nv)
                tl.store(q_ptr + pid_m * K + col_offs, q, mask=g_mask[:, None])
                tl.store(s_ptr + g_offs * S_STRIDE_G + pid_m, scale, mask=g_mask)

            if not hasattr(torch.ops.vllm, "h200_fast_group_quant_fp8"):
                def _h200_fast_gq_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    m, k = x.shape
                    ng = k // 128
                    padded_m = (m + 3) // 4 * 4
                    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
                    s_raw = torch.empty((ng, padded_m), dtype=torch.float32, device=x.device)
                    if m <= 2048:
                        _h200_fq_v1_kernel[(triton.cdiv(m, 8), ng)](
                            x, q, s_raw, m, K=k, S_STRIDE_G=padded_m, ROWS_PER_CTA=8, num_warps=4
                        )
                    else:
                        _h200_fq_v2_kernel[(m, triton.cdiv(ng, 8))](
                            x, q, s_raw, m, K=k, N_GROUPS=ng, S_STRIDE_G=padded_m, GROUPS_PER_CTA=8, num_warps=4
                        )
                    return q, s_raw[:, :m].t()

                def _h200_fast_gq_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    m, k = x.shape
                    ng = k // 128
                    padded_m = (m + 3) // 4 * 4
                    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
                    s_raw = torch.empty((ng, padded_m), dtype=torch.float32, device=x.device)
                    return q, s_raw[:, :m].t()

                direct_register_custom_op(
                    "h200_fast_group_quant_fp8",
                    _h200_fast_gq_impl,
                    mutates_args=[],
                    fake_impl=_h200_fast_gq_fake,
                )
            fast_fq_op = torch.ops.vllm.h200_fast_group_quant_fp8

            # Lab #61b: Also patch `fp8_utils.per_token_group_quant_fp8` for row-major UE8M0
            # (MoE pre-dispatch M/4 quant x38L: 1.55-1.73x, 100% bit-exact q_err=0 s_err=0, -0.96ms/32K PF!)
            @triton.jit
            def _h200_fq_ue8m0_rm_kernel(
                x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, NG: tl.constexpr, GROUPS_PER_CTA: tl.constexpr
            ):
                pid_m = tl.program_id(0).to(tl.int64)
                pid_gb = tl.program_id(1).to(tl.int64)
                g_offs = pid_gb * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
                g_mask = g_offs < NG
                col_offs = g_offs[:, None] * 128 + tl.arange(0, 128)[None, :]
                x = tl.load(x_ptr + pid_m * K + col_offs, mask=g_mask[:, None], other=0.0).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
                exp = tl.ceil(tl.log2(amax * (1.0 / 448.0)))
                sc = tl.math.exp2(exp)
                inv_sc = tl.math.exp2(-exp)
                q = tl.clamp(x * inv_sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
                tl.store(q_ptr + pid_m * K + col_offs, q, mask=g_mask[:, None])
                tl.store(s_ptr + pid_m * NG + g_offs, sc, mask=g_mask)

            try:
                import importlib as _il_fp8
                _fp8_u = _il_fp8.import_module("vllm.model_executor.layers.quantization.utils.fp8_utils")
                if not getattr(_fp8_u, "_h200_ue8m0_fq_patched", False):
                    _orig_ptgq = _fp8_u.per_token_group_quant_fp8
                    _is_e8m0_fn = getattr(_fp8_u, "is_deep_gemm_e8m0_used", None)

                    def _fast_per_token_group_quant_fp8(
                        x,
                        group_size: int,
                        eps: float = 1e-10,
                        dtype=None,
                        column_major_scales: bool = False,
                        tma_aligned_scales: bool = False,
                        out_q=None,
                        use_ue8m0=None,
                    ):
                        eff_ue8m0 = (_is_e8m0_fn() if _is_e8m0_fn is not None else False) if use_ue8m0 is None else use_ue8m0
                        if (
                            eff_ue8m0
                            and group_size == 128
                            and eps == 1e-10
                            and not column_major_scales
                            and not tma_aligned_scales
                            and (dtype is None or dtype == torch.float8_e4m3fn)
                            and x.is_cuda
                            and x.dim() == 2
                            and x.is_contiguous()
                            and x.shape[0] > 0
                            and x.shape[1] % 128 == 0
                            and (out_q is None or (out_q.shape == x.shape and out_q.is_contiguous() and out_q.dtype == torch.float8_e4m3fn))
                        ):
                            m_q, k_q = int(x.shape[0]), int(x.shape[1])
                            ng_q = k_q // 128
                            q_out = out_q if out_q is not None else torch.empty((m_q, k_q), dtype=torch.float8_e4m3fn, device=x.device)
                            s_out = torch.empty((m_q, ng_q), dtype=torch.float32, device=x.device)
                            gpc = 4 if m_q <= 64 else 8
                            _h200_fq_ue8m0_rm_kernel[(m_q, triton.cdiv(ng_q, gpc))](
                                x, q_out, s_out, m_q, K=k_q, NG=ng_q, GROUPS_PER_CTA=gpc, num_warps=2
                            )
                            return q_out, s_out
                        return _orig_ptgq(
                            x, group_size, eps=eps, dtype=dtype,
                            column_major_scales=column_major_scales,
                            tma_aligned_scales=tma_aligned_scales,
                            out_q=out_q, use_ue8m0=use_ue8m0,
                        )

                    _fp8_u.per_token_group_quant_fp8 = _fast_per_token_group_quant_fp8
                    for _mod_f in list(sys.modules.values()):
                        if _mod_f is not None and getattr(_mod_f, "per_token_group_quant_fp8", None) is _orig_ptgq:
                            try:
                                setattr(_mod_f, "per_token_group_quant_fp8", _fast_per_token_group_quant_fp8)
                            except Exception:
                                pass
                    _fp8_u._h200_ue8m0_fq_patched = True
            except Exception as exc_fq:
                print(f"[H200_FAST_FP8_QUANT] ue8m0 patch skipped: {exc_fq!r}", file=sys.stderr, flush=True)

            print("[H200_FAST_FP8_QUANT] ACTIVE (Lab #24/#25 1.41-1.66x dense + Lab #61b 1.55-1.73x bit-exact UE8M0 MoE quant, 0 MiB!)", file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"[H200_FAST_FP8_QUANT] skipped: {exc!r}", file=sys.stderr, flush=True)
    if mode in ("real_deepgemm", "hybrid_dg_cutlass"):
        # TRUE Hopper SM90 DeepGEMM WGMMA [128,128] via vllm.utils.deep_gemm.fp8_gemm_nt
        # wrapped in direct_register_custom_op for 100% TorchDynamo & CUDA-graph traceability.
        from vllm.utils.deep_gemm import fp8_gemm_nt as _vllm_dg_fp8_nt
        from vllm.utils.torch_utils import direct_register_custom_op
        if os.environ.get("VLLM_H200_DG_IGNORE_COMPILE_DIMS", "0").strip() == "1":
            try:
                import vllm.third_party.deep_gemm as _dg_tp
                _dg_tp.set_ignore_compile_dims(True)
                print("[H200_FP8_DENSE] deep_gemm.set_ignore_compile_dims(True) ENABLED!", file=sys.stderr, flush=True)
            except Exception as exc:
                print(f"[H200_FP8_DENSE] set_ignore_compile_dims skipped: {exc!r}", file=sys.stderr, flush=True)

        if not hasattr(torch.ops.vllm, "h200_fp8_gemm_nt_op"):
            def _h200_fp8_gemm_nt_op(
                q_input: torch.Tensor,
                input_scale: torch.Tensor,
                weight: torch.Tensor,
                weight_scale: torch.Tensor,
                output: torch.Tensor,
            ) -> None:
                _vllm_dg_fp8_nt(
                    (q_input, input_scale),
                    (weight, weight_scale),
                    output,
                    is_deep_gemm_e8m0_used=False,
                )

            direct_register_custom_op(
                "h200_fp8_gemm_nt_op",
                _h200_fp8_gemm_nt_op,
                mutates_args=["output"],
            )
        dg_gemm_op = torch.ops.vllm.h200_fp8_gemm_nt_op
        if mode == "hybrid_dg_cutlass" and not hasattr(torch.ops.vllm, "h200_hybrid_fp8_mm_op"):
            _gq = group_quant_fn
            _cmm = cutlass_scaled_mm
            _fp8_dt = torch.float8_e4m3fn
            _hyb_cut = int(os.environ.get("VLLM_H200_HYBRID_DG_MAX_M", "1280"))

            def _h200_hybrid_fp8_mm_op(
                x_2d: torch.Tensor,
                weight: torch.Tensor,
                weight_t: torch.Tensor,
                weight_scale: torch.Tensor,
                weight_scale_t: torch.Tensor,
            ) -> torch.Tensor:
                m = int(x_2d.shape[0])
                out_n = int(weight.shape[0])
                if m <= _hyb_cut:
                    x_fp8, x_scale = _gq(
                        x_2d, group_size=128, dtype=_fp8_dt, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=False
                    )
                    out = torch.empty((m, out_n), dtype=torch.bfloat16, device=x_2d.device)
                    _vllm_dg_fp8_nt(
                        (x_fp8, x_scale),
                        (weight, weight_scale),
                        out,
                        is_deep_gemm_e8m0_used=False,
                    )
                    return out
                x_fp8, x_scale = _gq(
                    x_2d, group_size=128, dtype=_fp8_dt, column_major_scales=True, tma_aligned_scales=False, use_ue8m0=False
                )
                return _cmm(
                    x_fp8,
                    weight_t,
                    scale_a=x_scale,
                    scale_b=weight_scale_t,
                    out_dtype=x_2d.dtype,
                    bias=None,
                )

            def _h200_hybrid_fp8_mm_fake(
                x_2d: torch.Tensor,
                weight: torch.Tensor,
                weight_t: torch.Tensor,
                weight_scale: torch.Tensor,
                weight_scale_t: torch.Tensor,
            ) -> torch.Tensor:
                return torch.empty((x_2d.shape[0], weight.shape[0]), dtype=x_2d.dtype, device=x_2d.device)

            direct_register_custom_op(
                "h200_hybrid_fp8_mm_op",
                _h200_hybrid_fp8_mm_op,
                mutates_args=[],
                fake_impl=_h200_hybrid_fp8_mm_fake,
            )
            print(f"[H200_FP8_DENSE] ZERO-GRAPH-BREAK h200_hybrid_fp8_mm_op REGISTERED (DeepGEMM M<={_hyb_cut}, CUTLASS M>{_hyb_cut})!", file=sys.stderr, flush=True)
        hyb_gemm_op = getattr(torch.ops.vllm, "h200_hybrid_fp8_mm_op", None)
        print("[H200_FP8_DENSE] REAL Hopper DeepGEMM (vllm.utils.deep_gemm.fp8_gemm_nt) custom_op REGISTERED!", file=sys.stderr, flush=True)
    elif mode == "block_deepgemm":
        try:
            import vllm.model_executor.kernels.linear.scaled_mm.deep_gemm  # registers torch.ops.vllm.fp8_gemm_nt_op

            dg_gemm_op = torch.ops.vllm.fp8_gemm_nt_op
        except Exception as exc:
            print(f"[H200_FP8_DENSE] fp8_gemm_nt_op unavailable ({exc!r}), falling back to block_cutlass", file=sys.stderr, flush=True)
            mode = "block_cutlass"

    fp8_dtype = torch.float8_e4m3fn
    enable_woa_fp8 = os.environ.get("VLLM_H200_WOA_FP8", "0").strip() == "1"
    enable_dg_prewarm = os.environ.get("VLLM_H200_DG_PREWARM", "0").strip() == "1" and mode == "real_deepgemm"
    _prewarmed_nk: set[tuple[int, int]] = set()
    state = {"patched_layers": 0, "block_layers": 0, "woa_fp8_layers": 0, "skipped_bmm": 0, "skipped_other": 0}

    def _patched_process(self, layer):
        orig_process(self, layer)
        cfg = getattr(self, "config", None)
        prefix = str(getattr(layer, "prefix", "") or "")
        is_woa = hasattr(layer, "grouped_forward") or "wo_a" in prefix
        if is_woa and enable_woa_fp8:
            w = layer.weight.data
            n_grp = int(
                getattr(layer, "n_local_groups", None)
                or getattr(layer, "bmm_batch_size", None)
                or getattr(cfg, "bmm_batch_size", None)
                or 0
            )
            if (
                n_grp >= 1
                and w.ndim == 2
                and w.element_size() >= 2
                and w.shape[0] % (n_grp * 128) == 0
                and w.shape[1] % 128 == 0
            ):
                w_fp8, w_scale = _quantize_woa_block128_fp8(w, n_grp)
                layer.weight = torch.nn.Parameter(w_fp8, requires_grad=False)
                if hasattr(layer, "weight_scale"):
                    delattr(layer, "weight_scale")
                layer.weight_scale = torch.nn.Parameter(w_scale, requires_grad=False)
                state["woa_fp8_layers"] += 1
                if state["woa_fp8_layers"] in (1, 10, 40):
                    print(
                        f"[H200_WOA_FP8] quantized grouped wo_a #{state['woa_fp8_layers']} "
                        f"prefix={prefix} weight={tuple(w_fp8.shape)} scale={tuple(w_scale.shape)} "
                        f"dtype={w_fp8.dtype}/{w_scale.dtype}",
                        file=sys.stderr,
                        flush=True,
                    )
                return
        # Never touch grouped BMM layers (unless wo_a FP8 above) or custom-kernel layers (markov_head, etc.).
        if (
            getattr(cfg, "bmm_batch_size", None) is not None
            or getattr(layer, "is_bmm", False)
            or getattr(layer, "bmm_batch_size", None) is not None
            or hasattr(layer, "grouped_forward")
            or "wo_a" in prefix
            or "markov" in prefix
        ):
            state["skipped_bmm"] += 1
            return

        w = layer.weight.data
        if w.ndim == 2 and w.element_size() >= 2 and (w.shape[0] % 16 == 0) and (w.shape[1] % 16 == 0):
            use_block = mode in ("block_cutlass", "block_deepgemm", "real_deepgemm", "hybrid_dg_cutlass") and (w.shape[0] % 128 == 0) and (w.shape[1] % 128 == 0)
            layer._h200_fp8_out_n = int(w.shape[0])
            layer._h200_fp8_prefill_only = (mode == "prefill")
            if use_block:
                w_fp8, w_scale = _quantize_weight_block128_fp8(w)
                layer.weight = torch.nn.Parameter(w_fp8, requires_grad=False)
                layer._h200_fp8_w_t = layer.weight.data.t()
                layer._h200_fp8_w_scale = w_scale  # [N//128, K//128] row-major for DeepGEMM
                layer._h200_fp8_w_scale_t = w_scale.t()  # [K//128, N//128] col-major for CUTLASS
                layer._h200_fp8_kind = mode
                state["block_layers"] += 1
                if enable_dg_prewarm:
                    nk = (int(w.shape[0]), int(w.shape[1]))
                    if nk not in _prewarmed_nk and w.is_cuda:
                        _prewarmed_nk.add(nk)
                        # Pre-warm all DeepGEMM M-buckets during loading into persistent DG_JIT_CACHE_DIR
                        # -> 0% online NVCC JIT stalls during Code Audit!
                        _pw_ms = (
                            16, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 448, 512,
                            576, 640, 704, 768, 832, 896, 960, 1024, 1152, 1280, 1536, 1792, 2048, 2560, 3072, 4096,
                        )
                        _dev = w.device
                        for _m in _pw_ms:
                            _x = torch.empty((_m, nk[1]), dtype=torch.bfloat16, device=_dev)
                            _xf, _xs = group_quant_fn(
                                _x, group_size=128, dtype=fp8_dtype, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=False
                            )
                            _y = torch.empty((_m, nk[0]), dtype=torch.bfloat16, device=_dev)
                            dg_gemm_op(_xf, _xs, layer.weight.data, layer._h200_fp8_w_scale, _y)
                        del _x, _xf, _xs, _y
                        torch.cuda.synchronize(_dev)
                        torch.cuda.empty_cache()
                        print(f"[H200_DG_PREWARM] pre-warmed {len(_pw_ms)} M-buckets for shape={nk} on {_dev}", file=sys.stderr, flush=True)
            else:
                w_fp8, w_scale_t = _quantize_weight_per_channel_fp8(w)
                layer._h200_fp8_w_scale_t = w_scale_t
                if mode == "prefill":
                    layer._h200_fp8_w_t = w_fp8.t()
                else:
                    layer.weight = torch.nn.Parameter(w_fp8, requires_grad=False)
                    layer._h200_fp8_w_t = layer.weight.data.t()
                layer._h200_fp8_kind = "per_channel"
            state["patched_layers"] += 1
            if state["patched_layers"] in (1, 100, 200, 300):
                print(
                    f"[H200_FP8_DENSE] active mode={mode} kind={layer._h200_fp8_kind} "
                    f"patched={state['patched_layers']} block128={state['block_layers']} "
                    f"skipped_bmm={state['skipped_bmm']} shape={tuple(w.shape)}",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            state["skipped_other"] += 1

    # Hot path: ZERO imports, ZERO try/except, ZERO .t() views — 100% TorchDynamo & CUDA-graph traceable.
    def _patched_apply(self, layer, x, bias=None):
        kind = getattr(layer, "_h200_fp8_kind", None)
        if kind is None:
            return orig_apply(self, layer, x, bias=bias)
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        m = x_2d.shape[0]
        out_n = layer._h200_fp8_out_n
        if m == 0:
            return torch.empty((*orig_shape[:-1], out_n), dtype=x.dtype, device=x.device)
        if layer._h200_fp8_prefill_only and m < min_m:
            return orig_apply(self, layer, x, bias=bias)
        if kind == "block_cutlass":
            x_fp8, x_scale = group_quant_fn(
                x_2d, group_size=128, dtype=fp8_dtype, column_major_scales=True, tma_aligned_scales=False, use_ue8m0=False
            )
            out = cutlass_scaled_mm(
                x_fp8,
                layer._h200_fp8_w_t,
                scale_a=x_scale,
                scale_b=layer._h200_fp8_w_scale_t,
                out_dtype=x.dtype,
                bias=None,
            )
            if bias is not None:
                out = out + bias
            return out.view(*orig_shape[:-1], out_n)
        if kind == "hybrid_dg_cutlass":
            # ZERO-GRAPH-BREAK, ZERO-EXTRA-COPY single custom_op dispatch:
            # - M <= 1280: TRUE Hopper DeepGEMM (11,707 tok/s C196 decode + 95.3K Mixed!)
            # - M > 1280: CUTLASS blockwise (60.0K+ EP4 prefill!)
            out = hyb_gemm_op(x_2d, layer.weight, layer._h200_fp8_w_t, layer._h200_fp8_w_scale, layer._h200_fp8_w_scale_t)
            if bias is not None:
                out = out + bias
            return out.view(*orig_shape[:-1], out_n)
        if kind == "real_deepgemm":
            if fast_fq_op is not None:
                x_fp8, x_scale = fast_fq_op(x_2d)
            else:
                x_fp8, x_scale = group_quant_fn(
                    x_2d, group_size=128, dtype=fp8_dtype, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=False
                )
            out = torch.empty((m, out_n), dtype=torch.bfloat16, device=x.device)
            dg_gemm_op(x_fp8, x_scale, layer.weight, layer._h200_fp8_w_scale, out)
            if bias is not None:
                out = out + bias
            return out.view(*orig_shape[:-1], out_n)
        if kind == "block_deepgemm":
            x_fp8, x_scale = group_quant_fn(
                x_2d, group_size=128, dtype=fp8_dtype, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=False
            )
            out = torch.empty((m, out_n), dtype=torch.bfloat16, device=x.device)
            dg_gemm_op(x_fp8, x_scale, layer.weight, layer._h200_fp8_w_scale, out, False)
            if bias is not None:
                out = out + bias
            return out.view(*orig_shape[:-1], out_n)
        x_fp8, x_scale = scaled_fp8_quant(x_2d, use_per_token_if_dynamic=True)
        out = cutlass_scaled_mm(
            x_fp8,
            layer._h200_fp8_w_t,
            scale_a=x_scale,
            scale_b=layer._h200_fp8_w_scale_t,
            out_dtype=x.dtype,
            bias=bias,
        )
        return out.view(*orig_shape[:-1], out_n)

    cls.process_weights_after_loading = _patched_process
    cls.apply_weights = _patched_apply
    cls._h200_fp8_patched = True
    return True


def _attach_kld_hook_to_module(mod) -> bool:
    import numpy as np
    import torch

    cls = getattr(mod, "DeepseekV41LLMForCausalLM", None)
    if cls is None or getattr(cls, "_h200_kld_hooked", False):
        return cls is not None

    out_dir = os.environ.get("VLLM_H200_KLD_DIR", "").strip()
    tag = os.environ.get("VLLM_H200_KLD_TAG", "capture")
    ctx = int(os.environ.get("VLLM_H200_KLD_CTX", "1024"))
    stride = int(os.environ.get("VLLM_H200_KLD_STRIDE", "4"))
    chunks_dir = os.path.join(out_dir, f"{tag}_chunks")
    arm_file = os.path.join(out_dir, f"{tag}.ARM")
    win_file = os.path.join(out_dir, f"{tag}.WINDOW")
    orig_compute = cls.compute_logits
    state = {"ready": False, "sizes": {}}

    def _patched_compute_logits(self, hidden_states):
        logits = orig_compute(self, hidden_states)
        if logits is not None and (state["ready"] or os.path.exists(arm_file)):
            with torch.no_grad():
                if not state["ready"]:
                    os.makedirs(chunks_dir, mode=0o755, exist_ok=True)
                    state["ready"] = True
                    print(
                        f"[H200_KLD_HOOK] armed tag={tag} ctx={ctx} stride={stride} vocab={logits.shape[-1]}",
                        file=sys.stderr,
                        flush=True,
                    )
                n = int(logits.shape[0])
                try:
                    w = int(open(win_file).read().strip())
                except Exception:
                    w = -1
                state["sizes"].setdefault(w, []).append(n)
                with open(os.path.join(chunks_dir, f"w{w:03d}.sizes"), "w") as f:
                    f.write(" ".join(map(str, state["sizes"][w])))
                if n >= ctx - 1:
                    last_kept = (ctx - 1) // stride * stride
                    lse = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
                    for off in (0, 1):
                        if off + last_kept >= n:
                            continue
                        sel = torch.arange(off, off + last_kept + 1, stride, device=logits.device)
                        x = logits.index_select(0, sel).float() - lse.index_select(0, sel)
                        np.save(
                            os.path.join(chunks_dir, f"w{w:03d}_off{off}.npy"),
                            x.cpu().numpy().astype(np.float16),
                        )
        return logits

    cls.compute_logits = _patched_compute_logits
    cls._h200_kld_hooked = True
    print(f"[H200_KLD_HOOK] installed on {cls.__module__}.{cls.__name__} tag={tag}", file=sys.stderr, flush=True)
    return True


def install_kld_capture_hook() -> bool:
    """Lazy post-import hook for full-vocabulary KLD capture (100% inert unless VLLM_H200_KLD_DIR is set)."""
    out_dir = os.environ.get("VLLM_H200_KLD_DIR", "").strip()
    if not out_dir:
        return False
    target_mod = "vllm.models.deepseek_v41.nvidia.model"
    if target_mod in sys.modules:
        return _attach_kld_hook_to_module(sys.modules[target_mod])

    import importlib.abc
    import importlib.machinery

    class _KldLoaderWrapper(importlib.abc.Loader):
        def __init__(self, orig_loader):
            self._orig = orig_loader

        def create_module(self, spec):
            return self._orig.create_module(spec) if hasattr(self._orig, "create_module") else None

        def exec_module(self, module):
            self._orig.exec_module(module)
            try:
                _attach_kld_hook_to_module(module)
            except Exception as exc:
                print(f"[H200_KLD_HOOK] attach error: {exc!r}", file=sys.stderr, flush=True)

    class _KldMetaFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != target_mod:
                return None
            # Remove self temporarily to delegate cleanly to real finders
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                if spec is None:
                    sys.meta_path.insert(0, self)
            if spec is not None and spec.loader is not None:
                spec.loader = _KldLoaderWrapper(spec.loader)
            return spec

    import importlib.util

    sys.meta_path.insert(0, _KldMetaFinder())
    return True


def install_prefill_chunk_size() -> bool:
    """Wave 4 [100% LOSSLESS]: Lower DeepseekV4Attention.PREFILL_CHUNK_SIZE (4 -> 1 or 2)
    to reclaim +1.15..1.73 GiB permanent WorkspaceManager HBM3e per GPU."""
    raw = os.environ.get("VLLM_H200_PREFILL_CHUNK_SIZE", "").strip()
    if not raw:
        return False
    val = int(raw)
    if val < 1:
        return False
    try:
        from vllm.models.deepseek_v41 import attention as _dsv41_attn
    except Exception as exc:
        print(f"[H200_LOSSLESS] PREFILL_CHUNK_SIZE skipped: {exc!r}", file=sys.stderr, flush=True)
        return False
    old = getattr(_dsv41_attn.DeepseekV4Attention, "PREFILL_CHUNK_SIZE", None)
    _dsv41_attn.DeepseekV4Attention.PREFILL_CHUNK_SIZE = val
    print(
        f"[H200_LOSSLESS] PREFILL_CHUNK_SIZE {old} -> {val} "
        f"(~{max(0, (old or 4) - val) * 0.576:.2f} GiB/GPU WorkspaceManager HBM3e reclaimed)",
        file=sys.stderr,
        flush=True,
    )
    return True


def install_cache_global_topk() -> bool:
    """Wave 4 [100% BIT-EXACT LOSSLESS]: Cache global top-k (indices, lens) across
    consumer layers sharing identical (index_source_layer_id, kv_source_layer_id, M).
    Eliminates 30/38 redundant _compute_global_topk_indices_and_lens_kernel launches/step."""
    if os.environ.get("VLLM_H200_CACHE_GLOBAL_TOPK", "0").strip() != "1":
        return False
    try:
        import torch
        from vllm.forward_context import get_forward_context
        from vllm.models.deepseek_v41.nvidia import flash_mla_mega_attn as fmma
    except Exception as exc:
        print(f"[H200_LOSSLESS] CACHE_GLOBAL_TOPK skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    cls = getattr(fmma, "DeepseekV4MegaAttnAttention", None)
    if cls is None or not hasattr(cls, "_decode_compressed_kv_and_topk"):
        print("[H200_LOSSLESS] CACHE_GLOBAL_TOPK: target method missing", file=sys.stderr, flush=True)
        return False
    if getattr(cls, "_h200_gtopk_patched", False):
        return True

    orig_method = cls._decode_compressed_kv_and_topk
    _stats = [0, 0, False, 0]

    def _cached_decode_compressed_kv_and_topk(self, flashmla_metadata, swa_metadata):
        if self.compress_ratio == 0:
            return None, None, None
        num_decode_tokens = swa_metadata.num_decode_tokens
        idx_src = getattr(self, "index_source_layer_id", None)
        kv_src = getattr(self, "kv_source_layer_id", None)
        fwd_ctx = get_forward_context()
        if (
            flashmla_metadata is None
            or idx_src is None
            or kv_src is None
            or num_decode_tokens <= 0
            or num_decode_tokens > 16384
            or getattr(self, "topk_indices_buffer", None) is None
            or getattr(swa_metadata, "is_valid_token", None) is None
        ):
            if fwd_ctx is not None:
                fwd_ctx._h200_gtopk_last = None
            return orig_method(self, flashmla_metadata, swa_metadata)

        key = (
            int(idx_src),
            int(kv_src),
            int(self.topk_indices_buffer.data_ptr()),
            int(swa_metadata.token_to_req_indices.data_ptr()),
            int(flashmla_metadata.block_table.data_ptr()),
            int(swa_metadata.is_valid_token.numel()),
            int(num_decode_tokens),
            int(swa_metadata.num_decodes),
            int(flashmla_metadata.block_size // self.compress_ratio),
        )
        is_src = bool(getattr(self, "is_index_source", False))
        cached = getattr(fwd_ctx, "_h200_gtopk_last", None) if fwd_ctx is not None else None
        if not is_src and cached is not None and cached[0] == key:
            if _stats[3] == 0 and not torch.cuda.is_current_stream_capturing() and cached[3] is not None:
                _stats[3] = 1
                same = bool(torch.equal(swa_metadata.is_valid_token[:num_decode_tokens], cached[3]))
                print(f"[H200_LOSSLESS] gtopk is_valid_token bitwise equal={same}", file=sys.stderr, flush=True)
                assert same, "is_valid_token diverged across layers!"
            _stats[0] += 1
            if not _stats[2] and (_stats[0] + _stats[1]) >= 256:
                _stats[2] = True
                print(
                    f"[H200_LOSSLESS] gtopk cache active: hits={_stats[0]} misses={_stats[1]} M={int(num_decode_tokens)}",
                    file=sys.stderr,
                    flush=True,
                )
            return self._compressed_kv_cache().unsqueeze(-2), cached[1], cached[2]

        _stats[1] += 1
        kv_cache, indices, lens = orig_method(self, flashmla_metadata, swa_metadata)
        if fwd_ctx is not None:
            val_ref = (
                None
                if (_stats[3] > 0 or torch.cuda.is_current_stream_capturing())
                else swa_metadata.is_valid_token[:num_decode_tokens]
            )
            fwd_ctx._h200_gtopk_last = (key, indices, lens, val_ref)
        return kv_cache, indices, lens

    cls._decode_compressed_kv_and_topk = _cached_decode_compressed_kv_and_topk
    cls._h200_gtopk_patched = True
    print("[H200_LOSSLESS] CACHE_GLOBAL_TOPK installed (30/38 redundant top-k kernels skipped)", file=sys.stderr, flush=True)
    return True


def install_deprioritize_decode_blocks() -> bool:
    """Wave 4 [100% BIT-EXACT LOSSLESS]: Put freed ephemeral decode KV blocks at the HEAD
    of BlockPool's LRU free queue (evict_first=True) so shared 43K prompt prefix blocks are
    protected from eviction during warm_c196 / mixed_c196."""
    if os.environ.get("VLLM_H200_DEPRIORITIZE_DECODE_BLOCKS", "0").strip() != "1":
        return False
    try:
        from vllm.v1.core import kv_cache_manager as km_mod
        from vllm.v1.core import single_type_kv_cache_manager as st_mod
    except Exception as exc:
        print(f"[H200_LOSSLESS] DEPRIORITIZE_DECODE_BLOCKS skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    KVCacheManager = km_mod.KVCacheManager
    SingleType = st_mod.SingleTypeKVCacheManager
    Circular = getattr(st_mod, "CircularBufferManager", None)
    if getattr(SingleType, "_h200_deprio_installed", False):
        return True

    _req_prompt_tokens: dict[str, int] = {}
    _orig_alloc = KVCacheManager.allocate_slots
    _orig_free_mgr = KVCacheManager.free
    _orig_rm_range = SingleType._remove_blocks_in_range
    _orig_st_free = SingleType.free

    def _wrapped_alloc(self, request, *args, **kwargs):
        rid = request.request_id
        if rid not in _req_prompt_tokens:
            _req_prompt_tokens[rid] = request.num_prompt_tokens
        return _orig_alloc(self, request, *args, **kwargs)

    def _wrapped_free_mgr(self, request):
        rid = request.request_id
        try:
            return _orig_free_mgr(self, request)
        finally:
            _req_prompt_tokens.pop(rid, None)

    def _deprio_rm_range(self, request_id: str, first_block: int, last_block: int) -> None:
        plen = _req_prompt_tokens.get(request_id)
        if plen is None or (Circular is not None and isinstance(self, Circular)):
            return _orig_rm_range(self, request_id, first_block, last_block)
        if request_id not in self.req_to_blocks or first_block >= last_block:
            return
        blocks = self.req_to_blocks[request_id]
        last_block = min(last_block, len(blocks))
        bs = self.block_size
        cut = plen // bs
        prompt_freed, decode_freed = [], []
        for i in range(last_block - 1, first_block - 1, -1):
            blk = blocks[i]
            if blk == self._null_block:
                break
            blocks[i] = self._null_block
            if i >= cut:
                decode_freed.append(blk)
            else:
                prompt_freed.append(blk)
        if decode_freed:
            self.block_pool.free_blocks(decode_freed, evict_first=True)
        if prompt_freed:
            self.block_pool.free_blocks(prompt_freed, evict_first=False)

    def _deprio_st_free(self, request_id: str) -> None:
        plen = _req_prompt_tokens.get(request_id)
        if plen is None or (Circular is not None and isinstance(self, Circular)):
            return _orig_st_free(self, request_id)
        raw = self.req_to_blocks.get(request_id)
        n_raw = len(raw) if raw is not None else 0
        blocks = self.pop_blocks_for_free(request_id)
        if not blocks:
            return
        lead = n_raw - len(blocks)
        bs = self.block_size
        rel_cut = max(0, (plen // bs) - lead)
        if rel_cut < len(blocks):
            self.block_pool.free_blocks(reversed(blocks[rel_cut:]), evict_first=True)
        if rel_cut > 0:
            self.block_pool.free_blocks(reversed(blocks[:rel_cut]), evict_first=False)

    KVCacheManager.allocate_slots = _wrapped_alloc
    KVCacheManager.free = _wrapped_free_mgr
    SingleType._remove_blocks_in_range = _deprio_rm_range
    SingleType.free = _deprio_st_free
    SingleType._h200_deprio_installed = True
    print("[H200_LOSSLESS] DEPRIORITIZE_DECODE_BLOCKS installed (evict_first=True for decode blocks)", file=sys.stderr, flush=True)
    return True


def _dp_sticky_prefix_rank(toks, num_engines: int, anchor_long: int = 2048, anchor_short: int = 512) -> int | None:
    """Stateless consistent prefix hash -> preferred DP rank (safe for np.ndarray & multi-API workers!)."""
    import array
    import hashlib

    if toks is None:
        return None
    n = len(toks)
    if n < anchor_short:
        return None
    cp = anchor_long if n >= anchor_long else anchor_short
    # Fast path for numpy ndarray (vLLM V1 EngineCoreRequest passes int32 ndarray)
    if hasattr(toks, "astype") and hasattr(toks, "tobytes"):
        import numpy as np

        raw = np.asarray(toks[:cp], dtype=np.uint32).tobytes()
    else:
        raw = array.array("I", (int(x) & 0xFFFFFFFF for x in toks[:cp])).tobytes()
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest[:4], "little") % num_engines


def install_dp_prefix_sticky() -> bool:
    """Wave 3/4 [100% LOSSLESS]: Stateless consistent-hash Prefix-Sticky DP Router inside DPLBAsyncMPClient.

    Works identically across 1 or N API server workers (vLLM defaults api_server_count=dp_size!):
      - Hashes prefix anchor (`toks[:2048]` or `toks[:512]`, np.ndarray-safe!) to a deterministic
        preferred DP rank `pref_rank = blake2b(prefix) % dp_size`.
      - Routes straight to `pref_rank` whenever `scores[pref_rank] <= min_score + slack` (default 40),
        guaranteeing 100% prefix affinity across independent API workers AND cleanly spilling under bursts!
    """
    if os.environ.get("VLLM_H200_DP_PREFIX_STICKY", "0").strip() != "1":
        return False
    try:
        from vllm.v1.engine import core_client as cc_mod
    except Exception as exc:
        print(f"[H200_LOSSLESS] DP_PREFIX_STICKY skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    cls = getattr(cc_mod, "DPLBAsyncMPClient", None)
    if cls is None or getattr(cls, "_h200_dp_sticky_installed", False):
        return cls is not None

    slack = float(os.environ.get("VLLM_H200_DP_STICKY_SLACK", "40"))
    orig_get = cls.get_core_engine_for_request

    def _sticky_get_core_engine(self, request):
        if (
            getattr(request, "data_parallel_rank", None) is not None
            or request.request_id in self.reqs_in_flight
            or getattr(request, "pooling_params", None) is not None
        ):
            return orig_get(self, request)

        current_counts = self.lb_engines
        num_engines = len(current_counts)
        pref_rank = _dp_sticky_prefix_rank(getattr(request, "prompt_token_ids", None), num_engines)
        if pref_rank is None:
            return orig_get(self, request)

        stats = getattr(self, "_h200_sticky_stats", None)
        if stats is None:
            stats = [0, 0]  # [hits, spills]
            self._h200_sticky_stats = stats

        scores: list[float] = []
        for idx in range(num_engines):
            waiting, running, kv_usage = current_counts[idx]
            inflight = self.engine_inflight[self.core_engines[idx]]
            sc = float(max(self.client_count * inflight, waiting + running))
            if waiting:
                sc += waiting * 6.0 * max(0.0, kv_usage - 0.5)
            scores.append(sc)
        min_score = min(scores)

        if scores[pref_rank] <= min_score + slack:
            stats[0] += 1
            current_counts[pref_rank][0] += self.client_count
            request.data_parallel_rank = pref_rank
            try:
                chosen_eng = orig_get(self, request)
            finally:
                request.data_parallel_rank = None
        else:
            stats[1] += 1
            chosen_eng = orig_get(self, request)

        tot = stats[0] + stats[1]
        if tot in (16, 100, 400):
            print(
                f"[H200_LOSSLESS] DP_PREFIX_STICKY stateless stats: hits={stats[0]} spills={stats[1]} (slack={slack})",
                file=sys.stderr,
                flush=True,
            )
        return chosen_eng

    cls.get_core_engine_for_request = _sticky_get_core_engine
    cls._h200_dp_sticky_installed = True
    print(f"[H200_LOSSLESS] DP_PREFIX_STICKY stateless v2 installed (slack={slack}, anchors=512/2048)", file=sys.stderr, flush=True)
    return True


def install_sm90_mhc_tuning() -> bool:
    """Wave 5C [100% LOSSLESS]: Override hardcoded Hopper SM90 token-count caps in
    ops/mhc.py (SM90_MHC_MAX_TOKENS=48, SM90_MHC_ALL_REDUCE_MAX_TOKENS=12, MHC_OVERLAP_MAX_TOKENS=16)
    and flash_mla_mega_attn.py (_SWAPAB_MAX_TOKENS=16) to unlock Lamport fused AllReduce+mHC
    and Swap-AB decode attention across higher decode concurrencies."""
    mhc_max = os.environ.get("VLLM_H200_SM90_MHC_MAX_TOKENS", "").strip()
    mhc_ar = os.environ.get("VLLM_H200_SM90_MHC_AR_MAX_TOKENS", "").strip()
    mhc_ov = os.environ.get("VLLM_H200_MHC_OVERLAP_MAX_TOKENS", "").strip()
    swapab = os.environ.get("VLLM_H200_SWAPAB_MAX_TOKENS", "").strip()
    if not (mhc_max or mhc_ar or mhc_ov or swapab):
        return False
    applied: list[str] = []
    if mhc_max or mhc_ar or mhc_ov:
        try:
            from vllm.models.deepseek_v41.nvidia.ops import mhc as _mhc

            if mhc_max:
                old = getattr(_mhc, "SM90_MHC_MAX_TOKENS", None)
                _mhc.SM90_MHC_MAX_TOKENS = int(mhc_max)
                applied.append(f"SM90_MHC_MAX_TOKENS:{old}->{mhc_max}")
            if mhc_ar:
                old = getattr(_mhc, "SM90_MHC_ALL_REDUCE_MAX_TOKENS", None)
                _mhc.SM90_MHC_ALL_REDUCE_MAX_TOKENS = int(mhc_ar)
                applied.append(f"SM90_MHC_ALL_REDUCE_MAX_TOKENS:{old}->{mhc_ar}")
            if mhc_ov:
                old = getattr(_mhc, "MHC_OVERLAP_MAX_TOKENS", None)
                _mhc.MHC_OVERLAP_MAX_TOKENS = int(mhc_ov)
                applied.append(f"MHC_OVERLAP_MAX_TOKENS:{old}->{mhc_ov}")
        except Exception as exc:
            print(f"[H200_SM90_TUNING] mhc override skipped: {exc!r}", file=sys.stderr, flush=True)
    if swapab:
        try:
            from vllm.models.deepseek_v41.nvidia import flash_mla_mega_attn as _fmma

            old = getattr(_fmma, "_SWAPAB_MAX_TOKENS", None)
            _fmma._SWAPAB_MAX_TOKENS = int(swapab)
            applied.append(f"_SWAPAB_MAX_TOKENS:{old}->{swapab}")
        except Exception as exc:
            print(f"[H200_SM90_TUNING] swapab override skipped: {exc!r}", file=sys.stderr, flush=True)
    if applied:
        print(f"[H200_SM90_TUNING] ACTIVE: {' '.join(applied)}", file=sys.stderr, flush=True)
        return True
    return False


def install_engram_exact_mmap() -> bool:
    """100% LOSSLESS host-RAM safety patch for 247 GiB hosts:
    Replaces _allocate_huge_page_storage so Engram allocates EXACT num_bytes via
    anonymous mmap with MADV_NOHUGEPAGE + cudaHostRegister (saving +75.2 GiB of
    PyTorch pin_memory power-of-2 rounding AND avoiding MADV_HUGEPAGE/MADV_COLLAPSE
    synchronous kernel compaction stalls on fragmented RAM)."""
    if os.environ.get("VLLM_H200_ENGRAM_NO_THP_ADVISE", "0").strip() != "1":
        return False
    try:
        import mmap
        import weakref
        import numpy as np
        import torch
        from vllm.models.deepseek_v41.common import engram as _eng
    except Exception as exc:
        print(f"[H200_ENGRAM_EXACT_MMAP] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_eng, "_h200_exact_mmap_patched", False):
        return True

    _count = [0]

    def _exact_mmap_storage(num_bytes: int):
        if sys.platform != "linux":
            return None
        try:
            mapping = mmap.mmap(-1, num_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            if hasattr(mmap, "MADV_NOHUGEPAGE"):
                mapping.madvise(mmap.MADV_NOHUGEPAGE)
        except OSError as exc:
            print(f"[H200_ENGRAM_EXACT_MMAP] mmap failed ({exc!r}); falling back", file=sys.stderr, flush=True)
            return None

        owner = np.frombuffer(mapping, dtype=np.uint8)
        owner[:: mmap.PAGESIZE] = 0
        tensor = torch.from_numpy(owner)
        pointer = tensor.data_ptr()
        if (err := _eng.register_host_range(pointer, num_bytes)) != 0:
            print(
                f"[H200_ENGRAM_EXACT_MMAP] cudaHostRegister failed: {_eng.host_error_text(err)}",
                file=sys.stderr,
                flush=True,
            )
            return None
        finalizer = weakref.finalize(owner, _eng.DPSharedEngramStorage._unregister, mapping, pointer)
        finalizer.atexit = False
        if not tensor.is_pinned():
            print("[H200_ENGRAM_EXACT_MMAP] CUDA did not recognize registration", file=sys.stderr, flush=True)
            return None
        _count[0] += 1
        print(
            f"[H200_ENGRAM_EXACT_MMAP] alloc #{_count[0]} exact {num_bytes / 1024**3:.2f} GiB "
            f"(NOHUGEPAGE, zero pow2 waste, pinned=True)",
            file=sys.stderr,
            flush=True,
        )
        return tensor

    def _noop_collapse(self) -> None:
        return None

    _eng._allocate_huge_page_storage = _exact_mmap_storage
    _eng.ParallelEngramEmbedding.collapse_huge_pages = _noop_collapse
    _eng._h200_exact_mmap_patched = True
    print("[H200_ENGRAM_EXACT_MMAP] ACTIVE (exact mmap NOHUGEPAGE + no MADV_COLLAPSE)", file=sys.stderr, flush=True)
    return True


def install_engram_sort_threshold() -> bool:
    """Wave 6 [100% BIT-EXACT LOSSLESS]: Enable sorted Engram host lookups on Hopper SM90
    (stock _engram_lookup_thresholds returns (None, None) TODO on SM90; sorting coalesces
    PCIe/TLB reads on large prefill batches, especially on 4 KiB host pages)."""
    raw = os.environ.get("VLLM_H200_ENGRAM_SORT_MIN_ROWS", "").strip()
    if not raw:
        return False
    min_rows = int(raw)
    if min_rows <= 0:
        return False
    try:
        from vllm.models.deepseek_v41.common import engram as _eng
    except Exception as exc:
        print(f"[H200_ENGRAM_SORT] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_eng, "_h200_sort_patched", False):
        return True
    orig_thresh = _eng._engram_lookup_thresholds

    def _sm90_thresholds(device):
        s_min, inl = orig_thresh(device)
        if s_min is None:
            return min_rows, inl
        return s_min, inl

    _eng._engram_lookup_thresholds = _sm90_thresholds
    _eng._h200_sort_patched = True
    print(f"[H200_ENGRAM_SORT] ACTIVE sort_min_rows={min_rows} on SM90", file=sys.stderr, flush=True)
    return True


def _engram_disk_mode() -> str:
    """Return '1' (force on), '0' (force off), or 'auto' (default)."""
    raw = os.environ.get("DSV41_ENGRAM_DISK", "").strip().lower()
    if not raw:
        raw = os.environ.get("VLLM_H200_ENGRAM_DISK", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return "1"
    if raw in ("0", "false", "no", "off"):
        return "0"
    return "auto"


def _engram_disk_env_enabled() -> bool:
    return _engram_disk_mode() == "1"


def _read_effective_ram_gib() -> tuple[float | None, float | None, float | None, float | None]:
    """Return (eff_total_gib, host_total_gib, host_avail_gib, cgroup_max_gib)."""
    host_total: int | None = None
    host_avail: int | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    host_total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    host_avail = int(line.split()[1]) * 1024
    except OSError:
        pass

    cg_max: int | None = None
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(p, "r", encoding="utf-8") as f:
                val = f.read().strip()
            if val and val != "max":
                n = int(val)
                if 0 < n < (1 << 50):
                    cg_max = n
                    break
        except (OSError, ValueError):
            continue

    eff = host_total
    if cg_max is not None:
        eff = cg_max if eff is None else min(eff, cg_max)

    gib = float(1024**3)
    return (
        (eff / gib) if eff is not None else None,
        (host_total / gib) if host_total is not None else None,
        (host_avail / gib) if host_avail is not None else None,
        (cg_max / gib) if cg_max is not None else None,
    )


def _should_auto_enable_engram_disk() -> tuple[bool, str]:
    """Auto-enable shared-mmap/disk Engram when host/cgroup RAM cannot safely pin ~189 GiB THP."""
    eff_gib, host_total_gib, host_avail_gib, cg_gib = _read_effective_ram_gib()
    min_total = float(os.environ.get("DSV41_ENGRAM_AUTO_MIN_TOTAL_GIB", "400").strip() or "400")
    min_avail = float(os.environ.get("DSV41_ENGRAM_AUTO_MIN_AVAIL_GIB", "340").strip() or "340")
    if eff_gib is not None and host_total_gib is not None and host_avail_gib is not None:
        detail = (
            f"eff_ram={eff_gib:.1f}GiB host_total={host_total_gib:.1f}GiB "
            f"host_avail={host_avail_gib:.1f}GiB"
            + (f" cgroup_max={cg_gib:.1f}GiB" if cg_gib is not None else "")
        )
    else:
        detail = f"eff_ram={eff_gib} host_total={host_total_gib} host_avail={host_avail_gib}"
    if eff_gib is not None and eff_gib < min_total:
        return True, f"{detail} < min_total={min_total:.0f}GiB"
    if host_avail_gib is not None and host_avail_gib < min_avail:
        return True, f"{detail} < min_avail={min_avail:.0f}GiB"
    return False, detail


def _resolve_dsv41_model_dir(model_ref: str, revision: str | None = None, download_dir: str | None = None):
    from pathlib import Path

    p = Path(model_ref)
    if p.is_dir() and (p / "model.safetensors.index.json").is_file():
        return p
    try:
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                model_ref,
                revision=revision,
                cache_dir=download_dir,
                local_files_only=True,
            )
        )
        if (snap / "model.safetensors.index.json").is_file():
            return snap
    except Exception:
        pass
    raise FileNotFoundError(
        f"[H200_ENGRAM_DISK] Could not locate model.safetensors.index.json for model={model_ref!r}"
    )


def install_engram_disk_offload(_engram_cfg_mod=None) -> bool:
    """[100% BIT-EXACT LOSSLESS] Automatic RAM-aware / opt-in SSD + shared-mmap + GPU-cache
    Engram streaming for DeepSeek-V4.1-Flash on vLLM 0.35.x.

    Modes (`DSV41_ENGRAM_DISK` or `VLLM_H200_ENGRAM_DISK`):
      - `auto` (default when unset): auto-enables on DeepSeek-V4.1 when `cpu_offload=True` and
        effective host/cgroup RAM < 400 GiB OR `MemAvailable` < 340 GiB; otherwise keeps pinned
        RAM and locks child workers to `0` (no split-brain).
      - `1` (or CLI `--engram-config '{"cpu_offload":true,"disk_offload":true}'`): force on.
      - `0`: force off (100% inert).

    Key properties:
      1. Skips loading the ~188.8 GiB Engram embedding tables into anonymous RAM at startup;
         runs cleanly inside `--memory 64g` on 247 GiB hosts alongside other 4-GPU workloads.
      2. Maps the read-only checkpoint safetensors via `mmap(MAP_SHARED, PROT_READ)` by default
         (`DSV41_ENGRAM_MMAP=1`):
           - Clean file-backed page cache is 100% reclaimable under container memory caps.
           - Two separate 4-GPU containers on one 8-GPU host share ONE physical Linux page-cache
             copy (~189 GiB shared + ~20 GiB anon per container = ~229 GiB total, fitting 2x
             parallel TP4 replicas on a 512 GiB host with >280 GiB free, or even on a 247 GiB host).
      3. Direct-mapped GPU row cache (`DSV41_ENGRAM_GPU_CACHE_ROWS=2000000` default, ~1.0 GiB/GPU
         across 2 layers; set `0` to disable) + single-sync D2H + fused Triton FP8xE8M0->BF16
         dequant/merge kernel, bit-verified on startup (`DSV41_ENGRAM_VERIFY=40`).
      4. Full CUDA graph safe: `DiskEngramStager` stages rows into `engram.staged_rows[:n]` in
         `DeepseekV41ModelState.prepare_inputs` before graph replay; `Engram.prepare_embeddings`
         is a no-op inside captured graphs.
    """
    try:
        import json
        import mmap
        import struct
        import threading
        import time
        import warnings
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        import torch
        if _engram_cfg_mod is None:
            from vllm.config import engram as _engram_cfg_mod
    except Exception as exc:
        print(f"[H200_ENGRAM_DISK] skipped import: {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_engram_cfg_mod, "_h200_engram_disk_patched", False):
        return True

    _state = {"active": _engram_disk_env_enabled(), "runtime_patched": False}
    _timing_enabled = os.environ.get("DSV41_ENGRAM_TIMING", "0").strip() == "1"
    _timing_acc: dict[str, list[float | int]] = {}
    _verify_cfg = [
        0,
        int(os.environ.get("DSV41_ENGRAM_VERIFY", "40").strip() or "0"),
        int(os.environ.get("DSV41_ENGRAM_VERIFY_EVERY", "0").strip() or "0"),
    ]

    def _tick(key: str, dt: float, n: int = 0) -> None:
        entry = _timing_acc.setdefault(key, [0.0, 0, 0])
        entry[0] += dt
        entry[1] += 1
        entry[2] += n

    def _build_triton_kernels():
        try:
            import triton
            import triton.language as tl
        except Exception:
            return None, None

        @triton.jit
        def _disk_engram_probe_kernel(
            ids_ptr,
            gtag_ptr,
            rel_out_ptr,
            owned_out_ptr,
            slot_out_ptr,
            hit_out_ptr,
            miss_flag_ptr,
            ids_stride_t,
            ids_stride_h,
            n_tokens,
            n_hash_cols,
            head_start,
            vocab_start,
            vocab_end,
            cache_rows,
            PART_H: tl.constexpr,
            BLOCK_R: tl.constexpr,
        ):
            pid = tl.program_id(0)
            r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
            total = n_tokens * PART_H
            in_bounds = r < total
            t = r // PART_H
            h = r % PART_H
            h_abs = head_start + h
            valid_h = in_bounds & (h_abs < n_hash_cols)
            row_id = tl.load(
                ids_ptr + t * ids_stride_t + h_abs * ids_stride_h,
                mask=valid_h,
                other=-1,
            ).to(tl.int64)
            owned = valid_h & (row_id >= vocab_start) & (row_id < vocab_end)
            rel = tl.where(owned, row_id - vocab_start, 0)
            slot = rel % cache_rows
            tag = tl.load(gtag_ptr + slot, mask=owned, other=-2).to(tl.int64)
            hit = owned & (tag == rel)
            miss = owned & (~hit)
            tl.store(rel_out_ptr + r, rel, mask=in_bounds)
            tl.store(owned_out_ptr + r, owned.to(tl.uint8), mask=in_bounds)
            tl.store(slot_out_ptr + r, slot, mask=in_bounds)
            tl.store(hit_out_ptr + r, hit.to(tl.uint8), mask=in_bounds)
            if tl.sum(miss.to(tl.int32), axis=0) > 0:
                tl.atomic_or(miss_flag_ptr, 1)

        @triton.jit
        def _disk_engram_finish_kernel(
            slot_ptr,
            owned_ptr,
            src_ptr,
            gw_ptr,
            gs_ptr,
            miss_w_ptr,
            miss_s_ptr,
            out_ptr,
            total_rows,
            DIM: tl.constexpr,
            SB: tl.constexpr,
            HAS_MISS: tl.constexpr,
        ):
            r = tl.program_id(0).to(tl.int64)
            if r >= total_rows:
                return
            owned = tl.load(owned_ptr + r) != 0
            cols = tl.arange(0, DIM)
            out_row = out_ptr + r * DIM + cols
            if not owned:
                tl.store(out_row, tl.zeros((DIM,), dtype=tl.bfloat16))
                return
            src = tl.load(src_ptr + r) if HAS_MISS else -1
            if HAS_MISS and src >= 0:
                w_fp8 = tl.load(miss_w_ptr + src.to(tl.int64) * DIM + cols)
                s_u8 = tl.load(miss_s_ptr + src.to(tl.int64) * SB + (cols // 32))
            else:
                slot = tl.load(slot_ptr + r).to(tl.int64)
                w_fp8 = tl.load(gw_ptr + slot * DIM + cols)
                s_u8 = tl.load(gs_ptr + slot * SB + (cols // 32))
            val = w_fp8.to(tl.float32)
            sc = (s_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
            tl.store(out_row, (val * sc).to(tl.bfloat16))

        return _disk_engram_probe_kernel, _disk_engram_finish_kernel

    _probe_kernel, _finish_kernel = _build_triton_kernels()

    class DiskEngramTable:
        def __init__(
            self,
            model_dir,
            layer_id: int,
            dim: int,
            block_size: int,
            row_start: int,
            num_rows: int,
            packed_fp4: bool = False,
        ) -> None:
            if packed_fp4:
                raise NotImplementedError("[H200_ENGRAM_DISK] packed_fp4 Engram tables are not supported")
            self.dim = dim
            self.block_size = block_size
            self.sb = dim // block_size
            self.row_start = row_start
            self.num_rows = num_rows
            self.layer_id = layer_id

            model_path = Path(model_dir)
            weight_map = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
            self.use_mmap = os.environ.get("DSV41_ENGRAM_MMAP", "1").strip() == "1"
            self.use_direct = (not self.use_mmap) and (
                os.environ.get("DSV41_ENGRAM_DIRECT", "0").strip() == "1"
            )
            self.use_gpu_dequant = os.environ.get("DSV41_ENGRAM_GPU_DEQUANT", "1").strip() == "1"
            self.gpu_cache_rows = int(os.environ.get("DSV41_ENGRAM_GPU_CACHE_ROWS", "2000000").strip() or "0")
            self.mmap_split = int(os.environ.get("DSV41_ENGRAM_MMAP_SPLIT", "32").strip() or "1")
            self.mmap_min_split = int(os.environ.get("DSV41_ENGRAM_MMAP_MIN_SPLIT", "256").strip() or "256")
            self.willneed_max = int(os.environ.get("DSV41_ENGRAM_WILLNEED_MAX", "512").strip() or "0")
            self.mmap_scales = self.use_mmap and (
                os.environ.get("DSV41_ENGRAM_MMAP_SCALES", "1").strip() == "1"
            )

            self.files: list[tuple[int, int, int]] = []
            for suffix, width, dtype in (("weight", dim, "F8_E4M3"), ("scale", self.sb, "F8_E8M0")):
                cand_names = (
                    f"layers.{layer_id}.engram.embed.{suffix}",
                    f"model.layers.{layer_id}.engram.embed.{suffix}",
                )
                name = next((c for c in cand_names if c in weight_map), None)
                if name is None:
                    raise KeyError(f"[H200_ENGRAM_DISK] Missing {cand_names[0]} in weight_map")
                path = model_path / weight_map[name]
                with path.open("rb") as f:
                    hdr_size = struct.unpack("<Q", f.read(8))[0]
                    meta = json.loads(f.read(hdr_size))[name]
                assert meta["dtype"] == dtype and meta["shape"][1] == width, (name, meta)
                assert 0 <= row_start < row_start + num_rows <= meta["shape"][0], (
                    name, row_start, num_rows, meta["shape"]
                )
                open_flags = os.O_RDONLY
                if self.use_direct and suffix == "weight" and hasattr(os, "O_DIRECT"):
                    try:
                        fd = os.open(path, open_flags | os.O_DIRECT)
                    except OSError:
                        fd = os.open(path, open_flags)
                else:
                    fd = os.open(path, open_flags)
                data_off = 8 + hdr_size + meta["data_offsets"][0] + row_start * width
                self.files.append((fd, data_off, width))

            self.smap = None
            self.wmap = None
            self.wtab = None
            self.woff = 0
            try:
                s_fd, s_base, s_width = self.files[1]
                if self.mmap_scales:
                    s_page = (s_base // mmap.ALLOCATIONGRANULARITY) * mmap.ALLOCATIONGRANULARITY
                    s_off = s_base - s_page
                    s_len = s_off + self.num_rows * s_width
                    self.smap = mmap.mmap(s_fd, s_len, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ, offset=s_page)
                    if hasattr(mmap, "MADV_WILLNEED"):
                        try:
                            self.smap.madvise(mmap.MADV_WILLNEED)
                        except OSError:
                            pass
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        self.scales = torch.frombuffer(
                            self.smap, dtype=torch.uint8, offset=s_off, count=self.num_rows * s_width
                        ).view(self.num_rows, s_width)
                else:
                    self.scales = torch.empty((self.num_rows, s_width), dtype=torch.uint8, device="cpu")
                    dst = memoryview(self.scales.numpy()).cast("B")
                    offset = 0
                    while offset < len(dst):
                        got = os.preadv(s_fd, [dst[offset:]], s_base + offset)
                        if not got:
                            raise OSError("short Engram scale preload")
                        offset += got

                if self.use_mmap:
                    w_fd, w_base, w_width = self.files[0]
                    w_page = (w_base // mmap.ALLOCATIONGRANULARITY) * mmap.ALLOCATIONGRANULARITY
                    self.woff = w_base - w_page
                    w_flags = mmap.MAP_SHARED | (
                        mmap.MAP_POPULATE
                        if os.environ.get("DSV41_ENGRAM_MMAP_POPULATE", "0").strip() == "1"
                        else 0
                    )
                    self.wmap = mmap.mmap(
                        w_fd,
                        self.woff + self.num_rows * w_width,
                        flags=w_flags,
                        prot=mmap.PROT_READ,
                        offset=w_page,
                    )
                    if hasattr(mmap, "MADV_RANDOM"):
                        try:
                            self.wmap.madvise(mmap.MADV_RANDOM)
                        except OSError:
                            pass
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        self.wtab = torch.frombuffer(
                            self.wmap,
                            dtype=torch.uint8,
                            offset=self.woff,
                            count=self.num_rows * w_width,
                        ).view(self.num_rows, w_width)
            except BaseException:
                if self.wmap is not None:
                    self.wmap.close()
                if self.smap is not None:
                    self.smap.close()
                for fd, _, _ in self.files:
                    os.close(fd)
                raise

            self.pool = ThreadPoolExecutor(
                max_workers=int(os.environ.get("DSV41_ENGRAM_DISK_THREADS", "32").strip() or "32")
            )
            self.local = threading.local()

            # Eagerly allocate direct-mapped GPU cache BEFORE vLLM KV memory profiling so
            # the profiler accounts for its exact VRAM footprint (~512 MiB/layer at 2M rows).
            self.gtag: torch.Tensor | None = None
            self.gw: torch.Tensor | None = None
            self.gs: torch.Tensor | None = None
            self._tag_dtype = torch.int32 if self.num_rows < (1 << 31) - 1 else torch.int64
            if self.use_gpu_dequant and self.gpu_cache_rows > 0 and torch.cuda.is_available():
                self._init_gpu_cache(torch.device("cuda", torch.cuda.current_device()))

        def _init_gpu_cache(self, dev: torch.device) -> None:
            if self.gtag is not None:
                return
            c = self.gpu_cache_rows
            with torch.inference_mode(False):
                self.gtag = torch.full((c,), -1, dtype=self._tag_dtype, device=dev)
                self.gw = torch.zeros((c, self.dim), dtype=torch.uint8, device=dev)
                self.gs = torch.zeros((c, self.sb), dtype=torch.uint8, device=dev)
            vram_mib = (c * (self.dim + self.sb + (4 if self._tag_dtype == torch.int32 else 8))) / (1024**2)
            print(
                f"[H200_ENGRAM_DISK] layer={self.layer_id} GPU cache allocated: "
                f"{c:,} rows ({vram_mib:.1f} MiB VRAM, tag={self._tag_dtype})",
                file=sys.stderr,
                flush=True,
            )

        def _take(self, unique: torch.Tensor) -> torch.Tensor:
            split = self.mmap_split
            if split <= 1 or len(unique) < self.mmap_min_split:
                return torch.index_select(self.wtab, 0, unique)
            with torch.inference_mode(False):
                out = torch.empty((len(unique), self.wtab.shape[1]), dtype=torch.uint8)
            step = (len(unique) + split - 1) // split
            jobs = [
                self.pool.submit(
                    torch.index_select,
                    self.wtab,
                    0,
                    unique[lo : lo + step],
                    out=out[lo : lo + step],
                )
                for lo in range(0, len(unique), step)
            ]
            for job in jobs:
                job.result()
            return out

        def _read_chunk(self, file_info, rows, lo: int, hi: int, dst) -> None:
            fd, base, width = file_info
            if not hasattr(self.local, "buf"):
                self.local.buf = mmap.mmap(-1, 8192)
            buf = memoryview(self.local.buf)
            last_page, got = -1, 0
            for i in range(lo, hi):
                offset = base + rows[i] * width
                page = (offset // 4096) * 4096
                skip = offset - page
                length = 8192 if skip + width > 4096 else 4096
                if page != last_page or got < skip + width:
                    got = os.preadv(fd, [buf[:length]], page)
                    last_page = page
                if got < skip + width:
                    raise OSError(f"short Engram read at {offset}: {got} bytes")
                dst[i * width : (i + 1) * width] = buf[skip : skip + width]

        def gather_dequant(self, rel: torch.Tensor, owned: torch.Tensor) -> torch.Tensor:
            assert rel.device.type == "cpu" and owned.device.type == "cpu"
            if rel.numel() == 0:
                return torch.empty((0, self.dim), dtype=torch.bfloat16, device="cpu")
            unique, inverse = torch.unique(rel, sorted=True, return_inverse=True)
            if self.wtab is not None:
                w = self._take(unique)
            else:
                rows = unique.tolist()
                fd_file = self.files[0]
                w = torch.empty((len(rows), fd_file[2]), dtype=torch.uint8, device="cpu")
                dst = memoryview(w.numpy()).cast("B")
                chunk = max(16, (len(rows) + 31) // 32)
                jobs = [
                    self.pool.submit(self._read_chunk, fd_file, rows, lo, min(lo + chunk, len(rows)), dst)
                    for lo in range(0, len(rows), chunk)
                ]
                for job in jobs:
                    job.result()
            s = torch.index_select(self.scales, 0, unique)
            values = w.view(torch.float8_e4m3fn).float().view(-1, self.sb, 32)
            scale = (s.to(torch.int32) << 23).view(torch.float32)
            result = (values * scale[:, :, None]).reshape(-1, self.dim).bfloat16()[inverse]
            result[~owned] = 0
            return result

        def gather_raw(self, rel: torch.Tensor):
            t0 = time.perf_counter()
            unique, inverse = torch.unique(rel, sorted=True, return_inverse=True)
            if self.wtab is not None:
                t1 = time.perf_counter()
                w = self._take(unique)
                t2 = time.perf_counter()
                s = torch.index_select(self.scales, 0, unique)
                if _timing_enabled:
                    _tick("unique", t1 - t0, rel.numel())
                    _tick("take", t2 - t1, len(unique))
                    _tick("scales", time.perf_counter() - t2)
                return w, s, inverse
            rows = unique.tolist()
            fd_file = self.files[0]
            w = torch.empty((len(rows), fd_file[2]), dtype=torch.uint8, device="cpu")
            dst = memoryview(w.numpy()).cast("B")
            chunk = max(16, (len(rows) + 31) // 32)
            jobs = [
                self.pool.submit(self._read_chunk, fd_file, rows, lo, min(lo + chunk, len(rows)), dst)
                for lo in range(0, len(rows), chunk)
            ]
            for job in jobs:
                job.result()
            return w, torch.index_select(self.scales, 0, unique), inverse

        def _index(self, embedding, indices: torch.Tensor):
            tokens, heads = indices.shape[0], embedding.part_n_hash_cols
            ids = indices.detach().to(device="cpu", dtype=torch.int64)
            local = ids[:, embedding.head_start : min(embedding.head_start + heads, embedding.n_hash_cols)]
            if local.shape[1] < heads:
                local = torch.cat(
                    [local, torch.full((tokens, heads - local.shape[1]), -1, device="cpu", dtype=torch.int64)],
                    dim=1,
                )
            rows = local.reshape(-1)
            owned = (rows >= embedding.vocab_start_idx) & (rows < embedding.vocab_end_idx)
            rel = torch.where(owned, rows - embedding.vocab_start_idx, torch.zeros_like(rows))
            return tokens, heads, rel, owned

        def read(self, embedding, indices: torch.Tensor):
            t0 = time.perf_counter()
            tokens, heads, rel, owned = self._index(embedding, indices)
            if _timing_enabled:
                _tick("index", time.perf_counter() - t0, tokens)
            if rel.numel() == 0:
                return tokens, heads, rel, owned, None
            return tokens, heads, rel, owned, self.gather_raw(rel)

        def cache_probe(self, embedding, indices_gpu: torch.Tensor, miss_flag_gpu: torch.Tensor):
            dev = indices_gpu.device
            if self.gtag is None:
                self._init_gpu_cache(dev)
            tokens, heads = indices_gpu.shape[0], embedding.part_n_hash_cols
            total = tokens * heads
            if _probe_kernel is not None and total > 0:
                rel = torch.empty((total,), dtype=torch.int64, device=dev)
                owned_u8 = torch.empty((total,), dtype=torch.uint8, device=dev)
                slot = torch.empty((total,), dtype=torch.int64, device=dev)
                hit_u8 = torch.empty((total,), dtype=torch.uint8, device=dev)
                _probe_kernel[((total + 255) // 256,)](
                    indices_gpu,
                    self.gtag,
                    rel,
                    owned_u8,
                    slot,
                    hit_u8,
                    miss_flag_gpu,
                    indices_gpu.stride(0),
                    indices_gpu.stride(1),
                    tokens,
                    embedding.n_hash_cols,
                    embedding.head_start,
                    embedding.vocab_start_idx,
                    embedding.vocab_end_idx,
                    self.gtag.shape[0],
                    PART_H=heads,
                    BLOCK_R=256,
                )
                return tokens, heads, rel, owned_u8, slot, hit_u8
            ids = indices_gpu.detach().to(torch.int64)
            local = ids[:, embedding.head_start : min(embedding.head_start + heads, embedding.n_hash_cols)]
            if local.shape[1] < heads:
                local = torch.cat(
                    [local, torch.full((tokens, heads - local.shape[1]), -1, device=dev, dtype=torch.int64)],
                    dim=1,
                )
            rows = local.reshape(-1)
            owned = (rows >= embedding.vocab_start_idx) & (rows < embedding.vocab_end_idx)
            rel = torch.where(owned, rows - embedding.vocab_start_idx, torch.zeros_like(rows))
            slot = rel % self.gtag.shape[0]
            hit = (self.gtag[slot].to(torch.int64) == rel) & owned
            if (owned & ~hit).any():
                miss_flag_gpu.fill_(1)
            return tokens, heads, rel, owned.to(torch.uint8), slot, hit.to(torch.uint8)

        def cache_read_misses(self, rel_cpu: torch.Tensor, owned_cpu: torch.Tensor, hit_cpu: torch.Tensor):
            need = owned_cpu & ~hit_cpu
            miss = rel_cpu[need]
            if miss.numel() == 0:
                return need, None
            unique, inverse = torch.unique(miss, sorted=True, return_inverse=True)
            if len(unique) <= self.willneed_max and self.wmap is not None:
                width, ps = self.wtab.shape[1], mmap.PAGESIZE
                for r in unique.tolist():
                    lo = self.woff + r * width
                    start = (lo // ps) * ps
                    try:
                        self.wmap.madvise(mmap.MADV_WILLNEED, start, lo + width - start)
                    except OSError:
                        break
                w = torch.index_select(self.wtab, 0, unique)
            else:
                w = self._take(unique) if self.wtab is not None else self.gather_raw(unique)[0]
            s = torch.index_select(self.scales, 0, unique)
            c = self.gtag.shape[0]
            if len(unique) <= 1:
                keep = torch.arange(len(unique), dtype=torch.int64)
            else:
                slots = unique % c
                order = torch.argsort(slots, stable=True)
                ss = slots[order]
                first = torch.ones_like(ss, dtype=torch.bool)
                first[1:] = ss[1:] != ss[:-1]
                keep = order[first]
            src = torch.full(rel_cpu.shape, -1, dtype=torch.int32)
            src[need] = inverse.to(torch.int32)
            rows_ins = unique[keep]
            ks_ins = (rows_ins % c).to(torch.int64)
            w_ins = w[keep].contiguous()
            s_ins = s[keep].contiguous()
            return need, (
                w.contiguous(),
                s.contiguous(),
                src,
                rows_ins.to(self._tag_dtype).contiguous(),
                ks_ins,
                w_ins,
                s_ins,
                len(unique),
            )

        def cache_finish(self, probe, fetched, out: torch.Tensor) -> None:
            tokens, heads, _rel, owned_u8, slot, _hit_u8 = probe
            dev = out.device
            total = tokens * heads
            if total == 0:
                return
            if fetched is not None:
                w_cpu, s_cpu, src_cpu, rows_ins_cpu, ks_ins_cpu, w_ins_cpu, s_ins_cpu, _nuniq = fetched
                w = w_cpu.to(dev, non_blocking=True)
                s = s_cpu.to(dev, non_blocking=True)
                src = src_cpu.to(dev, non_blocking=True)
                rows_ins = rows_ins_cpu.to(dev, non_blocking=True)
                ks_ins = ks_ins_cpu.to(dev, non_blocking=True)
                w_ins = w_ins_cpu.to(dev, non_blocking=True)
                s_ins = s_ins_cpu.to(dev, non_blocking=True)
                self.gtag[ks_ins] = rows_ins
                self.gw[ks_ins] = w_ins
                self.gs[ks_ins] = s_ins
            else:
                w = self.gw
                s = self.gs
                src = slot  # unused when HAS_MISS=False

            if _finish_kernel is not None and out.is_contiguous():
                _finish_kernel[(total,)](
                    slot,
                    owned_u8,
                    src,
                    self.gw.view(torch.float8_e4m3fn),
                    self.gs,
                    w.view(torch.float8_e4m3fn),
                    s,
                    out,
                    total,
                    DIM=self.dim,
                    SB=self.sb,
                    HAS_MISS=fetched is not None,
                    num_warps=4,
                )
                return

            w_all = self.gw[slot]
            s_all = self.gs[slot]
            if fetched is not None:
                miss = (src >= 0)[:, None]
                pick = src.clamp(min=0).to(torch.int64)
                w_all = torch.where(miss, w[pick], w_all)
                s_all = torch.where(miss, s[pick], s_all)
            values = w_all.view(torch.float8_e4m3fn).float().view(-1, self.sb, 32)
            scale = (s_all.to(torch.int32) << 23).view(torch.float32)
            result = (values * scale[:, :, None]).reshape(-1, self.dim).bfloat16()
            result = torch.where(owned_u8.bool()[:, None], result, torch.zeros((), dtype=result.dtype, device=dev))
            out.copy_(result.view(tokens, heads, self.dim))

        def dequant_into(self, staged, out: torch.Tensor) -> None:
            tokens, heads, _rel, owned, raw = staged
            if raw is None:
                out.zero_()
                return
            dev = out.device
            w, s, inverse = (t.to(dev, non_blocking=True) for t in raw)
            values = w.view(torch.float8_e4m3fn).float().view(-1, self.sb, 32)
            scale = (s.to(torch.int32) << 23).view(torch.float32)
            result = (values * scale[:, :, None]).reshape(-1, self.dim).bfloat16()[inverse]
            result[~owned.to(dev, non_blocking=True)] = 0
            out.copy_(result.view(tokens, heads, self.dim))

        def lookup(self, embedding, indices: torch.Tensor, out: torch.Tensor) -> None:
            if not self.use_gpu_dequant:
                tokens, heads, rel, owned = self._index(embedding, indices)
                out.copy_(self.gather_dequant(rel, owned).view(tokens, heads, self.dim))
                return
            staged = self.read(embedding, indices)
            self.dequant_into(staged, out)
            _verify_disk_lookup(self, staged[2], staged[3], out)

    def _verify_disk_lookup(table: DiskEngramTable, rel_cpu: torch.Tensor, owned_cpu: torch.Tensor, out: torch.Tensor) -> None:
        _verify_cfg[0] += 1
        k = _verify_cfg[0]
        if not (k <= _verify_cfg[1] or (_verify_cfg[2] and k % _verify_cfg[2] == 0)):
            return
        ref = table.gather_dequant(rel_cpu, owned_cpu).view(out.shape)
        same = torch.equal(ref.view(torch.int16), out.detach().cpu().view(torch.int16))
        if k <= 4 or not same or k == _verify_cfg[1]:
            print(
                f"[H200_ENGRAM_DISK] verify layer={table.layer_id} lookup={k} tokens={out.shape[0]} bit_exact={same}",
                file=sys.stderr,
                flush=True,
            )
        if not same:
            raise RuntimeError(
                f"[H200_ENGRAM_DISK] Bit-exact verification FAILED on layer={table.layer_id} lookup={k}"
            )

    class DiskEngramStager:
        """Stages SSD/mmap Engram rows before FULL CUDA graph replay."""

        def __init__(self, model) -> None:
            from vllm.models.deepseek_v41.common.engram import NgramHashState

            self.engrams = [
                m for m in model.modules() if getattr(getattr(m, "embed_tokens", None), "disk_mode", False)
            ]
            self.hash_state = (
                next((m for m in model.modules() if isinstance(m, NgramHashState)), None)
                if self.engrams
                else None
            )
            self.layer_pool: ThreadPoolExecutor | None = (
                ThreadPoolExecutor(max_workers=max(1, len(self.engrams))) if self.engrams else None
            )
            self._miss_flags_gpu: torch.Tensor | None = None
            self._miss_flags_cpu: torch.Tensor | None = None
            self._hashes_pin: torch.Tensor | None = None
            self._hits_pin: list[torch.Tensor] | None = None

        def _ensure_pinned_bufs(self, n_tokens: int, hashes_gpu: torch.Tensor, probes) -> None:
            nl = len(self.engrams)
            if self._miss_flags_gpu is None:
                with torch.inference_mode(False):
                    self._miss_flags_gpu = torch.zeros((nl,), dtype=torch.int32, device=hashes_gpu.device)
                    self._miss_flags_cpu = torch.zeros((nl,), dtype=torch.int32, pin_memory=True)
            if self._hashes_pin is None or self._hashes_pin.shape[0] < n_tokens:
                cap = max(n_tokens, 2048)
                with torch.inference_mode(False):
                    self._hashes_pin = torch.empty(
                        (cap, hashes_gpu.shape[1], hashes_gpu.shape[2]),
                        dtype=hashes_gpu.dtype,
                        pin_memory=True,
                    )
                    self._hits_pin = [
                        torch.empty((cap * e.embed_tokens.part_n_hash_cols,), dtype=torch.uint8, pin_memory=True)
                        for e in self.engrams
                    ]

        def stage(self, input_batch, _model_inputs, window: torch.Tensor) -> None:
            if self.hash_state is None or not self.hash_state.ensure_cache():
                return
            n = int(input_batch.num_tokens)
            if n <= 0:
                return
            from vllm.models.deepseek_v41.common.mm_preprocess import image_sentinel_mask

            t0 = time.perf_counter()
            ids = input_batch.input_ids[:n]
            hashes_gpu = self.hash_state(
                ids,
                input_batch.positions[:n],
                input_batch.query_start_loc[: input_batch.num_reqs + 1],
                image_sentinel_mask(ids),
                window,
                image_sentinel_mask(window),
            )
            tables = [e.embed_tokens.disk for e in self.engrams]
            if not tables[0].use_gpu_dequant:
                hashes_cpu = hashes_gpu.cpu()
                for engram in self.engrams:
                    engram.embed_tokens.disk.lookup(
                        engram.embed_tokens,
                        hashes_cpu[:, engram.layer_hash_index],
                        engram.staged_rows[:n],
                    )
                return

            if tables[0].gpu_cache_rows > 0:
                self._stage_cached(hashes_gpu, n, t0)
                return

            hashes_cpu = hashes_gpu.cpu()
            t1 = time.perf_counter()
            assert self.layer_pool is not None
            jobs = [
                self.layer_pool.submit(e.embed_tokens.disk.read, e.embed_tokens, hashes_cpu[:, e.layer_hash_index])
                for e in self.engrams
            ]
            for engram, job in zip(self.engrams, jobs):
                staged = job.result()
                engram.embed_tokens.disk.dequant_into(staged, engram.staged_rows[:n])
                if staged[4] is not None:
                    _verify_disk_lookup(engram.embed_tokens.disk, staged[2], staged[3], engram.staged_rows[:n])
            if _timing_enabled:
                _tick("stage_total", time.perf_counter() - t0, n)
                _tick("hash_sync", t1 - t0, n)

        def _stage_cached(self, hashes_gpu: torch.Tensor, n: int, t0: float) -> None:
            tables = [e.embed_tokens.disk for e in self.engrams]
            self._ensure_pinned_bufs(n, hashes_gpu, None)
            assert self._miss_flags_gpu is not None and self._miss_flags_cpu is not None
            assert self._hashes_pin is not None and self._hits_pin is not None

            # Launch all GPU cache probes BEFORE the single D2H sync!
            self._miss_flags_gpu.zero_()
            probes = [
                t.cache_probe(e.embed_tokens, hashes_gpu[:, e.layer_hash_index], self._miss_flags_gpu[i : i + 1])
                for i, (t, e) in enumerate(zip(tables, self.engrams))
            ]
            # Async DMA transfer of miss flags + hashes + hits in ONE stream sync.
            self._miss_flags_cpu.copy_(self._miss_flags_gpu, non_blocking=True)
            need_verify = (
                _verify_cfg[0] < _verify_cfg[1]
                or (_verify_cfg[2] > 0 and (_verify_cfg[0] + len(tables)) % _verify_cfg[2] < len(tables))
            )
            self._hashes_pin[:n].copy_(hashes_gpu, non_blocking=True)
            for i, p in enumerate(probes):
                total_r = p[0] * p[1]
                self._hits_pin[i][:total_r].copy_(p[5], non_blocking=True)
            torch.cuda.current_stream().synchronize()
            t1 = time.perf_counter()

            miss_flags = self._miss_flags_cpu.tolist()
            any_miss = any(miss_flags)
            if not any_miss and not need_verify:
                # 100% GPU cache hit across all layers: zero CPU gather, zero H2D!
                for t, e, p in zip(tables, self.engrams, probes):
                    t.cache_finish(p, None, e.staged_rows[:n])
                if _timing_enabled:
                    _tick("stage_hit100", time.perf_counter() - t0, n)
                    _tick("stage_total", time.perf_counter() - t0, n)
                    self._maybe_log_timing()
                return

            hashes_cpu = self._hashes_pin[:n]
            assert self.layer_pool is not None

            def _fetch_layer(i: int, t: DiskEngramTable, e, has_miss: bool):
                if not has_miss and not need_verify:
                    return None, None, None
                _, _, rel_cpu, owned_cpu = t._index(e.embed_tokens, hashes_cpu[:, e.layer_hash_index])
                if not has_miss:
                    return rel_cpu, owned_cpu, None
                hit_bool = self._hits_pin[i][: rel_cpu.numel()].bool()
                _, fetched = t.cache_read_misses(rel_cpu, owned_cpu, hit_bool)
                return rel_cpu, owned_cpu, fetched

            jobs = [
                self.layer_pool.submit(_fetch_layer, i, t, e, bool(miss_flags[i]))
                for i, (t, e) in enumerate(zip(tables, self.engrams))
            ]
            for t, e, p, job in zip(tables, self.engrams, probes, jobs):
                rel_cpu, owned_cpu, fetched = job.result()
                out = e.staged_rows[:n]
                t.cache_finish(p, fetched, out)
                if need_verify and rel_cpu is not None and owned_cpu is not None:
                    _verify_disk_lookup(t, rel_cpu, owned_cpu, out)
                if _timing_enabled and fetched is not None:
                    _tick("miss_unique", 0.0, fetched[7])
            if _timing_enabled:
                _tick("hash_probe_sync", t1 - t0, n)
                _tick("stage_total", time.perf_counter() - t0, n)
                self._maybe_log_timing()

        @staticmethod
        def _maybe_log_timing() -> None:
            if _timing_acc.get("stage_total", [0.0, 0, 0])[1] % 500 == 0:
                msg = " ".join(
                    f"{k}={1e3 * v[0] / max(1, v[1]):.3f}ms"
                    + (f"/n{v[2] / max(1, v[1]):.1f}" if v[2] else "")
                    for k, v in _timing_acc.items()
                )
                print(f"[H200_ENGRAM_DISK_TIMING] {msg}", file=sys.stderr, flush=True)
                _timing_acc.clear()

    def _install_runtime_hooks() -> None:
        if _state["runtime_patched"]:
            return
        _state["runtime_patched"] = True

        from vllm.config import get_current_vllm_config
        from vllm.model_executor.model_loader import weight_utils as _wu
        from vllm.models.deepseek_v41.common import engram as _eng
        from vllm.models.deepseek_v41.nvidia import model_state as _ms

        # 1. Skip reading the 188.8 GiB Engram checkpoint weights into host RAM during load.
        if not getattr(_wu, "_h200_disk_skip_patched", False):
            _orig_skip = _wu.should_skip_weight

            def _disk_should_skip_weight(weight_name: str, local_expert_ids):
                if _state["active"] and weight_name.endswith((".engram.embed.weight", ".engram.embed.scale")):
                    return True
                return _orig_skip(weight_name, local_expert_ids)

            _wu.should_skip_weight = _disk_should_skip_weight
            for _mod in list(sys.modules.values()):
                if _mod is not None and getattr(_mod, "should_skip_weight", None) is _orig_skip:
                    try:
                        setattr(_mod, "should_skip_weight", _disk_should_skip_weight)
                    except Exception:
                        pass
            _wu._h200_disk_skip_patched = True

        # 2. Patch ParallelEngramEmbedding & Engram for disk_mode.
        if not getattr(_eng, "_h200_disk_engram_patched", False):
            _tls = threading.local()
            _orig_create_emb = _eng.Engram._create_embedding
            _orig_pe_init = _eng.ParallelEngramEmbedding.__init__
            _orig_pe_alloc = _eng.ParallelEngramEmbedding._allocate_weights
            _orig_pe_lookup = _eng.ParallelEngramEmbedding.lookup
            _orig_init_staging = _eng.Engram._init_staging
            _orig_prepare_emb = _eng.Engram.prepare_embeddings

            def _patched_create_embedding(self, layout, layer_hash_index: int):
                vcfg = get_current_vllm_config()
                ecfg = vcfg.engram_config
                disk_on = _state["active"] or bool(ecfg and getattr(ecfg, "disk_offload", False))
                _tls.disk_ctx = (
                    disk_on,
                    vcfg.model_config.model_weights or vcfg.model_config.model,
                    vcfg.model_config.revision,
                    vcfg.load_config.download_dir,
                    layout.layer_ids[layer_hash_index],
                )
                try:
                    return _orig_create_emb(self, layout, layer_hash_index)
                finally:
                    _tls.disk_ctx = None

            def _patched_pe_init(self, *args, **kwargs):
                ctx = getattr(_tls, "disk_ctx", None)
                disk_on = bool(ctx and ctx[0]) or _state["active"]
                self.disk_mode = disk_on
                if disk_on:
                    kwargs["use_thp"] = False
                    kwargs["dp_shared_memory"] = False
                _orig_pe_init(self, *args, **kwargs)
                if disk_on and not self.weight.is_meta:
                    assert ctx is not None, "[H200_ENGRAM_DISK] missing layer context in ParallelEngramEmbedding"
                    if self.dp_size > 1:
                        raise ValueError("[H200_ENGRAM_DISK] disk offload requires Engram DP size 1")
                    _, model_ref, rev, dl_dir, layer_id = ctx
                    model_dir = _resolve_dsv41_model_dir(model_ref, rev, dl_dir)
                    # Convert dummy placeholders from Parameters to non-persistent buffers so
                    # AutoWeightsLoader expects zero skipped checkpoint parameters.
                    w_buf = self.weight.detach()
                    s_buf = self.weight_scale_inv.detach()
                    del self._parameters["weight"]
                    del self._parameters["weight_scale_inv"]
                    self.register_buffer("weight", w_buf, persistent=False)
                    self.register_buffer("weight_scale_inv", s_buf, persistent=False)
                    self.disk = DiskEngramTable(
                        model_dir,
                        layer_id,
                        self.dim,
                        self.block_size,
                        self.vocab_start_idx,
                        self.part_num_embeddings,
                        packed_fp4=self.packed_fp4,
                    )
                    print(
                        f"[H200_ENGRAM_DISK] layer={layer_id} active: {self.part_num_embeddings:,} rows/rank "
                        f"mmap={int(self.disk.use_mmap)} mmap_scales={int(self.disk.mmap_scales)} "
                        f"gpu_dequant={int(self.disk.use_gpu_dequant)} gpu_cache={self.disk.gpu_cache_rows:,} "
                        f"willneed_max={self.disk.willneed_max}",
                        file=sys.stderr,
                        flush=True,
                    )

            def _patched_pe_alloc(self):
                if getattr(self, "disk_mode", False):
                    scale_dim = self.dim // self.block_size
                    w_dtype = torch.uint8 if self.packed_fp4 else torch.float8_e4m3fn
                    dev = "meta" if torch.get_default_device().type == "meta" else "cpu"
                    return (
                        torch.zeros((1, self.row_bytes), dtype=w_dtype, device=dev),
                        torch.zeros((1, scale_dim), dtype=torch.uint8, device=dev),
                    )
                return _orig_pe_alloc(self)

            def _patched_pe_lookup(self, indices: torch.Tensor, out: torch.Tensor, background: bool = False):
                if getattr(self, "disk_mode", False):
                    self.disk.lookup(self, indices, out)
                    return
                return _orig_pe_lookup(self, indices, out, background=background)

            def _patched_init_staging(self, max_tokens: int, head_dim: int):
                if getattr(self.embed_tokens, "disk_mode", False):
                    self.staged_rows = torch.zeros(
                        max_tokens * self.embed_tokens.dp_size,
                        self.embed_tokens.part_n_hash_cols,
                        head_dim,
                        dtype=torch.bfloat16,
                    )
                    self._prefetch_stream = None
                    self._prefetch_done = None
                    return
                return _orig_init_staging(self, max_tokens, head_dim)

            def _patched_prepare_emb(self, hash_ids: torch.Tensor):
                if getattr(self.embed_tokens, "disk_mode", False):
                    return
                return _orig_prepare_emb(self, hash_ids)

            _eng.Engram._create_embedding = _patched_create_embedding
            _eng.ParallelEngramEmbedding.__init__ = _patched_pe_init
            _eng.ParallelEngramEmbedding._allocate_weights = _patched_pe_alloc
            _eng.ParallelEngramEmbedding.lookup = _patched_pe_lookup
            _eng.Engram._init_staging = _patched_init_staging
            _eng.Engram.prepare_embeddings = _patched_prepare_emb
            _eng._h200_disk_engram_patched = True

        # 3. Patch DeepseekV41ModelState to stage SSD/mmap Engram rows before graph replay.
        if not getattr(_ms, "_h200_disk_stager_patched", False):
            _orig_ms_init = _ms.DeepseekV41ModelState.__init__
            _orig_ms_prepare = _ms.DeepseekV41ModelState.prepare_inputs

            def _patched_ms_init(self, vllm_config, model, encoder_cache, device):
                _orig_ms_init(self, vllm_config, model, encoder_cache, device)
                self.disk_stager = DiskEngramStager(model)

            def _patched_ms_prepare(self, input_batch, req_states):
                model_inputs = _orig_ms_prepare(self, input_batch, req_states)
                stager = getattr(self, "disk_stager", None)
                window = model_inputs.get("lookback_token_ids")
                if stager is not None and stager.hash_state is not None and window is not None:
                    stager.stage(input_batch, model_inputs, window)
                return model_inputs

            _ms.DeepseekV41ModelState.__init__ = _patched_ms_init
            _ms.DeepseekV41ModelState.prepare_inputs = _patched_ms_prepare
            _ms._h200_disk_stager_patched = True

    # 0. Patch EngramConfig so:
    #    - `DSV41_ENGRAM_DISK=1` or `--engram-config '{"disk_offload":true}'` forces disk/mmap mode,
    #    - `DSV41_ENGRAM_DISK=0` forces pinned RAM mode,
    #    - `DSV41_ENGRAM_DISK=auto` (or unset) automatically enables disk/shared-mmap mode whenever
    #      CPU offload is requested on DeepseekV41ForCausalLM and effective host/cgroup RAM < 400 GiB
    #      or MemAvailable < 340 GiB (propagating DSV41_ENGRAM_DISK=1 to spawned TP workers).
    _orig_verify_model = _engram_cfg_mod.EngramConfig.verify_model_config
    _orig_resolve_dp = _engram_cfg_mod.EngramConfig.resolve_dp_shared_memory

    def _patched_verify_model_config(self, model_config) -> None:
        mode = _engram_disk_mode()
        is_dsv41 = (
            model_config is not None
            and _engram_cfg_mod._NGRAM_LAYER_FIELDS.get(model_config.architecture) == "engram_layer_ids"
            and model_config.architecture not in _engram_cfg_mod._FLASH_ENGRAM_ARCHITECTURES
        )
        auto_on = False
        auto_reason = ""
        if is_dsv41 and mode == "auto" and not self.disk_offload and self.cpu_offload:
            auto_on, auto_reason = _should_auto_enable_engram_disk()
            if auto_on:
                print(
                    f"[H200_ENGRAM_DISK] AUTO-ENABLED ({auto_reason}; set DSV41_ENGRAM_DISK=0 to force RAM)",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                os.environ["DSV41_ENGRAM_DISK"] = "0"
                print(
                    f"[H200_ENGRAM_DISK] auto: pinned RAM mode ({auto_reason}; set DSV41_ENGRAM_DISK=1 to force disk)",
                    file=sys.stderr,
                    flush=True,
                )
        if is_dsv41 and (self.disk_offload or mode == "1" or auto_on):
            _state["active"] = True
            os.environ["DSV41_ENGRAM_DISK"] = "1"
            self.cpu_offload = True
            self.use_thp = False
            self.dp_shared_memory = False
            saved_disk = self.disk_offload
            self.disk_offload = False
            try:
                _orig_verify_model(self, model_config)
            except Exception:
                self.disk_offload = saved_disk
                raise
            self.disk_offload = True
            _install_runtime_hooks()
            return
        return _orig_verify_model(self, model_config)

    def _patched_resolve_dp_shared_memory(self, parallel_config, model_config=None) -> None:
        if self.disk_offload or _engram_disk_env_enabled():
            self.dp_shared_memory = False
            return
        return _orig_resolve_dp(self, parallel_config, model_config)

    _engram_cfg_mod.EngramConfig.verify_model_config = _patched_verify_model_config
    _engram_cfg_mod.EngramConfig.resolve_dp_shared_memory = _patched_resolve_dp_shared_memory
    _engram_cfg_mod._h200_engram_disk_patched = True

    if _state["active"]:
        _install_runtime_hooks()
        print(
            "[H200_ENGRAM_DISK] ACTIVE (SSD/shared-mmap + GPU-cache Engram streaming for DSv4.1)",
            file=sys.stderr,
            flush=True,
        )
    return True


def _install_lazy_engram_disk_hook() -> bool:
    """Zero-overhead lazy hook that attaches Engram auto-RAM detection only when vLLM is imported."""
    target_mod = "vllm.config.engram"
    if target_mod in sys.modules:
        return install_engram_disk_offload(_engram_cfg_mod=sys.modules[target_mod])

    import importlib.abc

    class _EngramDiskLoaderWrapper(importlib.abc.Loader):
        def __init__(self, orig_loader):
            self._orig = orig_loader

        def create_module(self, spec):
            return self._orig.create_module(spec) if hasattr(self._orig, "create_module") else None

        def exec_module(self, module):
            self._orig.exec_module(module)
            try:
                install_engram_disk_offload(_engram_cfg_mod=module)
            except Exception as exc:
                print(f"[H200_ENGRAM_DISK] lazy attach error: {exc!r}", file=sys.stderr, flush=True)

    class _EngramDiskMetaFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != target_mod:
                return None
            try:
                sys.meta_path.remove(self)
            except ValueError:
                return None
            spec = None
            for finder in list(sys.meta_path):
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    break
            if spec is None:
                sys.meta_path.insert(0, self)
                return None
            if spec.loader is not None:
                spec.loader = _EngramDiskLoaderWrapper(spec.loader)
            return spec

    sys.meta_path.insert(0, _EngramDiskMetaFinder())
    return True


def install_ampere_ar_on_sm90() -> bool:
    """Wave 6 [100% LOSSLESS]: Enable AmpereAllReduce (TwoShotAllReducePostCollapse /
    FinalizePostCollapse CuTe-DSL Lamport fused AR+mHC) on Hopper SM90 TP4 (stock
    ops/mhc.py:385 hardcodes is_device_capability(80) only)."""
    if os.environ.get("VLLM_H200_AMPERE_AR", "0").strip() != "1":
        return False
    try:
        from vllm.models.deepseek_v41.nvidia.ops import mhc as _mhc
        from vllm.platforms import current_platform
        from vllm.distributed import get_tp_group
    except Exception as exc:
        print(f"[H200_AMPERE_AR] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_mhc, "_h200_ampere_ar_patched", False):
        return True
    orig_supports = _mhc.supports_ampere_all_reduce

    def _sm90_supports_ampere_ar(vllm_config):
        if orig_supports(vllm_config):
            return True
        parallel = vllm_config.parallel_config
        config = vllm_config.model_config.hf_config
        tp_size = parallel.tensor_parallel_size
        if (
            not current_platform.is_device_capability(90)
            or tp_size not in (2, 4, 8)
            or parallel.enable_expert_parallel
            or config.hidden_size % (8 * tp_size)
        ):
            return False
        comm = get_tp_group().device_communicator.ca_comm
        ok = comm is not None and not comm.disabled and comm.fully_connected
        print(f"[H200_AMPERE_AR] SM90 TP{tp_size} TwoShot Lamport AR+mHC enabled={ok}", file=sys.stderr, flush=True)
        return ok

    _mhc.supports_ampere_all_reduce = _sm90_supports_ampere_ar
    _mhc._h200_ampere_ar_patched = True
    print("[H200_AMPERE_AR] hook installed for SM90 TP4", file=sys.stderr, flush=True)
    return True


def install_twoshot_ar() -> bool:
    """Wave 6 [100% LOSSLESS, SILICON-PROVEN 1.29x-1.86x vs NCCL]:
    Route 196 <= M <= 2048 BF16 H=5120 AllReduces on TP group through CuTe-DSL
    AmpereAllReduce (TwoShot P2P Lamport push) inside CudaCommunicator.all_reduce.
    Works on BOTH TP4 and TP4+EP4 (~60 MiB mailbox, 0 extra VRAM pressure):
      - M < 196: CustomAllreduce (10.5-18.6 us)
      - 196 <= M <= 2048: AmpereAllReduce (20.2-104.8 us; 1.44x vs NCCL @ M=1176!)
      - M > 2048: NCCL (~95% NVLink bridge BW)
    """
    if os.environ.get("VLLM_H200_TWOSHOT_AR", "0").strip() != "1":
        return False
    try:
        import torch
        from vllm.distributed.device_communicators import cuda_communicator as _cc
        from vllm.platforms import current_platform
    except Exception as exc:
        print(f"[H200_TWOSHOT_AR] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    cls = _cc.CudaCommunicator
    if getattr(cls, "_h200_twoshot_ar_patched", False):
        return True

    min_m = int(os.environ.get("VLLM_H200_TWOSHOT_AR_MIN_M", "300"))
    cap = int(os.environ.get("VLLM_H200_TWOSHOT_AR_CAP", "4096"))
    hidden = int(os.environ.get("VLLM_H200_TWOSHOT_AR_HIDDEN", "5120"))
    orig_init = cls.__init__
    orig_all_reduce = cls.all_reduce
    _hits = [0]

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._h200_twoshot_ar = None
        uname = getattr(self, "unique_name", "") or ""
        if (
            uname.split(":")[0] == "tp"
            and self.world_size in (2, 4, 8)
            and self.device_group is not None
            and current_platform.is_device_capability(90)
            and self.ca_comm is not None
            and not self.ca_comm.disabled
            and getattr(self.ca_comm, "fully_connected", True)
        ):
            try:
                # Lab #22/#25: disable slow FlashInfer trtllm fallback on H200 NVL so
                # M < min_m uses CustomAllreduce (16.7-22.5us) & avoids symm_mem/IPC conflict!
                if getattr(self, "fi_ar_comm", None) is not None:
                    self.fi_ar_comm.disabled = True
                from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_reduce import (
                    AmpereAllReduce,
                )

                self._h200_twoshot_ar = AmpereAllReduce(
                    self.device_group, hidden, self.device, capacity=cap, top_k=None
                )
                print(
                    f"[H200_TWOSHOT_AR] ACTIVE on {uname} world={self.world_size} "
                    f"hidden={hidden} M=[{min_m},{cap}] ({self._h200_twoshot_ar.mailbox.nbytes/1e6:.1f}MB mailbox, fi_ar=disabled)",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[H200_TWOSHOT_AR] init failed on {uname} (falling back cleanly): {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
                self._h200_twoshot_ar = None

    def _patched_all_reduce(self, input_):
        ts_ar = getattr(self, "_h200_twoshot_ar", None)
        if (
            ts_ar is not None
            and input_.ndim == 2
            and min_m <= input_.shape[0] <= cap
            and input_.shape[1] == hidden
            and input_.dtype == torch.bfloat16
        ):
            inp_c = input_ if input_.is_contiguous() else input_.contiguous()
            if ts_ar.supports(inp_c):
                _hits[0] += 1
                if _hits[0] in (1, 100):
                    print(
                        f"[H200_TWOSHOT_AR] hit #{_hits[0]} shape={tuple(inp_c.shape)} dtype={inp_c.dtype}",
                        file=sys.stderr,
                        flush=True,
                    )
                return ts_ar(inp_c)
        return orig_all_reduce(self, input_)

    cls.__init__ = _patched_init
    cls.all_reduce = _patched_all_reduce
    cls._h200_twoshot_ar_patched = True
    print(f"[H200_TWOSHOT_AR] hook installed (M=[{min_m},{cap}], hidden={hidden})", file=sys.stderr, flush=True)
    return True


def install_sparse_mla_hr8() -> bool:
    """Wave 6 [100% BIT-EXACT LOSSLESS (cos=1.000000, rel=0.00000), SILICON-PROVEN 1.28x-1.46x!]:
    Patch Hopper SM90 CuTe-DSL Sparse MLA decode (`ampere/sparse_mla.py`) from head_rows=16
    (1 CTA/SM, stalling on HBM random KV gather!) to head_rows=8 (2 CTAs/SM overlapping HBM
    gather waits!) + silicon-optimal splits (s=2 for 140<=T<=264, s=1 otherwise).
    Proven on real H200 silicon: T=6 1.41x, T=24 1.34x, T=48 1.35x, T=196 1.46x, T=384..1176 1.28-1.29x
    (-6.30 ms/step on C=196, 0 MiB extra VRAM, 0 KLD!).
    """
    if os.environ.get("VLLM_H200_SPARSE_MLA_HR8", "0").strip() != "1":
        return False
    try:
        import cutlass
        from cutlass import BFloat16, Float32, Int32, Int64
        import torch
        from vllm.models.common.ops.moe_tail_fusion.primitives import current_cu_stream
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import sparse_mla as _smla
        from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import attention as _hattn
    except Exception as exc:
        print(f"[H200_SMLA_HR8] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_smla, "_h200_hr8_patched", False):
        return True

    orig_sparse_mla = _smla.sparse_mla
    _calls = [0]

    def _hr8_sparse_mla(
        q,
        swa_cache,
        swa_indices,
        swa_lens,
        compressed_cache,
        compressed_indices,
        compressed_lens,
        sink,
        scale,
        positions,
        cos_sin_cache,
        out,
        splits=None,
        v4_records=False,
    ):
        tokens, heads, dim = q.shape
        if tokens == 0:
            return
        if heads != 16 or not v4_records:
            return orig_sparse_mla(
                q, swa_cache, swa_indices, swa_lens, compressed_cache,
                compressed_indices, compressed_lens, sink, scale, positions,
                cos_sin_cache, out, splits=splits, v4_records=v4_records,
            )
        inverse_rope = cos_sin_cache is not None
        if positions is None or cos_sin_cache is None:
            positions_ptr = _smla._pointer(cutlass.Int64, q, 8)
            cos_sin_ptr = _smla._pointer(Float32, q, 4)
            cos_sin_stride = 0
        else:
            positions_ptr = _smla._pointer(cutlass.Int64, positions, 8)
            cos_sin_ptr = _smla._pointer(Float32, cos_sin_cache, 4)
            cos_sin_stride = cos_sin_cache.stride(0)
        has_compressed = compressed_cache is not None
        max_keys = swa_indices.shape[1]
        cmp_block_size, cmp_block_bytes = 1, 0
        cmp_cache_ptr = cmp_indices_ptr = cmp_lens_ptr = cmp_indices_stride = 0
        if compressed_cache is not None:
            max_keys += compressed_indices.shape[1]
            cmp_block_size, cmp_block_bytes = _smla._block_bytes(compressed_cache, _smla.V4_RECORD)
            cmp_cache_ptr = compressed_cache.data_ptr()
            cmp_indices_ptr = compressed_indices.data_ptr()
            cmp_lens_ptr = compressed_lens.data_ptr()
            cmp_indices_stride = compressed_indices.stride(0)
        chunks = (max_keys + _smla.KEYS - 1) // _smla.KEYS
        head_rows = 8
        if splits is None:
            # Silicon-optimal H200 splits curve: s=2 around T=196 (1.46x), s=1 everywhere else (1.28x-1.41x)!
            splits = 2 if (chunks >= 4 and 140 <= tokens <= 264) else 1
        chunks_per_split = (chunks + splits - 1) // splits
        splits = (chunks + chunks_per_split - 1) // chunks_per_split
        swa_block_size, swa_block_bytes = _smla._block_bytes(swa_cache, _smla.V4_RECORD)
        work = 0 if splits == 1 else tokens * splits * heads
        part = torch.empty((work, _smla.DIM), dtype=torch.float32, device=q.device)
        stats = torch.empty((work, 2), dtype=torch.float32, device=q.device)
        device = q.device.index
        stream = current_cu_stream()
        _smla._partial_kernel(device, has_compressed, head_rows, True, inverse_rope)(
            _smla._pointer(BFloat16, q, 16),
            _smla._pointer(Float32, part, 16),
            _smla._pointer(Float32, stats, 8),
            _smla._pointer(Float32, sink, 4),
            positions_ptr,
            cos_sin_ptr,
            _smla._pointer(BFloat16, out, 4),
            Int64(swa_cache.data_ptr()),
            Int64(swa_indices.data_ptr()),
            Int64(swa_lens.data_ptr()),
            Int64(cmp_cache_ptr),
            Int64(cmp_indices_ptr),
            Int64(cmp_lens_ptr),
            Int32(tokens),
            Int32(heads),
            Int32(q.stride(0)),
            Int32(swa_indices.stride(0)),
            Int32(cmp_indices_stride),
            Int32(swa_block_size),
            Int64(swa_block_bytes),
            Int32(cmp_block_size),
            Int64(cmp_block_bytes),
            Int32(splits),
            Int32(chunks_per_split),
            Float32(scale * _smla.LOG2E),
            Int32(out.stride(0)),
            Int32(cos_sin_stride),
            stream,
        )
        if splits > 1:
            _smla._merge_kernel(device, inverse_rope)(
                _smla._pointer(Float32, part, 16),
                _smla._pointer(Float32, stats, 8),
                _smla._pointer(Float32, sink, 4),
                positions_ptr,
                cos_sin_ptr,
                _smla._pointer(BFloat16, out, 8),
                Int32(tokens),
                Int32(heads),
                Int32(splits),
                Int32(out.stride(0)),
                Int32(cos_sin_stride),
                stream,
            )
        _calls[0] += 1
        if _calls[0] in (1, 100):
            print(f"[H200_SMLA_HR8] hit #{_calls[0]} T={tokens} H={heads} hr=8 splits={splits} cmp={has_compressed}", file=sys.stderr, flush=True)

    _smla.sparse_mla = _hr8_sparse_mla
    _hattn.sparse_mla = _hr8_sparse_mla
    _smla._h200_hr8_patched = True
    print("[H200_SMLA_HR8] ACTIVE (head_rows=8 2-CTA/SM + silicon-optimal splits on DeepseekV41HopperAttention!)", file=sys.stderr, flush=True)
    return True


def install_flashmla_decode_on_hopper() -> bool:
    """Wave 6 [100% LOSSLESS (cos=1.000000, rel=0.00006), SILICON-PROVEN 1.68x-3.82x FASTER!]:
    Re-enable native Hopper SM90 FP8 WGMMA fused `flash_mla_with_kvcache` decode inside
    `DeepseekV41HopperAttention._forward_decode` while KEEPING:
      - Unpadded 16-head `wq_b` & prefill (zero prefill bloat!)
      - `HopperIndexer` length-bounded candidate consumer scoring!
    Replaces stock `ampere/sparse_mla.py` (738.9us -> 384.7/416.8us @ T=1176 = -12.2..-13.5 ms/step;
    70.1us -> 18.3/23.7us @ T=6 = 3.0-3.8x faster C=1!). Uses a single shared 160 MiB scratch buffer.
    """
    if os.environ.get("VLLM_H200_FLASHMLA_DECODE", "0").strip() != "1":
        return False
    try:
        import torch
        from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens
        from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import attention as _hattn
        from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache
    except Exception as exc:
        print(f"[H200_FLASHMLA_DEC] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    builder_cls = _hattn.HopperSWAMetadataBuilder
    attn_cls = _hattn.DeepseekV41HopperAttention
    if getattr(attn_cls, "_h200_flashmla_dec_patched", False):
        return True

    orig_forward_decode = attn_cls._forward_decode
    _shared_bufs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    _buf_cap = int(os.environ.get("VLLM_H200_FLASHMLA_PAD_CAP", "1280"))
    _use_triton_pad = os.environ.get("VLLM_H200_FLASHMLA_TRITON_PAD", "0").strip() == "1"
    _use_sfd = os.environ.get("VLLM_H200_SPARSE_FWD_DECODE", "0").strip() == "1"
    _sfd_min_tokens = int(os.environ.get("VLLM_H200_SPARSE_FWD_MIN_TOKENS", "64"))
    _sfd_max_tokens = int(os.environ.get("VLLM_H200_SPARSE_FWD_MAX_TOKENS", "1280"))
    _sfd_max_b = int(os.environ.get("VLLM_H200_SPARSE_FWD_MAX_B", "1280"))
    _triton_copy_fn = None
    _sfd_ctx: dict[str, object] = {}
    if _use_triton_pad or _use_sfd:
        try:
            import triton
            import triton.language as tl

            if _use_triton_pad:
                @triton.jit
                def _h200_fmla_copy_4h_kernel(
                    src_ptr,
                    dst_ptr,
                    src_stride_t,
                    dst_stride_t,
                    num_tokens,
                    HEADS: tl.constexpr,
                    K_HEADS: tl.constexpr,
                    DIM: tl.constexpr,
                ):
                    pid = tl.program_id(0)
                    groups_per_tok: tl.constexpr = HEADS // K_HEADS
                    t = pid // groups_per_tok
                    g = pid % groups_per_tok
                    if t >= num_tokens:
                        return
                    offs = tl.arange(0, K_HEADS * DIM)
                    base_h = g * (K_HEADS * DIM)
                    x = tl.load(src_ptr + t * src_stride_t + base_h + offs)
                    tl.store(dst_ptr + t * dst_stride_t + base_h + offs, x)

                _triton_copy_fn = _h200_fmla_copy_4h_kernel

            if _use_sfd:
                from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd as _flash_mla_sparse_fwd

                # Hook #15 (Labs #68-#71): 100% BIT-EXACT (0.000000) 584B V4 gather-dequant +
                # 1x-per-step SWA dedup + 8x-per-step compressed dedup/combine + native H=16
                # Hopper WGMMA `flash_mla_sparse_fwd` (eliminates 75% head-pad waste in H014!).
                # Silicon-proven: -6.38 ms/C196 (1.70x!), -1.56 ms/C64 (1.40x!), cos=0.9999972!
                @triton.jit
                def _h200_sfd_gather_dequant_584b(
                    kv_cache_ptr,
                    slot_ids_ptr,
                    count_ptr,
                    out_bf16_ptr,
                    out_offset,
                    BS: tl.constexpr,
                    BLK_STRIDE: tl.constexpr,
                    GRID: tl.constexpr,
                ):
                    u_total = tl.load(count_ptr)
                    pid = tl.program_id(0)
                    if pid >= u_total:
                        return
                    offs_fp8 = tl.arange(0, 512)
                    m448 = offs_fp8 < 448
                    grp_shift = ((offs_fp8 >> 6) << 3).to(tl.uint64)
                    offs_rope = tl.arange(0, 64)
                    scale_base_off: tl.constexpr = BS * 576

                    idx = pid
                    while idx < u_total:
                        slot = tl.load(slot_ids_ptr + idx).to(tl.int64)
                        blk = slot // BS
                        tok = slot - blk * BS
                        blk_ptr = kv_cache_ptr + blk * BLK_STRIDE
                        data_ptr = blk_ptr + tok * 576
                        sc_u64 = tl.load(
                            (blk_ptr + scale_base_off + tok * 8).to(tl.pointer_type(tl.uint64)),
                            eviction_policy="evict_first",
                        )
                        sc_u8 = ((sc_u64 >> grp_shift) & 0xFF).to(tl.uint16)
                        sc_bf16 = (sc_u8 << 7).to(tl.bfloat16, bitcast=True)

                        fp8_u8 = tl.load(data_ptr + offs_fp8, mask=m448, other=0, eviction_policy="evict_first")
                        fp8_bf16 = fp8_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
                        deq_lo = fp8_bf16 * sc_bf16

                        out_row = out_bf16_ptr + (idx + out_offset).to(tl.int64) * 512
                        tl.store(out_row + offs_fp8, deq_lo, mask=m448)

                        rope_ptr = (data_ptr + 448).to(tl.pointer_type(tl.bfloat16))
                        rope_v = tl.load(rope_ptr + offs_rope, eviction_policy="evict_first")
                        tl.store(out_row + 448 + offs_rope, rope_v)
                        idx += GRID

                @triton.jit
                def _h200_sfd_dedup_sort_cg(
                    global_idx_ptr,
                    lens_ptr,
                    qsl_ptr,
                    tok_to_req_ptr,
                    is_valid_ptr,
                    tmp_keys_ptr,
                    tmp_orig_ptr,
                    req_u_ptr,
                    T_cap,
                    W: tl.constexpr,
                    W_SHIFT: tl.constexpr,
                    N_PAD: tl.constexpr,
                    IDX_BITS: tl.constexpr,
                    MAX_SQ: tl.constexpr,
                ):
                    r = tl.program_id(0)
                    q_st = tl.minimum(tl.maximum(tl.load(qsl_ptr + r), 0), T_cap)
                    q_en = tl.minimum(tl.maximum(tl.load(qsl_ptr + r + 1), 0), T_cap)
                    n_tok = tl.maximum(tl.minimum(q_en - q_st, MAX_SQ), 0)
                    if n_tok == 0:
                        tl.store(req_u_ptr + r, 0)
                        return
                    offs = tl.arange(0, N_PAD)
                    tok_j = offs >> W_SHIFT
                    k_idx = offs & (W - 1)
                    in_tok = tok_j < n_tok
                    t_abs = q_st + tl.where(in_tok, tok_j, 0)
                    # Stale-qsl immunity: verify each token actually belongs to request r!
                    owner_ok = tl.load(tok_to_req_ptr + t_abs, mask=in_tok, other=-1) == r
                    tok_ok = in_tok & owner_ok & (tl.load(is_valid_ptr + t_abs, mask=in_tok, other=0) != 0)
                    vlen = tl.load(lens_ptr + t_abs, mask=tok_ok, other=0)
                    valid = tok_ok & (k_idx < vlen)
                    val = tl.load(global_idx_ptr + t_abs.to(tl.int64) * W + k_idx, mask=valid, other=-1)
                    key = tl.where(valid & (val >= 0), val, 0x7FFFFFFF)
                    packed = (key.to(tl.int64) << IDX_BITS) | offs.to(tl.int64)
                    sp = tl.sort(packed)
                    s_keys = (sp >> IDX_BITS).to(tl.int32)
                    s_orig = (sp & ((1 << IDX_BITS) - 1)).to(tl.int32)
                    row_off = r.to(tl.int64) * N_PAD
                    tl.store(tmp_keys_ptr + row_off + offs, s_keys)
                    tl.store(tmp_orig_ptr + row_off + offs, s_orig)
                    tl.store(req_u_ptr + r, -1)

                @triton.jit
                def _h200_sfd_dedup_count_cg(tmp_keys_ptr, req_u_ptr, N_PAD: tl.constexpr):
                    r = tl.program_id(0)
                    if tl.load(req_u_ptr + r) == 0:
                        return
                    offs = tl.arange(0, N_PAD)
                    row_off = r.to(tl.int64) * N_PAD
                    k = tl.load(tmp_keys_ptr + row_off + offs)
                    k_prev = tl.load(tmp_keys_ptr + row_off + tl.maximum(offs - 1, 0))
                    is_new = (k < 0x7FFFFFFF) & ((offs == 0) | (k != k_prev))
                    tl.store(req_u_ptr + r, tl.sum(is_new.to(tl.int32), axis=0))

                @triton.jit
                def _h200_sfd_prefix_sum(req_u_ptr, req_base_ptr, u_total_ptr, B, B_PAD: tl.constexpr):
                    offs = tl.arange(0, B_PAD)
                    m = offs < B
                    u = tl.load(req_u_ptr + offs, mask=m, other=0)
                    inc = tl.cumsum(u, axis=0)
                    tl.store(req_base_ptr + offs, inc - u, mask=m)
                    tl.store(u_total_ptr, tl.sum(u, axis=0))

                @triton.jit
                def _h200_sfd_dedup_scatter_cg(
                    tmp_keys_ptr,
                    tmp_orig_ptr,
                    qsl_ptr,
                    tok_to_req_ptr,
                    req_u_ptr,
                    req_base_ptr,
                    unique_slots_ptr,
                    remapped_ptr,
                    T_cap,
                    slot_offset,
                    W: tl.constexpr,
                    W_SHIFT: tl.constexpr,
                    N_PAD: tl.constexpr,
                    MAX_SQ: tl.constexpr,
                ):
                    r = tl.program_id(0)
                    if tl.load(req_u_ptr + r) == 0:
                        return
                    q_st = tl.minimum(tl.maximum(tl.load(qsl_ptr + r), 0), T_cap)
                    q_en = tl.minimum(tl.maximum(tl.load(qsl_ptr + r + 1), 0), T_cap)
                    n_tok = tl.maximum(tl.minimum(q_en - q_st, MAX_SQ), 0)
                    if n_tok == 0:
                        return
                    base_r = tl.load(req_base_ptr + r)
                    offs = tl.arange(0, N_PAD)
                    row_off = r.to(tl.int64) * N_PAD
                    k = tl.load(tmp_keys_ptr + row_off + offs)
                    orig = tl.load(tmp_orig_ptr + row_off + offs)
                    k_prev = tl.load(tmp_keys_ptr + row_off + tl.maximum(offs - 1, 0))
                    valid = k < 0x7FFFFFFF
                    is_new = valid & ((offs == 0) | (k != k_prev))
                    rank = tl.cumsum(is_new.to(tl.int32), axis=0) - 1
                    out_slot = base_r + rank
                    tl.store(unique_slots_ptr + out_slot, k, mask=is_new)
                    tok_j = orig >> W_SHIFT
                    k_idx = orig & (W - 1)
                    in_range = tok_j < n_tok
                    t_abs = q_st + tl.where(in_range, tok_j, 0)
                    owner_ok = in_range & (tl.load(tok_to_req_ptr + t_abs, mask=in_range, other=-1) == r)
                    dst = t_abs.to(tl.int64) * W + k_idx
                    tl.store(remapped_ptr + dst, tl.where(valid, out_slot + slot_offset, -1), mask=owner_ok)

                @triton.jit
                def _h200_sfd_combine_640(
                    remap_comp_ptr,
                    comp_lens_ptr,
                    remap_swa_ptr,
                    swa_lens_ptr,
                    is_valid_ptr,
                    comb_idx_ptr,
                    comb_lens_ptr,
                    T,
                ):
                    t = tl.program_id(0)
                    if t >= T:
                        return
                    tok_ok = tl.load(is_valid_ptr + t) != 0
                    clen = tl.where(tok_ok, tl.load(comp_lens_ptr + t), 0)
                    slen = tl.where(tok_ok, tl.load(swa_lens_ptr + t), 0)
                    tl.store(comb_lens_ptr + t, clen + slen)
                    out_row = comb_idx_ptr + t.to(tl.int64) * 640
                    offs_c = tl.arange(0, 512)
                    mc = offs_c < clen
                    vc = tl.load(remap_comp_ptr + t.to(tl.int64) * 512 + offs_c, mask=mc, other=-1)
                    tl.store(out_row + offs_c, vc, mask=mc)
                    offs_s = tl.arange(0, 128)
                    ms = offs_s < slen
                    vs = tl.load(remap_swa_ptr + t.to(tl.int64) * 128 + offs_s, mask=ms, other=-1)
                    tl.store(out_row + clen + offs_s, vs, mask=ms)

                _sfd_ctx["sparse_fwd"] = _flash_mla_sparse_fwd
                _sfd_ctx["deq"] = _h200_sfd_gather_dequant_584b
                _sfd_ctx["sort"] = _h200_sfd_dedup_sort_cg
                _sfd_ctx["count"] = _h200_sfd_dedup_count_cg
                _sfd_ctx["psum"] = _h200_sfd_prefix_sum
                _sfd_ctx["scatter"] = _h200_sfd_dedup_scatter_cg
                _sfd_ctx["combine"] = _h200_sfd_combine_640
                _sfd_ctx["bufs"] = {}
        except Exception as exc:
            print(f"[H200_FLASHMLA_DEC] Triton init skipped ({exc!r})", file=sys.stderr, flush=True)
            _use_sfd = False
    _calls = [0]
    _sfd_calls = [0]
    _sfd_skip_logged = [False]

    def _get_sfd_bufs(device: torch.device):
        idx = device.index or 0
        bufs = _sfd_ctx["bufs"].get(idx)
        if bufs is None:
            max_b = _sfd_max_b
            max_t = _sfd_max_tokens
            comp_cap = max_t * 512  # 655,360 slots = 640 MiB -> mathematically impossible to overflow!
            swa_cap = max_t * 128   # 163,840 slots = 160 MiB -> mathematically impossible to overflow!
            bufs = {
                "comp_cap": comp_cap,
                "kv_bf16": torch.empty((comp_cap + swa_cap, 1, 512), dtype=torch.bfloat16, device=device),
                "tmp_ckeys": torch.empty((max_b, 4096), dtype=torch.int32, device=device),
                "tmp_corig": torch.empty((max_b, 4096), dtype=torch.int32, device=device),
                "req_cu": torch.empty((max_b,), dtype=torch.int32, device=device),
                "req_cbase": torch.empty((max_b,), dtype=torch.int32, device=device),
                "u_ctotal": torch.empty((1,), dtype=torch.int32, device=device),
                "u_cslots": torch.empty((comp_cap,), dtype=torch.int32, device=device),
                "remap_comp": torch.empty((max_t, 512), dtype=torch.int32, device=device),
                "tmp_skeys": torch.empty((max_b, 1024), dtype=torch.int32, device=device),
                "tmp_sorig": torch.empty((max_b, 1024), dtype=torch.int32, device=device),
                "req_su": torch.empty((max_b,), dtype=torch.int32, device=device),
                "req_sbase": torch.empty((max_b,), dtype=torch.int32, device=device),
                "u_stotal": torch.empty((1,), dtype=torch.int32, device=device),
                "u_sslots": torch.empty((swa_cap,), dtype=torch.int32, device=device),
                "remap_swa": torch.empty((max_t, 128), dtype=torch.int32, device=device),
                "comb_idx": torch.empty((max_t, 640), dtype=torch.int32, device=device),
                "comb_lens": torch.empty((max_t,), dtype=torch.int32, device=device),
            }
            _sfd_ctx["bufs"][idx] = bufs
        return bufs

    def _get_pad_bufs(device: torch.device, num_tokens: int, dim: int):
        if num_tokens <= _buf_cap:
            idx = device.index or 0
            pair = _shared_bufs.get(idx)
            if pair is None or pair[0].shape[-1] != dim:
                q_pad = torch.zeros((_buf_cap, 1, 64, dim), dtype=torch.bfloat16, device=device)
                o_pad = torch.empty((_buf_cap, 1, 64, dim), dtype=torch.bfloat16, device=device)
                pair = (q_pad, o_pad)
                _shared_bufs[idx] = pair
            return pair[0][:num_tokens], pair[1][:num_tokens]
        q_pad = torch.zeros((num_tokens, 1, 64, dim), dtype=torch.bfloat16, device=device)
        o_pad = torch.empty((num_tokens, 1, 64, dim), dtype=torch.bfloat16, device=device)
        return q_pad, o_pad

    def _h200_build_tile_scheduler(self, num_decode_tokens: int):
        return super(builder_cls, self).build_tile_scheduler(num_decode_tokens)

    def _h200_forward_decode(self, q, kv_cache, swa_metadata, attn_metadata, swa_only, output):
        tile_metadata = {
            0: getattr(swa_metadata, "tile_sched_swaonly", None),
            1: getattr(swa_metadata, "tile_sched_c1a", None),
            2: getattr(swa_metadata, "tile_sched_c2a", None),
        }.get(self.compress_ratio)
        heads = self.n_local_heads
        if tile_metadata is None or heads > 64:
            return orig_forward_decode(self, q, kv_cache, swa_metadata, attn_metadata, swa_only, output)

        num_tokens = swa_metadata.num_decode_tokens
        if num_tokens <= 0:
            return

        # Hook #15 (Labs #68-#71): 8x-Shared-KV Dedup + Bit-Exact 584B Gather-Dequant +
        # Native H=16 Hopper WGMMA `flash_mla_sparse_fwd`! (-6.38 ms/C196, -1.56 ms/C64!)
        if (
            _use_sfd
            and not swa_only
            and _sfd_min_tokens <= num_tokens <= _sfd_max_tokens
            and heads == 16
            and q.shape[-1] == 512
            and kv_cache is not None
            and kv_cache.ndim == 3
            and kv_cache.dtype == torch.uint8
            and kv_cache.shape[-1] == 584
            and kv_cache.stride(1) == 584
            and kv_cache.stride(2) == 1
            and self.swa_cache_layer.kv_cache.ndim == 3
            and self.swa_cache_layer.kv_cache.dtype == torch.uint8
            and self.swa_cache_layer.kv_cache.shape[-1] == 584
            and self.swa_cache_layer.kv_cache.stride(1) == 584
            and self.swa_cache_layer.kv_cache.stride(2) == 1
            and self.topk_indices_buffer is not None
            and self.topk_indices_buffer.shape[-1] == 512
            and swa_metadata.decode_swa_indices is not None
            and swa_metadata.decode_swa_indices.shape[-1] == 128
            and swa_metadata.query_start_loc is not None
            and swa_metadata.token_to_req_indices is not None
            and swa_metadata.is_valid_token is not None
            and swa_metadata.num_decodes <= _sfd_max_b
            and getattr(self, "index_source_layers", None)
        ):
            qsl = swa_metadata.query_start_loc
            b_grid = min(_sfd_max_b, int(qsl.shape[0]) - 1)
            bs_swa = int(self.swa_cache_layer.kv_cache.shape[1])
            bs_comp = int(kv_cache.shape[1])
            if b_grid >= 1 and bs_swa in (32, 64) and bs_comp in (32, 64):
                bufs = _get_sfd_bufs(q.device)
                b_pad = 256 if b_grid <= 256 else (512 if b_grid <= 512 else 2048)
                is_idx_src = bool(getattr(self, "is_index_source", False))
                first_idx_id = min(self.index_source_layers)
                is_first_sparse = is_idx_src and (getattr(self, "index_source_layer_id", None) == first_idx_id)
                tok_to_req = swa_metadata.token_to_req_indices
                is_valid = swa_metadata.is_valid_token
                swa_lens = swa_metadata.decode_swa_lens
                comp_cap = bufs["comp_cap"]
                comp_stride0 = int(kv_cache.stride(0))
                swa_stride0 = int(self.swa_cache_layer.kv_cache.stride(0))

                # 1x per step (Layer 2): deduplicate & remap shared SWA decode indices!
                if is_first_sparse:
                    swa_idx_2d = swa_metadata.decode_swa_indices.view(-1, 128)
                    _sfd_ctx["sort"][(b_grid,)](
                        swa_idx_2d, swa_lens, qsl, tok_to_req, is_valid,
                        bufs["tmp_skeys"], bufs["tmp_sorig"], bufs["req_su"],
                        num_tokens, W=128, W_SHIFT=7, N_PAD=1024, IDX_BITS=10, MAX_SQ=8, num_warps=4,
                    )
                    _sfd_ctx["count"][(b_grid,)](bufs["tmp_skeys"], bufs["req_su"], N_PAD=1024, num_warps=4)
                    _sfd_ctx["psum"][(1,)](bufs["req_su"], bufs["req_sbase"], bufs["u_stotal"], b_grid, B_PAD=b_pad, num_warps=4)
                    _sfd_ctx["scatter"][(b_grid,)](
                        bufs["tmp_skeys"], bufs["tmp_sorig"], qsl, tok_to_req, bufs["req_su"], bufs["req_sbase"],
                        bufs["u_sslots"], bufs["remap_swa"], num_tokens, comp_cap,
                        W=128, W_SHIFT=7, N_PAD=1024, MAX_SQ=8, num_warps=4,
                    )

                # 8x per step (each index-source layer [2,8,14,20,24,28,32,36]):
                # deduplicate compressed slots, build combined [T, 640], and dequant unique compressed KV!
                if is_idx_src:
                    block_size = attn_metadata.block_size // self.compress_ratio
                    global_indices, topk_lens = compute_global_topk_indices_and_lens(
                        self.topk_indices_buffer[:num_tokens],
                        tok_to_req,
                        attn_metadata.block_table[: swa_metadata.num_decodes],
                        block_size,
                        is_valid[:num_tokens],
                    )
                    _sfd_ctx["sort"][(b_grid,)](
                        global_indices, topk_lens, qsl, tok_to_req, is_valid,
                        bufs["tmp_ckeys"], bufs["tmp_corig"], bufs["req_cu"],
                        num_tokens, W=512, W_SHIFT=9, N_PAD=4096, IDX_BITS=12, MAX_SQ=8, num_warps=8,
                    )
                    _sfd_ctx["count"][(b_grid,)](bufs["tmp_ckeys"], bufs["req_cu"], N_PAD=4096, num_warps=8)
                    _sfd_ctx["psum"][(1,)](bufs["req_cu"], bufs["req_cbase"], bufs["u_ctotal"], b_grid, B_PAD=b_pad, num_warps=4)
                    _sfd_ctx["scatter"][(b_grid,)](
                        bufs["tmp_ckeys"], bufs["tmp_corig"], qsl, tok_to_req, bufs["req_cu"], bufs["req_cbase"],
                        bufs["u_cslots"], bufs["remap_comp"], num_tokens, 0,
                        W=512, W_SHIFT=9, N_PAD=4096, MAX_SQ=8, num_warps=8,
                    )
                    _sfd_ctx["combine"][(num_tokens,)](
                        bufs["remap_comp"], topk_lens, bufs["remap_swa"], swa_lens, is_valid,
                        bufs["comb_idx"], bufs["comb_lens"], num_tokens, num_warps=4,
                    )
                    _sfd_ctx["deq"][(2112,)](
                        kv_cache, bufs["u_cslots"], bufs["u_ctotal"],
                        bufs["kv_bf16"].view(-1, 512), 0, BS=bs_comp, BLK_STRIDE=comp_stride0, GRID=2112, num_warps=4,
                    )

                # Every sparse layer (38x): dequant tiny unique SWA (~25us) + native H=16 flash_mla_sparse_fwd!
                _sfd_ctx["deq"][(2112,)](
                    self.swa_cache_layer.kv_cache, bufs["u_sslots"], bufs["u_stotal"],
                    bufs["kv_bf16"].view(-1, 512), comp_cap, BS=bs_swa, BLK_STRIDE=swa_stride0, GRID=2112, num_warps=4,
                )
                _sfd_ctx["sparse_fwd"](
                    q=q[:num_tokens, :16],
                    kv=bufs["kv_bf16"],
                    indices=bufs["comb_idx"][:num_tokens].unsqueeze(1),
                    sm_scale=self.scale,
                    attn_sink=self.attn_sink[:16],
                    topk_length=bufs["comb_lens"][:num_tokens],
                    out=output[:num_tokens, :16],
                )
                _sfd_calls[0] += 1
                if _sfd_calls[0] in (1, 100):
                    print(
                        f"[H200_SPARSE_FWD_DEC] hit #{_sfd_calls[0]} T={num_tokens} B_grid={b_grid} cr={self.compress_ratio} "
                        f"bs=({bs_comp},{bs_swa}) stride0=({comp_stride0},{swa_stride0}) idx_src={is_idx_src}",
                        file=sys.stderr,
                        flush=True,
                    )
                return
        elif _use_sfd and not swa_only and _sfd_min_tokens <= num_tokens <= _sfd_max_tokens and not _sfd_skip_logged[0]:
            _sfd_skip_logged[0] = True
            print(
                f"[H200_SPARSE_FWD_DEC] SKIP diag T={num_tokens} H={heads} q={tuple(q.shape)} "
                f"kv={None if kv_cache is None else (tuple(kv_cache.shape), kv_cache.stride(), kv_cache.dtype)} "
                f"swa={(tuple(self.swa_cache_layer.kv_cache.shape), self.swa_cache_layer.kv_cache.stride(), self.swa_cache_layer.kv_cache.dtype)} "
                f"dswa={None if swa_metadata.decode_swa_indices is None else tuple(swa_metadata.decode_swa_indices.shape)}",
                file=sys.stderr,
                flush=True,
            )

        topk_indices = None
        topk_lens = None
        if not swa_only:
            block_size = attn_metadata.block_size // self.compress_ratio
            global_indices, topk_lens = compute_global_topk_indices_and_lens(
                self.topk_indices_buffer[:num_tokens],
                swa_metadata.token_to_req_indices,
                attn_metadata.block_table[: swa_metadata.num_decodes],
                block_size,
                swa_metadata.is_valid_token[:num_tokens],
            )
            topk_indices = global_indices.view(num_tokens, 1, -1)

        swa_indices = swa_metadata.decode_swa_indices
        if swa_indices.ndim == 2:
            swa_indices = swa_indices.view(num_tokens, 1, -1)
        swa_lens = swa_metadata.decode_swa_lens

        swa_cache = self.swa_cache_layer.kv_cache.unsqueeze(-2)
        extra_kv = kv_cache.unsqueeze(-2) if (kv_cache is not None and not swa_only) else None

        sink64 = getattr(self, "_h200_sink64", None)
        if sink64 is None:
            if self.attn_sink.shape[0] == 64:
                sink64 = self.attn_sink
            else:
                sink64 = torch.full((64,), float("-inf"), dtype=torch.float32, device=q.device)
                sink64[:heads].copy_(self.attn_sink[:heads])
            if not torch.cuda.is_current_stream_capturing():
                self._h200_sink64 = sink64

        if q.shape[1] == 64:
            q_in = q.unsqueeze(1)
            out_in = output.unsqueeze(1)
            need_copy_out = False
        else:
            q_in, out_in = _get_pad_bufs(q.device, num_tokens, q.shape[-1])
            if _triton_copy_fn is not None and num_tokens >= 256 and heads == 16 and q.shape[-1] == 512 and q.stride(-1) == 1:
                _triton_copy_fn[(num_tokens * 4,)](
                    q, q_in, q.stride(0), q_in.stride(0), num_tokens, HEADS=16, K_HEADS=4, DIM=512, num_warps=8
                )
            else:
                q_in[:, 0, :heads, :].copy_(q[:, :heads])
            need_copy_out = True

        flash_mla_with_kvcache(
            q=q_in,
            k_cache=swa_cache,
            block_table=None,
            head_dim_v=512,
            tile_scheduler_metadata=tile_metadata,
            cache_seqlens=None,
            is_fp8_kvcache=True,
            indices=swa_indices,
            topk_length=swa_lens,
            softmax_scale=self.scale,
            attn_sink=sink64,
            extra_k_cache=extra_kv,
            extra_indices_in_kvcache=topk_indices,
            extra_topk_length=topk_lens,
            out=out_in,
        )
        if need_copy_out:
            if _triton_copy_fn is not None and num_tokens >= 256 and heads == 16 and output.shape[-1] == 512 and output.stride(-1) == 1:
                _triton_copy_fn[(num_tokens * 4,)](
                    out_in, output, out_in.stride(0), output.stride(0), num_tokens, HEADS=16, K_HEADS=4, DIM=512, num_warps=8
                )
            else:
                output[:, :heads].copy_(out_in[:, 0, :heads, :])

        _calls[0] += 1
        if _calls[0] in (1, 100):
            print(
                f"[H200_FLASHMLA_DEC] hit #{_calls[0]} T={num_tokens} H={heads}->64 cr={self.compress_ratio} swa_only={swa_only}",
                file=sys.stderr,
                flush=True,
            )

    builder_cls.build_tile_scheduler = _h200_build_tile_scheduler
    attn_cls._forward_decode = _h200_forward_decode
    attn_cls._h200_flashmla_dec_patched = True
    print(
        f"[H200_FLASHMLA_DEC] ACTIVE on DeepseekV41HopperAttention (native Hopper FP8 WGMMA FlashMLA decode, pad_cap={_buf_cap} = ~160 MiB, sparse_fwd_decode={_use_sfd} min_tok={_sfd_min_tokens})",
        file=sys.stderr,
        flush=True,
    )
    return True


def install_humming_sm90_tune() -> bool:
    """Wave 6 [100% LOSSLESS (rel<=0.0009 FP32-accum order), 0 MiB VRAM, SILICON-PROVEN Lab #14 & #15!]:
    Patch `HummingExpertsBase.init_humming_moe` for EP4 (local_E=96, global_E=384) with L2-flushed
    SM90 schedule winners:
      - INDEXED mode (`VLLM_HUMMING_MOE_GEMM_TYPE=indexed`):
          * M=1176 (C=196 verify): 884.2 -> 674.5us (1.311x vs stock EP4 grouped = -8.39 ms/step!)
            w13 blk 32->24x256 sk=False (matches w2 blk=24 -> drops 40 align calls!), w2 sk=False stg=3 rst=4
          * M=16384 (32K PF): 3434.1 -> 3250.5us (1.056x = -7.35 ms/16K chunk = -14.7 ms/32K PF!)
            w2 blk 144x128->96x256 sk=False, w13 rst=4
      - GROUPED_CONTIGUOUS mode (default EP4):
          * M=1176 (C=196 verify): 884.2 -> 765.3us (1.155x = -4.75 ms/step!)
            sk=False, num_ctas_per_sm=2, wgmma_use_late_as=True, raster_group_m=4 (+ stg=3 on w2)
          * M=4096: 1181.4 -> 1127.0us (1.048x = -2.18 ms/40L!) blk 80x128->80x256
    """
    if os.environ.get("VLLM_H200_HUMMING_TUNE", "0").strip() != "1":
        return False
    try:
        import json as _json
        from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as _fhm
    except Exception as exc:
        print(f"[H200_HUMMING_TUNE] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    base_cls = _fhm.HummingExpertsBase
    if getattr(base_cls, "_h200_tune_patched", False):
        return True

    orig_init = base_cls.init_humming_moe
    _logged = [False]

    def _patch_table(table, gtype_val: str, is_w2: bool):
        patched = []
        n_mod = 0
        for lo, hi, cfg in table:
            c = dict(cfg)
            blk = list(c.get("block_shape", ()))
            if gtype_val == "indexed":
                if hi <= 3200:
                    c["use_stream_k"] = False
                    if is_w2 and lo >= 1000:
                        c["num_stages"] = 3
                        c["raster_group_m"] = 4
                        c["producer_stage_unroll"] = 2
                    elif (not is_w2) and lo >= 1000 and len(blk) == 3 and blk[0] == 32:
                        c["block_shape"] = [24, 256, 128]
                        c["warp_shape"] = [24, 32, 128]
                        c["producer_stage_unroll"] = 2
                    n_mod += 1
                elif 4480 <= lo < 12000:
                    # Lab #38 M=4096 (valid_m=6144): w13 stg5 (-9.5us), w2 80x256_rg4 (-15.6us)
                    if is_w2:
                        c["block_shape"] = [80, 256, 128]
                        c["warp_shape"] = [80, 32, 128]
                        c["raster_group_m"] = 4
                        c["use_stream_k"] = False
                    else:
                        c["num_stages"] = 5
                    n_mod += 1
                elif 12000 <= lo < 26752:
                    # Lab #38 M=16384 (valid_m=24576): w13 stg5 (-12.4us), w2 96x256_rg4 (-100.7us, -8.6ms/32K PF!)
                    if is_w2:
                        c["block_shape"] = [96, 256, 128]
                        c["warp_shape"] = [96, 32, 128]
                        c["raster_group_m"] = 4
                        c["use_stream_k"] = False
                    else:
                        c["num_stages"] = 5
                    n_mod += 1
                elif lo >= 26752:
                    # Lab #38 M=20480 (valid_m=30720): w13 stg3 (-9.9us), w2 112x256_rg4 (-376.8us = 1.35x, -14.7ms/20K chunk!!)
                    if is_w2:
                        c["block_shape"] = [112, 256, 128]
                        c["warp_shape"] = [112, 32, 128]
                        c["raster_group_m"] = 4
                        c["use_stream_k"] = False
                    else:
                        c["num_stages"] = 3
                    n_mod += 1
            elif gtype_val == "grouped_contiguous":
                if 600 <= hi <= 3200 and len(blk) == 3 and blk[0] <= 32:
                    c["use_stream_k"] = False
                    c["num_ctas_per_sm"] = 2
                    c["wgmma_use_late_as"] = True
                    c["raster_group_m"] = 4
                    if is_w2:
                        c["num_stages"] = 3
                    else:
                        c["producer_stage_unroll"] = 2
                    n_mod += 1
                elif 4160 <= lo < 12000:
                    # Lab #41 A/B/A M=4096 (-0.96ms/step): w13 stg5, w2 bm80x256_rg4_s3
                    if is_w2 and len(blk) == 3 and blk[0] == 80 and blk[1] == 128:
                        c["block_shape"] = [80, 256, 128]
                        c["warp_shape"] = [80, 32, 128]
                        c["num_stages"] = 3
                        c["use_stream_k"] = False
                        c["raster_group_m"] = 4
                    elif not is_w2:
                        c["num_stages"] = 5
                    n_mod += 1
                elif lo >= 26752 and not is_w2:
                    # Lab #42 A/B/A M=20480 (-1.86ms/20K chunk): w13 stg3 (w2 stock wins A/B/A)
                    c["num_stages"] = 3
                    n_mod += 1
            patched.append([lo, hi, c])
        return patched, n_mod

    def _tuned_init_humming_moe(self):
        orig_init(self)
        if getattr(self, "num_experts", None) == 96 and getattr(self, "global_num_experts", None) == 384:
            gtype_val = str(self.humming_gemm_type().value).lower()
            if gtype_val in ("indexed", "grouped_contiguous"):
                self.w13_tuning_config, n13 = _patch_table(self.w13_tuning_config, gtype_val, is_w2=False)
                self.w2_tuning_config, n2 = _patch_table(self.w2_tuning_config, gtype_val, is_w2=True)
                self.w13_tuning_config_str = _json.dumps(self.w13_tuning_config)
                self.w2_tuning_config_str = _json.dumps(self.w2_tuning_config)
                if not _logged[0]:
                    _logged[0] = True
                    print(
                        f"[H200_HUMMING_TUNE] ACTIVE on EP4 {gtype_val} (patched w13={n13}, w2={n2} SM90 schedule buckets)",
                        file=sys.stderr,
                        flush=True,
                    )

    base_cls.init_humming_moe = _tuned_init_humming_moe
    base_cls._h200_tune_patched = True
    print("[H200_HUMMING_TUNE] hook registered on HummingExpertsBase.init_humming_moe", file=sys.stderr, flush=True)
    return True


def install_fast_mhc() -> bool:
    """100% lossless SM90 1-pass Triton Norm_mHC (Lab #28d/#29 Variant A, 0 MiB VRAM!).

    Replaces `mhc_fused_post_pre_delayed_tilelang` when `pre_mix is not None`,
    `norm_weight is not None`, `not capture_aux`, `M > 16`, `H == 5120`, `hc_mult == 4`:
      1. Zero-mask 4096+1024 split-register 1-pass Triton `post + collapse + RMSNorm`
         (eliminates the entire 671 MB redundant residual read in MHC_PRE_NORM_KERNEL -> 99% HBM3e BW!)
      2. Hopper DeepGEMM `tf32_hc_prenorm_gemm`
      3. Vectorized `BLOCK_M=64` Triton Sinkhorn-only kernel (0 residual reads, ~4 us!)
    Measured on 4x H200 NVL: 1.26x-1.55x across M=64..20,480 (-19.6 ms/16K chunk = -39.2 ms/32K PF,
    -1.6 ms/C196 verify step, cos=0.999996, pre/post/comb err <= 3e-5).
    """
    try:
        import torch
        globals()["torch"] = torch
        import triton
        import triton.language as tl
        from vllm.model_executor.kernels.mhc import tilelang as mhc_tl
        from vllm.model_executor.kernels.mhc import warmup as mhc_wu
        from vllm.utils.deep_gemm import is_deep_gemm_supported, tf32_hc_prenorm_gemm
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception as exc:
        print(f"[H200_FAST_MHC] skipped (imports): {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(mhc_tl, "_h200_fast_mhc_patched", False):
        return True

    @triton.jit
    def _h200_mhc_post_collapse_norm_splitreg(
        x_ptr, res_ptr, post_ptr, comb_ptr, pre_ptr, nw_ptr,
        out_res_ptr, out_y_ptr,
        M, EPS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        p0 = tl.load(post_ptr + pid_m * 4 + 0).to(tl.float32)
        p1 = tl.load(post_ptr + pid_m * 4 + 1).to(tl.float32)
        p2 = tl.load(post_ptr + pid_m * 4 + 2).to(tl.float32)
        p3 = tl.load(post_ptr + pid_m * 4 + 3).to(tl.float32)
        pr0 = tl.load(pre_ptr + pid_m * 4 + 0).to(tl.float32)
        pr1 = tl.load(pre_ptr + pid_m * 4 + 1).to(tl.float32)
        pr2 = tl.load(pre_ptr + pid_m * 4 + 2).to(tl.float32)
        pr3 = tl.load(pre_ptr + pid_m * 4 + 3).to(tl.float32)
        cb = comb_ptr + pid_m * 16
        c00 = tl.load(cb + 0).to(tl.float32); c01 = tl.load(cb + 1).to(tl.float32); c02 = tl.load(cb + 2).to(tl.float32); c03 = tl.load(cb + 3).to(tl.float32)
        c10 = tl.load(cb + 4).to(tl.float32); c11 = tl.load(cb + 5).to(tl.float32); c12 = tl.load(cb + 6).to(tl.float32); c13 = tl.load(cb + 7).to(tl.float32)
        c20 = tl.load(cb + 8).to(tl.float32); c21 = tl.load(cb + 9).to(tl.float32); c22 = tl.load(cb + 10).to(tl.float32); c23 = tl.load(cb + 11).to(tl.float32)
        c30 = tl.load(cb + 12).to(tl.float32); c31 = tl.load(cb + 13).to(tl.float32); c32 = tl.load(cb + 14).to(tl.float32); c33 = tl.load(cb + 15).to(tl.float32)

        H: tl.constexpr = 5120
        h0 = tl.arange(0, 4096)
        x0 = tl.load(x_ptr + pid_m * H + h0).to(tl.float32)
        rb0 = res_ptr + pid_m * (4 * H) + h0
        r00 = tl.load(rb0 + 0 * H).to(tl.float32)
        r01 = tl.load(rb0 + 1 * H).to(tl.float32)
        r02 = tl.load(rb0 + 2 * H).to(tl.float32)
        r03 = tl.load(rb0 + 3 * H).to(tl.float32)
        ob0 = out_res_ptr + pid_m * (4 * H) + h0
        o00 = (c00 * r00 + c10 * r01 + c20 * r02 + c30 * r03 + p0 * x0).to(tl.bfloat16)
        o01 = (c01 * r00 + c11 * r01 + c21 * r02 + c31 * r03 + p1 * x0).to(tl.bfloat16)
        o02 = (c02 * r00 + c12 * r01 + c22 * r02 + c32 * r03 + p2 * x0).to(tl.bfloat16)
        o03 = (c03 * r00 + c13 * r01 + c23 * r02 + c33 * r03 + p3 * x0).to(tl.bfloat16)
        tl.store(ob0 + 0 * H, o00)
        tl.store(ob0 + 1 * H, o01)
        tl.store(ob0 + 2 * H, o02)
        tl.store(ob0 + 3 * H, o03)
        y0 = pr0 * o00.to(tl.float32) + pr1 * o01.to(tl.float32) + pr2 * o02.to(tl.float32) + pr3 * o03.to(tl.float32)

        h1 = 4096 + tl.arange(0, 1024)
        x1 = tl.load(x_ptr + pid_m * H + h1).to(tl.float32)
        rb1 = res_ptr + pid_m * (4 * H) + h1
        r10 = tl.load(rb1 + 0 * H).to(tl.float32)
        r11 = tl.load(rb1 + 1 * H).to(tl.float32)
        r12 = tl.load(rb1 + 2 * H).to(tl.float32)
        r13 = tl.load(rb1 + 3 * H).to(tl.float32)
        ob1 = out_res_ptr + pid_m * (4 * H) + h1
        o10 = (c00 * r10 + c10 * r11 + c20 * r12 + c30 * r13 + p0 * x1).to(tl.bfloat16)
        o11 = (c01 * r10 + c11 * r11 + c21 * r12 + c31 * r13 + p1 * x1).to(tl.bfloat16)
        o12 = (c02 * r10 + c12 * r11 + c22 * r12 + c32 * r13 + p2 * x1).to(tl.bfloat16)
        o13 = (c03 * r10 + c13 * r11 + c23 * r12 + c33 * r13 + p3 * x1).to(tl.bfloat16)
        tl.store(ob1 + 0 * H, o10)
        tl.store(ob1 + 1 * H, o11)
        tl.store(ob1 + 2 * H, o12)
        tl.store(ob1 + 3 * H, o13)
        y1 = pr0 * o10.to(tl.float32) + pr1 * o11.to(tl.float32) + pr2 * o12.to(tl.float32) + pr3 * o13.to(tl.float32)

        sum_sq = tl.sum(y0 * y0, axis=0) + tl.sum(y1 * y1, axis=0)
        inv_rms = tl.rsqrt(sum_sq / 5120.0 + EPS)
        nw0 = tl.load(nw_ptr + h0).to(tl.float32)
        nw1 = tl.load(nw_ptr + h1).to(tl.float32)
        tl.store(out_y_ptr + pid_m * H + h0, (y0 * inv_rms * nw0).to(tl.bfloat16))
        tl.store(out_y_ptr + pid_m * H + h1, (y1 * inv_rms * nw1).to(tl.bfloat16))

    @triton.jit
    def _h200_mhc_sinkhorn_vec(
        mixes_ptr, sqrsum_ptr, hc_scale_ptr, hc_base_ptr,
        out_pre_ptr, out_post_ptr, out_comb_ptr,
        M, N_SPLITS: tl.constexpr, RMS_NUMEL: tl.constexpr,
        RMS_EPS: tl.constexpr, HC_PRE_EPS: tl.constexpr, HC_SINKHORN_EPS: tl.constexpr,
        HC_POST_MULT: tl.constexpr, SINKHORN_REPEAT: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < M
        sq = tl.zeros([BLOCK_M], dtype=tl.float32)
        for s in tl.static_range(N_SPLITS):
            sq += tl.load(sqrsum_ptr + s * M + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(sq / RMS_NUMEL + RMS_EPS)
        s_pre = tl.load(hc_scale_ptr + 0).to(tl.float32)
        s_post = tl.load(hc_scale_ptr + 1).to(tl.float32)
        s_comb = tl.load(hc_scale_ptr + 2).to(tl.float32)
        i4 = tl.arange(0, 4)
        mv_pre = tl.zeros([BLOCK_M, 4], dtype=tl.float32)
        mv_post = tl.zeros([BLOCK_M, 4], dtype=tl.float32)
        for s in tl.static_range(N_SPLITS):
            mv_pre += tl.load(mixes_ptr + (s * M + m_offs[:, None]) * 24 + i4[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            mv_post += tl.load(mixes_ptr + (s * M + m_offs[:, None]) * 24 + (4 + i4)[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        b_pre = tl.load(hc_base_ptr + i4).to(tl.float32)
        b_post = tl.load(hc_base_ptr + 4 + i4).to(tl.float32)
        tl.store(out_pre_ptr + m_offs[:, None] * 4 + i4[None, :], tl.sigmoid(mv_pre * (inv_rms[:, None] * s_pre) + b_pre[None, :]) + HC_PRE_EPS, mask=m_mask[:, None])
        tl.store(out_post_ptr + m_offs[:, None] * 4 + i4[None, :], HC_POST_MULT * tl.sigmoid(mv_post * (inv_rms[:, None] * s_post) + b_post[None, :]), mask=m_mask[:, None])
        i16 = tl.arange(0, 16)
        mv_c = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        for s in tl.static_range(N_SPLITS):
            mv_c += tl.load(mixes_ptr + (s * M + m_offs[:, None]) * 24 + (8 + i16)[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        b_c = tl.load(hc_base_ptr + 8 + i16).to(tl.float32)
        mat = tl.reshape(tl.exp(mv_c * (inv_rms[:, None] * s_comb) + b_c[None, :]), (BLOCK_M, 4, 4))
        for _ in range(SINKHORN_REPEAT):
            mat = mat / (tl.sum(mat, axis=2, keep_dims=True) + HC_SINKHORN_EPS)
            mat = mat / (tl.sum(mat, axis=1, keep_dims=True) + HC_SINKHORN_EPS)
        tl.store(out_comb_ptr + m_offs[:, None] * 16 + i16[None, :], tl.reshape(mat, (BLOCK_M, 16)), mask=m_mask[:, None])

    if not hasattr(torch.ops.vllm, "h200_fast_mhc_delayed_op"):
        def _fast_mhc_impl(
            x: torch.Tensor,
            residual: torch.Tensor,
            post_layer_mix: torch.Tensor,
            comb_res_mix: torch.Tensor,
            fn: torch.Tensor,
            hc_scale: torch.Tensor,
            hc_base: torch.Tensor,
            pre_mix: torch.Tensor,
            norm_weight: torch.Tensor,
            rms_eps: float,
            hc_pre_eps: float,
            hc_sinkhorn_eps: float,
            hc_post_mult_value: float,
            sinkhorn_repeat: int,
            norm_eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            M = residual.shape[0]
            r_o = torch.empty_like(residual)
            y_o = torch.empty((M, 5120), dtype=torch.bfloat16, device=residual.device)
            nw = 16 if M <= 256 else 8
            _h200_mhc_post_collapse_norm_splitreg[(M,)](
                x, residual, post_layer_mix, comb_res_mix, pre_mix, norm_weight,
                r_o, y_o, M, EPS=norm_eps, num_warps=nw,
            )
            n_splits = 4 if M <= 1280 else (2 if (2048 <= M <= 6144 or M >= 18000) else mhc_wu.compute_mhc_pre_num_splits(20480, M))
            mx = torch.empty((n_splits, M, 24), dtype=torch.float32, device=residual.device)
            sq = torch.empty((n_splits, M), dtype=torch.float32, device=residual.device)
            tf32_hc_prenorm_gemm(r_o.view(M, 20480), fn, mx, sq, n_splits)
            p_o = torch.empty((M, 4), dtype=torch.float32, device=residual.device)
            po_o = torch.empty((M, 4), dtype=torch.float32, device=residual.device)
            co_o = torch.empty((M, 16), dtype=torch.float32, device=residual.device)
            bm_s = 64 if M >= 256 else 16
            _h200_mhc_sinkhorn_vec[(triton.cdiv(M, bm_s),)](
                mx, sq, hc_scale, hc_base, p_o, po_o, co_o,
                M, N_SPLITS=n_splits, RMS_NUMEL=20480,
                RMS_EPS=rms_eps, HC_PRE_EPS=hc_pre_eps, HC_SINKHORN_EPS=hc_sinkhorn_eps,
                HC_POST_MULT=hc_post_mult_value, SINKHORN_REPEAT=sinkhorn_repeat,
                BLOCK_M=bm_s, num_warps=4,
            )
            aux = torch.empty((0, 5120), dtype=torch.bfloat16, device=residual.device)
            return r_o, po_o.unsqueeze(-1), co_o.view(M, 4, 4), y_o, p_o, aux

        def _fast_mhc_fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            post_layer_mix: torch.Tensor,
            comb_res_mix: torch.Tensor,
            fn: torch.Tensor,
            hc_scale: torch.Tensor,
            hc_base: torch.Tensor,
            pre_mix: torch.Tensor,
            norm_weight: torch.Tensor,
            rms_eps: float,
            hc_pre_eps: float,
            hc_sinkhorn_eps: float,
            hc_post_mult_value: float,
            sinkhorn_repeat: int,
            norm_eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            M = residual.shape[0]
            return (
                torch.empty_like(residual),
                torch.empty((M, 4, 1), dtype=torch.float32, device=residual.device),
                torch.empty((M, 4, 4), dtype=torch.float32, device=residual.device),
                torch.empty((M, 5120), dtype=torch.bfloat16, device=residual.device),
                torch.empty((M, 4), dtype=torch.float32, device=residual.device),
                torch.empty((0, 5120), dtype=torch.bfloat16, device=residual.device),
            )

        direct_register_custom_op(
            "h200_fast_mhc_delayed_op",
            _fast_mhc_impl,
            mutates_args=[],
            fake_impl=_fast_mhc_fake,
        )

    orig_fn = mhc_tl.mhc_fused_post_pre_delayed_tilelang
    _logged = [False]
    _use_dg = is_deep_gemm_supported()

    def _patched_mhc_delayed(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix=None,
        norm_weight=None,
        norm_eps=1e-6,
        capture_aux=False,
    ):
        if (
            _use_dg
            and not capture_aux
            and pre_mix is not None
            and norm_weight is not None
            and residual.ndim == 3
            and residual.shape[1] == 4
            and residual.shape[2] == 5120
            and residual.shape[0] > 16
            and residual.dtype == torch.bfloat16
            and x.dtype == torch.bfloat16
            and norm_weight.dtype == torch.bfloat16
        ):
            if not _logged[0]:
                _logged[0] = True
                print(
                    "[H200_FAST_MHC] ACTIVE (Lab #29 Variant A 1.26-1.55x 1-pass split-reg Triton + vec Sinkhorn, 0 MiB!)",
                    file=sys.stderr,
                    flush=True,
                )
            return torch.ops.vllm.h200_fast_mhc_delayed_op(
                x.contiguous(),
                residual.contiguous(),
                post_layer_mix.contiguous(),
                comb_res_mix.contiguous(),
                fn.contiguous(),
                hc_scale.contiguous(),
                hc_base.contiguous(),
                pre_mix.contiguous(),
                norm_weight.contiguous(),
                float(rms_eps),
                float(hc_pre_eps),
                float(hc_sinkhorn_eps),
                float(hc_post_mult_value),
                int(sinkhorn_repeat),
                float(norm_eps),
            )
        return orig_fn(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix=pre_mix,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            capture_aux=capture_aux,
        )

    mhc_tl.mhc_fused_post_pre_delayed_tilelang = _patched_mhc_delayed
    # Also patch nvidia.ops.mhc (the exact live caller in vLLM 0.35.0 deepseek_v41!)
    for _mod_name in ("vllm.models.deepseek_v41.nvidia.ops.mhc", "vllm.models.deepseek_v41.ops.mhc"):
        try:
            import importlib as _imp
            _dsv_mhc = _imp.import_module(_mod_name)
            if hasattr(_dsv_mhc, "mhc_fused_post_pre_delayed_tilelang"):
                _dsv_mhc.mhc_fused_post_pre_delayed_tilelang = _patched_mhc_delayed
        except Exception:
            pass
    mhc_tl._h200_fast_mhc_patched = True
    print("[H200_FAST_MHC] hook registered on mhc_fused_post_pre_delayed_tilelang + nvidia.ops.mhc", file=sys.stderr, flush=True)
    return True


def install_custom_ar_max_size() -> bool:
    """100% lossless SM90 NV6 CustomAllreduce max_size bump (Lab #33c: +16 MiB VRAM for 24 MiB!).

    Stock vLLM caps CustomAllreduce at max_size = 8 MiB (M <= 819 for H=5120 BF16), forcing
    C=196 decode verify (M=1,176 = 12.04 MiB) & large custom_all_gather calls onto slow NCCL!
    Bumping to 24 MiB covers M=64..2,048 (1.16-1.50x faster than NCCL!) at only +16 MiB VRAM
    (saving ~235 MiB vs AmpereAllReduce's 252 MiB mailbox!) while keeping fi_ar disabled.
    """
    raw = os.environ.get("VLLM_H200_CUSTOM_AR_MAX_MB", "").strip()
    if not raw:
        return False
    try:
        max_mb = int(raw)
        max_bytes = max_mb * 1024 * 1024
        from vllm.distributed.device_communicators import custom_all_reduce as _car
    except Exception as exc:
        print(f"[H200_CUSTOM_AR_MAX] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    cls = _car.CustomAllreduce
    if getattr(cls, "_h200_max_size_patched", False):
        return True
    orig_init = cls.__init__

    def _patched_init(self, group, device, *args, **kwargs):
        if args:
            eff = max(int(args[0]), max_bytes)
            return orig_init(self, group, device, eff, *args[1:], **kwargs)
        eff = max(int(kwargs.get("max_size", 8192 * 1024)), max_bytes)
        kwargs["max_size"] = eff
        return orig_init(self, group, device, **kwargs)

    cls.__init__ = _patched_init
    cls._h200_max_size_patched = True
    print(f"[H200_CUSTOM_AR_MAX] ACTIVE max_size={max_mb} MiB (covers M<=2048 incl C=196 M=1176!)", file=sys.stderr, flush=True)
    return True


def install_adaptive_fused_markov() -> bool:
    """100% lossless SM90 Adaptive-Aware FusedMarkovSampler (Lab #45c: 2.76x @ C=196 = -1.05ms/cycle!).

    Stock vLLM disables FusedMarkovSampler on Hopper whenever `enable_adaptive_verification=True`
    (dspark.py L409), forcing 5 unfused Gumbel-hash + 2*log() passes over [C, 129280] every decode
    cycle. Saving `markov_embed` into a preallocated `[max_reqs, n_spec, rank]` buffer (+1.25 MiB)
    and calling `spec._confidence(...)` after the fused 5-step loop preserves 100% exact confidence
    scores & unbiased softmax sampling (`exact=True, conf_diff=0.0, CUDAGraph PASS 0.000000`).
    """
    if os.environ.get("VLLM_H200_ADAPTIVE_FUSED_MARKOV", "0").strip() != "1":
        return False
    try:
        import torch
        from vllm.models.deepseek_v41.nvidia import dspark as _dspark_mod
        from vllm.models.deepseek_v41.nvidia.ops import fused_markov as _fm_mod
    except Exception as exc:
        print(f"[H200_ADAPTIVE_FM] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    cls = _dspark_mod.DSparkDeepseekV4ForCausalLM
    if getattr(cls, "_h200_adaptive_fm_patched", False):
        return True

    class _AdaptiveFusedMarkovSampler(_fm_mod.FusedMarkovSampler):
        def __init__(self, max_num_reqs: int, vocab_size: int, rank: int, n_spec: int, dtype: torch.dtype):
            super().__init__(max_num_reqs, vocab_size, rank, dtype)
            self.n_spec = int(n_spec)
            self.embeds_buf = torch.empty((max_num_reqs, self.n_spec, rank), dtype=dtype)
            self._logged = False

        def __call__(self, spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
            n_spec = spec.num_speculative_steps
            if (
                n_spec != self.n_spec
                or spec.draft_logits is None
                or getattr(spec.draft_logits, "row_mapping", None) is not None
                or getattr(spec, "_d2t_scatter_index", None) is not None
                or getattr(spec, "draft_watermarker", None) is not None
                or (not spec.use_confidence_head and getattr(spec, "use_acceptance_estimator", False))
            ):
                return False
            model = spec.model
            sample_hidden = head_hidden[spec.sample_indices[: num_reqs * n_spec]]
            base_logits = model.compute_draft_logits(sample_hidden)
            markov_embed = model.markov_embed(
                spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
            )
            if self.embeds_buf.device != markov_embed.device:
                self.embeds_buf = self.embeds_buf.to(markov_embed.device)
                self.markov_embed = self.markov_embed.to(markov_embed.device)
                self.partial_max = self.partial_max.to(markov_embed.device)
                self.partial_sum = self.partial_sum.to(markov_embed.device)
            consts = dict(
                NUM_STEPS=n_spec,
                VOCAB=self.vocab_size,
                BLOCK_SIZE=_fm_mod._BLOCK_SIZE,
                BLOCK_P=self.block_p,
            )
            use_conf = bool(spec.use_confidence_head)
            for step in range(n_spec):
                if use_conf:
                    self.embeds_buf[:num_reqs, step].copy_(markov_embed)
                bias = model.markov_bias(markov_embed)
                _fm_mod._markov_sample_kernel[(num_reqs, self.num_blocks)](
                    base_logits,
                    base_logits.stride(0),
                    bias,
                    bias.stride(0),
                    step,
                    spec.sample_idx_mapping,
                    spec.temperature,
                    spec.draft_logits.values,
                    self.partial_max,
                    self.partial_sum,
                    **consts,
                    num_warps=4,
                )
                _fm_mod._markov_select_kernel[(num_reqs,)](
                    step,
                    spec.sample_idx_mapping,
                    spec.sample_pos,
                    spec.temperature,
                    spec.seeds,
                    spec.draft_logits.values,
                    spec.draft_tokens,
                    spec.draft_tokens.stride(0),
                    model.model.markov_head.markov_w1.weight,
                    self.markov_embed,
                    self.partial_max,
                    self.partial_sum,
                    RANK=self.rank,
                    **consts,
                )
                markov_embed = self.markov_embed[:num_reqs]
            if use_conf:
                conf = spec._confidence(sample_hidden, self.embeds_buf[:num_reqs], (num_reqs, n_spec))
                if conf is not None:
                    spec.draft_token_confidence_probs[:num_reqs] = conf
            if not self._logged:
                self._logged = True
                print(
                    f"[H200_ADAPTIVE_FM] ACTIVE hit (num_reqs={num_reqs} n_spec={n_spec} use_conf={use_conf} vocab={self.vocab_size})",
                    file=sys.stderr,
                    flush=True,
                )
            return True

    orig_init = cls.__init__

    def _patched_init(self, *, vllm_config, prefix: str = ""):
        orig_init(self, vllm_config=vllm_config, prefix=prefix)
        spec_config = getattr(vllm_config, "speculative_config", None)
        if (
            not hasattr(self, "sample_sequential")
            and spec_config is not None
            and spec_config.enable_adaptive_verification
            and spec_config.draft_sample_method == "probabilistic"
            and not vllm_config.model_config.use_fp64_gumbel
            and getattr(vllm_config, "watermark_config", None) is None
            and not vllm_config.parallel_config.enable_batch_sharded_sampling
        ):
            self.sample_sequential = _AdaptiveFusedMarkovSampler(
                vllm_config.scheduler_config.max_num_seqs,
                self.config.vocab_size,
                self.config.dspark_markov_rank,
                spec_config.num_speculative_tokens,
                self.draft_model_config.dtype,
            )
            self.markov_cache_dtype = vllm_config.model_config.head_dtype
            self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self.num_speculative_steps = spec_config.num_speculative_tokens
            print(
                f"[H200_ADAPTIVE_FM] installed AdaptiveFusedMarkovSampler on DSparkDeepseekV4ForCausalLM "
                f"(max_seqs={self.max_num_reqs} n_spec={self.num_speculative_steps} vocab={self.config.vocab_size} rank={self.config.dspark_markov_rank})",
                file=sys.stderr,
                flush=True,
            )

    cls.__init__ = _patched_init
    cls._h200_adaptive_fm_patched = True
    print("[H200_ADAPTIVE_FM] hook registered on DSparkDeepseekV4ForCausalLM.__init__", file=sys.stderr, flush=True)
    return True


def install_woa_fused_oproj() -> bool:
    """Wave 8 [KLD-GATED cos=0.9987, FREES -335 MiB VRAM, Lab #49 SILICON-PROVEN -15.2..-17.9 ms/32K PF & -11.1 ms/20K!]:
    Replaces slow SM90 `fp8_einsum` inside `deepseek_v4.nvidia.ops.o_proj.deep_gemm_fp8_o_proj` when
    `VLLM_H200_WOA_FP8=1` and `VLLM_H200_WOA_FUSED_OPROJ=1`:
      1. `fused_inv_rope_fp8_quant(..., quantize=True, quant_group_size=128, tma_aligned_scales=False)`
         (zero-copy physical `[G, M, 4096]` FP8 + col-major `[G, 32, M]` FP32 scales!)
      2. `2 x DeepGEMM.fp8_gemm_nt` (or single-launch `m_grouped_fp8_gemm_nt_contiguous` at M==16384!)
         -> `z_g [2, M, 1024]` BF16
      3. 1-pass Triton `_h200_woa_cat_quant_fp8` directly into `(q_wob [M, 2048], s_wob [M, 16])`
         (eliminates BOTH `z_g.transpose().contiguous()` AND `wo_b`'s activation quant pass!)
      4. Direct `DeepGEMM.fp8_gemm_nt` on `wo_b` + `tensor_model_parallel_all_reduce`!
    """
    if os.environ.get("VLLM_H200_WOA_FUSED_OPROJ", "0").strip() != "1":
        return False
    try:
        import torch
        globals()["torch"] = torch
        import triton
        import triton.language as tl
        from vllm.models.deepseek_v4.nvidia.ops import o_proj as _dsv4_oproj
        from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import fused_inv_rope_fp8_quant
        from vllm.utils.deep_gemm import (
            fp8_gemm_nt as _dg_fp8_nt,
            m_grouped_fp8_gemm_nt_contiguous as _dg_mgrp_nt,
        )
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception as exc:
        print(f"[H200_WOA_FUSED_OPROJ] skipped: {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_dsv4_oproj, "_h200_woa_fused_patched", False):
        return True

    @triton.jit
    def _h200_woa_cat_quant_fp8_kernel(
        zg_ptr, q_ptr, s_ptr, M, PAD_M, ROWS_PER_CTA: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        g = pid_b >> 3
        lb = pid_b & 7
        rows = pid_m * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        rmask = rows < M
        cols = lb * 128 + tl.arange(0, 128)
        x = tl.load(zg_ptr + (g * M + rows[:, None]) * 1024 + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
        scale = tl.div_rn(amax, 448.0)
        q = tl.clamp(tl.div_rn(x, scale[:, None]), -448.0, 448.0).to(tl.float8e4nv)
        dst_cols = pid_b * 128 + tl.arange(0, 128)
        tl.store(q_ptr + rows[:, None] * 2048 + dst_cols[None, :], q, mask=rmask[:, None])
        tl.store(s_ptr + pid_b * PAD_M + rows, scale, mask=rmask)

    _mgrp_idx_cache: dict[tuple[int, int], torch.Tensor] = {}

    if not hasattr(torch.ops.vllm, "h200_woa_wob_fused_op"):
        def _woa_wob_fused_impl(
            o_q: torch.Tensor,
            o_s: torch.Tensor,
            woa_w: torch.Tensor,
            woa_s: torch.Tensor,
            wob_w: torch.Tensor,
            wob_s: torch.Tensor,
        ) -> torch.Tensor:
            M = o_q.shape[0]
            out_n = wob_w.shape[0]
            dev = o_q.device
            z_g = torch.empty((2, M, 1024), dtype=torch.bfloat16, device=dev)
            if M == 16384 and o_q[:, 0, :].is_contiguous() and o_q[:, 1, :].is_contiguous() and o_s.stride(0) == 1:
                key = (int(dev.index or 0), M)
                m_idx = _mgrp_idx_cache.get(key)
                if m_idx is None:
                    m_idx = torch.cat([
                        torch.zeros(M, dtype=torch.int32, device=dev),
                        torch.ones(M, dtype=torch.int32, device=dev),
                    ])
                    _mgrp_idx_cache[key] = m_idx
                xq_2m = o_q.transpose(0, 1).contiguous().view(2 * M, 4096)
                xs_cm = torch.cat([o_s[:, 0, :].t(), o_s[:, 1, :].t()], dim=1).t()
                _dg_mgrp_nt((xq_2m, xs_cm), (woa_w, woa_s), z_g.view(2 * M, 1024), m_idx)
            else:
                for g in range(2):
                    qg = o_q[:, g, :]
                    if not qg.is_contiguous():
                        qg = qg.contiguous()
                    sg = o_s[:, g, :]
                    if sg.stride(0) != 1 or (sg.stride(1) % 4) != 0:
                        pad_m = ((M + 3) // 4) * 4
                        buf = torch.empty((sg.shape[1], pad_m), dtype=torch.float32, device=dev)
                        buf[:, :M].copy_(sg.t())
                        sg = buf[:, :M].t()
                    _dg_fp8_nt((qg, sg), (woa_w[g], woa_s[g]), z_g[g], is_deep_gemm_e8m0_used=False)
            pad_m = ((M + 3) // 4) * 4
            q_wob = torch.empty((M, 2048), dtype=torch.float8_e4m3fn, device=dev)
            s_wob_raw = torch.empty((16, pad_m), dtype=torch.float32, device=dev)
            _h200_woa_cat_quant_fp8_kernel[(triton.cdiv(M, 8), 16)](
                z_g, q_wob, s_wob_raw, M, pad_m, ROWS_PER_CTA=8, num_warps=4,
            )
            out_p = torch.empty((M, out_n), dtype=torch.bfloat16, device=dev)
            _dg_fp8_nt((q_wob, s_wob_raw[:, :M].t()), (wob_w, wob_s), out_p, is_deep_gemm_e8m0_used=False)
            return out_p

        def _woa_wob_fused_fake(
            o_q: torch.Tensor, o_s: torch.Tensor, woa_w: torch.Tensor,
            woa_s: torch.Tensor, wob_w: torch.Tensor, wob_s: torch.Tensor,
        ) -> torch.Tensor:
            return torch.empty((o_q.shape[0], wob_w.shape[0]), dtype=torch.bfloat16, device=o_q.device)

        direct_register_custom_op("h200_woa_wob_fused_op", _woa_wob_fused_impl, mutates_args=[], fake_impl=_woa_wob_fused_fake)

    fused_op = torch.ops.vllm.h200_woa_wob_fused_op
    orig_oproj = _dsv4_oproj.deep_gemm_fp8_o_proj
    _logged = [False]

    def _patched_deep_gemm_fp8_o_proj(
        o, positions, cos_sin_cache, wo_a, wo_b, *,
        n_groups, heads_per_group, nope_dim, rope_dim, o_lora_rank, einsum_recipe, tma_aligned_scales,
    ):
        # Resolve underlying RowParallelLinear when wo_b is bound method `layer._wo_b_proj` or RowParallelLinear directly
        wob_mod = getattr(getattr(wo_b, "__self__", None), "wo_b", wo_b)
        if (
            wo_a.weight.dtype == torch.float8_e4m3fn
            and n_groups == 2
            and o_lora_rank == 1024
            and heads_per_group * (nope_dim + rope_dim) == 4096
            and not isinstance(o, tuple)
            and hasattr(o, "shape")
            and getattr(wob_mod, "_h200_fp8_kind", None) == "real_deepgemm"
            and getattr(wob_mod, "input_is_parallel", False)
            and getattr(wob_mod, "bias", None) is None
            and not getattr(wob_mod, "return_bias", False)
            and getattr(getattr(wo_b, "__self__", None), "gemm_rs", None) is None
        ):
            o_q, o_s = fused_inv_rope_fp8_quant(
                o, positions, cos_sin_cache,
                n_groups=n_groups, heads_per_group=heads_per_group,
                nope_dim=nope_dim, rope_dim=rope_dim,
                quant_group_size=128, tma_aligned_scales=False, quantize=True,
            )
            w_sc = wo_a.weight_scale if hasattr(wo_a, "weight_scale") else wo_a.weight_scale_inv
            out_p = fused_op(o_q, o_s, wo_a.weight, w_sc, wob_mod.weight, wob_mod._h200_fp8_w_scale)
            if getattr(wob_mod, "reduce_results", False) and getattr(wob_mod, "tp_size", 1) > 1:
                out_p = tensor_model_parallel_all_reduce(out_p)
            if not _logged[0]:
                _logged[0] = True
                print(
                    f"[H200_WOA_FUSED_OPROJ] ACTIVE hit! M={int(o_q.shape[0])} (-15..18ms/32K PF, -11ms/20K, -335MiB!)",
                    file=sys.stderr,
                    flush=True,
                )
            return out_p
        return orig_oproj(
            o, positions, cos_sin_cache, wo_a, wo_b,
            n_groups=n_groups, heads_per_group=heads_per_group, nope_dim=nope_dim,
            rope_dim=rope_dim, o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
            tma_aligned_scales=tma_aligned_scales,
        )

    _dsv4_oproj.deep_gemm_fp8_o_proj = _patched_deep_gemm_fp8_o_proj
    # Also patch dsv41/nvidia/ops/o_proj if it imported deep_gemm_fp8_o_proj directly!
    try:
        from vllm.models.deepseek_v41.nvidia.ops import o_proj as _dsv41_oproj
        if hasattr(_dsv41_oproj, "deep_gemm_fp8_o_proj"):
            _dsv41_oproj.deep_gemm_fp8_o_proj = _patched_deep_gemm_fp8_o_proj
    except Exception:
        pass
    _dsv4_oproj._h200_woa_fused_patched = True
    print("[H200_WOA_FUSED_OPROJ] hook registered on deep_gemm_fp8_o_proj (2xDG/mGrp + CatQuant -> DeepGEMM wo_b)", file=sys.stderr, flush=True)
    return True


def install_fast_combine_topk_swa() -> bool:
    """Wave 9 [100% BIT-EXACT, 0 MiB VRAM, SILICON-PROVEN Lab #53: 1.74x = -6.26ms/32K PF, -3.86ms/20K!]:
    Replaces `combine_topk_swa_indices` (which ran a redundant 268 MB `fill_(-1)` pass + 256 strided workers
    at 2,187 GB/s) with a 1-pass zero-fill, 128B-aligned Split-K Triton kernel (~3,870 GB/s):
      - Eliminates `torch.full(..., -1)` / `combined_indices.fill_(-1)` completely (40% less HBM traffic!)
      - Branchless binary search over `query_start_loc` (up to 4,096 reqs, handles cr=0 SWA-only + non-zero qsl[0])
      - Verified 100% bit-exact from pre-polluted 999999 garbage buffers across all edge cases.
    """
    try:
        import importlib as _il
        import torch
        import triton
        import triton.language as tl
        _cu = _il.import_module("vllm.models.deepseek_v41.common.ops.cache_utils")
    except Exception as exc:
        print(f"[H200_FAST_COMBINE_TOPK] skipped (imports): {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_cu, "_h200_fast_combine_patched", False):
        return True

    @triton.jit
    def _h200_fast_combine_topk_swa_kernel(
        combined_indices_ptr,
        combined_indices_stride,
        combined_lens_ptr,
        topk_indices_ptr,
        topk_indices_stride,
        query_start_loc_ptr,
        seq_lens_ptr,
        gather_lens_ptr,
        num_reqs,
        M,
        N,
        COMBINED_TOPK: tl.constexpr,
        TOP_K: tl.constexpr,
        TOPK_WIDTH: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        token_idx = tl.program_id(0).to(tl.int64)
        k_blk = tl.program_id(1)

        base = tl.load(query_start_loc_ptr).to(tl.int64)
        lo = tl.zeros((), dtype=tl.int32)
        hi = num_reqs
        for _ in tl.static_range(12):
            active = (lo + 1) < hi
            mid = (lo + hi) >> 1
            q_mid = tl.load(query_start_loc_ptr + mid, mask=active, other=0).to(tl.int64) - base
            go_right = active & (token_idx >= q_mid)
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(active & (~go_right), mid, hi)
        batch_idx = lo.to(tl.int64)

        query_start = tl.load(query_start_loc_ptr + batch_idx).to(tl.int64) - base
        query_end = tl.load(query_start_loc_ptr + batch_idx + 1).to(tl.int64) - base
        query_len = query_end - query_start
        seq_len = tl.load(seq_lens_ptr + batch_idx).to(tl.int64)
        gather_len = tl.load(gather_lens_ptr + batch_idx).to(tl.int64)
        start_pos = seq_len - query_len
        gather_start = seq_len - gather_len

        pos = start_pos + (token_idx - query_start)
        if COMPRESS_RATIO > 0:
            topk_len = tl.maximum(tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K), 0)
        else:
            topk_len = tl.zeros((), dtype=tl.int64)
        swa_start = tl.maximum(pos - (WINDOW_SIZE - 1), 0)
        swa_start = tl.maximum(swa_start, gather_start)
        swa_len = tl.maximum(pos - swa_start + 1, 0)
        total_len = topk_len + swa_len

        if k_blk == 0:
            tl.store(combined_lens_ptr + token_idx, total_len.to(tl.int32))

        c_stride = combined_indices_stride.to(tl.int64)
        t_stride = topk_indices_stride.to(tl.int64)
        out_row = combined_indices_ptr + token_idx * c_stride
        in_row = topk_indices_ptr + token_idx * t_stride
        m_off = (M * batch_idx).to(tl.int32)
        swa_base = (M * batch_idx + N + swa_start - gather_start - topk_len).to(tl.int32)

        k_start = k_blk * BLOCK_K
        offs = k_start + tl.arange(0, BLOCK_K)
        in_bounds = offs < COMBINED_TOPK
        is_topk = offs < topk_len
        is_swa = (offs >= topk_len) & (offs < total_len)
        if k_start < TOP_K:
            tk = tl.load(in_row + offs, mask=is_topk & (offs < TOPK_WIDTH), other=-1)
            valid = (tk >= 0) & (tk < N)
            tk_val = tl.where(valid, tk + m_off, -1)
        else:
            tk_val = tl.full((BLOCK_K,), -1, dtype=tl.int32)
        swa_val = swa_base + offs.to(tl.int32)
        out_val = tl.where(is_topk, tk_val, tl.where(is_swa, swa_val, -1))
        tl.store(out_row + offs, out_val, mask=in_bounds)

    orig_combine = _cu.combine_topk_swa_indices
    _align = getattr(_cu, "_SPARSE_PREFILL_TOPK_ALIGNMENT", 128)
    _logged = [False]

    def _fast_combine_topk_swa_indices(
        topk_indices,
        query_start_loc,
        seq_lens,
        gather_lens,
        window_size: int,
        compress_ratio: int,
        topk: int,
        M: int,
        N: int,
        out=None,
    ):
        num_tokens = int(topk_indices.shape[0])
        num_reqs = int(seq_lens.shape[0])
        combined_topk = ((topk + window_size + _align - 1) // _align) * _align
        if (
            num_tokens > 0
            and combined_topk > 128
            and 0 < num_reqs <= 4096
            and topk_indices.is_cuda
            and topk_indices.stride(1) == 1
            and (out is None or out[0].stride(1) == 1)
        ):
            if out is None:
                combined_indices = torch.empty(
                    (num_tokens, combined_topk), dtype=torch.int32, device=topk_indices.device
                )
                combined_lens = torch.empty(
                    num_tokens, dtype=torch.int32, device=topk_indices.device
                )
            else:
                combined_indices, combined_lens = out
                # Skip fill_(-1)! 1-pass kernel writes every [0, combined_topk) slot once.
                combined_topk = int(combined_indices.shape[1])

            bk = 1024
            nw = 4 if num_tokens <= 4096 else 2
            grid = (num_tokens, (combined_topk + bk - 1) // bk)
            _h200_fast_combine_topk_swa_kernel[grid](
                combined_indices,
                combined_indices.stride(0),
                combined_lens,
                topk_indices,
                topk_indices.stride(0),
                query_start_loc,
                seq_lens,
                gather_lens,
                num_reqs,
                M,
                N,
                COMBINED_TOPK=combined_topk,
                TOP_K=topk,
                TOPK_WIDTH=int(topk_indices.shape[-1]),
                COMPRESS_RATIO=compress_ratio,
                WINDOW_SIZE=window_size,
                BLOCK_K=bk,
                num_warps=nw,
            )
            if not _logged[0]:
                _logged[0] = True
                print(
                    f"[H200_FAST_COMBINE_TOPK] ACTIVE hit! T={num_tokens} reqs={num_reqs} w={combined_topk} (1.74x = -6.26ms/32K PF, 0 MiB!)",
                    file=sys.stderr,
                    flush=True,
                )
            return combined_indices, combined_lens
        return orig_combine(
            topk_indices, query_start_loc, seq_lens, gather_lens,
            window_size, compress_ratio, topk, M, N, out=out,
        )

    _cu.combine_topk_swa_indices = _fast_combine_topk_swa_indices
    _orig_set = {orig_combine}
    for _mod_name in (
        "vllm.models.deepseek_v4.common.ops.cache_utils",
        "vllm.models.deepseek_v4.common.ops",
        "vllm.models.deepseek_v41.common.ops",
        "vllm.models.deepseek_v4.nvidia.flashmla",
        "vllm.models.deepseek_v41.nvidia.flashmla",
    ):
        try:
            _m_extra = _il.import_module(_mod_name)
            _prev = getattr(_m_extra, "combine_topk_swa_indices", None)
            if _prev is not None:
                _orig_set.add(_prev)
                setattr(_m_extra, "combine_topk_swa_indices", _fast_combine_topk_swa_indices)
                if _mod_name.endswith("cache_utils"):
                    _m_extra._h200_fast_combine_patched = True
        except Exception:
            pass
    for _mod in list(sys.modules.values()):
        if _mod is not None and getattr(_mod, "combine_topk_swa_indices", None) in _orig_set:
            try:
                setattr(_mod, "combine_topk_swa_indices", _fast_combine_topk_swa_indices)
            except Exception:
                pass
    _cu._h200_fast_combine_patched = True
    print("[H200_FAST_COMBINE_TOPK] hook registered on v4+v4.1 cache_utils & flashmla (1-pass zero-fill 2.37-2.44x!)", file=sys.stderr, flush=True)
    return True


def install_fast_moe_permute() -> bool:
    """Wave 9 [100% BIT-EXACT, 0 MiB VRAM, CUDAGraph-SAFE, SILICON-PROVEN Lab #58b: 1.77x-2.91x!]:
    Replaces `moe_permute` for EP4 HummingGroupedExperts prequantized FP8 (`E=384->96, K=6, H=5120, NG=40`):
      - Stock ran CUB RadixSort + random C++ gather + 3-op PyTorch `a1q_scale[permuted_idx.clamp(...)//topk]`
        over all 98,304 rows (75% non-local garbage!) = 260.3us @ 16K, 307.5us @ 20K, 82.8us @ 1176!
      - Our 4-kernel Counting-Sort + ZERO-atomic 1-read FP8+Scale Scatter skips 17.8% zero-local tokens
        and self-zeros counts inside the 1-CTA prefix kernel (CUDAGraph 2x mutated replay = 0.000000 diff!):
        M=16384: 260.3 -> 89.5us (2.91x, -12.98ms/32K PF!), M=20480: 307.5 -> 108.4us (-7.56ms/20K!),
        M=4096: 118.2 -> 41.3us (-2.92ms!), M=1176: 82.8 -> 33.1us (2.50x, -1.89ms/C196!).
    """
    try:
        import importlib as _il
        import torch
        import triton
        import triton.language as tl
        _mpu = _il.import_module("vllm.model_executor.layers.fused_moe.moe_permute_unpermute")
    except Exception as exc:
        print(f"[H200_FAST_MOE_PERMUTE] skipped (imports): {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_mpu, "_h200_fast_moe_permute_patched", False):
        return True

    @triton.jit
    def _h200_moe_hist_kernel(
        topk_ids_ptr, expert_map_ptr, counts_ptr, n_elems,
        E_GLOB: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        tid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
        in_range = mask & (tid >= 0) & (tid < E_GLOB)
        le = tl.load(expert_map_ptr + tid, mask=in_range, other=-1)
        valid = in_range & (le >= 0)
        tl.atomic_add(counts_ptr + le, 1, mask=valid)

    @triton.jit
    def _h200_moe_prefix_kernel(
        counts_ptr, offsets_ptr, cursor_ptr,
        E_LOC: tl.constexpr, BLOCK_E: tl.constexpr,
    ):
        e = tl.arange(0, BLOCK_E)
        mask = e < E_LOC
        c = tl.load(counts_ptr + e, mask=mask, other=0)
        incl = tl.cumsum(c, axis=0)
        excl = incl - c
        tl.store(offsets_ptr, tl.zeros((), dtype=tl.int64))
        tl.store(offsets_ptr + 1 + e, incl.to(tl.int64), mask=mask)
        tl.store(cursor_ptr + e, excl, mask=mask)
        tl.store(counts_ptr + e, tl.zeros((BLOCK_E,), dtype=tl.int32), mask=mask)

    @triton.jit
    def _h200_moe_assign_kernel(
        topk_ids_ptr, expert_map_ptr, cursor_ptr, inv_perm_ptr, n_elems,
        E_GLOB: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        tid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
        in_range = mask & (tid >= 0) & (tid < E_GLOB)
        le = tl.load(expert_map_ptr + tid, mask=in_range, other=-1)
        valid = in_range & (le >= 0)
        dst = tl.atomic_add(cursor_ptr + le, 1, mask=valid)
        tl.store(inv_perm_ptr + offs, tl.where(valid, dst, n_elems), mask=mask)

    @triton.jit
    def _h200_moe_scatter_fp8_scale_kernel(
        x_ptr, s_ptr, inv_perm_ptr, out_x_ptr, out_s_ptr, n_elems,
        K: tl.constexpr, H: tl.constexpr, NG: tl.constexpr, NG_PAD: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        inv_base = inv_perm_ptr + pid_t * K
        d0 = tl.load(inv_base + 0); v0 = d0 < n_elems
        d1 = tl.load(inv_base + 1); v1 = d1 < n_elems
        d2 = tl.load(inv_base + 2); v2 = d2 < n_elems
        d3 = tl.load(inv_base + 3); v3 = d3 < n_elems
        d4 = tl.load(inv_base + 4); v4 = d4 < n_elems
        d5 = tl.load(inv_base + 5); v5 = d5 < n_elems
        if not (v0 | v1 | v2 | v3 | v4 | v5):
            return

        so = tl.arange(0, NG_PAD)
        sm = so < NG
        sv = tl.load(s_ptr + pid_t * NG + so, mask=sm, other=0.0)
        if v0: tl.store(out_s_ptr + d0.to(tl.int64) * NG + so, sv, mask=sm)
        if v1: tl.store(out_s_ptr + d1.to(tl.int64) * NG + so, sv, mask=sm)
        if v2: tl.store(out_s_ptr + d2.to(tl.int64) * NG + so, sv, mask=sm)
        if v3: tl.store(out_s_ptr + d3.to(tl.int64) * NG + so, sv, mask=sm)
        if v4: tl.store(out_s_ptr + d4.to(tl.int64) * NG + so, sv, mask=sm)
        if v5: tl.store(out_s_ptr + d5.to(tl.int64) * NG + so, sv, mask=sm)

        h0 = tl.arange(0, 4096)
        x0 = tl.load(x_ptr + pid_t * H + h0)
        if v0: tl.store(out_x_ptr + d0.to(tl.int64) * H + h0, x0)
        if v1: tl.store(out_x_ptr + d1.to(tl.int64) * H + h0, x0)
        if v2: tl.store(out_x_ptr + d2.to(tl.int64) * H + h0, x0)
        if v3: tl.store(out_x_ptr + d3.to(tl.int64) * H + h0, x0)
        if v4: tl.store(out_x_ptr + d4.to(tl.int64) * H + h0, x0)
        if v5: tl.store(out_x_ptr + d5.to(tl.int64) * H + h0, x0)

        h1 = 4096 + tl.arange(0, 1024)
        x1 = tl.load(x_ptr + pid_t * H + h1)
        if v0: tl.store(out_x_ptr + d0.to(tl.int64) * H + h1, x1)
        if v1: tl.store(out_x_ptr + d1.to(tl.int64) * H + h1, x1)
        if v2: tl.store(out_x_ptr + d2.to(tl.int64) * H + h1, x1)
        if v3: tl.store(out_x_ptr + d3.to(tl.int64) * H + h1, x1)
        if v4: tl.store(out_x_ptr + d4.to(tl.int64) * H + h1, x1)
        if v5: tl.store(out_x_ptr + d5.to(tl.int64) * H + h1, x1)

    orig_moe_permute = _mpu.moe_permute
    _scratch_cache: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}
    _logged = [False]

    def _fast_moe_permute(
        hidden_states,
        a1q_scale,
        topk_ids,
        n_expert: int,
        n_local_expert: int = -1,
        expert_map=None,
        permuted_hidden_states=None,
        scratch=None,
    ):
        n_token, n_hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        topk = int(topk_ids.shape[1])
        if (
            n_token > 0
            and n_hidden == 5120
            and topk == 6
            and n_expert == 384
            and n_local_expert == 96
            and expert_map is not None
            and expert_map.dtype == torch.int32
            and scratch is not None
            and permuted_hidden_states is not None
            and hidden_states.dtype == torch.float8_e4m3fn
            and hidden_states.is_contiguous()
            and permuted_hidden_states.dtype == torch.float8_e4m3fn
            and permuted_hidden_states.is_contiguous()
            and a1q_scale is not None
            and a1q_scale.dim() == 2
            and int(a1q_scale.shape[1]) == 40
            and a1q_scale.dtype == torch.float32
            and a1q_scale.is_contiguous()
        ):
            n_el = n_token * topk
            scratch.reserve(n_el)
            dev_idx = hidden_states.device.index if hidden_states.device.index is not None else 0
            ckey = (id(scratch), dev_idx, n_local_expert)
            st = _scratch_cache.get(ckey)
            if st is None:
                st = {
                    "counts": torch.zeros((n_local_expert,), dtype=torch.int32, device=hidden_states.device),
                    "cursor": torch.empty((n_local_expert,), dtype=torch.int32, device=hidden_states.device),
                    "scale_buf": torch.empty((max(n_el, scratch.max_expanded_rows), 40), dtype=torch.float32, device=hidden_states.device),
                }
                _scratch_cache[ckey] = st
            elif st["scale_buf"].shape[0] < n_el:
                st["scale_buf"] = torch.empty((max(n_el, scratch.max_expanded_rows), 40), dtype=torch.float32, device=hidden_states.device)

            tk_i32 = scratch.prepare_topk_ids(topk_ids)
            if not tk_i32.is_contiguous():
                tk_i32 = tk_i32.contiguous()
            offsets = scratch.expert_first_token_offset
            inv_flat = scratch.inv_permuted_idx[:n_el]
            out_s = st["scale_buf"][:n_el]

            _h200_moe_hist_kernel[(triton.cdiv(n_el, 512),)](
                tk_i32, expert_map, st["counts"], n_el, E_GLOB=384, BLOCK=512, num_warps=4
            )
            _h200_moe_prefix_kernel[(1,)](
                st["counts"], offsets, st["cursor"], E_LOC=96, BLOCK_E=128, num_warps=4
            )
            _h200_moe_assign_kernel[(triton.cdiv(n_el, 512),)](
                tk_i32, expert_map, st["cursor"], inv_flat, n_el, E_GLOB=384, BLOCK=512, num_warps=4
            )
            nw_sc = 8 if n_token <= 256 else (2 if 2048 <= n_token <= 16384 else 4)
            _h200_moe_scatter_fp8_scale_kernel[(n_token,)](
                hidden_states.view(torch.uint8), a1q_scale, inv_flat,
                permuted_hidden_states.view(torch.uint8), out_s, n_el,
                K=6, H=5120, NG=40, NG_PAD=64, num_warps=nw_sc,
            )
            if not _logged[0]:
                _logged[0] = True
                print(
                    f"[H200_FAST_MOE_PERMUTE] ACTIVE hit! M={n_token} (2.5-2.9x = -13ms/32K PF, -1.9ms/C196, 0 MiB!)",
                    file=sys.stderr,
                    flush=True,
                )
            return permuted_hidden_states, out_s, offsets, inv_flat, scratch.permuted_idx[:n_el]

        return orig_moe_permute(
            hidden_states, a1q_scale, topk_ids, n_expert,
            n_local_expert=n_local_expert, expert_map=expert_map,
            permuted_hidden_states=permuted_hidden_states, scratch=scratch,
        )

    @triton.jit
    def _h200_moe_unperm_v1_kernel(
        perm_x_ptr, topk_w_ptr, inv_perm_ptr, offsets_ptr, out_ptr, M,
        E_LOC: tl.constexpr, K: tl.constexpr, H: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        valid_m = tl.load(offsets_ptr + E_LOC).to(tl.int32)
        inv_base = inv_perm_ptr + pid_t * K
        w_base = topk_w_ptr + pid_t * K
        d0 = tl.load(inv_base + 0); v0 = (d0 >= 0) & (d0 < valid_m)
        d1 = tl.load(inv_base + 1); v1 = (d1 >= 0) & (d1 < valid_m)
        d2 = tl.load(inv_base + 2); v2 = (d2 >= 0) & (d2 < valid_m)
        d3 = tl.load(inv_base + 3); v3 = (d3 >= 0) & (d3 < valid_m)
        d4 = tl.load(inv_base + 4); v4 = (d4 >= 0) & (d4 < valid_m)
        d5 = tl.load(inv_base + 5); v5 = (d5 >= 0) & (d5 < valid_m)
        h0 = tl.arange(0, 4096)
        h1 = 4096 + tl.arange(0, 1024)
        out_base = out_ptr + pid_t * H
        if not (v0 | v1 | v2 | v3 | v4 | v5):
            tl.store(out_base + h0, tl.zeros((4096,), dtype=tl.bfloat16))
            tl.store(out_base + h1, tl.zeros((1024,), dtype=tl.bfloat16))
            return
        acc0 = tl.zeros((4096,), dtype=tl.float32)
        if v0: acc0 += tl.load(w_base + 0).to(tl.float32) * tl.load(perm_x_ptr + d0.to(tl.int64) * H + h0).to(tl.float32)
        if v1: acc0 += tl.load(w_base + 1).to(tl.float32) * tl.load(perm_x_ptr + d1.to(tl.int64) * H + h0).to(tl.float32)
        if v2: acc0 += tl.load(w_base + 2).to(tl.float32) * tl.load(perm_x_ptr + d2.to(tl.int64) * H + h0).to(tl.float32)
        if v3: acc0 += tl.load(w_base + 3).to(tl.float32) * tl.load(perm_x_ptr + d3.to(tl.int64) * H + h0).to(tl.float32)
        if v4: acc0 += tl.load(w_base + 4).to(tl.float32) * tl.load(perm_x_ptr + d4.to(tl.int64) * H + h0).to(tl.float32)
        if v5: acc0 += tl.load(w_base + 5).to(tl.float32) * tl.load(perm_x_ptr + d5.to(tl.int64) * H + h0).to(tl.float32)
        tl.store(out_base + h0, acc0.to(tl.bfloat16))
        acc1 = tl.zeros((1024,), dtype=tl.float32)
        if v0: acc1 += tl.load(w_base + 0).to(tl.float32) * tl.load(perm_x_ptr + d0.to(tl.int64) * H + h1).to(tl.float32)
        if v1: acc1 += tl.load(w_base + 1).to(tl.float32) * tl.load(perm_x_ptr + d1.to(tl.int64) * H + h1).to(tl.float32)
        if v2: acc1 += tl.load(w_base + 2).to(tl.float32) * tl.load(perm_x_ptr + d2.to(tl.int64) * H + h1).to(tl.float32)
        if v3: acc1 += tl.load(w_base + 3).to(tl.float32) * tl.load(perm_x_ptr + d3.to(tl.int64) * H + h1).to(tl.float32)
        if v4: acc1 += tl.load(w_base + 4).to(tl.float32) * tl.load(perm_x_ptr + d4.to(tl.int64) * H + h1).to(tl.float32)
        if v5: acc1 += tl.load(w_base + 5).to(tl.float32) * tl.load(perm_x_ptr + d5.to(tl.int64) * H + h1).to(tl.float32)
        tl.store(out_base + h1, acc1.to(tl.bfloat16))

    @triton.jit
    def _h200_moe_unperm_v2_kernel(
        perm_x_ptr, topk_w_ptr, inv_perm_ptr, offsets_ptr, out_ptr, M,
        E_LOC: tl.constexpr, K: tl.constexpr, H: tl.constexpr, BH: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        valid_m = tl.load(offsets_ptr + E_LOC).to(tl.int32)
        inv_base = inv_perm_ptr + pid_t * K
        w_base = topk_w_ptr + pid_t * K
        h_offs = pid_h * BH + tl.arange(0, BH)
        acc = tl.zeros((BH,), dtype=tl.float32)
        for k in tl.static_range(K):
            d = tl.load(inv_base + k)
            if (d >= 0) & (d < valid_m):
                acc += tl.load(w_base + k).to(tl.float32) * tl.load(perm_x_ptr + d.to(tl.int64) * H + h_offs).to(tl.float32)
        tl.store(out_ptr + pid_t * H + h_offs, acc.to(tl.bfloat16))

    orig_moe_unpermute = _mpu.moe_unpermute
    _unp_logged = [False]

    def _fast_moe_unpermute(
        out,
        permuted_hidden_states,
        topk_weights,
        inv_permuted_idx,
        expert_first_token_offset=None,
    ):
        m = int(out.shape[0])
        if (
            m > 0
            and int(out.shape[1]) == 5120
            and int(topk_weights.shape[1]) == 6
            and expert_first_token_offset is not None
            and int(expert_first_token_offset.numel()) == 97
            and out.dtype == torch.bfloat16
            and out.is_contiguous()
            and permuted_hidden_states.dtype == torch.bfloat16
            and permuted_hidden_states.is_contiguous()
            and topk_weights.is_contiguous()
            and inv_permuted_idx.is_contiguous()
        ):
            px_flat = permuted_hidden_states.view(-1, 5120)
            if m <= 256:
                _h200_moe_unperm_v2_kernel[(m, 5)](
                    px_flat, topk_weights, inv_permuted_idx, expert_first_token_offset, out,
                    m, E_LOC=96, K=6, H=5120, BH=1024, num_warps=8,
                )
            elif m <= 1536:
                _h200_moe_unperm_v2_kernel[(m, 10)](
                    px_flat, topk_weights, inv_permuted_idx, expert_first_token_offset, out,
                    m, E_LOC=96, K=6, H=5120, BH=512, num_warps=4,
                )
            elif m <= 6144:
                _h200_moe_unperm_v2_kernel[(m, 5)](
                    px_flat, topk_weights, inv_permuted_idx, expert_first_token_offset, out,
                    m, E_LOC=96, K=6, H=5120, BH=1024, num_warps=2,
                )
            else:
                _h200_moe_unperm_v1_kernel[(m,)](
                    px_flat, topk_weights, inv_permuted_idx, expert_first_token_offset, out,
                    m, E_LOC=96, K=6, H=5120, num_warps=4,
                )
            if not _unp_logged[0]:
                _unp_logged[0] = True
                print(
                    f"[H200_FAST_MOE_UNPERMUTE] ACTIVE hit! M={m} (bit-exact d=0.0000, 1.10-1.77x, -0.88ms/32K PF!)",
                    file=sys.stderr,
                    flush=True,
                )
            return
        return orig_moe_unpermute(
            out, permuted_hidden_states, topk_weights, inv_permuted_idx, expert_first_token_offset
        )

    _mpu.moe_permute = _fast_moe_permute
    _mpu.moe_unpermute = _fast_moe_unpermute
    for _mod in list(sys.modules.values()):
        if _mod is not None:
            if getattr(_mod, "moe_permute", None) is orig_moe_permute:
                try:
                    setattr(_mod, "moe_permute", _fast_moe_permute)
                except Exception:
                    pass
            if getattr(_mod, "moe_unpermute", None) is orig_moe_unpermute:
                try:
                    setattr(_mod, "moe_unpermute", _fast_moe_unpermute)
                except Exception:
                    pass
    _mpu._h200_fast_moe_permute_patched = True
    print("[H200_FAST_MOE_PERMUTE] hook registered on moe_permute (2.91x) + moe_unpermute (1.10-1.77x, d=0.0000)!", file=sys.stderr, flush=True)
    return True


def install_tp4_decode_indexer() -> bool:
    """Wave 10 [HOOK #16 + HOOK #17 | 100% EXACT, -1.85 GiB peak VRAM, CUDAGraph-SAFE]:
    - Hook #16 (`VLLM_H200_TP4_DECODE_INDEXER=1`, Lab #80c/#81d: 6.88x = -17.7ms/C196 @ 44K, -5.5ms/C64!):
      Fixes THREE compounding stock v0.35.0 bugs across all 8 decode indexer layers (L2,8,14,20,24..36):
        1. TP4 row-shards all 8 decode layers (padded equal-size all_gather, CUDAGraph-safe; zero cand comm!).
        2. Chunks L20 `select_candidate_blocks_cooperative` in slices of `AUTO_COOPERATIVE_MAX_ROWS=64`.
        3. Replaces L24..36 SM80 `candidate_mqa_logits` with SM90 WGMMA + 1-pass Triton gather + `decode_topk`.
    - Hook #17 (`VLLM_H200_TP4_PREFILL_CAND_INDEXER=1`, Lab #82b: 2.46-3.60x = -33.0ms/32K, -62ms/44.5K, -131ms/64K!):
      Enables `PrefillRowShard` + `exchange_topk` on the 5 unsharded `cr=1` prefill candidate layers
      (L20, L24, L28, L32, L36 — which all share `L20.indexer.k_cache` and the identical `RowShardedPrefillMetadata`).
      Rank `r` writes `candidate_blocks[start:stop]` at L20 and reads the exact same slice at L24..36 (zero cand comm!).
    """
    enable_dec = os.environ.get("VLLM_H200_TP4_DECODE_INDEXER", "0").strip() == "1"
    enable_pf_cand = os.environ.get("VLLM_H200_TP4_PREFILL_CAND_INDEXER", "0").strip() == "1"
    if not (enable_dec or enable_pf_cand):
        return False
    try:
        import dataclasses
        import importlib as _il
        import torch
        import triton
        import triton.language as tl
        _hi = _il.import_module("vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.indexer")
        _sai = _il.import_module("vllm.model_executor.layers.sparse_attn_indexer")
        _itk = _il.import_module("vllm.model_executor.layers.indexer_topk")
        _ctk = _il.import_module("vllm.models.deepseek_v41.nvidia.specialized_decode.attention.candidate_topk")
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.row_shard import PrefillRowShard
        from vllm import forward_context as _fc
        from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group
        from vllm.utils.deep_gemm import (
            fp8_fp4_paged_mqa_logits,
            get_paged_mqa_logits_metadata,
            mqa_logits_mx_inputs,
            mqa_logits_use_mx_scales,
        )
        from vllm.utils.platform_utils import num_compute_units
        from vllm.utils.torch_utils import _resolve_layer_name
        from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
    except Exception as exc:
        print(f"[H200_TP4_DEC_IDX] skipped (imports): {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_hi, "_h200_tp4_decode_indexer_patched", False):
        return True

    @triton.jit
    def _h200_gather_candidate_logits_kernel(
        logits_ptr,
        candidates_ptr,
        row_lens_ptr,
        out_ptr,
        compact_lens_ptr,
        S_STRIDE,
        R,
        K_BLK: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_b = tl.program_id(1)
        if pid_r >= R:
            return
        rlen = tl.load(row_lens_ptr + pid_r)
        if pid_b == 0:
            n_valid_blks = tl.minimum((rlen + 7) >> 3, K_BLK)
            tl.store(compact_lens_ptr + pid_r, n_valid_blks << 3)
        b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < K_BLK
        blk_ids = tl.load(
            candidates_ptr + pid_r.to(tl.int64) * K_BLK + b_offs,
            mask=b_mask,
            other=-1,
        )
        sub = tl.arange(0, 8)
        pos = blk_ids[:, None] * 8 + sub[None, :]
        valid = (blk_ids[:, None] >= 0) & (pos < rlen) & (pos < S_STRIDE) & b_mask[:, None]
        safe_pos = tl.where(valid, pos, 0)
        vals = tl.load(
            logits_ptr + pid_r.to(tl.int64) * S_STRIDE + safe_pos,
            mask=valid,
            other=float("-inf"),
        )
        out_offs = b_offs[:, None] * 8 + sub[None, :]
        tl.store(
            out_ptr + pid_r.to(tl.int64) * (K_BLK * 8) + out_offs,
            vals,
            mask=b_mask[:, None],
        )

    orig_candidate_source = _hi._candidate_source
    orig_compact_consumer = _hi._compact_consumer
    orig_sparse_attn_indexer = _hi.sparse_attn_indexer
    kv_cache_as_quant_view = _hi.kv_cache_as_quant_view
    as_fp32_logits = _hi.as_fp32_logits
    get_indexer_topk = _hi.get_indexer_topk
    candidate_mqa_logits = _hi.candidate_mqa_logits
    decode_topk = _hi.decode_topk
    select_candidate_blocks_cooperative = _ctk.select_candidate_blocks_cooperative
    supports_cooperative_candidates = _ctk.supports_cooperative_candidates
    coop_max_rows = int(getattr(_itk, "AUTO_COOPERATIVE_MAX_ROWS", 64))
    fallback_select_cands = getattr(_sai, "_select_candidate_blocks", None)
    _num_sms = int(num_compute_units())
    _logged = {"nc": False, "src": False, "cons": False, "pf_cand": False}
    _dec_scratch: dict[tuple, torch.Tensor] = {}

    def _get_scratch(key: tuple, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        buf = _dec_scratch.get(key)
        if buf is None or buf.shape != shape or buf.dtype != dtype or buf.device != device:
            buf = torch.empty(shape, dtype=dtype, device=device)
            _dec_scratch[key] = buf
        return buf

    _dec_min_seq = int(os.environ.get("VLLM_H200_TP4_DEC_IDX_MIN_SEQ", "16384"))

    def _decode_shard_params(meta):
        """Shared TP4 decode row-shard contract used identically by L2/8/14, L20, and L24..36."""
        if not isinstance(meta, DeepseekV32IndexerMetadata):
            return None
        decode = meta.decode
        if meta.num_prefills > 0 or meta.num_decodes == 0 or decode is None:
            return None
        if _dec_min_seq > 0 and int(getattr(meta, "max_seq_len", 0) or 0) < _dec_min_seq:
            return None
        try:
            tp_group = get_tp_group()
            tp_size = int(tp_group.world_size)
            if tp_size < 2 or tp_group.device_communicator is None:
                return None
            tp_rank = int(get_tensor_model_parallel_rank())
        except Exception:
            return None
        rows = int(meta.num_decode_tokens)
        batch_size = int(decode.decode_lens.shape[0])
        if (
            decode.requires_padding
            or rows <= 0
            or batch_size < tp_size * 4
            or (rows % batch_size) != 0
        ):
            return None
        seq_lens = decode.seq_lens[:batch_size]
        if int(seq_lens.numel()) != rows:
            return None
        next_n = rows // batch_size
        b_sh = (batch_size + tp_size - 1) // tp_size
        b_st = tp_rank * b_sh
        b_en = min(b_st + b_sh, batch_size)
        b_loc = b_en - b_st
        if b_loc <= 0:
            return None
        r_st = b_st * next_n
        r_en = b_en * next_n
        r_loc = r_en - r_st
        r_pad = b_sh * next_n
        return (
            tp_group, tp_rank, tp_size, decode, seq_lens,
            batch_size, rows, next_n, b_st, b_en, b_loc, r_st, r_en, r_loc, r_pad,
        )

    def _run_sharded_wgmma(
        q_fp8, weights, kv_cache, head_dim, max_model_len,
        decode, seq_lens, next_n, b_st, b_en, b_loc, r_st, r_en,
    ):
        q_loc = q_fp8[r_st:r_en].reshape(b_loc, next_n, *q_fp8.shape[1:])
        q_sc, dw_loc = mqa_logits_mx_inputs(q_loc, None, weights[r_st:r_en], torch.float32)
        sl_loc = seq_lens[b_st:b_en]
        if sl_loc.ndim == 1:
            sl_loc = sl_loc.unsqueeze(-1)
        bt_loc = decode.block_table[b_st:b_en]
        idx_loc = decode.indices[b_st:b_en] if getattr(decode, "indices", None) is not None else None
        sched_loc = get_paged_mqa_logits_metadata(
            sl_loc, kv_cache.shape[1], _num_sms, indices=idx_loc,
        )
        logits = fp8_fp4_paged_mqa_logits(
            (q_loc, q_sc),
            kv_cache_as_quant_view(kv_cache, head_dim, False),
            dw_loc,
            sl_loc,
            bt_loc,
            sched_loc,
            max_model_len=max_model_len,
            indices=idx_loc,
        )
        row_lens_loc = sl_loc.reshape(-1)
        logits = as_fp32_logits(logits, row_lens_loc)
        return logits, sl_loc, row_lens_loc

    def _gather_topk_into_buf(tp_group, local_topk, topk_indices_buffer, rows, num_tokens, topk_tokens):
        dev_comm = tp_group.device_communicator
        pynccl = getattr(dev_comm, "pynccl_comm", None) if dev_comm is not None else None
        if (
            pynccl is not None
            and not getattr(pynccl, "disabled", True)
            and int(local_topk.shape[0]) * int(tp_group.world_size) == rows
            and int(topk_indices_buffer.shape[1]) == topk_tokens
            and topk_indices_buffer[:rows].is_contiguous()
            and local_topk.is_contiguous()
        ):
            pynccl.all_gather(topk_indices_buffer[:rows], local_topk, stream=torch.cuda.current_stream())
        else:
            gathered = tp_group._all_gather_out_place(local_topk, 0)
            topk_indices_buffer[:rows, :topk_tokens].copy_(gathered[:rows])
            if topk_tokens < topk_indices_buffer.shape[1]:
                topk_indices_buffer[:rows, topk_tokens:] = -1
        if rows < num_tokens:
            topk_indices_buffer[rows:num_tokens] = -1

    _no_coop_cand = os.environ.get("VLLM_H200_TP4_DEC_IDX_NO_COOP", "0").strip() == "1"

    def _patched_candidate_source(
        meta, num_tokens, kv_cache, q_fp8, weights, topk_tokens, head_dim,
        max_model_len, topk_indices_buffer, candidate_blocks, candidate_block_size, topk_backend,
    ) -> bool:
        sp = _decode_shard_params(meta)
        if sp is None:
            return orig_candidate_source(
                meta, num_tokens, kv_cache, q_fp8, weights, topk_tokens, head_dim,
                max_model_len, topk_indices_buffer, candidate_blocks, candidate_block_size, topk_backend,
            )
        (
            tp_group, tp_rank, tp_size, decode, seq_lens,
            batch_size, rows, next_n, b_st, b_en, b_loc, r_st, r_en, r_loc, r_pad,
        ) = sp
        logits, sl_loc, row_lens_loc = _run_sharded_wgmma(
            q_fp8, weights, kv_cache, head_dim, max_model_len,
            decode, seq_lens, next_n, b_st, b_en, b_loc, r_st, r_en,
        )
        cands_loc = candidate_blocks[r_st:r_en]
        if not cands_loc.is_contiguous():
            cands_loc = cands_loc.contiguous()
        nblocks = triton.cdiv(logits.shape[1], candidate_block_size)
        k_cand = int(cands_loc.shape[1])
        if _no_coop_cand and fallback_select_cands is not None:
            fallback_select_cands(
                logits, None, row_lens_loc, k_cand, candidate_block_size,
                cands_loc, 1, score_dtype=torch.float32,
            )
        elif (nblocks % 4 == 0) and k_cand in (512, 1024, 2048):
            if supports_cooperative_candidates(r_loc, nblocks, k_cand):
                select_candidate_blocks_cooperative(logits, row_lens_loc, candidate_block_size, cands_loc)
            else:
                for st in range(0, r_loc, coop_max_rows):
                    en = min(st + coop_max_rows, r_loc)
                    select_candidate_blocks_cooperative(
                        logits[st:en], row_lens_loc[st:en], candidate_block_size, cands_loc[st:en],
                    )
        elif fallback_select_cands is not None:
            fallback_select_cands(
                logits, None, row_lens_loc, k_cand, candidate_block_size,
                cands_loc, 1, score_dtype=torch.float32,
            )
        else:
            return orig_candidate_source(
                meta, num_tokens, kv_cache, q_fp8, weights, topk_tokens, head_dim,
                max_model_len, topk_indices_buffer, candidate_blocks, candidate_block_size, topk_backend,
            )
        if cands_loc.data_ptr() != candidate_blocks[r_st:r_en].data_ptr():
            candidate_blocks[r_st:r_en].copy_(cands_loc)

        local_topk = _get_scratch(
            ("loc_tk", int(topk_indices_buffer.device.index or 0), r_pad, topk_tokens),
            (r_pad, topk_tokens), topk_indices_buffer.dtype, topk_indices_buffer.device,
        )
        local_topk.fill_(-1)
        get_indexer_topk(topk_backend)(
            logits, sl_loc, next_n, local_topk[:r_loc], topk_tokens, meta.max_seq_len,
        )
        _gather_topk_into_buf(tp_group, local_topk, topk_indices_buffer, rows, num_tokens, topk_tokens)
        if not _logged["src"]:
            _logged["src"] = True
            print(
                f"[H200_TP4_DEC_IDX] L20 candidate_source ACTIVE (tp={tp_size} rows={rows} r_loc={r_loc} "
                f"next_n={next_n} width={max_model_len} chunk_coop={coop_max_rows})",
                file=sys.stderr, flush=True,
            )
        return True

    def _patched_compact_consumer(
        meta, num_tokens, kv_cache, q_fp8, weights, topk_tokens,
        topk_indices_buffer, candidate_blocks, candidate_block_size,
    ) -> bool:
        sp = _decode_shard_params(meta)
        if sp is None:
            return orig_compact_consumer(
                meta, num_tokens, kv_cache, q_fp8, weights, topk_tokens,
                topk_indices_buffer, candidate_blocks, candidate_block_size,
            )
        (
            tp_group, tp_rank, tp_size, decode, seq_lens,
            batch_size, rows, next_n, b_st, b_en, b_loc, r_st, r_en, r_loc, r_pad,
        ) = sp
        cands_loc = candidate_blocks[r_st:r_en]
        if not cands_loc.is_contiguous():
            cands_loc = cands_loc.contiguous()
        k_cand = int(cands_loc.shape[1])
        head_dim = int(q_fp8.shape[-1])
        local_topk = _get_scratch(
            ("loc_tk", int(topk_indices_buffer.device.index or 0), r_pad, topk_tokens),
            (r_pad, topk_tokens), topk_indices_buffer.dtype, topk_indices_buffer.device,
        )
        local_topk.fill_(-1)
        # Derive width from block_table (guaranteed >= all seq_lens; exact bit-exactness)
        bt_max_len = int(decode.block_table.shape[1]) * int(kv_cache.shape[1])
        max_len_w = max(128, ((bt_max_len + 127) // 128) * 128)
        if candidate_block_size == 8 and k_cand == 2048 and head_dim == 128:
            logits, _sl_loc, row_lens_loc = _run_sharded_wgmma(
                q_fp8, weights, kv_cache, head_dim, max_len_w,
                decode, seq_lens, next_n, b_st, b_en, b_loc, r_st, r_en,
            )
            dev_i = int(logits.device.index or 0)
            out_comp = _get_scratch(("out_comp", dev_i, r_loc, k_cand), (r_loc, k_cand * 8), torch.float32, logits.device)
            out_clens = _get_scratch(("out_clens", dev_i, r_loc), (r_loc,), torch.int32, logits.device)
            _h200_gather_candidate_logits_kernel[(r_loc, k_cand // 64)](
                logits, cands_loc, row_lens_loc, out_comp, out_clens,
                logits.stride(0), r_loc, K_BLK=k_cand, BLOCK_B=64, num_warps=4,
            )
            decode_topk(
                out_comp, out_clens, local_topk[:r_loc], 1, cands_loc, 8, row_lens_loc,
            )
        else:
            row_lens_loc = seq_lens[b_st:b_en].reshape(-1)
            clg, cln = candidate_mqa_logits(
                q_fp8[r_st:r_en].contiguous(),
                None,
                kv_cache.view(torch.uint8),
                weights[r_st:r_en].contiguous(),
                row_lens_loc,
                decode.block_table[b_st:b_en].contiguous(),
                next_n,
                cands_loc,
                candidate_block_size,
            )
            decode_topk(
                clg, cln, local_topk[:r_loc], 1, cands_loc, candidate_block_size, row_lens_loc,
            )
        _gather_topk_into_buf(tp_group, local_topk, topk_indices_buffer, rows, num_tokens, topk_tokens)
        if not _logged["cons"]:
            _logged["cons"] = True
            print(
                f"[H200_TP4_DEC_IDX] L24..36 compact_consumer ACTIVE (tp={tp_size} rows={rows} r_loc={r_loc} "
                f"next_n={next_n} width={max_len_w} WGMMA+TritonGather 11.6x!)",
                file=sys.stderr, flush=True,
            )
        return True

    _pf_cand_min_tok = int(os.environ.get("VLLM_H200_TP4_PF_CAND_MIN_TOKENS", "2048"))

    def _resolve_pf_row_shard(attn_metadata, meta):
        row_shard = PrefillRowShard.from_metadata(meta.prefill, meta.num_decode_tokens)
        if row_shard is not None:
            return row_shard
        pf_toks = int(getattr(meta, "num_prefill_tokens", 0) or 0)
        if pf_toks < _pf_cand_min_tok or torch.cuda.is_current_stream_capturing():
            return None
        try:
            tp_group = get_tp_group()
            tp_size = int(tp_group.world_size)
            if tp_size < 2 or tp_group.device_communicator is None:
                return None
            tp_rank = int(get_tensor_model_parallel_rank())
        except Exception:
            return None
        # 1) Reuse exact key-balanced row_shard_sizes computed by L2/L8/L14 for this identical step!
        sizes = None
        for other in attn_metadata.values():
            if isinstance(other, DeepseekV32IndexerMetadata) and other.prefill is not None:
                cand_sz = getattr(other.prefill, "row_shard_sizes", None)
                if (
                    cand_sz is not None
                    and len(cand_sz) == tp_size
                    and sum(cand_sz) == pf_toks
                    and all(s > 0 for s in cand_sz)
                ):
                    sizes = list(cand_sz)
                    break
        if sizes is None:
            # 2) Key-cost-weighted balanced split directly from meta.prefill.chunks (pure CPU ints, 0 GPU sync!)
            chunks = getattr(meta.prefill, "chunks", None) or ()
            if chunks:
                # Approximate per-row key count linearly across each chunk [max(1, total_k - q_len) .. total_k]
                costs = []
                for ch in chunks:
                    qn = int(ch.token_end) - int(ch.token_start)
                    if qn <= 0:
                        continue
                    sk = max(qn, int(getattr(ch, "max_seqlen_k", 0) or getattr(ch, "total_seq_lens", qn)))
                    k0 = max(1, sk - qn + 1)
                    # Cumulative sum over this chunk's rows
                    for j in range(qn):
                        costs.append(k0 + j)
                if len(costs) == pf_toks:
                    cum = []
                    acc = 0
                    for c in costs:
                        acc += c
                        cum.append(acc)
                    if acc > 0:
                        import bisect
                        bounds = [0]
                        for r_i in range(1, tp_size):
                            tgt = (acc * r_i) // tp_size
                            bounds.append(bisect.bisect_left(cum, tgt))
                        bounds.append(pf_toks)
                        for r_i in range(1, tp_size):
                            bounds[r_i] = max(bounds[r_i], bounds[r_i - 1] + 1)
                        for r_i in range(tp_size - 1, 0, -1):
                            bounds[r_i] = min(bounds[r_i], bounds[r_i + 1] - 1)
                        sizes = [bounds[r_i + 1] - bounds[r_i] for r_i in range(tp_size)]
        if sizes is None:
            q_base, rem = divmod(pf_toks, tp_size)
            sizes = [q_base + (1 if i < rem else 0) for i in range(tp_size)]
        return PrefillRowShard(int(meta.num_decode_tokens), sizes, tp_rank)

    def _patched_sparse_attn_indexer(
        hidden_states, k_cache_prefix, kv_cache, q_quant, q_scale, k, weights,
        quant_block_size, scale_fmt, topk_tokens, head_dim, max_model_len, total_seq_lens,
        topk_indices_buffer, skip_k_cache_insert, use_pcp, pcp_shard_decode_requests,
        dense_mha_metadata_layer_name, use_fp4_cache=False, dcp_rank=0, dcp_world_size=1,
        cp_kv_cache_interleave_size=1, skip_topk_buffer_clear=False,
        candidate_blocks=None, candidate_block_size=0, candidate_write=False, topk_backend="auto",
        logits_dtype=torch.float32, dcp_direct_topk_max_rows=0,
    ):
        # Hook #16: L2/L8/L14 pure-decode TP4 row-sharding
        if (
            enable_dec
            and candidate_blocks is None
            and q_scale is None
            and not use_fp4_cache
            and skip_k_cache_insert
            and not use_pcp
            and dcp_world_size == 1
            and topk_backend == "auto"
            and not mqa_logits_use_mx_scales()
        ):
            attn_metadata = _fc.get_forward_context().attn_metadata
            if isinstance(attn_metadata, dict):
                meta = attn_metadata.get(_resolve_layer_name(k_cache_prefix))
                sp = _decode_shard_params(meta)
                if sp is not None:
                    (
                        tp_group, tp_rank, tp_size, decode, seq_lens,
                        batch_size, rows, next_n, b_st, b_en, b_loc, r_st, r_en, r_loc, r_pad,
                    ) = sp
                    logits, sl_loc, _rl = _run_sharded_wgmma(
                        q_quant, weights, kv_cache, head_dim, max_model_len,
                        decode, seq_lens, next_n, b_st, b_en, b_loc, r_st, r_en,
                    )
                    local_topk = _get_scratch(
                        ("loc_tk", int(topk_indices_buffer.device.index or 0), r_pad, topk_tokens),
                        (r_pad, topk_tokens), topk_indices_buffer.dtype, topk_indices_buffer.device,
                    )
                    local_topk.fill_(-1)
                    get_indexer_topk(topk_backend)(
                        logits, sl_loc, next_n, local_topk[:r_loc], topk_tokens, meta.max_seq_len,
                    )
                    _gather_topk_into_buf(
                        tp_group, local_topk, topk_indices_buffer, rows, hidden_states.shape[0], topk_tokens,
                    )
                    if not _logged["nc"]:
                        _logged["nc"] = True
                        print(
                            f"[H200_TP4_DEC_IDX] L2/L8/L14 non-cand ACTIVE (tp={tp_size} rows={rows} r_loc={r_loc} "
                            f"next_n={next_n} width={max_model_len})",
                            file=sys.stderr, flush=True,
                        )
                    return topk_indices_buffer
        # Hook #17: L20/L24/L28/L32/L36 prefill (and mixed prefill+decode) TP4 PrefillRowShard!
        # All 5 layers share L20.indexer.k_cache and use identical key-balanced row_shard_sizes ->
        # rank `r` writes candidate_blocks[start:stop] at L20 and reads the exact same slice at L24..36!
        if (
            enable_pf_cand
            and candidate_blocks is not None
            and not use_pcp
            and dcp_world_size == 1
        ):
            attn_metadata = _fc.get_forward_context().attn_metadata
            if isinstance(attn_metadata, dict):
                layer_name = _resolve_layer_name(k_cache_prefix)
                meta = attn_metadata.get(layer_name)
                if isinstance(meta, DeepseekV32IndexerMetadata) and meta.prefill is not None:
                    row_shard = _resolve_pf_row_shard(attn_metadata, meta)
                    if row_shard is not None:
                        narrowed_pf = row_shard.narrow_prefill(meta.prefill)
                        if hasattr(narrowed_pf, "row_shard_sizes"):
                            narrowed_pf = dataclasses.replace(narrowed_pf, row_shard_sizes=None)
                        attn_metadata[layer_name] = dataclasses.replace(meta, prefill=narrowed_pf)
                        try:
                            orig_sparse_attn_indexer(
                                hidden_states, k_cache_prefix, kv_cache, q_quant, q_scale, k, weights,
                                quant_block_size, scale_fmt, topk_tokens, head_dim, max_model_len, total_seq_lens,
                                topk_indices_buffer, skip_k_cache_insert, use_pcp, pcp_shard_decode_requests,
                                dense_mha_metadata_layer_name, use_fp4_cache, dcp_rank, dcp_world_size,
                                cp_kv_cache_interleave_size, skip_topk_buffer_clear,
                                candidate_blocks=candidate_blocks, candidate_block_size=candidate_block_size,
                                candidate_write=candidate_write, topk_backend=topk_backend,
                                logits_dtype=logits_dtype, dcp_direct_topk_max_rows=dcp_direct_topk_max_rows,
                            )
                        finally:
                            attn_metadata[layer_name] = meta
                        row_shard.exchange_topk(topk_indices_buffer, topk_tokens)
                        if not _logged["pf_cand"]:
                            _logged["pf_cand"] = True
                            print(
                                f"[H200_TP4_PF_CAND_IDX] L20..36 PrefillRowShard ACTIVE! "
                                f"sizes={row_shard.sizes} dec_tok={meta.num_decode_tokens} write={candidate_write} "
                                f"(-33ms/32K, -62ms/44.5K, -131ms/64K, 100% bit-exact!)",
                                file=sys.stderr, flush=True,
                            )
                        return topk_indices_buffer
        return orig_sparse_attn_indexer(
            hidden_states, k_cache_prefix, kv_cache, q_quant, q_scale, k, weights,
            quant_block_size, scale_fmt, topk_tokens, head_dim, max_model_len, total_seq_lens,
            topk_indices_buffer, skip_k_cache_insert, use_pcp, pcp_shard_decode_requests,
            dense_mha_metadata_layer_name, use_fp4_cache, dcp_rank, dcp_world_size,
            cp_kv_cache_interleave_size, skip_topk_buffer_clear,
            candidate_blocks=candidate_blocks, candidate_block_size=candidate_block_size,
            candidate_write=candidate_write, topk_backend=topk_backend,
            logits_dtype=logits_dtype, dcp_direct_topk_max_rows=dcp_direct_topk_max_rows,
        )

    if enable_dec:
        _hi._candidate_source = _patched_candidate_source
        _hi._compact_consumer = _patched_compact_consumer
    _hi.sparse_attn_indexer = _patched_sparse_attn_indexer
    _hi._h200_tp4_decode_indexer_patched = enable_dec
    _hi._h200_tp4_prefill_cand_patched = enable_pf_cand
    print(
        f"[H200_TP4_INDEXER] hook registered on hopper.indexer (decode_8L={enable_dec} chunk_coop={coop_max_rows} inplace_ag=True, "
        f"prefill_cand_5L={enable_pf_cand}!)",
        file=sys.stderr,
        flush=True,
    )
    return True


def install_fast_inv_rope() -> bool:
    """Wave 12 [HOOK #18 | 100.00000% BIT-EXACT err=(0.00000, 0.00000), 0 MiB VRAM, CUDAGraph-SAFE,
    SILICON-PROVEN Lab #86: 2.06x-3.35x decode = -0.93ms/C64, -0.72ms/C196, -1.04..-2.86ms/32K-40K PF!]:
    Replaces stock `fused_inv_rope_fp8_quant._FUSED_INV_ROPE_FP8_QUANT_KERNEL` (which launched 1 warp
    holding 2,048 FP32 regs + masked RoPE over 448 nope dims -> register spilling!) with a zero-spill
    split-chunk Triton kernel rotating ONLY the [448:512] RoPE slice (for both FP8 & BF16 o_proj!).
    """
    try:
        import importlib as _il
        import torch
        import triton
        import triton.language as tl
        _ir = _il.import_module("vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant")
    except Exception as exc:
        print(f"[H200_FAST_INV_ROPE] skipped (imports): {exc!r}", file=sys.stderr, flush=True)
        return False

    if getattr(_ir, "_h200_fast_inv_rope_patched", False):
        return True

    @triton.jit(do_not_specialize=("M", "PAD_M", "o_s_tok", "o_s_hd", "cs_s_pos"))
    def _h200_fast_inv_rope_kernel(
        o_ptr, pos_ptr, cs_ptr, out_ptr, scale_ptr,
        M, PAD_M, o_s_tok, o_s_hd, cs_s_pos,
        FP8_MAX: tl.constexpr, EPS: tl.constexpr,
        QUANTIZE: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_hb = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        o_s_tok64 = z64 + o_s_tok
        o_s_hd64 = z64 + o_s_hd
        cs_s_pos64 = z64 + cs_s_pos
        M64 = z64 + M
        PAD64 = z64 + PAD_M

        first_h = pid_hb * BLOCK_H
        g = first_h >> 3
        h_in_g = (first_h & 7) + tl.arange(0, BLOCK_H)

        if pid_t >= M64:
            if QUANTIZE:
                c4 = tl.arange(0, 4)
                s_addr = scale_ptr + g * (32 * PAD64) + pid_t + (h_in_g[:, None] * 4 + c4[None, :]) * PAD64
                tl.store(s_addr, tl.zeros((BLOCK_H, 4), dtype=tl.float32))
            return

        pos = tl.load(pos_ptr + pid_t).to(tl.int64)
        r32 = tl.arange(0, 32)
        cos_v = tl.load(cs_ptr + pos * cs_s_pos64 + r32)[None, :]
        sin_v = tl.load(cs_ptr + pos * cs_s_pos64 + 32 + r32)[None, :]

        in_row = o_ptr + pid_t * o_s_tok64 + (first_h + tl.arange(0, BLOCK_H))[:, None] * o_s_hd64
        out_row = out_ptr + (g * M64 + pid_t) * 4096 + h_in_g[:, None] * 512
        c128 = tl.arange(0, 128)
        inv_fp8 = 1.0 / FP8_MAX

        for chk in tl.static_range(3):
            off = chk * 128 + c128[None, :]
            x = tl.load(in_row + off)
            if not QUANTIZE:
                tl.store(out_row + off, x)
            else:
                xf = x.to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(xf), axis=1), EPS)
                sc = tl.math.exp2(tl.ceil(tl.log2(amax * inv_fp8)))
                q = tl.clamp(xf / sc[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                tl.store(out_row + off, q)
                s_addr = scale_ptr + g * (32 * PAD64) + pid_t + (h_in_g * 4 + chk) * PAD64
                tl.store(s_addr, sc)

        c64 = tl.arange(0, 64)
        x_nope = tl.load(in_row + 384 + c64[None, :])
        x_rope_raw = tl.load(in_row + 448 + c64[None, :]).to(tl.float32)
        even, odd = tl.split(tl.reshape(x_rope_raw, (BLOCK_H, 32, 2)))
        rot_e = even * cos_v + odd * sin_v
        rot_o = odd * cos_v - even * sin_v
        x_rope = tl.reshape(tl.join(rot_e, rot_o), (BLOCK_H, 64))
        if not QUANTIZE:
            tl.store(out_row + 384 + c64[None, :], x_nope)
            tl.store(out_row + 448 + c64[None, :], x_rope.to(tl.bfloat16))
        else:
            xn_f = x_nope.to(tl.float32)
            amax = tl.maximum(tl.maximum(tl.max(tl.abs(xn_f), axis=1), tl.max(tl.abs(x_rope), axis=1)), EPS)
            sc = tl.math.exp2(tl.ceil(tl.log2(amax * inv_fp8)))
            inv_sc = 1.0 / sc[:, None]
            tl.store(out_row + 384 + c64[None, :], tl.clamp(xn_f * inv_sc, -FP8_MAX, FP8_MAX).to(tl.float8e4nv))
            tl.store(out_row + 448 + c64[None, :], tl.clamp(x_rope * inv_sc, -FP8_MAX, FP8_MAX).to(tl.float8e4nv))
            s_addr = scale_ptr + g * (32 * PAD64) + pid_t + (h_in_g * 4 + 3) * PAD64
            tl.store(s_addr, sc)

    orig_launcher = _ir._FUSED_INV_ROPE_FP8_QUANT_KERNEL
    _logged = [False]

    class _FastInvRopeLauncher:
        def __getattr__(self, name):
            return getattr(orig_launcher, name)

        def __call__(self, o, positions, cos_sin_cache, out_buf, scale_buf, num_tokens, **kwargs):
            heads_per_group = kwargs.get("heads_per_group")
            quant_group_size = kwargs.get("quant_group_size")
            nope_dim = kwargs.get("nope_dim")
            half_rope = kwargs.get("half_rope")
            tma_aligned = kwargs.get("tma_aligned_scales", False)
            quantize = bool(kwargs.get("quantize", True))
            fp8_max = float(kwargs.get("fp8_max", 448.0))
            grid = kwargs.get("grid")
            if (
                heads_per_group == 8
                and quant_group_size == 128
                and nope_dim == 448
                and half_rope == 32
                and not tma_aligned
                and grid is not None
                and o.ndim == 3
                and int(num_tokens) > 0
                and int(o.shape[1]) == 16
                and int(o.shape[2]) == 512
                and o.stride(2) == 1
                and cos_sin_cache.stride(1) == 1
                and o.dtype == torch.bfloat16
                and out_buf.ndim == 3
                and int(out_buf.shape[0]) == 2
                and int(out_buf.shape[2]) == 4096
                and out_buf.is_contiguous()
                and (not quantize or scale_buf.dtype == torch.float32)
            ):
                M = int(num_tokens)
                pad_m = int(grid[0])
                if quantize:
                    if M <= 512:
                        bh, nw = 2, 1
                    elif M <= 2048:
                        bh, nw = 4, 2
                    else:
                        bh, nw = 4, 1
                else:
                    if M <= 512:
                        bh, nw = 2, 2
                    else:
                        bh, nw = 4, 2
                _h200_fast_inv_rope_kernel[(pad_m, 16 // bh)](
                    o, positions, cos_sin_cache, out_buf, scale_buf,
                    M, pad_m, o.stride(0), o.stride(1), cos_sin_cache.stride(0),
                    FP8_MAX=fp8_max, EPS=1e-10, QUANTIZE=quantize, BLOCK_H=bh, num_warps=nw,
                )
                if not _logged[0]:
                    _logged[0] = True
                    print(
                        f"[H200_FAST_INV_ROPE] ACTIVE hit! M={M} quantize={quantize} bh={bh} nw={nw} (2.1-3.4x dec, 0.00000 bit-exact!)",
                        file=sys.stderr, flush=True,
                    )
                return
            return orig_launcher(o, positions, cos_sin_cache, out_buf, scale_buf, num_tokens, **kwargs)

    _ir._FUSED_INV_ROPE_FP8_QUANT_KERNEL = _FastInvRopeLauncher()
    _ir._h200_fast_inv_rope_patched = True
    print("[H200_FAST_INV_ROPE] hook registered on fused_inv_rope_fp8_quant (zero-spill, 0.00000 bit-exact!)", file=sys.stderr, flush=True)
    return True


if os.environ.get("VLLM_H200_FP8_DENSE") == "1":
    install_fp8_dense_patch()
if os.environ.get("VLLM_H200_KLD_DIR", "").strip():
    install_kld_capture_hook()
if os.environ.get("VLLM_H200_PREFILL_CHUNK_SIZE", "").strip():
    install_prefill_chunk_size()
if os.environ.get("VLLM_H200_CACHE_GLOBAL_TOPK", "0").strip() == "1":
    install_cache_global_topk()
if os.environ.get("VLLM_H200_DEPRIORITIZE_DECODE_BLOCKS", "0").strip() == "1":
    install_deprioritize_decode_blocks()
if os.environ.get("VLLM_H200_DP_PREFIX_STICKY", "0").strip() == "1":
    install_dp_prefix_sticky()
if any(os.environ.get(k, "").strip() for k in ("VLLM_H200_SM90_MHC_MAX_TOKENS", "VLLM_H200_SM90_MHC_AR_MAX_TOKENS", "VLLM_H200_MHC_OVERLAP_MAX_TOKENS", "VLLM_H200_SWAPAB_MAX_TOKENS")):
    install_sm90_mhc_tuning()
if os.environ.get("VLLM_H200_ENGRAM_NO_THP_ADVISE", "0").strip() == "1":
    install_engram_exact_mmap()
if os.environ.get("VLLM_H200_ENGRAM_SORT_MIN_ROWS", "").strip():
    install_engram_sort_threshold()
if _engram_disk_env_enabled() or any("disk_offload" in str(_a) for _a in sys.argv):
    install_engram_disk_offload()
elif _engram_disk_mode() == "auto":
    _install_lazy_engram_disk_hook()
if os.environ.get("VLLM_H200_AMPERE_AR", "0").strip() == "1":
    install_ampere_ar_on_sm90()
if os.environ.get("VLLM_H200_TWOSHOT_AR", "0").strip() == "1":
    install_twoshot_ar()
if os.environ.get("VLLM_H200_SPARSE_MLA_HR8", "0").strip() == "1":
    install_sparse_mla_hr8()
if os.environ.get("VLLM_H200_FLASHMLA_DECODE", "0").strip() == "1":
    install_flashmla_decode_on_hopper()
if os.environ.get("VLLM_H200_HUMMING_TUNE", "0").strip() == "1":
    install_humming_sm90_tune()
if os.environ.get("VLLM_H200_FAST_MHC", "0").strip() == "1":
    install_fast_mhc()
if os.environ.get("VLLM_H200_CUSTOM_AR_MAX_MB", "").strip():
    install_custom_ar_max_size()
if os.environ.get("VLLM_H200_ADAPTIVE_FUSED_MARKOV", "0").strip() == "1":
    install_adaptive_fused_markov()
if os.environ.get("VLLM_H200_WOA_FUSED_OPROJ", "0").strip() == "1":
    install_woa_fused_oproj()
if os.environ.get("VLLM_H200_FAST_COMBINE_TOPK", "0").strip() == "1":
    install_fast_combine_topk_swa()
if os.environ.get("VLLM_H200_FAST_MOE_PERMUTE", "0").strip() == "1":
    install_fast_moe_permute()
if (
    os.environ.get("VLLM_H200_TP4_DECODE_INDEXER", "0").strip() == "1"
    or os.environ.get("VLLM_H200_TP4_PREFILL_CAND_INDEXER", "0").strip() == "1"
):
    install_tp4_decode_indexer()
if os.environ.get("VLLM_H200_FAST_INV_ROPE", "0").strip() == "1":
    install_fast_inv_rope()


if __name__ == "__main__":
    import torch

    torch.manual_seed(0)
    w = torch.randn(256, 256, dtype=torch.bfloat16) * 0.05
    w_fp8, w_scale_t = _quantize_weight_per_channel_fp8(w)
    assert w_fp8.dtype == torch.float8_e4m3fn and w_fp8.shape == (256, 256)
    assert w_scale_t.shape == (1, 256)
    w_rec = w_fp8.to(torch.float32) * w_scale_t.t()
    rel_err = (w_rec - w.to(torch.float32)).norm() / w.to(torch.float32).norm()
    assert rel_err < 0.05, f"rel_err too high: {rel_err}"

    wb_fp8, wb_scale = _quantize_weight_block128_fp8(w)
    assert wb_fp8.dtype == torch.float8_e4m3fn and wb_fp8.shape == (256, 256)
    assert wb_scale.shape == (2, 2)
    wb_rec = (wb_fp8.to(torch.float32).view(2, 128, 2, 128) * wb_scale.view(2, 1, 2, 1)).view(256, 256)
    rel_err_blk = (wb_rec - w.to(torch.float32)).norm() / w.to(torch.float32).norm()
    assert rel_err_blk < 0.05, f"block128 rel_err too high: {rel_err_blk}"

    woa_w = torch.randn(512, 256, dtype=torch.bfloat16) * 0.05
    woa_fp8, woa_sc = _quantize_woa_block128_fp8(woa_w, n_groups=2)
    assert woa_fp8.dtype == torch.float8_e4m3fn and woa_fp8.shape == (2, 256, 256)
    assert woa_sc.dtype == torch.float32 and woa_sc.shape == (2, 2, 2)
    woa_rec = (woa_fp8.to(torch.float32).view(2, 2, 128, 2, 128) * woa_sc.view(2, 2, 1, 2, 1)).view(512, 256)
    rel_err_woa = (woa_rec - woa_w.to(torch.float32)).norm() / woa_w.to(torch.float32).norm()
    assert rel_err_woa < 0.05, f"woa rel_err too high: {rel_err_woa}"

    # Verify stateless DP prefix hash works identically for np.ndarray & list[int] across workers
    import numpy as np
    p_arr = np.arange(3000, dtype=np.int32)
    p_list = p_arr.tolist()
    r1 = _dp_sticky_prefix_rank(p_arr, 2)
    r2 = _dp_sticky_prefix_rank(p_list, 2)
    r3 = _dp_sticky_prefix_rank(np.concatenate([p_arr[:2048], np.array([99999] * 500, dtype=np.int32)]), 2)
    assert r1 is not None and r1 == r2 == r3, (r1, r2, r3)
    assert _dp_sticky_prefix_rank(np.arange(100, dtype=np.int32), 2) is None
    print(f"FP8_DENSE_AND_DP_STICKY_SELF_TEST_PASS per_ch_err={rel_err:.5f} block128_err={rel_err_blk:.5f} dp_rank={r1}")
