# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 mHC pre ops.

Copied from ``vllm.model_executor.kernels.mhc.tilelang``; the mHC pre step
runs the kernels in ``mhc_kernels`` (RMS factor ``1 / (sqrt(mean) + eps)``).
``mhc_post_tilelang`` has no RMS term and is reused from vLLM.
"""

import functools
import os
import torch

from vllm.model_executor.kernels.mhc.tilelang import (
    _hc_prenorm_gemm_outputs,
    mhc_post_tilelang,
)
from vllm.utils.torch_utils import direct_register_custom_op

_MHC_L2_TILE_ROWS = 384
_MHC_TAIL_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_MHC_TAIL_RESIDUAL_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_INVARIANT_PREFILL_MISC = (
    os.environ.get("SPARK_ERNIE_INVARIANT_PREFILL_MISC", "1") != "0"
)
_STRICT_PREFILL_INVARIANCE = (
    os.environ.get("SPARK_ERNIE_STRICT_PREFILL_INVARIANCE", "0") != "0"
)
_MHC_UNIFIED_ALL_M = (
    os.environ.get("SPARK_ERNIE_MHC_UNIFIED_ALL_M", "0") != "0"
)
_MHC_UNIFIED_MIN_M = int(
    os.environ.get("SPARK_ERNIE_MHC_UNIFIED_MIN_M", "1")
)
_MHC_INPLACE_PREFILL = (
    os.environ.get("SPARK_ERNIE_MHC_INPLACE_PREFILL", "1") != "0"
)


@functools.lru_cache(maxsize=16)
def _get_l2_tiled_mhc_post_pre_exec(
    dev_idx: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    extra_pair: bool = False,
):
    from vllm.models.ernie5_5.nvidia.mhc_prefill import (
        _get_kernel as _get_mhc_post_kernel,
    )

    from .mhc_kernels import (
        mhc_pre_big_fuse_with_norm_tilelang,
    )

    dev = torch.device("cuda", dev_idx)
    post_k = _get_mhc_post_kernel(hidden_size, extra_pair=extra_pair)
    gm_tile = torch.empty((16, _MHC_L2_TILE_ROWS, 24), dtype=torch.float32, device=dev)
    gs_tile = torch.empty((16, _MHC_L2_TILE_ROWS), dtype=torch.float32, device=dev)
    hc_scale_d = torch.empty((3,), dtype=torch.float32, device=dev)
    hc_base_d = torch.empty((24,), dtype=torch.float32, device=dev)
    r_d = torch.empty(
        (_MHC_L2_TILE_ROWS, 4, hidden_size), dtype=torch.bfloat16, device=dev
    )
    p_d = torch.empty((_MHC_L2_TILE_ROWS, 4), dtype=torch.float32, device=dev)
    c_d = torch.empty((_MHC_L2_TILE_ROWS, 16), dtype=torch.float32, device=dev)
    l_d = torch.empty((_MHC_L2_TILE_ROWS, hidden_size), dtype=torch.bfloat16, device=dev)
    w_d = torch.empty((hidden_size,), dtype=torch.bfloat16, device=dev)
    raw_pre = mhc_pre_big_fuse_with_norm_tilelang.compile(
        gm_tile,
        gs_tile,
        hc_scale_d,
        hc_base_d,
        r_d,
        p_d,
        c_d,
        l_d,
        w_d,
        p_d,
        p_d,
        l_d,
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
        16,
        4,
    )
    return post_k, raw_pre, gm_tile, gs_tile

__all__ = [
    "mhc_fused_post_pre_tilelang",
    "mhc_post_tilelang",
    "mhc_pre_broadcast_tilelang",
    "mhc_pre_tilelang",
]


def mhc_pre_tilelang(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward pass for mHC pre block.

    Args:
        residual: shape (..., hc_mult, hidden_size), dtype torch.bfloat16
        fn: shape (hc_mult3, hc_mult * hidden_size), dtype torch.float32
        hc_scale: shape (3,), dtype torch.float32
        hc_base: shape (hc_mult3,), dtype torch.float32
        rms_eps: RMS normalization epsilon
        hc_pre_eps: pre-mix epsilon
        hc_sinkhorn_eps: sinkhorn epsilon
        hc_post_mult_value: post-mix multiplier value
        sinkhorn_repeat: number of sinkhorn iterations
        n_splits: retained for the shared MHC operator API; the active GEMM
            backend selects its split factor internally.
        norm_weight: optional RMSNorm weight, shape (hidden_size,), dtype
            torch.bfloat16. When provided, RMSNorm is fused into the
            layer_input write path of the big_fuse kernel.
        norm_eps: epsilon for the fused RMSNorm; only consulted when
            norm_weight is given.

    Returns:
        post_mix: shape (..., hc_mult), dtype torch.float32
        comb_mix: shape (..., hc_mult, hc_mult), dtype torch.float32
        layer_input: shape (..., hidden_size), dtype torch.bfloat16

    """
    from .mhc_kernels import _MHC_PRE_BIG_FUSE_TILELANG_KERNEL

    assert residual.dtype == torch.bfloat16
    assert fn.dtype == torch.float32
    assert hc_scale.dtype == torch.float32
    assert hc_base.dtype == torch.float32

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2

    hc_hidden_size = hc_mult * hidden_size
    assert fn.shape[0] == hc_mult3
    assert fn.shape[1] == hc_hidden_size
    assert hc_scale.shape == (3,)
    assert hc_base.shape == (hc_mult3,)

    if norm_weight is not None:
        assert norm_weight.shape == (hidden_size,)
        if norm_weight.dtype != torch.bfloat16:
            norm_weight = norm_weight.to(torch.bfloat16)
        if not norm_weight.is_contiguous():
            norm_weight = norm_weight.contiguous()

    outer_shape = residual.shape[:-2]

    residual_flat = residual.view(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]

    post_mix = torch.empty(
        num_tokens, hc_mult, dtype=torch.float32, device=residual.device
    )
    comb_mix = torch.empty(
        num_tokens, hc_mult2, dtype=torch.float32, device=residual.device
    )
    layer_input = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=residual.device
    )

    gemm_out_mul, gemm_out_sqrsum = _hc_prenorm_gemm_outputs(
        residual_flat.view(num_tokens, hc_mult * hidden_size),
        fn,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
    )
    _MHC_PRE_BIG_FUSE_TILELANG_KERNEL(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual_flat,
        post_mix,
        comb_mix,
        layer_input,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )

    return (
        post_mix.view(*outer_shape, hc_mult, 1),
        comb_mix.view(*outer_shape, hc_mult, hc_mult),
        layer_input.view(*outer_shape, hidden_size),
    )


def _mhc_pre_tilelang_fake(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    outer_shape = residual.shape[:-2]

    # Create empty tensors with correct shapes for meta device / shape inference
    post_mix = torch.empty(
        *outer_shape,
        hc_mult,
        1,
        dtype=torch.float32,
        device=residual.device,
    )
    comb_mix = torch.empty(
        *outer_shape,
        hc_mult,
        hc_mult,
        dtype=torch.float32,
        device=residual.device,
    )
    layer_input = torch.empty(
        *outer_shape,
        hidden_size,
        dtype=torch.bfloat16,
        device=residual.device,
    )

    return post_mix, comb_mix, layer_input


def mhc_pre_broadcast_tilelang(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    fn_broadcast: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """First-layer mHC pre for a residual broadcast from ``(T, H)``."""
    # n_splits is retained for the shared API; split selection is internal.
    from .mhc_kernels import _MHC_PRE_BIG_FUSE_TILELANG_KERNEL

    assert norm_weight is not None, "broadcast mHC pre currently requires fused RMSNorm"
    assert residual.dtype == torch.bfloat16
    assert residual.dim() == 2
    assert fn.dtype == torch.float32
    assert hc_scale.dtype == torch.float32
    assert hc_base.dtype == torch.float32

    hidden_size = residual.shape[-1]
    hc_mult = fn.shape[1] // hidden_size
    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2
    assert fn.shape == (hc_mult3, hc_mult * hidden_size)
    assert hc_scale.shape == (3,)
    assert hc_base.shape == (hc_mult3,)
    assert fn_broadcast is not None
    assert fn_broadcast.dtype == torch.float32
    assert fn_broadcast.shape == (hc_mult3, hidden_size)

    if norm_weight.dtype != torch.bfloat16:
        norm_weight = norm_weight.to(torch.bfloat16)
    if not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()

    residual_flat = residual
    num_tokens = residual.shape[0]

    residual_out = torch.empty(
        num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device=residual.device
    )
    post_mix = torch.empty(
        num_tokens, hc_mult, dtype=torch.float32, device=residual.device
    )
    comb_mix = torch.empty(
        num_tokens, hc_mult2, dtype=torch.float32, device=residual.device
    )
    layer_input = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=residual.device
    )

    gemm_out_mul, gemm_out_sqrsum = _hc_prenorm_gemm_outputs(
        residual_flat,
        fn_broadcast,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        use_tilelang_fallback=False,
    )
    _MHC_PRE_BIG_FUSE_TILELANG_KERNEL(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual_flat,
        post_mix,
        comb_mix,
        layer_input,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        residual_out=residual_out,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    return (
        residual_out,
        post_mix.unsqueeze(-1),
        comb_mix.view(num_tokens, hc_mult, hc_mult),
        layer_input,
    )


def mhc_fused_post_pre_tilelang(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    tile_n: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    extra_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    allow_inplace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one MHC post block followed by the next MHC pre block.

    When ``norm_weight`` is provided, the layer_input_cur output is the
    RMSNorm'd activation (fused into the kernel); otherwise it is the
    raw pre-norm activation as before.

    ``n_splits`` and ``tile_n`` are retained for the shared MHC operator API.
    The TileLang path selects both values internally from the runtime shape.

    Returns:
        residual_cur: post-mapped residual, shape (..., hc_mult, hidden_size)
        post_mix_cur: shape (..., hc_mult, 1)
        comb_mix_cur: shape (..., hc_mult, hc_mult)
        layer_input_cur: shape (..., hidden_size)

    """
    from vllm.model_executor.kernels.mhc.tilelang_kernels import (
        _MHC_FUSED_TILELANG_KERNEL,
        _MHC_POST_TILELANG_KERNEL,
        mhc_fused_post_pre_split_config,
    )

    from .mhc_kernels import _MHC_PRE_BIG_FUSE_TILELANG_KERNEL

    assert residual.dtype == torch.bfloat16
    assert x.dtype == torch.bfloat16
    assert post_layer_mix.dtype == torch.float32
    assert comb_res_mix.dtype == torch.float32
    assert fn.dtype == torch.float32
    assert hc_scale.dtype == torch.float32
    assert hc_base.dtype == torch.float32

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2
    hc_hidden_size = hc_mult * hidden_size
    outer_shape = residual.shape[:-2]

    assert x.shape == (*outer_shape, hidden_size)
    assert post_layer_mix.shape in (
        (*outer_shape, hc_mult, 1),
        (*outer_shape, hc_mult),
    )
    assert comb_res_mix.shape == (*outer_shape, hc_mult, hc_mult)
    assert fn.shape == (hc_mult3, hc_hidden_size)
    assert hc_scale.shape == (3,)
    assert hc_base.shape == (hc_mult3,)

    if norm_weight is not None:
        assert norm_weight.shape == (hidden_size,)
        if norm_weight.dtype != torch.bfloat16:
            norm_weight = norm_weight.to(torch.bfloat16)
        if not norm_weight.is_contiguous():
            norm_weight = norm_weight.contiguous()

    residual_flat = residual.view(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]
    x_flat = x.view(num_tokens, hidden_size)
    post_layer_mix_flat = post_layer_mix.view(num_tokens, hc_mult)
    comb_res_mix_flat = comb_res_mix.view(num_tokens, hc_mult, hc_mult)

    unified_mhc_all_m = (
        (_STRICT_PREFILL_INVARIANCE or (_MHC_UNIFIED_ALL_M and num_tokens >= _MHC_UNIFIED_MIN_M))
        and hc_mult == 4
        and hidden_size % 256 == 0
        and residual_flat.is_cuda
    )
    fused_config = (
        None
        if unified_mhc_all_m
        else mhc_fused_post_pre_split_config(num_tokens, hidden_size, hc_mult)
    )

    post_mix_cur = torch.empty(
        num_tokens,
        hc_mult,
        dtype=torch.float32,
        device=residual.device,
    )
    comb_mix_cur = torch.empty(
        num_tokens,
        hc_mult2,
        dtype=torch.float32,
        device=residual.device,
    )
    layer_input_cur = torch.empty(
        num_tokens,
        hidden_size,
        dtype=torch.bfloat16,
        device=residual.device,
    )

    if fused_config is not None:
        x_fused = (
            (
                extra_pair[0].view(num_tokens, hidden_size)
                + extra_pair[1].view(num_tokens, hidden_size)
            )
            + x_flat
            if extra_pair is not None
            else x_flat
        )
        from vllm.models.ernie5_5.nvidia import dspark_kernels as _dk

        if (
            _dk._MHC_BM_READY
            and 4 <= num_tokens <= 128
            and hc_mult == 4
            and hidden_size == 4096
            and residual_flat.is_cuda
            and residual_flat.is_contiguous()
            and comb_res_mix_flat.is_contiguous()
            and post_layer_mix_flat.is_contiguous()
            and x_fused.is_contiguous()
            and fn.is_contiguous()
        ):
            gemm_out_mul, gemm_out_sqrsum, residual_cur = _dk.mhc_fused_bm_decode(
                comb_res_mix_flat,
                residual_flat,
                post_layer_mix_flat,
                x_fused,
                fn.view(hc_mult3, hc_mult, hidden_size),
            )
        else:
            gemm_out_mul, gemm_out_sqrsum, residual_cur = _MHC_FUSED_TILELANG_KERNEL(
                comb_res_mix_flat,
                residual_flat,
                post_layer_mix_flat,
                x_fused,
                fn.view(hc_mult3, hc_mult, hidden_size),
                hc_mult,
                hidden_size,
                hc_mult3,
            )
        _MHC_PRE_BIG_FUSE_TILELANG_KERNEL(
            gemm_out_mul,
            gemm_out_sqrsum,
            hc_scale,
            hc_base,
            residual_cur,
            post_mix_cur,
            comb_mix_cur,
            layer_input_cur,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )
    else:
        if (
            hc_mult == 4
            and hidden_size % 256 == 0
            and num_tokens > 512
            and not _STRICT_PREFILL_INVARIANCE
            and norm_weight is not None
            and residual_flat.is_cuda
        ):
            # L2-cache-resident 384-token tiling via direct TVM-FFI handles:
            # keeps 12.6 MB residual_cur slice + gm/gs hot in GB10's 24 MB L2
            # with zero per-tile Python wrapper / CompileKey / allocation overhead.
            from vllm.models.ernie5_5.nvidia.mhc_prefill import get_fn_bf16x2

            dev_idx = residual_flat.device.index or 0
            post_k, raw_pre, gm_tile, gs_tile = _get_l2_tiled_mhc_post_pre_exec(
                dev_idx,
                hidden_size,
                float(rms_eps),
                float(hc_pre_eps),
                float(hc_sinkhorn_eps),
                float(hc_post_mult_value),
                int(sinkhorn_repeat),
                float(norm_eps),
                extra_pair=extra_pair is not None,
            )
            xc = x_flat if x_flat.is_contiguous() else x_flat.contiguous()
            x1c = (
                (
                    extra_pair[0].view(num_tokens, hidden_size)
                    if extra_pair[0].is_contiguous()
                    else extra_pair[0].contiguous().view(num_tokens, hidden_size)
                )
                if extra_pair is not None
                else None
            )
            x2c = (
                (
                    extra_pair[1].view(num_tokens, hidden_size)
                    if extra_pair[1].is_contiguous()
                    else extra_pair[1].contiguous().view(num_tokens, hidden_size)
                )
                if extra_pair is not None
                else None
            )
            rc_in = (
                residual_flat
                if residual_flat.is_contiguous()
                else residual_flat.contiguous()
            ).view(num_tokens, 4 * hidden_size)
            pc_in = (
                post_layer_mix_flat
                if post_layer_mix_flat.is_contiguous()
                else post_layer_mix_flat.contiguous()
            )
            cc_in = (
                comb_res_mix_flat
                if comb_res_mix_flat.is_contiguous()
                else comb_res_mix_flat.contiguous()
            )
            fnc = fn if fn.is_contiguous() else fn.contiguous()
            fn_hi, fn_lo = get_fn_bf16x2(fnc)
            use_inplace = (
                allow_inplace
                and _MHC_INPLACE_PREFILL
                and residual_flat.is_contiguous()
                and not torch.cuda.is_current_stream_capturing()
            )
            residual_cur = (
                residual_flat if use_inplace else torch.empty_like(residual_flat)
            )
            rc_out_2d = residual_cur.view(num_tokens, 4 * hidden_size)
            for s in range(0, num_tokens, _MHC_L2_TILE_ROWS):
                e = min(s + _MHC_L2_TILE_ROWS, num_tokens)
                n = e - s
                if n == _MHC_L2_TILE_ROWS:
                    gm_s, gs_s = gm_tile, gs_tile
                else:
                    tkey = (dev_idx, n)
                    pair = _MHC_TAIL_SCRATCH.get(tkey)
                    if pair is None:
                        pair = (
                            torch.empty(
                                (16, n, 24),
                                dtype=torch.float32,
                                device=residual_flat.device,
                            ),
                            torch.empty(
                                (16, n),
                                dtype=torch.float32,
                                device=residual_flat.device,
                            ),
                        )
                        _MHC_TAIL_SCRATCH[tkey] = pair
                    gm_s, gs_s = pair
                # In `post_k` (`block_m=16`), every thread with `token < M` loads
                # all 4 streams of its own `(token, col)` into registers before
                # writing `R_out[token, col]`. When `n % 16 == 0` (all full 384-row
                # tiles and 16-aligned tails), `src == token` for every thread so
                # aliasing `R_out` to `R` is 100% warp-race-free. For unaligned
                # tails (`n % 16 != 0`), clamped threads (`token >= n`) read
                # `R[n - 1]`, so route through a cached 384-row tail scratch.
                use_tail_buf = use_inplace and (n % 16 != 0)
                if use_tail_buf:
                    rkey = (dev_idx, hidden_size)
                    tail_r = _MHC_TAIL_RESIDUAL_SCRATCH.get(rkey)
                    if tail_r is None:
                        tail_r = torch.empty(
                            (_MHC_L2_TILE_ROWS, 4, hidden_size),
                            dtype=torch.bfloat16,
                            device=residual_flat.device,
                        )
                        _MHC_TAIL_RESIDUAL_SCRATCH[rkey] = tail_r
                    r_out_2d_tile = tail_r[:n].view(n, 4 * hidden_size)
                    r_pre_tile = tail_r[:n]
                else:
                    r_out_2d_tile = rc_out_2d[s:e]
                    r_pre_tile = residual_cur[s:e]
                p_s = post_mix_cur[s:e]
                l_s = layer_input_cur[s:e]
                if x1c is not None and x2c is not None:
                    post_k(
                        xc[s:e],
                        x1c[s:e],
                        x2c[s:e],
                        rc_in[s:e],
                        pc_in[s:e],
                        cc_in[s:e],
                        fn_hi,
                        fn_lo,
                        r_out_2d_tile,
                        gm_s,
                        gs_s,
                    )
                else:
                    post_k(
                        xc[s:e],
                        rc_in[s:e],
                        pc_in[s:e],
                        cc_in[s:e],
                        fn_hi,
                        fn_lo,
                        r_out_2d_tile,
                        gm_s,
                        gs_s,
                    )
                raw_pre(
                    gm_s,
                    gs_s,
                    hc_scale,
                    hc_base,
                    r_pre_tile,
                    p_s,
                    comb_mix_cur[s:e],
                    l_s,
                    norm_weight,
                    p_s,
                    p_s,
                    l_s,
                )
                if use_tail_buf:
                    residual_cur[s:e].copy_(r_pre_tile)
        else:
            x_post_fb = (
                (
                    extra_pair[0].view(num_tokens, hidden_size)
                    + extra_pair[1].view(num_tokens, hidden_size)
                )
                + x_flat
                if extra_pair is not None
                else x_flat
            )
            prefill_mhc_min = (
                1
                if _STRICT_PREFILL_INVARIANCE
                else (
                    _MHC_UNIFIED_MIN_M
                    if _MHC_UNIFIED_ALL_M
                    else (65 if _INVARIANT_PREFILL_MISC else 256)
                )
            )
            if hc_mult == 4 and hidden_size % 256 == 0 and num_tokens >= prefill_mhc_min:
                from vllm.models.ernie5_5.nvidia.mhc_prefill import (
                    mhc_post_project_prefill,
                )

                residual_cur, gemm_out_mul, gemm_out_sqrsum = mhc_post_project_prefill(
                    x_post_fb,
                    residual_flat,
                    post_layer_mix_flat,
                    comb_res_mix_flat,
                    fn,
                )
            else:
                residual_cur = torch.empty_like(residual_flat)
                _MHC_POST_TILELANG_KERNEL(
                    comb_res_mix_flat,
                    residual_flat,
                    post_layer_mix_flat,
                    x_post_fb,
                    residual_cur,
                    residual.shape[-2],
                    residual.shape[-1],
                )
                gemm_out_mul, gemm_out_sqrsum = _hc_prenorm_gemm_outputs(
                    residual_cur.view(num_tokens, hc_mult * hidden_size),
                    fn,
                    hidden_size=hidden_size,
                    hc_mult=hc_mult,
                )
            _MHC_PRE_BIG_FUSE_TILELANG_KERNEL(
                gemm_out_mul,
                gemm_out_sqrsum,
                hc_scale,
                hc_base,
                residual_cur,
                post_mix_cur,
                comb_mix_cur,
                layer_input_cur,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_weight=norm_weight,
                norm_eps=norm_eps,
            )

    return (
        residual_cur.view(*outer_shape, hc_mult, hidden_size),
        post_mix_cur.view(*outer_shape, hc_mult, 1),
        comb_mix_cur.view(*outer_shape, hc_mult, hc_mult),
        layer_input_cur.view(*outer_shape, hidden_size),
    )


def _mhc_fused_post_pre_tilelang_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    tile_n: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return mhc_fused_post_pre_tilelang(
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
        n_splits=n_splits,
        tile_n=tile_n,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        allow_inplace=False,
    )


def _mhc_fused_post_pre_tilelang_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    tile_n: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    outer_shape = residual.shape[:-2]

    residual_cur = torch.empty_like(residual)
    post_mix_cur = torch.empty(
        *outer_shape,
        hc_mult,
        1,
        dtype=torch.float32,
        device=residual.device,
    )
    comb_mix_cur = torch.empty(
        *outer_shape,
        hc_mult,
        hc_mult,
        dtype=torch.float32,
        device=residual.device,
    )
    layer_input_cur = torch.empty(
        *outer_shape,
        hidden_size,
        dtype=torch.bfloat16,
        device=residual.device,
    )

    return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur


direct_register_custom_op(
    op_name="ernie5_mhc_pre_tilelang",
    op_func=mhc_pre_tilelang,
    mutates_args=[],
    fake_impl=_mhc_pre_tilelang_fake,
)
direct_register_custom_op(
    op_name="ernie5_mhc_fused_post_pre_tilelang",
    op_func=_mhc_fused_post_pre_tilelang_op,
    mutates_args=[],
    fake_impl=_mhc_fused_post_pre_tilelang_fake,
)
