# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense FFN and latent MoE blocks for ERNIE 5 (NVIDIA)."""

import os
from functools import partial

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.activation import SituAndMul
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel

from vllm.models.ernie5_5.config import Ernie5_5Config

_BATCH_INVARIANT_VERIFY = (
    os.environ.get("SPARK_ERNIE_BATCH_INVARIANT_VERIFY", "1") != "0"
)
_INVARIANT_PREFILL_DENSE = (
    os.environ.get("SPARK_ERNIE_INVARIANT_PREFILL_DENSE", "1") != "0"
)
_INVARIANT_PREFILL_MISC = (
    os.environ.get("SPARK_ERNIE_INVARIANT_PREFILL_MISC", "1") != "0"
)
_STRICT_PREFILL_INVARIANCE = (
    os.environ.get("SPARK_ERNIE_STRICT_PREFILL_INVARIANCE", "0") != "0"
)
_TL_MAX_ROWS = int(os.environ.get("SPARK_ERNIE_TL_MAX_ROWS", "64"))
_TL_DENSE_LIM = 256 if (_INVARIANT_PREFILL_DENSE or _STRICT_PREFILL_INVARIANCE) else _TL_MAX_ROWS


@triton.jit
def _situ_mxfp8_cast_kernel(
    gu_ptr,
    out_q_ptr,
    out_sf_i32_ptr,
    gu_stride_m,
    out_q_stride_m,
    out_sf_i32_stride_m,
    BETA: tl.constexpr,
    LINEAR_BETA: tl.constexpr,
    CLAMP_UP: tl.constexpr,
    INTER: tl.constexpr,
):
    """Fused ``SituAndMul -> block-32 UE8M0 MXFP8`` decode cast."""
    row = tl.program_id(0).to(tl.int64)
    p = tl.program_id(1)
    cols = p * 128 + tl.arange(0, 128)
    gv = tl.load(gu_ptr + row * gu_stride_m + cols).to(tl.float32)
    uv = tl.load(gu_ptr + row * gu_stride_m + INTER + cols).to(tl.float32)
    gate_out = (
        (0.5 * BETA) * tldevice.tanh(gv / BETA) * (1.0 + tldevice.tanh(gv * 0.5))
    )
    up_out = LINEAR_BETA * tldevice.tanh(uv / LINEAR_BETA) if CLAMP_UP else uv
    yv = (gate_out * up_out).to(tl.bfloat16).to(tl.float32)
    y4 = tl.reshape(yv, (4, 32))
    amax = tl.maximum(tl.max(tl.abs(y4), axis=1), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    mant = bits & 0x7FFFFF
    exp = (bits >> 23) & 0xFF
    ue8m0 = tl.minimum(tl.where(mant != 0, exp + 1, exp), 254)
    inv_scale = ((254 - ue8m0) << 23).to(tl.float32, bitcast=True)
    yq = tl.clamp(y4 * inv_scale[:, None], -448.0, 448.0)
    tl.store(
        out_q_ptr + row * out_q_stride_m + cols,
        tl.reshape(yq, (128,)).to(tl.float8e4nv),
    )
    shifts = tl.arange(0, 4) * 8
    packed_sf = tl.sum((ue8m0 & 0xFF) << shifts, axis=0)
    tl.store(out_sf_i32_ptr + row * out_sf_i32_stride_m + p, packed_sf)


def _situ_mxfp8_cast(
    gate_up: torch.Tensor, beta: float, linear_beta: float | None
):
    from vllm.models.deepseek_v4_1.tilelang.linear import empty_mxfp8

    gu_2d = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    m, two_inter = gu_2d.shape
    inter = two_inter // 2
    assert inter % 128 == 0
    stub = torch.empty((m, inter), dtype=gu_2d.dtype, device=gu_2d.device)
    out = empty_mxfp8(stub)
    clamp_up = linear_beta is not None and linear_beta > 0.0
    lb = float(linear_beta) if clamp_up else 1.0
    if m > 0:
        sf_i32 = out.scales.view(torch.int32)
        _situ_mxfp8_cast_kernel[(m, inter // 128)](
            gu_2d,
            out.values,
            sf_i32,
            gu_2d.stride(0),
            out.values.stride(0),
            sf_i32.stride(0),
            BETA=float(beta),
            LINEAR_BETA=lb,
            CLAMP_UP=clamp_up,
            INTER=inter,
            num_warps=2,
        )
    return out


@triton.jit
def _rms_norm_mxfp8_cast_kernel(
    x_ptr,
    w_ptr,
    out_q_ptr,
    out_sf_i32_ptr,
    x_stride_m,
    out_q_stride_m,
    out_sf_i32_stride_m,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ``RMSNorm -> block-32 UE8M0 MXFP8`` decode cast."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    xv = tl.load(x_ptr + row * x_stride_m + cols).to(tl.float32)
    wv = tl.load(w_ptr + cols).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(xv * xv, axis=0) * (1.0 / BLOCK) + EPS)
    yv = (xv * rstd * wv).to(tl.bfloat16).to(tl.float32)
    y32 = tl.reshape(yv, (BLOCK // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(y32), axis=1), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    mant = bits & 0x7FFFFF
    exp = (bits >> 23) & 0xFF
    ue8m0 = tl.minimum(tl.where(mant != 0, exp + 1, exp), 254)
    inv_scale = ((254 - ue8m0) << 23).to(tl.float32, bitcast=True)
    yq = tl.clamp(y32 * inv_scale[:, None], -448.0, 448.0)
    tl.store(
        out_q_ptr + row * out_q_stride_m + cols,
        tl.reshape(yq, (BLOCK,)).to(tl.float8e4nv),
    )
    u_words = tl.reshape(ue8m0, (BLOCK // 128, 4))
    shifts = tl.arange(0, 4) * 8
    packed = tl.sum((u_words & 0xFF) << shifts[None, :], axis=1)
    tl.store(
        out_sf_i32_ptr + row * out_sf_i32_stride_m + tl.arange(0, BLOCK // 128),
        packed,
    )


def _rms_norm_mxfp8_cast(x_2d: torch.Tensor, weight: torch.Tensor, eps: float):
    from vllm.models.deepseek_v4_1.tilelang.linear import empty_mxfp8

    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    m, h = x_c.shape
    out = empty_mxfp8(x_c)
    if m > 0:
        sf_i32 = out.scales.view(torch.int32)
        _rms_norm_mxfp8_cast_kernel[(m,)](
            x_c,
            weight,
            out.values,
            sf_i32,
            x_c.stride(0),
            out.values.stride(0),
            sf_i32.stride(0),
            EPS=float(eps),
            BLOCK=h,
            num_warps=8,
        )
    return out


class Ernie5_5MLP(nn.Module):
    """SiTU-GLU feed-forward block (dense layers and shared experts)."""

    def __init__(
        self,
        config: Ernie5_5Config,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if config.hidden_act != "situ":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. Only situ is supported."
            )
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SituAndMul(
            beta=config.activation_situ_beta,
            linear_beta=config.activation_situ_linear_beta,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from .sp_prefill import (
            apply_fp8_linear_into,
            can_use_prequant_fp8,
            current_sp,
            prequant_fp8_context,
        )

        sp = current_sp() if self.down_proj.reduce_results else None
        if sp is not None:
            if can_use_prequant_fp8(self.gate_up_proj):
                dbo = sp.start_gather_fp8_dbo(x)
                if dbo is not None:
                    gh, q_mine, s_mine, my_sl, peer_sl = dbo
                    gate_up = torch.empty(
                        (sp.num_tokens, self.gate_up_proj.weight.shape[0]),
                        dtype=x.dtype,
                        device=x.device,
                    )
                    apply_fp8_linear_into(
                        self.gate_up_proj, q_mine, gate_up[my_sl], scale=s_mine
                    )
                    q_peer, s_peer = sp.finish_gather_fp8_dbo(gh)
                    apply_fp8_linear_into(
                        self.gate_up_proj, q_peer, gate_up[peer_sl], scale=s_peer
                    )
                else:
                    q, s = sp.gather_fp8(x)
                    with prequant_fp8_context(q, s):
                        gate_up, _ = self.gate_up_proj(q)
            else:
                x = sp.gather(x)
                gate_up, _ = self.gate_up_proj(x)
        else:
            gate_up, _ = self.gate_up_proj(x)
        if sp is not None:
            if (
                gate_up.dtype == torch.bfloat16
                and gate_up.ndim == 2
                and can_use_prequant_fp8(self.down_proj)
            ):
                from .sp_prefill import situ_mul_fp8_quant_deepgemm

                L = sp.local_rows
                T = sp.num_tokens
                my_sl = slice(0, L) if sp.rank == 0 else slice(L, T)
                peer_sl = slice(L, T) if sp.rank == 0 else slice(0, L)
                gu_p = gate_up[peer_sl]
                gu_m = gate_up[my_sl]
                if gu_p.shape[0] > 64 and gu_m.shape[0] > 64:
                    q_p, s_p = situ_mul_fp8_quant_deepgemm(
                        gu_p, self.act_fn.beta, self.act_fn.linear_beta
                    )
                    res_dbo = sp.peer_first_fp8_linear_rs_dbo(
                        self.down_proj,
                        gu_m,
                        gu_m,
                        q_p,
                        s_p,
                        mine_prep_fn=lambda: situ_mul_fp8_quant_deepgemm(
                            gu_m, self.act_fn.beta, self.act_fn.linear_beta
                        ),
                    )
                    if res_dbo is not None:
                        return res_dbo
                q_all, s_all = situ_mul_fp8_quant_deepgemm(
                    gate_up, self.act_fn.beta, self.act_fn.linear_beta
                )
                partial = torch.empty(
                    (gate_up.shape[0], self.down_proj.weight.shape[0]),
                    dtype=gate_up.dtype,
                    device=gate_up.device,
                )
                apply_fp8_linear_into(self.down_proj, q_all, partial, scale=s_all)
                return sp.reduce_scatter(partial)
            x = self.act_fn(gate_up)
            partial = self.down_proj.quant_method.apply(self.down_proj, x, None)
            return sp.reduce_scatter(partial)
        if (
            gate_up.is_cuda
            and gate_up.shape[0] > 0
            and (gate_up.shape[0] <= _TL_DENSE_LIM or _INVARIANT_PREFILL_DENSE or _STRICT_PREFILL_INVARIANCE)
            and gate_up.ndim == 2
            and gate_up.dtype == torch.bfloat16
            and (gate_up.shape[1] // 2) % 128 == 0
            and getattr(self.down_proj, "tilelang_groups", 0) == 1
        ):
            from vllm.models.deepseek_v4_1.tilelang.linear import provide_mxfp8

            mxfp8_x = _situ_mxfp8_cast(
                gate_up, self.act_fn.beta, self.act_fn.linear_beta
            )
            with provide_mxfp8(mxfp8_x):
                l2pf_next = getattr(self, "_l2pf_next", None)
                if l2pf_next is not None and gate_up.shape[0] <= 64 and self.down_proj.reduce_results:
                    from vllm.distributed import tensor_model_parallel_all_reduce
                    from vllm.models.deepseek_v4_1 import l2_prefetch

                    partial = self.down_proj.quant_method.apply(
                        self.down_proj, mxfp8_x.rows, None
                    )
                    l2_prefetch.issue(l2pf_next, mxfp8_x.rows.shape[0])
                    return tensor_model_parallel_all_reduce(partial)
                x, _ = self.down_proj(mxfp8_x.rows)
                return x
        x = self.act_fn(gate_up)
        l2pf_next = getattr(self, "_l2pf_next", None)
        if l2pf_next is not None and x.shape[0] <= 64 and self.down_proj.reduce_results:
            from vllm.distributed import tensor_model_parallel_all_reduce
            from vllm.models.deepseek_v4_1 import l2_prefetch

            partial = self.down_proj.quant_method.apply(self.down_proj, x, None)
            l2_prefetch.issue(l2pf_next, x.shape[0])
            return tensor_model_parallel_all_reduce(partial)
        x, _ = self.down_proj(x)
        return x


@triton.jit
def _sigmoid(x):
    # torch's fp32 CUDA sigmoid: 1 / (1 + expf(-x)), IEEE division.
    return tldevice.div_rn(1.0, 1.0 + tldevice.exp(-x))


@triton.jit
def _split_sigmoid_sum_kernel(logits_ptr, out_ptr, stride, E: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, E)
    l0 = tl.load(logits_ptr + row * stride + offs).to(tl.float32)
    l1 = tl.load(logits_ptr + row * stride + E + offs).to(tl.float32)
    val = _sigmoid(l0) + _sigmoid(l1)
    tl.store(out_ptr + row * E + offs, val.to(out_ptr.dtype.element_ty))


def split_sigmoid_sum(
    logits: torch.Tensor, num_experts: int, *, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """``sigmoid(logits[:, :E]) + sigmoid(logits[:, E:])`` in one kernel."""
    num_tokens = logits.shape[0]
    out = torch.empty(
        (num_tokens, num_experts), dtype=dtype, device=logits.device
    )
    if (
        num_tokens
        and logits.stride(1) == 1
        and triton.next_power_of_2(num_experts) == num_experts
    ):
        _split_sigmoid_sum_kernel[(num_tokens,)](
            logits,
            out,
            logits.stride(0),
            E=num_experts,
            # Keep denormal results, as torch does.
            enable_reflect_ftz=False,
        )
    elif num_tokens:
        s = logits[:, :num_experts].sigmoid() + logits[:, num_experts:].sigmoid()
        out.copy_(s.to(dtype))
    return out


@triton.jit
def _ernie5_5_routing_kernel(
    scores_ptr,
    bias_ptr,
    scale_ptr,
    pad_ptr,
    weights_ptr,
    ids_ptr,
    stride,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    RENORM: tl.constexpr,
    HAS_PAD: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    kofs = tl.arange(0, TOPK_PAD)
    scores = tl.load(scores_ptr + row * stride + offs).to(tl.float32)
    sel = scores + tl.load(bias_ptr + offs)
    sel = tl.where(
        (sel == sel) & (sel > -3.4028234663852886e38),
        sel,
        -3.4028234663852886e38,
    )
    ids = tl.full((TOPK_PAD,), E, dtype=tl.int32)
    vals = tl.zeros((TOPK_PAD,), dtype=tl.float32)
    weights = tl.zeros((TOPK_PAD,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        best = tl.max(sel, 0)
        idx = tl.minimum(tl.min(tl.where(sel == best, offs, E), 0), E - 1)
        hit = offs == idx
        ids = tl.where(kofs == k, idx, ids)
        vals = tl.where(kofs == k, best, vals)
        weights = tl.where(kofs == k, tl.sum(tl.where(hit, scores, 0.0), 0), weights)
        sel = tl.where(hit, float("-inf"), sel)
    # Reorder to torch.topk(sorted=False) slots: experts above the k-th value
    # by index, then those equal to it by index.
    kmask = kofs < TOPK
    above = kmask & (vals > best)
    key = tl.where(above, ids, ids + E)
    slot = tl.sum((key[None, :] < key[:, None]).to(tl.int32), 1)
    move = slot[None, :] == kofs[:, None]
    ids = tl.sum(tl.where(move, ids[None, :], 0), 1)
    weights = tl.sum(tl.where(move, weights[None, :], 0.0), 1)
    if RENORM:
        # tl.sum's tree over the zero-padded slots adds in the same order as
        # torch's sum(-1); `/` would be approximate, torch divides with IEEE.
        total = tl.maximum(tl.sum(weights, 0), 1e-20)
        weights = tldevice.div_rn(weights, total)
    weights = weights * tl.load(scale_ptr + ids, mask=kmask, other=0.0)
    if HAS_PAD:
        # Padding rows select no expert.
        is_pad = tl.load(pad_ptr + row) != 0
        weights = tl.where(is_pad, 0.0, weights)
        ids = tl.where(is_pad, -1, ids)
    tl.store(weights_ptr + row * TOPK + kofs, weights, mask=kmask)
    tl.store(ids_ptr + row * TOPK + kofs, ids, mask=kmask)


def _ernie5_5_routing_torch(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
    scale: torch.Tensor,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    gating_output = gating_output.float()
    ids = torch.topk(gating_output + bias, topk, dim=-1, sorted=False).indices
    weights = gating_output.gather(1, ids)
    if renormalize:
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
    weights = weights * scale[ids]
    weights, ids = weights.float(), ids.int()
    if is_padding is not None:
        is_padding = is_padding.unsqueeze(1)
        weights = weights.masked_fill(is_padding, 0)
        ids = ids.masked_fill(is_padding, -1)
    return weights, ids


def _padding_mask(num_tokens: int) -> torch.Tensor | None:
    # Same mask as vLLM's built-in routers (VLLM_MOE_SKIP_PADDING).
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        is_padding = get_forward_context().is_padding
        # Naive DP dispatch routes the gathered batch, longer than the mask.
        if is_padding is not None and is_padding.numel() >= num_tokens:
            return is_padding[:num_tokens]
    return None


def ernie5_5_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    bias: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bias-corrected top-k over pre-reduced split-feature sigmoid scores.

    ``gating_output`` already holds ``sigmoid(l0) + sigmoid(l1)``. The selected
    scores are renormalized and multiplied by the learnable per-expert scale,
    indexed by logical expert id. CUDA graph padding rows get id -1 and
    weight 0. Runs as one Triton kernel when it can.
    """
    num_tokens, num_experts = gating_output.shape
    is_padding = _padding_mask(num_tokens)
    if num_experts == 512 and topk == 10:
        from .fast_routing import fast_ernie55_routing_512_top10
        res = fast_ernie55_routing_512_top10(
            gating_output, bias, scale, renormalize, is_padding
        )
        if res is not None:
            return res
    if (
        gating_output.dtype not in (torch.float32, torch.float16)
        or gating_output.stride(1) != 1
        or triton.next_power_of_2(num_experts) != num_experts
    ):
        return _ernie5_5_routing_torch(
            gating_output, topk, renormalize, bias, scale, is_padding
        )
    weights = torch.empty(
        (num_tokens, topk), dtype=torch.float32, device=gating_output.device
    )
    ids = torch.empty(
        (num_tokens, topk), dtype=torch.int32, device=gating_output.device
    )
    if num_tokens:
        _ernie5_5_routing_kernel[(num_tokens,)](
            gating_output,
            bias,
            scale,
            is_padding if is_padding is not None else ids,
            weights,
            ids,
            gating_output.stride(0),
            E=num_experts,
            TOPK=topk,
            TOPK_PAD=triton.next_power_of_2(topk),
            RENORM=renormalize,
            HAS_PAD=is_padding is not None,
            enable_reflect_ftz=False,
            # One warp per row, about 2x faster at 8K tokens than 4 warps.
            num_warps=1,
        )
    return weights, ids


class Ernie5_5RoutedOutputTransform(nn.Module):
    """Latent RMSNorm + up-projection applied after the expert combine."""

    def __init__(self, norm: RMSNorm, up_proj: ReplicatedLinear) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and self.norm.weight.dtype == torch.bfloat16
        ):
            from .sp_prefill import (
                add_sys_rmsnorm_fp8_quant_deepgemm,
                apply_fp8_linear_into,
                can_use_prequant_fp8,
                current_sp,
                rmsnorm_fp8_quant_deepgemm,
            )

            x_2d = hidden_states.view(-1, hidden_states.shape[-1])
            sp = current_sp()
            sys_add = sp.pop_ready_routed_sys_add() if sp is not None else None
            if (
                sys_add is not None
                and can_use_prequant_fp8(self.up_proj)
                and self.norm.weight.shape[0] == 2048
            ):
                mine_rt, recv_rt_addr, l_rows, my_rows = sys_add
                dev = mine_rt.device
                q, s = add_sys_rmsnorm_fp8_quant_deepgemm(
                    mine_rt,
                    recv_rt_addr,
                    self.norm.weight,
                    float(self.norm.variance_epsilon),
                )
                if mine_rt.shape[0] > 64:
                    from .l2_discard import discard_dead_l2

                    discard_dead_l2(mine_rt)
                out = torch.empty(
                    (l_rows, self.up_proj.weight.shape[0]),
                    dtype=hidden_states.dtype,
                    device=dev,
                )
                apply_fp8_linear_into(self.up_proj, q, out[:my_rows], scale=s)
                if my_rows < l_rows:
                    out[my_rows:].zero_()
                return out
            use_tl_latent_cast = (
                0 < x_2d.shape[0] <= _TL_DENSE_LIM
                or _STRICT_PREFILL_INVARIANCE
                or (sp is None and _INVARIANT_PREFILL_DENSE)
            )
            if (
                x_2d.shape[0] > _TL_DENSE_LIM
                and not use_tl_latent_cast
                and x_2d.shape[-1] % 512 == 0
                and x_2d.stride(-1) == 1
                and can_use_prequant_fp8(self.up_proj)
            ):
                q, s = rmsnorm_fp8_quant_deepgemm(
                    x_2d, self.norm.weight, self.norm.variance_epsilon
                )
                out = torch.empty(
                    (*hidden_states.shape[:-1], self.up_proj.weight.shape[0]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                apply_fp8_linear_into(
                    self.up_proj, q, out.view(x_2d.shape[0], -1), scale=s
                )
                return out
            if (
                x_2d.is_cuda
                and x_2d.shape[0] > 0
                and use_tl_latent_cast
                and x_2d.shape[-1] in (1024, 2048, 4096)
                and getattr(self.up_proj, "tilelang_groups", 0) == 1
            ):
                from vllm.models.deepseek_v4_1.tilelang.linear import provide_mxfp8

                mxfp8_n = _rms_norm_mxfp8_cast(
                    x_2d, self.norm.weight, float(self.norm.variance_epsilon)
                )
                with provide_mxfp8(mxfp8_n):
                    out, _ = self.up_proj(mxfp8_n.rows)
                return out.view(*hidden_states.shape[:-1], -1)
            # Bypass global Inductor 'native' RMSNorm priority inside opaque
            # moe_forward_shared custom op (replaces 7 eager ATen ops with 1 C++ op).
            from vllm import _custom_ops as ops

            x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
            normed = torch.empty_like(x_c)
            ops.rms_norm(
                normed, x_c, self.norm.weight, self.norm.variance_epsilon
            )
            out, _ = self.up_proj(normed.view_as(hidden_states))
            return out
        hidden_states, _ = self.up_proj(self.norm(hidden_states))
        return hidden_states


class Ernie5_5MoE(nn.Module):
    """Latent MoE with split-feature routing and per-expert scaling.

    Two routers score every token (``gate.weight`` and ``gate.weight_1``, fused
    here into one ``[2E, H]`` GEMM). Experts run in the ``moe_latent_size``
    space between ``fc1_latent_proj`` and ``latent_norm`` + ``fc2_latent_proj``;
    the shared expert sees the original hidden states.
    """

    def __init__(
        self,
        config: Ernie5_5Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        aux_stream: torch.cuda.Stream | None = None,
    ):
        super().__init__()
        if not getattr(config, "moe_split_feature_routing", False):
            raise ValueError("ERNIE 5.5 MoE requires moe_split_feature_routing.")
        if not getattr(config, "routed_scaling_factor_learnable", False):
            raise ValueError("ERNIE 5.5 MoE requires routed_scaling_factor_learnable.")
        if getattr(config, "n_group", 1) != 1 or getattr(config, "topk_group", 1) != 1:
            raise NotImplementedError("ERNIE 5.5 MoE only supports one expert group.")
        if getattr(config, "scoring_func", "sigmoid") != "sigmoid":
            raise NotImplementedError("ERNIE 5.5 MoE only supports sigmoid scoring.")

        parallel_config = get_current_vllm_config().parallel_config
        # EPLB remaps ids after routing; bias and scale stay indexed by logical id.
        self.enable_eplb = parallel_config.enable_eplb

        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        num_experts = config.n_routed_experts
        self.n_routed_experts = num_experts
        self.n_shared_experts = config.n_shared_experts
        self.ep_size = get_ep_group().world_size
        self.ep_rank = get_ep_group().rank_in_group
        self.n_logical_experts = num_experts
        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = (
            self.physical_expert_start + self.n_local_physical_experts
        )

        # On GB10 (SM12x), FP32 GateLinear falls back to SIMT SGEMM (~203 us/layer
        # decode, 100 ms prefill, 705 MB/step). BF16 weights + FP32 out_dtype uses
        # cuBLAS BF16 tensor cores with FP32 accumulation (half the bytes, ~4-5x faster).
        from vllm.platforms import current_platform

        cap = current_platform.get_device_capability()
        gate_dtype = (
            torch.bfloat16
            if cap is not None and cap.major == 12
            else torch.float32
        )
        self.gate = GateLinear(
            hidden_size,
            2 * num_experts,
            bias=False,
            out_dtype=torch.float32,
            params_dtype=gate_dtype,
            prefix=f"{prefix}.gate",
        )
        self.gate.routed_scaling_factor_param = nn.Parameter(
            torch.ones(num_experts, dtype=torch.float32), requires_grad=False
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(num_experts, dtype=torch.float32), requires_grad=False
        )

        self.shared_experts = Ernie5_5MLP(
            config,
            config.moe_intermediate_size * config.n_shared_experts,
            quant_config=quant_config,
            reduce_results=False,
            prefix=f"{prefix}.shared_experts",
        )
        self.fc1_latent_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1_latent_proj",
        )
        self.latent_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.fc2_latent_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2_latent_proj",
        )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            activation=config.hidden_act,
            activation_situ_beta=config.activation_situ_beta,
            activation_situ_linear_beta=config.activation_situ_linear_beta,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            custom_routing_function=partial(
                ernie5_5_routing,
                bias=self.e_score_correction_bias,
                scale=self.gate.routed_scaling_factor_param,
            ),
            router_logits_dtype=torch.float32,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            # fc1 runs outside the runner (see forward()); the norm + fc2 are
            # non-linear, so they run after the expert combine.
            routed_output_transform=Ernie5_5RoutedOutputTransform(
                self.latent_norm, self.fc2_latent_proj
            ),
        )
        # fc1 runs on this stream next to the router GEMM for small batches.
        self.aux_stream = aux_stream
        self.events = [torch.cuda.Event(), torch.cuda.Event()]
        self._packed_gate = None
        self._packed_gate_kernel = None
        self._bf16_gate_dec_kernel = None
        self._bf16_gate_pref_kernel = None

    def pack_gate_bf16(self) -> bool:
        """Pack BF16 router weights into lossless 12-bit packed_bf16 for decode.

        Keeps ``self.gate.weight`` intact for cuBLAS prefill (M > 16, 86 TFLOP/s)
        while cutting decode router DRAM reads by 25% (100% bit-exact).
        """
        from vllm.platforms import current_platform

        vllm_config = get_current_vllm_config()
        if (
            vllm_config.kernel_config.linear_backend != "tilelang"
            or not current_platform.is_device_capability_family(120)
            or self.gate.weight.dtype != torch.bfloat16
            or self.gate.out_dtype != torch.float32
        ):
            return False
        n, k = self.gate.weight.shape
        if n % 32 != 0 or k % 256 != 0:
            return False
        from vllm.models.deepseek_v4_1.tilelang.vocab import pack_bf16_weight

        self._packed_gate = pack_bf16_weight(
            self.gate.weight.data.clone(), in_place=True
        )
        return True

    def declare_kernels(self) -> None:
        import tilelang.language as T

        from vllm.models.deepseek_v4_1.tilelang import prepare
        from vllm.models.deepseek_v4_1.tilelang.gemm import bf16_gemm, bf16_gemm_decode
        from vllm.models.deepseek_v4_1.tilelang.vocab import packed_vocab_projection

        n, k = self.gate.weight.shape
        calls: list = []
        bf16_dec_call = None
        bf16_dec64_call = None
        bf16_pref_call = None
        if (
            (_INVARIANT_PREFILL_MISC or _STRICT_PREFILL_INVARIANCE)
            and self.gate.weight.dtype == torch.bfloat16
            and self.gate.out_dtype == torch.float32
            and n % 64 == 0
            and k % 64 == 0
        ):
            if _STRICT_PREFILL_INVARIANCE:
                bf16_dec_call = prepare.call(
                    bf16_gemm_decode,
                    n,
                    k,
                    block_M=16,
                    block_N=64,
                    block_K=64,
                    num_stages=3,
                    threads=128,
                    out_dtype=T.float32,
                )
                calls.append(bf16_dec_call)
            bf16_dec64_call = prepare.call(
                bf16_gemm_decode,
                n,
                k,
                block_M=64,
                block_N=64,
                block_K=64,
                num_stages=3,
                threads=128,
                out_dtype=T.float32,
            )
            calls.append(bf16_dec64_call)
            bf16_pref_call = prepare.call(
                bf16_gemm,
                n,
                k,
                block_M=128,
                block_N=min(128, n),
                block_K=64,
                num_stages=3,
                threads=256,
                out_dtype=T.float32,
            )
            calls.append(bf16_pref_call)

        packed_call = None
        if self._packed_gate is not None:
            base = self._packed_gate.exponent_base
            kw = {
                "block_M": 16,
                "block_N": 16,
                "num_stages": 2,
                "threads": 64,
                "step_groups": 2,
                "out_dtype": T.float32,
            }
            packed_call = (packed_vocab_projection, (n, k, base), kw)
            calls.append(packed_call)

        if not calls:
            return

        def bind() -> None:
            if bf16_dec_call is not None:
                self._bf16_gate_dec_kernel = prepare.launch(bf16_dec_call)
            if bf16_dec64_call is not None:
                self._bf16_gate_dec64_kernel = prepare.launch(bf16_dec64_call)
            if bf16_pref_call is not None:
                self._bf16_gate_pref_kernel = prepare.launch(bf16_pref_call)
            if packed_call is not None:
                self._packed_gate_kernel = packed_vocab_projection(
                    n, k, self._packed_gate.exponent_base, **kw
                )

        prepare.declare(lambda: calls, bind=bind)

    def _compute_gate_logits(self, x: torch.Tensor) -> torch.Tensor:
        if (
            (_INVARIANT_PREFILL_MISC or _STRICT_PREFILL_INVARIANCE)
            and x.dtype == torch.bfloat16
            and x.is_cuda
        ):
            ker_bf16 = None
            _m_g = x.shape[0]
            if _m_g <= 64 and _STRICT_PREFILL_INVARIANCE:
                ker_bf16 = getattr(self, "_bf16_gate_dec_kernel", None)
            elif 64 < _m_g <= 256:
                ker_bf16 = getattr(self, "_bf16_gate_dec64_kernel", None)
            elif _m_g > 256:
                ker_bf16 = getattr(self, "_bf16_gate_pref_kernel", None)
            if ker_bf16 is not None:
                x_c = x.contiguous()
                w = self.gate.weight
                if not w.is_contiguous():
                    w = w.contiguous()
                logits = torch.empty(
                    (x_c.shape[0], w.shape[0]),
                    dtype=torch.float32,
                    device=x_c.device,
                )
                ker_bf16(x_c, w, logits)
                return logits
        max_packed_rows = 64 if _BATCH_INVARIANT_VERIFY else 16
        if (
            self._packed_gate_kernel is not None
            and x.shape[0] <= max_packed_rows
            and x.dtype == torch.bfloat16
        ):
            pw = self._packed_gate
            x_c = x.contiguous()
            logits = torch.empty(
                (x_c.shape[0], self.gate.weight.shape[0]),
                dtype=torch.float32,
                device=x_c.device,
            )
            self._packed_gate_kernel(
                x_c,
                pw.values,
                pw.exception_rows,
                pw.exception_entries,
                pw.row_offsets,
                logits,
            )
            return logits
        logits, _ = self.gate(x)
        return logits

    def prepare_merged_fc1_sh_gu(self):
        hmerge = getattr(self, "_merged_fc1_sh_gu", None)
        if hmerge is not None:
            return hmerge if hmerge else None
        fc1_l = self.fc1_latent_proj
        sh_l = getattr(getattr(self, "shared_experts", None), "gate_up_proj", None)
        if sh_l is None:
            self._merged_fc1_sh_gu = False
            return None
        fc1_qm = getattr(fc1_l.quant_method, "prefill_fp8", fc1_l.quant_method)
        sh_qm = getattr(sh_l.quant_method, "prefill_fp8", sh_l.quant_method)
        hmerge = False
        if (
            hasattr(fc1_qm, "fp8_linear")
            and hasattr(sh_qm, "fp8_linear")
            and getattr(fc1_l, "bias", None) is None
            and getattr(sh_l, "bias", None) is None
        ):
            k_fc1 = fc1_qm.fp8_linear
            k_sh = sh_qm.fp8_linear
            p_fc1 = k_fc1._get_layer_params(fc1_l)
            p_sh = k_sh._get_layer_params(sh_l)
            if (
                k_fc1.use_deep_gemm_e8m0 == k_sh.use_deep_gemm_e8m0
                and p_fc1.weight.dtype == torch.float8_e4m3fn
                and p_sh.weight.dtype == torch.float8_e4m3fn
                and p_fc1.block_scale.dtype == p_sh.block_scale.dtype
                and p_fc1.weight.shape[1] == p_sh.weight.shape[1]
                and p_fc1.weight.shape[0] % 128 == 0
                and p_sh.weight.shape[0] % 128 == 0
            ):
                fc1_n = p_fc1.weight.shape[0]
                w_cat = torch.cat((p_fc1.weight, p_sh.weight), dim=0).contiguous()
                s_cat = torch.cat((p_fc1.block_scale, p_sh.block_scale), dim=0)
                s_cat = (
                    s_cat.T.contiguous().T
                    if p_fc1.block_scale.stride(0) == 1
                    else s_cat.contiguous()
                )
                fc1_l.weight.data = w_cat[:fc1_n]
                if hasattr(fc1_l, "tilelang_weight"):
                    fc1_l.tilelang_weight = fc1_l.weight
                sh_l.weight.data = w_cat[fc1_n:]
                if hasattr(sh_l, "tilelang_weight"):
                    sh_l.tilelang_weight = sh_l.weight
                hmerge = (
                    w_cat,
                    s_cat,
                    fc1_n,
                    k_fc1.use_deep_gemm_e8m0,
                )
        self._merged_fc1_sh_gu = hmerge
        return hmerge if hmerge else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        from .sp_prefill import (
            apply_fp8_linear_into,
            can_use_prequant_fp8,
            current_sp,
            prequant_fp8_context,
        )

        sp = current_sp()
        if (
            sp is not None
            and can_use_prequant_fp8(self.fc1_latent_proj)
            and can_use_prequant_fp8(self.shared_experts.gate_up_proj)
        ):
            # Compute router logits on local rows (half compute), and pack
            # [q_local | s_local | scores_local] into ONE RoCE all_gather.
            use_rt_ovl = can_use_prequant_fp8(self.shared_experts.down_proj)
            dbo = (
                sp.start_gather_fp8_dbo(hidden_states, extra=None)
                if use_rt_ovl
                else None
            )
            if dbo is not None:
                gh, q_mine, s_mine, my_sl, peer_sl = dbo
                logits_local = self._compute_gate_logits(hidden_states)
                scores_local_f16 = split_sigmoid_sum(
                    logits_local, self.n_routed_experts, dtype=torch.float16
                )
                T = sp.num_tokens
                H = hidden_states.shape[-1]
                routed_hidden_states = torch.empty(
                    (T, self.fc1_latent_proj.weight.shape[0]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                use_tl_cast_ovl = getattr(
                    getattr(
                        getattr(self.experts, "_quant_method", None),
                        "modular_experts",
                        None,
                    ),
                    "supports_deferred_routed_combine",
                    False,
                )
                mxfp8_routed = None
                if use_tl_cast_ovl:
                    from vllm.models.deepseek_v4_1.tilelang.linear import (
                        cast_mxfp8_into,
                        empty_mxfp8,
                        provide_mxfp8,
                    )

                    mxfp8_routed = empty_mxfp8(routed_hidden_states)

                hmerge = self.prepare_merged_fc1_sh_gu()

                if hmerge:
                    w_cat, s_cat, fc1_n, use_e8 = hmerge
                    both_m = torch.empty(
                        (q_mine.shape[0], w_cat.shape[0]),
                        dtype=hidden_states.dtype,
                        device=hidden_states.device,
                    )
                    torch.ops.vllm.fp8_gemm_nt_op(
                        q_mine, s_mine, w_cat, s_cat, both_m, use_e8
                    )
                    if mxfp8_routed is not None:
                        cast_mxfp8_into(
                            both_m[:, :fc1_n],
                            mxfp8_routed.values[my_sl],
                            mxfp8_routed.scales[my_sl],
                        )
                    else:
                        routed_hidden_states[my_sl].copy_(both_m[:, :fc1_n])
                    gu_mine = both_m[:, fc1_n:]
                else:
                    apply_fp8_linear_into(
                        self.fc1_latent_proj,
                        q_mine,
                        routed_hidden_states[my_sl],
                        scale=s_mine,
                    )
                    if mxfp8_routed is not None:
                        cast_mxfp8_into(
                            routed_hidden_states[my_sl],
                            mxfp8_routed.values[my_sl],
                            mxfp8_routed.scales[my_sl],
                        )
                    with prequant_fp8_context(q_mine, s_mine):
                        gu_mine, _ = self.shared_experts.gate_up_proj(q_mine)
                from .sp_prefill import situ_mul_fp8_quant_deepgemm

                act_fn = self.shared_experts.act_fn
                q_peer, s_peer = sp.finish_gather_fp8_dbo(gh)
                scores_f16 = torch.empty(
                    (T, self.n_routed_experts),
                    dtype=torch.float16,
                    device=hidden_states.device,
                )
                scores_h = sp.start_gather_f16_into(scores_local_f16, scores_f16)
                if hmerge:
                    w_cat, s_cat, fc1_n, use_e8 = hmerge
                    both_p = torch.empty(
                        (q_peer.shape[0], w_cat.shape[0]),
                        dtype=hidden_states.dtype,
                        device=hidden_states.device,
                    )
                    torch.ops.vllm.fp8_gemm_nt_op(
                        q_peer, s_peer, w_cat, s_cat, both_p, use_e8
                    )
                    if mxfp8_routed is not None:
                        cast_mxfp8_into(
                            both_p[:, :fc1_n],
                            mxfp8_routed.values[peer_sl],
                            mxfp8_routed.scales[peer_sl],
                        )
                    else:
                        routed_hidden_states[peer_sl].copy_(both_p[:, :fc1_n])
                    gu_peer = both_p[:, fc1_n:]
                else:
                    apply_fp8_linear_into(
                        self.fc1_latent_proj,
                        q_peer,
                        routed_hidden_states[peer_sl],
                        scale=s_peer,
                    )
                    if mxfp8_routed is not None:
                        cast_mxfp8_into(
                            routed_hidden_states[peer_sl],
                            mxfp8_routed.values[peer_sl],
                            mxfp8_routed.scales[peer_sl],
                        )
                    with prequant_fp8_context(q_peer, s_peer):
                        gu_peer, _ = self.shared_experts.gate_up_proj(q_peer)
                q_gu_p, s_gu_p = situ_mul_fp8_quant_deepgemm(
                    gu_peer, act_fn.beta, act_fn.linear_beta
                )
                if q_peer.shape[0] > 64:
                    from .l2_discard import discard_dead_l2 as _discard_l2

                    _discard_l2(both_p if hmerge else gu_peer)
                if scores_h is not None:
                    sp.finish_gather_f16_into(scores_h)
                else:
                    scores_f16 = sp.gather(scores_local_f16)

                def _run_shared_mine() -> torch.Tensor:
                    q_gu_m, s_gu_m = situ_mul_fp8_quant_deepgemm(
                        gu_mine, act_fn.beta, act_fn.linear_beta
                    )
                    if q_mine.shape[0] > 64:
                        from .l2_discard import discard_dead_l2 as _discard_l2_m

                        _discard_l2_m(both_m if hmerge else gu_mine)
                    sh_m = torch.empty(
                        (q_mine.shape[0], H),
                        dtype=hidden_states.dtype,
                        device=hidden_states.device,
                    )
                    apply_fp8_linear_into(
                        self.shared_experts.down_proj,
                        q_gu_m,
                        sh_m,
                        scale=s_gu_m,
                    )
                    return sh_m

                if sp.stash_shared_dbo(
                    self.shared_experts.down_proj,
                    q_gu_p,
                    s_gu_p,
                    _run_shared_mine,
                    H,
                ):
                    if mxfp8_routed is not None:
                        with provide_mxfp8(mxfp8_routed):
                            return self.experts(
                                hidden_states=routed_hidden_states,
                                router_logits=scores_f16,
                                shared_experts_input=hidden_states[:1].expand(T, -1),
                            )
                    return self.experts(
                        hidden_states=routed_hidden_states,
                        router_logits=scores_f16,
                        shared_experts_input=hidden_states[:1].expand(T, -1),
                    )
                shared_mine = _run_shared_mine()
                shared_peer = torch.empty(
                    (q_peer.shape[0], H),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                apply_fp8_linear_into(
                    self.shared_experts.down_proj,
                    q_gu_p,
                    shared_peer,
                    scale=s_gu_p,
                )
                if sp.stash_precomputed_shared_halves(shared_mine, shared_peer):
                    return self.experts(
                        hidden_states=routed_hidden_states,
                        router_logits=r_logits,
                        shared_experts_input=shared_mine[:1].expand(T, -1),
                    )
            logits_local = self._compute_gate_logits(hidden_states)
            scores_local_f16 = split_sigmoid_sum(
                logits_local, self.n_routed_experts, dtype=torch.float16
            )
            # Sigmoid sums lie in (0, 2): fp16 preserves 10 mantissa bits (~0.05%)
            # while halving router payload in the packed SP all-gather.
            q_full, s_full, scores_f16 = sp.gather_fp8(
                hidden_states, extra=scores_local_f16
            )
            scores = scores_f16.float()
            with prequant_fp8_context(q_full, s_full):
                routed_hidden_states = self.fc1_latent_proj(q_full)[0]
                return self.experts(
                    hidden_states=routed_hidden_states,
                    router_logits=scores,
                    shared_experts_input=q_full,
                )
        if sp is not None:
            hidden_states = sp.gather(hidden_states)

        def route() -> torch.Tensor:
            logits = self._compute_gate_logits(hidden_states)
            return split_sigmoid_sum(logits, self.n_routed_experts)

        aux_stream = self.aux_stream
        if hidden_states.shape[0] > envs.VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD:
            aux_stream = None
        if (
            hidden_states.shape[0] > 0
            and (
                hidden_states.shape[0] <= _TL_DENSE_LIM
                or _INVARIANT_PREFILL_DENSE
                or _STRICT_PREFILL_INVARIANCE
            )
            and hidden_states.ndim == 2
            and hidden_states.dtype == torch.bfloat16
            and getattr(self.fc1_latent_proj, "tilelang_groups", 0) == 1
            and getattr(self.shared_experts.gate_up_proj, "tilelang_groups", 0) == 1
        ):
            from vllm.models.deepseek_v4_1.tilelang.linear import (
                cast_mxfp8,
                provide_mxfp8,
            )

            x_2d = (
                hidden_states
                if hidden_states.is_contiguous()
                else hidden_states.contiguous()
            )
            mxfp8_x = cast_mxfp8(x_2d)
            with provide_mxfp8(mxfp8_x):
                scores, routed_hidden_states = maybe_execute_in_parallel(
                    route,
                    lambda: self.fc1_latent_proj(x_2d)[0],
                    self.events[0],
                    self.events[1],
                    aux_stream,
                )
                return self.experts(
                    hidden_states=routed_hidden_states,
                    router_logits=scores,
                    shared_experts_input=x_2d,
                )
        scores, routed_hidden_states = maybe_execute_in_parallel(
            route,
            lambda: self.fc1_latent_proj(hidden_states)[0],
            self.events[0],
            self.events[1],
            aux_stream,
        )
        return self.experts(
            hidden_states=routed_hidden_states,
            router_logits=scores,
            shared_experts_input=hidden_states,
        )
