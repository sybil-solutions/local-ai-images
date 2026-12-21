# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCA and DSA attention for ERNIE 5 (NVIDIA)."""

import copy
import dataclasses
import math
import os
from typing import Any, cast

import torch
from torch import nn

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    CacheConfig,
    VllmConfig,
    get_current_vllm_config,
    get_layers_from_vllm_config,
)
from vllm.config.cache import CacheDType
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.weight_transfer import copy_weight
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import downcast_to_mxfp
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.deepseek_v4.attention import DeepseekV4Attention
from vllm.models.deepseek_v4.common.ops.fused_indexer_q import MXFP4_BLOCK_SIZE
from vllm.models.deepseek_v4.compressor import CompressorMetadata, DeepseekCompressor
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferMLAAttention,
    DeepseekV4FlashInferSM120Attention,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
    _get_workspace_buffer,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
)
from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    DeepGemmQuantScaleFMT,
    get_paged_mqa_logits_metadata,
    get_tma_aligned_size,
    has_deep_gemm,
)
from vllm.utils.math_utils import round_up
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseBackend,
    FlashMLASparseImpl,
    FlashMLASparseMetadata,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerMetadataBuilder,
    _indexer_decode_metadata_tree_kernel,
    dsa_indexer_uses_fp4,
    get_max_prefill_buffer_size,
)
from vllm.v1.attention.ops.flashmla import (
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
)
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.workspace import current_workspace_manager

from vllm.models.ernie5_5.config import Ernie5_5Config

from .flashindexer import (
    FLASHINDEXER_MIN_KV_LEN,
    FLASHINDEXER_TOPK_HEADS,
    flashindexer_context,
    warmup_flashindexer_kernels,
)
from .indexer_fused_topk import (
    FusedTopkConfig,
    PrefillChunkSlices,
    build_fused_topk_config,
    fused_topk_context,
    select_split_config,
    split_prefill_chunks,
    warmup_fused_topk,
)
from .quant_config import keeps_fp8_wo_a

logger = init_logger(__name__)

VHA_RANK = 16
# FlashMLA sparse and the paged MQA logits kernels both use 64-token pages.
DSA_BLOCK_SIZE = 64
INDEXER_QUANT_BLOCK = 128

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


def hadamard_rows(x: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    """Hadamard transform per row, zero-padded around a hadacore tail overrun."""
    num_rows = x.shape[0]
    pad = -num_rows % max(1, 512 // x.shape[1])
    if pad:
        x = nn.functional.pad(x, (0, 0, 0, pad))
    elif inplace:
        x = x.contiguous()
    else:
        x = x.contiguous().clone()
    return ops.hadacore_transform(x, inplace=True)[:num_rows]


def _check_attn_tp(config: Ernie5_5Config) -> None:
    tp_size = get_tensor_model_parallel_world_size()
    for name in ("o_groups", "num_attention_heads", "hybrid_mla_num_attention_heads"):
        if getattr(config, name) % tp_size:
            raise ValueError(
                f"ERNIE 5.5 attention TP size {tp_size} must divide "
                f"{name}={getattr(config, name)}."
            )


@triton.jit
def _vha_ut_kernel(
    o_ptr,
    u_ptr,
    z_ptr,
    o_st,
    o_sh,
    z_st,
    z_sr,
    H: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    bd = tl.program_id(1)
    d = bd * BD + tl.arange(0, BD)
    h = tl.arange(0, H)
    r = tl.arange(0, R)
    o = tl.load(o_ptr + tok * o_st + h[:, None] * o_sh + d[None, :])
    u = tl.load(u_ptr + r[:, None] * H + h[None, :])
    z = tl.dot(u, o, out_dtype=tl.float32)
    tl.store(
        z_ptr + tok * z_st + r[:, None] * z_sr + d[None, :],
        z.to(z_ptr.dtype.element_ty),
    )


@triton.jit
def _vha_add_v_inplace_kernel(
    o_ptr,
    v_ptr,
    z_ptr,
    o_st,
    o_sh,
    z_st,
    z_sr,
    H: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    bd = tl.program_id(1)
    d = bd * BD + tl.arange(0, BD)
    h = tl.arange(0, H)
    r = tl.arange(0, R)
    o = tl.load(o_ptr + tok * o_st + h[:, None] * o_sh + d[None, :]).to(tl.float32)
    v = tl.load(v_ptr + h[:, None] * R + r[None, :])
    z = tl.load(z_ptr + tok * z_st + r[:, None] * z_sr + d[None, :])
    acc = tl.dot(v, z, acc=o, out_dtype=tl.float32)
    tl.store(
        o_ptr + tok * o_st + h[:, None] * o_sh + d[None, :],
        acc.to(o_ptr.dtype.element_ty),
    )


@triton.jit
def _vha_add_v_fp8_inplace_kernel(
    o_ptr,
    v_ptr,
    z_loc_ptr,
    recv_fp8_ptr,
    recv_sc_ptr,
    o_st,
    o_sh,
    z_st,
    z_sr,
    H: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
    HEAD_DIM: tl.constexpr = 512,
):
    tok = tl.program_id(0).to(tl.int64)
    bd = tl.program_id(1)
    d = bd * BD + tl.arange(0, BD)
    h = tl.arange(0, H)
    r = tl.arange(0, R)
    o = tl.load(o_ptr + tok * o_st + h[:, None] * o_sh + d[None, :]).to(tl.float32)
    v = tl.load(v_ptr + h[:, None] * R + r[None, :])
    z_loc = tl.load(z_loc_ptr + tok * z_st + r[:, None] * z_sr + d[None, :]).to(tl.float32)
    rec_bytes: tl.constexpr = HEAD_DIM + (HEAD_DIM // 128) * 4
    rec_base = (tok * R + r) * rec_bytes
    z_peer_q = tl.load(recv_fp8_ptr + rec_base[:, None] + d[None, :]).to(tl.float32)
    c_offs = bd * 2 + tl.arange(0, 2)
    sc_base = (tok * R + r) * (rec_bytes // 4) + (HEAD_DIM // 4)
    z_peer_sc = tl.load(recv_sc_ptr + sc_base[:, None] + c_offs[None, :])
    z_peer = tl.reshape(tl.reshape(z_peer_q, (R, 2, 128)) * z_peer_sc[:, :, None], (R, BD))
    z = (z_loc + z_peer).to(tl.bfloat16)
    acc = tl.dot(v, z, acc=o, out_dtype=tl.float32)
    tl.store(
        o_ptr + tok * o_st + h[:, None] * o_sh + d[None, :],
        acc.to(o_ptr.dtype.element_ty),
    )


class VHAPostMix(nn.Module):
    """Head mixing ``o[h] <- sum_g m[h, g] * o[g]`` with ``m = I + V @ U^T``."""

    def __init__(self, num_heads: int, rank: int = VHA_RANK) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        num_local_heads = num_heads // self.tp_size
        self.U = nn.Parameter(torch.zeros(num_local_heads, rank), requires_grad=False)
        self.V = nn.Parameter(torch.zeros(num_local_heads, rank), requires_grad=False)
        for param in (self.U, self.V):
            set_weight_attrs(param, {"weight_loader": self._load_local_heads})
        if self.tp_size == 1:
            self.register_buffer("m", torch.eye(num_heads), persistent=False)
        else:
            self.register_buffer(
                "_u_t_bf16",
                torch.zeros(rank, num_local_heads, dtype=torch.bfloat16),
                persistent=False,
            )
            self.register_buffer(
                "_v_bf16",
                torch.zeros(num_local_heads, rank, dtype=torch.bfloat16),
                persistent=False,
            )

    def _load_local_heads(self, param: nn.Parameter, loaded: torch.Tensor) -> None:
        rows = param.shape[0]
        copy_weight(param.data, loaded[self.tp_rank * rows : (self.tp_rank + 1) * rows])

    def fold(self) -> None:
        if self.tp_size != 1:
            self._u_t_bf16.copy_(self.U.t().to(torch.bfloat16))
            self._v_bf16.copy_(self.V.to(torch.bfloat16))
            return
        # Recomputed from U/V each time so repeated calls and weight
        # reloads stay idempotent; in place to keep CUDA graph addresses.
        eye = torch.eye(self.U.shape[0], dtype=self.U.dtype, device=self.U.device)
        self.m.copy_(torch.addmm(eye, self.V, self.U.t()))

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        # o: [num_tokens, num_local_heads, head_dim]
        if self.tp_size == 1:
            return torch.matmul(self.m, o)
        # TP: o + V @ all_reduce(U^T @ o) over this rank's heads.
        # In-place Triton kernels avoid both cuBLAS SM75 non-contiguous bmm fallback
        # and baddbmm's 95 MB output copy on strided HCA o_padded slices.
        num_tokens, num_heads, head_dim = o.shape
        rank = self.U.shape[1]
        if (
            o.is_cuda
            and o.dtype == torch.bfloat16
            and o.stride(2) == 1
            and num_tokens > 0
            and num_heads >= 16
            and num_heads & (num_heads - 1) == 0
            and rank >= 16
            and rank & (rank - 1) == 0
            and head_dim % 256 == 0
        ):
            bd = 256
            if (
                self.tp_size == 2
                and head_dim in (256, 512)
                and num_tokens >= 16
                and not _STRICT_PREFILL_INVARIANCE
            ):
                from vllm.distributed import get_tp_group
                from vllm.utils.torch_utils import current_stream

                tp_comm = getattr(
                    get_tp_group().device_communicator, "pynccl_comm", None
                )
                if tp_comm is not None and not tp_comm.disabled:
                    rec_bytes = head_dim + (head_dim // 128) * 4
                    z_local = torch.empty(
                        (num_tokens, rank, head_dim), dtype=o.dtype, device=o.device
                    )
                    from .sp_prefill import get_sp_async_roce, ptr_as_cuda_tensor
                    nbytes_vha = num_tokens * rank * rec_bytes
                    sp_ch = get_sp_async_roce()
                    use_sp_p2p = (
                        sp_ch is not None
                        and getattr(sp_ch, "inflight_seq", None) is None
                        and nbytes_vha > 0
                        and nbytes_vha % 16 == 0
                        and nbytes_vha <= getattr(sp_ch, "slot_bytes", 0)
                        and not torch.cuda.is_current_stream_capturing()
                    )
                    if use_sp_p2p:
                        vha_seq, vha_sa, vha_ra = sp_ch.begin_op(nbytes_vha)
                        send_buf = ptr_as_cuda_tensor(vha_sa, (num_tokens, rank, rec_bytes), torch.uint8, o.device)
                        recv_buf = ptr_as_cuda_tensor(vha_ra, (num_tokens, rank, rec_bytes), torch.uint8, o.device)
                    else:
                        send_buf = torch.empty(
                            (num_tokens, rank, rec_bytes), dtype=torch.uint8, device=o.device
                        )
                    fp8_max = torch.finfo(torch.float8_e4m3fn).max
                    _vha_ut_fp8_kernel[(num_tokens, head_dim // bd)](
                        o,
                        self._u_t_bf16,
                        z_local,
                        send_buf.view(torch.float8_e4m3fn),
                        send_buf.view(torch.float32),
                        o.stride(0),
                        o.stride(1),
                        z_local.stride(0),
                        z_local.stride(1),
                        H=num_heads,
                        R=rank,
                        BD=bd,
                        FP8_MAX=fp8_max,
                        HEAD_DIM=head_dim,
                        num_warps=4,
                    )
                    if use_sp_p2p:
                        sp_ch.ring_doorbell(vha_seq, nbytes_vha)
                        sp_ch.wait_op(vha_seq)
                    else:
                        ca_comm = getattr(
                            get_tp_group().device_communicator, "b12x_ar_comm", None
                        )
                        if (
                            ca_comm is not None
                            and hasattr(ca_comm, "should_p2p_exchange")
                            and ca_comm.should_p2p_exchange(send_buf)
                        ):
                            recv_buf = ca_comm.p2p_exchange(send_buf)
                        else:
                            recv_buf = torch.empty_like(send_buf)
                            peer = 1 - self.tp_rank
                            stream = current_stream()
                            tp_comm.nccl.ncclGroupStart()
                            tp_comm.send(send_buf, peer, stream)
                            tp_comm.recv(recv_buf, peer, stream)
                            tp_comm.nccl.ncclGroupEnd()
                    _vha_add_v_fp8_inplace_kernel[(num_tokens, head_dim // bd)](
                        o,
                        self._v_bf16,
                        z_local,
                        recv_buf.view(torch.float8_e4m3fn),
                        recv_buf.view(torch.float32),
                        o.stride(0),
                        o.stride(1),
                        z_local.stride(0),
                        z_local.stride(1),
                        H=num_heads,
                        R=rank,
                        BD=bd,
                        HEAD_DIM=head_dim,
                        num_warps=4,
                    )
                    return o
            z = torch.empty((num_tokens, rank, head_dim), dtype=o.dtype, device=o.device)
            _vha_ut_kernel[(num_tokens, head_dim // bd)](
                o,
                self._u_t_bf16,
                z,
                o.stride(0),
                o.stride(1),
                z.stride(0),
                z.stride(1),
                H=num_heads,
                R=rank,
                BD=bd,
                num_warps=4,
            )
            z = tensor_model_parallel_all_reduce(z)
            _vha_add_v_inplace_kernel[(num_tokens, head_dim // bd)](
                o,
                self._v_bf16,
                z,
                o.stride(0),
                o.stride(1),
                z.stride(0),
                z.stride(1),
                H=num_heads,
                R=rank,
                BD=bd,
                num_warps=4,
            )
            return o
        u = self.U.t().to(o.dtype).expand(num_tokens, -1, -1)
        z = tensor_model_parallel_all_reduce(torch.bmm(u, o))
        v = self.V.to(o.dtype).expand(num_tokens, -1, -1)
        return torch.baddbmm(o, v, z)


def fold_vha(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, VHAPostMix):
            module.fold()


@triton.jit
def _vha_inv_rope_quant_kernel(
    o_ptr,
    m_ptr,
    positions_ptr,
    cos_sin_ptr,
    out_ptr,
    scale_ptr,
    num_tokens,
    o_stride_token,
    o_stride_head,
    cache_stride_pos,
    out_stride_group,
    scale_stride_group,
    scale_stride_k,
    NUM_HEADS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # One program per (token, 128-wide chunk of every head).
    tok = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    heads = tl.arange(0, NUM_HEADS)
    group = heads // HEADS_PER_GROUP
    head_in_group = heads % HEADS_PER_GROUP
    # Byte `chunk` of each head's packed int32 UE8M0 scale (little endian).
    scale_idx = group * scale_stride_group + head_in_group * scale_stride_k + tok
    scale_bytes = scale_ptr + scale_idx * 4 + chunk
    if tok >= num_tokens:
        # TMA-aligned padding rows of the scale buffer.
        tl.store(scale_bytes, tl.zeros((NUM_HEADS,), dtype=tl.uint8))
        return
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(
        o_ptr + tok * o_stride_token + heads[:, None] * o_stride_head + cols[None, :]
    )
    mix = tl.load(m_ptr + heads[:, None] * NUM_HEADS + heads[None, :])
    # Head mixing with fp32 accumulation, then inverse RoPE on interleaved pairs.
    y = tl.dot(mix.to(x.dtype), x, out_dtype=tl.float32)
    if chunk * BLOCK + BLOCK > NOPE_DIM:
        rope = chunk * (BLOCK // 2) + tl.arange(0, BLOCK // 2) - NOPE_DIM // 2
        is_rope = rope >= 0
        pos = tl.load(positions_ptr + tok)
        cs = cos_sin_ptr + pos * cache_stride_pos + tl.maximum(rope, 0)
        cos = tl.load(cs, mask=is_rope, other=1.0)[None, :]
        sin = tl.load(cs + HALF_ROPE, mask=is_rope, other=0.0)[None, :]
        y_even, y_odd = tl.split(tl.reshape(y, (NUM_HEADS, BLOCK // 2, 2)))
        y = tl.reshape(
            tl.join(y_even * cos + y_odd * sin, y_odd * cos - y_even * sin),
            (NUM_HEADS, BLOCK),
        )
    # Per-(head, 128) UE8M0 scale, as fused_inv_rope_fp8_quant.
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10)
    scale = tl.math.exp2(tl.ceil(tl.log2(amax * (1.0 / FP8_MAX))))
    y_q = tl.clamp(y / scale[:, None], -FP8_MAX, FP8_MAX)
    out_rows = out_ptr + group * out_stride_group + tok * HEADS_PER_GROUP * HEAD_DIM
    out_rows += head_in_group * HEAD_DIM
    tl.store(out_rows[:, None] + cols[None, :], y_q.to(tl.float8e4nv))
    exp_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
    tl.store(scale_bytes, exp_byte.to(tl.uint8))


def vha_inv_rope_fp8_quant(
    o: torch.Tensor,
    mix: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_groups: int,
    nope_dim: int,
    rope_dim: int,
) -> QuantizedActivation:
    """VHA head mixing + `fused_inv_rope_fp8_quant` (SM100 layout) in one kernel."""
    num_tokens, num_heads, head_dim = o.shape
    block = 128
    heads_per_group = num_heads // n_groups
    assert head_dim == nope_dim + rope_dim and head_dim == 4 * block
    assert o.stride(-1) == 1 and nope_dim % 2 == 0
    width = heads_per_group * head_dim
    out = torch.empty(
        (n_groups, num_tokens, width), dtype=torch.float8_e4m3fn, device=o.device
    )
    aligned = get_tma_aligned_size(num_tokens, torch.int32.itemsize)
    scale = torch.empty(
        (n_groups, heads_per_group, aligned), dtype=torch.int32, device=o.device
    )
    if aligned:
        _vha_inv_rope_quant_kernel[(aligned, head_dim // block)](
            o,
            mix,
            positions,
            cos_sin_cache,
            out,
            scale.view(torch.uint8),
            num_tokens,
            o.stride(0),
            o.stride(1),
            cos_sin_cache.stride(0),
            out.stride(0),
            scale.stride(0),
            scale.stride(1),
            NUM_HEADS=num_heads,
            HEADS_PER_GROUP=heads_per_group,
            HEAD_DIM=head_dim,
            NOPE_DIM=nope_dim,
            HALF_ROPE=rope_dim // 2,
            BLOCK=block,
            FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
            num_warps=4,
        )
    return QuantizedActivation(
        data=out.transpose(0, 1),
        scale=scale.permute(2, 0, 1)[:num_tokens],
        orig_dtype=o.dtype,
        orig_shape=out.transpose(0, 1).shape,
        quant_key=kFp8Dynamic128Sym,
    )


@triton.jit
def _vha_tp2_inv_rope_quant_kernel(
    o_ptr,
    v_ptr,
    z_ptr,
    positions_ptr,
    cos_sin_ptr,
    out_ptr,
    scale_ptr,
    num_tokens,
    o_stride_token,
    o_stride_head,
    z_stride_token,
    z_stride_rank,
    cache_stride_pos,
    out_stride_group,
    scale_stride_group,
    scale_stride_k,
    NUM_HEADS: tl.constexpr,
    RANK: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # Fused TP2 VHA (o + V @ z) + inverse RoPE + 1x128 UE8M0 FP8 quant.
    # One program per (token, 128-wide chunk of every local head).
    tok = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    heads = tl.arange(0, NUM_HEADS)
    group = heads // HEADS_PER_GROUP
    head_in_group = heads % HEADS_PER_GROUP
    scale_idx = group * scale_stride_group + head_in_group * scale_stride_k + tok
    scale_bytes = scale_ptr + scale_idx * 4 + chunk
    if tok >= num_tokens:
        tl.store(scale_bytes, tl.zeros((NUM_HEADS,), dtype=tl.uint8))
        return
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    r = tl.arange(0, RANK)
    x = tl.load(
        o_ptr + tok * o_stride_token + heads[:, None] * o_stride_head + cols[None, :]
    ).to(tl.float32)
    v = tl.load(v_ptr + heads[:, None] * RANK + r[None, :])
    z = tl.load(
        z_ptr + tok * z_stride_token + r[:, None] * z_stride_rank + cols[None, :]
    )
    y = tl.dot(v, z, acc=x, out_dtype=tl.float32)
    if chunk * BLOCK + BLOCK > NOPE_DIM:
        rope = chunk * (BLOCK // 2) + tl.arange(0, BLOCK // 2) - NOPE_DIM // 2
        is_rope = rope >= 0
        pos = tl.load(positions_ptr + tok)
        cs = cos_sin_ptr + pos * cache_stride_pos + tl.maximum(rope, 0)
        cos = tl.load(cs, mask=is_rope, other=1.0)[None, :]
        sin = tl.load(cs + HALF_ROPE, mask=is_rope, other=0.0)[None, :]
        y_even, y_odd = tl.split(tl.reshape(y, (NUM_HEADS, BLOCK // 2, 2)))
        y = tl.reshape(
            tl.join(y_even * cos + y_odd * sin, y_odd * cos - y_even * sin),
            (NUM_HEADS, BLOCK),
        )
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10)
    scale = tl.math.exp2(tl.ceil(tl.log2(amax * (1.0 / FP8_MAX))))
    y_q = tl.clamp(y / scale[:, None], -FP8_MAX, FP8_MAX)
    out_rows = out_ptr + group * out_stride_group + tok * HEADS_PER_GROUP * HEAD_DIM
    out_rows += head_in_group * HEAD_DIM
    tl.store(out_rows[:, None] + cols[None, :], y_q.to(tl.float8e4nv))
    exp_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
    tl.store(scale_bytes, exp_byte.to(tl.uint8))


@triton.jit
def _vha_ut_fp8_kernel(
    o_ptr,
    u_ptr,
    z_loc_ptr,
    send_fp8_ptr,
    send_sc_ptr,
    o_st,
    o_sh,
    z_st,
    z_sr,
    H: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HEAD_DIM: tl.constexpr = 512,
):
    # Compute z_local = U^T @ o (BF16) in BD=256 tiles (halving CTA launches &
    # u reloads) and pack two 128-dim FP8 blocks + fp32 scales into send_buf
    # (528 B per (tok, r) for D=512; 264 B per (tok, r) for D=256).
    tok = tl.program_id(0).to(tl.int64)
    bd = tl.program_id(1)
    d = bd * BD + tl.arange(0, BD)
    h = tl.arange(0, H)
    r = tl.arange(0, R)
    o = tl.load(o_ptr + tok * o_st + h[:, None] * o_sh + d[None, :])
    u = tl.load(u_ptr + r[:, None] * H + h[None, :])
    z = tl.dot(u, o, out_dtype=tl.float32)
    tl.store(
        z_loc_ptr + tok * z_st + r[:, None] * z_sr + d[None, :],
        z.to(z_loc_ptr.dtype.element_ty),
    )
    z2 = tl.reshape(z, (R, 2, 128))
    amax = tl.maximum(tl.max(tl.abs(z2), axis=2), 1e-10)
    sc = amax * (1.0 / FP8_MAX)
    z_q = tl.clamp(z2 / sc[:, :, None], -FP8_MAX, FP8_MAX)
    z_q = tl.reshape(z_q, (R, BD)).to(tl.float8e4nv)
    rec_bytes: tl.constexpr = HEAD_DIM + (HEAD_DIM // 128) * 4
    rec_base = (tok * R + r) * rec_bytes
    tl.store(send_fp8_ptr + rec_base[:, None] + d[None, :], z_q)
    c_offs = bd * 2 + tl.arange(0, 2)
    sc_base = (tok * R + r) * (rec_bytes // 4) + (HEAD_DIM // 4)
    tl.store(send_sc_ptr + sc_base[:, None] + c_offs[None, :], sc)


@triton.jit
def _vha_tp2_fp8_inv_rope_quant_kernel(
    o_ptr,
    v_ptr,
    z_loc_ptr,
    recv_fp8_ptr,
    recv_sc_ptr,
    positions_ptr,
    cos_sin_ptr,
    out_ptr,
    scale_ptr,
    num_tokens,
    o_stride_token,
    o_stride_head,
    z_stride_token,
    z_stride_rank,
    cache_stride_pos,
    out_stride_group,
    scale_stride_group,
    scale_stride_k,
    NUM_HEADS: tl.constexpr,
    RANK: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # Fused TP2 VHA (o + V @ (z_local + dequant(z_peer_fp8))) + inv_rope + FP8 quant.
    tok = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    heads = tl.arange(0, NUM_HEADS)
    group = heads // HEADS_PER_GROUP
    head_in_group = heads % HEADS_PER_GROUP
    scale_idx = group * scale_stride_group + head_in_group * scale_stride_k + tok
    scale_bytes = scale_ptr + scale_idx * 4 + chunk
    if tok >= num_tokens:
        tl.store(scale_bytes, tl.zeros((NUM_HEADS,), dtype=tl.uint8))
        return
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    r = tl.arange(0, RANK)
    x = tl.load(
        o_ptr + tok * o_stride_token + heads[:, None] * o_stride_head + cols[None, :]
    ).to(tl.float32)
    v = tl.load(v_ptr + heads[:, None] * RANK + r[None, :])
    z_loc = tl.load(
        z_loc_ptr + tok * z_stride_token + r[:, None] * z_stride_rank + cols[None, :]
    ).to(tl.float32)
    rec_base = (tok * RANK + r) * 528
    z_peer_q = tl.load(recv_fp8_ptr + rec_base[:, None] + cols[None, :]).to(tl.float32)
    sc_base = (tok * RANK + r) * 132 + 128 + chunk
    z_peer_sc = tl.load(recv_sc_ptr + sc_base)
    z = (z_loc + z_peer_q * z_peer_sc[:, None]).to(tl.bfloat16)
    y = tl.dot(v, z, acc=x, out_dtype=tl.float32)
    if chunk * BLOCK + BLOCK > NOPE_DIM:
        rope = chunk * (BLOCK // 2) + tl.arange(0, BLOCK // 2) - NOPE_DIM // 2
        is_rope = rope >= 0
        pos = tl.load(positions_ptr + tok)
        cs = cos_sin_ptr + pos * cache_stride_pos + tl.maximum(rope, 0)
        cos = tl.load(cs, mask=is_rope, other=1.0)[None, :]
        sin = tl.load(cs + HALF_ROPE, mask=is_rope, other=0.0)[None, :]
        y_even, y_odd = tl.split(tl.reshape(y, (NUM_HEADS, BLOCK // 2, 2)))
        y = tl.reshape(
            tl.join(y_even * cos + y_odd * sin, y_odd * cos - y_even * sin),
            (NUM_HEADS, BLOCK),
        )
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10)
    scale = tl.math.exp2(tl.ceil(tl.log2(amax * (1.0 / FP8_MAX))))
    y_q = tl.clamp(y / scale[:, None], -FP8_MAX, FP8_MAX)
    out_rows = out_ptr + group * out_stride_group + tok * HEADS_PER_GROUP * HEAD_DIM
    out_rows += head_in_group * HEAD_DIM
    tl.store(out_rows[:, None] + cols[None, :], y_q.to(tl.float8e4nv))
    exp_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
    tl.store(scale_bytes, exp_byte.to(tl.uint8))


@triton.jit
def _vha_ut_only_send_slot_kernel(
    o_ptr,
    u_ptr,
    send_addr,
    num_tokens,
    o_st,
    o_sh,
    H: tl.constexpr,
    R: tl.constexpr,
    FP8_MAX: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr = 2,
    HEAD_DIM: tl.constexpr = 512,
):
    """VHA U^T @ o writing directly to RDMA send_slot (HEAD_DIM in {256, 512})."""
    pid = tl.program_id(0).to(tl.int64)
    base_tok = pid * TOKENS_PER_CTA
    n_tok = num_tokens.to(tl.int64)
    h = tl.arange(0, H)
    r = tl.arange(0, R)
    u = tl.load(u_ptr + r[:, None] * H + h[None, :])
    send_fp8_ptr = send_addr.to(tl.pointer_type(tl.float8e4nv))
    send_sc_ptr = (send_addr + n_tok * (R * HEAD_DIM)).to(tl.pointer_type(tl.float32))
    N_BD: tl.constexpr = HEAD_DIM // 256
    N_SC: tl.constexpr = HEAD_DIM // 128
    for dt in range(TOKENS_PER_CTA):
        tok = base_tok + dt
        if tok < n_tok:
            fp8_base = (tok * R + r) * HEAD_DIM
            for bd in tl.static_range(N_BD):
                d = bd * 256 + tl.arange(0, 256)
                o = tl.load(o_ptr + tok * o_st + h[:, None] * o_sh + d[None, :])
                z = tl.dot(u, o, out_dtype=tl.float32)
                z2 = tl.reshape(z, (R, 2, 128))
                amax = tl.maximum(tl.max(tl.abs(z2), axis=2), 1e-10)
                sc = amax * (1.0 / FP8_MAX)
                z_q = tl.clamp(z2 / sc[:, :, None], -FP8_MAX, FP8_MAX)
                z_q = tl.reshape(z_q, (R, 256)).to(tl.float8e4nv)
                tl.store(send_fp8_ptr + fp8_base[:, None] + d[None, :], z_q)
                c_offs = bd * 2 + tl.arange(0, 2)
                tl.store(
                    send_sc_ptr + (tok * N_SC + c_offs[:, None]) * R + r[None, :],
                    tl.trans(sc),
                )


@triton.jit
def _vha_tp2_fp8_inv_rope_quant_noz_kernel(
    o_ptr,
    u_ptr,
    v_ptr,
    recv_q_ptr,
    recv_sc_ptr,
    positions_ptr,
    cos_sin_ptr,
    out_ptr,
    scale_i32_ptr,
    num_tokens,
    aligned_tokens,
    o_stride_token,
    o_stride_head,
    cache_stride_pos,
    out_stride_group,
    scale_stride_group,
    scale_stride_k,
    NUM_HEADS: tl.constexpr,
    RANK: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr = 4,
):
    """Recomputes z_loc = (U^T @ o).bf16 in registers (deletes 12.6 GB z_local DRAM traffic)."""
    pid = tl.program_id(0).to(tl.int64)
    base_tok = pid * TOKENS_PER_CTA
    n_tok = num_tokens.to(tl.int64)
    n_aligned = aligned_tokens.to(tl.int64)
    heads = tl.arange(0, NUM_HEADS)
    group = heads // HEADS_PER_GROUP
    head_in_group = heads % HEADS_PER_GROUP
    r = tl.arange(0, RANK)
    u = tl.load(u_ptr + r[:, None] * NUM_HEADS + heads[None, :])
    v = tl.load(v_ptr + heads[:, None] * RANK + r[None, :])
    for dt in range(TOKENS_PER_CTA):
        tok = base_tok + dt
        if tok < n_aligned:
            scale_idx = (
                group * scale_stride_group + head_in_group * scale_stride_k + tok
            )
            if tok >= n_tok:
                tl.store(
                    scale_i32_ptr + scale_idx, tl.zeros((NUM_HEADS,), dtype=tl.int32)
                )
            else:
                pos = tl.load(positions_ptr + tok)
                out_rows = (
                    out_ptr
                    + group * out_stride_group
                    + tok * HEADS_PER_GROUP * HEAD_DIM
                    + head_in_group * HEAD_DIM
                )
                packed_scale = tl.zeros((NUM_HEADS,), dtype=tl.int32)
                for bd in tl.static_range(2):
                    cols = bd * 256 + tl.arange(0, 256)
                    o_bf16 = tl.load(
                        o_ptr
                        + tok * o_stride_token
                        + heads[:, None] * o_stride_head
                        + cols[None, :]
                    )
                    z_loc = (
                        tl.dot(u, o_bf16, out_dtype=tl.float32)
                        .to(tl.bfloat16)
                        .to(tl.float32)
                    )
                    x = o_bf16.to(tl.float32)
                    z_peer_q2 = tl.reshape(
                        tl.load(
                            recv_q_ptr
                            + (tok * RANK + r[:, None]) * HEAD_DIM
                            + cols[None, :],
                            cache_modifier=".cv",
                        ).to(tl.float32),
                        (RANK, 2, 128),
                    )
                    c_offs = bd * 2 + tl.arange(0, 2)
                    sc_pair = tl.trans(
                        tl.load(
                            recv_sc_ptr
                            + (tok * 4 + c_offs[:, None]) * RANK
                            + r[None, :],
                            cache_modifier=".cv",
                        )
                    )
                    z_loc2 = tl.reshape(z_loc, (RANK, 2, 128))
                    z = tl.reshape(
                        z_loc2 + z_peer_q2 * sc_pair[:, :, None], (RANK, 256)
                    ).to(tl.bfloat16)
                    y = tl.dot(v, z, acc=x, out_dtype=tl.float32)
                    if bd * 256 + 256 > NOPE_DIM:
                        rope = bd * 128 + tl.arange(0, 128) - NOPE_DIM // 2
                        is_rope = rope >= 0
                        cs = cos_sin_ptr + pos * cache_stride_pos + tl.maximum(rope, 0)
                        cos = tl.load(cs, mask=is_rope, other=1.0)[None, :]
                        sin = tl.load(cs + HALF_ROPE, mask=is_rope, other=0.0)[None, :]
                        y_even, y_odd = tl.split(tl.reshape(y, (NUM_HEADS, 128, 2)))
                        y = tl.reshape(
                            tl.join(
                                y_even * cos + y_odd * sin,
                                y_odd * cos - y_even * sin,
                            ),
                            (NUM_HEADS, 256),
                        )
                    y2 = tl.reshape(y, (NUM_HEADS, 2, 128))
                    amax = tl.maximum(tl.max(tl.abs(y2), axis=2), 1e-10)
                    scale = tl.math.exp2(tl.ceil(tl.log2(amax * (1.0 / FP8_MAX))))
                    y_q = tl.reshape(
                        tl.clamp(y2 / scale[:, :, None], -FP8_MAX, FP8_MAX),
                        (NUM_HEADS, 256),
                    )
                    tl.store(out_rows[:, None] + cols[None, :], y_q.to(tl.float8e4nv))
                    exp_bytes = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
                    e0, e1 = tl.split(exp_bytes)
                    packed_scale = (
                        packed_scale
                        | (e0 << ((bd * 2) * 8))
                        | (e1 << ((bd * 2 + 1) * 8))
                    )
                tl.store(scale_i32_ptr + scale_idx, packed_scale)


@triton.jit
def _vha_tp2_fp8_gated_quant_noz_kernel(
    o_ptr,
    u_ptr,
    v_ptr,
    recv_q_ptr,
    recv_sc_ptr,
    gate_ptr,
    out_ptr,
    scale_i32_ptr,
    slice_rows,
    o_stride_token,
    o_stride_head,
    gate_stride_row,
    scale_stride_k,
    NUM_HEADS: tl.constexpr,
    RANK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    FP8_MAX: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr = 4,
):
    """Fused z_local-free DSA TP2 VHA (o + V @ z) + sigmoid(gate) + UE8M0 FP8 quant."""
    pid = tl.program_id(0).to(tl.int64)
    base_tok = pid * TOKENS_PER_CTA
    n_slice = slice_rows.to(tl.int64)
    heads = tl.arange(0, NUM_HEADS)
    r = tl.arange(0, RANK)
    u = tl.load(u_ptr + r[:, None] * NUM_HEADS + heads[None, :])
    v = tl.load(v_ptr + heads[:, None] * RANK + r[None, :])
    hidden: tl.constexpr = NUM_HEADS * HEAD_DIM
    for dt in range(TOKENS_PER_CTA):
        tok = base_tok + dt
        if tok < n_slice:
            packed_scale = tl.zeros((NUM_HEADS,), dtype=tl.int32)
            out_row = out_ptr + tok * hidden + heads[:, None] * HEAD_DIM
            gate_row = gate_ptr + tok * gate_stride_row + heads[:, None] * HEAD_DIM
            for bd in tl.static_range(2):
                cols = bd * 256 + tl.arange(0, 256)
                o_bf16 = tl.load(
                    o_ptr
                    + tok * o_stride_token
                    + heads[:, None] * o_stride_head
                    + cols[None, :]
                )
                z_loc = (
                    tl.dot(u, o_bf16, out_dtype=tl.float32)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                x = o_bf16.to(tl.float32)
                z_peer_q2 = tl.reshape(
                    tl.load(
                        recv_q_ptr
                        + (tok * RANK + r[:, None]) * HEAD_DIM
                        + cols[None, :],
                        cache_modifier=".cv",
                    ).to(tl.float32),
                    (RANK, 2, 128),
                )
                c_offs = bd * 2 + tl.arange(0, 2)
                sc_pair = tl.trans(
                    tl.load(
                        recv_sc_ptr
                        + (tok * 4 + c_offs[:, None]) * RANK
                        + r[None, :],
                        cache_modifier=".cv",
                    )
                )
                z_loc2 = tl.reshape(z_loc, (RANK, 2, 128))
                z = tl.reshape(
                    z_loc2 + z_peer_q2 * sc_pair[:, :, None], (RANK, 256)
                ).to(tl.bfloat16)
                o_vha = tl.dot(v, z, acc=x, out_dtype=tl.float32).to(tl.bfloat16)
                g = tl.load(gate_row + cols[None, :]).to(tl.float32)
                s_g = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
                y = (o_vha.to(tl.float32) * s_g).to(tl.bfloat16).to(tl.float32)
                y2 = tl.reshape(y, (NUM_HEADS, 2, 128))
                amax = tl.maximum(tl.max(tl.abs(y2), axis=2), 1e-10)
                exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
                y_q = tl.reshape(
                    tl.clamp(y2 * tl.math.exp2(-exponent)[:, :, None], -FP8_MAX, FP8_MAX),
                    (NUM_HEADS, 256),
                )
                tl.store(out_row + cols[None, :], y_q.to(tl.float8e4nv))
                e0, e1 = tl.split(exponent.to(tl.int32) + 127)
                packed_scale = (
                    packed_scale
                    | ((e0 & 0xFF) << ((bd * 2) * 8))
                    | ((e1 & 0xFF) << ((bd * 2 + 1) * 8))
                )
            tl.store(scale_i32_ptr + heads * scale_stride_k + tok, packed_scale)


@triton.jit
def _vha_tp2_fp8_gated_quant_hd256_noz_kernel(
    o_ptr,
    u_ptr,
    v_ptr,
    recv_q_ptr,
    recv_sc_ptr,
    gate_ptr,
    out_ptr,
    scale_i32_ptr,
    slice_rows,
    recv_tok_offset,
    recv_total_tokens,
    o_stride_token,
    o_stride_head,
    gate_stride_row,
    scale_stride_k,
    NUM_HEADS: tl.constexpr,
    RANK: tl.constexpr,
    FP8_MAX: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr = 2,
):
    """Fused z_local-free DSA HD=256 TP2 VHA + sigmoid(gate) + DeepGEMM UE8M0 FP8 quant."""
    pid = tl.program_id(0).to(tl.int64)
    base_tok = pid * TOKENS_PER_CTA
    n_slice = slice_rows.to(tl.int64)
    t_off = recv_tok_offset.to(tl.int64)
    heads = tl.arange(0, NUM_HEADS)
    r = tl.arange(0, RANK)
    cols = tl.arange(0, 256)
    u = tl.load(u_ptr + r[:, None] * NUM_HEADS + heads[None, :])
    v = tl.load(v_ptr + heads[:, None] * RANK + r[None, :])
    hidden: tl.constexpr = NUM_HEADS * 256
    NUM_PACKS: tl.constexpr = hidden // 512
    p_idx = tl.arange(0, NUM_PACKS)
    shifts = tl.arange(0, 4)[None, :] * 8
    c_offs = tl.arange(0, 2)
    for dt in range(TOKENS_PER_CTA):
        tok = base_tok + dt
        if tok < n_slice:
            rtok = t_off + tok
            o_bf16 = tl.load(
                o_ptr
                + tok * o_stride_token
                + heads[:, None] * o_stride_head
                + cols[None, :]
            )
            z_loc = (
                tl.dot(u, o_bf16, out_dtype=tl.float32)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            x = o_bf16.to(tl.float32)
            z_peer_q2 = tl.reshape(
                tl.load(
                    recv_q_ptr + (rtok * RANK + r[:, None]) * 256 + cols[None, :],
                    cache_modifier=".cv",
                ).to(tl.float32),
                (RANK, 2, 128),
            )
            sc_pair = tl.trans(
                tl.load(
                    recv_sc_ptr + (rtok * 2 + c_offs[:, None]) * RANK + r[None, :],
                    cache_modifier=".cv",
                )
            )
            z_loc2 = tl.reshape(z_loc, (RANK, 2, 128))
            z = tl.reshape(
                z_loc2 + z_peer_q2 * sc_pair[:, :, None], (RANK, 256)
            ).to(tl.bfloat16)
            o_vha = tl.dot(v, z, acc=x, out_dtype=tl.float32).to(tl.bfloat16)
            g = tl.load(
                gate_ptr + tok * gate_stride_row + heads[:, None] * 256 + cols[None, :]
            ).to(tl.float32)
            s_g = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
            y = (o_vha.to(tl.float32) * s_g).to(tl.bfloat16).to(tl.float32)
            y4 = tl.reshape(y, (NUM_PACKS, 4, 128))
            amax = tl.maximum(tl.max(tl.abs(y4), axis=2), 1e-10)
            exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
            y_q = tl.reshape(
                tl.clamp(y4 * tl.math.exp2(-exponent)[:, :, None], -FP8_MAX, FP8_MAX),
                (NUM_HEADS, 256),
            )
            out_row = out_ptr + tok * hidden + heads[:, None] * 256
            tl.store(out_row + cols[None, :], y_q.to(tl.float8e4nv))
            packed_scale = tl.sum(
                ((exponent.to(tl.int32) + 127) & 0xFF) << shifts, axis=1
            )
            tl.store(scale_i32_ptr + p_idx * scale_stride_k + tok, packed_scale)


def _vha_ut_only_send_slot(
    ch,
    o_slice: torch.Tensor,
    u_t_bf16: torch.Tensor,
    s_tokens: int,
    num_heads: int,
    rank_vha: int,
    fp8_max: float,
    tpc: int = 2,
    head_dim: int = 512,
) -> tuple[int, int, int]:
    rec_bytes = head_dim + (head_dim // 128) * 4
    vha_bytes = s_tokens * rank_vha * rec_bytes
    seq, send_addr, recv_addr = ch.begin_op(vha_bytes)
    _vha_ut_only_send_slot_kernel[(triton.cdiv(s_tokens, tpc),)](
        o_slice,
        u_t_bf16,
        send_addr,
        s_tokens,
        o_slice.stride(0),
        o_slice.stride(1),
        H=num_heads,
        R=rank_vha,
        FP8_MAX=fp8_max,
        TOKENS_PER_CTA=tpc,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    ch.ring_doorbell(seq, vha_bytes)
    return seq, recv_addr, vha_bytes


def _vha_wait_and_stage_recv(
    ch,
    seq: int,
    recv_addr: int,
    vha_bytes: int,
    s_tokens: int,
    rank_vha: int,
    device: torch.device,
    scratch_idx: int = 0,
    head_dim: int = 512,
    zero_copy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .sp_prefill import (
        copy_recv_slot_to_gpu,
        ptr_as_cuda_tensor,
    )

    ch.wait_op(seq)
    q_bytes = s_tokens * rank_vha * head_dim
    if zero_copy:
        return (
            ptr_as_cuda_tensor(recv_addr, (q_bytes,), torch.float8_e4m3fn, device),
            ptr_as_cuda_tensor(
                recv_addr + q_bytes,
                ((vha_bytes - q_bytes) // 4,),
                torch.float32,
                device,
            ),
        )
    recv_gpu = copy_recv_slot_to_gpu(recv_addr, vha_bytes, device, scratch_idx)
    return (
        recv_gpu[:q_bytes].view(torch.float8_e4m3fn),
        recv_gpu[q_bytes:vha_bytes].view(torch.float32),
    )


def vha_tp2_inv_rope_fp8_quant(
    o: torch.Tensor,
    vha: VHAPostMix,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_groups: int,
    nope_dim: int,
    rope_dim: int,
    overlap_fn=None,
):
    """TP2 VHA ``U^T @ o -> comm -> fused (o + V @ z) + inv_rope + FP8 quant``."""
    from vllm.distributed import get_tp_group
    from vllm.utils.torch_utils import current_stream

    from .sp_prefill import get_sp_async_roce

    num_tokens, num_heads, head_dim = o.shape
    rank = vha.U.shape[1]
    block = 128
    heads_per_group = num_heads // n_groups
    width = heads_per_group * head_dim
    out = torch.empty(
        (n_groups, num_tokens, width), dtype=torch.float8_e4m3fn, device=o.device
    )
    aligned = get_tma_aligned_size(num_tokens, torch.int32.itemsize)
    scale = torch.empty(
        (n_groups, heads_per_group, aligned), dtype=torch.int32, device=o.device
    )
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    ch = get_sp_async_roce() if overlap_fn is not None else None
    vha_nbytes = num_tokens * rank * 528
    if (
        ch is not None
        and vha.tp_size == 2
        and head_dim == 512
        and 0 < vha_nbytes <= ch.slot_bytes
    ):
        tpc = 2
        seq, recv_addr, vha_bytes = _vha_ut_only_send_slot(
            ch, o, vha._u_t_bf16, num_tokens, num_heads, rank, fp8_max, tpc
        )
        overlap_res = overlap_fn()
        recv_q, recv_sc = _vha_wait_and_stage_recv(
            ch, seq, recv_addr, vha_bytes, num_tokens, rank, o.device, scratch_idx=0
        )
        if aligned:
            _vha_tp2_fp8_inv_rope_quant_noz_kernel[(triton.cdiv(aligned, tpc),)](
                o,
                vha._u_t_bf16,
                vha._v_bf16,
                recv_q,
                recv_sc,
                positions,
                cos_sin_cache,
                out,
                scale,
                num_tokens,
                aligned,
                o.stride(0),
                o.stride(1),
                cos_sin_cache.stride(0),
                out.stride(0),
                scale.stride(0),
                scale.stride(1),
                NUM_HEADS=num_heads,
                RANK=rank,
                HEADS_PER_GROUP=heads_per_group,
                HEAD_DIM=head_dim,
                NOPE_DIM=nope_dim,
                HALF_ROPE=rope_dim // 2,
                FP8_MAX=fp8_max,
                TOKENS_PER_CTA=tpc,
                num_warps=4,
            )
        return out.transpose(0, 1), scale.permute(2, 0, 1)[:num_tokens], overlap_res

    overlap_res = overlap_fn() if overlap_fn is not None else None
    tp_comm = getattr(get_tp_group().device_communicator, "pynccl_comm", None)
    if (
        vha.tp_size == 2
        and head_dim == 512
        and tp_comm is not None
        and not tp_comm.disabled
        and num_tokens > 0
    ):
        z_local = torch.empty(
            (num_tokens, rank, head_dim), dtype=o.dtype, device=o.device
        )
        from .sp_prefill import get_sp_async_roce, ptr_as_cuda_tensor
        nbytes_vha = num_tokens * rank * 528
        sp_ch = get_sp_async_roce()
        use_sp_p2p = (
            sp_ch is not None
            and getattr(sp_ch, "inflight_seq", None) is None
            and nbytes_vha > 0
            and nbytes_vha % 16 == 0
            and nbytes_vha <= getattr(sp_ch, "slot_bytes", 0)
            and not torch.cuda.is_current_stream_capturing()
        )
        if use_sp_p2p:
            vha_seq, vha_sa, vha_ra = sp_ch.begin_op(nbytes_vha)
            send_buf = ptr_as_cuda_tensor(vha_sa, (num_tokens, rank, 528), torch.uint8, o.device)
            recv_buf = ptr_as_cuda_tensor(vha_ra, (num_tokens, rank, 528), torch.uint8, o.device)
        else:
            send_buf = torch.empty(
                (num_tokens, rank, 528), dtype=torch.uint8, device=o.device
            )
        _vha_ut_fp8_kernel[(num_tokens, head_dim // 256)](
            o,
            vha._u_t_bf16,
            z_local,
            send_buf.view(torch.float8_e4m3fn),
            send_buf.view(torch.float32),
            o.stride(0),
            o.stride(1),
            z_local.stride(0),
            z_local.stride(1),
            H=num_heads,
            R=rank,
            BD=256,
            FP8_MAX=fp8_max,
            num_warps=4,
        )
        if use_sp_p2p:
            sp_ch.ring_doorbell(vha_seq, nbytes_vha)
            sp_ch.wait_op(vha_seq)
        else:
            ca_comm = getattr(
                get_tp_group().device_communicator, "b12x_ar_comm", None
            )
            if (
                ca_comm is not None
                and hasattr(ca_comm, "should_p2p_exchange")
                and ca_comm.should_p2p_exchange(send_buf)
            ):
                recv_buf = ca_comm.p2p_exchange(send_buf)
            else:
                recv_buf = torch.empty_like(send_buf)
                peer = 1 - vha.tp_rank
                stream = current_stream()
                tp_comm.nccl.ncclGroupStart()
                tp_comm.send(send_buf, peer, stream)
                tp_comm.recv(recv_buf, peer, stream)
                tp_comm.nccl.ncclGroupEnd()
        if aligned:
            _vha_tp2_fp8_inv_rope_quant_kernel[(aligned, head_dim // block)](
                o,
                vha._v_bf16,
                z_local,
                recv_buf.view(torch.float8_e4m3fn),
                recv_buf.view(torch.float32),
                positions,
                cos_sin_cache,
                out,
                scale.view(torch.uint8),
                num_tokens,
                o.stride(0),
                o.stride(1),
                z_local.stride(0),
                z_local.stride(1),
                cos_sin_cache.stride(0),
                out.stride(0),
                scale.stride(0),
                scale.stride(1),
                NUM_HEADS=num_heads,
                RANK=rank,
                HEADS_PER_GROUP=heads_per_group,
                HEAD_DIM=head_dim,
                NOPE_DIM=nope_dim,
                HALF_ROPE=rope_dim // 2,
                BLOCK=block,
                FP8_MAX=fp8_max,
                num_warps=4,
            )
        if overlap_fn is not None:
            return out.transpose(0, 1), scale.permute(2, 0, 1)[:num_tokens], overlap_res
        return out.transpose(0, 1), scale.permute(2, 0, 1)[:num_tokens]

    bd = 256
    z = torch.empty((num_tokens, rank, head_dim), dtype=o.dtype, device=o.device)
    _vha_ut_kernel[(num_tokens, head_dim // bd)](
        o,
        vha._u_t_bf16,
        z,
        o.stride(0),
        o.stride(1),
        z.stride(0),
        z.stride(1),
        H=num_heads,
        R=rank,
        BD=bd,
        num_warps=4,
    )
    z = tensor_model_parallel_all_reduce(z)
    if aligned:
        _vha_tp2_inv_rope_quant_kernel[(aligned, head_dim // block)](
            o,
            vha._v_bf16,
            z,
            positions,
            cos_sin_cache,
            out,
            scale.view(torch.uint8),
            num_tokens,
            o.stride(0),
            o.stride(1),
            z.stride(0),
            z.stride(1),
            cos_sin_cache.stride(0),
            out.stride(0),
            scale.stride(0),
            scale.stride(1),
            NUM_HEADS=num_heads,
            RANK=rank,
            HEADS_PER_GROUP=heads_per_group,
            HEAD_DIM=head_dim,
            NOPE_DIM=nope_dim,
            HALF_ROPE=rope_dim // 2,
            BLOCK=block,
            FP8_MAX=fp8_max,
            num_warps=4,
        )
    if overlap_fn is not None:
        return out.transpose(0, 1), scale.permute(2, 0, 1)[:num_tokens], overlap_res
    return out.transpose(0, 1), scale.permute(2, 0, 1)[:num_tokens]


def _alloc_tma_scale(m: int, cols: int, device: torch.device) -> torch.Tensor:
    """Allocate col-major ``(m, cols)`` int32 UE8M0 scale with 16B-aligned zeroed tail."""
    tma_m = get_tma_aligned_size(m, torch.int32.itemsize)
    buf = torch.empty((cols, tma_m), dtype=torch.int32, device=device)
    if m < tma_m:
        buf[:, m:].zero_()
    return buf.transpose(0, 1)[:m]


@triton.jit
def _sigmoid_mul_quant_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    scale_ptr,
    num_rows,
    x_stride_g,
    x_stride_m,
    gate_stride,
    scale_stride_k,
    HIDDEN: tl.constexpr,
    PACKS_PER_GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # One program per (BLOCK_M rows, 4 quant groups = one packed scale int32).
    rows = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < num_rows
    rows = rows.to(tl.int64)
    pid_pack = tl.program_id(0)
    cols = pid_pack * 4 * BLOCK + tl.arange(0, 4 * BLOCK)
    mask = row_mask[:, None] & (cols < HIDDEN)[None, :]
    g_idx = (pid_pack // PACKS_PER_GROUP).to(tl.int64)
    local_cols = (pid_pack % PACKS_PER_GROUP) * 4 * BLOCK + tl.arange(0, 4 * BLOCK)
    x = tl.load(
        x_ptr + g_idx * x_stride_g + rows[:, None] * x_stride_m + local_cols[None, :],
        mask=mask,
        other=0.0,
    )
    g = tl.load(
        gate_ptr + rows[:, None] * gate_stride + cols[None, :], mask=mask, other=0.0
    )
    # Same bf16 roundings as `x * torch.sigmoid(gate)`.
    s = tl.sigmoid(g.to(tl.float32)).to(x.dtype).to(tl.float32)
    y = (x.to(tl.float32) * s).to(x.dtype).to(tl.float32)
    y = tl.reshape(y, (BLOCK_M, 4, BLOCK))
    amax = tl.maximum(tl.max(tl.abs(y), axis=2), 1e-10)
    exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
    y_q = tl.clamp(y * tl.math.exp2(-exponent)[:, :, None], -FP8_MAX, FP8_MAX)
    tl.store(
        out_ptr + rows[:, None] * HIDDEN + cols[None, :],
        tl.reshape(y_q, (BLOCK_M, 4 * BLOCK)).to(out_ptr.dtype.element_ty),
        mask=mask,
    )
    shifts = tl.arange(0, 4) * 8
    packed = tl.sum((exponent.to(tl.int32) + 127) << shifts[None, :], axis=1)
    tl.store(scale_ptr + pid_pack * scale_stride_k + rows, packed, row_mask)


def sigmoid_mul_quant_fp8(
    x: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x * sigmoid(gate)`` as 1x128 UE8M0 FP8 with DeepGEMM-packed scales.

    Accepts either 2D ``[M, H]`` or group-major 3D ``[G, M, N]`` (with
    ``G * N == H`` and ``N % 512 == 0``) to avoid transposing grouped ``wo_a``
    outputs before ``wo_b``.
    """
    block = 128
    if x.ndim == 3:
        n_groups, num_rows, group_n = x.shape
        hidden = n_groups * group_n
        assert group_n % (4 * block) == 0 and x.stride(-1) == 1
        x_stride_g = x.stride(0)
        x_stride_m = x.stride(1)
        packs_per_group = group_n // (4 * block)
    else:
        num_rows, hidden = x.shape
        assert x.stride(-1) == 1
        x_stride_g = 0
        x_stride_m = x.stride(0)
        packs_per_group = hidden // (4 * block)
    assert gate.shape == (num_rows, hidden) and hidden % (4 * block) == 0
    assert gate.stride(-1) == 1
    out = torch.empty((num_rows, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    packs = hidden // (4 * block)
    scale = _alloc_tma_scale(num_rows, packs, x.device)
    block_m = 4
    if num_rows:
        _sigmoid_mul_quant_kernel[(packs, triton.cdiv(num_rows, block_m))](
            x,
            gate,
            out,
            scale,
            num_rows,
            x_stride_g,
            x_stride_m,
            gate.stride(0),
            scale.stride(1),
            HIDDEN=hidden,
            PACKS_PER_GROUP=packs_per_group,
            BLOCK=block,
            BLOCK_M=block_m,
            FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
            num_warps=4,
        )
    return out, scale


class GatedDeepGemmLinear:
    """``linear(x * sigmoid(gate))`` with the gate fused into the input FP8 quant."""

    def __init__(self, linear: nn.Module, kernel) -> None:
        self.linear = linear
        self.kernel = kernel

    @classmethod
    def wrap(cls, linear: nn.Module) -> "GatedDeepGemmLinear | None":
        from vllm.model_executor.kernels.linear.scaled_mm.deep_gemm import (
            DeepGemmFp8BlockScaledMMKernel,
        )

        qm = getattr(linear.quant_method, "prefill_fp8", linear.quant_method)
        kernel = getattr(qm, "fp8_linear", None)
        # The fused quant writes packed int32 UE8M0 scales (SM100/SM120 only;
        # Hopper takes float32 scales).
        if (
            not isinstance(kernel, DeepGemmFp8BlockScaledMMKernel)
            or not kernel.use_deep_gemm_e8m0
            or DeepGemmQuantScaleFMT.from_oracle() != DeepGemmQuantScaleFMT.UE8M0
            or getattr(linear, "input_size_per_partition", linear.input_size) % 512
        ):
            return None
        return cls(linear, kernel)

    def apply_partial(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        q, scale = sigmoid_mul_quant_fp8(x, gate)
        params = self.kernel._get_layer_params(self.linear)
        return self.kernel.apply_block_scaled_mm(
            A=q, B=params.weight, As=scale, Bs=params.block_scale
        )

    def __call__(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        out = self.apply_partial(x, gate)
        if (
            getattr(self.linear, "reduce_results", False)
            and get_tensor_model_parallel_world_size() > 1
        ):
            out = tensor_model_parallel_all_reduce(out)
        return out


class Ernie5_5Compressor(DeepseekCompressor):
    """Keeps C128 compression in piecewise CUDA graphs (upstream #59709) and
    serves decode ``fused_wkv_wgate`` from lossless 12-bit packed BF16."""

    def pack_wkv_wgate_bf16(self) -> bool:
        if os.environ.get("ERNIE55_SM120_FAST_ROUTER", "0") == "1":
            return False
        vllm_config = get_current_vllm_config()
        if (
            vllm_config.kernel_config.linear_backend != "tilelang"
            or not current_platform.is_device_capability_family(120)
            or self.fused_wkv_wgate.weight.dtype != torch.bfloat16
        ):
            return False
        n, k = self.fused_wkv_wgate.weight.shape
        if n % 32 != 0 or k % 256 != 0:
            return False
        from vllm.models.deepseek_v4_1.tilelang.vocab import pack_bf16_weight

        self._packed_wkv_wgate = pack_bf16_weight(
            self.fused_wkv_wgate.weight.data.clone(), in_place=True
        )
        self._packed_wkv_wgate_kernel = None
        return True

    def declare_kernels(self) -> None:
        import tilelang.language as T

        from vllm.models.deepseek_v4_1.tilelang import prepare
        from vllm.models.deepseek_v4_1.tilelang.gemm import bf16_gemm, bf16_gemm_decode
        from vllm.models.deepseek_v4_1.tilelang.vocab import packed_vocab_projection

        n, k = self.fused_wkv_wgate.weight.shape
        calls: list = []
        bf16_dec_call = None
        bf16_pref_call = None
        if (
            (_INVARIANT_PREFILL_MISC or _STRICT_PREFILL_INVARIANCE)
            and self.fused_wkv_wgate.weight.dtype == torch.bfloat16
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
            bf16_pref_call = prepare.call(
                bf16_gemm,
                n,
                k,
                block_M=64,
                block_N=min(128, n),
                block_K=64,
                num_stages=3,
                threads=128,
                out_dtype=T.float32,
            )
            calls.append(bf16_pref_call)

        pw = getattr(self, "_packed_wkv_wgate", None)
        packed_call = None
        if pw is not None:
            base = pw.exponent_base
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
                self._bf16_wkv_dec_kernel = prepare.launch(bf16_dec_call)
            if bf16_pref_call is not None:
                self._bf16_wkv_pref_kernel = prepare.launch(bf16_pref_call)
            if packed_call is not None:
                self._packed_wkv_wgate_kernel = packed_vocab_projection(
                    n, k, pw.exponent_base, **kw
                )

        prepare.declare(lambda: calls, bind=bind)

    def project_kv_score(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            (_INVARIANT_PREFILL_MISC or _STRICT_PREFILL_INVARIANCE)
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
        ):
            ker_bf16 = None
            if hidden_states.shape[0] <= 64 and _STRICT_PREFILL_INVARIANCE:
                ker_bf16 = getattr(self, "_bf16_wkv_dec_kernel", None)
            elif hidden_states.shape[0] > 64:
                ker_bf16 = getattr(self, "_bf16_wkv_pref_kernel", None)
            if ker_bf16 is not None:
                x_c = hidden_states.contiguous()
                w = self.fused_wkv_wgate.weight
                if not w.is_contiguous():
                    w = w.contiguous()
                out = torch.empty(
                    (x_c.shape[0], w.shape[0]),
                    dtype=torch.float32,
                    device=x_c.device,
                )
                ker_bf16(x_c, w, out)
                return out
        ker = getattr(self, "_packed_wkv_wgate_kernel", None)
        max_packed_rows = 64 if _BATCH_INVARIANT_VERIFY else 16
        if (
            ker is not None
            and hidden_states.shape[0] <= max_packed_rows
            and hidden_states.dtype == torch.bfloat16
        ):
            pw = self._packed_wkv_wgate
            x_c = hidden_states.contiguous()
            out = torch.empty(
                (x_c.shape[0], self.fused_wkv_wgate.weight.shape[0]),
                dtype=torch.float32,
                device=x_c.device,
            )
            ker(
                x_c,
                pw.values,
                pw.exception_rows,
                pw.exception_entries,
                pw.row_offsets,
                out,
            )
            return out
        if os.environ.get("ERNIE55_SM120_FAST_ROUTER", "0") == "1":
            from .fast_router import fast_bf16_fp32_linear
            fast_out = fast_bf16_fp32_linear(hidden_states, self.fused_wkv_wgate.weight)
            if fast_out is not None:
                return fast_out
        return torch.mm(
            hidden_states,
            self.fused_wkv_wgate.weight.T,
            out_dtype=torch.float32,
        )

    def forward(self, *args, **kwargs):
        metadata = get_forward_context().attn_metadata
        if torch.cuda.is_current_stream_capturing() and isinstance(metadata, dict):
            name = self.state_cache.prefix
            state = metadata.get(name)
            if state is not None and state.c128_boundary is False:
                metadata[name] = dataclasses.replace(state, c128_boundary=None)
        return super().forward(*args, **kwargs)


@triton.jit
def _inv_rope_inplace_kernel(
    o_ptr,
    positions_ptr,
    cos_sin_ptr,
    o_stride_tok,
    o_stride_head,
    cs_stride_pos,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    pos = tl.load(positions_ptr + tok).to(tl.int64)
    i = tl.arange(0, HALF_ROPE)
    cos = tl.load(cos_sin_ptr + pos * cs_stride_pos + i).to(tl.float32)
    sin = tl.load(cos_sin_ptr + pos * cs_stride_pos + HALF_ROPE + i).to(tl.float32)
    base = o_ptr + tok * o_stride_tok + head * o_stride_head + NOPE_DIM
    even = tl.load(base + 2 * i).to(tl.float32)
    odd = tl.load(base + 2 * i + 1).to(tl.float32)
    r_even = even * cos + odd * sin
    r_odd = odd * cos - even * sin
    tl.store(base + 2 * i, r_even.to(o_ptr.dtype.element_ty))
    tl.store(base + 2 * i + 1, r_odd.to(o_ptr.dtype.element_ty))


@triton.jit
def _inv_rope_mxfp8_cast_kernel(
    o_ptr,
    positions_ptr,
    cos_sin_ptr,
    out_q_ptr,
    out_sf_i32_ptr,
    o_stride_tok,
    o_stride_head,
    cs_stride_pos,
    out_q_stride_m,
    out_sf_i32_stride_m,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    """Fused inverse RoPE + block-32 UE8M0 MXFP8 cast for ``head_dim=512, nope=448, rope=64``."""
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    pos = tl.load(positions_ptr + tok).to(tl.int64)
    o_base = o_ptr + tok * o_stride_tok + head * o_stride_head
    q_base = out_q_ptr + tok * out_q_stride_m + head * 512
    sf_base = out_sf_i32_ptr + tok * out_sf_i32_stride_m + head * 4
    offs = tl.arange(0, 128)
    shifts = tl.arange(0, 4) * 8

    for b in tl.static_range(4):
        cols = b * 128 + offs
        v = tl.load(o_base + cols).to(tl.float32)
        if b == 3:
            rope = tl.arange(0, 64) - 32
            is_rope = rope >= 0
            cs = cos_sin_ptr + pos * cs_stride_pos + tl.maximum(rope, 0)
            cos = tl.load(cs, mask=is_rope, other=1.0).to(tl.float32)
            sin = tl.load(cs + HALF_ROPE, mask=is_rope, other=0.0).to(tl.float32)
            v_even, v_odd = tl.split(tl.reshape(v, (64, 2)))
            r_even = v_even * cos + v_odd * sin
            r_odd = v_odd * cos - v_even * sin
            v = tl.reshape(tl.join(r_even, r_odd), (128,)).to(tl.bfloat16).to(tl.float32)
        y4 = tl.reshape(v, (4, 32))
        amax = tl.maximum(tl.max(tl.abs(y4), axis=1), 1e-4)
        bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        mant = bits & 0x7FFFFF
        exp = (bits >> 23) & 0xFF
        ue8m0 = tl.minimum(tl.where(mant != 0, exp + 1, exp), 254)
        inv_scale = ((254 - ue8m0) << 23).to(tl.float32, bitcast=True)
        yq = tl.clamp(y4 * inv_scale[:, None], -448.0, 448.0)
        tl.store(q_base + cols, tl.reshape(yq, (128,)).to(tl.float8e4nv))
        packed_sf = tl.sum((ue8m0 & 0xFF) << shifts, axis=0)
        tl.store(sf_base + b, packed_sf)


_WO_A_DECODE_KERNELS: dict[tuple[int, int, int, int], object] = {}
_WO_A_PREFILL_KERNELS: dict[tuple[int, int, int], object] = {}


def _run_inv_rope_mxfp8_cast(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    xq: torch.Tensor,
    xsf: torch.Tensor,
    *,
    nope_dim: int,
    rope_dim: int,
) -> None:
    """Apply in-place inverse RoPE on ``o`` and cast rows into ``(xq, xsf)``."""
    from vllm.models.deepseek_v4_1.tilelang import pdl

    num_tokens, num_heads, head_dim = o.shape
    half_rope = rope_dim // 2
    width = num_heads * head_dim
    if head_dim == 512 and nope_dim == 448 and rope_dim == 64:
        if num_tokens > 0:
            sf_i32 = xsf.view(torch.int32)
            _inv_rope_mxfp8_cast_kernel[(num_tokens, num_heads)](
                o,
                positions,
                cos_sin_cache,
                xq,
                sf_i32,
                o.stride(0),
                o.stride(1),
                cos_sin_cache.stride(0),
                xq.stride(0),
                sf_i32.stride(0),
                NOPE_DIM=nope_dim,
                HALF_ROPE=half_rope,
                num_warps=4,
            )
        return
    if num_tokens > 0:
        _inv_rope_inplace_kernel[(num_tokens, num_heads)](
            o,
            positions,
            cos_sin_cache,
            o.stride(0),
            o.stride(1),
            cos_sin_cache.stride(0),
            NOPE_DIM=nope_dim,
            HALF_ROPE=half_rope,
            num_warps=1,
        )
        x = o.reshape(num_tokens, width)
        if not x.is_contiguous():
            x = x.contiguous()
        pdl.per_token_cast(
            x,
            "e4m3",
            32,
            round_sf=True,
            use_packed_ue8m0=True,
            out=(xq[:num_tokens], xsf[:num_tokens]),
        )


def _tilelang_wo_a_decode(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a: nn.Module,
    *,
    n_groups: int,
    nope_dim: int,
    rope_dim: int,
    o_lora_rank: int,
) -> torch.Tensor:
    """In-place inverse RoPE + TileLang grouped MXFP8 decode GEMM for HCA ``wo_a``."""
    from vllm.models.deepseek_v4_1.tilelang.gemm import (
        DECODE_TILE_ROWS,
        mxfp8_gemm_decode,
        scale_words,
    )

    num_tokens, num_heads, head_dim = o.shape
    width = num_heads * head_dim
    k = width // n_groups
    if num_tokens <= 64:
        block_M = next(h for h in DECODE_TILE_ROWS if num_tokens <= h)
        padded = block_M
        bN, bK, stg = 32, 128, (4 if block_M <= 32 else 3)
    else:
        block_M = 64
        padded = ((num_tokens + 63) // 64) * 64
        bN, bK, stg = 64, 256, 2
    key = (o_lora_rank, k, n_groups, block_M, bN, bK, stg)
    ker = _WO_A_DECODE_KERNELS.get(key)
    if ker is None:
        ker = mxfp8_gemm_decode(
            o_lora_rank,
            k,
            block_M=block_M,
            block_N=bN,
            block_K=bK,
            num_stages=stg,
            threads=128,
            padded_rows=True,
            groups=n_groups,
        )
        _WO_A_DECODE_KERNELS[key] = ker
    xq = torch.empty((padded, width), dtype=torch.float8_e4m3fn, device=o.device)
    xsf = torch.empty(
        (padded, 4 * scale_words(width)), dtype=torch.uint8, device=o.device
    )
    _run_inv_rope_mxfp8_cast(
        o, positions, cos_sin_cache, xq, xsf, nope_dim=nope_dim, rope_dim=rope_dim
    )
    out = torch.empty((num_tokens, n_groups * o_lora_rank), dtype=o.dtype, device=o.device)
    ker(
        xq,
        wo_a.tilelang_weight.view(n_groups * o_lora_rank, k),
        xsf.view(torch.uint32),
        wo_a.tilelang_weight_sf,
        out,
    )
    return out


def _tilelang_wo_a_prefill(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a: nn.Module,
    *,
    n_groups: int,
    nope_dim: int,
    rope_dim: int,
    o_lora_rank: int,
) -> torch.Tensor:
    """In-place inverse RoPE + TileLang grouped MXFP8 prefill GEMM for HCA ``wo_a``."""
    from vllm.models.deepseek_v4_1.tilelang.gemm import (
        fp8_prefill_config,
        mxfp8_gemm,
        scale_words,
    )

    num_tokens, num_heads, head_dim = o.shape
    width = num_heads * head_dim
    k = width // n_groups
    key = (o_lora_rank, k, n_groups)
    ker = _WO_A_PREFILL_KERNELS.get(key)
    if ker is None:
        ker = mxfp8_gemm(
            o_lora_rank,
            k,
            groups=n_groups,
            **fp8_prefill_config(o_lora_rank, k, groups=n_groups),
        )
        _WO_A_PREFILL_KERNELS[key] = ker
    xq = torch.empty((num_tokens, width), dtype=torch.float8_e4m3fn, device=o.device)
    xsf = torch.empty(
        (num_tokens, 4 * scale_words(width)), dtype=torch.uint8, device=o.device
    )
    _run_inv_rope_mxfp8_cast(
        o, positions, cos_sin_cache, xq, xsf, nope_dim=nope_dim, rope_dim=rope_dim
    )
    out = torch.empty((num_tokens, n_groups * o_lora_rank), dtype=o.dtype, device=o.device)
    ker(
        xq,
        wo_a.tilelang_weight.view(n_groups * o_lora_rank, k),
        xsf.view(torch.uint32),
        wo_a.tilelang_weight_sf,
        out,
    )
    return out


@triton.jit
def _gated_mxfp8_cast_kernel(
    z_ptr,
    g_ptr,
    out_q_ptr,
    out_sf_i32_ptr,
    z_stride_m,
    g_stride_m,
    out_q_stride_m,
    out_sf_i32_stride_m,
    APPLY_SIGMOID: tl.constexpr,
):
    """Fused ``(z * sigmoid(gate)) -> block-32 UE8M0 MXFP8`` decode cast (bit-exact)."""
    row = tl.program_id(0).to(tl.int64)
    p = tl.program_id(1)
    cols = p * 128 + tl.arange(0, 128)
    zv = tl.load(z_ptr + row * z_stride_m + cols).to(tl.float32)
    gv = tl.load(g_ptr + row * g_stride_m + cols).to(tl.float32)
    if APPLY_SIGMOID:
        sv = tl.sigmoid(gv).to(tl.bfloat16).to(tl.float32)
    else:
        sv = gv
    yv = (zv * sv).to(tl.bfloat16).to(tl.float32)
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


def _gated_mxfp8_cast(
    z: torch.Tensor, gate: torch.Tensor, *, apply_sigmoid: bool
):
    from vllm.models.deepseek_v4_1.tilelang.linear import empty_mxfp8

    z_2d = (
        z
        if z.ndim == 2 and z.is_contiguous()
        else z.reshape(-1, z.shape[-1]).contiguous()
    )
    g_2d = (
        gate
        if gate.ndim == 2 and gate.is_contiguous() and gate.shape == z_2d.shape
        else gate.reshape(z_2d.shape).contiguous()
    )
    m, k = z_2d.shape
    assert k % 128 == 0
    out = empty_mxfp8(z_2d)
    if m > 0:
        sf_i32 = out.scales.view(torch.int32)
        _gated_mxfp8_cast_kernel[(m, k // 128)](
            z_2d,
            g_2d,
            out.values,
            sf_i32,
            z_2d.stride(0),
            g_2d.stride(0),
            out.values.stride(0),
            sf_i32.stride(0),
            APPLY_SIGMOID=apply_sigmoid,
            num_warps=2,
        )
    return out


@triton.jit
def _c128_compress_blocks_kernel(
    kvs_ptr,
    ape_ptr,
    out_ptr,
    kvs_stride_row,
    COL_BLOCK: tl.constexpr,
    RCP_LN2: tl.constexpr,
):
    """Exact FP32 C128 block compressor matching ``SparseAttnCompressC128Block8Kernel``."""
    blk = tl.program_id(0).to(tl.int64)
    cg = tl.program_id(1)
    cols = cg * COL_BLOCK + tl.arange(0, COL_BLOCK)
    rows = tl.arange(0, 128)
    base_rows = blk * 128 + rows
    kv = tl.load(kvs_ptr + base_rows[:, None] * kvs_stride_row + cols[None, :])
    sc = tl.load(
        kvs_ptr + base_rows[:, None] * kvs_stride_row + 512 + cols[None, :]
    )
    ape = tl.load(ape_ptr + rows[:, None] * 512 + cols[None, :])
    sc = sc + ape
    m_s = tl.max(sc, axis=0)
    w = tl.math.exp2((sc - m_s[None, :]) * RCP_LN2)
    prod = tl.sum(kv * w, axis=0)
    denom = tl.sum(w, axis=0)
    tl.store(out_ptr + blk * 512 + cols, prod / denom)


def _sp_c128_can_run(attn: Any, sp: Any) -> bool:
    compressor = getattr(attn, "compressor", None)
    if (
        compressor is None
        or sp.world_size != 2
        or compressor.compress_ratio != 128
        or compressor.overlap
        or compressor.head_dim != 512
    ):
        return False
    T = sp.num_tokens
    L = sp.local_rows
    min_half = T - L
    if min_half < 256 or T < 512:
        return False
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return False
    swa_meta = attn_metadata.get(attn.swa_cache_layer.prefix)
    state_meta = attn_metadata.get(compressor.state_cache.prefix)
    k_meta = attn_metadata.get(compressor.k_cache_prefix)
    if (
        swa_meta is None
        or state_meta is None
        or k_meta is None
        or swa_meta.num_decodes != 0
        or swa_meta.num_prefills != 1
        or swa_meta.prefill_seq_lens_cpu is None
        or swa_meta.query_start_loc_cpu is None
    ):
        return False
    seq_len = int(swa_meta.prefill_seq_lens_cpu[0])
    q_len = int(swa_meta.query_start_loc_cpu[1] - swa_meta.query_start_loc_cpu[0])
    pos0 = seq_len - q_len
    if q_len != T or pos0 < 0 or pos0 % 128 != 0:
        return False
    k_cache_layer = compressor._static_forward_context[compressor.k_cache_prefix]
    kv_cache = k_cache_layer.kv_cache
    return kv_cache.ndim == 3 and kv_cache.dtype == torch.uint8


def _sp_c128_pack_local(
    compressor: Any, kv_score_local: torch.Tensor, sp: Any
) -> torch.Tensor:
    """Compress complete local 128-token blocks to 512B-eq FP32 and pack boundary rows."""
    T = sp.num_tokens
    L = sp.local_rows
    min_half = T - L
    n_blocks = T // 128
    b0 = L // 128
    b1_start = (L + 127) // 128
    n_b1 = max(0, n_blocks - b1_start)
    r0_strad = L - 128 * b0
    r1_strad = (128 - r0_strad) if r0_strad > 0 else 0
    r_tail = T - 128 * n_blocks

    w0 = b0 * 512 + r0_strad * 1024
    w1 = n_b1 * 512 + (r1_strad + r_tail) * 1024
    max_w = max(w0, w1, 16)
    e_w = ((max_w + min_half - 1) // min_half + 3) // 4 * 4

    extra = torch.empty((L, e_w), dtype=torch.float32, device=kv_score_local.device)
    flat = extra.view(-1)
    kvs_c = kv_score_local if kv_score_local.is_contiguous() else kv_score_local.contiguous()
    if sp.rank == 0:
        if b0 > 0:
            _c128_compress_blocks_kernel[(b0, 16)](
                kvs_c,
                compressor.ape,
                flat,
                kvs_c.stride(0),
                COL_BLOCK=32,
                RCP_LN2=1.4426950408889634,
                num_warps=4,
            )
        if r0_strad > 0:
            flat[b0 * 512 : w0].copy_(kvs_c[128 * b0 : L].reshape(-1))
    else:
        if n_b1 > 0:
            r1_blk_src = kvs_c[128 * b1_start - L : 128 * n_blocks - L]
            _c128_compress_blocks_kernel[(n_b1, 16)](
                r1_blk_src,
                compressor.ape,
                flat,
                r1_blk_src.stride(0),
                COL_BLOCK=32,
                RCP_LN2=1.4426950408889634,
                num_warps=4,
            )
        off = n_b1 * 512
        if r1_strad > 0:
            flat[off : off + r1_strad * 1024].copy_(kvs_c[:r1_strad].reshape(-1))
            off += r1_strad * 1024
        if r_tail > 0:
            flat[off : off + r_tail * 1024].copy_(
                kvs_c[128 * n_blocks - L : T - L].reshape(-1)
            )
    return extra


def _sp_c128_finish_and_store(
    compressor: Any,
    e_full: torch.Tensor,
    sp: Any,
    positions: torch.Tensor,
    rotary_emb: Any,
) -> None:
    """Reassemble compressed blocks + boundary block + tail state_cache."""
    from vllm.models.deepseek_v4.common.ops.save_partial_states import (
        _SAVE_PARTIAL_STATES_KERNEL,
    )
    from vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl import (
        _SPARSE_ATTN_NORM_ROPE_STORE_KERNEL,
    )

    T = sp.num_tokens
    L = sp.local_rows
    min_half = T - L
    n_blocks = T // 128
    b0 = L // 128
    b1_start = (L + 127) // 128
    n_b1 = max(0, n_blocks - b1_start)
    r0_strad = L - 128 * b0
    r1_strad = (128 - r0_strad) if r0_strad > 0 else 0
    r_tail = T - 128 * n_blocks

    r0_flat = e_full[:min_half].reshape(-1)
    r1_flat = e_full[L : L + min_half].reshape(-1)
    dev = e_full.device

    attn_metadata = get_forward_context().attn_metadata
    state_metadata = cast(CompressorMetadata, attn_metadata[compressor.state_cache.prefix])
    k_cache_metadata = cast(Any, attn_metadata[compressor.k_cache_prefix])
    k_cache_layer = compressor._static_forward_context[compressor.k_cache_prefix]
    kv_cache = k_cache_layer.kv_cache

    if n_blocks > 0:
        ckv = torch.empty((n_blocks, 512), dtype=torch.float32, device=dev)
        if b0 > 0:
            ckv[:b0].copy_(r0_flat[: b0 * 512].view(b0, 512))
        if r0_strad > 0:
            strad = torch.empty((128, 1024), dtype=torch.float32, device=dev)
            strad[:r0_strad].copy_(
                r0_flat[b0 * 512 : b0 * 512 + r0_strad * 1024].view(r0_strad, 1024)
            )
            strad[r0_strad:].copy_(
                r1_flat[n_b1 * 512 : n_b1 * 512 + r1_strad * 1024].view(
                    r1_strad, 1024
                )
            )
            _c128_compress_blocks_kernel[(1, 16)](
                strad,
                compressor.ape,
                ckv[b0 : b0 + 1],
                strad.stride(0),
                COL_BLOCK=32,
                RCP_LN2=1.4426950408889634,
                num_warps=4,
            )
        if n_b1 > 0:
            ckv[b1_start:].copy_(r1_flat[: n_b1 * 512].view(n_b1, 512))

        b_pos = positions[127 : 128 * n_blocks : 128].contiguous()
        b_kv_slot = k_cache_metadata.slot_mapping[
            127 : 128 * n_blocks : 128
        ].contiguous()
        _SPARSE_ATTN_NORM_ROPE_STORE_KERNEL(
            compressed_kv=ckv,
            positions=b_pos,
            slot_mapping=b_kv_slot,
            rms_norm_weight=compressor.norm.weight,
            rms_norm_eps=compressor.rms_norm_eps,
            cos_sin_cache=rotary_emb.cos_sin_cache,
            kv_cache=kv_cache,
            kv_slot_mapping=b_kv_slot,
            compress_ratio=compressor.compress_ratio,
            head_dim=compressor.head_dim,
            rope_head_dim=compressor.rope_head_dim,
        )

    if r_tail > 0:
        off_t = n_b1 * 512 + r1_strad * 1024
        tail_kvs = r1_flat[off_t : off_t + r_tail * 1024].view(r_tail, 1024)
        tail_kv, tail_sc = tail_kvs.split([512, 512], dim=-1)
        state_cache = compressor.state_cache.kv_cache
        _SAVE_PARTIAL_STATES_KERNEL(
            kv=tail_kv,
            score=tail_sc,
            ape=compressor.ape,
            positions=positions[128 * n_blocks : T],
            state_cache=state_cache,
            slot_mapping=state_metadata.slot_mapping[128 * n_blocks : T],
            block_size=state_metadata.block_size,
            state_width=state_cache.shape[-1] // 2,
            compress_ratio=compressor.compress_ratio,
            pdl_kwargs={"launch_pdl": False},
        )


def _get_hca_q_pad_scratch(
    num_tokens: int,
    padded_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return a ``[num_tokens, padded_heads, head_dim]`` buffer whose pad heads (>=16) are 0."""
    buf = torch.empty((num_tokens, padded_heads, head_dim), dtype=dtype, device=device)
    if padded_heads > 16:
        buf[:, 16:, :].zero_()
    return buf


@triton.jit
def _hca_inplace_qnorm_rope_kv_insert_kernel(
    q_pad_ptr,
    kv_ptr,
    k_cache_ptr,
    slot_mapping_ptr,
    positions_ptr,
    cos_sin_ptr,
    q_stride_tok,
    q_stride_head,
    kv_stride_tok,
    cs_stride_pos,
    kv_block_stride,
    eps,
    num_tokens_insert,
    CACHE_BLOCK_SIZE: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    KV_MXFP8: tl.constexpr,
):
    """In-place HCA Q per-head RMSNorm + GPT-J RoPE on [:, :16, :] + SWA KV cache insert.

    Eliminates 37x 131.3 MB q_raw allocation and 37x 131.3 MB zero-filling of
    padded heads [16:32], which remain permanently zero in ``_HCA_Q_PAD_SCRATCH``.
    """
    tok = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1)
    pos = tl.load(positions_ptr + tok).to(tl.int64)
    if grp < 2:
        h8 = grp * 8 + tl.arange(0, 8)[:, None]
        c512 = tl.arange(0, 512)[None, :]
        q_base = q_pad_ptr + tok * q_stride_tok + h8 * q_stride_head
        p256 = tl.arange(0, 256)
        is_rope = p256 >= 224
        r_idx = tl.maximum(p256 - 224, 0)
        cos_f = tl.load(
            cos_sin_ptr + pos * cs_stride_pos + r_idx, mask=is_rope, other=1.0
        ).to(tl.float32)[None, :]
        sin_f = tl.load(
            cos_sin_ptr + pos * cs_stride_pos + 32 + r_idx, mask=is_rope, other=0.0
        ).to(tl.float32)[None, :]
        if APPLY_Q_NORM:
            qv = tl.load(q_base + c512).to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(qv * qv, axis=1) * (1.0 / 512.0) + eps)[:, None]
            qn = qv * inv_rms
            qe, qo = tl.split(tl.reshape(qn, (8, 256, 2)))
            q_out = tl.reshape(
                tl.join(
                    tl.where(is_rope[None, :], qe * cos_f - qo * sin_f, qe),
                    tl.where(is_rope[None, :], qe * sin_f + qo * cos_f, qo),
                ),
                (8, 512),
            ).to(tl.bfloat16)
            tl.store(q_base + c512, q_out)
        else:
            half = tl.arange(0, 32)
            cos = tl.load(cos_sin_ptr + pos * cs_stride_pos + half).to(tl.float32)
            sin = tl.load(cos_sin_ptr + pos * cs_stride_pos + 32 + half).to(tl.float32)
            q_pair = tl.load(q_base + 448 + tl.arange(0, 64)[None, :]).to(tl.float32)
            qe, qo = tl.split(tl.reshape(q_pair, (8, 32, 2)))
            qr = tl.reshape(
                tl.join(
                    qe * cos[None, :] - qo * sin[None, :],
                    qe * sin[None, :] + qo * cos[None, :],
                ),
                (8, 64),
            ).to(tl.bfloat16)
            tl.store(q_base + 448 + tl.arange(0, 64)[None, :], qr)
    elif tok < num_tokens_insert:
        slot_id = tl.load(slot_mapping_ptr + tok).to(tl.int64)
        if slot_id >= 0:
            half = tl.arange(0, 32)
            cos = tl.load(cos_sin_ptr + pos * cs_stride_pos + half).to(tl.float32)
            sin = tl.load(cos_sin_ptr + pos * cs_stride_pos + 32 + half).to(tl.float32)
            block_idx = slot_id // CACHE_BLOCK_SIZE
            pos_in_blk = slot_id % CACHE_BLOCK_SIZE
            blk_base = k_cache_ptr + block_idx * kv_block_stride

            kv_rope_in = tl.load(
                kv_ptr + tok * kv_stride_tok + 448 + tl.arange(0, 64)
            ).to(tl.float32)
            ke, ko = tl.split(tl.reshape(kv_rope_in, (32, 2)))
            kv_rope_bf16 = tl.reshape(
                tl.join(ke * cos - ko * sin, ke * sin + ko * cos), (64,)
            ).to(tl.bfloat16)

            c512 = tl.arange(0, 512)
            kv_512 = (
                tl.load(kv_ptr + tok * kv_stride_tok + c512)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            if KV_MXFP8:
                kv_n16x32 = tl.reshape(kv_512, (16, 32))
                an = tl.maximum(tl.max(tl.abs(kv_n16x32), axis=1), 1e-4)
                en = tl.ceil(tl.log2(an * (1.0 / 448.0)))
                qn = tl.reshape(
                    tl.clamp(kv_n16x32 * tl.math.exp2(-en)[:, None], -448.0, 448.0),
                    (512,),
                ).to(tl.float8e4nv)
                tl.store(
                    (blk_base + pos_in_blk * 512).to(tl.pointer_type(tl.float8e4nv))
                    + c512,
                    qn,
                    mask=c512 < 448,
                )
                kv_r2x32 = tl.reshape(kv_rope_bf16.to(tl.float32), (2, 32))
                ar = tl.maximum(tl.max(tl.abs(kv_r2x32), axis=1), 1e-4)
                er = tl.ceil(tl.log2(ar * (1.0 / 448.0)))
                qr_kv = tl.reshape(
                    tl.clamp(kv_r2x32 * tl.math.exp2(-er)[:, None], -448.0, 448.0),
                    (64,),
                ).to(tl.float8e4nv)
                tl.store(
                    (blk_base + pos_in_blk * 512 + 448).to(
                        tl.pointer_type(tl.float8e4nv)
                    )
                    + tl.arange(0, 64),
                    qr_kv,
                )
                sc_base = blk_base + CACHE_BLOCK_SIZE * 512 + pos_in_blk * 16
                b16 = tl.arange(0, 16)
                tl.store(
                    sc_base + b16,
                    tl.clamp(en + 127.0, 0.0, 255.0).to(tl.uint8),
                    mask=b16 < 14,
                )
                tl.store(
                    sc_base + 14 + tl.arange(0, 2),
                    tl.clamp(er + 127.0, 0.0, 255.0).to(tl.uint8),
                )
            else:
                kv_8x64 = tl.reshape(kv_512, (8, 64))
                a8 = tl.maximum(tl.max(tl.abs(kv_8x64), axis=1), 1e-4)
                e8 = tl.ceil(tl.log2(a8 * (1.0 / 448.0)))
                q8 = tl.reshape(
                    tl.clamp(kv_8x64 * tl.math.exp2(-e8)[:, None], -448.0, 448.0),
                    (512,),
                ).to(tl.float8e4nv)
                tl.store(
                    (blk_base + pos_in_blk * 576).to(tl.pointer_type(tl.float8e4nv))
                    + c512,
                    q8,
                    mask=c512 < 448,
                )
                tl.store(
                    (blk_base + pos_in_blk * 576 + 448).to(
                        tl.pointer_type(tl.bfloat16)
                    )
                    + tl.arange(0, 64),
                    kv_rope_bf16,
                )
                b8 = tl.arange(0, 8)
                enc8 = tl.where(
                    b8 < 7, tl.clamp(e8 + 127.0, 0.0, 255.0).to(tl.uint8), 0
                )
                tl.store(blk_base + CACHE_BLOCK_SIZE * 576 + pos_in_blk * 8 + b8, enc8)


class Ernie5_5HCAAttentionMixin:
    """Adds the ERNIE 5 gate and VHA to an HCA attention class."""

    def __init__(self, vllm_config: VllmConfig, prefix: str, **kwargs) -> None:
        _check_attn_tp(vllm_config.model_config.hf_config)
        super().__init__(vllm_config, prefix, **kwargs)  # type: ignore[call-arg]
        # wo_a stays FP8 only for 128x128 block-FP8 checkpoints.
        if not keeps_fp8_wo_a(vllm_config.quant_config):
            self.wo_a = ColumnParallelLinear(
                self.wo_a.input_size,
                self.wo_a.output_size,
                bias=False,
                quant_config=None,
                return_bias=False,
                prefix=f"{prefix}.wo_a",
            )
            self.wo_a.is_bmm = True
            self.wo_a.bmm_batch_size = self.n_local_groups
        # Split by group like wo_a.
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_groups * self.o_lora_rank,
            bias=False,
            quant_config=vllm_config.quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self.vha = VHAPostMix(self.n_heads)
        # One kernel for VHA + inverse RoPE + FP8 quant (TP=1, FP8 wo_a, SM100).
        # Its tl.dot over heads needs a power-of-two head count >= 16.
        num_heads = self.n_local_heads
        self._fuse_vha_quant = (
            not _is_sm12()
            and self.vha.tp_size == 1
            and self.wo_a.weight.dtype == torch.float8_e4m3fn
            and self._tma_aligned_scales
            and self._einsum_recipe[2] == 128
            and self.head_dim == 512
            and self.nope_head_dim + self.rope_head_dim == self.head_dim
            and self.nope_head_dim % 2 == 0
            and num_heads >= 16
            and num_heads & (num_heads - 1) == 0
            and num_heads % self.n_local_groups == 0
        )
        self._fused_wo_b = GatedDeepGemmLinear.wrap(self.wo_b)
        if getattr(self, "compressor", None) is not None:
            self.compressor.__class__ = Ernie5_5Compressor
        # HCA has no indexer, so the gate runs on aux stream 1 during attention.
        self.gate_events = [torch.cuda.Event(), torch.cuda.Event()]

    def _gate(self, qr: torch.Tensor) -> torch.Tensor:
        # The fused wo_b input quant applies the sigmoid itself.
        if self._fused_wo_b is not None:
            return self.o_gate(qr)
        return torch.sigmoid(self.o_gate(qr))

    def _gated_wo_b(self, gate: torch.Tensor):
        from .sp_prefill import current_sp

        sp = current_sp()
        if sp is not None:
            if self._fused_wo_b is not None:
                return lambda z: sp.reduce_scatter(
                    self._fused_wo_b.apply_partial(z, gate)
                )

            def _sp_wo_b(z: torch.Tensor) -> torch.Tensor:
                partial = self.wo_b.quant_method.apply(self.wo_b, z * gate, None)
                return sp.reduce_scatter(partial)

            return _sp_wo_b
        l2pf_ffn = getattr(self, "_l2pf_ffn", None)
        if (
            gate.shape[0] > 0
            and (gate.shape[0] <= 128 or _INVARIANT_PREFILL_DENSE or _STRICT_PREFILL_INVARIANCE)
            and gate.dtype == torch.bfloat16
            and gate.shape[-1] % 128 == 0
            and getattr(self.wo_b, "tilelang_groups", 0) == 1
        ):
            from vllm.models.deepseek_v4_1.tilelang.linear import provide_mxfp8

            apply_sig = self._fused_wo_b is not None
            if l2pf_ffn is not None and gate.shape[0] <= 128 and self.wo_b.reduce_results:
                from vllm.models.deepseek_v4_1 import l2_prefetch

                def _mxfp8_l2pf_wo_b(z: torch.Tensor) -> torch.Tensor:
                    if z.ndim == 3:
                        z = z.transpose(0, 1).reshape(-1, gate.shape[-1]).contiguous()
                    mxfp8_z = _gated_mxfp8_cast(z, gate, apply_sigmoid=apply_sig)
                    with provide_mxfp8(mxfp8_z):
                        partial = self.wo_b.quant_method.apply(
                            self.wo_b, mxfp8_z.rows, None
                        )
                    l2_prefetch.issue(l2pf_ffn, mxfp8_z.rows.shape[0])
                    return tensor_model_parallel_all_reduce(partial)

                return _mxfp8_l2pf_wo_b

            def _mxfp8_wo_b(z: torch.Tensor) -> torch.Tensor:
                if z.ndim == 3:
                    if self._fused_wo_b is not None and not _STRICT_PREFILL_INVARIANCE:
                        return self._fused_wo_b(z, gate)
                    z = z.transpose(0, 1).reshape(-1, gate.shape[-1]).contiguous()
                mxfp8_z = _gated_mxfp8_cast(z, gate, apply_sigmoid=apply_sig)
                with provide_mxfp8(mxfp8_z):
                    return self.wo_b(mxfp8_z.rows)

            return _mxfp8_wo_b
        if self._fused_wo_b is not None and gate.shape[0] > 128:
            return lambda z: self._fused_wo_b(z, gate)
        g = torch.sigmoid(gate) if self._fused_wo_b is not None else gate
        if l2pf_ffn is not None and g.shape[0] <= 128 and self.wo_b.reduce_results:
            from vllm.models.deepseek_v4_1 import l2_prefetch

            def _l2pf_wo_b(z: torch.Tensor) -> torch.Tensor:
                partial = self.wo_b.quant_method.apply(self.wo_b, z * g, None)
                l2_prefetch.issue(l2pf_ffn, z.shape[0])
                return tensor_model_parallel_all_reduce(partial)

            return _l2pf_wo_b
        return lambda z: self.wo_b(z * g)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from .sp_prefill import (
            apply_fp8_linear_into,
            can_use_prequant_fp8,
            current_sp,
            fused_q_fp8_kv_rmsnorm_deepgemm,
            get_sp_async_roce,
            prequant_fp8_context,
        )

        sp = current_sp()
        orig_dtype = hidden_states.dtype
        dbo_hca_done = False
        deferred_gate_fn = None
        if (
            sp is not None
            and self.indexer is None
            and can_use_prequant_fp8(self.fused_wqa_wkv)
        ):
            c128_can = self.compressor is not None and _sp_c128_can_run(self, sp)
            dbo_eligible = (
                orig_dtype == torch.bfloat16
                and can_use_prequant_fp8(self.wq_b)
                and can_use_prequant_fp8(self.o_gate)
            )
            overlap_kvs = dbo_eligible and c128_can and (get_sp_async_roce() is not None)
            if overlap_kvs:
                kv_score_local = None
                extra_to_send = None
                dbo = sp.start_gather_fp8_dbo(hidden_states, extra=None)
            else:
                # HCA has no indexer: run lightweight compressor kv_score on local
                # rows, and pack [q_local | s_local | compressed/tail kv_score] into
                # ONE RoCE all_gather (14x smaller extra payload + zero re-quant).
                kv_score_local = (
                    torch.mm(
                        hidden_states,
                        self.compressor.fused_wkv_wgate.weight.T,
                        out_dtype=torch.float32,
                    )
                    if self.compressor is not None
                    else None
                )
                c128_fast = c128_can and kv_score_local is not None
                extra_to_send = (
                    _sp_c128_pack_local(self.compressor, kv_score_local, sp)
                    if c128_fast and kv_score_local is not None
                    else kv_score_local
                )
                dbo = (
                    sp.start_gather_fp8_dbo(hidden_states, extra=extra_to_send)
                    if dbo_eligible
                    else None
                )
            c128_fast = c128_can
            if dbo is not None:
                gh, q_mine, s_mine, my_sl, peer_sl = dbo
                num_tokens = sp.num_tokens
                dev = hidden_states.device
                c128_local = None
                if overlap_kvs:
                    assert self.compressor is not None
                    kv_score_local = torch.mm(
                        hidden_states,
                        self.compressor.fused_wkv_wgate.weight.T,
                        out_dtype=torch.float32,
                    )
                    c128_local = _sp_c128_pack_local(self.compressor, kv_score_local, sp)
                o_padded = torch.empty(
                    (num_tokens, self.padded_heads, self.head_dim),
                    dtype=orig_dtype,
                    device=dev,
                )
                kv = torch.empty(
                    (num_tokens, self.head_dim),
                    dtype=orig_dtype,
                    device=dev,
                )
                use_inplace_q_pad = (
                    orig_dtype == torch.bfloat16
                    and self.n_local_heads == 16
                    and self.padded_heads in (16, 32)
                    and self.head_dim == 512
                    and self.nope_head_dim == 448
                    and self.swa_cache_layer.kv_cache.dtype == torch.uint8
                )
                if use_inplace_q_pad:
                    q_pad_buf = _get_hca_q_pad_scratch(
                        num_tokens, self.padded_heads, self.head_dim, orig_dtype, dev
                    )
                    q_raw = None
                    q_mine_out = q_pad_buf[my_sl, :16, :].view(q_mine.shape[0], -1)
                else:
                    q_pad_buf = None
                    q_raw = torch.empty(
                        (num_tokens, self.wq_b.weight.shape[0]),
                        dtype=orig_dtype,
                        device=dev,
                    )
                    q_mine_out = q_raw[my_sl]
                gate_out = torch.empty(
                    (num_tokens, self.o_gate.weight.shape[0]),
                    dtype=orig_dtype,
                    device=dev,
                )
                # Overlap Own-Half fused_wqa_wkv + fused_q_fp8_kv_rmsnorm + wq_b + o_gate
                # with 0-SM RDMA gather_fp8 wire transfer!
                with prequant_fp8_context(q_mine, s_mine):
                    qr_kv_mine, _ = self.fused_wqa_wkv(q_mine)
                qr_in_m, kv_in_m = qr_kv_mine.split(
                    [self.q_lora_rank, self.head_dim], dim=-1
                )
                qr_q_mine, qr_s_mine = fused_q_fp8_kv_rmsnorm_deepgemm(
                    qr_in_m,
                    kv_in_m,
                    kv[my_sl],
                    self.q_norm.weight.data,
                    self.kv_norm.weight.data,
                    self.eps,
                )
                apply_fp8_linear_into(
                    self.wq_b, qr_q_mine, q_mine_out, scale=qr_s_mine
                )
                apply_fp8_linear_into(
                    self.o_gate, qr_q_mine, gate_out[my_sl], scale=qr_s_mine
                )

                res = sp.finish_gather_fp8_dbo(gh)
                q_peer, s_peer = res[0], res[1]
                c128_h = None
                e_full_f16 = None
                if c128_local is not None:
                    e_full_f16 = torch.empty(
                        (num_tokens, c128_local.shape[1] * 2),
                        dtype=torch.float16,
                        device=dev,
                    )
                    c128_h = sp.start_gather_f16_into(
                        c128_local.view(torch.float16), e_full_f16
                    )
                    e_full = None
                else:
                    e_full = res[2] if self.compressor is not None else None
                with prequant_fp8_context(q_peer, s_peer):
                    qr_kv_peer, _ = self.fused_wqa_wkv(q_peer)
                qr_in_p, kv_in_p = qr_kv_peer.split(
                    [self.q_lora_rank, self.head_dim], dim=-1
                )
                qr_q_peer, qr_s_peer = fused_q_fp8_kv_rmsnorm_deepgemm(
                    qr_in_p,
                    kv_in_p,
                    kv[peer_sl],
                    self.q_norm.weight.data,
                    self.kv_norm.weight.data,
                    self.eps,
                )
                q_peer_out = (
                    q_pad_buf[peer_sl, :16, :].view(q_peer.shape[0], -1)
                    if q_pad_buf is not None
                    else q_raw[peer_sl]  # type: ignore[index]
                )
                apply_fp8_linear_into(
                    self.wq_b, qr_q_peer, q_peer_out, scale=qr_s_peer
                )
                if c128_local is not None:
                    if c128_h is not None:
                        sp.finish_gather_f16_into(c128_h)
                        assert e_full_f16 is not None
                        e_full = e_full_f16.view(torch.float32)
                    else:
                        e_full = sp.gather(c128_local)

                def _qnorm_rope_kv_insert_fn(attn_metadata_arg: Any) -> torch.Tensor:
                    if q_pad_buf is not None and isinstance(attn_metadata_arg, dict):
                        swa_meta = attn_metadata_arg.get(self.swa_cache_layer.prefix)
                        swa_kc = self.swa_cache_layer.kv_cache
                        rec_b = swa_kc.shape[-1] if swa_kc.ndim >= 3 else 0
                        if (
                            swa_meta is not None
                            and swa_kc.dtype == torch.uint8
                            and swa_kc.ndim in (3, 4)
                            and swa_kc.stride(-1) == 1
                            and swa_meta.block_size in (64, 128, 256)
                            and swa_kc.shape[1] == swa_meta.block_size
                            and (swa_kc.ndim == 3 or swa_kc.shape[2] == 1)
                        ):
                            swa_kc_2d = swa_kc.view(swa_kc.shape[0], -1)
                            if (
                                rec_b == 528
                                or swa_kc_2d.shape[1] >= swa_meta.block_size * 584
                            ):
                                kv_mxfp8 = rec_b == 528
                                _hca_inplace_qnorm_rope_kv_insert_kernel[
                                    (num_tokens, 3)
                                ](
                                    q_pad_buf,
                                    kv,
                                    swa_kc_2d,
                                    swa_meta.slot_mapping,
                                    positions,
                                    self.rotary_emb.cos_sin_cache,
                                    q_pad_buf.stride(0),
                                    q_pad_buf.stride(1),
                                    kv.stride(0),
                                    self.rotary_emb.cos_sin_cache.stride(0),
                                    swa_kc_2d.stride(0),
                                    self.eps,
                                    swa_meta.slot_mapping.shape[0],
                                    CACHE_BLOCK_SIZE=swa_meta.block_size,
                                    APPLY_Q_NORM=True,
                                    KV_MXFP8=kv_mxfp8,
                                    num_warps=8,
                                )
                                return q_pad_buf
                    q_src = (
                        q_pad_buf[:, : self.n_local_heads, :].contiguous()
                        if q_pad_buf is not None
                        else q_raw.view(-1, self.n_local_heads, self.head_dim)  # type: ignore[union-attr]
                    )
                    return self._fused_qnorm_rope_kv_insert(
                        q_src, kv, positions, attn_metadata_arg
                    )

                ch = get_sp_async_roce()
                L = sp.local_rows
                s0 = L
                s1 = num_tokens - L
                a2_eligible = (
                    not self._fuse_vha_quant
                    and ch is not None
                    and ch.inflight_seq is None
                    and sp.world_size == 2
                    and s0 >= 256
                    and s1 >= 256
                    and self.wo_a.weight.dtype == torch.float8_e4m3fn
                    and self._fused_wo_b is not None
                    and self.o_lora_rank % 512 == 0
                    and self._tma_aligned_scales
                    and self._einsum_recipe[2] == 128
                    and self.head_dim == 512
                    and self.nope_head_dim + self.rope_head_dim == self.head_dim
                    and self.nope_head_dim % 2 == 0
                    and self.n_local_heads >= 16
                    and self.n_local_heads & (self.n_local_heads - 1) == 0
                    and self.n_local_heads % self.n_local_groups == 0
                    and self.vha.tp_size == 2
                    and hasattr(self, "prepare_prefill_mqa_slices")
                )
                rank_vha = self.vha.U.shape[1]
                if (
                    a2_eligible
                    and s0 * rank_vha * 528 <= ch.slot_bytes  # type: ignore[union-attr]
                    and s1 * rank_vha * 528 <= ch.slot_bytes  # type: ignore[union-attr]
                ):
                    from vllm.utils.deep_gemm import fp8_gemm_nt

                    assert ch is not None
                    attn_metadata = get_forward_context().attn_metadata
                    aux_s = (
                        self.aux_stream_list[0]
                        if self.aux_stream_list is not None
                        else None
                    )
                    swa_meta_tl = (
                        attn_metadata.get(self.swa_cache_layer.prefix)
                        if isinstance(attn_metadata, dict)
                        else None
                    )
                    flashmla_meta_tl = (
                        attn_metadata.get(self.prefix)
                        if isinstance(attn_metadata, dict)
                        else None
                    )
                    swa_kc_tl = self.swa_cache_layer.kv_cache
                    comp_kc_raw = getattr(self, "kv_cache", None)
                    comp_kc_tl = (
                        comp_kc_raw.view(torch.uint8)
                        if comp_kc_raw is not None
                        and comp_kc_raw.dtype == torch.float8_e4m3fn
                        else comp_kc_raw
                    )
                    swa_blk_sz_tl = (
                        int(swa_meta_tl.block_size) if swa_meta_tl is not None else 0
                    )
                    comp_blk_sz_tl = (
                        int(flashmla_meta_tl.block_size) // 128
                        if (
                            flashmla_meta_tl is not None
                            and flashmla_meta_tl.block_size % 128 == 0
                        )
                        else 0
                    )
                    swa_kc_2d_tl = (
                        swa_kc_tl.reshape(swa_kc_tl.shape[0], -1)
                        if (
                            swa_kc_tl.dtype == torch.uint8
                            and swa_kc_tl.ndim in (3, 4)
                            and swa_kc_tl.stride(-1) == 1
                        )
                        else None
                    )
                    comp_kc_2d_tl = (
                        comp_kc_tl.reshape(comp_kc_tl.shape[0], -1)
                        if (
                            comp_kc_tl is not None
                            and comp_kc_tl.dtype == torch.uint8
                            and comp_kc_tl.ndim in (3, 4)
                            and comp_kc_tl.stride(-1) == 1
                        )
                        else None
                    )
                    tl_hca_ready = (
                        not getattr(self, "kv_mxfp8", False)
                        and q_raw is not None
                        and orig_dtype == torch.bfloat16
                        and self.n_local_heads == 32
                        and self.padded_heads == 32
                        and rank_vha == 16
                        and self.head_dim == 512
                        and self.nope_head_dim == 448
                        and self.rope_head_dim == 64
                        and self.compress_ratio == 128
                        and self.attn_sink is not None
                        and self.compressor is not None
                        and swa_meta_tl is not None
                        and swa_meta_tl.num_decodes == 0
                        and swa_meta_tl.num_prefills >= 1
                        and swa_meta_tl.num_prefill_tokens == num_tokens
                        and swa_meta_tl.prefill_swa_indices is not None
                        and swa_meta_tl.prefill_swa_lens is not None
                        and swa_meta_tl.slot_mapping is not None
                        and swa_meta_tl.slot_mapping.shape[0] >= num_tokens
                        and swa_meta_tl.token_to_req_indices is not None
                        and swa_meta_tl.is_valid_token is not None
                        and swa_blk_sz_tl > 0
                        and swa_kc_2d_tl is not None
                        and swa_kc_2d_tl.stride(1) == 1
                        and swa_kc_tl.shape[1] == swa_blk_sz_tl
                        and (swa_kc_tl.ndim == 3 or swa_kc_tl.shape[2] == 1)
                        and swa_kc_2d_tl.shape[1] >= swa_blk_sz_tl * 584
                        and flashmla_meta_tl is not None
                        and flashmla_meta_tl.c128a_prefill_topk_indices is not None
                        and comp_blk_sz_tl > 0
                        and comp_kc_2d_tl is not None
                        and comp_kc_2d_tl.stride(1) == 1
                        and comp_kc_tl.shape[1] == comp_blk_sz_tl
                        and (comp_kc_tl.ndim == 3 or comp_kc_tl.shape[2] == 1)
                        and comp_kc_2d_tl.shape[1] >= comp_blk_sz_tl * 584
                    )

                    num_heads = self.n_local_heads
                    heads_per_group = num_heads // self.n_local_groups
                    width = heads_per_group * self.head_dim
                    fp8_max = torch.finfo(torch.float8_e4m3fn).max
                    w_scale = (
                        self.wo_a.weight_scale
                        if hasattr(self.wo_a, "weight_scale")
                        else self.wo_a.weight_scale_inv
                    )
                    w_woa = self.wo_a.weight
                    tpc = 2
                    o_0 = o_padded[:s0, :num_heads, :]
                    o_1 = o_padded[s0:num_tokens, :num_heads, :]
                    mqa_ready = False

                    if tl_hca_ready:
                        from .hca_sm120 import (
                            build_hca_bf16_plan,
                            expand_hca_layer_kv_bf16,
                            hca_fused_qnorm_vha_send,
                            hca_fused_qnorm_vha_send_bf16,
                            hca_kv_only_insert,
                        )

                        assert swa_meta_tl is not None
                        assert flashmla_meta_tl is not None
                        assert swa_kc_2d_tl is not None
                        assert comp_kc_2d_tl is not None
                        assert q_raw is not None
                        assert self.attn_sink is not None
                        swa_kc_2d = swa_kc_2d_tl
                        comp_kc_2d = comp_kc_2d_tl
                        swa_blk_sz = swa_blk_sz_tl
                        comp_blk_sz = comp_blk_sz_tl
                        maybe_execute_in_parallel(
                            lambda: hca_kv_only_insert(
                                kv,
                                swa_kc_2d,
                                swa_meta_tl.slot_mapping[:num_tokens],
                                positions,
                                self.rotary_emb.cos_sin_cache,
                                swa_blk_sz,
                                kv_mxfp8=False,
                            ),
                            (
                                lambda: _sp_c128_finish_and_store(
                                    self.compressor,
                                    e_full,  # type: ignore[arg-type]
                                    sp,
                                    positions,
                                    self.rotary_emb,
                                )
                            )
                            if c128_fast
                            else (
                                lambda: self.compressor(
                                    e_full, positions, self.rotary_emb
                                )
                            ),
                            self.ln_events[0],
                            self.ln_events[1],
                            aux_s,
                        )
                        q_3d_raw = q_raw.view(num_tokens, num_heads, self.head_dim)
                        use_hca_bf16 = (
                            os.environ.get("SPARK_ERNIE_HCA_BF16", "1") != "0"
                            and swa_meta_tl.prefill_left_visible is None
                            and swa_meta_tl.prefill_seq_lens_cpu is not None
                            and swa_meta_tl.prefill_query_lens_cpu is not None
                            and swa_meta_tl.seq_lens is not None
                            and swa_meta_tl.query_start_loc is not None
                        )
                        if use_hca_bf16:
                            (
                                swa_slots_1d,
                                swa_start_1d,
                                swa_lens_1d,
                                comp_slots_1d,
                                comp_start_1d,
                                comp_lens_1d,
                            ) = build_hca_bf16_plan(
                                swa_meta_tl,
                                flashmla_meta_tl,
                                positions,
                                swa_blk_sz,
                                comp_blk_sz,
                                num_tokens,
                            )
                            swa_bf16, comp_bf16 = expand_hca_layer_kv_bf16(
                                swa_kc_2d,
                                swa_slots_1d,
                                swa_blk_sz,
                                comp_kc_2d,
                                comp_slots_1d,
                                comp_blk_sz,
                            )
                            # 1+2) Fused QNorm/RoPE + contiguous BF16 HCA[0:s0] + VHA U^T -> send_slot (seq0)
                            vha_bytes0 = s0 * rank_vha * 528
                            seq0, send_a0, recv_a0 = ch.begin_op(vha_bytes0)
                            hca_fused_qnorm_vha_send_bf16(
                                q_3d_raw[:s0],
                                positions[:s0],
                                self.rotary_emb.cos_sin_cache,
                                swa_bf16,
                                swa_start_1d[:s0],
                                swa_lens_1d[:s0],
                                comp_bf16,
                                comp_start_1d[:s0],
                                comp_lens_1d[:s0],
                                self.attn_sink,
                                self.vha._u_t_bf16,
                                o_0,
                                send_a0,
                                float(self.scale),
                                float(self.eps),
                            )
                            ch.ring_doorbell(seq0, vha_bytes0)

                            # 3) Overlap contiguous BF16 HCA[s0:T] + Peer o_gate behind seq0 wire!
                            vha_bytes1 = s1 * rank_vha * 528
                            next_send_a1 = ch.send_slot_addr(seq0 + 1)
                            hca_fused_qnorm_vha_send_bf16(
                                q_3d_raw[s0:num_tokens],
                                positions[s0:num_tokens],
                                self.rotary_emb.cos_sin_cache,
                                swa_bf16,
                                swa_start_1d[s0:num_tokens],
                                swa_lens_1d[s0:num_tokens],
                                comp_bf16,
                                comp_start_1d[s0:num_tokens],
                                comp_lens_1d[s0:num_tokens],
                                self.attn_sink,
                                self.vha._u_t_bf16,
                                o_1,
                                next_send_a1,
                                float(self.scale),
                                float(self.eps),
                            )
                            apply_fp8_linear_into(
                                self.o_gate, qr_q_peer, gate_out[peer_sl], scale=qr_s_peer
                            )
                        else:
                            from vllm.models.deepseek_v4.common.ops import (
                                compute_global_topk_indices_and_lens,
                            )

                            extra_idx, extra_lens = compute_global_topk_indices_and_lens(
                                flashmla_meta_tl.c128a_prefill_topk_indices,
                                swa_meta_tl.token_to_req_indices[:num_tokens],
                                flashmla_meta_tl.block_table,
                                comp_blk_sz,
                                swa_meta_tl.is_valid_token[:num_tokens],
                            )
                            swa_idx_2d = swa_meta_tl.prefill_swa_indices[:num_tokens].view(
                                num_tokens, -1
                            )
                            if not swa_idx_2d.is_contiguous():
                                swa_idx_2d = swa_idx_2d.contiguous()
                            swa_lens_1d = swa_meta_tl.prefill_swa_lens[:num_tokens]
                            comp_idx_2d = extra_idx[:num_tokens].view(num_tokens, -1)
                            if not comp_idx_2d.is_contiguous():
                                comp_idx_2d = comp_idx_2d.contiguous()
                            comp_lens_1d = extra_lens[:num_tokens]

                            # 1+2) Fused QNorm/RoPE + HCA[0:s0] + VHA U^T -> send_slot (seq0)
                            vha_bytes0 = s0 * rank_vha * 528
                            seq0, send_a0, recv_a0 = ch.begin_op(vha_bytes0)
                            hca_fused_qnorm_vha_send(
                                q_3d_raw[:s0],
                                positions[:s0],
                                self.rotary_emb.cos_sin_cache,
                                swa_kc_2d,
                                swa_idx_2d[:s0],
                                swa_lens_1d[:s0],
                                comp_kc_2d,
                                comp_idx_2d[:s0],
                                comp_lens_1d[:s0],
                                self.attn_sink,
                                self.vha._u_t_bf16,
                                o_0,
                                send_a0,
                                swa_blk_sz,
                                comp_blk_sz,
                                float(self.scale),
                                float(self.eps),
                            )
                            ch.ring_doorbell(seq0, vha_bytes0)

                            # 3) Overlap Fused QNorm/RoPE + HCA[s0:T] + VHA U^T + Peer o_gate behind seq0 wire!
                            vha_bytes1 = s1 * rank_vha * 528
                            next_send_a1 = ch.send_slot_addr(seq0 + 1)
                            hca_fused_qnorm_vha_send(
                                q_3d_raw[s0:num_tokens],
                                positions[s0:num_tokens],
                                self.rotary_emb.cos_sin_cache,
                                swa_kc_2d,
                                swa_idx_2d[s0:num_tokens],
                                swa_lens_1d[s0:num_tokens],
                                comp_kc_2d,
                                comp_idx_2d[s0:num_tokens],
                                comp_lens_1d[s0:num_tokens],
                                self.attn_sink,
                                self.vha._u_t_bf16,
                                o_1,
                                next_send_a1,
                                swa_blk_sz,
                                comp_blk_sz,
                                float(self.scale),
                                float(self.eps),
                            )
                            apply_fp8_linear_into(
                                self.o_gate, qr_q_peer, gate_out[peer_sl], scale=qr_s_peer
                            )

                        # 4) Wait seq0 (0-copy view via .cv) and ring seq1 immediately
                        rq0_arg, rsc0_arg = _vha_wait_and_stage_recv(
                            ch,
                            seq0,
                            recv_a0,
                            vha_bytes0,
                            s0,
                            rank_vha,
                            dev,
                            scratch_idx=0,
                        )
                        seq1, send_a1, recv_a1 = ch.begin_op(vha_bytes1)
                        assert send_a1 == next_send_a1
                        ch.ring_doorbell(seq1, vha_bytes1)
                        mqa_ready = True
                    else:
                        if self.compressor is not None:
                            q_3d, _ = maybe_execute_in_parallel(
                                lambda: _qnorm_rope_kv_insert_fn(attn_metadata),
                                (
                                    lambda: _sp_c128_finish_and_store(
                                        self.compressor,
                                        e_full,  # type: ignore[arg-type]
                                        sp,
                                        positions,
                                        self.rotary_emb,
                                    )
                                )
                                if c128_fast
                                else (
                                    lambda: self.compressor(
                                        e_full, positions, self.rotary_emb
                                    )
                                ),
                                self.ln_events[0],
                                self.ln_events[1],
                                aux_s,
                            )
                        else:
                            q_3d = _qnorm_rope_kv_insert_fn(attn_metadata)
                        mqa_state = self.prepare_prefill_mqa_slices(q_3d, o_padded)  # type: ignore[attr-defined]
                        if mqa_state is not None:
                            # 1) MQA[0:s0]
                            self.run_prefill_mqa_slice(mqa_state, 0, s0, o_padded)  # type: ignore[attr-defined]

                            # 2) Start VHA[0:s0] 0-SM RDMA (seq0) directly into send_slot (noz)
                            seq0, recv_a0, vha_bytes0 = _vha_ut_only_send_slot(
                                ch,
                                o_0,
                                self.vha._u_t_bf16,
                                s0,
                                num_heads,
                                rank_vha,
                                fp8_max,
                                tpc,
                            )

                            # 3) Overlap MQA[s0:T] + Peer o_gate behind VHA[0:s0] wire!
                            self.run_prefill_mqa_slice(mqa_state, s0, num_tokens, o_padded)  # type: ignore[attr-defined]
                            apply_fp8_linear_into(
                                self.o_gate, qr_q_peer, gate_out[peer_sl], scale=qr_s_peer
                            )

                            # 4) Wait seq0 and stage recv_a0 into cached GPU scratch
                            rq0_arg, rsc0_arg = _vha_wait_and_stage_recv(
                                ch,
                                seq0,
                                recv_a0,
                                vha_bytes0,
                                s0,
                                rank_vha,
                                dev,
                                scratch_idx=0,
                            )

                            # 5) Immediately start VHA[s0:T] 0-SM RDMA (seq1) directly into send_slot
                            seq1, recv_a1, vha_bytes1 = _vha_ut_only_send_slot(
                                ch,
                                o_1,
                                self.vha._u_t_bf16,
                                s1,
                                num_heads,
                                rank_vha,
                                fp8_max,
                                tpc,
                            )
                            mqa_ready = True

                    if mqa_ready:

                        # 6) Overlap VHA_inv_rope[0:s0] + FULL wo_a[0:s0] behind seq1 symmetrically!
                        aligned0 = get_tma_aligned_size(s0, torch.int32.itemsize)
                        o_in0 = torch.empty(
                            (self.n_local_groups, s0, width),
                            dtype=torch.float8_e4m3fn,
                            device=dev,
                        )
                        o_sc0 = torch.empty(
                            (self.n_local_groups, heads_per_group, aligned0),
                            dtype=torch.int32,
                            device=dev,
                        )
                        _vha_tp2_fp8_inv_rope_quant_noz_kernel[(triton.cdiv(aligned0, tpc),)](
                            o_0,
                            self.vha._u_t_bf16,
                            self.vha._v_bf16,
                            rq0_arg,
                            rsc0_arg,
                            positions[:s0],
                            self.rotary_emb.cos_sin_cache,
                            o_in0,
                            o_sc0,
                            s0,
                            aligned0,
                            o_0.stride(0),
                            o_0.stride(1),
                            self.rotary_emb.cos_sin_cache.stride(0),
                            o_in0.stride(0),
                            o_sc0.stride(0),
                            o_sc0.stride(1),
                            NUM_HEADS=num_heads,
                            RANK=rank_vha,
                            HEADS_PER_GROUP=heads_per_group,
                            HEAD_DIM=self.head_dim,
                            NOPE_DIM=self.nope_head_dim,
                            HALF_ROPE=self.rope_head_dim // 2,
                            FP8_MAX=fp8_max,
                            TOKENS_PER_CTA=tpc,
                            num_warps=4,
                        )
                        z_g0 = torch.empty(
                            (self.n_local_groups, s0, self.o_lora_rank),
                            dtype=orig_dtype,
                            device=dev,
                        )
                        if sp.rank != 0:
                            for g in range(self.n_local_groups):
                                fp8_gemm_nt(
                                    (o_in0[g], o_sc0[g].transpose(0, 1)[:s0]),
                                    (w_woa[g], w_scale[g]),
                                    z_g0[g],
                                    recipe=self._einsum_recipe,
                                )
                            q_wob0, s_wob0 = sigmoid_mul_quant_fp8(z_g0, gate_out[:s0])

                        # 7) Wait seq1 and stage recv_a1 into cached GPU scratch
                        rq1_arg, rsc1_arg = _vha_wait_and_stage_recv(
                            ch,
                            seq1,
                            recv_a1,
                            vha_bytes1,
                            s1,
                            rank_vha,
                            dev,
                            scratch_idx=1,
                        )
                        aligned1 = get_tma_aligned_size(s1, torch.int32.itemsize)
                        o_in1 = torch.empty(
                            (self.n_local_groups, s1, width),
                            dtype=torch.float8_e4m3fn,
                            device=dev,
                        )
                        o_sc1 = torch.empty(
                            (self.n_local_groups, heads_per_group, aligned1),
                            dtype=torch.int32,
                            device=dev,
                        )
                        _vha_tp2_fp8_inv_rope_quant_noz_kernel[(triton.cdiv(aligned1, tpc),)](
                            o_1,
                            self.vha._u_t_bf16,
                            self.vha._v_bf16,
                            rq1_arg,
                            rsc1_arg,
                            positions[s0:num_tokens],
                            self.rotary_emb.cos_sin_cache,
                            o_in1,
                            o_sc1,
                            s1,
                            aligned1,
                            o_1.stride(0),
                            o_1.stride(1),
                            self.rotary_emb.cos_sin_cache.stride(0),
                            o_in1.stride(0),
                            o_sc1.stride(0),
                            o_sc1.stride(1),
                            NUM_HEADS=num_heads,
                            RANK=rank_vha,
                            HEADS_PER_GROUP=heads_per_group,
                            HEAD_DIM=self.head_dim,
                            NOPE_DIM=self.nope_head_dim,
                            HALF_ROPE=self.rope_head_dim // 2,
                            FP8_MAX=fp8_max,
                            TOKENS_PER_CTA=tpc,
                            num_warps=4,
                        )
                        z_g1 = torch.empty(
                            (self.n_local_groups, s1, self.o_lora_rank),
                            dtype=orig_dtype,
                            device=dev,
                        )

                        # 8) Peer-First 0-SM RS for wo_b: overlap Own-Half smq + wo_b behind wire!
                        if sp.rank == 0:
                            for g in range(self.n_local_groups):
                                fp8_gemm_nt(
                                    (o_in1[g], o_sc1[g].transpose(0, 1)[:s1]),
                                    (w_woa[g], w_scale[g]),
                                    z_g1[g],
                                    recipe=self._einsum_recipe,
                                )
                            q_wp, s_wp = sigmoid_mul_quant_fp8(
                                z_g1, gate_out[s0:num_tokens]
                            )
                            def _prep_mine_r0():
                                for g in range(self.n_local_groups):
                                    fp8_gemm_nt(
                                        (o_in0[g], o_sc0[g].transpose(0, 1)[:s0]),
                                        (w_woa[g], w_scale[g]),
                                        z_g0[g],
                                        recipe=self._einsum_recipe,
                                    )
                                return sigmoid_mul_quant_fp8(z_g0, gate_out[:s0])

                            out_rs = sp.peer_first_fp8_linear_rs_dbo(
                                self.wo_b,
                                q_wp,
                                s_wp,
                                q_wp,
                                s_wp,
                                mine_prep_fn=_prep_mine_r0,
                            )
                            if out_rs is not None:
                                return out_rs
                            q_wob0, s_wob0 = _prep_mine_r0()
                            q_wob1, s_wob1 = q_wp, s_wp
                        else:
                            q_wp, s_wp = q_wob0, s_wob0

                            def _prep_mine_r1():
                                for g in range(self.n_local_groups):
                                    fp8_gemm_nt(
                                        (o_in1[g], o_sc1[g].transpose(0, 1)[:s1]),
                                        (w_woa[g], w_scale[g]),
                                        z_g1[g],
                                        recipe=self._einsum_recipe,
                                    )
                                return sigmoid_mul_quant_fp8(
                                    z_g1, gate_out[s0:num_tokens]
                                )

                            out_rs = sp.peer_first_fp8_linear_rs_dbo(
                                self.wo_b,
                                q_wp,
                                s_wp,
                                q_wp,
                                s_wp,
                                mine_prep_fn=_prep_mine_r1,
                            )
                            if out_rs is not None:
                                return out_rs
                            q_wob1, s_wob1 = _prep_mine_r1()
                        partial_all = torch.empty(
                            (num_tokens, self.wo_b.weight.shape[0]),
                            dtype=orig_dtype,
                            device=dev,
                        )
                        apply_fp8_linear_into(
                            self.wo_b, q_wob0, partial_all[:s0], scale=s_wob0
                        )
                        apply_fp8_linear_into(
                            self.wo_b,
                            q_wob1,
                            partial_all[s0:num_tokens],
                            scale=s_wob1,
                        )
                        return sp.reduce_scatter(partial_all)
                    # Fallback if prepare_prefill_mqa_slices declined after KV insert
                    self.forward_mqa(q_3d, kv, positions, o_padded)  # type: ignore[attr-defined]
                else:
                    if c128_fast and self.compressor is not None:
                        attn_metadata = get_forward_context().attn_metadata
                        aux_s = (
                            self.aux_stream_list[0]
                            if self.aux_stream_list is not None
                            else None
                        )
                        q_3d, _ = maybe_execute_in_parallel(
                            lambda: _qnorm_rope_kv_insert_fn(attn_metadata),
                            lambda: _sp_c128_finish_and_store(
                                self.compressor,
                                e_full,  # type: ignore[arg-type]
                                sp,
                                positions,
                                self.rotary_emb,
                            ),
                            self.ln_events[0],
                            self.ln_events[1],
                            aux_s,
                        )
                        self.forward_mqa(q_3d, kv, positions, o_padded)  # type: ignore[attr-defined]
                    else:
                        q_fallback = (
                            q_pad_buf[:, : self.n_local_heads, :]
                            .contiguous()
                            .view(num_tokens, -1)
                            if q_pad_buf is not None
                            else q_raw  # type: ignore[assignment]
                        )
                        self._prepare_and_attn_fn(
                            q_fallback,
                            q_fallback,
                            kv,
                            None,
                            e_full,
                            None,
                            None,
                            positions,
                            o_padded,
                            precomputed_q=q_fallback,
                        )

                def _run_deferred_gate_dbo() -> torch.Tensor:
                    apply_fp8_linear_into(
                        self.o_gate, qr_q_peer, gate_out[peer_sl], scale=qr_s_peer
                    )
                    if self._fused_wo_b is None:
                        return torch.sigmoid(gate_out)
                    return gate_out

                dbo_hca_done = True
            else:
                if kv_score_local is not None:
                    q_h, s_h, kv_score = sp.gather_fp8(
                        hidden_states, extra=kv_score_local
                    )
                else:
                    kv_score = None
                    q_h, s_h = sp.gather_fp8(hidden_states)
                num_tokens = q_h.shape[0]
                o_padded = torch.empty(
                    (num_tokens, self.padded_heads, self.head_dim),
                    dtype=orig_dtype,
                    device=q_h.device,
                )
                with prequant_fp8_context(q_h, s_h):
                    qr_kv, _ = self.fused_wqa_wkv(q_h)
                indexer_kv_score = None
                indexer_weights = None
                hidden_states = q_h
        else:
            if sp is not None:
                hidden_states = sp.gather(hidden_states)
            num_tokens = hidden_states.shape[0]
            o_padded = torch.empty(
                (num_tokens, self.padded_heads, self.head_dim),
                dtype=orig_dtype,
                device=hidden_states.device,
            )
            qr_kv, kv_score, indexer_kv_score, indexer_weights = (
                self._run_parallel_input_projections(hidden_states)
            )
        tp2_vha_fast = (
            not self._fuse_vha_quant
            and not _STRICT_PREFILL_INVARIANCE
            and orig_dtype == torch.bfloat16
            and num_tokens > 128
            and self.wo_a.weight.dtype == torch.float8_e4m3fn
            and self._fused_wo_b is not None
            and self.o_lora_rank % 512 == 0
            and self._tma_aligned_scales
            and self._einsum_recipe[2] == 128
            and self.head_dim == 512
            and self.nope_head_dim + self.rope_head_dim == self.head_dim
            and self.nope_head_dim % 2 == 0
            and self.n_local_heads >= 16
            and self.n_local_heads & (self.n_local_heads - 1) == 0
            and self.n_local_heads % self.n_local_groups == 0
            and self.vha.tp_size > 1
        )
        if dbo_hca_done:
            if tp2_vha_fast and get_sp_async_roce() is not None:
                deferred_gate_fn = _run_deferred_gate_dbo
                gate = None
            else:
                gate = _run_deferred_gate_dbo()
        else:
            qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
            aux_stream = None
            if (
                self.aux_stream_list is not None
                and self.indexer is None
                and num_tokens <= envs.VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD
            ):
                aux_stream = self.aux_stream_list[1]
            l2pf_wo = getattr(self, "_l2pf_wo", None)
            if l2pf_wo is not None and num_tokens <= 128:
                from vllm.models.deepseek_v4_1 import l2_prefetch

                l2_prefetch.issue(l2pf_wo, num_tokens)
            use_tl_qr_cast = (
                0 < num_tokens <= 128
                or _STRICT_PREFILL_INVARIANCE
                or (sp is None and _INVARIANT_PREFILL_DENSE)
            )
            if (
                num_tokens > 128
                and not use_tl_qr_cast
                and self.indexer is None
                and qr_scale is None
                and qr.dtype == torch.bfloat16
                and can_use_prequant_fp8(self.wq_b)
                and can_use_prequant_fp8(self.o_gate)
            ):
                from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                    per_token_group_quant_fp8_packed_for_deepgemm,
                )

                qr_q, qr_s = per_token_group_quant_fp8_packed_for_deepgemm(
                    qr.contiguous(), 128, use_ue8m0=True
                )
                if (
                    sp is not None
                    and aux_stream is None
                    and tp2_vha_fast
                    and get_sp_async_roce() is not None
                ):
                    with prequant_fp8_context(qr_q, qr_s):
                        self._prepare_and_attn_fn(
                            hidden_states,
                            qr_q,
                            kv,
                            qr_scale,
                            kv_score,
                            indexer_kv_score,
                            indexer_weights,
                            positions,
                            o_padded,
                        )

                    def _run_deferred_gate() -> torch.Tensor:
                        with prequant_fp8_context(qr_q, qr_s):
                            return self._gate(qr_q)

                    deferred_gate_fn = _run_deferred_gate
                    gate = None
                else:
                    with prequant_fp8_context(qr_q, qr_s):
                        _, gate = maybe_execute_in_parallel(
                            lambda: self._prepare_and_attn_fn(
                                hidden_states,
                                qr_q,
                                kv,
                                qr_scale,
                                kv_score,
                                indexer_kv_score,
                                indexer_weights,
                                positions,
                                o_padded,
                            ),
                            lambda: self._gate(qr_q),
                            self.gate_events[0],
                            self.gate_events[1],
                            aux_stream,
                        )
            elif (
                num_tokens > 0
                and use_tl_qr_cast
                and self.indexer is None
                and qr_scale is None
                and qr.ndim == 2
                and qr.dtype == torch.bfloat16
                and getattr(self.wq_b, "tilelang_groups", 0) == 1
                and getattr(self.o_gate, "tilelang_groups", 0) == 1
            ):
                from vllm.models.deepseek_v4_1.tilelang.linear import (
                    cast_mxfp8,
                    provide_mxfp8,
                )

                qr_2d = qr if qr.is_contiguous() else qr.contiguous()
                mxfp8_qr = cast_mxfp8(qr_2d)
                with provide_mxfp8(mxfp8_qr):
                    _, gate = maybe_execute_in_parallel(
                        lambda: self._prepare_and_attn_fn(
                            hidden_states,
                            qr_2d,
                            kv,
                            qr_scale,
                            kv_score,
                            indexer_kv_score,
                            indexer_weights,
                            positions,
                            o_padded,
                        ),
                        lambda: self._gate(qr_2d),
                        self.gate_events[0],
                        self.gate_events[1],
                        aux_stream,
                    )
            else:
                _, gate = maybe_execute_in_parallel(
                    lambda: self._prepare_and_attn_fn(
                        hidden_states,
                        qr,
                        kv,
                        qr_scale,
                        kv_score,
                        indexer_kv_score,
                        indexer_weights,
                        positions,
                        o_padded,
                    ),
                    lambda: self._gate(qr),
                    self.gate_events[0],
                    self.gate_events[1],
                    aux_stream,
                )
        # VHA acts on the head axis and inverse RoPE on the dim axis, so
        # mixing before the fused inverse-RoPE o_proj is exact.
        o = o_padded[:, : self.n_local_heads, :]
        if self._fuse_vha_quant:
            o = vha_inv_rope_fp8_quant(
                o,
                self.vha.m,
                positions,
                self.rotary_emb.cos_sin_cache,
                n_groups=self.n_local_groups,
                nope_dim=self.nope_head_dim,
                rope_dim=self.rope_head_dim,
            )
        elif o.is_cuda and tp2_vha_fast:
            # TP2 prefill fast path: fuse (o + V @ z) + inv_rope + 1x128 UE8M0
            # FP8 quant into one Triton kernel, then run 4x fp8_gemm_nt (3.1x
            # faster than fp8_einsum at M=8K, bit-exact) directly into
            # group-aware wo_b with zero transpose copy.
            from vllm.utils.deep_gemm import fp8_gemm_nt

            if deferred_gate_fn is not None:
                o_proj_input, o_scale, gate = vha_tp2_inv_rope_fp8_quant(
                    o,
                    self.vha,
                    positions,
                    self.rotary_emb.cos_sin_cache,
                    n_groups=self.n_local_groups,
                    nope_dim=self.nope_head_dim,
                    rope_dim=self.rope_head_dim,
                    overlap_fn=deferred_gate_fn,
                )
            else:
                o_proj_input, o_scale = vha_tp2_inv_rope_fp8_quant(
                    o,
                    self.vha,
                    positions,
                    self.rotary_emb.cos_sin_cache,
                    n_groups=self.n_local_groups,
                    nope_dim=self.nope_head_dim,
                    rope_dim=self.rope_head_dim,
                )
            assert gate is not None
            weight_scale = (
                self.wo_a.weight_scale
                if hasattr(self.wo_a, "weight_scale")
                else self.wo_a.weight_scale_inv
            )
            w = self.wo_a.weight
            z_g = torch.empty(
                (self.n_local_groups, num_tokens, self.o_lora_rank),
                device=o.device,
                dtype=torch.bfloat16,
            )
            for g in range(self.n_local_groups):
                xg = o_proj_input[:, g, :]
                if not xg.is_contiguous():
                    xg = xg.contiguous()
                fp8_gemm_nt(
                    (xg, o_scale[:, g, :]),
                    (w[g], weight_scale[g]),
                    z_g[g],
                    recipe=self._einsum_recipe,
                )
            return self._gated_wo_b(gate)(z_g)
        else:
            o = self.vha(o)
        if (
            o.is_cuda
            and o.dtype == torch.bfloat16
            and num_tokens > 0
            and (num_tokens <= 128 or _INVARIANT_PREFILL_DENSE or _STRICT_PREFILL_INVARIANCE)
            and hasattr(self.wo_a, "tilelang_weight_sf")
            and self.rope_head_dim % 2 == 0
            and triton.next_power_of_2(self.rope_head_dim // 2) == self.rope_head_dim // 2
        ):
            wo_a_fn = _tilelang_wo_a_decode if num_tokens <= 128 else _tilelang_wo_a_prefill
            z = wo_a_fn(
                o,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.wo_a,
                n_groups=self.n_local_groups,
                nope_dim=self.nope_head_dim,
                rope_dim=self.rope_head_dim,
                o_lora_rank=self.o_lora_rank,
            )
            return self._gated_wo_b(gate)(z)
        # On SM120, DeepGEMM's grouped fp8_einsum hits a ~3.1x cliff at M=8K
        # (5.28 ms vs 1.70 ms for 4x fp8_gemm_nt, bit-exact 0.000000 max diff).
        # Output group-major [G, M, N] directly into the group-aware fused wo_b
        # quantizer so there is zero transpose copy.
        if (
            o.is_cuda
            and self.wo_a.weight.dtype == torch.float8_e4m3fn
            and num_tokens > 128
            and self._fused_wo_b is not None
            and self.o_lora_rank % 512 == 0
        ):
            from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
                fused_inv_rope_fp8_quant,
            )
            from vllm.utils.deep_gemm import fp8_gemm_nt

            o_proj_input, o_scale = fused_inv_rope_fp8_quant(
                o,
                positions,
                self.rotary_emb.cos_sin_cache,
                n_groups=self.n_local_groups,
                heads_per_group=self.n_local_heads // self.n_local_groups,
                nope_dim=self.nope_head_dim,
                rope_dim=self.rope_head_dim,
                quant_group_size=self._einsum_recipe[2],
                tma_aligned_scales=self._tma_aligned_scales,
                quantize=True,
            )
            weight_scale = (
                self.wo_a.weight_scale
                if hasattr(self.wo_a, "weight_scale")
                else self.wo_a.weight_scale_inv
            )
            w = self.wo_a.weight
            z_g = torch.empty(
                (self.n_local_groups, num_tokens, self.o_lora_rank),
                device=o.device,
                dtype=torch.bfloat16,
            )
            for g in range(self.n_local_groups):
                xg = o_proj_input[:, g, :]
                if not xg.is_contiguous():
                    xg = xg.contiguous()
                fp8_gemm_nt(
                    (xg, o_scale[:, g, :]),
                    (w[g], weight_scale[g]),
                    z_g[g],
                    recipe=self._einsum_recipe,
                )
            return self._gated_wo_b(gate)(z_g)
        return deep_gemm_fp8_o_proj(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.wo_a,
            self._gated_wo_b(gate),
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            o_lora_rank=self.o_lora_rank,
            einsum_recipe=self._einsum_recipe,
            tma_aligned_scales=self._tma_aligned_scales,
        )


class Ernie5_5HCAFlashInferAttention(
    Ernie5_5HCAAttentionMixin, DeepseekV4FlashInferMLAAttention
):
    """HCA layer on FlashInfer TRTLLM-gen sparse MLA (bf16 KV cache)."""


class Ernie5_5HCAFlashMLAAttention(
    Ernie5_5HCAAttentionMixin, DeepseekV4FlashMLAAttention
):
    """HCA layer on FlashMLA sparse MLA (``fp8_ds_mla`` KV cache)."""


class Ernie5_5HCAFlashInferSM120Attention(
    Ernie5_5HCAAttentionMixin, DeepseekV4FlashInferSM120Attention
):
    """HCA layer on FlashInfer's SM120 DSV4 sparse MLA (capability 12)."""


def _is_sm12() -> bool:
    capability = current_platform.get_device_capability()
    return capability is not None and capability.major == 12


def select_ernie5_5_hca_cls(kv_cache_dtype: str) -> type[DeepseekV4Attention]:
    """SM12: FlashInfer SM120. Else FlashInfer for bf16 KV, FlashMLA for ``fp8_ds_mla``."""
    if _is_sm12():
        return Ernie5_5HCAFlashInferSM120Attention
    if kv_cache_dtype.startswith("fp8"):
        return Ernie5_5HCAFlashMLAAttention
    return Ernie5_5HCAFlashInferAttention


def packed_block_stride_alignment(vllm_config: VllmConfig) -> int:
    """Byte alignment of the block stride that every layer's page shares.

    The paged MQA logits kernel needs 512B, and the FlashInfer HCA and
    FlashMLA sparse kernels view their bf16 KV caches as flat rows, so the
    stride must also be a whole number of HCA and DSA rows.
    """
    hf_config = vllm_config.model_config.hf_config
    hca_row = hf_config.head_dim * 2
    dsa_row = (hf_config.mla_kv_lora_rank + hf_config.mla_qk_rope_head_dim) * 2
    if str(vllm_config.cache_config.cache_dtype).startswith("fp8"):
        if _is_sm12():
            # FlashInfer SM120 DSA decode reads kv_cache.stride(0) in bytes
            # (verified bit-exact without 656B divisibility), and prefill packs
            # pages. Only HCA (_packed_block_span) needs 584B alignment:
            # lcm(512, 584) = 37,376 B vs lcm(512, 584, 656) = 1.46 MiB (41x).
            return math.lcm(512, 584)
        hca_row, dsa_row = 584, 656
    return math.lcm(512, hca_row, dsa_row)


def _dsa_page_spec(spec: KVCacheSpec, vllm_config: VllmConfig) -> KVCacheSpec:
    return dataclasses.replace(
        spec,
        block_size=DSA_BLOCK_SIZE,
        block_stride_alignment=packed_block_stride_alignment(vllm_config),
    )


@triton.jit
def _dsa_popcount_u16(m):
    c1 = m - ((m >> 1) & 0x5555)
    c2 = (c1 & 0x3333) + ((c1 >> 2) & 0x3333)
    c4 = (c2 + (c2 >> 4)) & 0x0F0F
    return (c4 + (c4 >> 8)) & 0x1F, c1, c2, c4


@triton.jit
def _dsa_nth_set_bit_u16(m, c1, c2, c4, r):
    pos = tl.zeros_like(r)
    n8 = c4 & 0xFF
    go8 = r >= n8
    pos = tl.where(go8, pos + 8, pos)
    rem = tl.where(go8, r - n8, r)
    n4 = (c2 >> pos) & 0x0F
    go4 = rem >= n4
    pos = tl.where(go4, pos + 4, pos)
    rem = tl.where(go4, rem - n4, rem)
    n2 = (c1 >> pos) & 0x03
    go2 = rem >= n2
    pos = tl.where(go2, pos + 2, pos)
    rem = tl.where(go2, rem - n2, rem)
    n1 = (m >> pos) & 0x01
    pos = tl.where(rem >= n1, pos + 1, pos)
    return pos


@triton.jit
def _merge_swa_topk_kernel(
    topk_ptr,
    out_ptr,
    positions_ptr,
    tree_mask_ptr,
    topk_stride,
    out_stride,
    WINDOW: tl.constexpr,
    TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_TREE_MASK: tl.constexpr,
):
    row = tl.program_id(0)
    seq_len = tl.load(positions_ptr + row).to(tl.int32) + 1
    indexer_len = tl.minimum(tl.maximum(seq_len - WINDOW, 0), TOPK)
    swa_len = tl.minimum(seq_len, WINDOW)
    cols = tl.arange(0, BLOCK)
    is_topk = cols < indexer_len
    is_swa = (~is_topk) & (cols < indexer_len + swa_len)
    topk = tl.load(topk_ptr + row * topk_stride + cols, mask=is_topk, other=-1)
    swa_idx = seq_len - swa_len + cols - indexer_len
    if HAS_TREE_MASK:
        mask16 = tl.load(tree_mask_ptr + row).to(tl.int32) & 0xFFFF
        anc_count, c1, c2, c4 = _dsa_popcount_u16(mask16)
        prefix_len = seq_len - anc_count
        is_tail = is_swa & (swa_idx >= prefix_len)
        anc_rank = tl.minimum(tl.maximum(swa_idx - prefix_len, 0), 15)
        u_local = _dsa_nth_set_bit_u16(mask16, c1, c2, c4, anc_rank)
        swa_idx = tl.where(is_tail, prefix_len + u_local, swa_idx)
    vals = tl.where(is_topk, topk, tl.where(is_swa, swa_idx, -1))
    tl.store(out_ptr + row * out_stride + cols, vals, mask=cols < WIDTH)


def merge_swa_topk(
    topk_indices: torch.Tensor,
    out: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    tree_mask: torch.Tensor | None = None,
) -> None:
    """Write each indexer top-k row followed by the sliding window into `out`."""
    num_tokens = positions.shape[0]
    if num_tokens == 0:
        return
    if tree_mask is None:
        try:
            ctx_meta = get_forward_context().attn_metadata
            if isinstance(ctx_meta, dict):
                for m in ctx_meta.values():
                    tm = getattr(m, "tree_mask", None)
                    if tm is not None:
                        tree_mask = tm
                        break
        except Exception:
            tree_mask = None
    if tree_mask is not None:
        tree_mask = tree_mask[:num_tokens]
    if (
        _BATCH_INVARIANT_VERIFY
        and (num_tokens <= 64 or _STRICT_PREFILL_INVARIANCE)
        and topk_indices.is_cuda
    ):
        topk_indices = torch.sort(
            topk_indices.masked_fill(topk_indices < 0, 0x7FFFFFFF), dim=-1
        ).values
    topk, width = topk_indices.shape[1], out.shape[1]
    assert width >= topk + window
    use_tree = tree_mask is not None
    _merge_swa_topk_kernel[(num_tokens,)](
        topk_indices,
        out,
        positions,
        tree_mask if use_tree else positions,
        topk_indices.stride(0),
        out.stride(0),
        WINDOW=window,
        TOPK=topk,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        HAS_TREE_MASK=use_tree,
    )


class Ernie5_5IndexerMetadataBuilder(DeepseekV32IndexerMetadataBuilder):
    """Excludes the trailing sliding window from the indexer KV range."""

    _skip_base_decode_schedule: bool = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.window = self.vllm_config.model_config.hf_config.sliding_window
        self.windowed_seq_lens_buffer = torch.zeros_like(self.decode_seq_lens_buffer)
        indexer_cache_by_layer_name = get_layers_from_vllm_config(
            self.vllm_config, Ernie5_5IndexerCache, self.layer_names
        )
        self.split_config = select_split_config(
            [cache.fused_topk_config for cache in indexer_cache_by_layer_name.values()]
        )
        self._warmup_tree_metadata_kernel()

    def _warmup_tree_metadata_kernel(self) -> None:
        if not current_platform.is_cuda():
            return
        qsl = self.decode_lens_buffer[:2]
        sl = self.decode_seq_lens_buffer[:1]
        bt = self.expanded_block_table_buffer[:1]
        tm = torch.ones((1,), dtype=torch.uint16, device=self.device)
        _indexer_decode_metadata_tree_kernel[(1,)](
            qsl,
            sl,
            bt,
            tm,
            self.decode_seq_lens_buffer,
            self.expanded_block_table_buffer,
            self.decode_lens_buffer,
            self.decode_indices_buffer,
            self.per_req_decode_lens_buffer,
            1,
            1,
            1,
            bt.stride(0),
            self.expanded_block_table_buffer.stride(0),
            BLOCK_COLS=bt.shape[1],
            num_warps=4,
        )

    def _split_indexer_prefill_chunks(
        self, *args, **kwargs
    ) -> list[PrefillChunkSlices]:
        # The fused top-k needs no logits matrix, so its requests stay whole.
        vllm_split = super()._split_indexer_prefill_chunks
        if self.split_config is None:
            return vllm_split(*args, **kwargs)
        return split_prefill_chunks(self.split_config, vllm_split, *args, **kwargs)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV32IndexerMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if metadata.prefill is not None:
            metadata.prefill.chunks = [
                dataclasses.replace(
                    chunk,
                    cu_seqlen_ke=torch.maximum(
                        chunk.cu_seqlen_ke - self.window, chunk.cu_seqlen_ks
                    ),
                )
                for chunk in metadata.prefill.chunks
            ]
        if metadata.decode is not None:
            seq_lens = metadata.decode.seq_lens
            windowed = self.windowed_seq_lens_buffer[: seq_lens.numel()].view(
                seq_lens.shape
            )
            torch.sub(seq_lens, self.window, out=windowed)
            windowed.clamp_min_(0)
            schedule_metadata = metadata.decode.schedule_metadata
            if current_platform.is_cuda() and has_deep_gemm():
                schedule = get_paged_mqa_logits_metadata(
                    windowed,
                    self.kv_cache_spec.num_states,
                    self.num_sms,
                    indices=metadata.decode.indices,
                )
                schedule_metadata = self.scheduler_metadata_buffer[: schedule.shape[0]]
                schedule_metadata[:] = schedule
            metadata.decode = dataclasses.replace(
                metadata.decode,
                seq_lens=windowed,
                schedule_metadata=schedule_metadata,
            )
        return metadata


def _dsa_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
    # DSA layers own a 64-token KV group, so their kernel block stays 64. A
    # multiple (instead of exactly 64) lets KV connectors, which pick one kernel
    # block size for all backends, keep the 256-token manager block.
    return [MultipleOf(DSA_BLOCK_SIZE)]


class Ernie5_5FlashMLASparseImpl(FlashMLASparseImpl):
    """FlashMLA sparse impl that passes the per-head sink to the kernels.

    The kernels fold the sink into the softmax denominator. The base impl
    drops the ``sinks`` kwarg, so both kernel wrappers are overridden.
    """

    def __init__(self, *args, **kwargs) -> None:
        # The base impl only takes explicit keyword arguments.
        self.sinks: torch.Tensor = kwargs.pop("sinks")
        super().__init__(*args, **kwargs)

    def _padded_sinks(self, kernel_heads: int) -> torch.Tensor:
        num_heads = self.sinks.shape[0]
        if kernel_heads == num_heads:
            return self.sinks
        # Built per call so it follows weights loaded after construction;
        # padded lanes get -inf, a no-op sink.
        padded = self.sinks.new_full((kernel_heads,), float("-inf"))
        padded[:num_heads] = self.sinks
        return padded

    def _fp8_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        kernel_metadata: FlashMLASparseMetadata.FP8KernelMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q: [batch, seq_len, num_heads, head_dim]; kernel needs 64 or 128 heads.
        num_heads = q.size(2)
        padded_heads = self.fp8_decode_padded_heads
        if num_heads < padded_heads:
            q_padded = q.new_zeros((q.size(0), q.size(1), padded_heads, q.size(3)))
            q_padded[:, :, :num_heads] = q
            q = q_padded
        out, lse = flash_mla_with_kvcache(
            q=q,
            k_cache=kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2),
            block_table=kernel_metadata.dummy_block_table,
            head_dim_v=512,
            cache_seqlens=kernel_metadata.cache_lens,
            tile_scheduler_metadata=kernel_metadata.scheduler_metadata,
            is_fp8_kvcache=True,
            indices=topk_indices,
            softmax_scale=self.softmax_scale,
            attn_sink=self._padded_sinks(padded_heads),
        )
        return out[:, :, :num_heads], lse[:, :num_heads]

    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
        actual_num_heads: int | None = None,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = q.shape[0]
        kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
            -1, 1, kv_c_and_k_pe_cache.shape[-1]
        )
        if actual_num_heads is None:
            actual_num_heads = q.shape[1]
        padded_heads = round_up(actual_num_heads, self.prefill_padding)
        if q.shape[1] < padded_heads:
            # Zero the padded lanes: the kernel reduces across the head group,
            # so uninitialized memory could leak NaNs into the real heads.
            if out is None:
                q_padded = q.new_zeros((num_tokens, padded_heads, q.shape[2]))
            else:
                *_, q_padded, _, _ = current_workspace_manager().get_simultaneous(
                    *self.workspace_specs
                )
                q_padded = q_padded[:num_tokens]
                q_padded[:, actual_num_heads:].zero_()
            q_padded[:, :actual_num_heads] = q
            q = q_padded
        output, _, lse = flash_mla_sparse_fwd(
            q,
            kv_c_and_k_pe_cache,
            topk_indices.view(num_tokens, 1, -1),
            self.softmax_scale,
            attn_sink=self._padded_sinks(padded_heads),
            topk_length=topk_length,
            out=out,
        )
        return output[:, :actual_num_heads], lse[:, :actual_num_heads]


class Ernie5_5FlashMLASparseBackend(FlashMLASparseBackend):
    # Keeps the parent name: shared code keys the fp8_ds_mla KV layout on
    # "FLASHMLA_SPARSE".

    get_supported_kernel_block_sizes = staticmethod(_dsa_kernel_block_sizes)

    @staticmethod
    def get_impl_cls() -> type[Ernie5_5FlashMLASparseImpl]:
        return Ernie5_5FlashMLASparseImpl

    @classmethod
    def supports_sink(cls) -> bool:
        return True


_SM120_DSV32_MAX_TOPK = 2048
# FlashInfer 0.6.18 runs <= 64 queries on its standalone decode kernels, more on the prefill
# orchestrator (flashinfer/mla/_sparse_mla_sm120.py _DECODE_MAX_TOKENS).
_SM120_DECODE_MAX_TOKENS = 64


def sm120_pack_pages(
    kv_cache: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy the pages `indices` reads into a packed cache and point the indices at it.

    The block-major cache puts every layer's page of a block in one block, so a DSA page view
    ``[num_blocks, page, 656]`` has a block stride far above ``page * 656``. FlashInfer 0.6.18's
    SM120 decode kernels read ``kv_cache.stride(0)``; its prefill orchestrator assumes packed pages
    and reads other memory. A prefill chunk references at most its request's pages.
    """
    page = kv_cache.shape[1]
    valid = indices >= 0
    block = torch.where(valid, indices, 0) // page
    blocks = torch.unique(block)
    packed = kv_cache.index_select(0, blocks)
    remapped = torch.searchsorted(blocks, block) * page + indices % page
    return packed, torch.where(valid, remapped, -1).to(indices.dtype)


@triton.jit
def _sm120_merge_pieces_kernel(
    out_a_ptr,
    lse_a_ptr,
    out_b_ptr,
    lse_b_ptr,
    sinks_ptr,
    out_ptr,
    stride_a_row,
    stride_b_row,
    stride_o_row,
    num_heads,
    HEAD_DIM: tl.constexpr,
):
    # One program per (token, head) row; replaces 22 PyTorch elementwise launches.
    pid = tl.program_id(0)
    head = pid % num_heads
    ln2 = 0.6931471805599453
    la = tl.load(lse_a_ptr + pid).to(tl.float32) * ln2
    lb = tl.load(lse_b_ptr + pid).to(tl.float32) * ln2
    m = tl.maximum(la, lb)
    # Handle both -inf cleanly (empty pieces).
    lse = m + tl.log(tl.exp(la - m) + tl.exp(lb - m))
    wa = tl.exp(la - lse)
    wb = tl.exp(lb - lse)
    sink = tl.load(sinks_ptr + head).to(tl.float32)
    gate = tl.sigmoid(lse - sink)
    cols = tl.arange(0, HEAD_DIM)
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    if wa > 0.0:
        a = tl.load(out_a_ptr + pid * stride_a_row + cols).to(tl.float32)
        acc += wa * a
    if wb > 0.0:
        b = tl.load(out_b_ptr + pid * stride_b_row + cols).to(tl.float32)
        acc += wb * b
    tl.store(out_ptr + pid * stride_o_row + cols, (acc * gate).to(out_ptr.dtype.element_ty))


def sm120_merge_pieces(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
    sinks: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Merge attention over two disjoint key sets and apply the per-head sink.

    FlashInfer's SM120 sparse MLA returns the LSE in base 2. An empty piece reports a large
    negative LSE and weighs nothing. Returns ``out * sigmoid(lse - sink)`` (natural log).
    """
    num_tokens, num_heads, head_dim = out_a.shape
    target_dtype = out_dtype or torch.float32
    if (
        out_a.is_cuda
        and out_a.is_contiguous()
        and out_b.is_contiguous()
        and triton.next_power_of_2(head_dim) == head_dim
        and num_tokens > 0
    ):
        out = torch.empty((num_tokens, num_heads, head_dim), dtype=target_dtype, device=out_a.device)
        la = lse_a.reshape(num_tokens * num_heads).contiguous()
        lb = lse_b.reshape(num_tokens * num_heads).contiguous()
        _sm120_merge_pieces_kernel[(num_tokens * num_heads,)](
            out_a,
            la,
            out_b,
            lb,
            sinks,
            out,
            head_dim,
            head_dim,
            head_dim,
            num_heads,
            HEAD_DIM=head_dim,
            num_warps=4,
        )
        return out
    lse_a = lse_a.reshape(out_a.shape[:-1]).float() * math.log(2.0)
    lse_b = lse_b.reshape(out_b.shape[:-1]).float() * math.log(2.0)
    lse = torch.logaddexp(lse_a, lse_b)
    w_a = torch.exp(lse_a - lse).unsqueeze(-1)
    w_b = torch.exp(lse_b - lse).unsqueeze(-1)
    # A piece with weight 0 may carry anything in its output.
    merged = torch.where(w_a > 0, w_a * out_a.float(), 0.0) + torch.where(
        w_b > 0, w_b * out_b.float(), 0.0
    )
    return (merged * torch.sigmoid(lse - sinks.float()).unsqueeze(-1)).to(target_dtype)


class Ernie5_5FlashInferSM120Impl(FlashInferMLASparseSM120Impl):
    """SM120 sparse MLA that passes the per-head sink to FlashInfer's sparse decode."""

    def __init__(self, *args, **kwargs) -> None:
        self.sinks: torch.Tensor = kwargs.pop("sinks")
        super().__init__(*args, **kwargs)

    def uses_flashinfer_dsv32_decode(self) -> bool:
        """Return False when capacity > 2048 routes decode to TileLang dsa_sm120."""
        buf = getattr(self, "topk_indices_buffer", None)
        if buf is None:
            buf = getattr(getattr(self, "indexer", None), "topk_indices_buffer", None)
        return not (
            buf is not None
            and buf.ndim >= 2
            and buf.shape[-1] > _SM120_DSV32_MAX_TOPK
        )

    def _padded_sinks(self, kernel_heads: int) -> torch.Tensor:
        num_heads = self.sinks.shape[0]
        if kernel_heads == num_heads:
            return self.sinks
        # Padded lanes get -inf: a sink that adds nothing to the denominator.
        padded = self.sinks.new_full((kernel_heads,), float("-inf"))
        padded[:num_heads] = self.sinks
        return padded

    def _run_mqa_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices_physical: torch.Tensor,
    ) -> torch.Tensor:
        sinks = self._padded_sinks(q.shape[1])
        capacity = topk_indices_physical.shape[1]
        # Single-pass TileLang SM120 sparse MLA for capacity > 2048 (ERNIE DSA 2176):
        # reads strided 656-byte fp8_ds_mla pages directly (no sm120_pack_pages, no
        # 2nd 2048-padded FlashInfer pass, sinks folded in online softmax).
        if (
            capacity > _SM120_DSV32_MAX_TOPK
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and kv_cache.ndim == 3
            and kv_cache.shape[1] == DSA_BLOCK_SIZE
            and kv_cache.shape[2] == 656
            and q.shape[2] == 576
        ):
            from .dsa_sm120 import dsa_sm120_forward

            return dsa_sm120_forward(
                q, kv_cache, topk_indices_physical, sinks, self.scale
            )

        from vllm.utils.flashinfer import (
            flashinfer_trtllm_batch_decode_with_kv_cache_mla,
        )

        if self._workspace_buffer is None:
            self._workspace_buffer = _get_workspace_buffer(q.device)
        kv = kv_cache.view(torch.uint8)
        indices = topk_indices_physical
        if (
            _SM120_DECODE_MAX_TOKENS < q.shape[0] <= 128
            and capacity <= _SM120_DSV32_MAX_TOPK
        ):
            kv_4d = kv.unsqueeze(1)
            out_full = q.new_empty(
                (q.shape[0], self.num_heads, self.kv_lora_rank), dtype=q.dtype
            )
            width = indices.shape[1]
            for s in range(0, q.shape[0], _SM120_DECODE_MAX_TOKENS):
                e = min(s + _SM120_DECODE_MAX_TOKENS, q.shape[0])
                flashinfer_trtllm_batch_decode_with_kv_cache_mla(
                    query=q[s:e].unsqueeze(1),
                    kv_cache=kv_4d,
                    workspace_buffer=self._workspace_buffer,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    kv_lora_rank=self.kv_lora_rank,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    block_tables=indices[s:e].unsqueeze(1),
                    seq_lens=None,
                    max_seq_len=width,
                    out=out_full[s:e].unsqueeze(1),
                    bmm1_scale=self.scale,
                    bmm2_scale=1.0,
                    sparse_mla_top_k=width,
                    sinks=sinks,
                    kv_scale_format=self.kv_scale_format,
                    return_lse=False,
                )
            return out_full
        if q.shape[0] > _SM120_DECODE_MAX_TOKENS:
            kv, indices = sm120_pack_pages(kv, indices)
        kv = kv.unsqueeze(1)

        def piece(q_in, cols, sinks, return_lse):
            width = cols.shape[1]
            out = q_in.new_empty(
                (q_in.shape[0], self.num_heads, self.kv_lora_rank), dtype=q_in.dtype
            )
            return flashinfer_trtllm_batch_decode_with_kv_cache_mla(
                query=q_in.unsqueeze(1),
                kv_cache=kv,
                workspace_buffer=self._workspace_buffer,
                qk_nope_head_dim=self.qk_nope_head_dim,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                block_tables=cols.unsqueeze(1),
                seq_lens=None,
                max_seq_len=width,
                out=out.unsqueeze(1),
                bmm1_scale=self.scale,
                bmm2_scale=1.0,
                sparse_mla_top_k=width,
                sinks=sinks,
                kv_scale_format=self.kv_scale_format,
                return_lse=return_lse,
            )

        if capacity <= _SM120_DSV32_MAX_TOPK:
            return piece(q, indices, sinks, False).squeeze(1)
        # FlashInfer 0.6.18's SM120 DSv3.2 kernels take top-k 128/512/1024/2048; ERNIE reads
        # 2048 indexed + 128 window = 2176. Attend the two disjoint column ranges without the sink
        # and merge (sm120_merge_pieces). The second piece is padded with -1 (skipped slots) to
        # 2048 too: the prefill orchestrator has no 64-head DSv3.2 instance at top-k 128.
        cut = _SM120_DSV32_MAX_TOPK
        tail = indices[:, cut:]
        assert tail.shape[1] <= cut, indices.shape
        # In eager prefill (>64 tokens, never CUDA-graphed), skip the 2nd 2048-wide
        # pass for rows whose tail is empty (every token at position < 2048).
        if q.shape[0] > _SM120_DECODE_MAX_TOKENS:
            valid_rows = (tail[:, 0] >= 0).nonzero(as_tuple=True)[0]
            if valid_rows.numel() == 0:
                return piece(q, indices[:, :cut].contiguous(), sinks, False).squeeze(1)
            if valid_rows.numel() < q.shape[0]:
                out_a, lse_a = piece(q, indices[:, :cut].contiguous(), None, True)
                tail_sub = tail.index_select(0, valid_rows)
                padded_sub = tail_sub.new_full((tail_sub.shape[0], cut), -1)
                padded_sub[:, : tail_sub.shape[1]] = tail_sub
                out_b_sub, lse_b_sub = piece(
                    q.index_select(0, valid_rows), padded_sub, None, True
                )
                out_b = torch.zeros_like(out_a)
                lse_b = torch.full_like(lse_a, float("-inf"))
                out_b.index_copy_(0, valid_rows, out_b_sub)
                lse_b.index_copy_(0, valid_rows, lse_b_sub)
                return sm120_merge_pieces(
                    out_a.squeeze(1), lse_a, out_b.squeeze(1), lse_b, sinks, out_dtype=q.dtype
                )
        padded = tail.new_full((tail.shape[0], cut), -1)
        padded[:, : tail.shape[1]] = tail
        out_a, lse_a = piece(q, indices[:, :cut].contiguous(), None, True)
        out_b, lse_b = piece(q, padded, None, True)
        return sm120_merge_pieces(
            out_a.squeeze(1), lse_a, out_b.squeeze(1), lse_b, sinks, out_dtype=q.dtype
        )


class Ernie5_5FlashInferSM120Backend(FlashInferMLASparseSM120Backend):
    get_supported_kernel_block_sizes = staticmethod(_dsa_kernel_block_sizes)

    @staticmethod
    def get_impl_cls() -> type[Ernie5_5FlashInferSM120Impl]:
        return Ernie5_5FlashInferSM120Impl

    @classmethod
    def supports_sink(cls) -> bool:
        return True


def _dsa_backend_cls() -> type[AttentionBackend]:
    if _is_sm12():
        return Ernie5_5FlashInferSM120Backend
    return Ernie5_5FlashMLASparseBackend


class Ernie5_5IndexerBackend(DeepseekV32IndexerBackend):
    # Keeps the parent name: shared MLA code keys on it.

    get_supported_kernel_block_sizes = staticmethod(_dsa_kernel_block_sizes)

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # The 64-token DSA pages are packed beside the 256-token HCA pages
        # inside each block, so the block dim must be outermost.
        return (KVCacheLayout.BLNHC, KVCacheLayout.BLHNC)

    @staticmethod
    def get_builder_cls() -> type[Ernie5_5IndexerMetadataBuilder]:
        return Ernie5_5IndexerMetadataBuilder


class Ernie5_5IndexerCache(DeepseekV32IndexerCache):
    # Set by `Ernie5_5Indexer.setup_fused_topk`, read by the metadata builder.
    fused_topk_config: FusedTopkConfig | None = None

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return _dsa_page_spec(super().get_kv_cache_spec(vllm_config), vllm_config)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Ernie5_5IndexerBackend


@triton.jit
def _store_indexer_fp4(
    values_ptr,
    scales_ptr,
    cache_ptr,
    slots_ptr,
    values_stride,
    scales_stride,
    cache_stride,
    PAGE_SIZE: tl.constexpr,
    VALUE_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot < 0:
        return
    page_base = slot // PAGE_SIZE * cache_stride
    offset = slot % PAGE_SIZE
    values = tl.arange(0, VALUE_BYTES)
    scales = tl.arange(0, SCALE_BYTES)
    # DeepGEMM pages hold all packed values first, then all UE8M0 scales.
    tl.store(
        cache_ptr + page_base + offset * VALUE_BYTES + values,
        tl.load(values_ptr + row * values_stride + values),
    )
    tl.store(
        cache_ptr + page_base + PAGE_SIZE * VALUE_BYTES + offset * SCALE_BYTES + scales,
        tl.load(scales_ptr + row * scales_stride + scales),
    )


_WK_SPLITK_PARTIALS: dict[tuple[torch.device, int], torch.Tensor] = {}


@triton.jit
def _linear_splitk_stage1_kernel(
    a_ptr,
    b_ptr,
    p_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_ps,
    stride_pm,
    stride_pn,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fixed K-slice stage1 of 2-stage batch-invariant BF16 split-K linear."""
    pid_mn = tl.program_id(0)
    pid_s = tl.program_id(1)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    k_per_split = tl.cdiv(K, SPLIT_K)
    k_start = pid_s * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k_base = tl.arange(0, BLOCK_K)
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + offs_k_base
        k_valid = offs_k < k_end
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a = tl.load(a_ptrs, mask=mask_m[:, None] & k_valid[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_valid[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    p_ptrs = (
        p_ptr
        + pid_s * stride_ps
        + offs_m[:, None] * stride_pm
        + offs_n[None, :] * stride_pn
    )
    tl.store(p_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _linear_splitk_reduce_kernel(
    p_ptr,
    out_ptr,
    M,
    N,
    stride_ps,
    stride_pm,
    stride_pn,
    stride_om,
    stride_on,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fixed-order FP32 split-K reduction writing BF16 output."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for ks in tl.static_range(SPLIT_K):
        ptrs = (
            p_ptr
            + ks * stride_ps
            + offs_m[:, None] * stride_pm
            + offs_n[None, :] * stride_pn
        )
        acc += tl.load(ptrs, mask=mask, other=0.0)

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask)


_WK_SPLITK_PARTIALS_LARGE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _wk_proj_launch(
    x: torch.Tensor,
    weight: torch.Tensor,
    partials: torch.Tensor,
    out: torch.Tensor,
    *,
    block_m: int,
    split_k: int = 8,
) -> None:
    M, K = x.shape
    N = weight.shape[0]
    p = partials[:, :M, :]
    grid1 = (triton.cdiv(M, block_m) * triton.cdiv(N, 32), split_k)
    _linear_splitk_stage1_kernel[grid1](
        x,
        weight,
        p,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        p.stride(0),
        p.stride(1),
        p.stride(2),
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_N=32,
        BLOCK_K=64,
        num_warps=4,
        num_stages=2,
    )
    grid2 = (triton.cdiv(M, block_m), triton.cdiv(N, 64))
    _linear_splitk_reduce_kernel[grid2](
        p,
        out,
        M,
        N,
        p.stride(0),
        p.stride(1),
        p.stride(2),
        out.stride(0),
        out.stride(1),
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_N=64,
        num_warps=4,
    )


def _wk_proj_batch_invariant(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Batch-invariant fixed split-K BF16 linear across all M."""
    M, _ = x.shape
    N = weight.shape[0]
    split_k = 8
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M <= 64:
        partials_buf = _WK_SPLITK_PARTIALS.get((x.device, N))
        if partials_buf is None:
            partials_buf = torch.empty(
                (split_k, 64, N), dtype=torch.float32, device=x.device
            )
            _WK_SPLITK_PARTIALS[(x.device, N)] = partials_buf
        _wk_proj_launch(x, weight, partials_buf, out, block_m=16, split_k=split_k)
        return out
    chunk = 1024
    large_buf = _WK_SPLITK_PARTIALS_LARGE.get((x.device, N))
    if large_buf is None:
        large_buf = torch.empty(
            (split_k, chunk, N), dtype=torch.float32, device=x.device
        )
        _WK_SPLITK_PARTIALS_LARGE[(x.device, N)] = large_buf
    for start in range(0, M, chunk):
        end = min(start + chunk, M)
        _wk_proj_launch(
            x[start:end],
            weight,
            large_buf,
            out[start:end],
            block_m=64,
            split_k=split_k,
        )
    return out


class Ernie5_5Indexer(nn.Module):
    """Lightning indexer scoring the tokens older than the sliding window."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Ernie5_5Config,
        quant_config: QuantizationConfig | None,
        cache_config: CacheConfig,
        topk_indices_buffer: torch.Tensor | None,
        swa_topk_buffer: torch.Tensor | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.hidden_size = config.hidden_size
        self.rope_dim = config.mla_qk_rope_head_dim
        self.use_fp4_kv = dsa_indexer_uses_fp4(vllm_config)
        if self.use_fp4_kv:
            parallel_config = vllm_config.parallel_config
            pcp_size = parallel_config.prefill_context_parallel_size
            dcp_size = parallel_config.decode_context_parallel_size
            # The external FP4 cache writer does not handle CP-sharded inputs.
            if pcp_size != 1 or dcp_size != 1:
                raise NotImplementedError(
                    "ERNIE 5.5 MXFP4 indexer currently requires PCP=DCP=1 "
                    "(prefill_context_parallel_size=1 and "
                    "decode_context_parallel_size=1). "
                    f"Got PCP={pcp_size}, DCP={dcp_size}."
                )
        logger.info_once(
            "Using %s indexer cache for Lightning Indexer.",
            "MXFP4" if self.use_fp4_kv else "FP8",
        )
        self.wq_b = ReplicatedLinear(
            config.mla_q_lora_rank,
            self.n_head * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.head_dim, self.n_head],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6)
        # Partial RoPE on the leading rope_dim of each head.
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=True,
            rope_parameters={
                **config.mla_rope_parameters,
                "partial_rotary_factor": self.rope_dim / self.head_dim,
            },
        )
        # The hadacore transform is orthonormal, so only the usual softmax and
        # head-count scaling is folded into the weights.
        self.weights_scale = self.head_dim**-0.5 * self.n_head**-0.5
        # Read by the sparse MLA impl through its indexer, so this holds the
        # merged rows; the op writes its top-k to a buffer of row stride topk.
        self.topk_indices_buffer = swa_topk_buffer
        if self.use_fp4_kv:
            # MXFP4 stores two values per byte plus one UE8M0 byte per 32 values.
            # head_dim bytes = 64 packed values + 4 UE8M0 scales = 68.
            k_cache_head_dim = self.head_dim // 2 + self.head_dim // MXFP4_BLOCK_SIZE
        else:
            # head_dim bytes = 128 fp8 + 4 fp32 scale = 132.
            k_cache_head_dim = self.head_dim + self.head_dim // INDEXER_QUANT_BLOCK * 4
        self.k_cache = Ernie5_5IndexerCache(
            head_dim=k_cache_head_dim,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=cache_config,
        )
        self.indexer_op = SparseAttnIndexer(
            self.k_cache,
            INDEXER_QUANT_BLOCK,
            "ue8m0",
            config.index_topk,
            self.head_dim,
            vllm_config.model_config.max_model_len,
            get_max_prefill_buffer_size(vllm_config),
            topk_indices_buffer,
            skip_k_cache_insert=self.use_fp4_kv,
            use_fp4_cache=self.use_fp4_kv,
        )
        # Set by `attach_flashindexer_gate`, which the target model calls on its own
        # DSA layers; a draft layer keeps the placeholder and scores all heads.
        self.linear_gate = None

    def setup_fused_topk(self, vllm_config: VllmConfig) -> None:
        """Serve large prefill chunks with HALOps fused MQA logits + top-k."""
        # A FlashIndexer gate hands the logits kernel only the heads it selects.
        num_heads = (
            self.n_head
            if (self.linear_gate is None or FLASHINDEXER_MIN_KV_LEN > 0)
            else FLASHINDEXER_TOPK_HEADS
        )
        config = build_fused_topk_config(
            vllm_config,
            num_heads=num_heads,
            head_dim=self.head_dim,
            top_k=self.indexer_op.topk_tokens,
            use_fp4_kv=self.use_fp4_kv,
            kv_cache_prefix=self.k_cache.prefix,
        )
        self.k_cache.fused_topk_config = config
        if config is not None:
            warmup_fused_topk(config)
        if self.linear_gate is not None:
            warmup_flashindexer_kernels(
                self.hidden_size,
                self.n_head,
                self.head_dim,
                self.use_fp4_kv,
                self.linear_gate.weight.device,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        *,
        precomputed_kw: torch.Tensor | None = None,
        precomputed_gates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, _ = self.wq_b(qr)
        q = q.view(-1, self.n_head, self.head_dim)
        if precomputed_kw is not None:
            kw = precomputed_kw
        elif (
            _BATCH_INVARIANT_VERIFY
            and _is_sm12()
            and hidden_states.is_cuda
            and (
                hidden_states.shape[0] <= 64
                or _INVARIANT_PREFILL_MISC
                or _STRICT_PREFILL_INVARIANCE
            )
            and hidden_states.shape[1] % 64 == 0
            and self.wk_weights_proj.weight.shape[0] % 32 == 0
            and hidden_states.dtype == torch.bfloat16
            and self.wk_weights_proj.weight.dtype == torch.bfloat16
        ):
            kw = _wk_proj_batch_invariant(hidden_states, self.wk_weights_proj.weight)
        else:
            kw = self.wk_weights_proj(hidden_states)[0]
        k, weights = kw.split([self.head_dim, self.n_head], dim=-1)
        k = self.k_norm(k)

        # In place on CUDA, so no split + cat around the rope part.
        q, k = self.rotary_emb(positions, q, k)
        q = hadamard_rows(q.view(-1, self.head_dim), inplace=True)
        k = hadamard_rows(k, inplace=True)

        if self.use_fp4_kv:
            q, q_scale = self._quantize_fp4(q, k)
            # Group-32 Q scales travel with Q and cannot be folded into weights.
            # The FP4 logits kernels take FP32 weights.
            weights = weights.float() * self.weights_scale
            q_with_scale = (q, q_scale)
        else:
            q, q_scale = per_token_group_quant_fp8(
                q, INDEXER_QUANT_BLOCK, column_major_scales=False, use_ue8m0=True
            )
            q = q.view(-1, self.n_head, self.head_dim)
            weights = weights * q_scale.view(-1, self.n_head) * self.weights_scale
            q_with_scale = (q, None)
        k_input = None if self.use_fp4_kv else k
        with fused_topk_context(self.k_cache.fused_topk_config):
            if self.linear_gate is None:
                return self.indexer_op(hidden_states, q_with_scale, k_input, weights)
            # The patched prefill logits kernel reads its gate input from here.
            with flashindexer_context(
                self, hidden_states, weights, precomputed_gates=precomputed_gates
            ):
                return self.indexer_op(hidden_states, q_with_scale, k_input, weights)

    def _quantize_fp4(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Small row tiles keep decode Q from underfilling the GPU.
        q_values, q_scales, _ = downcast_to_mxfp(
            q,
            axis=-1,
            BLOCK_OUT_DIM=4 if q.shape[0] <= 1024 else 16,
            BLOCK_QUANT_DIM=self.head_dim,
        )
        metadata = get_forward_context().attn_metadata
        # Profiling has neither an allocated cache nor a real slot mapping.
        if isinstance(metadata, dict):
            cache = self.k_cache.kv_cache
            slots = metadata[self.k_cache.prefix].slot_mapping
            num_tokens = min(k.shape[0], slots.numel())
            if num_tokens:
                k_values, k_scales, _ = downcast_to_mxfp(
                    k[:num_tokens],
                    axis=-1,
                    BLOCK_OUT_DIM=min(triton.next_power_of_2(num_tokens), 32),
                    BLOCK_QUANT_DIM=self.head_dim,
                )
                _store_indexer_fp4[(num_tokens,)](
                    k_values,
                    k_scales,
                    cache,
                    slots,
                    k_values.stride(0),
                    k_scales.stride(0),
                    cache.stride(0),
                    PAGE_SIZE=cache.shape[1],
                    VALUE_BYTES=self.head_dim // 2,
                    SCALE_BYTES=self.head_dim // MXFP4_BLOCK_SIZE,
                    num_warps=1,
                )
        return (
            q_values.view(-1, self.n_head, self.head_dim // 2),
            q_scales.view(torch.int32).view(-1, self.n_head),
        )

    def insert_k_only(self, k: torch.Tensor, positions: torch.Tensor) -> None:
        """Populate indexer K cache for all tokens without scoring queries."""
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list) and metadata:
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return
        idx_meta = metadata.get(self.k_cache.prefix)
        if idx_meta is None:
            return
        k = self.k_norm(k)
        dummy_q = torch.empty(
            (k.shape[0], 1, self.head_dim), dtype=k.dtype, device=k.device
        )
        _, k = self.rotary_emb(positions, dummy_q, k)
        k = hadamard_rows(k, inplace=True)
        slots = idx_meta.slot_mapping
        num_tokens = min(k.shape[0], slots.numel())
        if num_tokens <= 0:
            return
        if self.use_fp4_kv:
            cache = self.k_cache.kv_cache
            k_values, k_scales, _ = downcast_to_mxfp(
                k[:num_tokens],
                axis=-1,
                BLOCK_OUT_DIM=min(triton.next_power_of_2(num_tokens), 32),
                BLOCK_QUANT_DIM=self.head_dim,
            )
            _store_indexer_fp4[(num_tokens,)](
                k_values,
                k_scales,
                cache,
                slots,
                k_values.stride(0),
                k_scales.stride(0),
                cache.stride(0),
                PAGE_SIZE=cache.shape[1],
                VALUE_BYTES=self.head_dim // 2,
                SCALE_BYTES=self.head_dim // MXFP4_BLOCK_SIZE,
                num_warps=1,
            )
        else:
            from vllm import _custom_ops as ops

            ops.indexer_k_quant_and_cache(
                k[:num_tokens],
                self.k_cache.kv_cache,
                slots[:num_tokens],
                INDEXER_QUANT_BLOCK,
                "ue8m0",
            )

    def forward_tail_only(
        self,
        hidden_k: torch.Tensor,
        qr_k: torch.Tensor,
        pos_k: torch.Tensor,
        weights_k: torch.Tensor,
        kept_tuple: tuple[int, ...],
        precomputed_gates_k: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run indexer Q/MQA-logits/top-k on only the ``K`` kept tail rows."""
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers import sparse_attn_indexer as sai
        from vllm.v1.worker.workspace import current_workspace_manager

        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list) and metadata:
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        idx_meta = metadata.get(self.k_cache.prefix)
        if idx_meta is None or idx_meta.prefill is None or idx_meta.num_decodes > 0:
            return None
        if self.indexer_op.dcp_world_size > 1 or self.indexer_op.use_pcp:
            return None

        k_rows = len(kept_tuple)
        dev = qr_k.device
        topk_tokens = self.indexer_op.topk_tokens
        topk_out = torch.full((k_rows, topk_tokens), -1, dtype=torch.int32, device=dev)
        if k_rows == 0:
            return topk_out

        q, _ = self.wq_b(qr_k)
        q = q.view(k_rows, self.n_head, self.head_dim)
        dummy_k = torch.empty((k_rows, self.head_dim), dtype=q.dtype, device=dev)
        q, _ = self.rotary_emb(pos_k, q, dummy_k)
        q = hadamard_rows(q.view(-1, self.head_dim), inplace=True)

        if self.use_fp4_kv:
            q_values, q_scales, _ = downcast_to_mxfp(
                q,
                axis=-1,
                BLOCK_OUT_DIM=4 if k_rows <= 1024 else 16,
                BLOCK_QUANT_DIM=self.head_dim,
            )
            q_cast = q_values.view(k_rows, self.n_head, self.head_dim // 2).view(
                torch.int8
            )
            q_scale_t: torch.Tensor | None = q_scales.view(torch.int32).view(
                k_rows, self.n_head
            )
            weights_f = weights_k.float() * self.weights_scale
        else:
            q_fp8, q_sc = per_token_group_quant_fp8(
                q, INDEXER_QUANT_BLOCK, column_major_scales=False, use_ue8m0=True
            )
            q_cast = q_fp8.view(k_rows, self.n_head, self.head_dim)
            q_scale_t = None
            weights_f = weights_k * q_sc.view(k_rows, self.n_head) * self.weights_scale

        workspace_manager = current_workspace_manager()
        fp8_dtype = current_platform.fp8_dtype()
        values_spec, scales_spec = sai._gather_workspace_shapes(
            self.indexer_op.max_total_seq_len,
            self.head_dim,
            fp8_dtype,
            self.use_fp4_kv,
        )
        k_quant_full, k_scale_full = workspace_manager.get_simultaneous(
            values_spec, scales_spec
        )
        kv_cache = self.k_cache.kv_cache

        last_gathered_bt = None
        for chunk in idx_meta.prefill.chunks:
            t_start = int(chunk.token_start)
            t_end = int(chunk.token_end)
            sel_out: list[int] = []
            sel_loc: list[int] = []
            for out_i, orig_t in enumerate(kept_tuple):
                if t_start <= orig_t < t_end:
                    sel_out.append(out_i)
                    sel_loc.append(orig_t - t_start)
            if not sel_out:
                continue
            if chunk.local_total_seq_lens == 0:
                continue
            assert chunk.local_cu_seq_lens is not None
            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            if not chunk.skip_kv_gather or last_gathered_bt is not chunk.block_table:
                ops.cp_gather_indexer_k_quant_cache(
                    kv_cache,
                    k_quant,
                    k_scale,
                    chunk.block_table,
                    chunk.local_cu_seq_lens,
                )
                last_gathered_bt = chunk.block_table
            if self.use_fp4_kv:
                k_quant_cast = k_quant.view(torch.int8)
                k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
            else:
                k_quant_cast = k_quant
                k_scale_cast = k_scale.view(torch.float32).squeeze(-1)

            out_idx_t = torch.tensor(sel_out, dtype=torch.int64, device=dev)
            loc_idx_t = torch.tensor(sel_loc, dtype=torch.int64, device=dev)
            q_sub = q_cast[out_idx_t].contiguous()
            q_sc_sub = (
                q_scale_t[out_idx_t].contiguous() if q_scale_t is not None else None
            )
            w_sub = weights_f[out_idx_t].contiguous()
            ks_sub = chunk.cu_seqlen_ks[loc_idx_t].contiguous()
            ke_sub = chunk.cu_seqlen_ke[loc_idx_t].contiguous()

            if self.linear_gate is None:
                logits = sai.fp8_fp4_mqa_logits(
                    (q_sub, q_sc_sub),
                    (k_quant_cast, k_scale_cast),
                    w_sub,
                    ks_sub,
                    ke_sub,
                    clean_logits=False,
                )
            else:
                gates_sub = (
                    precomputed_gates_k[out_idx_t].contiguous()
                    if precomputed_gates_k is not None
                    else None
                )
                with flashindexer_context(
                    self,
                    hidden_k[out_idx_t].contiguous(),
                    w_sub,
                    precomputed_gates=gates_sub,
                ):
                    logits = sai.fp8_fp4_mqa_logits(
                        (q_sub, q_sc_sub),
                        (k_quant_cast, k_scale_cast),
                        w_sub,
                        ks_sub,
                        ke_sub,
                        clean_logits=False,
                    )

            sub_topk = torch.full(
                (len(sel_out), topk_tokens), -1, dtype=torch.int32, device=dev
            )
            ops.top_k_per_row_prefill(
                logits,
                ks_sub,
                ke_sub,
                sub_topk,
                len(sel_out),
                logits.stride(0),
                logits.stride(1),
                topk_tokens,
            )
            topk_out[out_idx_t] = sub_topk
        return topk_out


_warmed_c128_compress_devices: set[int] = set()


def _warmup_c128_compress_blocks_kernel() -> None:
    if not current_platform.is_cuda():
        return
    dev_idx = torch.cuda.current_device()
    if dev_idx in _warmed_c128_compress_devices:
        return
    _warmed_c128_compress_devices.add(dev_idx)
    dev = torch.device("cuda", dev_idx)
    kvs = torch.zeros((128, 1024), dtype=torch.float32, device=dev)
    ape = torch.zeros((128, 512), dtype=torch.float32, device=dev)
    out = torch.empty((1, 512), dtype=torch.float32, device=dev)
    _c128_compress_blocks_kernel[(1, 16)](
        kvs,
        ape,
        out,
        kvs.stride(0),
        COL_BLOCK=32,
        RCP_LN2=1.4426950408889634,
        num_warps=4,
    )
    torch.cuda.synchronize(dev)


def setup_fused_topk(model: nn.Module) -> None:
    """Set up every indexer's fused top-k; call once its weights are loaded."""
    vllm_config = get_current_vllm_config()
    for module in model.modules():
        if isinstance(module, Ernie5_5Indexer):
            module.setup_fused_topk(vllm_config)
    _warmup_c128_compress_blocks_kernel()


class Ernie5_5MLAAttention(MLAAttention):
    """Sparse MLA layer whose KV cache uses the DSA page size."""

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return _dsa_page_spec(super().get_kv_cache_spec(vllm_config), vllm_config)


def _check_sink_backend(head_size: int, kv_cache_dtype: str) -> None:
    capability = current_platform.get_device_capability()
    if capability is None:
        raise RuntimeError("ERNIE 5.5 DSA needs a known CUDA device capability.")
    invalid_reasons = _dsa_backend_cls().validate_configuration(
        head_size=head_size,
        dtype=torch.get_default_dtype(),
        kv_cache_dtype=cast(CacheDType, kv_cache_dtype),
        block_size=DSA_BLOCK_SIZE,
        use_mla=True,
        has_sink=True,
        use_sparse=True,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=capability,
        attn_type=AttentionType.DECODER,
    )
    if invalid_reasons:
        raise RuntimeError(
            "ERNIE 5.5 DSA needs a sink-capable sparse MLA backend: "
            + ", ".join(invalid_reasons)
        )


class Ernie5_5DSAAttention(nn.Module):
    """MLA layer with a DSA indexer, attention sink, VHA and an output gate."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        swa_topk_buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        _check_attn_tp(config)
        quant_config = vllm_config.quant_config
        # MLAAttention may canonicalize the dtype on the config it is given.
        cache_config = copy.copy(vllm_config.cache_config)
        self.num_heads = config.mla_num_heads
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.q_lora_rank = config.mla_q_lora_rank
        self.kv_lora_rank = config.mla_kv_lora_rank
        self.qk_nope_head_dim = config.mla_qk_nope_head_dim
        self.qk_rope_head_dim = config.mla_qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.mla_v_head_dim
        self.window = config.sliding_window

        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
            disable_tp=True,
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        # Named like the HCA output projection so one mapper rule covers both.
        self.wo_b = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wo_b",
        )
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self._fused_wo_b = GatedDeepGemmLinear.wrap(self.wo_b)
        self.vha = VHAPostMix(self.num_heads)
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=config.mla_rope_parameters,
        )
        self.attn_sink = nn.Parameter(
            torch.empty(self.num_local_heads, dtype=torch.float32), requires_grad=False
        )

        _check_sink_backend(
            self.kv_lora_rank + self.qk_rope_head_dim, cache_config.cache_dtype
        )
        # The dense MLA prefill backends cannot apply the sink.
        get_current_vllm_config().attention_config.sparse_mla_force_mqa = True

        self.indexer = Ernie5_5Indexer(
            vllm_config,
            config,
            quant_config,
            cache_config,
            topk_indices_buffer,
            swa_topk_buffer,
            prefix=f"{prefix}.indexer",
        )
        self.mla_attn = Ernie5_5MLAAttention(
            num_heads=self.num_local_heads,
            scale=self.qk_head_dim**-0.5,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            kv_b_proj=self.kv_b_proj,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_backend=_dsa_backend_cls(),
            use_sparse=True,
            indexer=self.indexer,
            topk_indices_buffer=swa_topk_buffer,
            sinks=self.attn_sink,
        )

    def prepare_merged_qb_ogate(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, int, bool] | None:
        cached = getattr(self, "_merged_qb_ogate", None)
        if cached is not None:
            return cached if cached else None
        qb_l = self.q_b_proj
        og_l = self.o_gate
        qb_qm = getattr(qb_l.quant_method, "prefill_fp8", qb_l.quant_method)
        og_qm = getattr(og_l.quant_method, "prefill_fp8", og_l.quant_method)
        res: tuple[torch.Tensor, torch.Tensor, int, bool] | bool = False
        if (
            hasattr(qb_qm, "fp8_linear")
            and hasattr(og_qm, "fp8_linear")
            and getattr(qb_l, "bias", None) is None
            and getattr(og_l, "bias", None) is None
        ):
            k_qb = qb_qm.fp8_linear
            k_og = og_qm.fp8_linear
            p_qb = k_qb._get_layer_params(qb_l)
            p_og = k_og._get_layer_params(og_l)
            if (
                k_qb.use_deep_gemm_e8m0 == k_og.use_deep_gemm_e8m0
                and p_qb.weight.dtype == torch.float8_e4m3fn
                and p_og.weight.dtype == torch.float8_e4m3fn
                and p_qb.block_scale.dtype == p_og.block_scale.dtype
                and p_qb.weight.shape[1] == p_og.weight.shape[1]
                and p_qb.weight.shape[0] % 128 == 0
                and p_og.weight.shape[0] % 128 == 0
            ):
                qb_n = p_qb.weight.shape[0]
                w_cat = torch.cat((p_qb.weight, p_og.weight), dim=0).contiguous()
                s_cat = torch.cat((p_qb.block_scale, p_og.block_scale), dim=0)
                s_cat = (
                    s_cat.T.contiguous().T
                    if p_qb.block_scale.stride(0) == 1
                    else s_cat.contiguous()
                )
                qb_l.weight.data = w_cat[:qb_n]
                if hasattr(qb_l, "tilelang_weight"):
                    qb_l.tilelang_weight = qb_l.weight
                og_l.weight.data = w_cat[qb_n:]
                if hasattr(og_l, "tilelang_weight"):
                    og_l.tilelang_weight = og_l.weight
                res = (
                    w_cat,
                    s_cat,
                    qb_n,
                    k_qb.use_deep_gemm_e8m0,
                )
        self._merged_qb_ogate = res
        return res if res else None

    def _get_merged_qb_ogate(
        self, sp: Any
    ) -> tuple[torch.Tensor, torch.Tensor, int, bool] | None:
        return self.prepare_merged_qb_ogate()

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from .sp_prefill import (
            apply_fp8_linear_into,
            can_use_prequant_fp8,
            current_sp,
            prequant_fp8_context,
        )

        sp = current_sp()
        precomputed_kw = None
        precomputed_gates = None
        dsa_dbo_done = False
        if (
            sp is not None
            and hidden_states.dtype == torch.bfloat16
            and can_use_prequant_fp8(self.fused_qkv_a_proj)
            and can_use_prequant_fp8(self.q_b_proj)
            and can_use_prequant_fp8(self.o_gate)
        ):
            from .flashindexer import (
                flashindexer_precompute_gates,
                flashindexer_should_run_step,
            )

            kw_local, _ = self.indexer.wk_weights_proj(hidden_states)
            kw_i32 = kw_local.contiguous().view(torch.int32)
            use_fi_gates = flashindexer_should_run_step(self.indexer)
            if use_fi_gates:
                gates_local = flashindexer_precompute_gates(
                    hidden_states, self.indexer.linear_gate.weight
                )
                extra_local = torch.cat((kw_i32, gates_local.view(torch.int32)), dim=-1)
            else:
                extra_local = kw_i32
            dbo = sp.start_gather_fp8_dbo(hidden_states, extra=extra_local)
            if dbo is not None:
                from .sp_prefill import rmsnorm_bf16_and_fp8_quant_deepgemm

                gh, q_mine, s_mine, my_sl, peer_sl = dbo
                num_tokens = sp.num_tokens
                dev = hidden_states.device
                q_c = torch.empty(
                    (num_tokens, self.q_lora_rank), dtype=torch.bfloat16, device=dev
                )
                kv_c = torch.empty(
                    (num_tokens, self.kv_lora_rank),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                k_pe = torch.empty(
                    (num_tokens, self.qk_rope_head_dim),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                hmerge = self._get_merged_qb_ogate(sp)
                if hmerge is not None:
                    w_cat, s_cat, qb_n, use_e8 = hmerge
                    both_full = torch.empty(
                        (num_tokens, w_cat.shape[0]),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    q_flat = both_full[:, :qb_n]
                    gate = both_full[:, qb_n:]
                else:
                    both_full = None
                    gate = torch.empty(
                        (num_tokens, self.o_gate.weight.shape[0]),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    q_flat = torch.empty(
                        (num_tokens, self.q_b_proj.weight.shape[0]),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                with prequant_fp8_context(q_mine, s_mine):
                    qkv_mine, _ = self.fused_qkv_a_proj(q_mine)
                qc_in_m, kvl_m = qkv_mine.split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
                kv_c[my_sl].copy_(kvl_m[:, : self.kv_lora_rank])
                k_pe[my_sl].copy_(kvl_m[:, self.kv_lora_rank :])
                qc_q_m, qc_s_m = rmsnorm_bf16_and_fp8_quant_deepgemm(
                    qc_in_m,
                    q_c[my_sl],
                    self.q_a_layernorm.weight,
                    self.q_a_layernorm.variance_epsilon,
                )
                if hmerge is not None:
                    assert both_full is not None
                    torch.ops.vllm.fp8_gemm_nt_op(
                        qc_q_m, qc_s_m, w_cat, s_cat, both_full[my_sl], use_e8
                    )
                else:
                    apply_fp8_linear_into(
                        self.q_b_proj, qc_q_m, q_flat[my_sl], scale=qc_s_m
                    )

                q_peer, s_peer, extra_full = sp.finish_gather_fp8_dbo(gh)
                with prequant_fp8_context(q_peer, s_peer):
                    qkv_p, _ = self.fused_qkv_a_proj(q_peer)
                qc_in_p, kvl_p = qkv_p.split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
                kv_c[peer_sl].copy_(kvl_p[:, : self.kv_lora_rank])
                k_pe[peer_sl].copy_(kvl_p[:, self.kv_lora_rank :])
                qc_q_p, qc_s_p = rmsnorm_bf16_and_fp8_quant_deepgemm(
                    qc_in_p,
                    q_c[peer_sl],
                    self.q_a_layernorm.weight,
                    self.q_a_layernorm.variance_epsilon,
                )
                if hmerge is not None:
                    assert both_full is not None
                    torch.ops.vllm.fp8_gemm_nt_op(
                        qc_q_p, qc_s_p, w_cat, s_cat, both_full[peer_sl], use_e8
                    )

                    def _compute_dsa_gate() -> None:
                        pass
                else:
                    apply_fp8_linear_into(
                        self.q_b_proj, qc_q_p, q_flat[peer_sl], scale=qc_s_p
                    )

                    def _compute_dsa_gate() -> None:
                        apply_fp8_linear_into(
                            self.o_gate, qc_q_m, gate[my_sl], scale=qc_s_m
                        )
                        apply_fp8_linear_into(
                            self.o_gate, qc_q_p, gate[peer_sl], scale=qc_s_p
                        )

                kw_i32_w = (self.indexer.head_dim + self.indexer.n_head) // 2
                precomputed_kw = extra_full[:, :kw_i32_w].contiguous().view(torch.bfloat16)
                if use_fi_gates:
                    precomputed_gates = (
                        extra_full[:, kw_i32_w:].contiguous().view(torch.float32)
                    )
                q = q_flat.unflatten(-1, (self.num_local_heads, self.qk_head_dim))
                indexer_hidden = q_c
                dsa_dbo_done = True
        elif (
            sp is not None
            and hidden_states.dtype == torch.bfloat16
            and can_use_prequant_fp8(self.q_b_proj)
            and can_use_prequant_fp8(self.o_gate)
        ):
            # BF16 fused_qkv_a_proj (2112 % 128 == 64): run fused_qkv_a_proj +
            # wk_weights_proj + linear_gate on local L rows (halving cuBLAS GEMM!)
            # and overlap 0-SM BF16 RDMA gather with Own-Half q_a_layernorm + q_b_proj!
            from .flashindexer import (
                flashindexer_precompute_gates,
                flashindexer_should_run_step,
            )
            from .sp_prefill import rmsnorm_bf16_and_fp8_quant_deepgemm

            qkv_local, _ = self.fused_qkv_a_proj(hidden_states)
            kw_local, _ = self.indexer.wk_weights_proj(hidden_states)
            qkv_w = qkv_local.shape[-1]
            kw_w = kw_local.shape[-1]
            if flashindexer_should_run_step(self.indexer):
                gates_local = flashindexer_precompute_gates(
                    hidden_states, self.indexer.linear_gate.weight
                )
                gates_bf16 = gates_local.contiguous().view(torch.bfloat16)
                pack_local = torch.cat((qkv_local, kw_local, gates_bf16), dim=-1)
            else:
                gates_local = None
                pack_local = torch.cat((qkv_local, kw_local), dim=-1)

            dbo_bf16 = sp.start_gather_bf16_dbo(pack_local)
            if dbo_bf16 is not None:
                gh_b, pack_mine, my_sl, peer_sl = dbo_bf16
                num_tokens = sp.num_tokens
                dev = hidden_states.device
                q_c = torch.empty(
                    (num_tokens, self.q_lora_rank), dtype=torch.bfloat16, device=dev
                )
                kv_c = torch.empty(
                    (num_tokens, self.kv_lora_rank),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                k_pe = torch.empty(
                    (num_tokens, self.qk_rope_head_dim),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                precomputed_kw = torch.empty(
                    (num_tokens, kw_w), dtype=torch.bfloat16, device=dev
                )
                if gates_local is not None:
                    precomputed_gates = torch.empty(
                        (num_tokens, gates_local.shape[-1]),
                        dtype=torch.float32,
                        device=dev,
                    )

                hmerge_b = self._get_merged_qb_ogate(sp)
                if hmerge_b is not None:
                    w_cat, s_cat, qb_n, use_e8 = hmerge_b
                    both_full_b = torch.empty(
                        (num_tokens, w_cat.shape[0]),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    q_flat = both_full_b[:, :qb_n]
                    gate = both_full_b[:, qb_n:]
                else:
                    both_full_b = None
                    gate = torch.empty(
                        (num_tokens, self.o_gate.weight.shape[0]),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    q_flat = torch.empty(
                        (num_tokens, self.q_b_proj.weight.shape[0]),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                # Overlap Own-Half norm + q_b_proj (1.10 ms) with 0-SM RDMA gather (0.80 ms)
                qkv_m = pack_mine[:, :qkv_w]
                precomputed_kw[my_sl].copy_(pack_mine[:, qkv_w : qkv_w + kw_w])
                if precomputed_gates is not None:
                    precomputed_gates[my_sl].copy_(
                        pack_mine[:, qkv_w + kw_w :].contiguous().view(torch.float32)
                    )
                qc_in_m, kvl_m = qkv_m.split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
                kv_c[my_sl].copy_(kvl_m[:, : self.kv_lora_rank])
                k_pe[my_sl].copy_(kvl_m[:, self.kv_lora_rank :])
                qc_q_m, qc_s_m = rmsnorm_bf16_and_fp8_quant_deepgemm(
                    qc_in_m,
                    q_c[my_sl],
                    self.q_a_layernorm.weight,
                    self.q_a_layernorm.variance_epsilon,
                )
                if hmerge_b is not None:
                    assert both_full_b is not None
                    torch.ops.vllm.fp8_gemm_nt_op(
                        qc_q_m, qc_s_m, w_cat, s_cat, both_full_b[my_sl], use_e8
                    )
                else:
                    apply_fp8_linear_into(
                        self.q_b_proj, qc_q_m, q_flat[my_sl], scale=qc_s_m
                    )

                pack_peer = sp.finish_gather_bf16_dbo(gh_b)
                qkv_p = pack_peer[:, :qkv_w]
                precomputed_kw[peer_sl].copy_(pack_peer[:, qkv_w : qkv_w + kw_w])
                if precomputed_gates is not None:
                    precomputed_gates[peer_sl].copy_(
                        pack_peer[:, qkv_w + kw_w :].contiguous().view(torch.float32)
                    )
                qc_in_p, kvl_p = qkv_p.split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
                kv_c[peer_sl].copy_(kvl_p[:, : self.kv_lora_rank])
                k_pe[peer_sl].copy_(kvl_p[:, self.kv_lora_rank :])
                qc_q_p, qc_s_p = rmsnorm_bf16_and_fp8_quant_deepgemm(
                    qc_in_p,
                    q_c[peer_sl],
                    self.q_a_layernorm.weight,
                    self.q_a_layernorm.variance_epsilon,
                )
                if hmerge_b is not None:
                    assert both_full_b is not None
                    torch.ops.vllm.fp8_gemm_nt_op(
                        qc_q_p, qc_s_p, w_cat, s_cat, both_full_b[peer_sl], use_e8
                    )

                    def _compute_dsa_gate() -> None:
                        pass
                else:
                    apply_fp8_linear_into(
                        self.q_b_proj, qc_q_p, q_flat[peer_sl], scale=qc_s_p
                    )

                    def _compute_dsa_gate() -> None:
                        apply_fp8_linear_into(
                            self.o_gate, qc_q_m, gate[my_sl], scale=qc_s_m
                        )
                        apply_fp8_linear_into(
                            self.o_gate, qc_q_p, gate[peer_sl], scale=qc_s_p
                        )

                q = q_flat.unflatten(-1, (self.num_local_heads, self.qk_head_dim))
                indexer_hidden = q_c
                dsa_dbo_done = True

        if not dsa_dbo_done:
            if sp is not None:
                hidden_states = sp.gather(hidden_states)
            num_tokens = hidden_states.shape[0]
            indexer_hidden = hidden_states
            q_c, kv_lora = self.fused_qkv_a_proj(hidden_states)[0].split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1
            )
            q_c = self.q_a_layernorm(q_c)
            use_tl_qc_cast = (
                0 < num_tokens <= 128
                or _STRICT_PREFILL_INVARIANCE
                or (sp is None and _INVARIANT_PREFILL_DENSE)
            )
            if (
                num_tokens > 128
                and not use_tl_qc_cast
                and q_c.dtype == torch.bfloat16
                and can_use_prequant_fp8(self.q_b_proj)
                and can_use_prequant_fp8(self.o_gate)
            ):
                from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                    per_token_group_quant_fp8_packed_for_deepgemm,
                )

                qc_q, qc_s = per_token_group_quant_fp8_packed_for_deepgemm(
                    q_c.contiguous(), 128, use_ue8m0=True
                )
                with prequant_fp8_context(qc_q, qc_s):
                    gate = self.o_gate(qc_q)
                    q = self.q_b_proj(qc_q)[0].view(
                        -1, self.num_local_heads, self.qk_head_dim
                    )
            elif (
                sp is None
                and num_tokens > 0
                and use_tl_qc_cast
                and q_c.ndim == 2
                and q_c.dtype == torch.bfloat16
                and getattr(self.q_b_proj, "tilelang_groups", 0) == 1
                and getattr(self.o_gate, "tilelang_groups", 0) == 1
            ):
                from vllm.models.deepseek_v4_1.tilelang.linear import (
                    cast_mxfp8,
                    provide_mxfp8,
                )

                qc_2d = q_c if q_c.is_contiguous() else q_c.contiguous()
                with provide_mxfp8(cast_mxfp8(qc_2d)):
                    gate = self.o_gate(qc_2d)
                    q = self.q_b_proj(qc_2d)[0].view(
                        -1, self.num_local_heads, self.qk_head_dim
                    )
            else:
                gate = self.o_gate(q_c)
                q = self.q_b_proj(q_c)[0].view(
                    -1, self.num_local_heads, self.qk_head_dim
                )
            kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        if kv_c.is_cuda and kv_c.dtype == torch.bfloat16:
            from vllm import _custom_ops as ops

            kv_c_contig = kv_c if kv_c.is_contiguous() else kv_c.contiguous()
            kv_c_normed = torch.empty_like(kv_c_contig)
            ops.rms_norm(
                kv_c_normed,
                kv_c_contig,
                self.kv_a_layernorm.weight,
                self.kv_a_layernorm.variance_epsilon,
            )
        else:
            kv_c_normed = self.kv_a_layernorm(kv_c)
        q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
            positions, q[..., self.qk_nope_head_dim :], k_pe.unsqueeze(1)
        )

        if sp is not None:
            # SP prefill never runs inside CUDA graph capture: call mla_attn
            # directly to eliminate the 262 MB buffer allocation + 524 MB copy.
            self.indexer(
                indexer_hidden,
                q_c,
                positions,
                precomputed_kw=precomputed_kw,
                precomputed_gates=precomputed_gates,
            )
            ctx_meta = get_forward_context().attn_metadata
            idx_meta = (
                ctx_meta.get(self.indexer.k_cache.prefix)
                if isinstance(ctx_meta, dict)
                else None
            )
            merge_swa_topk(
                self.indexer.indexer_op.topk_indices_buffer[:num_tokens],
                self.indexer.topk_indices_buffer[:num_tokens],
                positions[:num_tokens],
                self.window,
                tree_mask=getattr(idx_meta, "tree_mask", None),
            )
            self.mla_attn.impl.record_logical_topk_ready()  # type: ignore[attr-defined]
            attn_out = self.mla_attn(
                q,
                kv_c_normed,
                k_pe,
                output_shape=(num_tokens, self.num_local_heads * self.v_head_dim),
            )
        else:
            attn_out = torch.empty(
                (num_tokens, self.num_local_heads * self.v_head_dim),
                dtype=q_c.dtype,
                device=q_c.device,
            )
            self._indexer_and_attn(
                indexer_hidden,
                q_c,
                positions,
                q,
                kv_c_normed,
                k_pe,
                attn_out,
                precomputed_kw=precomputed_kw,
                precomputed_gates=precomputed_gates,
            )

        if dsa_dbo_done:
            from .sp_prefill import get_sp_async_roce

            ch = get_sp_async_roce()
            o_3d = attn_out.view(num_tokens, self.num_local_heads, self.v_head_dim)
            rank_vha = self.vha.U.shape[1]
            L = sp.local_rows  # type: ignore[union-attr]
            T = sp.num_tokens  # type: ignore[union-attr]
            s0 = L
            s1 = T - L
            my_rows = s0 if sp.rank == 0 else s1  # type: ignore[union-attr]
            peer_rows = s1 if sp.rank == 0 else s0  # type: ignore[union-attr]
            if (
                ch is not None
                and ch.inflight_seq is None
                and self._fused_wo_b is not None
                and self.vha.tp_size == 2
                and self.v_head_dim == 256
                and self.num_local_heads == 32
                and my_rows > 64
                and peer_rows > 64
                and o_3d.stride(2) == 1
                and 0 < T * rank_vha * 264 <= ch.slot_bytes
            ):
                tpc = 2
                fp8_max = torch.finfo(torch.float8_e4m3fn).max
                # 1) 1-Shot 0-SM RDMA VHA across ALL T tokens (32.3 MiB <= 72 MiB!)
                seq_v, recv_av, vha_bv = _vha_ut_only_send_slot(
                    ch,
                    o_3d,
                    self.vha._u_t_bf16,
                    T,
                    self.num_local_heads,
                    rank_vha,
                    fp8_max,
                    tpc=tpc,
                    head_dim=256,
                )
                # 2) Overlap full o_gate (1.18 ms) behind 1-shot VHA wire (0.78 ms)!
                _compute_dsa_gate()  # type: ignore[possibly-undefined]
                rqv_arg, rscv_arg = _vha_wait_and_stage_recv(
                    ch,
                    seq_v,
                    recv_av,
                    vha_bv,
                    T,
                    rank_vha,
                    o_3d.device,
                    scratch_idx=0,
                    head_dim=256,
                )
                hid_wob = self.num_local_heads * 256
                n_packs = hid_wob // 512
                peer_start = s0 if sp.rank == 0 else 0  # type: ignore[union-attr]
                my_start = 0 if sp.rank == 0 else s0  # type: ignore[union-attr]
                o_peer_sl = o_3d[peer_start : peer_start + peer_rows]
                gate_peer_sl = gate[peer_start : peer_start + peer_rows]
                al_p = peer_rows
                del al_p
                q_wp = torch.empty(
                    (peer_rows, hid_wob), dtype=torch.float8_e4m3fn, device=o_3d.device
                )
                s_wp = _alloc_tma_scale(peer_rows, n_packs, o_3d.device)
                # 3) Fused VHA + sigmoid(gate) + FP8 quant on Peer slice first
                _vha_tp2_fp8_gated_quant_hd256_noz_kernel[(triton.cdiv(peer_rows, tpc),)](
                    o_peer_sl,
                    self.vha._u_t_bf16,
                    self.vha._v_bf16,
                    rqv_arg,
                    rscv_arg,
                    gate_peer_sl,
                    q_wp,
                    s_wp,
                    peer_rows,
                    peer_start,
                    T,
                    o_peer_sl.stride(0),
                    o_peer_sl.stride(1),
                    gate_peer_sl.stride(0),
                    s_wp.stride(1),
                    NUM_HEADS=32,
                    RANK=rank_vha,
                    FP8_MAX=fp8_max,
                    TOKENS_PER_CTA=tpc,
                    num_warps=4,
                )

                def _prep_dsa_mine():
                    o_my_sl = o_3d[my_start : my_start + my_rows]
                    gate_my_sl = gate[my_start : my_start + my_rows]
                    q_wm = torch.empty(
                        (my_rows, hid_wob),
                        dtype=torch.float8_e4m3fn,
                        device=o_3d.device,
                    )
                    s_wm = _alloc_tma_scale(my_rows, n_packs, o_3d.device)
                    _vha_tp2_fp8_gated_quant_hd256_noz_kernel[
                        (triton.cdiv(my_rows, tpc),)
                    ](
                        o_my_sl,
                        self.vha._u_t_bf16,
                        self.vha._v_bf16,
                        rqv_arg,
                        rscv_arg,
                        gate_my_sl,
                        q_wm,
                        s_wm,
                        my_rows,
                        my_start,
                        T,
                        o_my_sl.stride(0),
                        o_my_sl.stride(1),
                        gate_my_sl.stride(0),
                        s_wm.stride(1),
                        NUM_HEADS=32,
                        RANK=rank_vha,
                        FP8_MAX=fp8_max,
                        TOKENS_PER_CTA=tpc,
                        num_warps=4,
                    )
                    return q_wm, s_wm

                # 4) Peer-first 0-SM RS for wo_b: Own-Half VHA + gated quant + wo_b
                # all execute behind wo_b RDMA wire!
                res_dbo = sp.peer_first_fp8_linear_rs_dbo(  # type: ignore[union-attr]
                    self.wo_b,
                    q_wp,
                    s_wp,
                    q_wp,
                    s_wp,
                    mine_prep_fn=_prep_dsa_mine,
                )
                if res_dbo is not None:
                    return res_dbo
            if (
                ch is not None
                and ch.inflight_seq is None
                and self._fused_wo_b is not None
                and self.vha.tp_size == 2
                and self.v_head_dim == 512
                and my_rows > 64
                and peer_rows > 64
                and o_3d.stride(2) == 1
                and 0 < s0 * rank_vha * 528 <= ch.slot_bytes
                and 0 < s1 * rank_vha * 528 <= ch.slot_bytes
            ):
                tpc = 4
                fp8_max = torch.finfo(torch.float8_e4m3fn).max
                o_0 = o_3d[:s0]
                o_1 = o_3d[s0:T]
                # 1) Start Slice-0 0-SM RDMA VHA (seq0, <= 64.6 MiB @ 8K)
                seq_v0, recv_a0, vha_b0 = _vha_ut_only_send_slot(
                    ch,
                    o_0,
                    self.vha._u_t_bf16,
                    s0,
                    self.num_local_heads,
                    rank_vha,
                    fp8_max,
                    tpc,
                )
                # 2) Overlap both halves of o_gate behind Slice-0 VHA wire!
                _compute_dsa_gate()  # type: ignore[possibly-undefined]
                recv_q0, recv_sc0 = _vha_wait_and_stage_recv(
                    ch,
                    seq_v0,
                    recv_a0,
                    vha_b0,
                    s0,
                    rank_vha,
                    o_3d.device,
                    scratch_idx=0,
                )

                # 3) Start Slice-1 0-SM RDMA VHA (seq1) BEFORE Slice-0 gated quant!
                seq_v1, recv_a1, vha_b1 = _vha_ut_only_send_slot(
                    ch,
                    o_1,
                    self.vha._u_t_bf16,
                    s1,
                    self.num_local_heads,
                    rank_vha,
                    fp8_max,
                    tpc,
                )

                hid_wob = self.num_local_heads * self.v_head_dim
                q_s0 = torch.empty(
                    (s0, hid_wob), dtype=torch.float8_e4m3fn, device=o_3d.device
                )
                s_s0 = _alloc_tma_scale(s0, self.num_local_heads, o_3d.device)
                # 4) Overlap Slice-0 VHA + sigmoid(gate) + FP8 quant behind seq1!
                _vha_tp2_fp8_gated_quant_noz_kernel[(triton.cdiv(s0, tpc),)](
                    o_0,
                    self.vha._u_t_bf16,
                    self.vha._v_bf16,
                    recv_q0,
                    recv_sc0,
                    gate[:s0],
                    q_s0,
                    s_s0,
                    s0,
                    o_0.stride(0),
                    o_0.stride(1),
                    gate.stride(0),
                    s_s0.stride(1),
                    NUM_HEADS=self.num_local_heads,
                    RANK=rank_vha,
                    HEAD_DIM=self.v_head_dim,
                    FP8_MAX=fp8_max,
                    TOKENS_PER_CTA=tpc,
                    num_warps=4,
                )

                # 5) Complete seq1 and run Slice-1 VHA + sigmoid(gate) + FP8 quant
                recv_q1, recv_sc1 = _vha_wait_and_stage_recv(
                    ch,
                    seq_v1,
                    recv_a1,
                    vha_b1,
                    s1,
                    rank_vha,
                    o_3d.device,
                    scratch_idx=1,
                )
                q_s1 = torch.empty(
                    (s1, hid_wob), dtype=torch.float8_e4m3fn, device=o_3d.device
                )
                s_s1 = _alloc_tma_scale(s1, self.num_local_heads, o_3d.device)
                _vha_tp2_fp8_gated_quant_noz_kernel[(triton.cdiv(s1, tpc),)](
                    o_1,
                    self.vha._u_t_bf16,
                    self.vha._v_bf16,
                    recv_q1,
                    recv_sc1,
                    gate[s0:T],
                    q_s1,
                    s_s1,
                    s1,
                    o_1.stride(0),
                    o_1.stride(1),
                    gate.stride(0),
                    s_s1.stride(1),
                    NUM_HEADS=self.num_local_heads,
                    RANK=rank_vha,
                    HEAD_DIM=self.v_head_dim,
                    FP8_MAX=fp8_max,
                    TOKENS_PER_CTA=tpc,
                    num_warps=4,
                )

                # 6) Peer-first 0-SM RS for wo_b (Own-Half 1.35 ms hides 0.72 ms wire!)
                q_wm, s_wm = (q_s0, s_s0) if sp.rank == 0 else (q_s1, s_s1)  # type: ignore[union-attr]
                q_wp, s_wp = (q_s1, s_s1) if sp.rank == 0 else (q_s0, s_s0)  # type: ignore[union-attr]
                res_dbo = sp.peer_first_fp8_linear_rs_dbo(  # type: ignore[union-attr]
                    self.wo_b,
                    q_wm,
                    s_wm,
                    q_wp,
                    s_wp,
                )
                if res_dbo is not None:
                    return res_dbo
            _compute_dsa_gate()  # type: ignore[possibly-undefined]

        o = self.vha(attn_out.view(num_tokens, self.num_local_heads, self.v_head_dim))
        if sp is not None:
            o_flat = o.flatten(1)
            if self._fused_wo_b is not None:
                L = sp.local_rows
                T = sp.num_tokens
                my_sl_w = slice(0, L) if sp.rank == 0 else slice(L, T)
                peer_sl_w = slice(L, T) if sp.rank == 0 else slice(0, L)
                o_p = o_flat[peer_sl_w]
                o_m = o_flat[my_sl_w]
                if o_p.shape[0] > 64 and o_m.shape[0] > 64:
                    q_wp, s_wp = sigmoid_mul_quant_fp8(o_p, gate[peer_sl_w])
                    res_dbo = sp.peer_first_fp8_linear_rs_dbo(
                        self.wo_b,
                        o_m,
                        o_m,
                        q_wp,
                        s_wp,
                        mine_prep_fn=lambda: sigmoid_mul_quant_fp8(
                            o_m, gate[my_sl_w]
                        ),
                    )
                    if res_dbo is not None:
                        return res_dbo
                partial = self._fused_wo_b.apply_partial(o_flat, gate)
            else:
                partial = self.wo_b.quant_method.apply(
                    self.wo_b, o_flat * torch.sigmoid(gate), None
                )
            return sp.reduce_scatter(partial)
        l2pf_ffn = getattr(self, "_l2pf_ffn", None)
        if (
            num_tokens > 0
            and (num_tokens <= 128 or _INVARIANT_PREFILL_DENSE or _STRICT_PREFILL_INVARIANCE)
            and o.dtype == torch.bfloat16
            and gate.shape[-1] % 128 == 0
            and getattr(self.wo_b, "tilelang_groups", 0) == 1
        ):
            from vllm.models.deepseek_v4_1.tilelang.linear import provide_mxfp8

            mxfp8_z = _gated_mxfp8_cast(o.flatten(1), gate, apply_sigmoid=True)
            if l2pf_ffn is not None and num_tokens <= 128 and self.wo_b.reduce_results:
                from vllm.models.deepseek_v4_1 import l2_prefetch

                with provide_mxfp8(mxfp8_z):
                    partial = self.wo_b.quant_method.apply(
                        self.wo_b, mxfp8_z.rows, None
                    )
                l2_prefetch.issue(l2pf_ffn, num_tokens)
                return tensor_model_parallel_all_reduce(partial)
            with provide_mxfp8(mxfp8_z):
                return self.wo_b(mxfp8_z.rows)
        if self._fused_wo_b is not None and num_tokens > 128:
            return self._fused_wo_b(o.flatten(1), gate)
        if l2pf_ffn is not None and num_tokens <= 128 and self.wo_b.reduce_results:
            from vllm.models.deepseek_v4_1 import l2_prefetch

            partial = self.wo_b.quant_method.apply(
                self.wo_b, o.flatten(1) * torch.sigmoid(gate), None
            )
            l2_prefetch.issue(l2pf_ffn, num_tokens)
            return tensor_model_parallel_all_reduce(partial)
        return self.wo_b(o.flatten(1) * torch.sigmoid(gate))

    @eager_break_during_capture
    def _indexer_and_attn(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor,
        positions: torch.Tensor,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        out: torch.Tensor,
        precomputed_kw: torch.Tensor | None = None,
        precomputed_gates: torch.Tensor | None = None,
    ) -> None:
        """Indexer, window merge and sparse MLA in one eager segment."""
        num_tokens = hidden_states.shape[0]
        self.indexer(
            hidden_states,
            q_c,
            positions,
            precomputed_kw=precomputed_kw,
            precomputed_gates=precomputed_gates,
        )
        ctx_meta = get_forward_context().attn_metadata
        idx_meta = (
            ctx_meta.get(self.indexer.k_cache.prefix)
            if isinstance(ctx_meta, dict)
            else None
        )
        merge_swa_topk(
            self.indexer.indexer_op.topk_indices_buffer[:num_tokens],
            self.indexer.topk_indices_buffer[:num_tokens],
            positions[:num_tokens],
            self.window,
            tree_mask=getattr(idx_meta, "tree_mask", None),
        )
        self.mla_attn.impl.record_logical_topk_ready()  # type: ignore[attr-defined]
        out.copy_(self.mla_attn(q, kv_c_normed, k_pe, output_shape=out.shape))

    def forward_l42_trim(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        sp: Any,
        trim_plan: Any,
    ) -> torch.Tensor | None:
        """Layer-42 prefill trim: insert KV + Indexer K for all ``T`` tokens, then run
        Q/Indexer/DSA/VHA/wo_b on only the ``K`` kept tail rows (or skip completely if ``K == 0``).

        Returns:
          - ``None`` when ``trim_plan.is_intermediate`` (``K == 0``) succeeded.
          - ``[K, hidden_size]`` BF16 replicated tensor when ``K > 0`` succeeded.
          - ``False`` sentinel if preconditions are not met (caller runs normal Layer 42).
        """
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.attention.mla_attention import (
            _bmm_with_disjoint_batches,
            _maybe_view_mla_cache_as_fp8,
        )
        from vllm.v1.attention.backends.mla.sparse_utils import (
            triton_convert_req_index_to_global_index,
        )

        from .flashindexer import (
            flashindexer_precompute_gates,
            flashindexer_should_run_step,
        )
        from .sp_prefill import (
            sp_gather_selected_rows,
            suspend_sp_context,
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if isinstance(attn_metadata, list) and attn_metadata:
            attn_metadata = attn_metadata[0]
        slot_mapping_dict = forward_context.slot_mapping
        if (
            not isinstance(attn_metadata, dict)
            or not isinstance(slot_mapping_dict, dict)
            or self.mla_attn.hisparse_cache is not None
            or self.mla_attn.use_pcp
            or getattr(self.mla_attn.impl, "dcp_world_size", 1) > 1
            or getattr(
                getattr(self.mla_attn.impl, "index_group", None), "num_layers", 1
            )
            > 1
            or getattr(self.mla_attn, "q_pad_num_heads", None) is not None
            or getattr(self.mla_attn, "W_UK_T", None) is None
            or self.mla_attn.layer_name not in attn_metadata
            or self.indexer.k_cache.prefix not in attn_metadata
        ):
            return False  # type: ignore[return-value]

        mla_meta = attn_metadata[self.mla_attn.layer_name]
        idx_meta = attn_metadata[self.indexer.k_cache.prefix]
        if (
            mla_meta is None
            or idx_meta is None
            or getattr(mla_meta, "num_decode_tokens", -1) != 0
            or getattr(idx_meta, "num_decodes", -1) != 0
            or getattr(idx_meta, "prefill", None) is None
        ):
            return False  # type: ignore[return-value]

        num_tokens = sp.num_tokens
        dev = hidden_states.device
        kept_idx = trim_plan.kept_idx
        kept_tuple = trim_plan.kept_tuple
        k_rows = len(kept_tuple)

        # 1) Run input projections on SP-local L rows (halves GEMM compute!).
        qkv_local, _ = self.fused_qkv_a_proj(hidden_states)
        kw_local, _ = self.indexer.wk_weights_proj(hidden_states)
        qc_in_loc, kv_loc, kpe_loc = qkv_local.split(
            [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_idx_loc, w_idx_loc = kw_local.split(
            [self.indexer.head_dim, self.indexer.n_head], dim=-1
        )

        # 2) All-gather ONLY the 704 KV + Indexer-K columns across T tokens (~11 MiB @ 8K!).
        pack_kv_loc = torch.cat((kv_loc, kpe_loc, k_idx_loc), dim=-1).contiguous()
        pack_kv_full = sp.gather(pack_kv_loc)
        kv_c, k_pe_2d, k_idx = pack_kv_full.split(
            [self.kv_lora_rank, self.qk_rope_head_dim, self.indexer.head_dim], dim=-1
        )
        kv_c_contig = kv_c.contiguous()
        kv_c_normed = torch.empty_like(kv_c_contig)
        ops.rms_norm(
            kv_c_normed,
            kv_c_contig,
            self.kv_a_layernorm.weight,
            self.kv_a_layernorm.variance_epsilon,
        )
        k_pe_3d = k_pe_2d.contiguous().unsqueeze(1)
        dummy_q_pe = torch.empty_like(k_pe_3d)
        _, k_pe_3d = self.rotary_emb(positions, dummy_q_pe, k_pe_3d)

        # 3) Populate Layer 42 DSA KV cache and Indexer K cache for ALL T tokens.
        layer_slot_mapping = slot_mapping_dict.get(self.mla_attn.layer_name)
        self.mla_attn.prepare_kv_cache_update(mla_meta)
        self.mla_attn.update_kv_cache(
            kv_c_normed,
            k_pe_3d,
            self.mla_attn.kv_cache,
            layer_slot_mapping,
            mla_meta,
            self.mla_attn.kv_cache_dtype,
            self.mla_attn._k_scale,
        )
        self.indexer.insert_k_only(k_idx.contiguous(), positions)

        # Case 1: pure intermediate chunk (0 kept rows) -> DONE!
        if k_rows == 0:
            logger.info_once(
                "ERNIE Layer-42 prefill trim active: intermediate chunk skip"
            )
            return None

        logger.info_once(
            "ERNIE Layer-42 prefill trim active: tail-only compute"
        )

        # Case 2: gather ONLY the K kept tail rows (~128 rows) and run L42 attn.
        gates_loc = None
        if flashindexer_should_run_step(self.indexer):
            gates_loc = flashindexer_precompute_gates(
                hidden_states, self.indexer.linear_gate.weight
            )
            (hidden_k, qc_in_k, weights_k, gates_k) = sp_gather_selected_rows(
                sp, kept_idx, hidden_states, qc_in_loc, w_idx_loc, gates_loc
            )
        else:
            (hidden_k, qc_in_k, weights_k) = sp_gather_selected_rows(
                sp, kept_idx, hidden_states, qc_in_loc, w_idx_loc
            )
            gates_k = None

        pos_k = positions[kept_idx].contiguous()
        with suspend_sp_context():
            q_c_k = self.q_a_layernorm(qc_in_k.contiguous())
            q_k = self.q_b_proj(q_c_k)[0].view(
                k_rows, self.num_local_heads, self.qk_head_dim
            )
            gate_k = self.o_gate(q_c_k)
            dummy_k_pe = torch.empty(
                (k_rows, 1, self.qk_rope_head_dim), dtype=q_k.dtype, device=dev
            )
            q_k[..., self.qk_nope_head_dim :], _ = self.rotary_emb(
                pos_k, q_k[..., self.qk_nope_head_dim :], dummy_k_pe
            )
            topk_k = self.indexer.forward_tail_only(
                hidden_k,
                q_c_k,
                pos_k,
                weights_k,
                kept_tuple,
                precomputed_gates_k=gates_k,
            )
            if topk_k is None:
                return False  # type: ignore[return-value]
            swa_topk_k = torch.full(
                (k_rows, self.indexer.topk_indices_buffer.shape[1]),
                -1,
                dtype=torch.int32,
                device=dev,
            )
            merge_swa_topk(topk_k, swa_topk_k, pos_k, self.window)

            mqa_q_nope, mqa_q_pe = q_k.split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )
            W_UK_T = self.mla_attn.W_UK_T
            assert W_UK_T is not None
            kv_rank = self.kv_lora_rank
            mqa_q_k = torch.empty(
                (k_rows, self.num_local_heads, kv_rank + self.qk_rope_head_dim),
                dtype=q_k.dtype,
                device=dev,
            )
            _bmm_with_disjoint_batches(
                mqa_q_nope.transpose(0, 1),
                W_UK_T,
                out=mqa_q_k[..., :kv_rank].transpose(0, 1),
            )
            mqa_q_k[..., kv_rank:].copy_(mqa_q_pe)

            req_ids_k = mla_meta.req_id_per_token[kept_idx].contiguous()
            topk_phys_k = triton_convert_req_index_to_global_index(
                req_ids_k,
                mla_meta.block_table,
                swa_topk_k,
                BLOCK_SIZE=mla_meta.block_size,
                NUM_TOPK_TOKENS=swa_topk_k.shape[1],
            )
            kv_cache_v = _maybe_view_mla_cache_as_fp8(
                self.mla_attn.kv_cache, self.mla_attn.kv_cache_dtype
            )
            attn_lat_k = self.mla_attn.impl._run_mqa_kernel(  # type: ignore[attr-defined]
                mqa_q_k, kv_cache_v, topk_phys_k
            )
            attn_out_k = torch.empty(
                (k_rows, self.num_local_heads * self.v_head_dim),
                dtype=q_k.dtype,
                device=dev,
            )
            self.mla_attn._v_up_proj(attn_lat_k, out=attn_out_k)
            o_k = self.vha(
                attn_out_k.view(k_rows, self.num_local_heads, self.v_head_dim)
            )
            if (
                k_rows <= 64
                and o_k.dtype == torch.bfloat16
                and gate_k.shape[-1] % 128 == 0
                and getattr(self.wo_b, "tilelang_groups", 0) == 1
            ):
                from vllm.models.deepseek_v4_1.tilelang.linear import provide_mxfp8

                mxfp8_z = _gated_mxfp8_cast(o_k.flatten(1), gate_k, apply_sigmoid=True)
                with provide_mxfp8(mxfp8_z):
                    return self.wo_b(mxfp8_z.rows)
            if self._fused_wo_b is not None and k_rows > 64:
                return self._fused_wo_b(o_k.flatten(1), gate_k)
            return self.wo_b(o_k.flatten(1) * torch.sigmoid(gate_k))
