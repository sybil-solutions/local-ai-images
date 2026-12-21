# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5 hybrid HCA/DSA mHC decoder."""

import typing
from collections.abc import Callable, Iterable
from itertools import islice

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.kernels.mhc.tilelang import (
    hc_head_fused_kernel_tilelang,
    mhc_post_tilelang,
)
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.weight_transfer import copy_weight, materialize_weight
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import tl, triton

from vllm.models.ernie5_5.config import Ernie5_5Config
from vllm.models.ernie5_5.mhc import (
    mhc_fused_post_pre_tilelang,
    mhc_pre_broadcast_tilelang,
    mhc_pre_tilelang,
)

from .attention import (
    Ernie5_5DSAAttention,
    fold_vha,
    select_ernie5_5_hca_cls,
    setup_fused_topk,
)
from .flashindexer import (
    FLASHINDEXER_WEIGHTS_SUBFOLDER,
    assert_flashindexer_params_loaded,
    attach_flashindexer_gate,
)
from .moe import Ernie5_5MLP, Ernie5_5MoE
from .quant_config import (
    dequantize_block_fp8,
    fp8_block_size,
    to_mxfp8_weight_scale,
    use_ernie5_5_mxfp4_experts,
    use_ernie5_5_mxfp8,
    use_ernie5_5_tilelang_fp8,
)


def fp32_param(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=torch.float32), requires_grad=False)


def topk_buffers(
    num_tokens: int, config: Ernie5_5Config
) -> tuple[torch.Tensor, torch.Tensor]:
    """Indexer top-k buffer and the wider sparse MLA buffer with the window."""
    indexer = torch.empty(num_tokens, config.index_topk, dtype=torch.int32)
    swa = torch.empty(
        num_tokens, config.index_topk + config.sliding_window, dtype=torch.int32
    )
    return indexer, swa


# Final hidden states plus the captured DSpark aux hidden states.
Ernie5_5AuxOutput = tuple[torch.Tensor, list[torch.Tensor]]


@triton.jit
def _relu(x):
    # torch.relu: NaN stays NaN, -0.0 becomes +0.0.
    return tl.where(x <= 0, 0.0, x)


@triton.jit
def _multimax_kernel(logits_ptr, ranges_ptr, ts_ptr, stride, V, BLOCK: tl.constexpr):
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    ptrs = logits_ptr + tl.program_id(0).to(tl.int64) * stride + offs
    x = tl.load(ptrs, mask=mask)
    a = _relu(tl.load(ranges_ptr) - x)
    b = _relu(x - tl.load(ranges_ptr + 1))
    c = _relu(tl.load(ranges_ptr + 2) - x)
    d = _relu(x - tl.load(ranges_ptr + 3))
    # Same op order as the torch expression in multimax.
    y = x + tl.load(ts_ptr) * a
    y = y + tl.load(ts_ptr + 1) * b
    y = y + tl.load(ts_ptr + 2) * (c * c)
    y = y + tl.load(ts_ptr + 3) * (d * d)
    tl.store(ptrs, y, mask=mask)


class Ernie5_5ParallelLMHead(ParallelLMHead):
    """lm_head that also owns the learned multimax applied to its logits."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer("multimax_ranges", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("multimax_ts", torch.zeros(4, dtype=torch.float32))

    def multimax(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply multimax; fp32 CUDA logits are updated in place."""
        r, t = self.multimax_ranges, self.multimax_ts
        if (
            logits.is_cuda
            and logits.dtype in (torch.float16, torch.bfloat16)
            and logits.dim() == 2
            and logits.stride(1) == 1
        ):
            logits = logits.to(torch.float32)
        if (
            logits.is_cuda
            and logits.dtype == torch.float32
            and logits.dim() == 2
            and logits.stride(1) == 1
        ):
            num_tokens, vocab = logits.shape
            if num_tokens and vocab:
                block = 2048
                _multimax_kernel[(num_tokens, triton.cdiv(vocab, block))](
                    logits,
                    r,
                    t,
                    logits.stride(0),
                    vocab,
                    BLOCK=block,
                    num_warps=4,
                    # No FMA contraction, so each op rounds like torch's.
                    enable_fp_fusion=False,
                )
            return logits
        return (
            logits
            + t[0] * (r[0] - logits).relu()
            + t[1] * (logits - r[1]).relu()
            + t[2] * (r[2] - logits).relu().square()
            + t[3] * (logits - r[3]).relu().square()
        )


class Ernie5_5DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        swa_topk_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        layer_id = extract_layer_index(prefix)
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        if config.is_dsa_layer(layer_id):
            self.attn = Ernie5_5DSAAttention(
                vllm_config,
                prefix=f"{prefix}.attn",
                topk_indices_buffer=topk_indices_buffer,
                swa_topk_buffer=swa_topk_buffer,
            )
        else:
            self.attn = select_ernie5_5_hca_cls(vllm_config.cache_config.cache_dtype)(
                vllm_config,
                prefix=f"{prefix}.attn",
                topk_indices_buffer=topk_indices_buffer,
                aux_stream_list=aux_stream_list,
            )
        self.ffn: Ernie5_5MLP | Ernie5_5MoE
        if layer_id < config.first_k_dense_replace:
            self.ffn = Ernie5_5MLP(
                config,
                config.intermediate_size,
                quant_config=quant_config,
                prefix=f"{prefix}.ffn",
            )
        else:
            self.ffn = Ernie5_5MoE(
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.ffn",
                aux_stream=aux_stream_list[0] if aux_stream_list else None,
            )

        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = fp32_param(mix_hc, hc_dim)
        self.hc_ffn_fn = fp32_param(mix_hc, hc_dim)
        self.hc_attn_base = fp32_param(mix_hc)
        self.hc_ffn_base = fp32_param(mix_hc)
        self.hc_attn_scale = fp32_param(3)
        self.hc_ffn_scale = fp32_param(3)
        self.hc_attn_fn_broadcast: torch.Tensor | None = None

        if vllm_config.kernel_config.enable_jit_warmup:
            self._register_mhc_warmup(vllm_config, layer_id)

    def _register_mhc_warmup(self, vllm_config: VllmConfig, layer_id: int) -> None:
        from vllm.model_executor.kernels.mhc.tilelang_kernels import (
            _HC_PRENORM_GEMM_TILELANG_KERNEL,
            _MHC_FUSED_TILELANG_KERNEL,
            _MHC_POST_TILELANG_KERNEL,
        )
        from vllm.utils.deep_gemm import is_deep_gemm_supported

        from vllm.models.ernie5_5.mhc_kernels import (
            _MHC_PRE_BIG_FUSE_TILELANG_KERNEL,
        )

        include_pre_gemm_splits = is_deep_gemm_supported()
        _MHC_PRE_BIG_FUSE_TILELANG_KERNEL.register_warmup(
            vllm_config,
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            use_norm_weight=True,
            include_pre_gemm_splits=include_pre_gemm_splits,
            include_broadcast_splits=get_pp_group().is_first_rank and layer_id == 0,
            rms_eps=self.rms_norm_eps,
            hc_pre_eps=self.hc_eps,
            hc_sinkhorn_eps=self.hc_eps,
            hc_post_mult_value=self.hc_post_alpha,
            sinkhorn_repeat=self.hc_sinkhorn_iters,
            norm_eps=(self.attn_norm.variance_epsilon, self.ffn_norm.variance_epsilon),
            broadcast_norm_eps=self.attn_norm.variance_epsilon,
        )
        if not include_pre_gemm_splits:
            _HC_PRENORM_GEMM_TILELANG_KERNEL.register_warmup(
                vllm_config,
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
                n_out=self.hc_mult * (2 + self.hc_mult),
            )
        _MHC_POST_TILELANG_KERNEL.register_warmup(
            hidden_size=self.hidden_size, hc_mult=self.hc_mult
        )
        _MHC_FUSED_TILELANG_KERNEL.register_warmup(
            vllm_config, hidden_size=self.hidden_size, hc_mult=self.hc_mult
        )

    def _mhc_args(self, kind: str) -> tuple:
        return (
            getattr(self, f"hc_{kind}_fn"),
            getattr(self, f"hc_{kind}_scale"),
            getattr(self, f"hc_{kind}_base"),
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from .sp_prefill import current_sp

        sp = current_sp()
        norm_kwargs = dict(
            norm_weight=self.attn_norm.weight.data,
            norm_eps=self.attn_norm.variance_epsilon,
        )
        if residual is None:
            if x.dim() == 2:
                # First layer: expand the token embedding to hc_mult streams.
                assert self.hc_attn_fn_broadcast is not None
                residual, post_mix, res_mix, x = mhc_pre_broadcast_tilelang(
                    x,
                    *self._mhc_args("attn"),
                    fn_broadcast=self.hc_attn_fn_broadcast,
                    **norm_kwargs,
                )
            else:
                residual = x
                post_mix, res_mix, x = mhc_pre_tilelang(
                    x, *self._mhc_args("attn"), **norm_kwargs
                )
        else:
            extra_pair = None
            if sp is not None:
                extra_pair = sp.pop_pending_mhc_add_pair()
            residual, post_mix, res_mix, x = mhc_fused_post_pre_tilelang(
                x,
                residual,
                post_mix,
                res_mix,
                *self._mhc_args("attn"),
                n_splits=1,
                tile_n=1,
                extra_pair=extra_pair,
                **norm_kwargs,
            )

        x = self.attn(positions, x, None)

        residual, post_mix, res_mix, x = mhc_fused_post_pre_tilelang(
            x,
            residual,
            post_mix,
            res_mix,
            *self._mhc_args("ffn"),
            n_splits=1,
            tile_n=1,
            norm_weight=self.ffn_norm.weight.data,
            norm_eps=self.ffn_norm.variance_epsilon,
        )
        x = self.ffn(x)
        return x, residual, post_mix, res_mix

    def build_l2_prefetch(self, nxt: "Ernie5_5DecoderLayer | None") -> None:
        """Install GB10 side-stream L2 weight prefetch windows (decode only)."""
        from vllm.models.deepseek_v4_1 import l2_prefetch

        if not l2_prefetch.ENABLED:
            return
        attn, device = self.attn, self.hc_attn_fn.device
        # WO window: prefetched while attention core runs.
        wo: list = []
        for name in ("wo_a", "wo_b"):
            wo += l2_prefetch.linear_segments(name, getattr(attn, name, None))
        attn._l2pf_wo = l2_prefetch.make_wo_plan(wo, device)

        # FFN window: prefetched during attention wo_b all-reduce.
        ffn = l2_prefetch.param_segments(
            "mhc", self, ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")
        )
        ffn += l2_prefetch.param_segments("ffn_norm", self.ffn_norm, ("weight",))
        packed_gate = getattr(self.ffn, "_packed_gate", None)
        if packed_gate is not None:
            ffn += l2_prefetch.param_segments("gate_packed", packed_gate, ("values",))
        else:
            ffn += l2_prefetch.linear_segments("gate", getattr(self.ffn, "gate", None))
        ffn += l2_prefetch.linear_segments(
            "fc1_latent_proj", getattr(self.ffn, "fc1_latent_proj", None)
        )
        shared = getattr(self.ffn, "shared_experts", None)
        if shared is not None:
            for name in ("gate_up_proj", "down_proj"):
                ffn += l2_prefetch.linear_segments(name, getattr(shared, name, None))
        else:
            for name in ("gate_up_proj", "down_proj"):
                ffn += l2_prefetch.linear_segments(name, getattr(self.ffn, name, None))
        attn._l2pf_ffn = l2_prefetch.make_ffn_plan(ffn, device)

        # NEXT window: prefetched during MoE / dense down_proj all-reduce.
        plan_next = None
        if nxt is not None:
            segs = l2_prefetch.param_segments(
                "mhc",
                nxt,
                ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"),
            )
            segs += l2_prefetch.param_segments("attn_norm", nxt.attn_norm, ("weight",))
            for name in (
                "fused_wqa_wkv",
                "wq_b",
                "fused_qkv_a_proj",
                "q_b_proj",
                "o_gate",
            ):
                segs += l2_prefetch.linear_segments(name, getattr(nxt.attn, name, None))
            compressor = getattr(nxt.attn, "compressor", None)
            packed_comp = getattr(compressor, "_packed_wkv_wgate", None)
            if packed_comp is not None:
                segs += l2_prefetch.param_segments("comp_packed", packed_comp, ("values",))
            plan_next = l2_prefetch.make_next_plan(segs, device)
        self.ffn._l2pf_next = plan_next
        if hasattr(self.ffn, "experts"):
            self.ffn.experts._l2pf_next = plan_next


@triton.jit
def _mhc_post_mean_kernel(
    x_ptr,
    r_ptr,
    pm_ptr,
    cm_ptr,
    out_ptr,
    x_stride,
    r_stride_m,
    out_stride,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ``mhc_post_tilelang(x, r, pm, cm).mean(dim=1)`` in one pass."""
    tok = tl.program_id(0).to(tl.int64)
    cg = tl.program_id(1)
    cols = cg * BLOCK + tl.arange(0, BLOCK)
    xv = tl.load(x_ptr + tok * x_stride + cols).to(tl.float32)
    r0 = tl.load(r_ptr + (tok * 4 + 0) * r_stride_m + cols).to(tl.float32)
    r1 = tl.load(r_ptr + (tok * 4 + 1) * r_stride_m + cols).to(tl.float32)
    r2 = tl.load(r_ptr + (tok * 4 + 2) * r_stride_m + cols).to(tl.float32)
    r3 = tl.load(r_ptr + (tok * 4 + 3) * r_stride_m + cols).to(tl.float32)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for n in tl.static_range(4):
        p_n = tl.load(pm_ptr + tok * 4 + n)
        c0 = tl.load(cm_ptr + tok * 16 + 0 * 4 + n)
        c1 = tl.load(cm_ptr + tok * 16 + 1 * 4 + n)
        c2 = tl.load(cm_ptr + tok * 16 + 2 * 4 + n)
        c3 = tl.load(cm_ptr + tok * 16 + 3 * 4 + n)
        yn = (p_n * xv + c0 * r0 + c1 * r1 + c2 * r2 + c3 * r3).to(
            tl.bfloat16
        ).to(tl.float32)
        acc += yn
    tl.store(out_ptr + tok * out_stride + cols, (acc * 0.25).to(tl.bfloat16))


def _mhc_post_mean_triton(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
) -> torch.Tensor:
    m, h = x.shape
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or residual.shape != (m, 4, h)
        or h % 256 != 0
    ):
        return mhc_post_tilelang(x, residual, post_mix, comb_mix).mean(dim=1)
    r_c = residual if residual.stride(-1) == 1 else residual.contiguous()
    pm_c = post_mix.contiguous()
    cm_c = comb_mix.contiguous()
    out = torch.empty((m, h), dtype=torch.bfloat16, device=x.device)
    if m > 0:
        _mhc_post_mean_kernel[(m, h // 256)](
            x,
            r_c,
            pm_c,
            cm_c,
            out,
            x.stride(0),
            r_c.stride(1),
            out.stride(0),
            H=h,
            BLOCK=256,
            num_warps=4,
        )
    return out


class Ernie5_5Model(nn.Module, EagleModelMixin):
    _supports_l42_trim: bool = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.mxfp8 = use_ernie5_5_mxfp8(vllm_config)
        self.mxfp4_experts = use_ernie5_5_mxfp4_experts(vllm_config)
        # After the MXFP4 expert check, which reads the plain Fp8Config.
        self.tilelang_fp8 = use_ernie5_5_tilelang_fp8(vllm_config)
        self.fp8_block = fp8_block_size(vllm_config)
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens

        # One aux stream per non-default HCA input GEMM.
        aux_stream_list = [torch.cuda.Stream() for _ in range(3)]
        # Shared by all DSA layers: the indexer output, and the sparse MLA
        # indices with the window appended. Not named `topk_indices_buffer`:
        # the MTP proposer would rebind both draft buffers to that one tensor.
        self.indexer_topk_buffer, self.swa_topk_buffer = topk_buffers(
            max_num_tokens, config
        )

        if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Ernie5_5DecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.indexer_topk_buffer,
                swa_topk_buffer=self.swa_topk_buffer,
                aux_stream_list=aux_stream_list,
            ),
            prefix=f"{prefix}.layers",
        )
        # FlashIndexer gates only the target's DSA indexers. The MTP and DSpark
        # drafts build their own decoder layers, so they keep all heads: their
        # layer ids sit past the main stack and the checkpoint has no gate for them.
        if config.enable_flashindexer:
            for layer in self.layers[self.start_layer : self.end_layer]:
                if isinstance(layer.attn, Ernie5_5DSAAttention):
                    attach_flashindexer_gate(layer.attn.indexer)

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.hc_head_fn = fp32_param(self.hc_mult, self.hc_dim)
        self.hc_head_base = fp32_param(self.hc_mult)
        self.hc_head_scale = fp32_param(1)

        spec_config = vllm_config.speculative_config
        self._mtp_hidden_buffer: torch.Tensor | None = None
        if (
            get_pp_group().is_last_rank
            and spec_config is not None
            and spec_config.method not in ("dspark", "dflash")
            and (spec_config.use_eagle() or spec_config.uses_draft_model())
        ):
            self._mtp_hidden_buffer = torch.empty(
                max_num_tokens, self.hc_dim, dtype=vllm_config.model_config.dtype
            )

        if vllm_config.kernel_config.enable_jit_warmup and get_pp_group().is_last_rank:
            from vllm.model_executor.kernels.mhc.tilelang_kernels import (
                _HC_HEAD_FUSED_TILELANG_KERNEL,
            )

            _HC_HEAD_FUSED_TILELANG_KERNEL.register_warmup(
                hidden_size=config.hidden_size,
                hc_mult=self.hc_mult,
                rms_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.hc_mult, self.config.hidden_size),
                    dtype=dtype,
                    device=device,
                ),
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | Ernie5_5AuxOutput:
        from .sp_prefill import (
            current_l42_trim,
            ernie_sp_context,
            sp_gather_selected_rows,
            suspend_sp_context,
        )

        if get_pp_group().is_first_rank:
            num_in_tokens = (
                inputs_embeds.shape[0]
                if inputs_embeds is not None
                else input_ids.shape[0]
            )
        else:
            assert intermediate_tensors is not None
            num_in_tokens = intermediate_tensors["hidden_states"].shape[0]

        l42_trim = current_l42_trim()
        with ernie_sp_context(num_in_tokens) as sp:
            if get_pp_group().is_first_rank:
                if inputs_embeds is not None:
                    hidden_states = (
                        sp.slice_local(inputs_embeds) if sp is not None else inputs_embeds
                    )
                elif sp is not None and input_ids.ndim == 1:
                    hidden_states = sp.embed_local(self.embed_tokens, input_ids)
                else:
                    hidden_states = self.embed_input_ids(input_ids)
                    if sp is not None:
                        hidden_states = sp.slice_local(hidden_states)
            else:
                assert intermediate_tensors is not None
                hidden_states = intermediate_tensors["hidden_states"]
                if sp is not None:
                    hidden_states = sp.slice_local(hidden_states)

            residual, post_mix, res_mix = None, None, None
            aux_hidden_states: list[torch.Tensor] = []
            aux_recon: torch.Tensor | None = None
            for idx, layer in enumerate(
                islice(self.layers, self.start_layer, self.end_layer),
                start=self.start_layer,
            ):
                if (
                    idx == self.end_layer - 1
                    and l42_trim is not None
                    and sp is not None
                    and residual is not None
                    and get_pp_group().is_last_rank
                    and self._mtp_hidden_buffer is None
                    and isinstance(layer.attn, Ernie5_5DSAAttention)
                ):
                    extra_pair = sp.pop_pending_mhc_add_pair()
                    residual, post_mix, res_mix, x_attn_in = (
                        mhc_fused_post_pre_tilelang(
                            hidden_states,
                            residual,
                            post_mix,
                            res_mix,
                            *layer._mhc_args("attn"),
                            n_splits=1,
                            tile_n=1,
                            extra_pair=extra_pair,
                            norm_weight=layer.attn_norm.weight.data,
                            norm_eps=layer.attn_norm.variance_epsilon,
                        )
                    )
                    trim_res = layer.attn.forward_l42_trim(
                        positions, x_attn_in, sp, l42_trim
                    )
                    if trim_res is not False:
                        if trim_res is None:
                            # Case 1: pure intermediate chunk -> KV + Indexer K updated,
                            # skip Layer 42 Q/Attn/MoE, final norm, and DSpark context KV.
                            out_dummy = torch.zeros(
                                (num_in_tokens, self.config.hidden_size),
                                dtype=x_attn_in.dtype,
                                device=x_attn_in.device,
                            )
                            if aux_hidden_states:
                                aux_hidden_states[0]._l42_trim_skip_dspark = True  # type: ignore[attr-defined]
                                return out_dummy, aux_hidden_states
                            return out_dummy
                        # Case 2: final chunk -> run L42 FFN + head/norm + DSpark on K tail rows.
                        k_idx = l42_trim.kept_idx
                        to_gather: list[torch.Tensor] = [
                            residual,
                            post_mix,
                            res_mix,
                            *aux_hidden_states,
                        ]
                        gathered_k = sp_gather_selected_rows(sp, k_idx, *to_gather)
                        res_k, pm_k, rm_k = gathered_k[0], gathered_k[1], gathered_k[2]
                        prev_aux_k = list(gathered_k[3:])
                        with suspend_sp_context():
                            res_k, pm_k, rm_k, x_ffn_k = mhc_fused_post_pre_tilelang(
                                trim_res,
                                res_k,
                                pm_k,
                                rm_k,
                                *layer._mhc_args("ffn"),
                                n_splits=1,
                                tile_n=1,
                                norm_weight=layer.ffn_norm.weight.data,
                                norm_eps=layer.ffn_norm.variance_epsilon,
                            )
                            x_out_k = layer.ffn(x_ffn_k)
                            recon_k = mhc_post_tilelang(x_out_k, res_k, pm_k, rm_k)
                            aux_k_out: list[torch.Tensor] = prev_aux_k
                            if self.end_layer in self.aux_hidden_state_layers:
                                aux_k_out.append(recon_k.mean(dim=1))
                            h_k = hc_head_fused_kernel_tilelang(
                                recon_k,
                                self.hc_head_fn,
                                self.hc_head_scale,
                                self.hc_head_base,
                                self.rms_norm_eps,
                                self.hc_eps,
                            )
                            if h_k.is_cuda and h_k.dtype == torch.bfloat16:
                                from vllm import _custom_ops as ops

                                normed_k = torch.empty_like(h_k)
                                ops.rms_norm(
                                    normed_k,
                                    h_k,
                                    self.norm.weight,
                                    self.norm.variance_epsilon,
                                )
                            else:
                                normed_k = self.norm(h_k)
                        out_full = torch.zeros(
                            (num_in_tokens, self.config.hidden_size),
                            dtype=normed_k.dtype,
                            device=normed_k.device,
                        )
                        out_full[k_idx] = normed_k
                        if aux_k_out:
                            aux_k_out[0]._l42_trim_kept_idx = k_idx  # type: ignore[attr-defined]
                            return out_full, aux_k_out
                        return out_full
                    # Fallback if forward_l42_trim declined preconditions (no KV updated yet).
                    x_full_attn = layer.attn(positions, x_attn_in, None)
                    residual, post_mix, res_mix, x_ffn_in = (
                        mhc_fused_post_pre_tilelang(
                            x_full_attn,
                            residual,
                            post_mix,
                            res_mix,
                            *layer._mhc_args("ffn"),
                            n_splits=1,
                            tile_n=1,
                            norm_weight=layer.ffn_norm.weight.data,
                            norm_eps=layer.ffn_norm.variance_epsilon,
                        )
                    )
                    hidden_states = layer.ffn(x_ffn_in)
                else:
                    hidden_states, residual, post_mix, res_mix = layer(
                        hidden_states, positions, post_mix, res_mix, residual
                    )
                if sp is not None and idx + 1 in self.aux_hidden_state_layers:
                    sp.flush_pending_mhc_add_into(hidden_states)
                if idx + 1 in self.aux_hidden_state_layers:
                    # DSpark drafts consume the stream-averaged mHC output.
                    if idx + 1 == self.end_layer or self.hc_mult != 4:
                        aux_recon = mhc_post_tilelang(
                            hidden_states, residual, post_mix, res_mix
                        )
                        aux_mean = aux_recon.mean(dim=1)
                    else:
                        aux_mean = _mhc_post_mean_triton(
                            hidden_states, residual, post_mix, res_mix
                        )
                    if sp is not None:
                        if self._mtp_hidden_buffer is None:
                            # DSpark speculator: keep aux_mean SP-local [L, H] so
                            # main_proj + main_norm + context_wkv_proj + 3x kv_norm
                            # run on half the rows and all-gather only [L, 1536]!
                            aux_mean._sp_num_tokens = sp.num_tokens  # type: ignore[attr-defined]
                        else:
                            aux_mean = sp.gather(aux_mean)
                    aux_hidden_states.append(aux_mean)
            if residual is not None:
                if sp is not None:
                    sp.flush_pending_mhc_add_into(hidden_states)
                if self.end_layer in self.aux_hidden_state_layers and aux_recon is not None:
                    hidden_states = aux_recon
                else:
                    hidden_states = mhc_post_tilelang(
                        hidden_states, residual, post_mix, res_mix
                    )

            if not get_pp_group().is_last_rank:
                return IntermediateTensors({"hidden_states": hidden_states})

            if self._mtp_hidden_buffer is not None:
                flat_h = hidden_states.flatten(1)
                if sp is not None:
                    flat_h = sp.gather(flat_h)
                num_tokens = flat_h.shape[0]
                self._mtp_hidden_buffer[:num_tokens].copy_(flat_h)
            hidden_states = hc_head_fused_kernel_tilelang(
                hidden_states,
                self.hc_head_fn,
                self.hc_head_scale,
                self.hc_head_base,
                self.rms_norm_eps,
                self.hc_eps,
            )
            if hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16:
                from vllm import _custom_ops as ops

                normed_h = torch.empty_like(hidden_states)
                ops.rms_norm(
                    normed_h,
                    hidden_states,
                    self.norm.weight,
                    self.norm.variance_epsilon,
                )
                hidden_states = normed_h
            else:
                hidden_states = self.norm(hidden_states)
            if sp is not None:
                hidden_states = sp.gather(hidden_states)
            elif hidden_states.shape[0] <= 64:
                from vllm.models.deepseek_v4_1 import l2_prefetch

                l2_prefetch.join()
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        num_layers = self.config.num_hidden_layers

        # The trailing layers belong to the MTP draft model, `mtp.*` to a
        # bundled draft model.
        def is_target(name: str) -> bool:
            if name.startswith("mtp."):
                return False
            return not name.startswith("layers.") or (
                int(name.split(".")[1]) < num_layers
            )

        weights = ((name, w) for name, w in weights if is_target(name))
        return load_ernie5_5_weights(self, weights, self.get_expert_mapping())

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return ernie5_5_expert_mapping(self, self.config)

    def declare_kernels(self) -> None:
        """Declare the TileLang kernels the TP group's collectives launch outside any
        module (rank-order sum, all-gather row concatenation, pad-row zeros), as
        DeepSeek V4.1's model does. Once any module declares TileLang kernels (the
        block-32 linears), the worker freezes TileLang's cache, and undeclared kernels
        would fail at their first launch."""
        from vllm.models.deepseek_v4_1.tilelang import collectives, columns, prepare
        from vllm.models.deepseek_v4_1.tilelang.quant_common import (
            get_cast_input_and_config,
            get_cast_output_config,
            get_per_token_cast_kernel_cuda,
        )
        from vllm.platforms import current_platform

        from .mhc_prefill import (
            _build_mhc_post_project_prefill,
            _get_kernel,
        )

        h = int(self.config.hidden_size)
        latent_dim = 2048
        for lyr in islice(self.layers, self.start_layer, self.end_layer):
            ffn = getattr(lyr, "ffn", None)
            fc1_l = getattr(ffn, "fc1_latent_proj", None)
            if fc1_l is not None and hasattr(fc1_l, "weight"):
                latent_dim = int(fc1_l.weight.shape[0])
                break
        _, _, in_cfg = get_cast_input_and_config(
            torch.empty((1, 64), dtype=torch.bfloat16), None
        )
        out_cfg = get_cast_output_config(
            "e4m3",
            (1, 32),
            use_tma_aligned_col_major_sf=False,
            round_sf=True,
            use_packed_ue8m0=True,
            use_e4m3_sf=False,
        )
        extra_calls = [
            prepare.call(_build_mhc_post_project_prefill, h),
            prepare.call(_build_mhc_post_project_prefill, h, extra_pair=True),
            *[
                prepare.call(
                    get_per_token_cast_kernel_cuda,
                    hidden=latent_dim,
                    token_stride=ts,
                    in_config=in_cfg,
                    out_config=out_cfg,
                    sf_only=False,
                    cast_only=False,
                    small_batch=sb,
                    stochastic_cast=False,
                    use_pdl=True,
                )
                for ts in sorted({latent_dim, latent_dim * 2})
                for sb in (False, True)
            ],
        ]
        dsa_bind = None
        if (
            self.swa_topk_buffer is not None
            and current_platform.is_device_capability_family(120)
        ):
            from .dsa_sm120 import (
                DECODE_SEG_KEYS,
                _dsa_decode_merge_kernel,
                _dsa_decode_split_kernel,
                _dsa_extend_kernel,
                _get_dsa_kernels,
            )

            heads = (
                int(self.config.mla_num_heads)
                // get_tensor_model_parallel_world_size()
            )
            capacity = int(self.swa_topk_buffer.shape[1])
            sm_scale = float(
                (self.config.mla_qk_nope_head_dim + self.config.mla_qk_rope_head_dim)
                ** -0.5
            )
            block_H = 32 if heads >= 32 else 16
            num_segs = (capacity + DECODE_SEG_KEYS - 1) // DECODE_SEG_KEYS
            extend_bi = 64 if block_H == 32 else 32
            extend_th = 256 if block_H == 32 else 128
            extra_calls.extend(
                [
                    prepare.call(
                        _dsa_extend_kernel,
                        heads,
                        capacity,
                        sm_scale,
                        block_H=block_H,
                        block_I=extend_bi,
                        threads=extend_th,
                    ),
                    prepare.call(
                        _dsa_decode_split_kernel,
                        heads,
                        capacity,
                        sm_scale,
                        seg_keys=DECODE_SEG_KEYS,
                        block_H=block_H,
                        block_I=(16 if block_H == 32 else 32),
                        threads=128,
                    ),
                    prepare.call(_dsa_decode_merge_kernel, heads, num_segs),
                ]
            )
            dsa_bind = lambda: _get_dsa_kernels(heads, capacity, sm_scale)

        hca_bind = None
        if current_platform.is_device_capability_family(120):
            hca_attn = None
            for lyr in islice(self.layers, self.start_layer, self.end_layer):
                attn = getattr(lyr, "attn", None)
                if (
                    attn is not None
                    and hasattr(attn, "swa_cache_layer")
                    and hasattr(attn, "vha")
                    and getattr(attn, "compress_ratio", 0) == 128
                ):
                    hca_attn = attn
                    break
            if (
                hca_attn is not None
                and hca_attn.n_local_heads == 32
                and hca_attn.padded_heads == 32
                and hca_attn.head_dim == 512
                and hca_attn.nope_head_dim == 448
                and hca_attn.rope_head_dim == 64
                and hca_attn.vha.tp_size == 2
                and hca_attn.vha.U.shape[1] == 16
            ):
                from .hca_sm120 import (
                    _get_hca_bf16_kernel,
                    _get_hca_fused_kernel,
                    _hca_bf16_1tok_1sync_kernel,
                    _hca_fused_vha_ut_kernel,
                )

                swa_blk = int(hca_attn.swa_cache_layer.block_size)
                comp_blk = max(1, swa_blk // int(hca_attn.compress_ratio))
                hca_heads = int(hca_attn.n_local_heads)
                hca_rank_vha = int(hca_attn.vha.U.shape[1])
                hca_sm_scale = float(hca_attn.scale)
                hca_q_eps = float(hca_attn.eps)
                hca_blk_pairs = sorted(
                    {(swa_blk, comp_blk), (64, 2), (64, 8), (256, 2), (256, 8)}
                )
                extra_calls.append(
                    prepare.call(
                        _hca_bf16_1tok_1sync_kernel,
                        hca_heads,
                        hca_rank_vha,
                        hca_sm_scale,
                        hca_q_eps,
                    )
                )
                for s_blk, c_blk in hca_blk_pairs:
                    extra_calls.append(
                        prepare.call(
                            _hca_fused_vha_ut_kernel,
                            hca_heads,
                            hca_rank_vha,
                            s_blk,
                            c_blk,
                            hca_sm_scale,
                            hca_q_eps,
                        )
                    )

                def _bind_hca() -> None:
                    _get_hca_bf16_kernel(
                        hca_heads,
                        hca_rank_vha,
                        hca_sm_scale,
                        hca_q_eps,
                    )
                    for s_blk, c_blk in hca_blk_pairs:
                        _get_hca_fused_kernel(
                            hca_heads,
                            hca_rank_vha,
                            s_blk,
                            c_blk,
                            hca_sm_scale,
                            hca_q_eps,
                        )

                hca_bind = _bind_hca

        from .dspark_kernels import declare_ernie_decode_kernels
        from .moe import Ernie5_5MoE

        dec_calls, dec_bind = declare_ernie_decode_kernels(h)
        extra_calls.extend(dec_calls)
        for lyr in islice(self.layers, self.start_layer, self.end_layer):
            ffn = getattr(lyr, "ffn", None)
            if isinstance(ffn, Ernie5_5MoE):
                xform = getattr(ffn.experts, "routed_output_transform", None)
                if xform is not None:
                    xform._ernie_tl_epilogue = True

        def _bind() -> None:
            _get_kernel(h)
            _get_kernel(h, extra_pair=True)
            dec_bind()
            if dsa_bind is not None:
                dsa_bind()
            if hca_bind is not None:
                hca_bind()

        prepare.declare(
            lambda: [
                *collectives.rank_order_sum_calls(),
                *collectives.rank_rows_calls(),
                prepare.call(columns.zero_packs_kernel),
                *extra_calls,
            ],
            bind=_bind,
        )

    def finalize_mhc_broadcast_weights(self) -> None:
        if not get_pp_group().is_first_rank or self.start_layer >= self.end_layer:
            return
        layer = self.layers[self.start_layer]
        broadcast = (
            layer.hc_attn_fn.detach()
            .view(-1, layer.hc_mult, layer.hidden_size)
            .sum(dim=1)
        )
        if layer.hc_attn_fn_broadcast is None:
            layer.hc_attn_fn_broadcast = broadcast
        else:
            layer.hc_attn_fn_broadcast.copy_(broadcast)


def ernie5_5_expert_mapping(
    model: nn.Module, config: Ernie5_5Config
) -> list[tuple[str, str, int, str]]:
    # EPLB redundant experts load the checkpoint weights of their logical ids.
    eplb_config = get_current_vllm_config().parallel_config.eplb_config
    return fused_moe_make_expert_params_mapping(
        model,
        ckpt_gate_proj_name="w1",
        ckpt_down_proj_name="w2",
        ckpt_up_proj_name="w3",
        num_experts=config.n_routed_experts,
        num_redundant_experts=eplb_config.num_redundant_experts,
    )


def load_ernie5_5_weights(
    model: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    expert_mapping: list[tuple[str, str, int, str]],
) -> set[str]:
    """Load mapper-renamed ERNIE 5 weights whose names are relative to `model`.

    Stacked shards arrive with the `shard_id` attribute set by `ernie5_5_mapper`.
    With `model.mxfp8`, block-FP8 ``weight_scale_inv`` is loaded as MXFP8
    ``weight_scale``. FP8 weights of bf16 layers are dequantized.
    """
    params_dict = dict(model.named_parameters())
    loaded_params: set[str] = set()
    mxfp8 = getattr(model, "mxfp8", False)
    mxfp4_experts = getattr(model, "mxfp4_experts", False)
    pending: dict[tuple[str, int | None], list[torch.Tensor | None]] = {}
    block = getattr(model, "fp8_block", [128, 128])
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    for name, loaded_weight in _dequantize_bf16_layers(
        weights, params_dict, pending, block
    ):
        if is_pp_missing_parameter(name, model):
            continue
        shard_id = getattr(loaded_weight, "shard_id", None)
        if mxfp8 and name.endswith(".weight_scale_inv"):
            name = name.removesuffix("_inv")
            loaded_weight = to_mxfp8_weight_scale(materialize_weight(loaded_weight))
        if ".experts." in name:
            if mxfp4_experts:
                # Packed FP4 pairs (int8) and e8m0 scales for `Mxfp4MoEMethod`.
                name = name.removesuffix("_inv")
                if loaded_weight.dtype == torch.int8:
                    loaded_weight = loaded_weight.view(torch.uint8)
            for param_name, weight_name, expert_id, expert_shard_id in expert_mapping:
                if weight_name not in name:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                param = params_dict[name_mapped]
                weight_loader = typing.cast(Callable[..., bool], param.weight_loader)
                # Experts owned by other EP ranks report failure.
                if weight_loader(
                    param,
                    loaded_weight,
                    name_mapped,
                    shard_id=expert_shard_id,
                    expert_id=expert_id,
                    return_success=True,
                ):
                    loaded_params.add(name_mapped)
                    break
            continue

        if name not in params_dict:
            head, _, leaf = name.rpartition(".")
            name = f"{head}.base_layer.{leaf}"
        param = params_dict[name]
        leaf = name.rpartition(".")[2]
        if leaf.startswith("hc_") and leaf.endswith("_fn"):
            # mHC mixers are stored as [in, out].
            copy_weight(param.data, materialize_weight(loaded_weight).t().contiguous())
        elif leaf in ("hc_attn_scale", "hc_ffn_scale"):
            copy_weight(param.data[shard_id : shard_id + 1], loaded_weight)
        elif name.endswith(".ffn.gate.weight"):
            # The two split-feature routers share one [2E, H] GEMM.
            rows = loaded_weight.shape[0]
            start = (shard_id or 0) * rows
            copy_weight(param.data[start : start + rows], loaded_weight)
        elif leaf == "attn_sink":
            # This rank's heads; HCA pads the param past them.
            n = loaded_weight.shape[0] // tp_size
            copy_weight(param.data[:n], loaded_weight[tp_rank * n : (tp_rank + 1) * n])
        elif shard_id is not None:
            param.weight_loader(param, loaded_weight, shard_id)
        else:
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
        loaded_params.add(name)
    if pending:
        raise ValueError(f"FP8 weights without scales: {sorted(pending)[:4]}")
    return loaded_params


def _dequantize_bf16_layers(
    weights: Iterable[tuple[str, torch.Tensor]],
    params_dict: dict[str, nn.Parameter],
    pending: dict[tuple[str, int | None], list[torch.Tensor | None]],
    block: list[int],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Pair block-FP8 weights of bf16-built layers with their scales."""

    def bf16_param(weight_name: str) -> bool:
        head, _, leaf = weight_name.rpartition(".")
        param = params_dict.get(
            weight_name, params_dict.get(f"{head}.base_layer.{leaf}")
        )
        return param is not None and param.dtype != torch.float8_e4m3fn

    for name, loaded_weight in weights:
        if name.endswith(".weight_scale_inv"):
            weight_name, slot = name.removesuffix("_scale_inv"), 1
        elif loaded_weight.dtype == torch.float8_e4m3fn:
            weight_name, slot = name, 0
        else:
            yield name, loaded_weight
            continue
        if not bf16_param(weight_name):
            yield name, loaded_weight
            continue
        shard_id = getattr(loaded_weight, "shard_id", None)
        pair = pending.setdefault((weight_name, shard_id), [None, None])
        pair[slot] = loaded_weight
        if pair[0] is None or pair[1] is None:
            continue
        del pending[(weight_name, shard_id)]
        weight = dequantize_block_fp8(
            materialize_weight(pair[0]), materialize_weight(pair[1]), block
        )
        if shard_id is not None:
            weight.shard_id = shard_id  # type: ignore[attr-defined]
        yield weight_name, weight


def _hc_rules(ckpt: str, kind: str) -> dict[str, tuple[str, int]]:
    return {
        f".{ckpt}_hyper_connection.alpha_{alpha}": (f".hc_{kind}_scale", i)
        for i, alpha in enumerate(("pre", "post", "res"))
    }


# Every pattern spans whole dotted segments so that e.g. `.wk.` cannot match
# inside `linear_wkv`. Substring rules apply in order, first match only.
ernie5_5_mapper = WeightsMapper(
    orig_to_new_substr={
        ".transformer_layer.": ".",
        ".self_attn.core_attention.softmax_offset": ".attn.attn_sink",
        ".self_attn.core_attention.": ".attn.",
        ".self_attn.gate_proj.": ".attn.o_gate.",
        ".self_attn.vha_postmix_": ".attn.vha.",
        ".self_attn.q_layernorm.": ".attn.q_norm.",
        ".self_attn.kv_layernorm.": ".attn.kv_norm.",
        ".self_attn.linear_q_up_proj.": ".attn.wq_b.",
        ".self_attn.linear_o_group_proj": ".attn.wo_a",
        ".self_attn.o_proj.": ".attn.wo_b.",
        ".self_attn.": ".attn.",
        ".block_sparse_moe.": ".ffn.",
        ".mlp.": ".ffn.",
        ".shared_experts.w2.": ".shared_experts.down_proj.",
        ".input_layernorm.": ".attn_norm.",
        ".post_attention_layernorm.": ".ffn_norm.",
        ".self_attention_hyper_connection.mapping_proj.weight": ".hc_attn_fn",
        ".self_attention_hyper_connection.bias": ".hc_attn_base",
        ".mlp_hyper_connection.mapping_proj.weight": ".hc_ffn_fn",
        ".mlp_hyper_connection.bias": ".hc_ffn_base",
    },
    orig_to_new_stacked={
        ".attn.linear_q_down_proj.": (".attn.fused_wqa_wkv.", 0),
        ".attn.linear_kv_proj.": (".attn.fused_wqa_wkv.", 1),
        ".attn.q_a_proj.": (".attn.fused_qkv_a_proj.", 0),
        ".attn.kv_a_proj_with_mqa.": (".attn.fused_qkv_a_proj.", 1),
        ".compressor.linear_wkv.": (".compressor.fused_wkv_wgate.", 0),
        ".compressor.linear_wgate.": (".compressor.fused_wkv_wgate.", 1),
        ".indexer.wk.": (".indexer.wk_weights_proj.", 0),
        ".indexer.weights_proj.": (".indexer.wk_weights_proj.", 1),
        ".shared_experts.w1.": (".shared_experts.gate_up_proj.", 0),
        ".shared_experts.w3.": (".shared_experts.gate_up_proj.", 1),
        ".ffn.gate_proj.": (".ffn.gate_up_proj.", 0),
        ".ffn.up_proj.": (".ffn.gate_up_proj.", 1),
        ".ffn.gate.weight_1": (".ffn.gate.weight", 1),
        **_hc_rules("self_attention", "attn"),
        **_hc_rules("mlp", "ffn"),
    },
    orig_to_new_prefix={
        "model.mhc_contract.": "model.",
        "model.lm_head.": "lm_head.",
    },
    orig_to_new_suffix={
        ".attn.wo_a": ".attn.wo_a.weight",
        ".attn.wo_a_scale_inv": ".attn.wo_a.weight_scale_inv",
    },
)


class Ernie5_5MixtureOfExperts(MixtureOfExperts):
    moe_mlp_layers: list[Ernie5_5MoE]

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.num_expert_groups = 1
        self.moe_layers: list[nn.Module] = []
        self.moe_mlp_layers = []
        for layer in layers:
            if isinstance(layer, Ernie5_5DecoderLayer) and isinstance(
                layer.ffn, Ernie5_5MoE
            ):
                self.moe_mlp_layers.append(layer.ffn)
                self.moe_layers.append(layer.ffn.experts)
        self.num_moe_layers = len(self.moe_layers)
        self.extract_moe_parameters(
            self.moe_mlp_layers[0] if self.moe_mlp_layers else None
        )

    def extract_moe_parameters(self, example_moe: Ernie5_5MoE | None) -> None:
        if example_moe is None:
            self.num_moe_layers = 0
            self.num_expert_groups = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
            return
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self, num_physical_experts: int, num_local_physical_experts: int
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


class Ernie5_5ForCausalLM(
    nn.Module, SupportsPP, SupportsEagle3, Ernie5_5MixtureOfExperts
):
    hf_to_vllm_mapper = ernie5_5_mapper

    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_wqa_wkv": ["linear_q_down_proj", "linear_kv_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        "fused_wkv_wgate": ["linear_wkv", "linear_wgate"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model = Ernie5_5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            from vllm.model_executor.layers.quantization.online.packed_bf16 import (
                packed_bf16_supported,
            )

            lm_head_quant = (
                "packed_bf16"
                if (
                    vllm_config.kernel_config.linear_backend == "tilelang"
                    and packed_bf16_supported(
                        config.hidden_size, vllm_config.model_config.dtype
                    )
                )
                else None
            )
            self.lm_head = Ernie5_5ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
                lm_head_quantization=lm_head_quant,
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        if config.enable_flashindexer:
            # The gate tensors load from their own subfolder of the checkpoint.
            self.secondary_weights = [
                DefaultModelLoader.Source(
                    model_or_path=vllm_config.model_config.model,
                    revision=vllm_config.model_config.revision,
                    subfolder=FLASHINDEXER_WEIGHTS_SUBFOLDER,
                )
            ]

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | Ernie5_5AuxOutput:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        return self.lm_head.multimax(logits)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.logits_processor(self.lm_head, hidden_states, skip_gather=True)
        return self.lm_head.multimax(logits)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        # Checked here: `AutoWeightsLoader` groups the stream by prefix, so the
        # inner loader runs once per contiguous `model.*` run, not once in total.
        assert_flashindexer_params_loaded(
            (n for n, _ in self.named_parameters()), loaded
        )
        return loaded

    def process_weights_after_loading(self) -> None:
        from .attention import Ernie5_5Compressor, Ernie5_5DSAAttention

        fold_vha(self)
        self.model.finalize_mhc_broadcast_weights()
        setup_fused_topk(self)
        merged_moe = sum(
            1
            for m in self.modules()
            if isinstance(m, Ernie5_5MoE) and m.prepare_merged_fc1_sh_gu() is not None
        )
        merged_dsa = sum(
            1
            for m in self.modules()
            if isinstance(m, Ernie5_5DSAAttention)
            and m.prepare_merged_qb_ogate() is not None
        )
        if merged_moe or merged_dsa:
            torch.cuda.empty_cache()
        packed_gates = sum(
            1
            for m in self.modules()
            if isinstance(m, Ernie5_5MoE) and m.pack_gate_bf16()
        )
        packed_comps = sum(
            1
            for m in self.modules()
            if isinstance(m, Ernie5_5Compressor) and m.pack_wkv_wgate_bf16()
        )
        if packed_gates or packed_comps:
            from vllm.logger import init_logger

            init_logger(__name__).info_once(
                "Packed %d MoE router gates and %d HCA compressors into lossless 12-bit BF16 for decode.",
                packed_gates,
                packed_comps,
            )
        from .l2_discard import warmup_l2_discard
        from .sp_prefill import init_sp_async_roce

        init_sp_async_roce()
        try:
            warmup_l2_discard(next(self.parameters()).device)
        except StopIteration:
            pass
        from vllm.models.deepseek_v4_1 import l2_prefetch

        if l2_prefetch.warmup():
            layers = list(
                islice(self.model.layers, self.model.start_layer, self.model.end_layer)
            )
            for idx, layer in enumerate(layers):
                layer.build_l2_prefetch(layers[idx + 1] if idx + 1 < len(layers) else None)
            l2_prefetch.logger.info_once(
                "ERNIE 5.5 L2 weight prefetch enabled across %d layers "
                "(WO=%dMB FFN=%dMB NEXT=%dMB bands WO=%s FFN=%s NEXT=%s)",
                len(layers),
                l2_prefetch.BUDGET_WO // 1_000_000,
                l2_prefetch.BUDGET_FFN // 1_000_000,
                l2_prefetch.BUDGET_NEXT // 1_000_000,
                l2_prefetch.WO_BANDS or "-",
                l2_prefetch.FFN_BANDS or "-",
                l2_prefetch.NEXT_BANDS or "-",
            )

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()
