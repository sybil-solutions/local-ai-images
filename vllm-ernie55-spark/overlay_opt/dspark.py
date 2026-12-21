# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft model for ERNIE 5 (NVIDIA): SWA-only mHC stages + Markov head."""

import os
from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.tilelang import (
    hc_head_fused_kernel_tilelang,
    mhc_post_tilelang,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.model_executor.weight_transfer import materialize_weight
from vllm.models.deepseek_v4.common.rope import build_deepseek_v4_rope
from vllm.models.deepseek_v4.nvidia.dspark import _insert_context_kv

from .attention import fold_vha
from .model import (
    Ernie5_5DecoderLayer,
    Ernie5_5ParallelLMHead,
    ernie5_5_expert_mapping,
    ernie5_5_mapper,
    fp32_param,
    load_ernie5_5_weights,
    topk_buffers,
)
from .quant_config import use_ernie5_5_mxfp4_experts, use_ernie5_5_tilelang_fp8

logger = init_logger(__name__)

# Draft-level checkpoint weights renamed outside `ernie5_5_mapper`.
_DSPARK_RENAMES = {
    "model.feature_projection.weight": "model.main_proj.weight",
    "model.feature_projection.weight_scale_inv": "model.main_proj.weight_scale_inv",
    "model.feature_norm.weight": "model.main_norm.weight",
    "model.confidence_head.projection.weight": "model.confidence_head.proj.weight",
}
# Shared from the target after loading.
_TARGET_OWNED = ("lm_head.", "model.embed_tokens.", "model.lm_head.")
_BUNDLED_PREFIX = "model.mtp."


class _Mxfp4VocabLinearMethod(QuantizeMethodBase):
    """Streaming load-time MXFP4 quantization for DSpark's dedicated draft lm_head.

    Allocates only the final MXFP4 weight ``[N_shard, K // 2]`` uint8 and
    UE8M0 scales ``[N_shard, K // 128]`` uint32 (~209 MiB/rank), quantizing
    the BF16 checkpoint shard in 8192-row chunks so the full ~786 MiB BF16
    head is never allocated on GPU.
    """

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size, params_dtype, extra_weight_attrs
        n_shard = sum(output_partition_sizes)
        k = input_size_per_partition
        assert k % 128 == 0
        weight = nn.Parameter(
            torch.zeros((n_shard, k // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        weight_scale = nn.Parameter(
            torch.zeros((n_shard, k // 128), dtype=torch.uint32),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale", weight_scale)
        layer.mxfp4_in_features = k

        def _streaming_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
            from vllm.models.deepseek_v4_1.tilelang.vocab import quantize_mxfp4_weight

            idx = layer.shard_indices
            src0 = idx.org_vocab_start_index
            src1 = idx.org_vocab_end_index
            n_org = src1 - src0
            dev = param.device
            chunk = 8192
            for off in range(0, n_org, chunk):
                rows = min(chunk, n_org - off)
                w_chunk = materialize_weight(
                    loaded_weight[src0 + off : src0 + off + rows]
                ).to(device=dev, dtype=torch.bfloat16)
                p_chunk, sf_chunk = quantize_mxfp4_weight(w_chunk, chunk_rows=rows)
                param.data[off : off + rows].copy_(p_chunk)
                layer.weight_scale.data[off : off + rows].copy_(sf_chunk)
                del w_chunk, p_chunk, sf_chunk

        set_weight_attrs(
            weight, {"input_dim": 1, "output_dim": 0, "weight_loader": _streaming_loader}
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.models.deepseek_v4_1.tilelang.vocab import project_head

        out = project_head(layer, x.reshape(-1, x.shape[-1]))
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], layer.weight.shape[0])


class _Mxfp4VocabQuantConfig(QuantizationConfig):
    """Minimal quant config attaching ``_Mxfp4VocabLinearMethod`` to a draft head."""

    def get_name(self) -> str:
        return "ernie_mxfp4_vocab"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 120

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "_Mxfp4VocabQuantConfig":
        del config
        return cls()

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        del layer, prefix
        return _Mxfp4VocabLinearMethod()


def _unbundle_dspark_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    keep_lm_head: bool = False,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Rename a draft bundled under `model.mtp.*` to the standalone export
    layout and drop the target's weights, whose names would clash."""
    for name, loaded_weight in weights:
        if keep_lm_head and name.startswith(("lm_head.", "model.lm_head.")):
            yield name.removeprefix("model."), loaded_weight
            continue
        rest = name.removeprefix(_BUNDLED_PREFIX)
        if rest == name:
            continue
        if rest.partition(".")[0].isdigit():
            yield f"model.layers.{rest}", loaded_weight
        else:
            yield f"model.{rest}", loaded_weight


class Ernie5_5DSparkModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        # The stages reuse the target decoder, so they read its config.
        target_config = vllm_config.model_config.hf_config
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.rms_norm_eps = config.rms_norm_eps
        self.num_dspark_layers = config.num_hidden_layers
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)

        # Bound from the loaded target model after loading (has_own_embed_tokens = False).
        self.embed_tokens: nn.Module | None = None
        self._cached_mask_token_id: int | None = None
        self._cached_mask_embed: torch.Tensor | None = None
        self._tl_dspark_ready: bool = False
        self._ctx_block_sizes: tuple[int, ...] = (64, 256)
        n_spec = int(vllm_config.speculative_config.num_speculative_tokens)
        self._query_block_sizes: tuple[int, ...] = tuple(sorted({n_spec, n_spec + 1}))
        self.main_proj = ReplicatedLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
        )
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp_ws = get_tensor_model_parallel_world_size()
        if (
            tp_ws > 1
            and config.hidden_size % tp_ws == 0
            and (config.hidden_size // tp_ws) % 32 == 0
        ):
            self.main_proj.tp_size = tp_ws
            self.main_proj.tp_rank = get_tensor_model_parallel_rank()
            self.main_proj.logical_output_size = int(config.hidden_size)
            self.main_proj.part_output_size = int(config.hidden_size) // tp_ws
        self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # After all target layers: unique names, uncompressed SWA attention.
        self.layer_offset = (
            target_config.num_hidden_layers + target_config.num_nextn_predict_layers
        )
        # DSpark draft layers are uncompressed SWA (compress_ratio=0) and never use top-k buffers.
        self.indexer_topk_buffer = None
        self.swa_topk_buffer = None
        aux_stream_list = [torch.cuda.Stream() for _ in range(3)]
        self.layers = nn.ModuleList(
            [
                Ernie5_5DecoderLayer(
                    vllm_config,
                    prefix=maybe_prefix(prefix, f"layers.{self.layer_offset + i}"),
                    topk_indices_buffer=self.indexer_topk_buffer,
                    swa_topk_buffer=self.swa_topk_buffer,
                    aux_stream_list=aux_stream_list,
                )
                for i in range(self.num_dspark_layers)
            ]
        )
        l42_trim_enabled = os.environ.get("SPARK_ERNIE_L42_TRIM", "1") != "0"
        for layer in self.layers:
            attn = layer.attn
            # Request-private DSpark SWA (matches DeepSeek V4.1 bounded replay):
            # never prefix-cached, replays trailing 128 tokens on prefix hit so
            # Layer 42 + DSpark context KV can safely skip expired prompt rows.
            if l42_trim_enabled and hasattr(attn, "swa_cache_layer"):
                attn.swa_cache_layer.prefix_cache_enabled = False
                attn.swa_cache_layer.prefill_replay_window = 128
            # Trained with plain RoPE at rope_theta (no YaRN), like SWA layers.
            attn.rotary_emb = attn.indexer_rotary_emb = build_deepseek_v4_rope(
                config,
                head_dim=attn.head_dim,
                rope_head_dim=attn.rope_head_dim,
                max_position_embeddings=target_config.max_position_embeddings,
                compress_ratio=1,
            )
        self.context_wkv_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.head_dim] * self.num_dspark_layers,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "context_wkv_proj"),
            disable_tp=True,
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        hc_dim = self.hc_mult * config.hidden_size
        self.hc_head_fn = fp32_param(self.hc_mult, hc_dim)
        self.hc_head_base = fp32_param(self.hc_mult)
        self.hc_head_scale = fp32_param(1)
        from vllm.model_executor.layers.quantization.online.packed_bf16 import (
            packed_bf16_supported,
        )

        use_tl = vllm_config.kernel_config.linear_backend == "tilelang"
        markov_quant_env = (
            os.environ.get("SPARK_ERNIE_MARKOV_HEAD_QUANT", "mxfp4").strip().lower()
        )
        markov_mxfp4 = (
            use_tl
            and markov_quant_env == "mxfp4"
            and config.dspark_markov_rank % 128 == 0
            and torch.get_default_dtype() == torch.bfloat16
        )
        markov_quantization = (
            None
            if markov_mxfp4
            else (
                "packed_bf16"
                if (
                    use_tl
                    and packed_bf16_supported(
                        config.dspark_markov_rank, torch.get_default_dtype()
                    )
                )
                else None
            )
        )
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            config.vocab_size,
            config.dspark_markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
            lm_head_quantization=markov_quantization,
            vocab_parallel=use_tl,
        )
        if use_tl:
            w2 = self.markov_head.markov_w2
            w2.tilelang_max_rows = vllm_config.scheduler_config.max_num_seqs
            if markov_mxfp4 and w2.num_embeddings_per_partition % 64 == 0:
                w2.tilelang_mxfp4_head = True
            else:
                w2.tilelang_markov_head = True
        self.confidence_head: DSparkConfidenceHead | None = None
        if getattr(config, "enable_confidence_head", False):
            if use_tl:
                from vllm.models.deepseek_v4_1.tilelang.confidence import (
                    TileLangConfidenceHead,
                )

                self.confidence_head = TileLangConfidenceHead(
                    config.hidden_size,
                    config.dspark_markov_rank,
                    prefix=maybe_prefix(prefix, "confidence_head"),
                    steps=vllm_config.speculative_config.num_speculative_tokens,
                )
            else:
                self.confidence_head = DSparkConfidenceHead(
                    config.hidden_size + config.dspark_markov_rank,
                    prefix=maybe_prefix(prefix, "confidence_head"),
                )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None
        return self.embed_tokens(input_ids)

    def cache_mask_embed(self, mask_token_id: int) -> None:
        if self.embed_tokens is None:
            return
        weight = getattr(self.embed_tokens, "weight", None)
        if weight is None or weight.device.type == "meta":
            return
        mask_id = torch.tensor(
            [int(mask_token_id)], dtype=torch.int32, device=weight.device
        )
        with torch.no_grad():
            self._cached_mask_token_id = int(mask_token_id)
            self._cached_mask_embed = self.embed_tokens(mask_id).detach().clone()

    def embed_query_block(
        self,
        input_ids: torch.Tensor,
        block_size: int,
        mask_token_id: int | None = None,
    ) -> torch.Tensor:
        cached = self._cached_mask_embed
        if (
            cached is None
            or block_size <= 1
            or input_ids.numel() == 0
            or input_ids.numel() % block_size != 0
            or (
                mask_token_id is not None
                and self._cached_mask_token_id != int(mask_token_id)
            )
        ):
            return self.embed_input_ids(input_ids)
        if (
            self._tl_dspark_ready
            and input_ids.is_cuda
            and input_ids.is_contiguous()
            and input_ids.dtype in (torch.int32, torch.int64)
            and block_size in self._query_block_sizes
            and cached.dtype == torch.bfloat16
            and self.hidden_size % 8 == 0
        ):
            from .dspark_kernels import (
                expand_anchor_and_mask_bf16,
                gather_block_anchors,
            )

            anchor_ids = gather_block_anchors(input_ids, block_size)
            anchor_embeds = self.embed_input_ids(anchor_ids)
            if cached.device != anchor_embeds.device:
                cached = cached.to(device=anchor_embeds.device)
            return expand_anchor_and_mask_bf16(anchor_embeds, cached, block_size)
        num_reqs = input_ids.numel() // block_size
        anchor_ids = input_ids.view(num_reqs, block_size)[:, 0].contiguous()
        anchor_embeds = self.embed_input_ids(anchor_ids)
        if cached.device != anchor_embeds.device or cached.dtype != anchor_embeds.dtype:
            cached = cached.to(device=anchor_embeds.device, dtype=anchor_embeds.dtype)
        out = torch.empty(
            (num_reqs, block_size, anchor_embeds.shape[-1]),
            dtype=anchor_embeds.dtype,
            device=anchor_embeds.device,
        )
        out[:, 0].copy_(anchor_embeds)
        out[:, 1:].copy_(cached.view(1, 1, -1))
        return out.view(num_reqs * block_size, anchor_embeds.shape[-1])

    def declare_kernels(self) -> None:
        from vllm.models.deepseek_v4_1.tilelang import collectives, columns, prepare

        from .dspark_kernels import declare_ernie_dspark_kernels
        from .mhc_prefill import _build_mhc_post_project_prefill, _get_kernel
        from .moe import Ernie5_5MoE

        h = int(self.hidden_size)
        blk_sizes = {64, 256}
        for lyr in self.layers:
            swa = getattr(lyr.attn, "swa_cache_layer", None)
            if swa is not None and getattr(swa, "block_size", 0) > 0:
                blk_sizes.add(int(swa.block_size))
        self._ctx_block_sizes = tuple(sorted(blk_sizes))
        dsp_calls, dsp_bind = declare_ernie_dspark_kernels(
            h, self._ctx_block_sizes, self._query_block_sizes
        )
        for lyr in self.layers:
            ffn = getattr(lyr, "ffn", None)
            if isinstance(ffn, Ernie5_5MoE):
                xform = getattr(ffn.experts, "routed_output_transform", None)
                if xform is not None:
                    xform._ernie_tl_epilogue = True
        join_calls = (
            [
                prepare.call(
                    columns.join_columns_and_cast_mxfp8_kernel,
                    *columns.join_columns_and_cast_mxfp8_key((h, h, h)),
                )
            ]
            if h % 128 == 0 and len(self.target_layer_ids) == 3
            else []
        )

        def _bind() -> None:
            _get_kernel(h)
            dsp_bind()
            if join_calls:
                columns._bound_join_cast(
                    *columns.join_columns_and_cast_mxfp8_key((h, h, h))
                )
            self._tl_dspark_ready = True

        prepare.declare(
            lambda: [
                *collectives.rank_order_sum_calls(),
                *collectives.rank_rows_calls(),
                prepare.call(columns.zero_packs_kernel),
                prepare.call(_build_mhc_post_project_prefill, h),
                *join_calls,
                *dsp_calls,
            ],
            bind=_bind,
        )

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        proj = self.main_proj(aux_hidden_states)
        if proj.is_cuda and proj.dtype == torch.bfloat16:
            from vllm import _custom_ops as ops

            proj_2d = proj.view(-1, proj.shape[-1])
            normed = torch.empty_like(proj_2d)
            ops.rms_norm(
                normed,
                proj_2d,
                self.main_norm.weight,
                self.main_norm.variance_epsilon,
            )
            return normed.view_as(proj)
        return self.main_norm(proj)

    def combine_aux_hidden_states_into(
        self, aux_hidden_states: list[torch.Tensor], out: torch.Tensor
    ) -> None:
        from vllm import _custom_ops as ops

        from .sp_prefill import (
            apply_fp8_linear_into,
            can_use_prequant_fp8,
            join3_fp8_quant_deepgemm,
            rmsnorm_fp8_quant_deepgemm,
        )

        self._sp_local_context_kv: tuple[torch.Tensor, int, int] | None = None
        self._l42_trim_skip_ctx: bool = False
        self._l42_trim_ctx_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        if getattr(aux_hidden_states[0], "_l42_trim_skip_dspark", False):
            self._l42_trim_skip_ctx = True
            return
        trim_kept_idx = getattr(aux_hidden_states[0], "_l42_trim_kept_idx", None)
        if trim_kept_idx is not None and len(aux_hidden_states) == 3:
            k_rows = int(aux_hidden_states[0].shape[0])
            if k_rows == 0:
                self._l42_trim_skip_ctx = True
                return
            joined_k = torch.cat(aux_hidden_states, dim=-1)
            proj_k = self.main_proj(joined_k)
            if proj_k.is_cuda and proj_k.dtype == torch.bfloat16:
                norm_k = torch.empty_like(proj_k)
                ops.rms_norm(
                    norm_k,
                    proj_k,
                    self.main_norm.weight,
                    self.main_norm.variance_epsilon,
                )
            else:
                norm_k = self.main_norm(proj_k)
            kv_k = self.context_wkv_proj(norm_k).view(
                k_rows, self.num_dspark_layers, self.config.head_dim
            )
            kv_parts_k = []
            for i, layer in enumerate(self.layers):
                src_i = kv_k[:, i, :].contiguous()
                if src_i.is_cuda and src_i.dtype == torch.bfloat16:
                    dst_i = torch.empty_like(src_i)
                    ops.rms_norm(
                        dst_i,
                        src_i,
                        layer.attn.kv_norm.weight,
                        layer.attn.kv_norm.variance_epsilon,
                    )
                else:
                    dst_i = layer.attn.kv_norm(src_i)
                kv_parts_k.append(dst_i)
            self._l42_trim_ctx_kv = (torch.stack(kv_parts_k, dim=1), trim_kept_idx)
            return
        sp_t = getattr(aux_hidden_states[0], "_sp_num_tokens", None)
        if (
            sp_t is not None
            and len(aux_hidden_states) == 3
            and aux_hidden_states[0].dtype == torch.bfloat16
            and can_use_prequant_fp8(self.main_proj)
            and can_use_prequant_fp8(self.context_wkv_proj)
        ):
            L = aux_hidden_states[0].shape[0]
            q_join, s_join = join3_fp8_quant_deepgemm(
                aux_hidden_states[0], aux_hidden_states[1], aux_hidden_states[2]
            )
            proj_local = torch.empty(
                (L, self.hidden_size),
                dtype=torch.bfloat16,
                device=q_join.device,
            )
            apply_fp8_linear_into(self.main_proj, q_join, proj_local, scale=s_join)
            q_mx, s_mx = rmsnorm_fp8_quant_deepgemm(
                proj_local, self.main_norm.weight, self.main_norm.variance_epsilon
            )
            kv_local = torch.empty(
                (L, self.num_dspark_layers * self.config.head_dim),
                dtype=torch.bfloat16,
                device=q_join.device,
            )
            apply_fp8_linear_into(
                self.context_wkv_proj, q_mx, kv_local, scale=s_mx
            )
            kv_local_3d = kv_local.view(L, self.num_dspark_layers, self.config.head_dim)
            kv_parts = []
            for i, layer in enumerate(self.layers):
                src_i = kv_local_3d[:, i, :].contiguous()
                dst_i = torch.empty_like(src_i)
                ops.rms_norm(
                    dst_i,
                    src_i,
                    layer.attn.kv_norm.weight,
                    layer.attn.kv_norm.variance_epsilon,
                )
                kv_parts.append(dst_i)
            kv_normed = torch.stack(kv_parts, dim=1)
            self._sp_local_context_kv = (
                kv_normed,
                int(sp_t),
                min(int(sp_t), out.shape[0]),
            )
            return

        if sp_t is not None:
            from vllm.distributed import tensor_model_parallel_all_gather

            aux_hidden_states = [
                tensor_model_parallel_all_gather(h.contiguous(), dim=0)[:sp_t]
                for h in aux_hidden_states
            ]
        rows = out.shape[0]
        if (
            rows > 64
            and len(aux_hidden_states) == 3
            and aux_hidden_states[0].dtype == torch.bfloat16
            and can_use_prequant_fp8(self.main_proj)
        ):
            q_join, s_join = join3_fp8_quant_deepgemm(
                aux_hidden_states[0][:rows],
                aux_hidden_states[1][:rows],
                aux_hidden_states[2][:rows],
            )
            proj = torch.empty(
                (rows, self.hidden_size),
                dtype=torch.bfloat16,
                device=out.device,
            )
            apply_fp8_linear_into(self.main_proj, q_join, proj, scale=s_join)
            ops.rms_norm(
                out, proj, self.main_norm.weight, self.main_norm.variance_epsilon
            )
            return
        if (
            self._tl_dspark_ready
            and rows <= 64
            and len(aux_hidden_states) == 3
            and out.is_cuda
            and aux_hidden_states[0].dtype == torch.bfloat16
            and self.hidden_size % 128 == 0
        ):
            from vllm.distributed import tensor_model_parallel_all_gather
            from vllm.models.deepseek_v4_1.tilelang import columns
            from vllm.models.deepseek_v4_1.tilelang.linear import (
                _apply_block32,
                provide_mxfp8,
            )

            parts = [
                h[:rows] if h[:rows].is_contiguous() else h[:rows].contiguous()
                for h in aux_hidden_states
            ]
            joined = out.new_empty((rows, 3 * self.hidden_size))
            joined_cast = columns.join_columns_and_cast_mxfp8(parts, joined)
            shard_dec = getattr(self.main_proj, "tilelang_shard_decode", None)
            part_n = getattr(self.main_proj, "part_output_size", 0)
            with provide_mxfp8(joined_cast):
                if shard_dec is not None and part_n > 0:
                    proj_local = _apply_block32(
                        self.main_proj, joined, out_cols=part_n
                    )
                    proj = tensor_model_parallel_all_gather(proj_local, dim=-1)
                else:
                    proj = self.main_proj(joined)
            ops.rms_norm(
                out, proj, self.main_norm.weight, self.main_norm.variance_epsilon
            )
            return
        joined = torch.cat([h[:rows] for h in aux_hidden_states], dim=-1)
        proj = self.main_proj(joined)
        if out.is_cuda and proj.dtype == torch.bfloat16:
            ops.rms_norm(
                out, proj, self.main_norm.weight, self.main_norm.variance_epsilon
            )
        else:
            out.copy_(self.main_norm(proj))

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        main_x: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        from vllm import _custom_ops as ops

        if getattr(self, "_l42_trim_skip_ctx", False):
            self._l42_trim_skip_ctx = False
            return
        trim_cached = getattr(self, "_l42_trim_ctx_kv", None)
        if trim_cached is not None:
            self._l42_trim_ctx_kv = None
            kv_normed_k, kept_idx = trim_cached
            pos_k = context_positions[kept_idx]
            for i, (layer, kv) in enumerate(
                zip(self.layers, kv_normed_k.unbind(1), strict=True)
            ):
                slot_mapping = (
                    None if context_slot_mappings is None else context_slot_mappings[i]
                )
                if slot_mapping is None:
                    continue
                _insert_context_kv(
                    layer.attn, kv.contiguous(), pos_k, slot_mapping[kept_idx]
                )
            return
        sp_cached = getattr(self, "_sp_local_context_kv", None)
        if sp_cached is not None:
            self._sp_local_context_kv = None
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            from .sp_prefill import ErnieSPRows

            kv_local_normed, sp_total, valid_rows = sp_cached
            sp_rows = ErnieSPRows(
                num_tokens=sp_total,
                world_size=get_tensor_model_parallel_world_size(),
                rank=get_tensor_model_parallel_rank(),
            )
            all_kv = (
                sp_rows.gather(kv_local_normed.view(kv_local_normed.shape[0], -1))[
                    :valid_rows
                ]
                .view(valid_rows, self.num_dspark_layers, self.config.head_dim)
            )
            for i, (layer, kv) in enumerate(
                zip(self.layers, all_kv.unbind(1), strict=True)
            ):
                slot_mapping = (
                    None if context_slot_mappings is None else context_slot_mappings[i]
                )
                if slot_mapping is None:
                    continue
                _insert_context_kv(
                    layer.attn, kv.contiguous(), context_positions, slot_mapping
                )
            return

        all_kv = self.context_wkv_proj(main_x).view(
            main_x.shape[0], self.num_dspark_layers, self.config.head_dim
        )
        if (
            self._tl_dspark_ready
            and len(self.layers) == 3
            and all_kv.is_cuda
            and all_kv.dtype == torch.bfloat16
            and all_kv.is_contiguous()
            and context_slot_mappings is not None
            and len(context_slot_mappings) == 3
            and all(
                s is not None
                and s.is_contiguous()
                and s.dtype in (torch.int32, torch.int64)
                and s.dtype == context_slot_mappings[0].dtype
                for s in context_slot_mappings
            )
        ):
            a0, a1, a2 = (lyr.attn for lyr in self.layers)
            c0 = a0.swa_cache_layer.kv_cache
            c1 = a1.swa_cache_layer.kv_cache
            c2 = a2.swa_cache_layer.kv_cache
            bsize = int(a0.swa_cache_layer.block_size)
            if (
                c0.dtype == torch.uint8
                and c1.dtype == torch.uint8
                and c2.dtype == torch.uint8
                and c0.stride(-1) == 1
                and c1.stride(-1) == 1
                and c2.stride(-1) == 1
                and a0.head_dim == 512
                and a0.nope_head_dim == 448
                and a0.rope_head_dim == 64
                and bsize in self._ctx_block_sizes
                and bsize == a1.swa_cache_layer.block_size == a2.swa_cache_layer.block_size
                and a0.kv_norm.variance_epsilon
                == a1.kv_norm.variance_epsilon
                == a2.kv_norm.variance_epsilon
            ):
                from .dspark_kernels import ernie_context_kv_front_3layer

                ernie_context_kv_front_3layer(
                    all_kv,
                    [a0.kv_norm.weight, a1.kv_norm.weight, a2.kv_norm.weight],
                    float(a0.kv_norm.variance_epsilon),
                    context_positions,
                    a0.rotary_emb.cos_sin_cache,
                    [c0, c1, c2],
                    context_slot_mappings,  # type: ignore[arg-type]
                    bsize,
                )
                return
        for i, (layer, kv) in enumerate(
            zip(self.layers, all_kv.unbind(1), strict=True)
        ):
            slot_mapping = (
                None if context_slot_mappings is None else context_slot_mappings[i]
            )
            attn = layer.attn
            if kv.is_cuda and kv.dtype == torch.bfloat16:
                kv_c = kv if kv.is_contiguous() else kv.contiguous()
                kv_n = torch.empty_like(kv_c)
                ops.rms_norm(
                    kv_n, kv_c, attn.kv_norm.weight, attn.kv_norm.variance_epsilon
                )
                kv = kv_n
            else:
                kv = attn.kv_norm(kv)
            if slot_mapping is None:
                continue
            _insert_context_kv(attn, kv, context_positions, slot_mapping)

    def finalize_mhc_broadcast_weights(self) -> None:
        if not self.layers:
            return
        layer = self.layers[0]
        broadcast = (
            layer.hc_attn_fn.detach()
            .view(-1, layer.hc_mult, layer.hidden_size)
            .sum(dim=1)
        )
        if layer.hc_attn_fn_broadcast is None:
            layer.hc_attn_fn_broadcast = broadcast
        else:
            layer.hc_attn_fn_broadcast.copy_(broadcast)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        hidden_states = (
            inputs_embeds
            if self.layers and self.layers[0].hc_attn_fn_broadcast is not None
            else inputs_embeds.unsqueeze(-2).repeat(1, self.hc_mult, 1)
        )
        residual = post_mix = res_mix = None
        for layer in self.layers:
            hidden_states, residual, post_mix, res_mix = layer(
                hidden_states, positions, post_mix, res_mix, residual
            )
        if hidden_states.shape[0] <= 64:
            from vllm.models.deepseek_v4_1 import l2_prefetch

            l2_prefetch.join()
        hidden_states = mhc_post_tilelang(hidden_states, residual, post_mix, res_mix)
        return hc_head_fused_kernel_tilelang(
            hidden_states,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            self.rms_norm_eps,
            self.hc_eps,
        )


class Ernie5_5DSparkForCausalLM(nn.Module):
    has_own_embed_tokens = False
    has_own_lm_head = False
    draft_id_to_target_id = None
    # Empirically fitted 7-step IRLS warm prior for ERNIE 5.5 DSpark margin-aware
    # confidence head (applies to ERNIE only; DeepSeek keeps its 5-step defaults).
    confidence_margin_warm_slope: float = 0.60
    confidence_margin_warm_intercepts: tuple[float, ...] = (
        -1.65,
        -1.35,
        -1.60,
        -1.40,
        -1.55,
        -1.70,
        -1.45,
    )
    acceptance_refit_interval: int = 50

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        self.mxfp4_experts = use_ernie5_5_mxfp4_experts(vllm_config)
        self.tilelang_fp8 = use_ernie5_5_tilelang_fp8(vllm_config)
        self.model = Ernie5_5DSparkModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        use_tl = vllm_config.kernel_config.linear_backend == "tilelang"
        draft_head_env = (
            os.environ.get("SPARK_ERNIE_DRAFT_HEAD_QUANT", "mxfp4").strip().lower()
        )
        draft_head_mxfp4 = (
            use_tl
            and draft_head_env == "mxfp4"
            and self.config.hidden_size % 128 == 0
            and vllm_config.model_config.dtype == torch.bfloat16
        )
        # Replaced by the target's lm_head after loading unless draft_head_mxfp4
        # creates a dedicated MXFP4 proposal head (leaving target.lm_head untouched).
        self.lm_head: Ernie5_5ParallelLMHead | None = None
        if draft_head_mxfp4:
            cand_head = Ernie5_5ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=_Mxfp4VocabQuantConfig(),
                prefix=maybe_prefix(prefix, "lm_head"),
                lm_head_quantization=None,
            )
            if cand_head.num_embeddings_per_partition % 64 == 0:
                self.has_own_lm_head = True
                cand_head.tilelang_mxfp4_head = True
                cand_head.tilelang_max_rows = max(
                    64,
                    vllm_config.scheduler_config.max_num_seqs
                    * vllm_config.speculative_config.num_speculative_tokens,
                )
                self.lm_head = cand_head
        if getattr(self.config, "dspark_bundled_in_target", False):
            self.checkpoint_weight_name_prefixes = (
                (_BUNDLED_PREFIX, "lm_head.", "model.lm_head.")
                if self.has_own_lm_head
                else (_BUNDLED_PREFIX,)
            )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def cache_mask_embed(self, mask_token_id: int) -> None:
        import torch.distributed as _dist
        from vllm.distributed import get_tp_group as _get_tp_group
        _tp = _get_tp_group()
        if _tp.world_size > 1 and _tp.cpu_group is not None:
            _dist.barrier(group=_tp.cpu_group)
        self.model.cache_mask_embed(mask_token_id)

    def embed_query_block(
        self,
        input_ids: torch.Tensor,
        block_size: int,
        mask_token_id: int | None = None,
    ) -> torch.Tensor:
        return self.model.embed_query_block(input_ids, block_size, mask_token_id)

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.combine_hidden_states(aux_hidden_states)

    def combine_aux_hidden_states_into(
        self, aux_hidden_states: list[torch.Tensor], out: torch.Tensor
    ) -> None:
        self.model.combine_aux_hidden_states_into(aux_hidden_states, out)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.attn.swa_cache_layer.prefix for layer in self.model.layers]

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mappings
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Multimax comes after the Markov bias, in postprocess_draft_logits.
        return self.logits_processor(self.lm_head, self.model.norm(hidden_states))

    def postprocess_draft_logits(self, logits: torch.Tensor) -> torch.Tensor:
        # Keep masked (-inf) logits masked; multimax would make them NaN.
        neg_inf = logits.isneginf()
        return self.lm_head.multimax(logits).masked_fill_(neg_inf, float("-inf"))

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.compute_logits(hidden_states)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.embed(token_ids)

    def markov_embed_table(self) -> torch.Tensor | None:
        w1 = self.model.markov_head.markov_w1
        return w1.weight if type(w1) is nn.Embedding else None

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    @property
    def vocab_parallel_greedy(self) -> bool:
        return not self.model.markov_head.markov_w2.disable_tp

    @property
    def draft_vocab_shard(self) -> tuple[int, int]:
        assert self.lm_head is not None
        head = self.lm_head.shard_indices
        markov = self.model.markov_head.markov_w2.shard_indices
        shard = head.org_vocab_start_index, head.num_org_elements
        if shard != (markov.org_vocab_start_index, markov.num_org_elements):
            raise RuntimeError(
                "Vocabulary-parallel greedy drafting needs the draft head and Markov "
                f"projection sharded alike: {head} != {markov}"
            )
        return shard

    def compute_draft_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.lm_head is not None
        return self.logits_processor(
            self.lm_head, self.model.norm(hidden_states), skip_gather=True
        )

    def markov_bias_local(self, markov_embed: torch.Tensor) -> torch.Tensor:
        w2 = self.model.markov_head.markov_w2
        if (
            self.logits_processor.use_tilelang_vocab_projection
            and hasattr(w2, "tilelang_vocab")
            and self.logits_processor.soft_cap is None
            and self.logits_processor.scale == 1.0
        ):
            from vllm.models.deepseek_v4_1.tilelang.vocab import project_head

            n = int(w2.weight.shape[0])
            rows = markov_embed.shape[0]
            dtype = getattr(w2, "tilelang_vocab_dtype", torch.bfloat16)
            scratch = getattr(w2, "_tilelang_vocab_bias_scratch", None)
            if (
                scratch is None
                or scratch.device != markov_embed.device
                or scratch.dtype != dtype
                or scratch.shape[0] < rows
                or scratch.shape[1] != n
            ):
                cap = max(rows, getattr(w2, "tilelang_max_rows", rows) or rows)
                scratch = torch.empty(
                    (cap, n), dtype=dtype, device=markov_embed.device
                )
                w2._tilelang_vocab_bias_scratch = scratch
            return project_head(w2, markov_embed, out=scratch[:rows])
        return self.logits_processor(w2, markov_embed, skip_gather=True)

    @property
    def draft_logits_local_layout(self) -> tuple[torch.dtype, int, int]:
        assert self.lm_head is not None
        return (
            self.logits_processor.head_dtype,
            self.lm_head.num_embeddings_per_partition,
            self.model.markov_head.markov_w2.num_embeddings_per_partition,
        )

    @property
    def fuses_markov_greedy(self) -> bool:
        from vllm.models.deepseek_v4_1.nvidia.dspark import (
            _is_packed_head,
            _is_plain_bf16_head,
        )

        w2 = self.model.markov_head.markov_w2
        processor = self.logits_processor
        return (
            processor.use_tilelang_vocab_projection
            and processor.scale == 1.0
            and processor.soft_cap is None
            and not hasattr(w2, "mxfp4_in_features")
            and (_is_packed_head(w2) or _is_plain_bf16_head(w2))
        )

    @property
    def supports_unfused_markov_greedy(self) -> bool:
        w2 = self.model.markov_head.markov_w2
        processor = self.logits_processor
        return (
            processor.use_tilelang_vocab_projection
            and processor.scale == 1.0
            and processor.soft_cap is None
            and hasattr(w2, "mxfp4_in_features")
        )

    def markov_greedy_pairs_local(
        self,
        markov_embed: torch.Tensor,
        base_logits: torch.Tensor,
        pairs: torch.Tensor,
        *,
        top2: bool = False,
    ) -> None:
        from vllm.models.deepseek_v4_1.tilelang.vocab import (
            project_head_markov_greedy_pairs,
        )

        vocab_start, shard_vocab = self.draft_vocab_shard
        project_head_markov_greedy_pairs(
            self.model.markov_head.markov_w2,
            markov_embed,
            base_logits,
            vocab=shard_vocab,
            vocab_start=vocab_start,
            out=pairs,
            top2=top2,
        )

    @property
    def fuses_screened_markov_greedy(self) -> bool:
        w2 = self.model.markov_head.markov_w2
        return (
            self.fuses_markov_greedy
            and self.lm_head is not None
            and hasattr(self.lm_head, "tilelang_vocab_markov_refine")
            and hasattr(w2, "tilelang_vocab_markov_screen")
            and getattr(self.lm_head, "tilelang_vocab_dtype", None)
            == getattr(w2, "tilelang_vocab_dtype", None)
        )

    def screen_draft_logits_local(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.lm_head is not None
        from vllm.models.deepseek_v4_1.tilelang.vocab import screen_head_base

        _, shard_vocab = self.draft_vocab_shard
        normed = self.model.norm(hidden_states)
        u_base, x_norm = screen_head_base(self.lm_head, normed, vocab=shard_vocab)
        return normed, u_base, x_norm

    def screened_markov_greedy_pairs_local(
        self,
        markov_embed: torch.Tensor,
        x_step: torch.Tensor,
        u_base_step: torch.Tensor,
        x_norm_step: torch.Tensor,
        pairs: torch.Tensor,
        *,
        top2: bool = False,
    ) -> None:
        assert self.lm_head is not None
        from vllm.models.deepseek_v4_1.tilelang.vocab import (
            project_head_screened_markov_greedy_pairs,
        )

        vocab_start, shard_vocab = self.draft_vocab_shard
        project_head_screened_markov_greedy_pairs(
            self.lm_head,
            self.model.markov_head.markov_w2,
            x_step,
            u_base_step,
            x_norm_step,
            markov_embed,
            vocab=shard_vocab,
            vocab_start=vocab_start,
            out=pairs,
            top2=top2,
        )

    def apply_markov_bias_topk(
        self,
        markov_embed: torch.Tensor,
        values: torch.Tensor,
        index: torch.Tensor,
    ) -> torch.Tensor:
        """Add Markov bias + multimax only to the top-k base-logit candidates."""
        w2 = self.model.markov_head.markov_w2
        weight = w2.weight[index]
        bias = torch.bmm(weight, markov_embed.to(weight.dtype).unsqueeze(-1))
        bias = bias.squeeze(-1).to(values.dtype)
        if self.logits_processor.scale != 1.0:
            bias = bias * self.logits_processor.scale
        return self.lm_head.multimax((values + bias).float()).to(values.dtype)

    def apply_markov_bias_gathered(
        self,
        markov_embed: torch.Tensor,
        logits: torch.Tensor,
        values: torch.Tensor,
        index: torch.Tensor,
    ) -> torch.Tensor:
        cand = self.apply_markov_bias_topk(markov_embed, values, index)
        return logits.scatter_(1, index, cand.to(logits.dtype))

    def compute_confidence(
        self,
        head_hidden: torch.Tensor,
        markov_embed: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.model.confidence_head is not None
        head = self.model.confidence_head
        if hasattr(head, "probability"):
            return head.probability(head_hidden, markov_embed, out)
        probs = torch.sigmoid(head(head_hidden, markov_embed))
        if out is not None:
            out.copy_(probs)
            return out
        return probs

    @property
    def confidence_takes_margin(self) -> bool:
        return bool(getattr(self.model.confidence_head, "takes_margin", False))

    def compute_and_calibrate_confidence(
        self,
        head_hidden: torch.Tensor,
        markov_embed: torch.Tensor,
        out: torch.Tensor,
        estimator: object,
        idx_mapping: torch.Tensor,
        margins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.confidence_takes_margin:
            margins = None
        assert self.model.confidence_head is not None
        head = self.model.confidence_head
        if (
            estimator is not None
            and hasattr(head, "probability_and_calibrate")
            and head_hidden.is_cuda
            and idx_mapping.dtype == torch.int32
            and idx_mapping.is_contiguous()
            and idx_mapping.numel() == head_hidden.shape[0]
        ):
            return head.probability_and_calibrate(
                head_hidden,
                markov_embed,
                out,
                estimator.slope,
                estimator.intercepts,
                idx_mapping,
                estimator.features,
                estimator.predictions,
                *(() if margins is None else (margins,)),
            )
        probs = self.compute_confidence(head_hidden, markov_embed, out=out)
        if margins is not None:
            from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
                add_margin_to_confidence_probs,
            )

            add_margin_to_confidence_probs(probs, margins)
        if estimator is not None:
            num_steps = estimator.num_speculative_steps
            estimator.calibrate_confidence_probs(
                probs.view(-1, num_steps), idx_mapping
            )
        return probs

    def _map_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for name, loaded_weight in weights:
            if name.startswith(_TARGET_OWNED):
                if self.has_own_lm_head and name.startswith(
                    ("lm_head.", "model.lm_head.")
                ):
                    norm_name = name.removeprefix("model.")
                    if norm_name in (
                        "lm_head.multimax_ranges",
                        "lm_head.multimax_ts",
                    ):
                        assert self.lm_head is not None
                        leaf = norm_name.partition(".")[2]
                        getattr(self.lm_head, leaf).copy_(
                            materialize_weight(loaded_weight)
                        )
                        continue
                    yield norm_name, loaded_weight
                continue
            if name in _DSPARK_RENAMES:
                name = _DSPARK_RENAMES[name]
                if "confidence_head." in name:
                    if self.model.confidence_head is None:
                        continue
                    loaded_weight = materialize_weight(loaded_weight).to(torch.float32)
                yield name, loaded_weight
                continue
            if name == "model.markov_head.markov_w1.weight":
                # Stored as [rank, vocab]; nn.Embedding wants [vocab, rank].
                yield name, materialize_weight(loaded_weight).t().contiguous()
                continue
            if ".self_attn.linear_kv_proj." in name:
                # Each stage's context KV comes from the shared projection;
                # keep the leaf so FP8 `weight_scale_inv` loads alongside.
                layer_idx, _, leaf = name.removeprefix("model.layers.").partition(
                    ".self_attn.linear_kv_proj."
                )
                context_weight = loaded_weight.detach()
                context_weight.shard_id = int(layer_idx)
                yield f"model.context_wkv_proj.{leaf}", context_weight
            mapped = ernie5_5_mapper._map_name_with_shard(name)
            if mapped is None:
                continue
            name, shard_id = mapped
            if shard_id is not None:
                loaded_weight.shard_id = shard_id
            yield name, loaded_weight

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        # Lets the loader skip the bundling target's shards without draft weights.
        bundled = getattr(self.config, "dspark_bundled_in_target", False)
        if not bundled:
            return False
        if name.startswith(_BUNDLED_PREFIX):
            return False
        if self.has_own_lm_head and name.startswith(("lm_head.", "model.lm_head.")):
            return False
        return True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if getattr(self.config, "dspark_bundled_in_target", False):
            weights = _unbundle_dspark_weights(
                weights, keep_lm_head=self.has_own_lm_head
            )
        loaded_params = load_ernie5_5_weights(
            self,
            self._map_weights(weights),
            ernie5_5_expert_mapping(self, self.config),
        )
        if self.model.confidence_head is not None and not any(
            "confidence_head." in name for name in loaded_params
        ):
            self.model.confidence_head = None
        # Replaced by the target's modules, so nothing to load for them.
        # When `has_own_lm_head` uses streaming MXFP4, `lm_head.weight_scale` is
        # populated alongside `lm_head.weight` by the streaming weight loader.
        shared_prefixes = (
            ("model.embed_tokens.", "lm_head.weight_scale")
            if self.has_own_lm_head
            else ("lm_head.", "model.embed_tokens.")
        )
        loaded_params.update(
            name
            for name, _ in self.named_parameters()
            if name.startswith(shared_prefixes)
        )
        if self.has_own_lm_head and self.lm_head is not None and hasattr(
            self.lm_head, "mxfp4_in_features"
        ):
            self.lm_head.tilelang_vocab_dtype = (
                self.logits_processor.head_dtype or torch.bfloat16
            )
            logger.info_once(
                "Stream-quantized DSpark draft.lm_head (%d x %d) to SM120 MXFP4 (%.2f MiB).",
                int(self.lm_head.weight.shape[0]),
                int(self.lm_head.mxfp4_in_features),
                (self.lm_head.weight.nbytes + self.lm_head.weight_scale.nbytes)
                / (1024 * 1024),
            )
        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params

    def declare_kernels(self) -> None:
        from vllm.models.deepseek_v4_1.tilelang.vocab import prepare_mxfp4_head

        w2 = self.model.markov_head.markov_w2
        if hasattr(w2, "mxfp4_in_features"):
            prepare_mxfp4_head(
                w2, getattr(w2, "tilelang_vocab_dtype", torch.bfloat16)
            )
        if self.has_own_lm_head and self.lm_head is not None and hasattr(
            self.lm_head, "mxfp4_in_features"
        ):
            prepare_mxfp4_head(
                self.lm_head,
                getattr(self.lm_head, "tilelang_vocab_dtype", torch.bfloat16),
            )

    def _quantize_mxfp4_head(self, head: nn.Module, label: str) -> None:
        from vllm.model_executor.utils import replace_parameter
        from vllm.models.deepseek_v4_1.tilelang.vocab import quantize_mxfp4_weight

        w = head.weight.contiguous()
        n, k = int(w.shape[0]), int(w.shape[1])
        packed, sf_packed = quantize_mxfp4_weight(w)
        replace_parameter(head, "weight", packed)
        replace_parameter(head, "weight_scale", sf_packed)
        head.mxfp4_in_features = k
        head.tilelang_vocab_dtype = self.logits_processor.head_dtype or torch.bfloat16
        logger.info_once(
            "Quantized DSpark %s (%d x %d) to SM120 MXFP4 (%.2f MiB).",
            label,
            n,
            k,
            (packed.nbytes + sf_packed.nbytes) / (1024 * 1024),
        )

    def process_weights_after_loading(self) -> None:
        fold_vha(self)
        self.model.finalize_mhc_broadcast_weights()
        w2 = self.model.markov_head.markov_w2
        quantized_any = False
        if getattr(w2, "tilelang_mxfp4_head", False) and not hasattr(
            w2, "mxfp4_in_features"
        ):
            self._quantize_mxfp4_head(w2, "markov_w2")
            quantized_any = True
        if (
            self.has_own_lm_head
            and self.lm_head is not None
            and getattr(self.lm_head, "tilelang_mxfp4_head", False)
            and not hasattr(self.lm_head, "mxfp4_in_features")
        ):
            self._quantize_mxfp4_head(self.lm_head, "draft.lm_head")
            quantized_any = True
        if quantized_any:
            torch.cuda.empty_cache()
        from .moe import Ernie5_5MoE

        packed_gates = sum(
            1
            for m in self.modules()
            if isinstance(m, Ernie5_5MoE) and m.pack_gate_bf16()
        )
        if packed_gates:
            logger.info_once(
                "Packed %d DSpark MoE router gates into lossless 12-bit BF16 for decode.",
                packed_gates,
            )
        from vllm.models.deepseek_v4_1 import l2_prefetch

        if l2_prefetch.warmup():
            layers = list(self.model.layers)
            for idx, layer in enumerate(layers):
                layer.build_l2_prefetch(
                    layers[idx + 1] if idx + 1 < len(layers) else None
                )
            l2_prefetch.logger.info_once(
                "ERNIE 5.5 DSpark L2 weight prefetch enabled across %d layers",
                len(layers),
            )
