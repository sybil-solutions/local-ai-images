# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from itertools import chain
from typing import Any

import torch
from compressed_tensors.quantization import QuantizationArgs
from torch import nn

from vllm.config import VllmConfig, set_current_vllm_config
import os

from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.model_executor.parameter import BlockQuantScaleParameter
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.hy_v4 import HYV4Config
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_default_torch_dtype

from ..common.dfly_target_reuse import target_kv_layer_names
from ..common.mrope import set_token_rope
from ..dfly_config import HYV4DFlySpeculatorConfig
from .model import HYV4DecoderLayer
from .moe import HYV4FeedForward


def _flatten_config_groups(groups: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested compressed-tensors config_groups (e.g. dfly_private_lm_head,
    dfly_lc_proj nested under draft_fp8_block_dfly)."""
    flat: dict[str, Any] = {}
    for name, grp in groups.items():
        if not isinstance(grp, Mapping):
            continue
        nested = {
            k: v for k, v in grp.items() if isinstance(v, Mapping) and "targets" in v
        }
        flat[name] = {k: v for k, v in grp.items() if k not in nested}
        if nested:
            flat.update(_flatten_config_groups(nested))
    return flat


class HYV4DFlyQuantizationConfig(CompressedTensorsConfig):
    """Match draft linears against their checkpoint paths, without rewriting regexes."""

    model_prefix: str
    root_prefix: str

    @classmethod
    def for_model(
        cls, source: CompressedTensorsConfig, model_prefix: str
    ) -> "HYV4DFlyQuantizationConfig":
        if source.config is None:
            raise ValueError("DFly requires serialized compressed-tensors metadata")
        raw_config = deepcopy(source.config)
        if isinstance(raw_config.get("config_groups"), Mapping):
            raw_config["config_groups"] = _flatten_config_groups(
                raw_config["config_groups"]
            )
        config = cls.from_config(raw_config)
        assert isinstance(config, cls)
        config.model_prefix = f"{model_prefix}."
        config.root_prefix = (
            model_prefix.removesuffix("model") if model_prefix.endswith("model") else ""
        )
        config.packed_modules_mapping = source.packed_modules_mapping.copy()
        return config

    def get_scheme_dict(self, layer: nn.Module, layer_name: str | None = None):
        if layer_name is not None:
            if layer_name.startswith(self.model_prefix):
                local_name = layer_name.removeprefix(self.model_prefix)
                local_name = local_name.removeprefix("layers.")
                layer_name = f"model.dfly_layers.{local_name}"
            elif layer_name in (f"{self.root_prefix}lm_head", "lm_head"):
                layer_name = "model.dfly_layers.lm_head"
        scheme = super().get_scheme_dict(layer, layer_name)
        if scheme is not None:
            weights = scheme["weights"]
            activations = scheme["input_activations"]
            is_fp8_block = (
                isinstance(weights, QuantizationArgs)
                and isinstance(activations, QuantizationArgs)
                and self._is_fp8_w8a8(weights, activations)
                and weights.num_bits == activations.num_bits == 8
                and weights.block_structure == [128, 128]
                and activations.dynamic
            )
            is_w4a8_int4 = (
                isinstance(weights, QuantizationArgs)
                and isinstance(activations, QuantizationArgs)
                and self._is_fp8_w4a8(weights, activations)
                and weights.group_size == 128
            )
            if not (is_fp8_block or is_w4a8_int4):
                raise ValueError(
                    "HYV4 DFly draft layers require BF16 or blockwise FP8 "
                    "(or W4A8 INT4)"
                )
        return scheme


class HYV4DFlyFusion(nn.Module):
    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        self.mode = getattr(config, "mtp_fusion", "slot0")
        self.enorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * d, d, bias=False, prefix=f"{prefix}.eh_proj", quant_config=quant_config
        )
        self.gate = nn.Parameter(torch.empty(d), requires_grad=False)
        self.gate1: nn.Parameter | None = (
            nn.Parameter(torch.empty(d), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )
        self.gate2: nn.Parameter | None = (
            nn.Parameter(torch.empty(d), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )

    def forward(
        self, blocks: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        if blocks.ndim == 2:
            fused, _ = self.eh_proj(
                torch.cat((self.enorm(blocks), self.hnorm(target_hidden)), -1)
            )
            return blocks + self.gate * fused
        anchors = blocks[:, 0]
        fused, _ = self.eh_proj(
            torch.cat((self.enorm(anchors), self.hnorm(target_hidden)), -1)
        )
        blocks[:, 0] = anchors + self.gate * fused
        if self.gate1 is not None and blocks.shape[1] > 1:
            blocks[:, 1] = blocks[:, 1] + self.gate1 * fused
        if self.gate2 is not None and blocks.shape[1] > 2:
            blocks[:, 2] = blocks[:, 2] + self.gate2 * fused
        return blocks


class HYV4DFlyHiddenCorrection(nn.Module):
    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        intermediate = config.hidden_correction_intermediate_size
        self.hidden_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d,
            [intermediate, intermediate],
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            quant_config=quant_config,
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate,
            d,
            bias=False,
            prefix=f"{prefix}.down_proj",
            quant_config=quant_config,
        )

    def forward(
        self, hidden: torch.Tensor, previous_embed: torch.Tensor
    ) -> torch.Tensor:
        combined = torch.cat(
            (self.hidden_norm(hidden), self.embed_norm(previous_embed)), -1
        )
        gate_up, _ = self.gate_up_proj(combined)
        delta, _ = self.down_proj(self.act(gate_up))
        return hidden + delta


class HYV4DFlyLogitCorrection(nn.Module):
    """Low-rank logit correction:
    `logits + out_proj(slot_scale[s] * down_proj(swiglu(norm(h) :: norm(E(prev)))))`.
    """

    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        intermediate = config.logit_correction_intermediate_size or d
        rank = config.logit_correction_rank
        num_slots = config.logit_correction_num_slots
        self.rank = rank
        self.hidden_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d,
            [intermediate, intermediate],
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            quant_config=quant_config,
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate,
            rank,
            bias=False,
            prefix=f"{prefix}.down_proj",
            quant_config=quant_config,
        )
        self.out_proj = ColumnParallelLinear(
            rank,
            config.vocab_size,
            bias=False,
            gather_output=True,
            prefix=f"{prefix}.out_proj",
            quant_config=quant_config,
        )
        self.slot_scale: nn.Parameter | None = (
            nn.Parameter(torch.ones(num_slots), requires_grad=False)
            if num_slots is not None
            else None
        )

    def forward(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        previous_embed: torch.Tensor,
        slot: int | None = None,
        *,
        inplace: bool = False,
        return_delta_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat(
            (
                self.hidden_norm(hidden),
                self.embed_norm(previous_embed.to(hidden.dtype)),
            ),
            -1,
        )
        gate_up, _ = self.gate_up_proj(combined)
        low, _ = self.down_proj(self.act(gate_up))
        if self.slot_scale is not None:
            if slot is None:
                raise ValueError("LogitCorrection with slot_scale requires slot")
            low = low * self.slot_scale[slot].to(low.dtype)
        delta, _ = self.out_proj(low)
        delta = delta.to(logits.dtype)
        if return_delta_only:
            return delta, low
        corrected = (
            logits.add_(delta) if inplace and logits.is_contiguous() else logits + delta
        )
        return corrected, low


class HYV4DFlyConfidenceHead(nn.Module):
    """Per-position acceptance predictor: one logit per draft slot."""

    def __init__(self, input_size: int):
        super().__init__()
        self.proj = nn.Linear(input_size, 1)

    def forward(
        self, hidden: torch.Tensor, lc_low: torch.Tensor | None = None
    ) -> torch.Tensor:
        if lc_low is not None:
            hidden = torch.cat((hidden, lc_low.to(hidden.dtype)), dim=-1)
        return self.proj(hidden.to(self.proj.weight.dtype)).squeeze(-1).float()


class HYV4DFlyFeedForward(HYV4FeedForward):
    """Keep the module identity while waiting for the streamed FFN width."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ):
        nn.Module.__init__(self)
        self._kwargs: dict[str, Any] = dict(
            hidden_size=hidden_size,
            hidden_act=hidden_act,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=prefix,
        )
        self.register_buffer("_placement", torch.empty(0), persistent=False)

    def materialize(self, intermediate_size: int) -> None:
        with (
            torch.device(self._placement.device),
            set_default_torch_dtype(self._placement.dtype),
        ):
            mlp = HYV4FeedForward(intermediate_size=intermediate_size, **self._kwargs)
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self.act_fn = mlp.act_fn


class HYV4DFlyDecoderLayer(HYV4DecoderLayer):
    feed_forward_cls: type[HYV4FeedForward] = HYV4DFlyFeedForward


class HYV4DFlyModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        spec = vllm_config.speculative_config
        assert spec is not None
        config = deepcopy(spec.draft_model_config.hf_config)
        if config.model_type != "hy_v4_dfly":
            raise ValueError("Expected a derived hy_v4_dfly configuration")
        self.config = config
        self._vllm_config = vllm_config
        self.ffn_width: int | None = None
        self.declared_ffn_width = getattr(config, "dfly_intermediate_size", None)
        self.declared_post_proj_norm = config.attn_post_proj_norm
        dummy = vllm_config.load_config.load_format == "dummy"
        config.attn_post_proj_norm = (
            config.attn_post_proj_norm is True
            if dummy
            else config.attn_post_proj_norm is not False
        )
        quant_config = vllm_config.quant_config
        if isinstance(quant_config, CompressedTensorsConfig):
            quant_config = HYV4DFlyQuantizationConfig.for_model(quant_config, prefix)
        elif isinstance(quant_config, Fp8Config):
            quant_config = deepcopy(quant_config)
            lm_head_prefix = (
                f"{prefix.removesuffix('.model')}.lm_head"
                if prefix.endswith(".model")
                else "lm_head"
            )
            quant_config.apply_vllm_mapper(
                WeightsMapper(
                    orig_to_new_prefix={
                        "model.dfly_layers.mtp_fusion.": f"{prefix}.mtp_fusion.",
                        "model.dfly_layers.hidden_correction.": (
                            f"{prefix}.hidden_correction."
                        ),
                        "model.dfly_layers.logit_correction.": (
                            f"{prefix}.logit_correction."
                        ),
                        "model.dfly_layers.lm_head": lm_head_prefix,
                        "model.dfly_layers.": f"{prefix}.layers.",
                    }
                )
            )
        self.quant_config = quant_config
        self.sample_from_anchor = bool(getattr(config, "sample_from_anchor", False))
        self.query_width = (
            spec.num_speculative_tokens
            if self.sample_from_anchor
            else spec.num_speculative_tokens + 1
        )
        config.index_topk = round_up(
            config.target_index_topk
            + (config.context_local_window or 0)
            + self.query_width,
            128,
        )
        config.dfly_external_topk = True
        self.embed_tokens: VocabParallelEmbedding | None = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        max_rows = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices",
            torch.full(
                (config.num_hidden_layers, max_rows, config.index_topk),
                -1,
                dtype=torch.int32,
            ),
            persistent=False,
        )
        kv_targets = target_kv_layer_names(vllm_config, config.target_kv_layers)
        self.layers = nn.ModuleList(
            [
                HYV4DFlyDecoderLayer(
                    config,
                    vllm_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{i}",
                    topk_indices_buffer=self.topk_indices[i],
                    kv_sharing_target_layer_name=kv_targets[i],
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        for layer in self.layers:
            attn = layer.self_attn
            if (
                attn.learnable_sink
                and not attn.mla_attn.get_attn_backend().supports_sink()
            ):
                raise ValueError("DFly requires a backend that applies learnable sinks")
            attn.use_hpc_gated_mla = False
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mtp_fusion = HYV4DFlyFusion(
            config, f"{prefix}.mtp_fusion", quant_config=quant_config
        )
        self.hidden_correction: HYV4DFlyHiddenCorrection | None = (
            HYV4DFlyHiddenCorrection(
                config, f"{prefix}.hidden_correction", quant_config=quant_config
            )
            if getattr(config, "enable_hidden_correction", True)
            else None
        )
        self.logit_correction: HYV4DFlyLogitCorrection | None = (
            HYV4DFlyLogitCorrection(
                config, f"{prefix}.logit_correction", quant_config=quant_config
            )
            if getattr(config, "enable_logit_correction", False)
            else None
        )
        enable_conf = bool(getattr(config, "enable_confidence_head", False))
        self.confidence_head_with_lc = enable_conf and bool(
            getattr(config, "confidence_head_with_lc", False)
        )
        conf_in = config.hidden_size + (
            self.logit_correction.rank
            if self.confidence_head_with_lc and self.logit_correction is not None
            else 0
        )
        self.confidence_head: HYV4DFlyConfidenceHead | None = (
            HYV4DFlyConfidenceHead(conf_in) if enable_conf else None
        )
        if dummy or self.declared_ffn_width is not None:
            self.materialize_ffn(config.intermediate_size)

    def materialize_ffn(self, width: int) -> None:
        if width < 1 or width % get_tensor_model_parallel_world_size():
            raise ValueError("DFly FFN width must be positive and divisible by TP")
        if self.declared_ffn_width not in (None, width):
            raise ValueError("dfly_intermediate_size disagrees with checkpoint")
        if self.ffn_width is not None:
            if self.ffn_width != width:
                raise ValueError("Inconsistent DFly FFN widths in checkpoint")
            return
        with set_current_vllm_config(self._vllm_config):
            for layer in self.layers:
                layer.mlp.materialize(width)
        self.ffn_width = width
        self.config.intermediate_size = width

    def resolve_post_proj_norm(self, seen: set[str]) -> set[str]:
        names = {
            f"layers.{i}.self_attn.post_proj_norm.weight"
            for i in range(len(self.layers))
        }
        loaded = names & seen
        if loaded and loaded != names:
            raise ValueError("Inconsistent DFly attention post-projection norms")
        if not loaded and self.declared_post_proj_norm is not True:
            for layer in self.layers:
                layer.self_attn.post_proj_norm = None
            self.config.attn_post_proj_norm = False
            return names
        self.config.attn_post_proj_norm = True
        return set()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert self.embed_tokens is not None, "DFly embedding is not bound"
            inputs_embeds = self.embed_tokens(input_ids)
        hidden = inputs_embeds
        if len(self.layers):
            set_token_rope(self.layers[0].self_attn.rotary_emb, positions, hidden)
        residual = None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        return self.norm(hidden + residual)


class HYV4DFlyForCausalLM(nn.Module):
    speculator_config_class = HYV4DFlySpeculatorConfig
    checkpoint_prefix = "model.dfly_layers."
    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["*.safetensors"]
    has_own_lm_head = False
    draft_id_to_target_id = None
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }
    _weight_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".gate_proj.": (".gate_up_proj.", 0),
            ".up_proj.": (".gate_up_proj.", 1),
            ".q_a_proj.": (".fused_qkv_a_proj.", 0),
            ".kv_a_proj_with_mqa.": (".fused_qkv_a_proj.", 1),
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        if not current_platform.is_cuda():
            raise NotImplementedError("HYV4 DFly currently requires NVIDIA CUDA")
        self.model = HYV4DFlyModel(vllm_config, maybe_prefix(prefix, "model"))
        self.config = self.model.config
        self.has_own_embed_tokens = False
        self.has_own_lm_head = bool(getattr(self.config, "has_own_lm_head", False))
        self.lm_head: ParallelLMHead | None = None
        if self.has_own_lm_head:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=self.model.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if isinstance(
                scale := getattr(self.lm_head, "weight_scale", None),
                BlockQuantScaleParameter,
            ):
                scale.weight_loader = lambda param, loaded: (
                    param.load_column_parallel_weight(loaded)
                )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.logits_processor.use_all_gather = True
        self._mxfp8_lm_head_weight: Any = None

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if not name.startswith(self.checkpoint_prefix):
            return True
        local = name.removeprefix(self.checkpoint_prefix)
        if self.model.confidence_head is None and local.startswith("confidence_head."):
            return True
        return not self.has_own_lm_head and local.startswith("lm_head.")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.model.embed_tokens is not None, "DFly embedding is not bound"
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def apply_hidden_correction(
        self, hidden: torch.Tensor, previous_ids: torch.Tensor
    ) -> torch.Tensor:
        if self.model.hidden_correction is None:
            return hidden
        return self.model.hidden_correction(hidden, self.embed_input_ids(previous_ids))

    def apply_logit_correction(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        previous_ids: torch.Tensor,
        step: int,
        *,
        inplace: bool = False,
        return_delta_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.model.logit_correction is None:
            return (None if return_delta_only else logits), None
        return self.model.logit_correction(
            logits,
            hidden,
            self.embed_input_ids(previous_ids),
            slot=step,
            inplace=inplace,
            return_delta_only=return_delta_only,
        )

    def compute_confidence(
        self, head_hidden: torch.Tensor, lc_low: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert self.model.confidence_head is not None
        if self.model.confidence_head_with_lc:
            if lc_low is None:
                raise ValueError("confidence_head_with_lc=True requires lc_low")
        else:
            lc_low = None
        return torch.sigmoid(self.model.confidence_head(head_hidden, lc_low))

    def maybe_init_mxfp8_lm_head(self, max_batch: int = 32, num_steps: int = 7) -> bool:
        """Build an independent b12x MXFP8 copy of the draft LM head on SM120.

        Leaves the shared target BF16 lm_head completely untouched while cutting
        DFly base-logits DRAM traffic by 2x (245 us -> 126 us on SM120).
        """
        if os.environ.get("VLLM_HY41_DFLY_MXFP8_LM_HEAD", "1") != "1":
            return False
        if (
            self.lm_head is None
            or self.lm_head.bias is not None
            or not current_platform.is_device_capability_family(120)
            or self.lm_head.weight.dtype != torch.bfloat16
            or self.lm_head.weight.ndim != 2
            or self.lm_head.weight.shape[1] % 32 != 0
            or self.logits_processor.head_dtype not in (None, torch.bfloat16)
        ):
            return False
        try:
            import flashinfer
            from flashinfer.experimental.b12x.gemm import mxfp8_linear as b12x_mx

            if not b12x_mx.is_supported():
                return False
            w = self.lm_head.weight.data.contiguous()
            wf, wsf = flashinfer.mxfp8_quantize(w, is_sf_swizzled_layout=False)
            packed = b12x_mx.pack_weight(wf, wsf.view(w.shape[0], w.shape[1] // 32))
            self._mxfp8_lm_head_weight = packed
            # Prepare kernels eagerly for common DFly decode batch sizes so CUDA
            # graph capture never triggers lazy autotune/prep.
            k = int(w.shape[1])
            for b in sorted({1, 2, 4, 8, 16, min(32, max_batch)}):
                m = num_steps * b
                dummy = torch.zeros((m, k), dtype=torch.bfloat16, device=w.device)
                b12x_mx.mm(dummy, packed, expected_m=m)
            torch.cuda.synchronize(w.device)
            return True
        except Exception:
            self._mxfp8_lm_head_weight = None
            return False

    def maybe_quantize_dfly_layers_humming(self) -> int:
        """Quantize DFly 5-layer dense linears (BF16 -> Humming FP8 W8A16) on SM120.

        Cuts DFly transformer weight DRAM traffic by 2x (gate_up 38.7 -> 13.5 us,
        down 20.2 -> 12.3 us on Max-Q) with zero activation quant overhead while
        leaving kv_b_proj, mtp_fusion, logit_correction, and confidence_head in BF16.
        """
        if os.environ.get("VLLM_HY41_DFLY_FP8_LAYERS", "1") != "1":
            return 0
        if not current_platform.is_device_capability_family(120):
            return 0
        try:
            from vllm.model_executor.layers.linear import LinearMethodBase, UnquantizedLinearMethod
            from vllm.model_executor.layers.quantization.utils.humming import (
                convert_linear_layer_to_humming_standard,
                prepare_humming_linear,
            )
            from vllm.model_executor.utils import replace_parameter
            from vllm.utils.humming import dtypes as hdtypes
        except Exception:
            return 0

        class _HummingW8A16Method(LinearMethodBase):
            def __init__(self, fn):
                self._fn = fn
            def create_weights(self, *args, **kwargs):
                pass
            def apply(self, layer, x, bias=None):
                return self._fn(x, skip_bias_add=bias is None)

        qcfg = {
            "quant_method": "humming",
            "dtype": "float8e4m3",
            "scale_dtype": hdtypes.DataType.from_torch_dtype(torch.float32),
            "weight_scale_type": "channel",
        }
        converted = 0
        for layer in self.model.layers:
            targets = [
                getattr(layer.self_attn, "fused_qkv_a_proj", None),
                getattr(layer.self_attn, "q_b_proj", None),
                getattr(layer.self_attn, "o_proj", None),
                getattr(layer.mlp, "gate_up_proj", None),
                getattr(layer.mlp, "down_proj", None),
            ]
            for mod in targets:
                if (
                    mod is None
                    or getattr(mod, "bias", None) is not None
                    or not isinstance(getattr(mod, "quant_method", None), UnquantizedLinearMethod)
                    or not hasattr(mod, "weight")
                    or mod.weight.dtype != torch.bfloat16
                    or mod.weight.ndim != 2
                ):
                    continue
                n, k = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                if n % 64 != 0 or k % 64 != 0:
                    continue
                w = mod.weight.data.contiguous()
                amax = w.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-6)
                scale = (amax / 448.0).contiguous()
                w_fp8 = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                replace_parameter(mod, "weight", w_fp8)
                mod.register_parameter("weight_scale", nn.Parameter(scale, requires_grad=False))
                mod.orig_dtype = torch.bfloat16
                mod.params_dtype = torch.bfloat16
                mod.has_bias = False
                if not hasattr(mod, "output_partition_sizes"):
                    mod.output_partition_sizes = [n]
                convert_linear_layer_to_humming_standard(
                    layer=mod, name_map={"weight": "weight", "weight_scale": "weight_scale"}
                )
                hfn = prepare_humming_linear(mod, qcfg)
                mod.quant_method = _HummingW8A16Method(hfn)
                converted += 1
        return converted

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing logits"
            )
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_local_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute per-TP-rank vocab-sharded logits without AllGather."""
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing logits"
            )
        if self._mxfp8_lm_head_weight is not None:
            from flashinfer.experimental.b12x.gemm import mxfp8_linear as b12x_mx

            flat = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
            out = b12x_mx.mm(
                flat,
                self._mxfp8_lm_head_weight,
                expected_m=max(1, int(flat.shape[0])),
            )
            return out.view(*hidden_states.shape[:-1], -1)
        return self.logits_processor._apply_head(self.lm_head, hidden_states, None)

    def local_logits_argmax(
        self,
        local_logits: torch.Tensor,
        delta_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Vocab-parallel greedy argmax over local logits shard (optionally fused with +delta)."""
        lm_head = self.lm_head
        assert lm_head is not None
        lp = self.logits_processor
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        tp_size = lm_head.tp_size
        # Fast fused SM120 TP=2 path: reads base + delta directly in uint4, zero
        # materialized sum, multi-CTA local argmax + 1-CTA P2P global argmax!
        if (
            tp_size == 2
            and lp.soft_cap is None
            and lp.scale == 1.0
            and lm_head.shard_indices.num_org_elements == int(local_logits.shape[1])
        ):
            tp_comm = getattr(get_tp_group(), "device_communicator", None)
            hy41_p2p = getattr(tp_comm, "hy41_p2p_comm", None)
            if hy41_p2p is not None and hy41_p2p.supports_fused_add_argmax(
                local_logits, delta_logits
            ):
                return hy41_p2p.fused_add_argmax(
                    local_logits, delta_logits, vocab_start
                )
        if delta_logits is not None:
            local_logits = (
                local_logits.add_(delta_logits)
                if local_logits.is_contiguous()
                else local_logits + delta_logits
            )
        if lp.soft_cap is not None:
            local_logits.div_(lp.soft_cap).tanh_().mul_(lp.soft_cap)
        if lp.scale != 1.0:
            local_logits *= lp.scale
        lp._mask_outside_vocab(local_logits, lm_head)
        local_max_vals, local_max_indices = local_logits.max(dim=-1)
        global_indices = local_max_indices + vocab_start
        if tp_size == 1:
            return global_indices
        if tp_size == 2:
            tp_comm = getattr(get_tp_group(), "device_communicator", None)
            hy41_p2p = getattr(tp_comm, "hy41_p2p_comm", None)
            if hy41_p2p is not None and hy41_p2p.supports_argmax(
                int(local_logits.shape[0])
            ):
                return hy41_p2p.fast_argmax(
                    local_max_vals.float(), global_indices.to(torch.int64)
                )
        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        gathered = gathered.view(local_logits.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        return top_tokens.squeeze(-1).to(torch.int64)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.mla_attn.layer_name for layer in self.model.layers]

    def _required_weights(self) -> dict[str, torch.dtype]:
        required: dict[str, torch.dtype] = {}
        named_params = list(self.model.named_parameters())
        if self.has_own_lm_head and self.lm_head is not None:
            named_params.extend(self.lm_head.named_parameters(prefix="lm_head"))
        for name, param in named_params:
            # No checkpoint KV scheme is supported; these backend placeholders
            # retain their initialized unit scales and zero points.
            if ".mla_attn." in name and name.rsplit(".", 1)[-1] in (
                "q_scale",
                "k_scale",
                "v_scale",
                "q_zero_point",
                "k_zero_point",
                "v_zero_point",
            ):
                continue
            dtype = (
                param.dtype
                if param.dtype in (torch.float8_e4m3fn, torch.int32, torch.int64)
                or name.endswith((".weight_scale", ".weight_scale_inv"))
                else torch.bfloat16
            )
            if ".gate_up_proj." in name:
                required.update(
                    (name.replace(".gate_up_proj.", part), dtype)
                    for part in (".gate_proj.", ".up_proj.")
                )
            elif ".fused_qkv_a_proj." in name:
                required.update(
                    (name.replace(".fused_qkv_a_proj.", part), dtype)
                    for part in (".q_a_proj.", ".kv_a_proj_with_mqa.")
                )
            else:
                required[name] = dtype
        return required

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        required = self._required_weights()
        seen: set[str] = set()
        pending: list[tuple[str, torch.Tensor]] = []

        def checked_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if self.is_unused_checkpoint_weight(name):
                    continue
                name = name.removeprefix(self.checkpoint_prefix)
                if name.split(".", 1)[0].isdigit():
                    name = f"layers.{name}"
                elif name.startswith("final_norm."):
                    name = name.replace("final_norm.", "norm.", 1)
                if name in seen:
                    raise ValueError(f"Duplicate DFly weight {name!r}")
                seen.add(name)
                layer, is_mlp, leaf = name.partition(".mlp.")
                if is_mlp:
                    index = layer.removeprefix("layers.")
                    if not index.isdigit() or not 0 <= int(index) < len(
                        self.model.layers
                    ):
                        raise ValueError(f"Unexpected DFly weight {name!r}")
                    if leaf in (
                        "gate_proj.weight",
                        "up_proj.weight",
                        "down_proj.weight",
                    ):
                        if weight.ndim != 2 or min(weight.shape) < 1:
                            raise ValueError(f"Invalid DFly FFN weight shape: {name}")
                        down = leaf == "down_proj.weight"
                        if weight.shape[0 if down else 1] != self.config.hidden_size:
                            raise ValueError(f"Invalid DFly FFN hidden size: {name}")
                        self.model.materialize_ffn(weight.shape[1 if down else 0])
                        required.update(self._required_weights())
                    elif self.model.ffn_width is None:
                        pending.append((name, weight))
                        continue
                ready = ((name, weight),)
                entries = (
                    chain(pending, ready) if self.model.ffn_width is not None else ready
                )
                for name, weight in entries:
                    if name not in required:
                        raise ValueError(
                            f"Unexpected DFly weight {name!r}, "
                            f"shape={tuple(weight.shape)}"
                        )
                    if (
                        name.endswith((".weight_scale_inv", ".weight_scale"))
                        and required[name] == torch.float32
                        and weight.dtype == torch.bfloat16
                    ):
                        weight = weight.float()
                    if weight.dtype != required[name]:
                        raise ValueError(
                            f"DFly weight {name} requires {required[name]}, "
                            f"got {weight.dtype}"
                        )
                    yield (
                        name if name.startswith("lm_head.") else f"model.{name}",
                        weight,
                    )
                if self.model.ffn_width is not None:
                    pending.clear()
            if self.model.ffn_width is None:
                raise ValueError("Missing required DFly FFN weights")
            optional = self.model.resolve_post_proj_norm(seen)
            missing = required.keys() - seen - {"embed_tokens.weight"} - optional
            if missing:
                raise ValueError(f"Missing required DFly weights: {sorted(missing)}")

        loaded = AutoWeightsLoader(self).load_weights(
            checked_weights(), mapper=self._weight_mapper
        )
        self.has_own_embed_tokens = "embed_tokens.weight" in seen
        if not self.has_own_embed_tokens:
            self.model.embed_tokens = None
        return loaded
