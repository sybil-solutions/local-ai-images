# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block FP8 loading of ERNIE 5 checkpoints (32x32 as MXFP8, 128x128 as is)."""

import os

import torch

from vllm.config import VllmConfig
from vllm.config.quantization import QuantSpec
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

_INVARIANT_PREFILL_DENSE = (
    os.environ.get("SPARK_ERNIE_INVARIANT_PREFILL_DENSE", "1") != "0"
)
_STRICT_PREFILL_INVARIANCE = (
    os.environ.get("SPARK_ERNIE_STRICT_PREFILL_INVARIANCE", "0") != "0"
)
_TL_MAX_ROWS = int(os.environ.get("SPARK_ERNIE_TL_MAX_ROWS", "64"))


class Ernie5_5MXFP8Config(Fp8Config):
    """Runs a 32x32 ``scale_fmt: ue8m0`` block-FP8 checkpoint as MXFP8.

    A power-of-two 32x32 block scale is exactly the e8m0 scale of each of its
    32 rows, so the checkpoint maps losslessly onto native 1x32 MXFP8 linears
    and experts on Blackwell. Other devices keep the fp32-scale block-FP8 path.
    """

    def __init__(self, base: Fp8Config) -> None:
        self.__dict__.update(base.__dict__)

    @classmethod
    def maybe_wrap(
        cls, quant_config: QuantizationConfig | None, hf_quant_cfg: dict | None
    ) -> QuantizationConfig | None:
        if (
            type(quant_config) is Fp8Config
            and quant_config.weight_block_size == [MXFP8_BLOCK_SIZE] * 2
            and (hf_quant_cfg or {}).get("scale_fmt") == "ue8m0"
            and current_platform.is_device_capability_family(100)
        ):
            return cls(quant_config)
        return quant_config

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from vllm.model_executor.layers.quantization.modelopt import (
            CkptCtx,
            ModelOptLinearMethod,
            ModelOptMxFp8Config,
            ModelOptMxFp8FusedMoE,
        )

        if not isinstance(layer, LinearBase | RoutedExperts):
            return super().get_quant_method(layer, prefix)
        if is_layer_skipped(
            prefix=prefix,
            ignored_layers=self.ignored_layers,
            fused_mapping=self.packed_modules_mapping,
            match_mode=self.ignored_layers_match_mode,
        ):
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return UnquantizedFusedMoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            return ModelOptLinearMethod(
                QuantSpec(weight=kMxfp8Static, activation=kMxfp8Dynamic), CkptCtx()
            )
        return ModelOptMxFp8FusedMoE(
            ModelOptMxFp8Config(True, None, self.ignored_layers),
            layer.moe_config,
        )


def to_block32_e8m0(scale_inv: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Power-of-two ``[ceil(N/128), ceil(K/128)]`` fp32 block scales -> ``[N/32, K/32]`` e8m0.

    Each 128x128 block's scale becomes the scale of its sixteen 32x32 sub-blocks, so the
    weights do not change. Stacked shards start on 128-row boundaries in ERNIE 5.5, so
    ``row // 128`` finds a 32-row block's checkpoint scale in a fused layer too.
    """
    if n % 32 or k % 32:
        raise ValueError(f"block-32 scales need N and K divisible by 32, got {n} x {k}")
    bits = scale_inv.float().contiguous().view(torch.int32)
    if (bits & ~0x7F800000).any():
        raise ValueError("block-32 relayout needs positive power-of-two scales")
    exp = (bits >> 23).to(torch.uint8)
    exp = exp.repeat_interleave(4, dim=0)[: n // 32].repeat_interleave(4, dim=1)[:, : k // 32]
    return exp.contiguous().view(torch.float8_e8m0fnu)


class Ernie5_5TileLangFP8LinearMethod(LinearMethodBase):
    """Hybrid 128x128 block-FP8 linear on GB10:
    - Decode / verify rows (M <= 64): TileLang block-32 MXFP8 GEMMs (tuned GB10 tiles,
      no DeepGEMM split-K reduce launch).
    - Prefill rows (M > 64): DeepGEMM FP8 (up to 1.8x faster than TileLang at M=4096).

    Both paths share the same row-major ``[N, K]`` FP8 ``layer.weight`` with zero extra
    weight memory; only the small packed scale grids coexist.
    """

    def __init__(self, base: Fp8Config) -> None:
        from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
        from vllm.models.deepseek_v4_1.tilelang.linear import TileLangFP8LinearMethod

        # Its __init__ only checks a block-32 checkpoint; the methods below are what we use.
        self.tilelang = TileLangFP8LinearMethod.__new__(TileLangFP8LinearMethod)
        self.prefill_fp8 = Fp8LinearMethod(base)

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        self.prefill_fp8.create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer) -> None:
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            requant_weight_ue8m0_inplace,
        )
        from vllm.models.deepseek_v4_1.tilelang.scale_pack import pack_scale_words

        n, k = layer.weight.shape
        # Run DeepGEMM's UE8M0 weight requantization FIRST so layer.weight and
        # layer.weight_scale_inv are in their final post-requant state before
        # packing TileLang's block-32 E8M0 scales.
        fp8_kernel = getattr(self.prefill_fp8, "fp8_linear", None)
        if (
            getattr(fp8_kernel, "is_deep_gemm_supported", False)
            and getattr(fp8_kernel, "use_deep_gemm_e8m0", False)
            and layer.weight_scale_inv.dtype == torch.float32
        ):
            requant_weight_ue8m0_inplace(
                layer.weight.data,
                layer.weight_scale_inv.data,
                block_size=tuple(layer.weight_block_size),
            )
        tl_scales = to_block32_e8m0(layer.weight_scale_inv.data, n, k)
        layer.tilelang_weight_sf = pack_scale_words(tl_scales.view(torch.uint8))
        if (
            getattr(layer, "tp_size", 1) > 1
            and getattr(layer, "part_output_size", 0) > 0
        ):
            part_n = layer.part_output_size
            r0 = layer.tp_rank * part_n
            r1 = r0 + part_n
            layer.shard_weight = layer.weight[r0:r1]
            layer.shard_weight_sf = layer.tilelang_weight_sf[r0 // 32 : r1 // 32]
        self.prefill_fp8.process_weights_after_loading(layer)
        # Share the row-major [N, K] FP8 weight with DeepGEMM (zero duplicate VRAM).
        layer.tilelang_weight = layer.weight
        layer.tilelang_weight_packed = True

    def declare_layer_kernels(self, layer) -> None:
        from vllm.models.deepseek_v4_1.tilelang.linear import _declare_block32

        max_rows = (
            None
            if (_INVARIANT_PREFILL_DENSE or _STRICT_PREFILL_INVARIANCE)
            else max(_TL_MAX_ROWS, 64)
        )
        _declare_block32(layer, max_rows=max_rows)

    def get_workspace_size(self, layer, num_tokens: int) -> int:
        rows = (
            num_tokens
            if (_INVARIANT_PREFILL_DENSE or _STRICT_PREFILL_INVARIANCE)
            else min(num_tokens, 64)
        )
        return self.tilelang.get_workspace_size(layer, rows)

    def apply(self, layer, x, bias=None):
        rows = x.shape[0] if x.ndim == 2 else x.reshape(-1, x.shape[-1]).shape[0]
        if (
            bias is None
            and x.dtype != torch.float8_e4m3fn
            and (rows <= _TL_MAX_ROWS or _INVARIANT_PREFILL_DENSE or _STRICT_PREFILL_INVARIANCE)
        ):
            return self.tilelang.apply(layer, x, None)
        if x.dtype == torch.float8_e4m3fn and bias is None:
            from .sp_prefill import lookup_prequant_fp8

            scale = lookup_prequant_fp8(x)
            if scale is not None:
                kernel = self.prefill_fp8.fp8_linear
                params = kernel._get_layer_params(layer)
                return kernel.apply_block_scaled_mm(
                    A=x, B=params.weight, As=scale, Bs=params.block_scale
                )
        return self.prefill_fp8.apply(layer, x, bias)


class Ernie5_5TileLangWoAMethod(LinearMethodBase):
    """Hybrid grouped FP8 linear for HCA ``wo_a`` on GB10:
    - Keeps ``Fp8LinearMethod`` (DeepGEMM ``fp8_einsum``) for prefill (M > 64).
    - Also packs block-32 E8M0 scales before DeepGEMM repacks ``weight_scale_inv``
      so decode (M <= 64) can run TileLang grouped MXFP8 GEMM sharing the same
      ``layer.weight`` with zero duplicate VRAM.
    """

    def __init__(self, base: Fp8Config) -> None:
        from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

        self.fp8 = Fp8LinearMethod(base)

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        self.fp8.create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer) -> None:
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            requant_weight_ue8m0_inplace,
        )
        from vllm.models.deepseek_v4_1.tilelang.scale_pack import pack_scale_words

        n, k = layer.weight.shape
        fp8_kernel = getattr(self.fp8, "fp8_linear", None)
        if (
            getattr(fp8_kernel, "is_deep_gemm_supported", False)
            and getattr(fp8_kernel, "use_deep_gemm_e8m0", False)
            and layer.weight_scale_inv.dtype == torch.float32
        ):
            requant_weight_ue8m0_inplace(
                layer.weight.data,
                layer.weight_scale_inv.data,
                block_size=tuple(layer.weight_block_size),
            )
        if n % 32 == 0 and k % 32 == 0:
            tl_scales = to_block32_e8m0(layer.weight_scale_inv.data, n, k)
            layer.tilelang_weight_sf = pack_scale_words(tl_scales.view(torch.uint8))
        self.fp8.process_weights_after_loading(layer)
        # Share the underlying [N, K] FP8 weight with DeepGEMM (zero duplicate VRAM).
        layer.tilelang_weight = layer.weight

    def declare_layer_kernels(self, layer) -> None:
        from vllm.models.deepseek_v4_1.tilelang import prepare
        from vllm.models.deepseek_v4_1.tilelang.gemm import (
            DECODE_TILE_ROWS,
            fp8_prefill_config,
            mxfp8_gemm,
            mxfp8_gemm_decode,
        )
        from vllm.models.deepseek_v4_1.tilelang.linear import _warm_casts

        from .attention import _WO_A_DECODE_KERNELS, _WO_A_PREFILL_KERNELS

        if layer.weight.ndim == 3:
            n_groups, o_lora_rank, k = map(int, layer.weight.shape)
        else:
            n, k = map(int, layer.weight.shape)
            n_groups = int(getattr(layer, "bmm_batch_size", 0))
            if n == 0 or n_groups <= 0 or n % n_groups != 0:
                return
            o_lora_rank = n // n_groups
        if n_groups <= 0 or o_lora_rank <= 0 or k <= 0:
            return
        calls = {
            block_M: prepare.call(
                mxfp8_gemm_decode,
                o_lora_rank,
                k,
                block_M=block_M,
                block_N=64,
                block_K=256,
                num_stages=2,
                threads=128,
                padded_rows=True,
                groups=n_groups,
            )
            for block_M in DECODE_TILE_ROWS
        }
        prefill_call = (
            prepare.call(
                mxfp8_gemm,
                o_lora_rank,
                k,
                groups=n_groups,
                **fp8_prefill_config(o_lora_rank, k, groups=n_groups),
            )
            if (_INVARIANT_PREFILL_DENSE or _STRICT_PREFILL_INVARIANCE)
            else None
        )

        def _bind() -> None:
            for block_M, c in calls.items():
                key = (o_lora_rank, k, n_groups, block_M)
                if key not in _WO_A_DECODE_KERNELS:
                    _WO_A_DECODE_KERNELS[key] = prepare.launch(c)
            if prefill_call is not None:
                pkey = (o_lora_rank, k, n_groups)
                if pkey not in _WO_A_PREFILL_KERNELS:
                    _WO_A_PREFILL_KERNELS[pkey] = prepare.launch(prefill_call)

        all_calls = list(calls.values()) + ([prefill_call] if prefill_call is not None else [])
        prepare.declare(
            lambda: all_calls,
            bind=_bind,
            warm=lambda: _warm_casts(k * n_groups),
        )

    def apply(self, layer, x, bias=None):
        return self.fp8.apply(layer, x, bias)


class Ernie5_5TileLangFP8Config(Fp8Config):
    """``--linear-backend tilelang`` on GB10: 128x128 block-FP8 linears on TileLang.

    DSA ``kv_b_proj`` keeps the parent method (no GEMM at run time: MLA dequantizes
    it into absorbed weights after loading). HCA ``wo_a`` uses the hybrid grouped
    method (DeepGEMM for prefill, TileLang grouped MXFP8 for decode).
    """

    _PARENT_METHOD = (".kv_b_proj",)

    def __init__(self, base: Fp8Config) -> None:
        self.__dict__.update(base.__dict__)
        self._base_fp8_config = base

    @classmethod
    def maybe_wrap(
        cls, quant_config: QuantizationConfig | None, vllm_config: VllmConfig
    ) -> QuantizationConfig | None:
        if (
            type(quant_config) is Fp8Config
            and quant_config.weight_block_size == [128, 128]
            and vllm_config.kernel_config.linear_backend == "tilelang"
            and current_platform.is_device_capability_family(120)
        ):
            return cls(quant_config)
        return quant_config

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if (
            isinstance(layer, LinearBase)
            and not prefix.endswith(self._PARENT_METHOD)
            and not is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
                match_mode=self.ignored_layers_match_mode,
            )
        ):
            if prefix.endswith(".wo_a"):
                return Ernie5_5TileLangWoAMethod(self._base_fp8_config)
            return Ernie5_5TileLangFP8LinearMethod(self._base_fp8_config)
        return super().get_quant_method(layer, prefix)


def use_ernie5_5_tilelang_fp8(vllm_config: VllmConfig) -> bool:
    """Swap in `Ernie5_5TileLangFP8Config` when it applies; returns whether it did."""
    vllm_config.quant_config = Ernie5_5TileLangFP8Config.maybe_wrap(
        vllm_config.quant_config, vllm_config
    )
    if not isinstance(vllm_config.quant_config, Ernie5_5TileLangFP8Config):
        return False
    logger.info_once("Running the 128x128 block-FP8 linears on TileLang block-32 GEMMs.")
    return True


def to_mxfp8_weight_scale(scale: torch.Tensor) -> torch.Tensor:
    """Convert power-of-two ``[N/32, K/32]`` fp32 scales to ``[N, K/32]`` e8m0."""
    bits = scale.float().view(torch.int32)
    if (bits & ~0x7F800000).any():
        raise ValueError("MXFP8 loading needs positive power-of-two scales.")
    return (bits >> 23).to(torch.uint8).repeat_interleave(MXFP8_BLOCK_SIZE, dim=0)


def keeps_fp8_wo_a(quant_config: QuantizationConfig | None) -> bool:
    """Whether HCA ``wo_a`` stays block FP8 (not in ``ignored_layers``)."""
    if type(quant_config) not in (Fp8Config, Ernie5_5TileLangFP8Config):
        return False
    ignored = quant_config.ignored_layers or []
    return not any(n.endswith(("linear_o_group_proj", ".attn.wo_a")) for n in ignored)


def dequantize_block_fp8(
    weight: torch.Tensor, scale_inv: torch.Tensor, block: list[int]
) -> torch.Tensor:
    """Dequantize block FP8 to bf16 (exact for power-of-two scales)."""
    n, k = weight.shape
    bn, bk = block
    scale = scale_inv.float().repeat_interleave(bn, 0)[:n]
    scale = scale.repeat_interleave(bk, 1)[:, :k]
    return (weight.float() * scale).to(torch.bfloat16)


def fp8_block_size(vllm_config: VllmConfig) -> list[int]:
    return getattr(vllm_config.quant_config, "weight_block_size", None) or [128, 128]


def use_ernie5_5_mxfp4_experts(vllm_config: VllmConfig) -> bool:
    """Mark MXFP4 routed experts (`expert_dtype: mxfp4`); returns whether set.

    vLLM's `Fp8Config` returns `Mxfp4MoEMethod` for the routed experts once
    `store_dtype` is "mxfp4", so this must run before the layers are built.
    """
    quant_config = vllm_config.quant_config
    if type(quant_config) is not Fp8Config:
        return False
    # Top level as in DeepSeek V4, or inside `quantization_config`.
    hf_config = vllm_config.model_config.hf_config
    hf_quant_cfg = getattr(hf_config, "quantization_config", None) or {}
    expert_dtype = hf_quant_cfg.get(
        "expert_dtype", getattr(hf_config, "expert_dtype", None)
    )
    if expert_dtype not in (None, "fp8", "mxfp4"):
        raise ValueError(
            f"Unsupported ERNIE 5.5 expert_dtype={expert_dtype!r}; "
            "expected 'fp8' or 'mxfp4'."
        )
    if expert_dtype == "mxfp4":
        quant_config.store_dtype = "mxfp4"
    return quant_config.store_dtype == "mxfp4"


def use_ernie5_5_mxfp8(vllm_config: VllmConfig) -> bool:
    """Swap in `Ernie5_5MXFP8Config` when it applies; returns whether it did."""
    hf_quant_cfg = getattr(
        vllm_config.model_config.hf_config, "quantization_config", None
    )
    vllm_config.quant_config = Ernie5_5MXFP8Config.maybe_wrap(
        vllm_config.quant_config, hf_quant_cfg
    )
    if not isinstance(vllm_config.quant_config, Ernie5_5MXFP8Config):
        return False
    logger.info_once("Loading the 32x32 ue8m0 block-FP8 checkpoint as MXFP8.")
    return True
