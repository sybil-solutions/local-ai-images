#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""DGX Spark (GB10 SM121) extras layered cleanly on top of vLLM-Moet's anchored patcher:

1. `eagle/config.py`: allow `use_local_argmax_reduction` in EagleSpeculatorConfig.supported_options.
2. `logits_processor.py`: allow quantized draft lm_head (nvfp4/fp8) with FP32 target head_dtype.
3. `streaming_parser_engine.py`: cache per-tokenizer drop-terminal regexes (`_DROP_INFO_CACHE`).
4. `runai_utils.py`: local-directory fallback for `list_safetensors`.
5. `kernels/linear/__init__.py`:
   - Prioritize `B12xMxfp8LinearKernel` ahead of CUTLASS on SM12x.
   - Prefer `HummingNvFp4LinearKernel` over Marlin for W4A16 NVFP4 on SM121 (GB10).
6. `mxfp4_routed_experts.py`:
   - Opt-in `VLLM_MISTRAL_TRUNK_ONLINE_QUANT` (default `off` = 100% lossless BF16 trunk):
     `gdp_fp8` | `gdp_nvfp4` (wqkv_gate only) or `trunk_fp8` | `trunk_nvfp4`
     (wqkv_gate, qkv_proj, o_proj, w1, w2, routed_expert_down_proj, routed_expert_up_proj).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER_EAGLE = "[spark-opt] eagle use_local_argmax_reduction"
MARKER_LP = "[spark-opt] quantized draft lm_head head_dtype"
MARKER_PARSE = "[spark-opt] streaming_parser drop_info cache"
MARKER_RUNAI = "[spark-opt] runai local dir fallback"
MARKER_LIN = "[spark-opt] sm121 humming nvfp4 and b12x mxfp8"
MARKER_TRUNK = "[spark-opt] opt-in online trunk quant"


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 anchor match, found {n}")
    return src.replace(old, new, 1)


def patch_eagle_config(src: str) -> str:
    if MARKER_EAGLE in src:
        return src
    old = (
        "    supported_options = DraftModelSpeculatorConfig.supported_options | {\n"
        '        "draft_lm_head_quantization"\n'
        "    }\n"
    )
    new = (
        f"    supported_options = DraftModelSpeculatorConfig.supported_options | {{  # {MARKER_EAGLE}\n"
        '        "draft_lm_head_quantization",\n'
        '        "use_local_argmax_reduction",\n'
        "    }\n"
    )
    return _replace_once(src, old, new, "eagle/config.py:supported_options")


def patch_logits_processor(src: str) -> str:
    if MARKER_LP in src:
        return src
    old1 = (
        "        if not isinstance(\n"
        "            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)\n"
        "        ):\n"
        "            raise ValueError(\n"
        '                "A head_dtype different from the model dtype is only "\n'
        '                "supported for an unquantized lm_head."\n'
        "            )\n"
    )
    new1 = (
        f"        if not isinstance(  # {MARKER_LP}\n"
        "            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)\n"
        "        ):\n"
        "            return lm_head.quant_method.apply(\n"
        "                lm_head, hidden_states, bias=embedding_bias\n"
        "            ).to(self.head_dtype)\n"
    )
    src = _replace_once(src, old1, new1, "logits_processor.py:_apply_head")

    old2 = (
        "        tp_size = lm_head.tp_size\n"
        "\n"
        "        logits = self._apply_head(lm_head, hidden_states, embedding_bias)\n"
    )
    new2 = (
        "        tp_size = lm_head.tp_size\n"
        "\n"
        f"        if (  # {MARKER_LP}\n"
        "            self.soft_cap is None\n"
        "            and self.scale == 1.0\n"
        "            and not isinstance(\n"
        "                lm_head.quant_method,\n"
        "                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),\n"
        "            )\n"
        "        ):\n"
        "            logits = lm_head.quant_method.apply(\n"
        "                lm_head, hidden_states, bias=embedding_bias\n"
        "            )\n"
        "        else:\n"
        "            logits = self._apply_head(lm_head, hidden_states, embedding_bias)\n"
    )
    return _replace_once(src, old2, new2, "logits_processor.py:get_top_tokens")


def patch_streaming_parser(src: str) -> str:
    if MARKER_PARSE in src:
        return src
    src = _replace_once(
        src,
        "from __future__ import annotations\n\n",
        f"from __future__ import annotations\n\nimport weakref  # {MARKER_PARSE}\n",
        "streaming_parser_engine.py:import",
    )
    cache_code = (
        f"# {MARKER_PARSE}\n"
        "_DROP_INFO_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()\n\n\n"
        "def _get_drop_info(config: ParserEngineConfig, tokenizer) -> _DropInfo | None:\n"
        "    try:\n"
        "        per_tokenizer = _DROP_INFO_CACHE.setdefault(tokenizer, {})\n"
        "    except TypeError:\n"
        "        return _build_drop_info(config, tokenizer)\n"
        "    key = id(config)\n"
        "    entry = per_tokenizer.get(key)\n"
        "    if entry is None or entry[0] is not config:\n"
        "        entry = (config, _build_drop_info(config, tokenizer))\n"
        "        per_tokenizer[key] = entry\n"
        "    return entry[1]\n\n\n"
        "class StreamingParserEngine:\n"
    )
    src = _replace_once(src, "class StreamingParserEngine:\n", cache_code, "streaming_parser_engine.py:cache")
    return _replace_once(
        src,
        "            drop_info = _build_drop_info(config, tokenizer)\n",
        "            drop_info = _get_drop_info(config, tokenizer)\n",
        "streaming_parser_engine.py:call",
    )


def patch_runai_utils(src: str) -> str:
    if MARKER_RUNAI in src:
        return src
    old = "    return runai_list_safetensors(path)\n"
    new = (
        f"    if path and os.path.isdir(path):  # {MARKER_RUNAI}\n"
        "        return [\n"
        "            os.path.join(path, name)\n"
        "            for name in sorted(os.listdir(path))\n"
        '            if name.endswith(".safetensors")\n'
        "        ]\n"
        "    return runai_list_safetensors(path)\n"
    )
    return _replace_once(src, old, new, "runai_utils.py:list_safetensors")


def patch_linear_init(src: str) -> str:
    if MARKER_LIN in src:
        return src
    old_mxfp8 = (
        "        FlashInferCutedslMxfp8LinearKernel,\n"
        "        FlashInferCutlassMxfp8LinearKernel,\n"
        "        MarlinMxfp8LinearKernel,\n"
        "        B12xMxfp8LinearKernel,\n"
    )
    new_mxfp8 = (
        "        FlashInferCutedslMxfp8LinearKernel,\n"
        f"        B12xMxfp8LinearKernel,  # {MARKER_LIN}\n"
        "        FlashInferCutlassMxfp8LinearKernel,\n"
        "        MarlinMxfp8LinearKernel,\n"
    )
    src = _replace_once(src, old_mxfp8, new_mxfp8, "linear/__init__.py:mxfp8_order")

    old_nvfp4 = (
        "        if compute_capability in (100, 103) and cutedsl_ok:\n"
        "            force_kernel = FlashInferCuteDslNvFp4W4A16LinearKernel\n"
        "        elif not prefers_humming(compute_capability):\n"
        "            force_kernel = MarlinNvFp4LinearKernel\n"
    )
    new_nvfp4 = (
        "        if compute_capability in (100, 103) and cutedsl_ok:\n"
        "            force_kernel = FlashInferCuteDslNvFp4W4A16LinearKernel\n"
        f"        elif compute_capability == 121 and HummingNvFp4LinearKernel.is_supported()[0]:  # {MARKER_LIN}\n"
        "            force_kernel = HummingNvFp4LinearKernel\n"
        "        elif not prefers_humming(compute_capability):\n"
        "            force_kernel = MarlinNvFp4LinearKernel\n"
    )
    return _replace_once(src, old_nvfp4, new_nvfp4, "linear/__init__.py:nvfp4_sm121")


TRUNK_HELPER = f'''
# {MARKER_TRUNK}
_TRUNK_QUANT_LEAVES = frozenset((
    "wqkv_gate",
    "qkv_proj",
    "o_proj",
    "w1",
    "w2",
    "routed_expert_down_proj",
    "routed_expert_up_proj",
))


def _spark_trunk_online_quant_method(layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
    import os
    mode = os.environ.get("VLLM_MISTRAL_TRUNK_ONLINE_QUANT", "off").strip().lower()
    if mode in ("", "0", "off", "none", "false"):
        return None
    if not isinstance(layer, LinearBase) or isinstance(layer, ParallelLMHead):
        return None
    if ".layers." not in prefix or "vision" in prefix or "indexer" in prefix:
        return None
    leaf = prefix.rsplit(".", 1)[-1]
    if mode in ("gdp_fp8", "gdp_nvfp4"):
        if leaf != "wqkv_gate":
            return None
    elif mode in ("trunk_fp8", "trunk_nvfp4"):
        if leaf not in _TRUNK_QUANT_LEAVES:
            return None
    else:
        return None
    if mode.endswith("_nvfp4"):
        from vllm.model_executor.layers.quantization.online.nvfp4 import Nvfp4WeightOnlyOnlineLinearMethod
        return Nvfp4WeightOnlyOnlineLinearMethod()
    if mode.endswith("_fp8"):
        from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod
        return Fp8PtpcOnlineLinearMethod()
    return None
'''


def patch_mxfp4_trunk_quant(src: str) -> str:
    if MARKER_TRUNK in src:
        return src
    old_bf16 = (
        "    def get_quant_method(\n"
        "        self, layer: torch.nn.Module, prefix: str\n"
        "    ) -> QuantizeMethodBase | None:\n"
        "        if isinstance(layer, LinearBase | ParallelLMHead):\n"
        "            return UnquantizedLinearMethod()\n"
        "        return super().get_quant_method(layer, prefix)\n"
    )
    new_bf16 = (
        "    def get_quant_method(\n"
        "        self, layer: torch.nn.Module, prefix: str\n"
        "    ) -> QuantizeMethodBase | None:\n"
        f"        _q = _spark_trunk_online_quant_method(layer, prefix)  # {MARKER_TRUNK}\n"
        "        if _q is not None:\n"
        "            return _q\n"
        "        if isinstance(layer, LinearBase | ParallelLMHead):\n"
        "            return UnquantizedLinearMethod()\n"
        "        return super().get_quant_method(layer, prefix)\n"
    )
    src = src + TRUNK_HELPER
    return _replace_once(src, old_bf16, new_bf16, "mxfp4_routed_experts.py:bf16_trunk_quant")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="Installed vllm package directory")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    targets = [
        (args.root / "v1/worker/gpu/spec_decode/eagle/config.py", patch_eagle_config),
        (args.root / "model_executor/layers/logits_processor.py", patch_logits_processor),
        (args.root / "parser/engine/streaming_parser_engine.py", patch_streaming_parser),
        (args.root / "transformers_utils/runai_utils.py", patch_runai_utils),
        (args.root / "model_executor/kernels/linear/__init__.py", patch_linear_init),
        (args.root / "models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py", patch_mxfp4_trunk_quant),
    ]
    for path, fn in targets:
        src = path.read_text(encoding="utf-8")
        out = fn(src)
        compile(out, str(path), "exec")
        if not args.check:
            path.write_text(out, encoding="utf-8")
            print(f"patched: {path}")
        else:
            print(f"check OK: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
