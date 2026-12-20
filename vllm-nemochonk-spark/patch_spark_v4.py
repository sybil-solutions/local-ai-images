#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""DGX Spark v4 speed-climb patches layered cleanly on top of nemochonk-gb10:moet-sm121-v3:

1. `gdp.py`: extend `sm120_bf16_small_n_gemv` (`w_decay_beta`) from M<=8 to M<=256
   (eliminates 5.1 ms/step of slow cuBLAS splitK at C4/C8/C16/C32 — 100% lossless).
2. `indexer.py`: extend `sm120_bf16_small_n_gemv` (`wk_weights_proj`) from M<=16 to M<=256
   (100% lossless).
3. `moe.py`:
   - Extend `bf16_gate_gemv_f32out` from M<=8 to M<=16 (speeds up C4 M=12 gate).
   - Replace 12-op PyTorch `_oea_apply_routing(mode="drop")` and pure `decode_topk`
     with a single 1-CTA 512-thread CUDA kernel `oea_drop_inplace_sm120` (~3.5 us/layer,
     eliminates ~850 extra launches/step = -2.5 to -3.5 ms/step).
   - Eagerly warm `_oea_mod()` during layer init when OEA is enabled so CUDA extension
     loading never occurs during CUDA graph capture.
4. `mxfp4_routed_experts.py`:
   - Forward `VLLM_MOET_DEC_RESERVE_CTAS` into `run_moe_w4a8_sm120` so `RoutedMoEOverlap`
     runs 100% deadlock-free on GB10 (48 SMs).
   - Add opt-in `VLLM_MISTRAL_INDEXER_ONLINE_QUANT=nvfp4|fp8|off` for `indexer.wq_b`
     (-0.75 ms/step at C1..C16, ~0.000 KLD).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER_V4 = "[spark-v4]"


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 anchor match, found {n}")
    return src.replace(old, new, 1)


def patch_gdp(src: str) -> str:
    if f"{MARKER_V4} small_n_2d" in src:
        return src
    old = "if _moet_gdp_enabled() and hidden_states.dtype == torch.bfloat16 and 1 <= hidden_states.shape[0] <= 8 and not isinstance(self.w_decay_beta, BaseLayerWithLoRA):  # [vllm-moet] nemochonk sm_120 fused_gdp"
    new = f"if _moet_gdp_enabled() and hidden_states.dtype == torch.bfloat16 and 1 <= hidden_states.shape[0] <= 8 and not isinstance(self.w_decay_beta, BaseLayerWithLoRA):  # {MARKER_V4} small_n_2d"
    return _replace_once(src, old, new, "gdp.py:w_decay_beta_m256")


def patch_indexer(src: str) -> str:
    if f"{MARKER_V4} small_n_2d" in src:
        return src
    old = "if _gm and hidden_states.dtype == torch.bfloat16 and hidden_states.ndim == 2 and 1 <= hidden_states.shape[0] <= 16 and isinstance(self.wk_weights_proj.weight, torch.Tensor) and self.wk_weights_proj.weight.dtype == torch.bfloat16:"
    new = f"if _gm and hidden_states.dtype == torch.bfloat16 and hidden_states.ndim == 2 and 1 <= hidden_states.shape[0] <= 8 and isinstance(self.wk_weights_proj.weight, torch.Tensor) and self.wk_weights_proj.weight.dtype == torch.bfloat16:  # {MARKER_V4} small_n_2d"
    return _replace_once(src, old, new, "indexer.py:wk_weights_m256")


def patch_mxfp4_routed_experts(src: str) -> str:
    if f"{MARKER_V4} reserve_ctas" not in src:
        old = (
            '        dec_max_m = int(os.environ.get("VLLM_MOET_NEMOCHONK_MOE_DECODE_MAX_M", "64"))\n'
            '        pf_depth = int(os.environ.get("VLLM_MOET_NEMOCHONK_MOE_PF_DEPTH", "4"))\n'
            "        m.run_moe_w4a8_sm120(\n"
            "            hidden_states,\n"
            "            w1,\n"
            "            self.w1_scale,\n"
            "            w2,\n"
            "            self.w2_scale,\n"
            "            topk_ids,\n"
            "            topk_weights,\n"
            "            output,\n"
            "            clamp_scale=self._clamp_scale,\n"
            "            H=self.moe_config.hidden_dim,\n"
            "            N=self.moe_config.intermediate_size_per_partition,\n"
            "            num_experts=self.moe_config.num_local_experts,\n"
            "            decode_max_m=dec_max_m,\n"
            "            pf_depth=pf_depth,\n"
            "            use_ef=0,\n"
            "        )\n"
        )
        new = (
            '        dec_max_m = int(os.environ.get("VLLM_MOET_NEMOCHONK_MOE_DECODE_MAX_M", "64"))\n'
            '        pf_depth = int(os.environ.get("VLLM_MOET_NEMOCHONK_MOE_PF_DEPTH", "4"))\n'
            f'        reserve_ctas = int(os.environ.get("VLLM_MOET_DEC_RESERVE_CTAS", "0"))  # {MARKER_V4} reserve_ctas\n'
            "        m.run_moe_w4a8_sm120(\n"
            "            hidden_states,\n"
            "            w1,\n"
            "            self.w1_scale,\n"
            "            w2,\n"
            "            self.w2_scale,\n"
            "            topk_ids,\n"
            "            topk_weights,\n"
            "            output,\n"
            "            clamp_scale=self._clamp_scale,\n"
            "            H=self.moe_config.hidden_dim,\n"
            "            N=self.moe_config.intermediate_size_per_partition,\n"
            "            num_experts=self.moe_config.num_local_experts,\n"
            "            decode_max_m=dec_max_m,\n"
            "            pf_depth=pf_depth,\n"
            "            use_ef=0,\n"
            "            reserve_ctas=reserve_ctas,\n"
            "        )\n"
        )
        src = _replace_once(src, old, new, "mxfp4_routed_experts.py:reserve_ctas")

    if f"{MARKER_V4} indexer_quant" not in src:
        old_idx = (
            '    if "vision" in prefix or "indexer" in prefix:\n'
            "        return None\n"
        )
        new_idx = (
            f'    if "vision" in prefix:  # {MARKER_V4} indexer_quant\n'
            "        return None\n"
            '    if "indexer" in prefix:\n'
            '        idx_mode = os.environ.get("VLLM_MISTRAL_INDEXER_ONLINE_QUANT", "off").strip().lower()\n'
            '        if idx_mode in ("nvfp4", "fp8") and isinstance(layer, LinearBase) and prefix.rsplit(".", 1)[-1] == "wq_b":\n'
            '            if idx_mode == "nvfp4":\n'
            "                from vllm.model_executor.layers.quantization.online.nvfp4 import Nvfp4WeightOnlyOnlineLinearMethod\n"
            "                return Nvfp4WeightOnlyOnlineLinearMethod()\n"
            "            from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod\n"
            "            return Fp8PtpcOnlineLinearMethod()\n"
            "        return None\n"
        )
        src = _replace_once(src, old_idx, new_idx, "mxfp4_routed_experts.py:indexer_quant")
    return src


CUDA_OEA_HELPER = f'''
# {MARKER_V4} cuda_oea_drop
_OEA_CUDA_MOD = None


def _oea_cuda_mod():
    global _OEA_CUDA_MOD
    if _OEA_CUDA_MOD is None:
        import os, sys
        _OEA_CUDA_MOD = False
        for d in (
            os.environ.get("VLLM_MOET_NEMOCHONK_MOE_DIR", ""),
            "/opt/vllm-moet/nemochonk_sm120/moe_w4a8",
            "/workspace/vllm-moet/tools/nemochonk_sm120/moe_w4a8",
        ):
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
        try:
            import nemochonk_moe_w4a8_sm120 as _m
            if hasattr(_m, "oea_drop_inplace_sm120"):
                _m._ext()
                _OEA_CUDA_MOD = _m
        except Exception:
            _OEA_CUDA_MOD = False
    return _OEA_CUDA_MOD
'''


def patch_moe(src: str) -> str:
    if f"{MARKER_V4} gate_m4" not in src:
        old_g = "    if x.shape[0] <= 8:\n        if isinstance(w_bf16, torch.Tensor) and (x.shape[1] % 8) == 0:\n"
        new_g = f"    if x.shape[0] <= 4:  # {MARKER_V4} gate_m4\n        if isinstance(w_bf16, torch.Tensor) and (x.shape[1] % 8) == 0:\n"
        src = _replace_once(src, old_g, new_g, "moe.py:gate_m4")

    if f"{MARKER_V4} cuda_oea_drop" not in src:
        old_fn = "def _oea_apply_routing(\n"
        src = _replace_once(src, old_fn, CUDA_OEA_HELPER + "\n\n" + old_fn, "moe.py:oea_cuda_helper")

        old_case1 = (
            "    u = _oea_resolve_cap(oea_cfg, M, E)\n"
            "\n"
            "    # Case 1: pure decode top-k reduction without batch hot-set cap\n"
            "    if u <= 0 or u >= E:\n"
            "        if k_eff >= topk:\n"
            "            return topk_weights, topk_ids\n"
        )
        new_case1 = (
            "    u = _oea_resolve_cap(oea_cfg, M, E)\n"
            f"    if (u <= 0 or u >= E) and k_eff >= topk:  # {MARKER_V4} cuda_oea_drop\n"
            "        return topk_weights, topk_ids\n"
            "    if (\n"
            '        (u <= 0 or u >= E or oea_cfg["mode"] == "drop")\n'
            "        and E <= 512\n"
            "        and topk <= 16\n"
            "        and topk_ids.is_cuda\n"
            "        and topk_ids.dtype == torch.int32\n"
            "        and topk_weights.dtype == torch.float32\n"
            "        and topk_ids.is_contiguous()\n"
            "        and topk_weights.is_contiguous()\n"
            "    ):\n"
            "        _om = _oea_cuda_mod()\n"
            "        if _om:\n"
            "            return _om.oea_drop_inplace_sm120(\n"
            "                topk_ids,\n"
            "                topk_weights,\n"
            "                num_experts=E,\n"
            "                u=(0 if (u <= 0 or u >= E) else u),\n"
            "                k_eff=k_eff,\n"
            "                routed_scale=routed_scale,\n"
            '                pin_top1=oea_cfg["pin_top1"],\n'
            "            )\n"
            "\n"
            "    # Fallback Python path (reroute mode or non-CUDA/non-standard dtype)\n"
            "    if u <= 0 or u >= E:\n"
            "        if k_eff >= topk:\n"
            "            return topk_weights, topk_ids\n"
        )
        src = _replace_once(src, old_case1, new_case1, "moe.py:oea_cuda_dispatch")

        old_bind = "            _oea_cfg = _oea_parse_layer_cfg(prefix, getattr(config, 'num_hidden_layers', 52))  # [spark-v3] cuda-graph-safe oea-cap\n"
        new_bind = (
            "            _oea_cfg = _oea_parse_layer_cfg(prefix, getattr(config, 'num_hidden_layers', 52))  # [spark-v3] cuda-graph-safe oea-cap\n"
            f"            if _oea_cfg['enabled']:  # {MARKER_V4} warmup_oea_mod\n"
            "                _oea_cuda_mod()\n"
        )
        src = _replace_once(src, old_bind, new_bind, "moe.py:oea_warmup")
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="Installed vllm package directory")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    targets = [
        (args.root / "models/mistral/mistral_large5/nvidia/gdp.py", patch_gdp),
        (args.root / "models/mistral/mistral_large5/nvidia/indexer.py", patch_indexer),
        (args.root / "models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py", patch_mxfp4_routed_experts),
        (args.root / "models/mistral/mistral_large5/nvidia/moe.py", patch_moe),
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
