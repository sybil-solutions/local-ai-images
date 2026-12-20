#!/usr/bin/env python3
"""Deterministically quantize Inferact/Kimi-K3.1-Pro-DSpark to ModelOpt MXFP8 on CPU.

Reads stock BF16 DSpark weights from --src (read-only) and writes a ModelOpt MXFP8
checkpoint to --dst using vLLM's own _mxfp8_e4m3_quantize_torch (1x32 UE8M0 scales),
activating vLLM's fused single-GEMM _context_kv_proj across all 5 draft layers on SM103.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _mxfp8_e4m3_quantize_torch,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(src: Path, dst: Path, quantize_markov_w2: bool) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.name.endswith(".safetensors") or item.name in ("config.json", "manifest.json"):
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    exclude = ["lm_head", "*confidence_head*"]
    exclude.append("*markov_w1*" if quantize_markov_w2 else "*markov_head*")

    qcfg_dict = {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "MXFP8",
            "kv_cache_quant_algo": None,
            "exclude_modules": exclude,
        },
    }
    cfg["quantization_config"] = qcfg_dict
    if isinstance(cfg.get("transformer_layer_config"), dict):
        cfg["transformer_layer_config"]["quantization_config"] = qcfg_dict

    ModelOptMxFp8Config.from_config(qcfg_dict)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    sd = load_file(str(src / "model.safetensors"))
    skip_substrings = ["confidence_head", "embed_tokens", "lm_head"]
    skip_substrings.append("markov_w1" if quantize_markov_w2 else "markov_head")

    out_sd = {}
    quant_count = 0
    for k in sorted(sd.keys()):
        t = sd[k]
        is_target = (
            k.endswith(".weight")
            and t.ndim == 2
            and not any(ex in k for ex in skip_substrings)
        )
        if is_target:
            assert t.shape[1] % 32 == 0, f"K dim not divisible by 32 for {k}: {t.shape}"
            w_fp8, w_scale = _mxfp8_e4m3_quantize_torch(t, is_sf_swizzled_layout=False)
            out_sd[k] = w_fp8.contiguous()
            out_sd[k.replace(".weight", ".weight_scale")] = w_scale.contiguous()
            quant_count += 1
        else:
            out_sd[k] = t.contiguous()

    weights_path = dst / "model.safetensors"
    save_file(out_sd, str(weights_path))
    os.chmod(weights_path, 0o644)

    manifest = {
        "quant_algo": "MXFP8",
        "quantize_markov_w2": quantize_markov_w2,
        "quantized_linears": quant_count,
        "files": {
            "config.json": sha256_file(dst / "config.json"),
            "model.safetensors": sha256_file(weights_path),
        },
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared ModelOpt MXFP8 DSpark ({quant_count} linears) at {dst}")


def verify(dst: Path) -> None:
    manifest_path = dst / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Missing manifest.json in {dst}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    ModelOptMxFp8Config.from_config(cfg["quantization_config"])
    for rel, expected in manifest["files"].items():
        actual = sha256_file(dst / rel)
        if actual != expected:
            raise SystemExit(f"Checksum mismatch for {rel}: got {actual}, want {expected}")
    print(f"Verified ModelOpt MXFP8 DSpark ({manifest['quantized_linears']} linears) at {dst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--src", type=Path, default=Path("/models/Kimi-K3.1-Pro-DSpark"))
    p.add_argument("--dst", type=Path, default=Path("/prepared/dspark-mxfp8"))
    p.add_argument("--quantize-markov-w2", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--dst", type=Path, default=Path("/prepared/dspark-mxfp8"))
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args.src, args.dst, args.quantize_markov_w2)
    else:
        verify(args.dst)


if __name__ == "__main__":
    main()
