# vllm-ernie55-spark (v2)

100% lossless high-concurrency (`C=1` through `C=64`, `>=90%` of lossless C8–C32 silicon roofline) **ERNIE-5.5-Flash-Preview** (280B total / 14B active hybrid MoE, 37 HCA + 6 MLA-DSA layers, 4-stream mHC, built-in 3-layer DSpark `k=7`) inference image for **2× and 4× NVIDIA DGX Spark (GB10 SM121, linux/arm64)** over dual-port 200GbE ConnectX-7 RoCEv2.

## What is in v2 (layered on SLSA-attested v1)
- **v1 base (`@sha256:622b293ad7db...`)**: CUDA 13.5.37 SBSA, SM121a vLLM native extensions, patched SM121 NCCL 2.30.7 (`22.07 GB/s` 4-node busbw), `sparknet 0.5.0` one-shot RoCEv2 collectives, TileLang `0.1.15`, TileKernels `2.0.0`, patched FlashInfer SM120 sparse MLA, AOT `sm_121a` 512→10 PDL fast routing kernel, and `dsa_sm120` TP=4 decode split fix.
- **v2 high-concurrency overlays (`overlay_v3/`, 10 files)**:
  - **CG256 & Hybrid TileLang/DeepGEMM (`quant_config.py`, `attention.py`, `moe.py`)**: zero eager fallback at `C=32` (including exact `M=224` DSpark bucket), TileLang for `M<=64` / DeepGEMM for `M>64`.
  - **Cold-L2 ERNIE-5.5 TP=4 GEMMs (`gemm.py`)**: bit-exact `DECODE_FP8_CONFIGS` winners + `WIDE_DECODE` up to `M=256`.
  - **Dual-Regime MoE & mHC (`deepseek_tilelang_moe.py`, `tilelang_moe.py`, `mhc.py`)**: `2/2` MoE stages + split mHC for `M<=16`; `4/3` MoE stages + unified mHC for `M>=17`.
  - **1M-Context Step Overhead Elimination (`compressor.py`, `block_table.py`)**: live-column clamping and per-row 1024-column active watermarks avoid scanning all `131,072` 1M-context columns every decode step (`-2.67 ms/step` at `C=32`).
  - **Band-Tuned Adaptive Verification (`adaptive_verification.py`)** + **Overlapped RoCEv2 RS+AG (`SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=262144`)** + **Band-Gated L2 Prefetch (`17-256=0`)**.

## Verified 4× DGX Spark TP=4 Throughput (1M Context, 8.39M FP8 KV Pool, Lossless)
- **C=1**: `115.1 tok/s` med (`121.1` peak, `130 ms` TTFT)
- **C=8**: `307.8 tok/s` med (`322.0` peak, `~92%` roof)
- **C=16**: `408.4 tok/s` med (`425.5` peak, `~92%` roof, `-20.4%` step time)
- **C=32**: `591.7 tok/s` med (`595.6` peak, `~90%` roof, `-24%` step time, zero eager)
- **C=64**: `802.5 tok/s` med (`825.9` peak)
- **Qualification**: `5/5` bit-exact deterministic quality + `thinking_mode=True` PASS, `405K` (`1,611 tok/s`) & `632K` (`1,379 tok/s`) cold NIAH PASS, `48/48` C16 soak + `64/64` C32 soak (`0` errors, `0` loops).
