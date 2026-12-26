# tensorfold-deepseek-v4.1-flash-1214-spark

`ghcr.io/sybil-solutions/tensorfold-deepseek-v4.1-flash-1214-spark`: native Zig + CUDA
[ashhart/TensorFold](https://github.com/ashhart/TensorFold) engine with the
[MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)
v1.4.3 patch series (`7a7a9e38`), built by CI from digest- and sha256-pinned sources for **two NVIDIA DGX Spark**
(GB10, `sm_121`, `linux/arm64`) over ConnectX-7 RoCE v2.

Serves `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (EXL3 `mul1` 2.9 bpw) at up to **1,048,576-token context**
and **64 concurrent slots** with DSpark speculative decoding, NVMe-packed Engram tables, native vision (JPEG/WebP/video),
xgrammar structured outputs / tool calls, and OpenAI + Anthropic-compatible API on `:8888`. **linux/arm64 only.**
Weights and per-rank Engram/AOT assets are not in the image.

## Patch `0107-dsv41-oea-cap-64slots.patch`

Applied on top of the pinned MiaAI-Lab v1.4.3 upstream patch series (`git apply --check` clean):

- **Opt-in convex OEA-Cap kernel (`dsv41_rg_oea_cap`)** + folded `EXPERT_TOPP` prune (`TF_DSV41_OEA_CAP_PROFILE`,
  `TF_DSV41_OEA_MIN_T`, `TF_DSV41_OEA_MAX_T`, `TF_DSV41_OEA_PRUNE`). Disabled by default when unset.
- **64-slot scaling:** raises slot limits, row tables, graph capture buckets (up to 64/96/128 rows), and multi-segment
  batched prefill (`TF_DSV41_PIECE_RUNS`, `TF_DSV41_REPLAY_RUNS`, `TF_DSV41_TAIL_JOIN`) to 64 concurrent slots.
- **CUDA graph capture & `TAIL_JOIN` fixes:** joins side streams at the end of `longpf.window` and before graph capture
  (eliminating `CUDA_ERROR_STREAM_CAPTURE_ISOLATION` / error 905 on 24–64 row decode buckets), and queries
  `vtable.tree` in `core/lanes/pieces.zig` (`joined`/`joinedDrafted`) so `TAIL_JOIN=1` composes cleanly with
  `TF_DSV41_DRAFT_PLAIN_STREAMS`.

Measured on 2× NVIDIA DGX Spark (GB10, 200G dual-rail RoCE, 60s steady-state blended cold-prompt sweep, natural EOS):
**332.56 agg tok/s (19,954 TPM) at C64**, **303.87 tok/s at C48**, **247.67 tok/s at C32**, **2,832.6 tok/s** 25K cold
prefill (needle PASS), 64/64 verifiable concurrency gate PASS, 0 CUDA errors.

## Stack

| component | pin | licence |
|---|---|---|
| base `nvcr.io/nvidia/pytorch:26.07-py3` (arm64 used) | `sha256:2140e699…a1c` | NVIDIA Deep Learning Container Licence |
| `ashhart/TensorFold` | `83b5b7f186570f74066f31454b43f499d54a8628` | Apache-2.0 |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` v1.4.3 (`zig/patches-upstream/*.patch`) | `7a7a9e38f163c89a8962c2f7313921e3fe4302a6` | Apache-2.0 |
| `patches/0107-dsv41-oea-cap-64slots.patch` | in-repo (45 files, +466/-197) | Apache-2.0 |
| `mlc-ai/xgrammar` v0.2.8 | `97787376faee5ed8466cfad57c99855e4ce2f6aa` | Apache-2.0 |
| Zig 0.17.0 + libjpeg-turbo 3.1.4.1 + libwebp 1.6.0 | sha256-pinned | MIT / IJG / BSD-3-Clause |

## Build

Run `release-image.yml` with `image=tensorfold-deepseek-v4.1-flash-1214-spark`, a tag, and `platform=linux/arm64`.
No GPU is required to build. Acceptance evidence is recorded in `sybil-solutions/local-ai-registry`.
