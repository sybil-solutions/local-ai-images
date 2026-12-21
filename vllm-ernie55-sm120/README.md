# `vllm-ernie55-sm120`

Lossless SM120 (`sm_120a`, `linux/amd64`) vLLM image for **ERNIE-5.5-Flash-Preview** (280B total / 14B active MoE, 512 routed experts, top-10, 37 HCA + 6 MLA-DSA, 4-stream mHC, `multimax` LM head, 3-layer DSpark `k=7`) on **2× NVIDIA RTX PRO 6000 Blackwell (96 GB, TP=2 over PCIe Gen5 P2P)**.

## What is baked in
- Rebuilt `sm_120a` vLLM native extensions (`_C_stable_libtorch`, `_moe_C_stable_libtorch`), patched TileLang 0.1.15 + TileKernels 2.0.0, patched FlashInfer SM120 sparse MLA (`num_splits_eff` + FMA contraction pin), and ERNIE 5.5 vLLM overlay adapted from `lastingchild/spark-ernie55@dafbe1a6`.
- **5 AOT `sm_120a` CUDA extensions** (zero GPU needed to build):
  - `ernie55_p2p_ar_sm120.so`: direct PCIe Gen5 P2P All-Reduce / All-Gather + Hardware PDL
  - `ernie55_fused_ar_sm120.so`: unified 64-CTA 1-kernel register-cached P2P All-Reduce (`<= 4 MiB`)
  - `ernie55_sp_p2p_sm120.so`: 0-SM PCIe Gen5 DMA async channel (`18 MiB` slots) + zero-copy VHA FP8 SendRecv
  - `ernie55_fast_router_sm120.so`: 188-SM PDL BF16→FP32 router/compressor (reclaims ~190 MiB duplicate weights into KV)
  - `ernie55_fast_routing_sm120.so`: 1-warp 32-thread `uint64_t`-packed bit-exact 512-expert top-10 CUDA routing
- Chunked `64 < M <= 128` HCA capturing all 49 FULL CUDA graphs (`M<=128`), `DEC_STAGES=3`, `PREFILL_BM=64 / SWIZZLE=16`, `SPLIT_DECODE_ROWS=128 + WIDE_DECODE`, L2 discard prefill, `SPARK_ERNIE_TREE_MAX_REQS=2` (`ALT_CONT=0`), 100% lossless.
