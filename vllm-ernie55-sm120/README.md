# `vllm-ernie55-sm120`

Lossless SM120 (`sm_120a`, `linux/amd64`) vLLM image for **ERNIE-5.5-Flash-Preview** (280B total / 14B active MoE, 512 routed experts, top-10, 37 HCA + 6 MLA-DSA, 4-stream mHC, `multimax` LM head, 3-layer DSpark `k=7`) on **2× NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7 VRAM, TP=2 over PCIe Gen5 P2P)**.

## What is baked in (v2 — High-Concurrency C8–C32 >= 90% Roofline)
- Rebuilt `sm_120a` vLLM native extensions (`_C_stable_libtorch`, `_moe_C_stable_libtorch`), patched TileLang 0.1.15 + TileKernels 2.0.0, patched FlashInfer SM120 sparse MLA (`num_splits_eff` + FMA contraction pin), and ERNIE 5.5 vLLM overlay adapted from `lastingchild/spark-ernie55@dafbe1a6`.
- **6 AOT `sm_120a` CUDA extensions** (zero GPU needed to build):
  - `ernie55_fused_ar_v3_sm120.so`: tiered `16/64/64`-CTA single-fence P2P AllReduce + CUDA-graph-capturable P2P Exchange (`<= 4 MiB`, `256 KiB` Tier 0 for DSpark draft ARs, `4,000`-check stress-tested, 86–88% of PCIe Gen5 bidirectional wire speed)
  - `ernie55_p2p_ar_sm120.so`: direct PCIe Gen5 P2P All-Reduce / All-Gather + Hardware PDL
  - `ernie55_fused_ar_sm120.so`: base 64-CTA 1-kernel register-cached P2P All-Reduce
  - `ernie55_sp_p2p_sm120.so`: 0-SM PCIe Gen5 DMA async channel (`18 MiB` slots) + zero-copy VHA FP8 SendRecv
  - `ernie55_fast_router_sm120.so`: 188-SM PDL BF16→FP32 router/compressor (`M <= 8`)
  - `ernie55_fast_routing_sm120.so`: 1-warp 32-thread `uint64_t`-packed bit-exact 512-expert top-10 CUDA routing
- **v2 lossless SM120 kernel & runtime upgrades**:
  - **Noclamp MXFP8 decode** (`gemm.py` / `linear.py`): eliminates `T.min(..., M - 1)` row-clamping memory storm on non-multiple batch sizes (`M=48, 80, 96, 112`), 100% bit-exact (`torch.equal`) even with NaN-poisoned padding rows
  - **188-SM cold-weight optimal `DECODE_FP8_CONFIGS` + `WIDE_DECODE` (`M=24..128`)** hitting 94–100% of raw GDDR7 bandwidth, plus **HCA `wo_a` decode extended to `M <= 128`** (`2.0×` faster vs prefill fallback)
  - **VHA block-128 FP8 P2P exchange lowered to `M >= 16`** via `b12x_ar_comm.p2p_exchange` (halves VHA PCIe payload at C=8 & C=16, eliminates `ncclDevKernel_SendRecv`)
  - **SM120 Tensor-Core split-K4 (`64×64`) BF16→FP32 routers & HCA gates** (`7.6–9.5 µs` cold vs `14–19 µs` SM80 cuBLASLt)
  - **MoE `DEC_STAGES=2` / `DEC_DOWN_STAGES=2`** (higher 188-SM occupancy, bit-exact) + **sparse indexer warmup fix** (`--max-num-seqs 32`, `723K` pure GDDR7 KV = `1.10×` 640K) + **SM120-calibrated `AdaptiveVerificationManager`**
