# `vllm-ernie55-spark`

Lossless SM121 (`sm_121a`, `linux/arm64`) vLLM image for **ERNIE-5.5-Flash-Preview** (280B total / 14B active MoE, 1,048,576 context, 3-layer DSpark `k=7`) on **2× and 4× NVIDIA DGX Spark (GB10, 128 GB unified LPDDR5X per node, dual-port 200GbE ConnectX-7 RoCEv2)**.

## What is baked in
- Full standalone CUDA 13.5.37 SBSA + SM121 vLLM extensions + patched NCCL 2.30.7 + TileLang 0.1.15 + TileKernels 2.0.0 + `dgx-spark-networking` 0.5.0 one-shot RoCE collectives + patched FlashInfer SM120 sparse MLA (`lastingchild/spark-ernie55@dafbe1a6`).
- **AOT `sm_121a` CUDA fast-routing extension** (`ernie55_fast_routing_sm120.so`): bit-exact 512-expert top-10 PDL routing kernel.
- **Verified GB10 SM121 TP=2 & TP=4 speed-climb overlays**:
  - CG128 chunked-MLA + `M<=128` decode fast paths + mHC/MoE optimizations
  - TP=4 DSA `decode_split block_I=(16 if block_H==32 else 32)` & `extend_bi=(64 if block_H==32 else 32)` (`33.5%` faster at `block_H=16`)
  - `dspark.py` CPU barrier before `cache_mask_embed` for 4-node NVMe+NFS sync
