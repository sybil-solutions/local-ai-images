# `vllm-hy41-flash-sm120`

Attested `linux/amd64` vLLM runtime image for **Tencent Hy4.1-Flash** (`220B` total / `11.3B` active text LatentMoE + `63.5B` Engram N-gram tables offloaded to host RAM + `0.43B` SigLIP2 ViT + `0.85B` DFly2.1 5-layer speculative drafter, `1,048,576` native context) on **2× NVIDIA RTX PRO 6000 Blackwell (SM120, TP=2 over PCIe P2P)**.

## Base Pin
- `docker.io/vllm/vllm-openai:hy41-flash@sha256:fce36dbf0fefea2f97cc90c9f19ca2d9acd2687044d33a7ffea31b9ddc9f0044`

## What `v2` Adds Over Upstream & `v1`
1. **AOT `sm_120a` TP=2 PCIe P2P IPC Collectives (`hy41_p2p_sm120.so`, zero NCCL in decode):**
   - `hy41_fused_ar_rmsnorm`: single-kernel TP=2 P2P AllReduce + RMSNorm (`H=3072`, `M<=512`, 84 calls/step).
   - `hy41_fast_ar`: 5-tier (`1/16/64/128/128` CTAs) BF16 P2P AllReduce up to `8 MiB`, including register-cached 128-CTA tier for Engram projections.
   - `hy41_fast_allgather`: dtype-agnostic `64/128`-CTA P2P AllGather up to `32 MiB/rank` with direct contiguous last-dim output (eliminates target `lm_head` `ncclDevKernel_AllGather_RING`).
   - `hy41_fused_add_p2p_argmax`: 2-stage vectorized `uint4` BF16 `base + delta` + multi-CTA local argmax + 1-CTA P2P global argmax with exact lowest-index tie-breaking.
2. **SM120 Sparse & Sliding-Window MLA `valid_counts` (`swa.py`, `sm120.py`, `flashinfer_mla_sparse_sm120.py`):**
   - Left-aligned `_window_indices_kernel` + `return_valid_counts=True` wired into `flashinfer_trtllm_batch_decode_with_kv_cache_mla` across all 47 attention layers (`3.1×–14.2×` faster decode attention at short/medium contexts, `maxdiff = 0.00000`).
3. **IndexPool Per-Step Metadata & Schedule Cache (`indexpool_prepare.py`, `compressed_indexer.py`):**
   - Reuses `_group_prefix`, `_query_metadata`, and paged MQA schedule metadata across all 12 Sparse MLA layers per step.
4. **DFly2.1 SM120 Fast-Path (`dfly.py`, `dfly_speculator.py`):**
   - Vocab-parallel greedy drafting (eliminating 8 full-vocab `120,832`-column AllGathers/step), independent `b12x` MXFP8 draft `lm_head` (target BF16 `lm_head` untouched), and Humming FP8 W8A16 DFly dense linears.
5. **LatentMoE Single-AR & Hybrid FP32 Router (`moe.py`, `gate_linear.py`):**
   - Commutative single late TP AllReduce for quantized `routed_expert_up_proj` + CuTeDSL `LLFp32WGemm` (`M<=16`) + stacked `BF16x2` Tensor Core router GEMM (`M>16`, `2.33×` faster on Max-Q SM120, `maxdiff = 1.1e-5`).
6. **Heterogeneous GPU PCIe IPC AR Fallback (`flashinfer_pcie_ipc_all_reduce.py`):**
   - Per-boot ephemeral autotune path keyed by EngineCore PPID for heterogeneous TP=2 Workstation + Max-Q pairs.

## Verified Hardware Results (2× RTX PRO 6000 Blackwell SM120, 300W/card, 503 GiB RAM)
- **Context & Multi-Needle NIAH:** 3/3 pass across **32K** (`439 tok/s` dec), **128K** (`433 tok/s` dec, `7,226 tok/s` PF), **256K** (`416 tok/s` dec), **512K** (`398 tok/s` dec), and **1M (`998,586` tokens: `320 tok/s` dec, `4,795 tok/s` PF)**; `2,999,755` KV cache tokens (`2.86×` concurrent 1M requests).
- **Throughput:** C=1 up to `316 tok/s` stream (`14.35 ms/step`), C=8 `724–765 agg / 950–979 stream`, C=16 `1,042 agg / 1,454 stream` (`95.5 tok/s` med/user).
- **Quality Gates:** Knowledge/Engram 5/5, Reasoning, Tool Calling, Vision all PASS.
