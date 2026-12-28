# vllm-hy41-flash-sm120

Pinned SM120 (Blackwell Workstation) serving image for **Tencent Hy4.1-Flash** (220B total: 155.5B MoE backbone, 63.5B Engram N-gram lookup tables offloaded to pinned host RAM with THP, 0.43B SigLIP2 ViT, 0.85B DFly2.1 5-layer parallel speculative drafter, 1,048,576 native context) on **2× NVIDIA RTX PRO 6000 Blackwell 96 GB** (`TP=2`, `linux/amd64`).

## Base & Patches
- **Base:** `docker.io/vllm/vllm-openai:hy41-flash@sha256:fce36dbf0fefea2f97cc90c9f19ca2d9acd2687044d33a7ffea31b9ddc9f0044`
- **`patches/flashinfer_pcie_ipc_all_reduce.py`:** Uses an ephemeral per-boot autotune file keyed by EngineCore PPID (`/tmp/pcie_ipc_allreduce_tp_<ranks>_<ppid>.json`) so heterogeneous TP=2 pairs (e.g. Workstation Edition + Max-Q Workstation Edition) share tuned FlashInfer PCIe IPC All-Reduce configs without `device_name` cache digest mismatches.
- **`patches/gate_linear.py`:** Enables vLLM's exact-FP32 CuTeDSL `LLFp32WGemm` router kernel on SM120 (`is_device_capability_family(120)`), reducing 512-expert FP32 MoE router latency by ~4.3×.

## Verified Launch Profile (2× RTX PRO 6000 Blackwell, `Xylolabs/Hy4.1-flash-NVFP4`)
- `--tensor-parallel-size 2 --moe-backend humming` (`HummingIndexedExperts` W4A16 NVFP4)
- Online `HummingFp8LinearKernel` W8A16 on unquantized dense/attention/shared linears (`--quantization-config`)
- `--kv-cache-dtype fp8_ds_mla --max-model-len 1048576 --gpu-memory-utilization 0.88` (3.02M KV tokens = 2.88× 1M, passes 998.9K multi-needle NIAH)
- `--engram-config '{"cpu_offload":true,"use_thp":true}'` (64.7 GiB FP8 Engram tables in pinned host RAM)
- `--speculative-config '{"num_speculative_tokens":7,"method":"dfly","enable_adaptive_verification":true}'`
- `VLLM_USE_SPINLOOP_EXT=1`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=2048`
