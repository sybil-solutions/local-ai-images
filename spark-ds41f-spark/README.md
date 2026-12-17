# spark-ds41f-spark

100% lossless (`KL = 0.0000 nats`), full 1M-context, multimodal vLLM + TileLang + DSpark + sparknet RoCEv2 serving image for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (rev `8108c1f477ea07125394e8be834696f6f9b13cfe`) across **4x NVIDIA DGX Spark / GB10 (`sm_121a`, `linux/arm64`)** over dual-200G ConnectX-7 RoCEv2 (switched or direct ring).

Reads official Hugging Face safetensors directly via `io_uring` (`--load-format direct`) with zero offline weight conversion, zero target-model approximation, full unified 16.5 GiB KV pool (`17.86x` full 1M contexts across 32 concurrent streams, 99% prefix-cache hit rate), native TP4 vision (up to 67 images/prompt), full OpenAI API parity (`/v1/chat/completions`, `/v1/completions`, `logprobs`, structured outputs, streaming DSML tool calls, `/metrics`), and RoCEv2 TC/DSCP QoS support (`NCCL_IB_TC=106` for lossless PFC+ECN switches).

## Provenance & License

- **License:** Apache-2.0.
- **Base image:** `docker.io/vllm/vllm-openai@sha256:3b2e7471d4c251342621a6bb03a58854cf66f5a596d04490a759485262d3b816` (official ARM64 `cu135-nightly`: CUDA 13.5.37, Python 3.14, PyTorch 2.16, FlashInfer 0.7.6.post1, CuTe DSL 4.8).
- **Upstream stack:** [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) pinned at `0cae3b445aa02791275499efe1f830fed1adca06` (`candidate-86` archive `sha256:dcd8dbc8...`):
  - `vllm-project/vllm@f07ca063` + 33 `candidate-86` seam patches (`fine3` layer-boundary prefill preemption, 32K memory-decoupled batching, two-tier BOS-cosine attention-sink gate, head-node RAM trim, incremental DSML tool-arg streaming).
  - `NVIDIA/nccl@12df1a11` (`v2.32.3-1`) + 4 SM121 IB-fence and balanced-channel patches.
  - `tile-ai/tilelang@640fdcae` (`v0.1.16` + pinned submodules) + 14 SM120/SM121 MXFP4/MXFP8/IKET/mbarrier patches.
  - `christopherowen/dgx-spark-networking@b01f350d` (`sparknet 0.6.0`) + 2 event-driven futex RoCE proxy and prefill busy-poll patches.
- **Tuned runtime patch (`patch/c86-tuned.patch`, Apache-2.0):**
  - Multi-horizon DSpark speculative decoding (`NUM_SPEC_TOKENS=6` default, configurable `5`/`6`/`7`, automatically scaling CUDA graph capture rows to `224` for 32 slots and `long_prefill_token_threshold` to `32544`).
  - Configurable `C1` adaptive row-cost scaling (`SPARK_DS41F_C1_ROW_COST_SCALE=2.0`) plus unclamped/marginal `dead_rows_tau` (`0.15`, `SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU=1`, `SPARK_DS41F_MARGINAL_TAU=1`, cap `0.28`).
  - Configurable async Sinkhorn row threshold (`SPARK_DS41F_ASYNC_SINKHORN_MAX_ROWS=224`) and unified `sp_prefill.moe_slice_tokens=16384` (`MOE_SLICE_TOKENS=16384`).
  - DSpark tail-layer L2 weight prefetch (`SPARK_DS41F_DSPARK_TAIL_PREFETCH=1`).
  - Yield-gated TileLang `HybridCopyExtension` (`SPARK_DS41F_HYBRID_COPY=1`, up to 31 copy drafts, `HYBRID_MAX_CG_ROWS=224`, 64-bit monotonic ring buffer and DSML structural rules; strictly target-verified, 0.00% target quality drift).
  - Server-side runaway loop guard for copy-draft lock-in and tool-arg repetition (upstream PR #1422, credit `TysAIs`).

## Measured Lossless Reference (4x GB10, Dual-200G Switched RoCEv2, `KL = 0.0000 nats`)

| Workload | Metric | Value | Notes |
|---|---|---:|---|
| Steady-state Sonar TP4-switched (300s, 256 prompts) | C1 / C8 / C16 / C32 greedy | **90.1 / 214.4 / 281.4 / 373.6 t/s** | Sampled: 88.7 / 209.3 / 277.6 / 366.6 t/s; 0 failed |
| Cold prefill (TP4-switched, 32K / 131K / 262K / 1M) | Prefill throughput | **10,038 / 10,360 / 10,417 / 9,810 t/s** | Verified full 1,000,000-token prefill; 99.0% prefix cache hit |
| Short-prompt multi-stream T=0 (400 tok, prose / code) | C1 / C8 / C16 aggregate | **105.5-181.0 / 346.4-431.0 / 492.5-563.4 t/s** | 100% lossless target verification; QA 150/150, Arith 200/200 |
| Multi-horizon `k=6` + tuned `c1` row-cost + optional zero-mutation DSpark v2 MTP soup (`00044-00046` only, `45/45` stock target shards untouched) | C1 geomean / TS code / Py MoE / Refactor / Prose T=0.7 / C8 / C16 | **136.1 (136.8 pk) / 144.4 / 148.0 (150.1 pk) / 259.2 (264.3 pk) / 90.2 med / 280.3 (285.2 pk) / 345.0 t/s** | 15/15 bit-identical greedy SHA-256 parity vs stock `k=5`; `tool_gate.py` 80/80 strict pass (`T=0.0,0.3,0.7,1.0`, 0 derailments); 20.7K prefill 9,770 t/s |
| Memory & KV capacity | Unified RAM / KV pool | **~106 GiB / node, 16.5 GiB KV (16-18 GiB free)** | Holds 17.86x full 1M contexts across 32 slots; native TP4 vision; 224 CG rows at `k=6` |

## Quickstart (4x DGX Spark / GB10)

Launch one container per node (`NODE_RANK=0..3`) with the official unmodified Hugging Face checkpoint mounted read-only:

```bash
docker run --rm --gpus all --network host --ipc host \
  --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  --device /dev/infiniband:/dev/infiniband:rwm --shm-size 16g \
  -v /path/to/DeepSeek-V4.1-Flash-1214:/models/DeepSeek-V4.1-Flash-1214:ro \
  -v /path/to/spark-cache:/cache \
  -e PROFILE=tp4-switched \
  -e NODE_RANK=0 \
  -e MASTER_ADDR=10.0.1.1 \
  -e IFNAME=enp1s0f0np0 \
  -e ROCE_HCA=rocep1s0f0,roceP2p1s0f0 \
  -e ROCE_SUBNETS='{"rocep1s0f0":"10.0.1.0/24","roceP2p1s0f0":"10.0.2.0/24"}' \
  -e ROCE_TC=106 \
  ghcr.io/sybil-solutions/spark-ds41f-spark@sha256:<digest> serve
```

Rank 0 serves the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/metrics`, `/health`) on `0.0.0.0:8000`. For switchless direct rings, set `-e PROFILE=tp4-ring`.

## Build

Built natively on GitHub's `ubuntu-24.04-arm` runner via `.github/workflows/release-image.yml` (`image=spark-ds41f-spark`, `platform=linux/arm64`) with BuildKit SLSA provenance, SBOM, and GitHub build attestation. No GPU is required at build time.
