# pico-dgx-ds4-spark

Native CUDA/C++20 + RoCEv2 serving image for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (rev `8108c1f477ea07125394e8be834696f6f9b13cfe`, 1M context, 256 default slots / up to 1,024 slots, DSpark speculative decoding) across **4× NVIDIA DGX Spark (GB10, `sm_121a`, `linux/arm64`)** connected over dual 200G ConnectX-7 RoCEv2 rails.

## Provenance & License

- **100% MIT-licensed open-source stack.**
- **Upstream engine:** [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) pinned at `922dddb1a35e521148022ee11264632da1f0ddc0` (tarball `sha256:4f6cf4c0900158ca993fd0d8cd0b851708e8d688cef1a4843c8da2bf901a0432`).
- **Multi-concurrency patch (`patch/climb1214.patch`, E01–E133 / Waves 52–62):**
  - Up to 1,024 active slots (`PICO_SLOTS=256` default for `14–15 GiB` RAM headroom, configurable to `1024`) & `WIDE1024` CUDA-graph buckets with SP4 sequence-parallel decode from `R >= 192` (`DSGB10_WIDE_SP4=192`).
  - Online 8-warp pipelined sparse attention (`DSGB10_ATTN_FAST=6`) with window-block prefetch (`REG:125, STACK:0`), 4× `sfb` scale deduplication in `k_gemm_fp8`/`k_gemm16`/`wob3_exact` (`-35..48` regs), parallel-load + local-L2 `sum8_bf16`/`sum4_f32` collective reductions, `k_sample` stack elimination (`STACK:24608->24`), tail-clamped `HEAD_BN128`, `markov_kernel_v2`, exact YOCO `CED_MIN_BATCH=512`, fused MoE/attention direct-to-ring reduce-scatter staging, 2-barrier `DSGB10_AR_PIPE2_MIN=256`, and adaptive MoE tiles (`DSGB10_MOE_DOWN_PIPE=2`, `DSGB10_MOE_DOWN_G=1`, `DSGB10_MOE_BM_MAX32=512`).
  - Wide DSpark drafter optimizations (`-44%` draft-pass latency): FP8×FP8 tensor-core draft LM head (`DSGB10_DRAFT_HEAD8_FP8=1`), fused FP8 AR+`hc_post` (`DSGB10_DRAFT_AR_FP8=1`) with direct BF16 RDMA staging (`DSGB10_DRAFT_STAGE=1`), single-launch 2-warp `decode_prep` (`DSGB10_DRAFT_PREP1=1`), 1-split SWA (`DSGB10_DRAFT_ATTN1=1`), FP8×FP8 accept GEMM (`DSGB10_DRAFT_ACC_GEMM=1`), L2-swizzled native `fp8x4` `markov_kernel` (`DSGB10_MARKOV_SWIZZLE=1`), and parallel `k_spec_gate_batch_all`.
  - Lossless continuous-batching pause fixes: Pause Emit-Ahead (`DSGB10_PAUSE_EMIT_AHEAD=1`, emits tokens from already-in-flight `Step i+1` instead of discarding them on `ctl_pause`) and Cross-Slice Draft Preservation (`DSGB10_PAUSE_KEEP_DRAFTS=1`, verifies preserved drafts losslessly on Step 0 of resumed slices).
  - Lock-free `dsfront` session planning and finish preparation outside the session mutex.
  - Optional KLD-gated mass-weighted hot-set `OEA_CAP` (`kld80` / `kld64` tracks, strictly off at `C1`) + full-129,280-vocab float64 KL evaluation harness (`engine-tools/kld_compare.py`).
- **Frontend:** Rust `dsfront` OpenAI-compatible HTTP/SSE server compiled `--release --locked` against upstream `Cargo.lock`.

## Tracks

Select via `-e PICO_TRACK=...`:

| Track | Quality Gate (Full 129,280-Vocab Float64 KL vs Lossless) | Behavior |
|---|---|---|
| `lossless` *(default)* | **`32/32 PASS`** C32 gate · 100% unmodified target (`OEA` off, `FP4=0`, `TOPP` off, `KMAX=2048`, `RELAX=0`, FP32 RS) | 6/6 lab gates (`704.7K` needle `9,011 t/s`, C1 `68.0`), 3-wave sweep (`C1 69.8 / C2 99.8 / C4 127.7 / C8 163.8`), blended (`C16 304 / C32 372 / C64 459 / C128 628 t/s`, 0 errors) |
| `kld80` | `0.0656 nats` | Mass-weighted `OEA_CAP=80,2,16` + BF16-RS (exact at `C1`) |
| `kld64` (`E133`) | `0.0925 nats` (`<= 0.1000` PASS; `31/32` C32 gate) | 40-layer convex `OEA` (`+2` margin) + Waves 52–62 bit-exact kernels + YOCO `CED=512` + `DRAFT_CHAIN=5` + `COPY=1` + SP4/FP8 AG (exact at `C1`) |

## Quickstart (4× DGX Spark)

1. Convert official `deepseek-ai/DeepSeek-V4.1-Flash-1214` safetensors into per-rank `.dsw` weight files and Engram NVMe shards using the bundled `dsw_convert` and `engram_pack` binaries (see `/opt/pico/fleet.example.conf` and upstream `ds41f-4xgx10-switchless/README.md`).
2. Verify the 4-node RoCEv2 ring with `ring_test --fleet /etc/pico/fleet.conf --rank <0..3>`.
3. Launch one container per Spark node (`PICO_RANK=0..3`):

```bash
docker run --rm --gpus all --network host --ipc host \
  --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  --device /dev/infiniband:/dev/infiniband \
  -v /path/to/fleet.conf:/etc/pico/fleet.conf:ro \
  -v /path/to/dsgb10:/data/dsgb10 \
  -v /path/to/DeepSeek-V4.1-Flash-1214:/models/DeepSeek-V4.1-Flash-1214:ro \
  -e PICO_RANK=0 \
  -e PICO_TRACK=kld64 \
  -e PICO_LISTEN=127.0.0.1:18893 \
  ghcr.io/sybil-solutions/pico-dgx-ds4-spark@sha256:<digest> serve
```

Rank 0 exposes `/health` and `/v1/chat/completions` on `PICO_LISTEN` (`dsfront` binds specific loopback/private IPv4 addresses only, never `0.0.0.0`).

## Build

Built natively on GitHub's `ubuntu-24.04-arm` runner via `.github/workflows/release-image.yml` (`image=pico-dgx-ds4-spark`, `platform=linux/arm64`) with BuildKit SLSA provenance, SBOM, and GitHub build attestation.
