# pico-dgx-ds4-spark

Native CUDA/C++20 + RoCEv2 serving image for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (rev `8108c1f477ea07125394e8be834696f6f9b13cfe`, 1M context, DSpark speculative decoding) across **4× NVIDIA DGX Spark (GB10, `sm_121a`, `linux/arm64`)** connected over dual 200G ConnectX-7 RoCEv2 rails.

## Provenance & License

- **100% MIT-licensed open-source stack.**
- **Upstream engine:** [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) pinned at `922dddb1a35e521148022ee11264632da1f0ddc0` (tarball `sha256:4f6cf4c0900158ca993fd0d8cd0b851708e8d688cef1a4843c8da2bf901a0432`).
- **Multi-concurrency patch (`patch/climb1214.patch`, E01–E21):**
  - 32 active slots & `WIDE256` CUDA-graph buckets with exact solo isolation (`DSGB10_EXACT_SOLO=136`).
  - Batched packed DSpark accepts, co-prefill, and chunked mixed prefill-decode (`DSGB10_MIXED_PREFILL=1` + queued overlap).
  - Direct-output wide sparse attention (`DSGB10_ATTN_WIDE_SPLIT=1`), fused MoE/attention direct-to-ring reduce-scatter staging (`DSGB10_FUSE_RS=1`, `DSGB10_FUSE_WOB_RS=1`), 4-CTA `mix_allreduce`, single-read 256-row coded vocab head (`DSGB10_HEADG_256=1`).
  - Single-pass 224-row top-3 DSpark drafter (`DSGB10_DRAFT_TOP3=1`, `DSGB10_DRAFT_OEA_CAP=32`) + batched confidence MLP (`cfmlp_1214.bin`).
  - Optional KLD-gated mass-weighted hot-set `OEA_CAP` (`kld80` / `kld64` tracks, strictly off at `C1`) + full-129,280-vocab float64 KL evaluation harness (`engine-tools/kld_compare.py`).
- **Frontend:** Rust `dsfront` OpenAI-compatible HTTP/SSE server compiled `--release --locked` against upstream `Cargo.lock`.

## Tracks

Select via `-e PICO_TRACK=...`:

| Track | Quality Gate (Full 129,280-Vocab Float64 KL vs Lossless) | Behavior |
|---|---|---|
| `lossless` *(default)* | `0.00000 nats` (100% bit-exact across 132.4M logits) | Unmodified routing, FP32 reduce-scatter (`OEA` off) |
| `kld80` | `0.0656 nats` (`32/32` concurrent verifiable gate) | Mass-weighted `OEA_CAP=80,2,16` + BF16-RS (exact at `C1`) |
| `kld64` | `0.0982 nats` (`32/32` concurrent verifiable gate) | Mass-weighted `OEA_CAP=64,2,16` + BF16-RS (exact at `C1`) |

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
  -e PICO_TRACK=lossless \
  -e PICO_LISTEN=127.0.0.1:18893 \
  ghcr.io/sybil-solutions/pico-dgx-ds4-spark@sha256:<digest> serve
```

Rank 0 exposes `/health` and `/v1/chat/completions` on `PICO_LISTEN` (`dsfront` binds specific loopback/private IPv4 addresses only, never `0.0.0.0`).

## Build

Built natively on GitHub's `ubuntu-24.04-arm` runner via `.github/workflows/release-image.yml` (`image=pico-dgx-ds4-spark`, `platform=linux/arm64`) with BuildKit SLSA provenance, SBOM, and GitHub build attestation.
