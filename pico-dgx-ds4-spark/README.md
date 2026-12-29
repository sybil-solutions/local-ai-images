# pico-dgx-ds4-spark

Native CUDA/C++20 + RoCEv2 serving image for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (rev `8108c1f477ea07125394e8be834696f6f9b13cfe`, 1M context, 256 default slots / up to 1,024 slots, DSpark speculative decoding) across **4× NVIDIA DGX Spark (GB10, `sm_121a`, `linux/arm64`)** connected over dual 200G ConnectX-7 RoCEv2 rails.

## Provenance & License

- **100% MIT-licensed open-source stack.**
- **Upstream engine:** [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) pinned at `922dddb1a35e521148022ee11264632da1f0ddc0` (tarball `sha256:4f6cf4c0900158ca993fd0d8cd0b851708e8d688cef1a4843c8da2bf901a0432`).
- **Multi-concurrency patch (`patch/climb1214.patch`, E01–E165 / Waves 52–104):**
  - Up to 1,024 active slots (`PICO_SLOTS=256` default for `14–15 GiB` RAM headroom, configurable to `1024`) & `WIDE1024` CUDA-graph buckets with SP4 sequence-parallel decode from `R >= 192` (`DSGB10_WIDE_SP4=192`).
  - Online 8-warp pipelined sparse attention (`DSGB10_ATTN_FAST=6`) with window-block prefetch (`REG:125, STACK:0`) & 64-bit `live_mask`, 4× `sfb` scale deduplication in `k_gemm_fp8`/`k_gemm16`/`wob3_exact` (`-35..48` regs), parallel-load + local-L2 `sum8_bf16`/`sum4_f32` collective reductions, `k_sample` stack elimination (`STACK:24608->24`), tail-clamped `HEAD_BN128=2`, `markov_kernel_v2` + `MARKOV_FUSE_CF=1`, exact YOCO `CED_MIN_BATCH=640`, striped FFN AR (`FFN_STRIPE_AR=1`), `WQB/WOB_BN64`, `MOE_DOWN_WEF=2`, `MOE_DOWN_G=2`, `ATTN_KV_STREAM=1`, and `SPEC_FUSED_AG=1`.
  - Wide DSpark drafter optimizations (`-44%` draft-pass latency): unpruned 128-expert 1-pass 7-draft DSpark (`DRAFT_MAX=7, DYN=0`) with per-tier `SURV_POW=0.45 / SURV_POW_HI=0.35`, FP8×FP8 tensor-core draft LM head (`DSGB10_DRAFT_HEAD8_FP8=1`, `DRAFT_HEAD8_M64=1`), fused FP8 AR+`hc_post` (`DSGB10_DRAFT_AR_FP8=1`) with direct BF16 RDMA staging (`DSGB10_DRAFT_STAGE=1`), single-launch 2-warp `decode_prep`, 1-split SWA, FP8×FP8 accept GEMM, and L2-swizzled native `fp8x4` `markov_kernel`.
  - Lossless continuous-batching & prefill engines: Pause Emit-Ahead (`DSGB10_PAUSE_EMIT_AHEAD=1`), Cross-Slice Draft Preservation (`DSGB10_PAUSE_KEEP_DRAFTS=1`, `PAUSE_HOLD_HIGH_MS=1300`), split 600B `ControlHdr` (110× less TCP rendezvous traffic with `COPY_SHARED=1`), Warm+Cold Long Co-Prefill up to 2,048 rows (`DSGB10_CO_MAX_N=1024`), `--snap-all` snapshot acceleration, and lock-free `dsfront` + `/tokenize`.
  - Lossless speculative & verify breakthroughs (`W104_FINAL`, `pico-e165`, Waves 89–104):
    - **Adaptive `k0=6 + top1_prior` OEA (`DSGB10_OEA_K0_ADAPT=64`):** preserves `k0=6` + `top1_prior=1` at `R <= 64` (C4/C8) while keeping `k0=4` at `R > 64` (C16/C32), slashing C4/C8 decoder caps from `120/128 → 44/68` while *lowering* full-129K KLD (`C4 0.00962 → 0.00747`, `C8 0.00999 → 0.00881`, `C16 0.00924`, `C32 0.00932`, `C1 0.00000`).
    - **Row-capped Certified FP8 LM Head (`DSGB10_CERT_WIDE=64`, `WIDE_HEAD8=0`):** exact certified LM head for `R <= 64` (`-2.3 ms` C4 / `-1 ms` C8, `0.00000` KLD) with zero penalty at C16/C32.
    - **Zero-KLD Drafter & Cost-Curve Tuning:** single-pass `DRAFT1=2` (`-7 ms` on C4), `DRAFT_OEA_CAP=64` + `DRAFT_OEA_HARD=1` (halves DSpark MoE reads at `0.00000` target KLD), `HEAD4_BATCH=2` + `HEAD4_C1=1` (MXFP4 draft head on C1, FP8 tensor-core GEMM on C4–C16), `COPY_SOLO_SELF=1`, and hardware-calibrated `WIDE_CONCAVE=49.0,1.25,64,0.88,112,0.45` + `WIDE_COST=21.0,2.50,49.0,1.25`.
    - **Uncapped Exponential Shared-Copy Ramp + Cross-Session SAM (`B06v6-RAMP`):** rolling cross-session completed-response global corpus (`DSGB10_COPY_GLOBAL=1`), `S>=6` bucket-relaxed shared copy (`DSGB10_COPY_SHARED_RELAX=2`), 16-token resync (`DSGB10_COPY_RESYNC=1`), adaptive `COPY_RESET_MAX_S=4`, and uncapped `15 → 31 → 63` exponential shared-copy ramp on whole-accepted runs (`DSGB10_COPY_SHARED_MAX_R=64`, `DSGB10_COPY_SHARED_N0=15` for `S>1` while preserving solo `S=1` `n0=32`).
    - **Zero-Cost 3-Way Leaf-Sibling & Solo `PCTree` (`B04-TOP3` + `B04-SOLO`):** extracts `top2` & `top3` siblings at `j=0` with zero extra draft FLOPs and zero extra RDMA collectives (`+24 B` piggybacked on `all_gather`), full 40-layer `kv_write`/`compressor_emit`/`indexer`/`sparse_attn`/`SP4`/Engram isolation, `<5 µs` `k_sib_commit`, same-bucket tail-to-sibling swap (`PCTREE_TOP3=1`, `TOP3_MIN_P=0.15`, `MAX_DROP_SV=0.35`), and cliff-aware `C1` solo 3-way `PCTree` (`PCTREE_SOLO=1`, `FREE_MIN_R=4`, `CROSS_MIN_P=0.22`). Also includes optional native `DSpine2-b8` drafter support via `--draft-weights`.
- **Frontend:** Rust `dsfront` OpenAI-compatible HTTP/SSE server compiled `--release --locked` against upstream `Cargo.lock`.

## Tracks

Select via `-e PICO_TRACK=...`:

| Track | Quality Gate (Full 129,280-Vocab Float64 KL vs Lossless) | Behavior |
|---|---|---|
| `lossless` *(default, W104_FINAL / e165)* | **`32/32 PASS`** C32 gate (`198.4 t/s`) · **5/5 tiers `< 0.0100 nats`** (`C1 0.00000 / C4 0.00747 / C8 0.00881 / C16 0.00924 / C32 0.00932`) | 6/6 lab gates (`65.7 t/s` decode, `704.7K` needle `8,942 t/s` prefill), Pop!_OS real 128-sess (cold `C1 76.9 / C4 149.3 / C8 208.9 / C16 289.7`; warm `C1 80.5 / C4 186.2 (+29.9% vs L27) / C8 227.6 / C16 310.4 (+11.1% vs L27)`), pure decode (cold `C1 102.5 (+6.7%) / C4 186.3 / C8 270.9 / C16 429.4 (+22.4%)`; warm `C1 92.0 / C4 210.8 / C8 302.6 (+21.2%) / C16 419.0`; 2-run mean `97.3 / 198.6 / 286.8 / 424.2`, `0` errors/restarts) |
| `exact` | **`32/32 PASS`** · **`0.00000 nats`** bit-exact on all tiers (`OEA` off, `HEAD8` off, FP32 RS) | Same `pico-e165` zero-KLD kernel, prefill, `B06v6-RAMP` SAM copy, and `B04-SOLO/TOP3` `PCTree` stack with unmodified 384-expert routing on every layer |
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
  -e PICO_TRACK=lossless \
  -e PICO_LISTEN=127.0.0.1:18893 \
  ghcr.io/sybil-solutions/pico-dgx-ds4-spark@sha256:<digest> serve
```

Rank 0 exposes `/health` and `/v1/chat/completions` on `PICO_LISTEN` (`dsfront` binds specific loopback/private IPv4 addresses only, never `0.0.0.0`).

## Build

Built natively on GitHub's `ubuntu-24.04-arm` runner via `.github/workflows/release-image.yml` (`image=pico-dgx-ds4-spark`, `platform=linux/arm64`) with BuildKit SLSA provenance, SBOM, and GitHub build attestation.
