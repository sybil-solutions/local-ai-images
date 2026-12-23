# vllm-kimi-k31-b300

Pinned Blackwell Ultra (SM103a) vLLM image for serving `moonshotai/Kimi-K3.1-Pro` at full 1M context (`1,048,576`) on 8× NVIDIA HGX B300 SXM6 (`DP2×TP4+DCP4+EP8`, `NVLinkOneSided` MXFP8×MXFP4 SiTU MegaMoE, per-layer `MXFP8` `self_attn.o_proj` NVLink `multimem` `GEMM-RS`, static `Cov-EPLB`, and ModelOpt `MXFP8` DSpark `k=7` adaptive speculative decoding).

## Base & Patches

- **Base:** `vllm/vllm-openai@sha256:d10d253b820ba8ff78da6e3f5a0f79c21f32ca4b68dc6b21b81aa56504e1cd3c` (upstream Dec-19 nightly `9192bb291`)
- **Upstream base patch (`kimi-k31-b300.patch.gz`):**
  - `DeepGEMM#50`, `DeepGEMM#68` (vendored SM100 MQA logits / MegaMoE scheduler)
  - `vllm#75865`, `vllm#75886`, `vllm#70698` (`expandable_segments:True`, DP prefill hold, KV accounting)
  - `FlashInfer#10057`, `vllm#72872` (SM103 `NVLinkOneSided` MXFP8×MXFP4 SiTU MegaMoE)
  - `FlashInfer#10574`, `#10563`, `#10571` (20 MiB L2-fit FC1 ring, idle-warp pull, runtime token bound, cached direct combine + PDL)
  - `vllm#71997` (bounded adaptive-verification warmup reserve)
  - `vllm#75456`, `#75956`, `#75430` (hybrid Mamba preemption offload + CPU drain fixes)
  - `gemm_rs_ar.py`: `VLLM_GEMM_RS_MIN_M` env knob
- **SM103a Blackwell Ultra optimization stack (`csrc/` + `b300-sm103a-kernels.patch.gz`):**
  - **8 pure-source `sm_103a` CUDA C++ libraries** compiled during `docker build` (CPU-only, no GPU needed, `0` local-memory spills) into `/opt/kimi-b300/lib/`:
    - `libkda_commit_b300_prod.so` — 256T coalesced 8-row prefetch `KdaCommit` (`2.58×` over stock on B300)
    - `libmxfp4_quant_b300.so` — `LDG.E.256` + HW Blackwell `cvt.rp.satfinite.ue8m0x2.f32` + 5-op unsigned `128×4` swizzled MXFP4/MXFP8 quantization (`1.43×` Warm-L2, bit-identical across all 65,536 BF16/FP16 values)
    - `libmx_fusions_b300.so` — 7 SM103a producer-fused kernels (`RMSNorm→MXFP4/MXFP8`, `Add+RMSNorm→MXFP8`, `RMSNorm+GatedSigmoid→MXFP8`, `Fused Q/KV Norm→MXFP4`, `SigmoidMul→MXFP8`, `SiTU+Mul→MXFP4`, `SiLU+Mul→MXFP8`, `Concat→ScaledFP8`, `1.38×–3.60×`)
    - `libsampling_b300.so` — bit-exact Murmur3-32 Gumbel-Max + Philox4x32-10 spec-decode rejection (`1.43×–2.43×`)
    - `librouter_topk_3e_b300.so` — single-kernel `tcgen05` UMMA + 2D TMA + cluster-DSMEM MoE Router GEMM (`M=24..128`, `1.22×–1.37×`) + 7-warp single-`CREDUX.MAX` bit-exact `single_group_topk`
    - `libmamba_conv_fast_b300.so` — vectorized `kda_compact_conv_state` (`3.09×`) + `mamba_align` (`8×–23.5×`)
    - `libattn_res_b300.so` — Block AttnRes v5 (`LDG.E.256` + fused 2-delta add + PDL, `1.03–1.38×` 1-delta, `1.57–2.33×` 2-delta)
    - `libstage3d_comm_b300.so` — NVLink P2P `TP4 HeadGather` (`1.26–1.70×`), persistent 3-wave `DCP A2A` combine (`T≤224`), `DCP Q-gather` (`T≥480`), and fused TopK wait
  - **CuTeDSL & Python graph/overlap optimizations (`b300-sm103a-kernels.patch.gz`):**
    - Warp-specialized `KdaTcVerify2TM` (`verify_ws_tm.py`, IEEE `div_full`, `+26–30%`)
    - Dual-die B300 HBM weight placement (`die_local.py`) with `empty_cache()` retry on R615+ drivers (graceful no-op on single-domain drivers)
    - Multi-stream overlap: deferred `shared_experts` wait, MLA shared quant, `g_proj` zero-copy overlap, `wkv` + piecewise indexer overlap (with `ShardQ` & CTA cap `72`), fused DSA BF16 weights cast, DSpark fused AllReduce+RMSNorm
    - Certified B300 defaults: `VLLM_GEMM_RS_MIN_M=129`, `VLLM_K31_MEGAMOE_KNOBS='{"entry_prefetch_bytes":100663296,"weight_evict":"first"}'` (96 MiB L2 entry prefetch)
- `/opt/kimi-b300/prepare_dspark_mxfp8.py`: deterministic CPU quantizer turning stock `Inferact/Kimi-K3.1-Pro-DSpark` into `ModelOpt MXFP8` (enabling vLLM's fused single-GEMM `_context_kv_proj` across all 5 draft layers).

## Kill-Switches & Tuning Knobs

Every optimization defaults to its B300-certified setting and can be disabled individually by passing `-e <VAR>=0`:

| Environment Variable | Default | Controls |
| --- | --- | --- |
| `VLLM_K31_DIE_LOCAL` | `1` | Dual-die B300 HBM weight locality placement |
| `VLLM_K31_FAST_KDA_COMMIT` | `1` | `libkda_commit_b300_prod.so` coalesced KdaCommit |
| `VLLM_K31_FAST_KDA_VERIFY_TM` | `1` | Warp-specialized CuTeDSL `KdaTcVerify2TM` |
| `VLLM_K31_FAST_MX_QUANT` | `1` | `libmxfp4_quant_b300.so` MXFP4/MXFP8 swizzled quant |
| `VLLM_K31_STAGE3D_MX_FUSIONS` | `1` | `libmx_fusions_b300.so` (sub-flags: `VLLM_K31_FUSE_{SITU_MXFP4,RMSNORM_MXFP4,GATE_MXFP8,CONCAT_FP8,DRAFT_MXFP8}`) |
| `VLLM_K31_FAST_SAMPLING` | `1` | `libsampling_b300.so` Murmur3/Philox sampling & rejection |
| `VLLM_K31_STAGE3E_ROUTER_GEMM` | `1` | `tcgen05`+TMA Router GEMM (`MIN_M=24`, `MAX_M=128`) |
| `VLLM_K31_STAGE3E_TOPK` | `1` | 7-warp `CREDUX.MAX` `single_group_topk` |
| `VLLM_K31_FAST_KDA_COMPACT_CONV` / `VLLM_K31_FAST_MAMBA_ALIGN` | `1` | `libmamba_conv_fast_b300.so` |
| `VLLM_K31_FAST_ATTN_RES` / `VLLM_K31_FUSE_ATTN_RES_DELTA2` | `1` | `libattn_res_b300.so` Block AttnRes v5 + 2-delta fusion (`1DELTA_MIN_T=96`) |
| `VLLM_STAGE3D_DCP_A2A_PERSISTENT` / `VLLM_STAGE3D_TP4_HEAD_GATHER` / `VLLM_STAGE3D_TOPK_FUSED_WAIT` / `VLLM_STAGE3D_Q_GATHER_FAST` | `1` | `libstage3d_comm_b300.so` NVLink P2P collective kernels |
| `VLLM_K31_DEFER_SHARED_WAIT` / `VLLM_K31_MLA_SHARE_QUANT` / `VLLM_K31_MLA_GPROJ_OVERLAP` / `VLLM_K31_GPROJ_ZERO_COPY` / `VLLM_K31_MLA_WKV_OVERLAP` / `VLLM_K31_MLA_INDEXER_OVERLAP` / `VLLM_K31_DRAFT_FUSED_AR_NORM` / `VLLM_K31_FUSE_DSA_WEIGHTS_CAST` | `1` | Multi-stream overlap & graph fusions |
| `VLLM_GEMM_RS_MIN_M` | `129` | Minimum M for NVLink `multimem` GEMM-RS |
| `VLLM_K31_MEGAMOE_KNOBS` | `{"entry_prefetch_bytes":100663296,"weight_evict":"first"}` | FlashInfer MegaMoE L2 prefetch & eviction tuning |

## Benchmarks (8× NVIDIA HGX B300 SXM6, `Kimi-K3.1-Pro` 1024K)

Measured 1:1 on the same 8× B300 node against the previous `vllm-kimi-k31-b300` image (`a0352c8524d2`, `sybil-solutions/local-ai-registry#759` config: `DP2×TP4+DCP4+EP8`, ModelOpt MXFP8 DSpark `k=7`, `--ignore-eos`):

- **`8K C=64` (`output=1024`):**
  - Total decode: `3,924.3 → 4,933.8 tok/s` (**`+25.73%`**)
  - Per-request decode: `59.76 → 77.03 tok/s` (**`+28.89%`**)
  - Prefill: `30,134.1 → 37,767.7 tok/s` (**`+25.33%`**) | TTFT: `9.34 → 7.60 s` (**`-18.63%`**) | Gap p95: `64.6 → 56.7 ms` (**`-12.28%`**)
- **20-cell concurrency ladder (`output=512`, `C=1..384`, `0` errors, `0` preemptions — wins 20/20 cells):**
  - All 17 decode cells geomean: **`+19.56%`** aggregate (`+11.1%` to `+33.6%`), **`+19.63%`** per-user, **`+17.24%`** server output
  - `short_decode` (`C=1..384`): **`+22.81%`** agg (`C=1`: `147.9→197.6`, `C=64`: `4,293.5→5,319.5`, `C=256`: `9,428.8→12,083.6`, `C=384`: `11,781.8→14,851.5 tok/s`)
  - `coding_16k_warm` (`C=16..128`): **`+16.22%`** agg (`C=32`: `2,348→2,945`, `C=128`: `6,408→7,654 tok/s`)
  - `agent_64k_warm` (`C=32..128`): **`+15.67%`** agg (`C=128`: `5,855→6,917 tok/s`, TTFT `8.72→7.63 s`)
  - `cold_16k_prefill` (`C=16..64`): **`+10.49%`** (`32.6k–35.9k → 36.4k–39.5k tok/s`)
- **Quality gates:** Math, Tool-calling, `C=12` concurrent math (`12/12`), and cold-cache `8K C=64` needle-in-a-haystack (`64/64 PASS` in `15.69 s`), `0` Xids.
  *(Note: the local benchmark also enabled an external cubin scheduler hook contributing ~0.5–1%; this image is 100% pure source-built CUDA/CuTeDSL/Python with no prebuilt binaries or `LD_PRELOAD` hooks.)*
