# vllm-nemochonk-spark

vLLM `linux/arm64` native `sm_121a` / NVIDIA DGX Spark (GB10) image for `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`MistralLarge5ForConditionalGeneration`), built on `vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2` (`linux/arm64`) + `mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3` + AOT-compiled `sm_121a` extensions from `kacper-daftcode/vLLM-Moet@7d795734` + DGX Spark `v3` enhancements.

## Highlights (4× NVIDIA DGX Spark GB10, SM121, TP=4 over dual 200G RoCEv2, 100% lossless default)
- **RoCEnante (`VLLM_ENABLE_ROCE_ALLREDUCE=1`)**: 100% bit-exact dual-rail one-shot RDMA AllReduce/AllGather over ConnectX-7 RoCEv2 (`flashinfer.experimental.b12x.comm.roce`), cutting decode AllReduce latency `2.74×–3.52×` (`13.4–18.9 µs` vs `47–52 µs` NCCL)
- **`Sm120Mxfp4W4A8Experts` (`sm_121a`)**: Native `mma.sync kind::mxf8f6f4` W4A8 MXFP4×MXFP8 routed MoE (`decode == prefill` bit-exact, zero dead pad-pair `route_out` zeroing, `VLLM_MOET_DEC_RESERVE_CTAS` for deadlock-free `RoutedMoEOverlap` on 48-SM GB10)
- **`nemochonk_gdp_sm120` (`sm_121a`)**: Native CUDA fused rank-3 Householder FP32 GDP recurrence + fast BF16 `w_decay_beta` / `wk_weights_proj` / `moe.gate` GEMVs + `cublasGemmEx` router prefill
- **`VLLM_MOET_SPARSE_MQA_DRAFT_META=1`**: In-place draft decode metadata update unlocking unbroken single-graph autoregressive MTP drafting
- **Quantized Draft LM Head + Local Argmax**: `draft_lm_head_quantization: "nvfp4"` (via `HummingNvFp4LinearKernel` on SM121) + `use_local_argmax_reduction: true` (100% target-lossless under exact rejection sampling)
- **Opt-in labelled lossy toggles (all disabled by default)**:
  - `VLLM_MISTRAL_TRUNK_ONLINE_QUANT=off|gdp_fp8|gdp_nvfp4|trunk_fp8|trunk_nvfp4|all_fp8|all_nvfp4`
  - `VLLM_MISTRAL_INDEXER_ONLINE_QUANT=off|fp8|nvfp4`
  - Single-CTA 512-thread CUDA OEA-Cap (`VLLM_NEMOCHONK_OEA_CAP`, `VLLM_NEMOCHONK_OEA_MODE=drop|reroute`, `VLLM_NEMOCHONK_OEA_CONVEX`, `VLLM_NEMOCHONK_OEA_PIN_TOP1`, `VLLM_NEMOCHONK_TOPK`, `VLLM_NEMOCHONK_DRAFT_OEA_CAP`)

## Build
```sh
gh workflow run release-image.yml -R sybil-solutions/local-ai-images \
  -f image=vllm-nemochonk-spark -f tag=v3 -f platform=linux/arm64 -f sbom=false
```
