# vllm-nemochonk-spark

vLLM `linux/arm64` native `sm_121a` / NVIDIA DGX Spark (GB10) image for `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`MistralLarge5ForConditionalGeneration`), built on `vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2` (`linux/arm64`) + `mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3` + AOT-compiled `sm_121a` extensions from `kacper-daftcode/vLLM-Moet@7d795734`.

## Highlights (4× NVIDIA DGX Spark GB10, SM121, TP=4 over dual 200G RoCEv2, 100% lossless default)
- **`Sm120Mxfp4W4A8Experts` (`sm_121a`)**: Native `mma.sync kind::mxf8f6f4` W4A8 MXFP4×MXFP8 routed MoE (`decode == prefill` bit-exact, `224 GB/s` / 100% GB10 DRAM bandwidth across `M=1..512`)
- **`nemochonk_gdp_sm120` (`sm_121a`)**: Native CUDA fused rank-3 Householder FP32 GDP recurrence (`0.48–0.81 ms` across all 40 layers, `100.0%` bit-exact) + fast BF16 `w_decay_beta` & `wk_weights_proj` GEMVs + bit-exact BF16 `moe.gate` GEMV / `cublasGemmEx` router prefill (`VLLM_MOET_GDP_SM120=1`, `VLLM_MOET_GATE_SM120=1`)
- **`VLLM_MOET_SPARSE_MQA_DRAFT_META=1`**: In-place draft decode metadata update unlocking unbroken single-graph autoregressive MTP drafting
- **`VLLM_MOET_ROUTED_MOE_OVERLAP=1`**: Dedicated side-stream overlap of `Sm120Mxfp4W4A8Experts`
- **Quantized Draft LM Head + Local Argmax**: `draft_lm_head_quantization: "nvfp4"` (via `HummingNvFp4LinearKernel` on SM121) + `use_local_argmax_reduction: true` (eliminates 262K-vocab draft AllGathers over RoCEv2; target verification stays exact BF16/FP32)
- **Zero-VRAM MTP placeholders** + cached `StreamingParserEngine` regex + local-file `runai_utils` fallback
- **Opt-in labelled lossy trunk toggle**: `VLLM_MISTRAL_TRUNK_ONLINE_QUANT=off|gdp_fp8|gdp_nvfp4|trunk_fp8|trunk_nvfp4` (default `off` = 100% lossless BF16 trunk)

## Build
```sh
gh workflow run release-image.yml -R sybil-solutions/local-ai-images \
  -f image=vllm-nemochonk-spark -f tag=v2 -f platform=linux/arm64 -f sbom=false
```
