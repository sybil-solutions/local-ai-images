# vllm-nemochonk-spark

vLLM `linux/arm64` SM121 / NVIDIA DGX Spark (GB10) image for `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`MistralLarge5ForConditionalGeneration`), built on `vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2` (`linux/arm64`) plus `mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3` and `nemochonk-sm12x-tp2-opt.patch`.

## Highlights (4× NVIDIA DGX Spark GB10, SM121, TP=4 over dual 200G RoCEv2, 100% lossless default)
- SM12x/SM121 paths: Humming MXFP4 routed experts, Triton sparse MQA, CuteDSL low-latency router & GDP decay GEMMs
- PR #15 fused Householder Triton GDP decode (`v_dim=64, k_dim=128, num_householder=3`) + fused `gdp_gates`
- PR #18 quantized draft LM head (`nvfp4`/`fp8`) with target `lm_head` preserved in FP32
- `MistralLarge5MTP.get_top_tokens()` + `use_local_argmax_reduction` (avoids draft vocab AllGather across 4 Sparks over RoCEv2)
- `RoutedMoEOverlap` for `HummingIndexedExperts` via `_DEDICATED_MOE_WORKSPACE` (`VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1`, `VLLM_MISTRAL_ROUTED_MOE_OVERLAP_SIDE_AR_MAX=64`)
- Cached `StreamingParserEngine` drop-terminal regex + local-file `runai_utils` fallback
- Opt-in labelled lossy toggle `VLLM_MISTRAL_GDP_ONLINE_MXFP8=1` (default `0` = 100% lossless)

## Build
```sh
gh workflow run release-image.yml -R sybil-solutions/local-ai-images \
  -f image=vllm-nemochonk-spark -f tag=v1 -f platform=linux/arm64 -f sbom=false
```
