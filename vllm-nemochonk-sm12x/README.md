# vllm-nemochonk-sm12x

vLLM SM120 / RTX PRO 6000 Blackwell image for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`MistralLarge5ForConditionalGeneration`), built on `vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2` plus `mistral/Mistral5-NemoChonk-Preview@16916ca` and `nemochonk-sm12x-tp2-opt.patch`.

## Highlights (2× RTX PRO 6000 Blackwell 96 GB, TP=2, 1,048,576 ctx, Vision, 100% lossless default)
- Upstream SM12x PRs (#7, #18, #19, #21, #23, #24, #25, #26) + runai local-file fallback
- PR #15 fused Householder Triton GDP decode tuned for SM120 (`BV=4/8, num_warps=2`)
- Measured SM120 TP2 BF16 CuTeDSL skinny GEMM plans (`wqkv_gate` 9216×3072, M=1..16)
- `MistralLarge5MTP.get_top_tokens()` + `use_local_argmax_reduction`
- `RoutedMoEOverlap` for `HummingIndexedExperts` via `_DEDICATED_MOE_WORKSPACE` (`VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1`, `VLLM_MISTRAL_ROUTED_MOE_OVERLAP_SIDE_AR_MAX=64`)
- Opt-in labelled lossy toggle `VLLM_MISTRAL_GDP_ONLINE_MXFP8=1` (default `0` = 100% lossless)
