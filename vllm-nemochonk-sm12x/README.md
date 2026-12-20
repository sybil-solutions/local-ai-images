# vllm-nemochonk-sm12x

SM120 Super v20 vLLM serving image for **Mistral NemoChonk-Nano-95B-A7B-Preview** (`MistralLarge5ForConditionalGeneration`, MXFP8 + MXFP4 latent MoE + MTP `k=2` + Pixtral vision, `1,048,576` context) on 1–2× NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120).

## Contents
- **Base image:** `ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5` (pinned by `@sha256:64624ac9...` digest)
- **AOT `sm_120a` CUDA extensions** (compiled inside the Dockerfile; no GPU needed at build time):
  - `sm120_fast_ops.so` (`humming_moe_mul_sum`, `fast_align_block_size`, `cake_window_slots`, `rms_norm_gated_bf16_g64` + `packed8`, `layernorm_bf16_3072`, vec4/vec8 `splitk_reduce_f32_to_bf16`)
  - `vllm_moet_nemochonk_moe_w4a8_sm120.so` (unrolled SM120 MXFP4×MXFP8 MoE decode tail)
  - `vllm_moet_nemochonk_p2p_ar_wide_sm120.so` (36 MiB TP=2 P2P AllGather covering full `M <= 64` FP32 logits with zero NCCL Ring fallback, `8x512` `pdl_LATE` for `M <= 16`, `4x256` for `M > 16`, tunable `VLLM_MOET_P2P_PUSH_CTAS`)
  - `vllm_moet_nemochonk_gdp_sm120.so` (PDL `B <= 4` fused rank-3 Householder GDP decode + small-n preload)
- **B12x MXFP8 dense GEMMs:** cold-L2 188-SM plans, `M <= 16` A16 PDL + Blackwell TMA-B weight prefetch ahead of `griddepcontrol_wait()` with `EVICT_FIRST` L2 cache policy
- **Balanced-TP NVFP4 pruned draft LM head:** `/opt/vllm-moet/draft_vocabs/general_ascii_top131072.json` (`131,072` tokens out of `262,144`)
- **100% lossless default:** `VLLM_MISTRAL_GDP_ONLINE_MXFP8=0` (set `=1` for explicitly labelled opt-in lossy online MXFP8 GDP projections)

## Build
```sh
gh workflow run release-image.yml -f image=vllm-nemochonk-sm12x -f tag=sm120-super-v20 -f sbom=false
```
