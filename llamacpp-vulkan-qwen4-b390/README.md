# llamacpp-vulkan-qwen4-b390

Native Mesa ANV Vulkan `llama.cpp` server image optimized for `Qwen/Qwen4-35B-A3B` (`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` + `mmproj-F16.gguf`) on **Intel Arc B390 (Panther Lake Xe3, 64 GB unified LPDDR5X-9600)** with:

- **Speculative decoding:** built-in 1-layer hybrid MTP (`--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-backend-sampling`)
- **Vision:** `mmproj-F16.gguf`
- **512K context window:** `-c 524288` with lossless `f16` target KV cache (`q8_0` MTP KV cache)
- **Engram on NVMe disk:** 10.73 GiB `per_layer_token_embd` table kept on SSD via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` (`< 0.1%` resident in RAM)

## Source & Patches

Built from pinned upstream `ggml-org/llama.cpp@7a7142b20f012d06e9a351e3ab0bc9b6553b9475` with `patches/qwen4-vulkan-b390.patch`:

1. **`mul_mat_vecq.comp`**: `DATA_A_Q8_0` `K_PER_ITER=16` zero-spill swapped loop (`~109 GB/s` on Arc B390).
2. **`qwen4exp.cpp` + `llama-context.cpp`**: `eh_proj` 2D reshape, bit-exact `0.25` HC scale fold (`QWEN4_FOLD_HC_SCALE=1`), load-time merged `wq+wk+wv`, `ffn_gate_shexp+ffn_up_shexp`, and `index_k_proj+index_q_proj` projections (`QWEN4_MERGE_PROJ=1`), and compact `96K Q3_K` draft-only MTP LM head (`QWEN4_MTP_VOCAB_LIMIT=96000 QWEN4_MTP_HEAD_QUANT=q3_K`) keeping the target `248K Q6_K` LM head 100% lossless.
3. **`common/speculative.cpp`**: fused `MTP_SYNC + MTP_DRAFT` single-batch pass (`QWEN4_MTP_FUSE_SYNC=1`).
4. **`ggml-vulkan.cpp` + `rms_norm.comp`**: `HC_POST_GATE3` (`GGML_VK_FUSE_HC_POST_3OP=1`), `RMS_NORM_SCALE`, strided `SIGMOID_MUL`, compute-only pipeline barriers (`GGML_VK_COMPUTE_BARRIER_ONLY=1`), and Intel large-workgroup dispatch for small-M `Q8_0` matmuls (`GGML_VK_INTEL_LARGE_WG_M=2048`).

## Runtime

Requires render-node passthrough (`--device /dev/dri/renderD128`) and a persistent shader cache mount (`MESA_SHADER_CACHE_DIR`). Base is `archlinux` (by digest) with `vulkan-intel` (Mesa 26.3+ ANV).
