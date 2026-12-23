# ghcr.io/sybil-solutions/vllm-kimi-k31-b300: Kimi-K3.1-Pro (1M context) on 8x NVIDIA HGX B300 SXM6 (sm_103a).
#
# Pure-source patch + SM103a CUDA kernel stack on top of pinned upstream vLLM nightly 2026-12-19 (9192bb291):
#   Base stack (kimi-k31-b300.patch.gz):
#   - DeepGEMM#50 + DeepGEMM#68 (vendored sm100_mqa_logits / mega_moe headers)
#   - vllm#75865 + vllm#75886 + vllm#70698 (expandable_segments + DP2 prefill hold + KV fixes)
#   - FlashInfer#10057 + vllm#72872 (SM103 NVLinkOneSided MXFP8xMXFP4 SiTU MegaMoE)
#   - FlashInfer#10574 + #10563 + #10571 (20 MiB L2-fit FC1 ring, idle-warp pull, runtime token bound, cached direct combine + PDL)
#   - vllm#71997 (bounded adaptive-verification reserve -> reclaims GPU KV HBM)
#   - vllm#75456 + #75956 + #75430 (hybrid Mamba preemption offload + CPU drain fixes)
#   - gemm_rs_ar.py configurable VLLM_GEMM_RS_MIN_M
#   - /opt/kimi-b300/prepare_dspark_mxfp8.py: deterministic CPU ModelOpt MXFP8 quantizer for Inferact/Kimi-K3.1-Pro-DSpark
#
#   SM103a Blackwell Ultra optimization stack (csrc/ + b300-sm103a-kernels.patch.gz):
#   - 8 source-compiled sm_103a CUDA C++ libraries (/opt/kimi-b300/lib/lib*.so):
#     * libkda_commit_b300_prod.so    : 256T coalesced 8-row prefetch KdaCommit
#     * libmxfp4_quant_b300.so        : LDG.E.256 + HW UE8M0 + 5-op unsigned 128x4 swizzled MXFP4/MXFP8 quant
#     * libmx_fusions_b300.so         : 7 producer-fused RMSNorm/SiTU/SiLU/Sigmoid/Concat -> MXFP4/MXFP8/FP8 kernels
#     * libsampling_b300.so           : bit-exact Murmur3-32 Gumbel-Max & Philox4x32-10 spec-decode rejection
#     * librouter_topk_3e_b300.so     : tcgen05 UMMA + 2D TMA Router GEMM + 7-warp CREDUX.MAX TopK
#     * libmamba_conv_fast_b300.so    : vectorized kda_compact_conv_state + mamba_align
#     * libattn_res_b300.so           : Block AttnRes v5 (LDG.E.256 + fused 2-delta add + PDL)
#     * libstage3d_comm_b300.so       : NVLink P2P TP4 HeadGather, DCP A2A (3-wave combine), Q-gather & TopK wait
#   - Warp-specialized CuTeDSL KdaTcVerify2TM (div_full) + dual-die B300 HBM weight locality retry
#   - Multi-stream MLA/indexer/shared-experts overlap, zero-copy g_proj, DSpark fused AR+Norm, MegaMoE L2 knobs
#   - Every optimization can be toggled individually via environment kill-switches (see README.md).
#
# No GPU required to build (nvcc CUDA 13.2 is included in the base image).

FROM vllm/vllm-openai@sha256:d10d253b820ba8ff78da6e3f5a0f79c21f32ca4b68dc6b21b81aa56504e1cd3c

COPY kimi-k31-b300.patch.gz /tmp/kimi-k31-b300.patch.gz
COPY b300-sm103a-kernels.patch.gz /tmp/b300-sm103a-kernels.patch.gz
COPY csrc /tmp/kimi-b300-csrc
COPY prepare_dspark_mxfp8.py entrypoint.sh /opt/kimi-b300/

RUN set -eu \
    && SITE=/usr/local/lib/python3.14/dist-packages \
    && chmod +x /opt/kimi-b300/entrypoint.sh /opt/kimi-b300/prepare_dspark_mxfp8.py /tmp/kimi-b300-csrc/build_sm103a_kernels.sh \
    && cd "$SITE" \
    && gzip -dc /tmp/kimi-k31-b300.patch.gz | patch -p1 --forward --batch --no-backup-if-mismatch \
    && gzip -dc /tmp/b300-sm103a-kernels.patch.gz | patch -p1 --forward --batch --no-backup-if-mismatch \
    && rm -f /tmp/kimi-k31-b300.patch.gz /tmp/b300-sm103a-kernels.patch.gz \
    && ! find "$SITE/vllm" "$SITE/flashinfer" -name '*.rej' | grep -q . \
    && /tmp/kimi-b300-csrc/build_sm103a_kernels.sh /opt/kimi-b300/lib \
    && rm -rf /tmp/kimi-b300-csrc \
    && for d in \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/communication \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/communication/nvlink_domain \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/helpers \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src/blackwell \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src/blackwell/inference \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src/blackwell/inference/mega \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src/schedulers; do \
      touch "$SITE/$d/__init__.py"; \
    done \
    && python3 -m compileall -q -f \
      "$SITE/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py" \
      "$SITE/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py" \
      "$SITE/vllm/v1/worker/gpu/sample/gumbel.py" \
      "$SITE/vllm/v1/worker/gpu/warmup.py" \
      "$SITE/vllm/v1/worker/mamba_utils.py" \
      "$SITE/vllm/v1/attention/ops/dcp.py" \
      "$SITE/vllm/v1/attention/ops/dcp_direct_a2a_cutedsl.py" \
      "$SITE/vllm/distributed/kv_transfer/kv_connector/v1/offloading" \
      "$SITE/vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py" \
      "$SITE/vllm/v1/kv_offload/cpu/manager.py" \
      "$SITE/vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py" \
      "$SITE/vllm/model_executor/kernels/linear/mxfp4/flashinfer.py" \
      "$SITE/vllm/model_executor/kernels/attention/dsa/dcp_topk_direct.py" \
      "$SITE/vllm/model_executor/layers/fusion/mx_fusions_b300.py" \
      "$SITE/vllm/model_executor/layers/fused_moe" \
      "$SITE/vllm/model_executor/layers/attention/mla_attention.py" \
      "$SITE/vllm/model_executor/layers/mla.py" \
      "$SITE/vllm/model_executor/layers/logits_processor.py" \
      "$SITE/vllm/model_executor/layers/quantization/online" \
      "$SITE/vllm/model_executor/models/qwen3.py" \
      "$SITE/vllm/model_executor/models/qwen3_dflash.py" \
      "$SITE/vllm/models/kimi_k3/nvidia" \
      "$SITE/vllm/utils/flashinfer.py" \
      "$SITE/flashinfer/moe_ep" \
      "$SITE/flashinfer/quantization/kernels" \
    && python3 -c "import ctypes, glob, importlib; \
libs = sorted(glob.glob('/opt/kimi-b300/lib/*.so')); \
assert len(libs) == 8, f'Expected 8 SM103a libs, got {len(libs)}'; \
[ctypes.CDLL(p) for p in libs]; \
mods = [ \
  'vllm.v1.worker.gpu.spec_decode.adaptive_verification', \
  'vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils', \
  'vllm.v1.worker.gpu.sample.gumbel', \
  'vllm.v1.worker.gpu.warmup', \
  'vllm.v1.worker.mamba_utils', \
  'vllm.v1.attention.ops.dcp', \
  'vllm.v1.attention.ops.dcp_direct_a2a_cutedsl', \
  'vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler', \
  'vllm.v1.kv_offload.cpu.manager', \
  'vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar', \
  'vllm.model_executor.kernels.linear.mxfp4.flashinfer', \
  'vllm.model_executor.kernels.attention.dsa.dcp_topk_direct', \
  'vllm.model_executor.layers.fusion.mx_fusions_b300', \
  'vllm.model_executor.layers.fused_moe.flashinfer_moe_ep', \
  'vllm.model_executor.layers.fused_moe.router.router_topk_3e_b300', \
  'vllm.model_executor.layers.fused_moe.router.gate_linear', \
  'vllm.model_executor.layers.fused_moe.router.grouped_topk_router', \
  'vllm.model_executor.layers.fused_moe.runner.moe_runner', \
  'vllm.model_executor.layers.fused_moe.runner.shared_experts', \
  'vllm.model_executor.layers.attention.mla_attention', \
  'vllm.model_executor.layers.mla', \
  'vllm.model_executor.layers.logits_processor', \
  'vllm.models.kimi_k3.nvidia.ops.attn_res', \
  'vllm.models.kimi_k3.nvidia.ops.recoverssm', \
  'vllm.models.kimi_k3.nvidia.recoverssm.kernels', \
  'vllm.models.kimi_k3.nvidia.recoverssm.cutedsl.verify_ws_tm', \
  'vllm.models.kimi_k3.nvidia.specialized_decode.runtime.logits_gather', \
  'flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend.block_scaled', \
  'flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend.die_local', \
  'flashinfer.quantization.kernels.mxfp4_quantize', \
  'flashinfer.quantization.kernels.mxfp8_quantize', \
]; \
[importlib.import_module(m) for m in mods]; \
import flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend.block_scaled as bs; \
assert hasattr(bs.BlockScaledSymmBuffer, 'can_write_output_directly'); \
print(f'vllm-kimi-k31-b300 CPU import + {len(libs)} SM103a .so CDLL check PASS')"

# Certified SM103a B300 runtime defaults (every optimization is individually toggleable via env vars)
ENV VLLM_K31_FAST_KDA_COMMIT_SO=/opt/kimi-b300/lib/libkda_commit_b300_prod.so \
    VLLM_K31_FAST_MX_QUANT_SO=/opt/kimi-b300/lib/libmxfp4_quant_b300.so \
    VLLM_K31_MX_FUSIONS_SO=/opt/kimi-b300/lib/libmx_fusions_b300.so \
    VLLM_STAGE3D_COMM_SO=/opt/kimi-b300/lib/libstage3d_comm_b300.so \
    VLLM_K31_FAST_SAMPLING_SO=/opt/kimi-b300/lib/libsampling_b300.so \
    VLLM_K31_STAGE3E_ROUTER_TOPK_SO=/opt/kimi-b300/lib/librouter_topk_3e_b300.so \
    VLLM_K31_FAST_MAMBA_CONV_SO=/opt/kimi-b300/lib/libmamba_conv_fast_b300.so \
    VLLM_K31_FAST_ATTN_RES_SO=/opt/kimi-b300/lib/libattn_res_b300.so \
    VLLM_K31_FAST_SAMPLING=1 \
    VLLM_K31_STAGE3E_ROUTER_GEMM_MIN_M=24 \
    VLLM_K31_STAGE3E_ROUTER_GEMM_MAX_M=128 \
    VLLM_STAGE3E_DCP_A2A_COMBINE_WAVES=3 \
    VLLM_STAGE3E_OVERLAP_CTA_CAP=72 \
    VLLM_GEMM_RS_MIN_M=129 \
    VLLM_K31_MEGAMOE_KNOBS='{"entry_prefetch_bytes":100663296,"weight_evict":"first"}'

ENTRYPOINT ["/opt/kimi-b300/entrypoint.sh"]
