# syntax=docker/dockerfile:1.7

# ghcr.io/sybil-solutions/vllm-ernie55-spark (v2): ERNIE-5.5-Flash-Preview (280B/14B MoE, 1M ctx,
# 37 HCA + 6 MLA-DSA + 4-stream mHC + 3-layer DSpark k=7) high-concurrency (>=90% roofline C8-C32,
# plus C64) lossless SM121 image for 2x & 4x NVIDIA DGX Spark (GB10, linux/arm64, dual-port 200GbE
# ConnectX-7 RoCEv2).
#
# Layers cleanly on the pinned SLSA-attested v1 SM121 base image (which already carries CUDA 13.5.37
# SBSA, rebuilt sm_121a vLLM native extensions, patched SM121 NCCL 2.30.7, TileLang 0.1.15,
# TileKernels 2.0.0, sparknet 0.5.0, FlashInfer, liburing, and the AOT sm_121a 512->10 PDL fast
# routing kernel), adding 10 verified 100% lossless high-concurrency overlays:
# - quant_config.py + attention.py + moe.py: hybrid TileLang (M<=64) / DeepGEMM (M>64) routing +
#   chunked FlashInfer sparse MLA & HCA decode fast-paths extended cleanly to M<=256 (CG256, zero
#   eager fallback at C=32 including M=224 DSpark bucket)
# - mhc.py: split mHC post/pre (M<=16) + unified mhc_post_project_prefill (M>=17)
# - gemm.py: cold-L2 bit-exact DECODE_FP8_CONFIGS winners for ERNIE-5.5 TP=4 + WIDE_DECODE <= 256
# - deepseek_tilelang_moe.py + tilelang_moe.py: dual-regime MoE decode stages (2/2 for M<16, 4/3
#   for M>=16)
# - adaptive_verification.py: per-concurrency band thresholds (C1 / C2-4 / C5-8 / C9-16 / C17+)
# - compressor.py: live-column clamp (avoids clamping all 131,072 1M-ctx columns x 5 groups/step)
# - block_table.py: per-row active 1024-column chunk watermarks in gather_block_tables (zero sync)

FROM ghcr.io/sybil-solutions/vllm-ernie55-spark@sha256:622b293ad7db46c48f9569e64641bb2c744fcee004b92de79175e4fd6807497b

ARG NCCL_VERSION_CODE=23007
ARG TILELANG_VERSION=0.1.15+snapshot.35f15411cf3af0fc06a1cb0097215b1372a40464
ARG TILE_KERNELS_VERSION=2.0.0
ARG SPARKNET_VERSION=0.5.0

USER root

# Install verified v2 high-concurrency SM121 lossless Python overlays
COPY overlay_v3/quant_config.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/quant_config.py
COPY overlay_v3/attention.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/attention.py
COPY overlay_v3/moe.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/moe.py
COPY overlay_v3/mhc.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/mhc.py
COPY overlay_v3/gemm.py /opt/spark-ernie55/vllm/vllm/models/deepseek_v4_1/tilelang/gemm.py
COPY overlay_v3/deepseek_tilelang_moe.py /opt/spark-ernie55/vllm/vllm/models/deepseek_v4_1/tilelang/moe.py
COPY overlay_v3/tilelang_moe.py /opt/spark-ernie55/vllm/vllm/model_executor/layers/fused_moe/tilelang.py
COPY overlay_v3/adaptive_verification.py /opt/spark-ernie55/vllm/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py
COPY overlay_v3/compressor.py /opt/spark-ernie55/vllm/vllm/models/deepseek_v4/compressor.py
COPY overlay_v3/block_table.py /opt/spark-ernie55/vllm/vllm/v1/worker/gpu/block_table.py

# Optimal verified v2 SM121 high-concurrency runtime defaults (100% lossless, C1-C64)
ENV VLLM_DS41_L2_PREFETCH_WO_BANDS=17-256=0 \
    VLLM_DS41_L2_PREFETCH_FFN_BANDS=17-256=0 \
    VLLM_DS41_L2_PREFETCH_NEXT_BANDS=17-256=0 \
    SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=2097152 \
    SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=262144 \
    SPARK_ERNIE_INVARIANT_PREFILL_DENSE=0 \
    SPARK_ERNIE_TL_MAX_ROWS=64 \
    SPARK_ERNIE_BATCH_INVARIANT_VERIFY=1 \
    SPARK_ERNIE_INVARIANT_PREFILL_MISC=1 \
    SPARK_ERNIE_MOE_SMALL_DEC_STAGES=2 \
    SPARK_ERNIE_MOE_SMALL_DEC_DOWN_STAGES=2 \
    SPARK_ERNIE_MOE_DEC_STAGES=4 \
    SPARK_ERNIE_MOE_DEC_DOWN_STAGES=3 \
    SPARK_ERNIE_MHC_UNIFIED_ALL_M=1 \
    SPARK_ERNIE_MHC_UNIFIED_MIN_M=17 \
    SPARK_ERNIE_MHC_FN_SCRATCH=0 \
    SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.25 \
    SPARK_AV_TAU_C1=0.15 \
    SPARK_AV_TAU_C2_4=0.11 \
    SPARK_AV_TAU_C5_8=0.17 \
    SPARK_AV_RC_MULT_C5_8=1.45 \
    SPARK_AV_TAU_C9_16=0.22 \
    SPARK_AV_RC_MULT_C9_16=1.45 \
    SPARK_AV_TAU_C17_PLUS=0.15 \
    SPARK_AV_RC_MULT_C17_PLUS=1.0

# Verify runtime imports, native helpers, AOT libraries, and syntax of all 10 v2 overlays
RUN set -eu; \
    python3 -m py_compile \
      /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/quant_config.py \
      /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/attention.py \
      /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/moe.py \
      /opt/spark-ernie55/vllm/vllm/models/ernie5_5/mhc.py \
      /opt/spark-ernie55/vllm/vllm/models/deepseek_v4_1/tilelang/gemm.py \
      /opt/spark-ernie55/vllm/vllm/models/deepseek_v4_1/tilelang/moe.py \
      /opt/spark-ernie55/vllm/vllm/model_executor/layers/fused_moe/tilelang.py \
      /opt/spark-ernie55/vllm/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py \
      /opt/spark-ernie55/vllm/vllm/models/deepseek_v4/compressor.py \
      /opt/spark-ernie55/vllm/vllm/v1/worker/gpu/block_table.py; \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    NCCL_VERSION_CODE=${NCCL_VERSION_CODE} \
    TILELANG_VERSION=${TILELANG_VERSION} \
    TILE_KERNELS_VERSION=${TILE_KERNELS_VERSION} \
    SPARKNET_VERSION=${SPARKNET_VERSION} \
    python3 /opt/spark-ernie55/build_helpers.py verify

LABEL org.opencontainers.image.title="vLLM ERNIE 5.5 Spark SM121 v2" \
      org.opencontainers.image.description="ERNIE-5.5-Flash-Preview (280B/14B MoE, 1M ctx, DSpark k=7) high-concurrency (>=90% roofline C8-C32 + C64) lossless SM121 stack for 2x & 4x NVIDIA DGX Spark" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images" \
      local.ernie.speedclimb="gb10-sm121-cg256-fastroute-tp4-v3"
