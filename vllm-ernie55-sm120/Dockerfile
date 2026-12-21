# syntax=docker/dockerfile:1.7

# ghcr.io/sybil-solutions/vllm-ernie55-sm120 (v2): ERNIE-5.5-Flash-Preview (280B/14B MoE, 640K ctx,
# 37 HCA + 6 MLA-DSA + 4-stream mHC + 3-layer DSpark k=7) high-concurrency (>=90% roofline C8-C32)
# lossless SM120 image for 2x NVIDIA RTX PRO 6000 Blackwell (linux/amd64, TP=2 over PCIe Gen5 P2P).
#
# Layers cleanly on the pinned SLSA-attested v1 SM120 base image (which already carries rebuilt
# sm_120a vLLM native extensions, patched TileLang 0.1.15, TileKernels 2.0.0, FlashInfer, liburing,
# and the 5 base AOT sm_120a CUDA extensions), adding:
# - ernie55_fused_ar_v3_sm120.so: tiered 16/64/64-CTA single-fence P2P AllReduce + P2P Exchange
#   (256 KiB Tier 0 for DSpark draft ARs, replaces NCCL send/recv inside VHA CUDA graphs)
# - noclamp MXFP8 decode (eliminates T.min clamping storm on non-multiple M=48/80/96/112)
# - 188-SM cold-weight retuned DECODE_FP8_CONFIGS + WIDE_DECODE (M=24..128) + HCA wo_a decode <= 128
# - VHA block-128 FP8 P2P exchange lowered to M >= 16 (halves PCIe VHA traffic at C8/C16)
# - SM120 Tensor-Core split-K4 BF16->FP32 (1024, 4096) split-feature routers & HCA gates
# - Sparse indexer non-captured eager warmup memory fix (enables --max-num-seqs 32 + 723K pure GDDR7 KV)
# - MoE DEC_STAGES=2 / DEC_DOWN_STAGES=2 + SM120-calibrated AdaptiveVerificationManager knobs

FROM ghcr.io/sybil-solutions/vllm-ernie55-sm120@sha256:230b4608d638190f8cb7180c1f3db8027825fd38585c66de96c6297e3be445e8

USER root

COPY build_helpers.py /opt/ernie55-sm120/build_helpers.py
COPY kernels/ernie55_fused_ar_v3_sm120.cu /opt/ernie55-sm120/kernels/ernie55_fused_ar_v3_sm120.cu

# AOT compile v3 tiered single-fence P2P AR + Exchange for sm_120a (zero GPU needed)
RUN set -eu; \
    mkdir -p /opt/ernie55-sm120/overlay_v10; \
    nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -lineinfo --shared -Xcompiler -fPIC \
        /opt/ernie55-sm120/kernels/ernie55_fused_ar_v3_sm120.cu \
        -o /opt/ernie55-sm120/overlay_v10/ernie55_fused_ar_v3_sm120.so

# Install verified v2 high-concurrency SM120 lossless Python overlays
COPY overlay/ernie55_p2p_comm.py /opt/ernie55-sm120/vllm/vllm/distributed/device_communicators/ernie55_p2p_comm.py
COPY overlay/attention.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/attention.py
COPY overlay/fast_router.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/fast_router.py
COPY overlay/gemm.py /opt/ernie55-sm120/vllm/vllm/models/deepseek_v4_1/tilelang/gemm.py
COPY overlay/linear.py /opt/ernie55-sm120/vllm/vllm/models/deepseek_v4_1/tilelang/linear.py
COPY overlay/sparse_attn_indexer.py /opt/ernie55-sm120/vllm/vllm/model_executor/layers/sparse_attn_indexer.py
COPY overlay/adaptive_verification.py /opt/ernie55-sm120/vllm/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py

# Optimal verified v2 SM120 runtime defaults (100% lossless, C1-C32 >= 90% roofline)
ENV ERNIE55_MOE_DEC_STAGES=2 \
    ERNIE55_MOE_DEC_DOWN_STAGES=2 \
    SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.16 \
    SPARK_AV_TAU_C5_8=0.15 \
    SPARK_AV_TAU_C9_16=0.18 \
    SPARK_AV_TAU_C17_32=0.18

# Verify runtime imports, native helpers, and all 6 AOT SM120a shared libraries
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    python3 /opt/ernie55-sm120/build_helpers.py verify

LABEL org.opencontainers.image.title="vLLM ERNIE 5.5 SM120 v2" \
      org.opencontainers.image.description="ERNIE-5.5-Flash-Preview (280B/14B MoE, 640K ctx, DSpark k=7) high-concurrency (>=90% roofline C8-C32) lossless SM120 stack for 2x RTX PRO 6000 Blackwell" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
