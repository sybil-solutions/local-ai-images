# syntax=docker/dockerfile:1.7

# ghcr.io/sybil-solutions/vllm-dsv41-h200 (v4): DeepSeek-V4.1-Flash-1214 (official unmodified
# FP8/MXFP4 checkpoint, 524,288 ctx, 40L + 3L DSpark k=5, 384 MXFP4 experts) on 4x NVIDIA H200 NVL
# (SM90, 141 GB HBM3e, TP4+EP4, NVLink).
#
# Pins the official upstream vLLM nightly (commit 5443de9e975463966b139b7d0432f074b3f0cfc2,
# v0.35.0dev, CUDA 13.2.1, PyTorch 2.14, DeepGEMM, FlashMLA, Humming kernels) and installs opt-in
# SM90 Hopper runtime hooks + opt-in SSD/shared-mmap Engram offload at /opt/dsv41-h200/sitecustomize.py
# (every hook defaults to OFF unless explicitly enabled via VLLM_H200_* / DSV41_ENGRAM_DISK or
# `--engram-config '{"cpu_offload":true,"disk_offload":true}'`).

FROM docker.io/vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2@sha256:8a376df9b113c25d051026706c235a1f1ed68a25336945b176cb1b8bf1e039fc

COPY sitecustomize.py /opt/dsv41-h200/sitecustomize.py

RUN mkdir -p /root/.cache/deep_gemm && \
    PYTHONPATH=/opt/dsv41-h200 python3 -c "import py_compile, sitecustomize, torch, vllm; assert sitecustomize.__file__ == '/opt/dsv41-h200/sitecustomize.py', sitecustomize.__file__; py_compile.compile('/opt/dsv41-h200/sitecustomize.py', doraise=True); print('DSV41_H200_V4_CPU_OK', torch.__version__, vllm.__version__)"

ENV PYTHONPATH=/opt/dsv41-h200 \
    DG_JIT_CACHE_DIR=/root/.cache/deep_gemm \
    OMP_NUM_THREADS=1 \
    PYTHONHASHSEED=0 \
    VLLM_ENGINE_READY_TIMEOUT_S=3600

LABEL org.opencontainers.image.title="vllm-dsv41-h200" \
      org.opencontainers.image.description="DeepSeek-V4.1-Flash-1214 (512K ctx, TP4+EP4, DSpark k=5) on 4x NVIDIA H200 NVL (SM90): vLLM 0.35.0dev@5443de9e + opt-in SM90 Hopper DeepGEMM, FlashMLA SFD, TP4 sharded indexer, mHC, MoE permute, zero-spill RoPE & opt-in SSD/shared-mmap Engram offload hooks" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
