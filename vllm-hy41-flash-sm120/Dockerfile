# syntax=docker/dockerfile:1.7

# ghcr.io/sybil-solutions/vllm-hy41-flash-sm120 (v2): Tencent Hy4.1-Flash (220B total / 11.3B
# active text + 63.5B Engram N-gram RAM tables + 0.43B ViT + 0.85B DFly2.1 5-layer speculative
# drafter, 1,048,576 native context) on 2x NVIDIA RTX PRO 6000 Blackwell (SM120, linux/amd64, TP=2).
#
# Pins the official vLLM Hy4.1-Flash release image (vllm/vllm-openai:hy41-flash, PyTorch 2.14+cu130,
# FlashInfer 0.7.7, Humming SM120 W4A16/W8A16 kernels, native FlashInfer SM120 Sparse MLA) and adds
# the full verified Wave 1-3 SM120 optimization stack:
# 1. hy41_p2p_sm120.so (AOT sm_120a) + hy41_p2p.py / cuda_communicator.py / fused_allreduce_rms_norm.py:
#    TP=2 PCIe P2P IPC collectives with zero NCCL in decode:
#      - hy41_fused_ar_rmsnorm (1-kernel AR + RMSNorm, H=3072, M<=512, 84 calls/step)
#      - hy41_fast_ar (5-tier 1/16/64/128/128-CTA BF16 AR up to 8 MiB, register-cached Engram AR)
#      - hy41_fast_allgather (dtype-agnostic 64/128-CTA P2P AllGather up to 32 MiB/rank, direct
#        contiguous last-dim output replacing target lm_head ncclDevKernel_AllGather_RING)
#      - hy41_fused_add_p2p_argmax (2-stage vectorized uint4 BF16 base+delta + multi-CTA local
#        argmax + 1-CTA P2P global argmax with exact lowest-index tie-breaking)
# 2. SM120 Sparse & SWA MLA valid_counts (swa.py, sm120.py, flashinfer_mla_sparse_sm120.py):
#    Left-aligned _window_indices_kernel + return_valid_counts=True passed into FlashInfer SM120
#    sparse MLA decode across all 47 attention layers (4-5x attention speedup at short/medium ctx).
# 3. IndexPool per-step metadata & schedule cache (indexpool_prepare.py, compressed_indexer.py):
#    Caches _group_prefix, _query_metadata, and paged MQA metadata across all 12 Sparse MLA layers.
# 4. DFly2.1 SM120 fast-path (dfly.py, dfly_speculator.py):
#    Vocab-parallel greedy drafting (eliminating 8 full-vocab AllGathers/step), independent b12x
#    MXFP8 draft lm_head (leaving target BF16 lm_head untouched), and Humming FP8 W8A16 DFly layers.
# 5. LatentUpProjection single-AR (moe.py) & hybrid FP32 router (gate_linear.py):
#    Enables Humming FP8 W8A16 on routed_expert_up_proj with a single late TP AR, CuTeDSL LLFp32WGemm
#    for M<=16, and stacked BF16x2 Tensor Core router GEMM (2.33x faster, maxdiff 1.1e-5) for M>16.
# 6. Heterogeneous PCIe IPC AR fallback (flashinfer_pcie_ipc_all_reduce.py):
#    Per-boot ephemeral autotune path keyed by EngineCore PPID for mixed Workstation + Max-Q pairs.

FROM docker.io/vllm/vllm-openai:hy41-flash@sha256:fce36dbf0fefea2f97cc90c9f19ca2d9acd2687044d33a7ffea31b9ddc9f0044

# AOT-compile SM120a TP=2 PCIe P2P IPC collectives (CPU-only, zero GPU needed)
COPY kernels/hy41_p2p_sm120.cu /opt/hy41-sm120/kernels/hy41_p2p_sm120.cu
RUN set -eu; \
    nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -lineinfo --shared -Xcompiler -fPIC \
        /opt/hy41-sm120/kernels/hy41_p2p_sm120.cu \
        -o /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/hy41_p2p_sm120.so

# Install verified v2 SM120 Python overlays
COPY patches/hy41_p2p.py /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/hy41_p2p.py
COPY patches/cuda_communicator.py /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py
COPY patches/flashinfer_pcie_ipc_all_reduce.py /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py
COPY patches/fused_allreduce_rms_norm.py /usr/local/lib/python3.12/dist-packages/vllm/models/common/ops/fused_allreduce_rms_norm.py
COPY patches/attention.py /usr/local/lib/python3.12/dist-packages/vllm/models/hy_v4_flash/nvidia/attention.py
COPY patches/moe.py /usr/local/lib/python3.12/dist-packages/vllm/models/hy_v4_flash/nvidia/moe.py
COPY patches/swa.py /usr/local/lib/python3.12/dist-packages/vllm/models/hy_v4_flash/nvidia/swa.py
COPY patches/sm120.py /usr/local/lib/python3.12/dist-packages/vllm/models/hy_v4_flash/nvidia/sm120.py
COPY patches/flashinfer_mla_sparse_sm120.py /usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py
COPY patches/indexpool_prepare.py /usr/local/lib/python3.12/dist-packages/vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py
COPY patches/compressed_indexer.py /usr/local/lib/python3.12/dist-packages/vllm/models/hy_v4_flash/nvidia/compressed_indexer.py
COPY patches/dfly.py /usr/local/lib/python3.12/dist-packages/vllm/models/hy_v4/nvidia/dfly.py
COPY patches/dfly_speculator.py /usr/local/lib/python3.12/dist-packages/vllm/models/hy_v4/common/dfly_speculator.py
COPY patches/gate_linear.py /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/router/gate_linear.py

# Verified v2 SM120 runtime defaults (lossless target backbone + full P2P + DFly fast-path)
ENV VLLM_HY41_P2P_ENABLE=1 \
    VLLM_HY41_P2P_NORM=1 \
    VLLM_HY41_P2P_AR=1 \
    VLLM_HY41_P2P_AG=1 \
    VLLM_HY41_P2P_ARGMAX=1 \
    VLLM_HY41_DFLY_VOCAB_PARALLEL_ARGMAX=1 \
    VLLM_HY41_DFLY_MXFP8_LM_HEAD=1 \
    VLLM_HY41_DFLY_FP8_LAYERS=1

# CPU-only build-time verification: SASS arch, C symbols, and syntax check of all 14 patched modules
RUN set -eu; \
    SO=/usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/hy41_p2p_sm120.so; \
    cuobjdump --list-elf "$SO" | grep -q 'sm_120a'; \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64/stubs:${LD_LIBRARY_PATH:-}" python3 -c "import ctypes, py_compile; \
    lib = ctypes.CDLL('$SO'); \
    [getattr(lib, s) for s in ( \
        'hy41_p2p_create', 'hy41_p2p_attach', 'hy41_fused_ar_rmsnorm', \
        'hy41_fast_ar', 'hy41_fast_allgather', 'hy41_fast_argmax', \
        'hy41_fused_add_p2p_argmax', 'hy41_p2p_err_count', 'hy41_p2p_destroy')]; \
    base = '/usr/local/lib/python3.12/dist-packages/vllm'; \
    files = [ \
        'distributed/device_communicators/hy41_p2p.py', \
        'distributed/device_communicators/cuda_communicator.py', \
        'distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py', \
        'models/common/ops/fused_allreduce_rms_norm.py', \
        'models/hy_v4_flash/nvidia/attention.py', \
        'models/hy_v4_flash/nvidia/moe.py', \
        'models/hy_v4_flash/nvidia/swa.py', \
        'models/hy_v4_flash/nvidia/sm120.py', \
        'v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py', \
        'models/hy_v4_flash/nvidia/indexpool_prepare.py', \
        'models/hy_v4_flash/nvidia/compressed_indexer.py', \
        'models/hy_v4/nvidia/dfly.py', \
        'models/hy_v4/common/dfly_speculator.py', \
        'model_executor/layers/fused_moe/router/gate_linear.py', \
    ]; \
    [py_compile.compile(f'{base}/{f}', doraise=True) for f in files]; \
    assert 'os.getppid()' in open(f'{base}/{files[2]}').read(); \
    assert 'can_use_ll_fp32w' in open(f'{base}/{files[13]}').read(); \
    print('HY41_FLASH_SM120_V2_CPU_OK')"

ENTRYPOINT ["vllm", "serve"]

LABEL org.opencontainers.image.title="vLLM Hy4.1-Flash SM120 v2" \
      org.opencontainers.image.description="Hy4.1-Flash (220B/11.3B MoE + 64B Engram in RAM + DFly2.1 k=7 + 1M ctx + Vision) SM120 P2P + SparseMLA + DFly v2 stack for 2x NVIDIA RTX PRO 6000 Blackwell" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
