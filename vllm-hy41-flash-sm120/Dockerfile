# syntax=docker/dockerfile:1.7

# ghcr.io/sybil-solutions/vllm-hy41-flash-sm120 (v1): Tencent Hy4.1-Flash (220B total / 11.3B
# active text + 63.5B Engram N-gram RAM tables + 0.43B ViT + 0.85B DFly2.1 5-layer speculative
# drafter, 1,048,576 native context) on 2x NVIDIA RTX PRO 6000 Blackwell (SM120, linux/amd64, TP=2).
#
# Pins the official vLLM Hy4.1-Flash release image (vllm/vllm-openai:hy41-flash, PyTorch 2.14+cu130,
# FlashInfer 0.7.7, Humming SM120 W4A16/W8A16 kernels, native FlashInfer SM120 Sparse MLA) and adds
# two surgical SM120 / heterogeneous-GPU patches:
# 1. flashinfer_pcie_ipc_all_reduce.py: per-boot ephemeral autotune path keyed by EngineCore PPID,
#    preventing device_name digest mismatch across heterogeneous TP=2 pairs (e.g. RTX PRO 6000
#    Workstation + Max-Q Workstation Edition) so FlashInfer PCIe IPC All-Reduce runs at ~3.1 us P2P.
# 2. gate_linear.py: enables CuTeDSL LLFp32WGemm on SM120 (family 120), cutting FP32 MoE router
#    GEMM latency 4.3x with bit-accurate FP32 math.

FROM docker.io/vllm/vllm-openai:hy41-flash@sha256:fce36dbf0fefea2f97cc90c9f19ca2d9acd2687044d33a7ffea31b9ddc9f0044

COPY patches/flashinfer_pcie_ipc_all_reduce.py /usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py
COPY patches/gate_linear.py /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/router/gate_linear.py

RUN python3 -c "import py_compile; \
    p1 = '/usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py'; \
    p2 = '/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/router/gate_linear.py'; \
    py_compile.compile(p1, doraise=True); \
    py_compile.compile(p2, doraise=True); \
    assert 'os.getppid()' in open(p1).read(); \
    assert 'can_use_ll_fp32w' in open(p2).read(); \
    print('HY41_FLASH_SM120_V1_CPU_OK')"

ENTRYPOINT ["vllm", "serve"]

LABEL org.opencontainers.image.title="vLLM Hy4.1-Flash SM120" \
      org.opencontainers.image.description="Hy4.1-Flash (220B/11.3B MoE + 64B Engram in RAM + DFly2.1 k=7 + 1M ctx + Vision) for 2x NVIDIA RTX PRO 6000 Blackwell (SM120)" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
