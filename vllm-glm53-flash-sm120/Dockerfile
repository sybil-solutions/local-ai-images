# syntax=docker/dockerfile:1.7

# ghcr.io/sybil-solutions/vllm-glm53-flash-sm120 (v2): NVIDIA GLM-5.3-Flash-FP4-Local
# (320B total / 18B active hybrid MoE, QAD NVFP4 + MXFP8 + CSF scales, 1M ctx, built-in MTP,
# native Vision) on 2x NVIDIA RTX PRO 6000 Blackwell (SM120, linux/amd64, TP=2/DCP=1, B12X).
#
# Pins the NVIDIA-validated Local Inference Lab vLLM SM120 CUDA 13.4.1 container
# (ghcr.io/local-inference-lab/vllm:release-10152026) and adds opt-in SM120 runtime hooks
# in sitecustomize.py (every hook defaults to off unless explicitly enabled via env var).

FROM ghcr.io/local-inference-lab/vllm@sha256:745feb916ee816f5409fd58386114be4f22fbede7f9c0e0a7b8c4fe8dac0fb29

COPY sitecustomize.py /opt/venv/lib/python3.12/site-packages/sitecustomize.py

ENTRYPOINT ["/opt/venv/bin/vllm"]

LABEL org.opencontainers.image.title="vLLM GLM-5.3-Flash SM120" \
      org.opencontainers.image.description="GLM-5.3-Flash-FP4-Local (320B/18B MoE, 1M ctx, B12X, MTP, Vision) for 2x RTX PRO 6000 Blackwell (SM120)" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
