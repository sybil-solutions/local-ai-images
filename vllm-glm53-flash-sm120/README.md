# vllm-glm53-flash-sm120

Attested SM120 (`linux/amd64`, CUDA 13.4.1, B12X, PyTorch 2.14, vLLM + FlashInfer + CSF loader) container for `nvidia/GLM-5.3-Flash-FP4-Local` (320B total / 18B active hybrid KDA + MLA-DSA MoE, 1M context, built-in MTP, native Vision) on 2x NVIDIA RTX PRO 6000 Blackwell (96 GB, TP=2/DCP=2).

- **v1**: Pinned base `ghcr.io/local-inference-lab/vllm@sha256:745feb916ee816f5409fd58386114be4f22fbede7f9c0e0a7b8c4fe8dac0fb29` (`release-10152026`) with `/opt/venv/bin/vllm` entrypoint.
