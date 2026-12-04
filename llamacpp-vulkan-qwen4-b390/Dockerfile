# ghcr.io/sybil-solutions/llamacpp-vulkan-qwen4-b390: Qwen4-35B-A3B (UD-Q4_K_XL, vision,
# 512K context, Engram on NVMe disk, built-in 1-layer hybrid MTP) on Intel Arc B390 (Xe3)
# via native Mesa ANV Vulkan.
#
# Serving code: upstream ggml-org/llama.cpp at 7a7142b20f012d06e9a351e3ab0bc9b6553b9475
# plus patches/qwen4-vulkan-b390.patch:
#   - mul_mat_vecq.comp: DATA_A_Q8_0 K_PER_ITER=16 zero-spill swapped loop (~109 GB/s on B390)
#   - qwen4exp.cpp: eh_proj 2D reshape, bit-exact HC 1/4 scale fold, merged qkv/shexp/index_kq
#     projections, compact Q3_K draft-only MTP LM head (96K vocab) with padded logit download
#   - common/speculative.cpp: fused MTP_SYNC + MTP_DRAFT single-batch pass (QWEN4_MTP_FUSE_SYNC=1)
#   - ggml-vulkan.cpp / rms_norm.comp: HC_POST_GATE3, RMS_NORM_SCALE, strided SIGMOID_MUL,
#     compute-only pipeline barriers, Intel large-WG small-M Q8_0 dispatch
#
# Base: archlinux by digest (ships Mesa 26.3+ ANV vulkan-intel with Intel Arc B390 / Panther Lake Xe3 support).
# Build: .github/workflows/release-image.yml (BuildKit provenance, SBOM, GitHub build attestation on the digest).
FROM archlinux@sha256:d4594bb2300cba11f41c2f27923eb56f63d9988909c402f9c95517d1e362c899 AS builder

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN pacman -Syu --noconfirm --needed \
        base-devel cmake ninja git patch curl \
        vulkan-headers spirv-headers vulkan-icd-loader shaderc \
    && pacman -Scc --noconfirm

ARG LLAMA_COMMIT=7a7142b20f012d06e9a351e3ab0bc9b6553b9475
ADD --checksum=sha256:747471d795cc8c402bd66cf7b5978d3834c8517084701d7faa7e6a2e41b987fc https://github.com/ggml-org/llama.cpp/archive/${LLAMA_COMMIT}.tar.gz /tmp/llama.tar.gz

COPY patches/qwen4-vulkan-b390.patch /tmp/qwen4-vulkan-b390.patch

RUN mkdir -p /src \
    && tar -xzf /tmp/llama.tar.gz -C /src --strip-components=1 \
    && rm /tmp/llama.tar.gz \
    && cd /src \
    && patch -p1 --forward < /tmp/qwen4-vulkan-b390.patch \
    && echo "${LLAMA_COMMIT}+qwen4-vulkan-b390.patch $(sha256sum /tmp/qwen4-vulkan-b390.patch | cut -c1-64)" > /src/COMMIT \
    && cmake -S /src -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_VULKAN=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON \
        -DGGML_FMA=ON \
        -DGGML_F16C=ON \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
    && cmake --build /build --target llama-server llama-cli -j 4 \
    && mkdir -p /opt/llama \
    && cp -a /build/bin/llama-server /build/bin/llama-cli /build/bin/lib*.so* /opt/llama/ \
    && cp /src/COMMIT /opt/llama/COMMIT

FROM archlinux@sha256:d4594bb2300cba11f41c2f27923eb56f63d9988909c402f9c95517d1e362c899

LABEL org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
LABEL ai.omarchy.engine="llama.cpp"
LABEL ai.omarchy.engine.version="7a7142b2-vulkan-qwen4-b390"
LABEL ai.omarchy.quant="UD-Q4_K_XL"
LABEL ai.omarchy.hardware="intel-arc-b390-64gb"
LABEL ai.omarchy.model.repo="unsloth/Qwen4-35B-A3B-GGUF"
LABEL ai.omarchy.model.revision="85a51187d937d87d799be9a10fa30732ee31432c"
LABEL ai.omarchy.llamacpp.commit="7a7142b20f012d06e9a351e3ab0bc9b6553b9475"

RUN pacman -Syu --noconfirm --needed \
        vulkan-intel vulkan-icd-loader gcc-libs curl ca-certificates python \
    && pacman -Scc --noconfirm \
    && mkdir -p /opt/llama /tmp/mesa-shader-cache \
    && chmod 1777 /tmp/mesa-shader-cache

COPY --from=builder /opt/llama /opt/llama
COPY entrypoint.sh /opt/llama/entrypoint.sh
RUN chmod 0755 /opt/llama/entrypoint.sh

ENV LD_LIBRARY_PATH=/opt/llama
ENV PATH=/opt/llama:$PATH
ENV MESA_SHADER_CACHE_DIR=/tmp/mesa-shader-cache
ENV MESA_SHADER_CACHE_MAX_SIZE=4G
EXPOSE 8080

ENTRYPOINT ["/opt/llama/entrypoint.sh"]
