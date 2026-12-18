# ghcr.io/sybil-solutions/tensorfold-deepseek-v4.1-flash-1214-spark:
#   Native Zig + CUDA TensorFold serving engine for DeepSeek-V4.1-Flash-1214 (EXL3 mul1 2.9bpw,
#   1M context, DSpark speculative decoding, vision + tool calls + grammar + session marks)
#   across TWO NVIDIA DGX Spark (GB10, sm_121, linux/arm64) over ConnectX-7 RoCE v2.
#
# 100% Apache-2.0 open-source stack (all inputs digest- and sha256-pinned):
#   base       nvcr.io/nvidia/pytorch:26.07-py3 by @sha256 digest (CUDA 13, nvcc, NCCL, cuBLAS, Triton)
#   engine     ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628 (Apache-2.0)
#   patches    MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks v1.4.3 @ 7a7a9e38f163c89a8962c2f7313921e3fe4302a6 (Apache-2.0)
#              + patches/0107-dsv41-oea-cap-64slots.patch (opt-in bit-deterministic convex OEA-Cap CUDA kernel
#                `dsv41_rg_oea_cap` + folded EXPERT_TOPP prune + 64 concurrent slots + 96/128 row buckets +
#                `longpf`/`batch` CUDA stream-capture isolation (905) fix + 64-slot batched prefill `PIECE_RUNS`/
#                `REPLAY_RUNS`/`TAIL_JOIN` + `pieces.zig` `vtable.tree` fix)
#   grammar    mlc-ai/xgrammar v0.2.8 @ 97787376faee5ed8466cfad57c99855e4ce2f6aa (Apache-2.0)
#   codecs     libjpeg-turbo 3.1.4.1 + libwebp 1.6.0 (native JPEG/WebP vision inputs)
#
# Weights and per-rank Engram/AOT assets are NOT in the image; mount them at runtime.
# Build: .github/workflows/release-image.yml with image=tensorfold-deepseek-v4.1-flash-1214-spark platform=linux/arm64
FROM nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ARG SM=121
ARG MAX_JOBS=4
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG ZIG_MIRRORS="https://zig.linus.dev/zig"
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa
ARG JPEG_TURBO_VERSION=3.1.4.1
ARG JPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG WEBP_VERSION=1.6.0
ARG WEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564

LABEL org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.description="DeepSeek-V4.1-Flash-1214 TensorFold (MiaAI-Lab v1.4.3 + ashhart/TensorFold + 0107 OEA-Cap 64-slot batched prefill): Zig/CUDA EXL3 mul1 TP2 over 2x DGX Spark (GB10, sm_121, arm64)"
LABEL ai.omarchy.engine="tensorfold"
LABEL ai.omarchy.engine.version="dsv41-v1.4.3-83b5b7f1-0107"
LABEL ai.omarchy.quant="exl3"
LABEL ai.omarchy.hardware="dgx-spark"
LABEL ai.omarchy.cuda.archs="12.1"
LABEL ai.omarchy.model.repo="Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
LABEL tf.upstream.repo="ashhart/TensorFold" \
      tf.upstream.commit="83b5b7f186570f74066f31454b43f499d54a8628" \
      tf.recipe.repo="MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks" \
      tf.recipe.commit="7a7a9e38f163c89a8962c2f7313921e3fe4302a6"

RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake make git libibverbs1 ibverbs-providers rdma-core ffmpeg \
    && pip install --no-cache-dir av \
    && rm -rf /var/lib/apt/lists/*

RUN ok=0; \
    for base in ${ZIG_MIRRORS} "https://ziglang.org/download/${ZIG_VERSION}"; do \
      url="${base%/}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"; echo "zig: trying ${url}"; \
      if curl --connect-timeout 20 --max-time 300 --retry 3 --retry-delay 5 --retry-max-time 600 -fsSL -o /tmp/zig.tar.xz "${url}" && \
         echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; then ok=1; break; fi; \
      rm -f /tmp/zig.tar.xz; \
    done; \
    [ "$ok" = 1 ] || { echo "zig ${ZIG_VERSION}: no source served the pinned sha256" >&2; exit 1; }; \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version

ADD --checksum=sha256:26e80b36efe9864615ebb4e20a930272fd03a088c39463e7db055a855c6fbf41 \
    https://github.com/ashhart/TensorFold/archive/83b5b7f186570f74066f31454b43f499d54a8628.tar.gz \
    /tmp/tensorfold.tgz
ADD --checksum=sha256:d86f1a12caedfce2aaf5b6afd951d432a83f1059fa2236bf3ccfe296c3194177 \
    https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/archive/7a7a9e38f163c89a8962c2f7313921e3fe4302a6.tar.gz \
    /tmp/recipe.tgz

COPY patches/0107-dsv41-oea-cap-64slots.patch /opt/tf-patches-local/0107-dsv41-oea-cap-64slots.patch

RUN mkdir -p /tensorfold /opt/dsv41/recipe /opt/tf-patches-upstream \
 && tar -xzf /tmp/tensorfold.tgz -C /tensorfold --strip-components=1 \
 && tar -xzf /tmp/recipe.tgz -C /opt/dsv41/recipe --strip-components=1 \
 && cp /opt/dsv41/recipe/zig/patches-upstream/*.patch /opt/tf-patches-upstream/ \
 && cp /opt/tf-patches-local/*.patch /opt/tf-patches-upstream/ \
 && rm -f /tmp/tensorfold.tgz /tmp/recipe.tgz \
 && cd /tensorfold && git init -q \
 && for p in /opt/tf-patches-upstream/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p"; done

RUN cd /tensorfold && \
    mkdir -p /opt/tensorfold/share /opt/tensorfold/lib /opt/tensorfold/share/doc/tensorfold && \
    /usr/local/cuda/bin/nvcc -fatbin -O3 -std=c++17 -gencode=arch=compute_${SM},code=sm_${SM} \
      -o /opt/tensorfold/share/tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu && \
    /opt/zig/zig build dsv41-serve \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
      -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin -Dsm=${SM} \
      -Doptimize=ReleaseFast --prefix /opt/tensorfold -j${MAX_JOBS} && \
    /opt/zig/zig build dsv41-assets dsv41-engram-pack \
      -Doptimize=ReleaseFast --prefix /opt/tensorfold -j${MAX_JOBS} && \
    test -x /opt/tensorfold/bin/tensorfold-dsv41 && \
    test -x /opt/tensorfold/bin/tf-dsv41 && \
    test -x /opt/tensorfold/bin/tf-dsv41-token-map && \
    test -x /opt/tensorfold/bin/tf-dsv41-assets && \
    test -x /opt/tensorfold/bin/tf-dsv41-engram-pack

RUN git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules \
      https://github.com/mlc-ai/xgrammar /deps/xgrammar && \
    test "$(git -C /deps/xgrammar rev-parse HEAD)" = "${XGRAMMAR_COMMIT}" && \
    cd /tensorfold && \
    /opt/zig/zig build grammar -Dxgrammar=/deps/xgrammar -Doptimize=ReleaseFast --prefix /grammar -j${MAX_JOBS} && \
    cp /grammar/native/lib/libtfgrammar.so /opt/tensorfold/lib/ && \
    for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES; do \
      if [ -e "/tensorfold/$f" ]; then cp -a "/tensorfold/$f" /opt/tensorfold/share/doc/tensorfold/; fi; done && \
    rm -rf /tensorfold /deps /grammar /root/.cache/zig

RUN mkdir -p /codecs && cd /codecs && \
    curl -fsSL -o jpeg.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${JPEG_TURBO_VERSION}/libjpeg-turbo-${JPEG_TURBO_VERSION}.tar.gz" && \
    echo "${JPEG_TURBO_SHA256}  jpeg.tar.gz" | sha256sum -c - && tar -xzf jpeg.tar.gz && \
    cmake -S "libjpeg-turbo-${JPEG_TURBO_VERSION}" -B jpeg-build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/codecs/jpeg-turbo -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF && \
    cmake --build jpeg-build -j${MAX_JOBS} --target install && \
    curl -fsSL -o webp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${WEBP_VERSION}.tar.gz" && \
    echo "${WEBP_SHA256}  webp.tar.gz" | sha256sum -c - && tar -xzf webp.tar.gz && \
    cmake -S "libwebp-${WEBP_VERSION}" -B webp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_INSTALL_PREFIX=/codecs/webp -DCMAKE_INSTALL_LIBDIR=lib -DWEBP_BUILD_ANIM_UTILS=OFF \
      -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
      -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF && \
    cmake --build webp-build -j${MAX_JOBS} --target install && \
    cp -P /codecs/jpeg-turbo/lib/libturbojpeg.so.0* /codecs/webp/lib/libwebpdecoder.so.3* /opt/tensorfold/lib/ && \
    rm -rf /codecs

ENV PATH=/opt/tensorfold/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/tensorfold/lib:${LD_LIBRARY_PATH}
EXPOSE 8888
WORKDIR /workspace
