# ghcr.io/sybil-solutions/pico-dgx-ds4-spark:
#   DeepSeek-V4.1-Flash-1214 custom CUDA/C++20 + RoCEv2 engine (Picom-code/pico-dgx-ds4, MIT)
#   with climb1214 E01-E133 (Waves 52-62) multi-concurrency optimizations and dsfront OpenAI-compatible HTTP
#   server, built for 4x NVIDIA DGX Spark (GB10, sm_121a, linux/arm64).
#
# 100% MIT-licensed open-source stack:
#   upstream   Picom-code/pico-dgx-ds4 @ 922dddb1a35e521148022ee11264632da1f0ddc0 (MIT)
#   patch/     climb1214.patch (E01-E133 / Waves 52-62: up to 1024 slots / WIDE1024, SP4 sequence-parallel
#              decode from R>=192, online64_w8_pipe sparse attention with window-block prefetch,
#              4x sfb scale dedup in k_gemm_fp8/k_gemm16/wob3_exact, parallel-load + local-L2
#              sum8_bf16/sum4_f32, k_sample STACK:24608->24, tail-clamped HEAD_BN128, markov_kernel_v2,
#              YOCO CED_MIN_BATCH=512, FP8xFP8 DSpark LM head & accept GEMM, fused FP8 DSpark AR+hc_post,
#              lossless pause emit-ahead & cross-slice draft preservation, lock-free dsfront + /tokenize,
#              mass-weighted OEA-Cap, and full-129,280-vocab float64 KL capture/comparison harness)
#   frontend   dsfront (Rust OpenAI-compatible HTTP/SSE server, built --locked from Cargo.lock)
#   cfmlp      cfmlp_1214.bin (5.5 KB trained draft-confidence MLP for DeepSeek-V4.1-Flash-1214)
#
# Weights are NOT in the image; mount converted rank*.dsw shards, Engram shards, and tokenizer.json
# on each Spark node (see README.md).
#
# Build: .github/workflows/release-image.yml with image=pico-dgx-ds4-spark platform=linux/arm64

FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS cuda-build
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ARG MAX_JOBS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git libibverbs-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ADD --checksum=sha256:4f6cf4c0900158ca993fd0d8cd0b851708e8d688cef1a4843c8da2bf901a0432 \
    https://github.com/Picom-code/pico-dgx-ds4/archive/922dddb1a35e521148022ee11264632da1f0ddc0.tar.gz \
    /tmp/pico-dgx-ds4.tar.gz
COPY patch/climb1214.patch /tmp/climb1214.patch

RUN mkdir -p /src/pico-dgx-ds4 \
 && tar -xzf /tmp/pico-dgx-ds4.tar.gz -C /src/pico-dgx-ds4 --strip-components=1 \
 && rm -f /tmp/pico-dgx-ds4.tar.gz \
 && git -C /src/pico-dgx-ds4 apply --check /tmp/climb1214.patch \
 && git -C /src/pico-dgx-ds4 apply /tmp/climb1214.patch

RUN cmake -S /src/pico-dgx-ds4/ds41f-4xgx10-switchless/engine \
          -B /build \
          -G Ninja \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
          -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda-13.0/targets/sbsa-linux/lib/stubs" \
 && cmake --build /build -j "${MAX_JOBS}" \
          --target dsgb10_rank ring_test dsw_convert dsw_verify engram_pack engram_e2e \
 && mkdir -p /out/bin \
 && cp /build/server/dsgb10_rank \
       /build/comm/ring_test \
       /build/weights/dsw_convert \
       /build/weights/dsw_verify \
       /build/engram/engram_pack \
       /build/engram/engram_e2e \
       /out/bin/ \
 && chmod 0755 /out/bin/*

FROM docker.io/library/rust:1-slim-bookworm@sha256:e7e97f5b70b6b2ddad4aa07a235d2cf56863618ea254483aebf9e93fbac6f3bc AS rust-build
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
COPY --from=cuda-build /src/pico-dgx-ds4/ds41f-4xgx10-switchless/frontend /src/frontend
WORKDIR /src/frontend
RUN cargo build --release --locked \
 && install -m 0755 target/release/dsfront /out_dsfront

FROM nvidia/cuda:13.0.2-base-ubuntu24.04@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

LABEL org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
LABEL org.opencontainers.image.licenses="MIT"
LABEL org.opencontainers.image.description="pico-dgx-ds4 (climb1214): DeepSeek-V4.1-Flash-1214 4x DGX Spark (GB10, sm_121a, arm64) CUDA/RoCEv2 engine + dsfront OpenAI API"
LABEL ai.omarchy.engine="pico-dgx-ds4"
LABEL ai.omarchy.engine.version="climb1214-e133"
LABEL ai.omarchy.hardware="dgx-spark"
LABEL ai.omarchy.cuda.archs="12.1a"
LABEL ai.omarchy.model.repo="deepseek-ai/DeepSeek-V4.1-Flash-1214"
LABEL ai.omarchy.model.revision="8108c1f477ea07125394e8be834696f6f9b13cfe"
LABEL pico.upstream.repo="Picom-code/pico-dgx-ds4" \
      pico.upstream.commit="922dddb1a35e521148022ee11264632da1f0ddc0" \
      pico.patch.sha256="432ccc60d146dc63b2f06d227df292acde8d14f7f3f8a9f56733b70c50d93ce9" \
      pico.cfmlp.sha256="23ac86693f9c4ca26e3f0e801823bc0de8bdbaf91179543d14ff5dbcf7ef4d24"

RUN apt-get update && apt-get install -y --no-install-recommends \
      libibverbs1 ibverbs-providers rdma-core libgomp1 ca-certificates curl python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=cuda-build /out/bin/ /opt/pico/bin/
COPY --from=rust-build /out_dsfront /opt/pico/bin/dsfront
COPY --from=cuda-build /src/pico-dgx-ds4/LICENSE /opt/pico/LICENSE
COPY --from=cuda-build /src/pico-dgx-ds4/NOTICE /opt/pico/NOTICE
COPY --from=cuda-build /src/pico-dgx-ds4/ds41f-4xgx10-switchless/fleet/homelab.conf /opt/pico/fleet.example.conf
COPY --from=cuda-build /src/pico-dgx-ds4/ds41f-4xgx10-switchless/tools/ /opt/pico/tools/
COPY --from=cuda-build /src/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/tools/ /opt/pico/engine-tools/
COPY cfmlp_1214.bin /opt/pico/cfmlp_1214.bin
COPY patch/climb1214.patch /opt/pico/climb1214.patch
COPY entrypoint.sh /opt/pico/entrypoint.sh

RUN chmod 0755 /opt/pico/entrypoint.sh /opt/pico/bin/* \
 && ln -sf /opt/pico/bin/dsgb10_rank /usr/local/bin/dsgb10_rank \
 && ln -sf /opt/pico/bin/dsfront /usr/local/bin/dsfront \
 && ln -sf /opt/pico/bin/ring_test /usr/local/bin/ring_test \
 && ln -sf /opt/pico/bin/dsw_convert /usr/local/bin/dsw_convert \
 && ln -sf /opt/pico/bin/dsw_verify /usr/local/bin/dsw_verify \
 && ln -sf /opt/pico/bin/engram_pack /usr/local/bin/engram_pack \
 && ln -sf /opt/pico/bin/engram_e2e /usr/local/bin/engram_e2e \
 && (/opt/pico/bin/dsfront --help 2>&1 || true) | grep -q "dsfront serve" \
 && /opt/pico/entrypoint.sh help | grep -q "pico-dgx-ds4-spark" \
 && missing=$(ldd /opt/pico/bin/dsgb10_rank | awk '/=> not found/ && $1 != "libcuda.so.1" {print $1}') \
 && test -z "$missing"

ENV PATH="/opt/pico/bin:${PATH}" \
    DSGB10_CF_MLP="/opt/pico/cfmlp_1214.bin"

EXPOSE 18893
ENTRYPOINT ["/opt/pico/entrypoint.sh"]
CMD ["help"]
