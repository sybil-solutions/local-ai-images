# syntax=docker/dockerfile:1.7
# ghcr.io/sybil-solutions/spark-ds41f-spark:
#   DeepSeek-V4.1-Flash-1214 (official unmodified checkpoint 8108c1f4, 1M context, 32 active slots,
#   native TP4 vision, 100% lossless KL = 0.0000 nats) served by vLLM 0.35 + TileLang v0.1.16 +
#   spark_ds41 (candidate-86-r1 + lossless runtime tuning patch) + sparknet 0.6.0 + patched NCCL 2.32.3
#   for 4x NVIDIA DGX Spark / GB10 (sm_121a, linux/arm64) over dual-200G ConnectX-7 RoCEv2.
#
# Apache-2.0 open-source stack (all pinned by digest / commit / SHA-256):
#   base        docker.io/vllm/vllm-openai (cu135-nightly ARM64: CUDA 13.5.37, Python 3.14, PyTorch 2.16)
#   upstream    christopherowen/spark-ds41f @ 0cae3b445aa02791275499efe1f830fed1adca06 (Apache-2.0)
#   vLLM        vllm-project/vllm @ f07ca06331e194be6b7ef56504f38a0f258535ee + 33 candidate-86 seam patches
#   NCCL        NVIDIA/nccl v2.32.3-1 @ 12df1a11afad322be5a204a2db890161cbf8131d + 4 SM121 patches
#   TileLang    tile-ai/tilelang v0.1.16 @ 640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1 + 14 SM120/SM121 patches
#   sparknet    christopherowen/dgx-spark-networking v0.6.0 @ b01f350d061a6434c2186df73fa568ab4a9e4aa0 + 2 patches
#   patch/      c86-tuned.patch: configurable C1 adaptive row-cost scale + unclamped/marginal dead_rows_tau,
#               async Sinkhorn row cap env, DSpark tail L2 weight prefetch, yield-gated TileLang
#               HybridCopyExtension (up to 31 drafts), and server-side runaway guard (upstream PR #1422)
#
# No GPU needed to build. Weights are NOT in the image; mount DeepSeek-V4.1-Flash-1214 at /models.
# Build: .github/workflows/release-image.yml with image=spark-ds41f-spark platform=linux/arm64

# ---------------------------------------------------------------------------
# Stage 1: Fetch and patch all pinned upstream sources
# ---------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3b2e7471d4c251342621a6bb03a58854cf66f5a596d04490a759485262d3b816 AS sources
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
USER root

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

ADD --checksum=sha256:dcd8dbc8be6250e27d8cea7a20593664811acecf4bddb8c1b790992a6e0bccca https://github.com/christopherowen/spark-ds41f/archive/0cae3b445aa02791275499efe1f830fed1adca06.tar.gz /tmp/spark-ds41f.tgz
ADD --checksum=sha256:843ec460db29620253f87821a9695b1b416890891138ee43bff0ef97eaf822e3 https://github.com/vllm-project/vllm/archive/f07ca06331e194be6b7ef56504f38a0f258535ee.tar.gz /tmp/vllm.tgz
ADD --checksum=sha256:34a6c0c3b1e5d870d0fe8611f76ca1ece072c591f7cf128d96936525a02b6d9e https://github.com/NVIDIA/nccl/archive/12df1a11afad322be5a204a2db890161cbf8131d.tar.gz /tmp/nccl.tgz
ADD --checksum=sha256:7cb96b4d9bd1946e17422b53d03e78515ce755e81d9bbc2cf6fc84c9beabcda0 https://github.com/christopherowen/dgx-spark-networking/archive/b01f350d061a6434c2186df73fa568ab4a9e4aa0.tar.gz /tmp/sparknet.tgz

COPY patch/c86-tuned.patch /tmp/c86-tuned.patch

RUN mkdir -p /src/spark-ds41f /src/vllm /src/nccl /src/sparknet /src/tilelang \
 && tar -xzf /tmp/spark-ds41f.tgz -C /src/spark-ds41f --strip-components=1 \
 && tar -xzf /tmp/vllm.tgz -C /src/vllm --strip-components=1 \
 && tar -xzf /tmp/nccl.tgz -C /src/nccl --strip-components=1 \
 && tar -xzf /tmp/sparknet.tgz -C /src/sparknet --strip-components=1 \
 && rm -f /tmp/spark-ds41f.tgz /tmp/vllm.tgz /tmp/nccl.tgz /tmp/sparknet.tgz

# TileLang requires its gitlink submodules (3rdparty/cutlass, 3rdparty/tvm, tvm-ffi, dlpack, libbacktrace).
# Fetch at the exact pinned commit with a fail-closed rev-parse check.
RUN git -C /src/tilelang init -q \
 && git -C /src/tilelang fetch --depth 1 https://github.com/tile-ai/tilelang.git 640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1 \
 && git -C /src/tilelang checkout -q FETCH_HEAD \
 && test "$(git -C /src/tilelang rev-parse HEAD)" = "640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1" \
 && git -C /src/tilelang submodule update --init --recursive --depth 1 --jobs 4

RUN apply_series() { \
      local repo="$1" series="$2"; \
      local sdir; sdir="$(dirname "$series")"; \
      while IFS= read -r line; do \
        line="${line%%#*}"; \
        line="$(printf '%s' "$line" | xargs)"; \
        [ -n "$line" ] || continue; \
        local p; p="$(realpath "$sdir/$line")"; \
        git -C "$repo" apply --check "$p"; \
        git -C "$repo" apply "$p"; \
      done < "$series"; \
    }; \
    C86=/src/spark-ds41f/experiments/2026-10-26-spark-ds41f-candidate/candidate-86; \
    apply_series /src/vllm     "$C86/vllm/series"; \
    apply_series /src/nccl     "$C86/nccl/series"; \
    apply_series /src/sparknet "$C86/sparknet/series"; \
    apply_series /src/tilelang "$C86/tilelang/series"; \
    git -C /src/spark-ds41f apply --check /tmp/c86-tuned.patch; \
    git -C /src/spark-ds41f apply /tmp/c86-tuned.patch; \
    rm -f /tmp/c86-tuned.patch

# ---------------------------------------------------------------------------
# Stage 2: Build SM121-patched NCCL 2.32.3
# ---------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3b2e7471d4c251342621a6bb03a58854cf66f5a596d04490a759485262d3b816 AS nccl-builder
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
USER root
ARG NCCL_COMPILE_JOBS=4
COPY --from=sources /src/nccl /workspace/nccl
RUN make -C /workspace/nccl -j"${NCCL_COMPILE_JOBS}" src.build \
      CUDA_HOME=/usr/local/cuda \
      NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121" \
 && mkdir -p /opt/nccl \
 && cp -L /workspace/nccl/build/lib/libnccl.so.2 /opt/nccl/libnccl.so.2 \
 && sha256sum /opt/nccl/libnccl.so.2 | cut -d" " -f1 > /opt/nccl/libnccl.so.2.sha256

# ---------------------------------------------------------------------------
# Stage 3: Build patched TileLang v0.1.16 wheel (CUDA stubs, no GPU needed)
# ---------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3b2e7471d4c251342621a6bb03a58854cf66f5a596d04490a759485262d3b816 AS tilelang-builder
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
USER root
ARG TILELANG_COMPILE_JOBS=4
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cmake git \
 && rm -rf /var/lib/apt/lists/*
COPY --from=sources /src/tilelang /workspace/tilelang
RUN z3=$(python3 -c 'import importlib.metadata as m; print(m.version("z3-solver"))') \
 && printf 'z3-solver==%s\n' "$z3" > /tmp/tilelang-build-constraints.txt \
 && export PIP_CONSTRAINT=/tmp/tilelang-build-constraints.txt \
 && export PIP_BUILD_CONSTRAINT=/tmp/tilelang-build-constraints.txt \
 && CMAKE_BUILD_PARALLEL_LEVEL="${TILELANG_COMPILE_JOBS}" \
    CMAKE_ARGS="-DUSE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" \
    NO_VERSION_LABEL=1 \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang /workspace/tilelang \
 && ls /opt/tilelang/tilelang-*.whl

# ---------------------------------------------------------------------------
# Stage 4: Build sparknet 0.6.0 and spark_ds41 0.1.0 wheels
# ---------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3b2e7471d4c251342621a6bb03a58854cf66f5a596d04490a759485262d3b816 AS wheels-builder
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
USER root
COPY --from=sources /src/sparknet /workspace/sparknet
COPY --from=sources /src/spark-ds41f/packages/spark_ds41 /workspace/spark_ds41
RUN python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/sparknet /workspace/sparknet \
 && ls /opt/sparknet/dgx_spark_networking-*.whl \
 && python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/spark_ds41 /workspace/spark_ds41 \
 && ls /opt/spark_ds41/spark_ds41-*.whl

# ---------------------------------------------------------------------------
# Stage 5: Final canonical runtime (vLLM + spark_ds41 + TileLang + sparknet)
# ---------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:3b2e7471d4c251342621a6bb03a58854cf66f5a596d04490a759485262d3b816
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
USER root

ENV VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    PYTHONPATH=/opt/spark-ds41f/candidate/vllm \
    VLLM_NATIVE_CACHE_DIR=/opt/spark-ds41f/native \
    TORCH_DISABLE_NATIVE_JIT=1 \
    SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce

LABEL org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.description="spark-ds41f (candidate-86-r1 tuned): lossless 1M-context DeepSeek-V4.1-Flash-1214 + vision on 4x DGX Spark (GB10, sm_121a, arm64)" \
      ai.omarchy.engine="vllm-spark-ds41f" \
      ai.omarchy.engine.version="candidate-86-r1-tuned" \
      ai.omarchy.hardware="dgx-spark" \
      ai.omarchy.cuda.archs="12.1a" \
      ai.omarchy.model.repo="deepseek-ai/DeepSeek-V4.1-Flash-1214" \
      ai.omarchy.model.revision="8108c1f477ea07125394e8be834696f6f9b13cfe" \
      spark_ds41f.upstream.repo="christopherowen/spark-ds41f" \
      spark_ds41f.upstream.commit="0cae3b445aa02791275499efe1f830fed1adca06" \
      spark_ds41f.vllm.commit="f07ca06331e194be6b7ef56504f38a0f258535ee" \
      spark_ds41f.nccl.commit="12df1a11afad322be5a204a2db890161cbf8131d" \
      spark_ds41f.tilelang.commit="640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1" \
      spark_ds41f.sparknet.commit="b01f350d061a6434c2186df73fa568ab4a9e4aa0" \
      spark_ds41f.tuned_patch.sha256="bdb6b98a1b33ead371c873abc6032b227fb035e91c5f970d2408e3a3a296bcd3"

COPY --from=sources /src/vllm /opt/spark-ds41f/candidate/vllm/
COPY --from=sources /src/spark-ds41f/packages/spark_ds41 /opt/spark-ds41f/candidate/spark_ds41/
COPY --from=sources /src/spark-ds41f/LICENSE /opt/spark-ds41f/LICENSE
COPY --from=nccl-builder /opt/nccl/ /opt/spark-ds41f/nccl/

RUN target=$(python3 -c 'import pathlib, nvidia.nccl; print(pathlib.Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")') \
 && test -f "$target" \
 && install -m 0755 /opt/spark-ds41f/nccl/libnccl.so.2 "$target" \
 && rm /opt/spark-ds41f/nccl/libnccl.so.2

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      liburing-dev liburing2 pkg-config \
 && rm -rf /var/lib/apt/lists/*

# Overlay the base image's precompiled vLLM native extensions into the patched candidate tree.
RUN installed=$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).parent)') \
 && cp -a --no-clobber "$installed"/. /opt/spark-ds41f/candidate/vllm/vllm/

RUN --mount=type=bind,from=wheels-builder,source=/opt/spark_ds41,target=/tmp/spark-ds41-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/spark-ds41-wheels/spark_ds41-*.whl

# Remove conflicting preinstalled b12x copies.
RUN python3 -c 'import glob, shutil, sysconfig; pure = sysconfig.get_paths()["purelib"]; [shutil.rmtree(e, ignore_errors=True) for p in ("b12x*", "flashinfer/experimental/b12x*") for e in glob.glob(f"{pure}/{p}")]'

# Install patched TileLang v0.1.16 snapshot wheel and drop conflicting tile_kernels.
RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/tilelang-wheels/tilelang-*.whl \
 && python3 -m pip uninstall --yes tile_kernels || true

# Install sparknet 0.6.0 wheel.
RUN --mount=type=bind,from=wheels-builder,source=/opt/sparknet,target=/tmp/sparknet-wheels \
    python3 -m pip install --no-cache-dir --no-deps \
      /tmp/sparknet-wheels/dgx_spark_networking-*.whl

COPY verify_build.py /opt/spark-ds41f/verify_build.py
COPY patch/c86-tuned.patch /opt/spark-ds41f/c86-tuned.patch
COPY entrypoint.sh /opt/spark-ds41f/entrypoint.sh

# Build-time verification: NCCL sha256 + version, io_uring native prebuilds, tuned spark_ds41 modules,
# TileLang RECORD checksums, and AOT sparknet RoCE C proxy.
RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    python3 /opt/spark-ds41f/verify_build.py /tmp/tilelang-wheels

RUN chmod 0755 /opt/spark-ds41f/entrypoint.sh /opt/spark-ds41f/verify_build.py \
 && /opt/spark-ds41f/entrypoint.sh help | grep -q "spark-ds41f-spark"

EXPOSE 8000
ENTRYPOINT ["/opt/spark-ds41f/entrypoint.sh"]
CMD ["help"]
