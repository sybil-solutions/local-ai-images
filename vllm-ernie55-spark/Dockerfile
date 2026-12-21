# syntax=docker/dockerfile:1.7

# ghcr.io/sybil-solutions/vllm-ernie55-spark: ERNIE-5.5-Flash-Preview (280B/14B MoE, 1M ctx,
# 37 HCA + 6 MLA-DSA + 4-stream mHC + 3-layer DSpark k=7) optimized lossless SM121 image for
# 2x & 4x NVIDIA DGX Spark (GB10, linux/arm64, dual-port 200GbE ConnectX-7 RoCEv2).
#
# Single-stage clean build on docker.io/vllm/vllm-openai (pinned by @sha256 arm64 digest)
# so every intermediate build directory is removed inside its RUN layer (minimal runner disk).
# No GPU needed to build (builds natively on ubuntu-24.04-arm with AOT sm_121a).

FROM docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf

ARG VLLM_UPSTREAM=https://github.com/local-inference-lab/vllm.git
ARG VLLM_BASE_REV=19f2c20ed4d64ae22bd009ceacadd85e2a81e354
ARG CUTLASS_UPSTREAM=https://github.com/NVIDIA/cutlass.git
ARG CUTLASS_REV=cb4247394dd82148787aed73e5dc7cef33cbf862
ARG NCCL_UPSTREAM=https://github.com/NVIDIA/nccl.git
ARG NCCL_REV=73cf112295c33aee2b895f329f592f2a9b4b0f97
ARG NCCL_VERSION_CODE=23007
ARG TILELANG_UPSTREAM=https://github.com/tile-ai/tilelang.git
ARG TILELANG_REV=2123e412ce2217b324c50c4ec967213906456ac5
ARG TILELANG_VERSION=0.1.15+snapshot.35f15411cf3af0fc06a1cb0097215b1372a40464
ARG TILE_KERNELS_UPSTREAM=https://github.com/deepseek-ai/TileKernels.git
ARG TILE_KERNELS_REV=66258df6175d2f630ffecb04c5ab66bff8a2ae6a
ARG TILE_KERNELS_VERSION=2.0.0
ARG SPARKNET_UPSTREAM=https://github.com/christopherowen/dgx-spark-networking.git
ARG SPARKNET_REV=1fd6a1fbd8dc4884057046d1ebd93d585c9e4bcf
ARG SPARKNET_VERSION=0.5.0
ARG VLLM_COMPILE_JOBS=4
ARG VLLM_NVCC_THREADS=1
ARG NCCL_COMPILE_JOBS=4
ARG TILELANG_COMPILE_JOBS=3

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    PYTHONPATH=/opt/spark-ernie55/vllm \
    VLLM_NATIVE_CACHE_DIR=/opt/spark-ernie55/native \
    SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce

ADD --checksum=sha256:8c224ec22cf74925e0117be79f65cf2617b309e7cadb6e39e0f103410f1fbad8 \
    https://github.com/lastingchild/spark-ernie55/archive/dafbe1a6518eda54c8789d0cb53a884a6fe7a403.tar.gz \
    /tmp/spark-ernie55.tgz

COPY build_helpers.py /opt/spark-ernie55/build_helpers.py

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake git liburing-dev liburing2 pkg-config \
    && rm -rf /var/lib/apt/lists/*

# 1. Upgrade CUDA toolchain to 13.5.37 SBSA (hash-verified debs)
RUN <<'EOF'
set -eux
mkdir -p /tmp/spark-src /tmp/cuda-debs
tar -xzf /tmp/spark-ernie55.tgz -C /tmp/spark-src --strip-components=1
cp /tmp/spark-src/requirements/cuda-13-5-sbsa.txt /tmp/cuda-13-5-sbsa.txt
rm -rf /tmp/spark-src
python3 - <<'PY'
import concurrent.futures
import hashlib
import pathlib
import urllib.request

BASE_URL = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/"
out_dir = pathlib.Path("/tmp/cuda-debs")
entries = []
for raw in pathlib.Path("/tmp/cuda-13-5-sbsa.txt").read_text().splitlines():
    line = raw.split("#", 1)[0].strip()
    if not line:
        continue
    _pkg, fname, size_s, hash_s = line.split()
    assert hash_s.startswith("sha256:")
    entries.append((fname, int(size_s), hash_s.split(":", 1)[1]))

def fetch(item):
    fname, expected_size, expected_sha = item
    dst = out_dir / fname
    url = BASE_URL + fname
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, dst)
            data = dst.read_bytes()
            if len(data) != expected_size:
                raise ValueError(f"{fname}: size {len(data)} != {expected_size}")
            got = hashlib.sha256(data).hexdigest()
            if got != expected_sha:
                raise ValueError(f"{fname}: sha256 {got} != {expected_sha}")
            return fname
        except Exception:
            if attempt == 3:
                raise

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    for done in pool.map(fetch, entries):
        print(f"verified {done}", flush=True)
PY
DEBIAN_FRONTEND=noninteractive dpkg -i /tmp/cuda-debs/*.deb
test -z "$(dpkg --audit)"
rm -rf /tmp/cuda-debs /tmp/cuda-13-5-sbsa.txt
cat <<'WIRE' > /usr/local/sbin/spark-wire-cuda-13-5
#!/bin/sh
set -eux
ln -sfn /usr/local/cuda-13.5 /usr/local/cuda
ln -sfn /usr/local/cuda-13.5 /usr/local/cuda-13
ln -sfn /usr/local/cuda-13.5 /etc/alternatives/cuda
ln -sfn /usr/local/cuda-13.5 /etc/alternatives/cuda-13
sed -i "s|^TOP[[:space:]]*=.*|TOP = /usr/local/cuda-13.5|" /usr/local/cuda-13.5/bin/nvcc.profile
cu13_dir=/usr/local/lib/python3.12/dist-packages/nvidia/cu13
cuda_lib=/usr/local/cuda-13.5/targets/sbsa-linux/lib
rm -rf "${cu13_dir}/bin" "${cu13_dir}/nvvm"
ln -s /usr/local/cuda-13.5/bin "${cu13_dir}/bin"
ln -s /usr/local/cuda-13.5/nvvm "${cu13_dir}/nvvm"
for lib in libcublas.so.13 libcublasLt.so.13 libnvblas.so.13 libcudart.so.13 libcudart_static.a libcudadevrt.a libnvJitLink.so.13 libnvrtc.so.13 libnvrtc-builtins.so.13.5 libnvptxcompiler_static.a libcurand.so.10; do
  ln -sfn "${cuda_lib}/${lib}" "${cu13_dir}/lib/${lib}"
done
rm -f "${cu13_dir}/lib/libnvrtc-builtins.so.13.0" "${cu13_dir}/lib/libnvrtc-builtins.so.13.2"
ln -sfn /usr/local/cuda-13.5/nvvm/lib64/libnvvm.so.4.0.0 "${cu13_dir}/lib/libnvvm.so.4"
ldconfig
WIRE
chmod 0755 /usr/local/sbin/spark-wire-cuda-13-5
/usr/local/sbin/spark-wire-cuda-13-5
EOF

# 2. Populate vLLM source tree + rebuild stable CUDA extensions for SM121a
RUN set -eu; \
    mkdir -p /opt/spark-ernie55/vllm /workspace/cutlass; \
    git -C /opt/spark-ernie55/vllm init; \
    git -C /opt/spark-ernie55/vllm remote add origin "${VLLM_UPSTREAM}"; \
    git -C /opt/spark-ernie55/vllm fetch --depth 1 origin "${VLLM_BASE_REV}"; \
    git -C /opt/spark-ernie55/vllm checkout FETCH_HEAD; \
    rm -rf /opt/spark-ernie55/vllm/.git; \
    installed=$(python3 -c 'import pathlib, sys; sys.path = [p for p in sys.path if "/opt/spark-ernie55" not in p]; import vllm; print(pathlib.Path(vllm.__file__).parent)'); \
    cp -a --no-clobber "$installed"/. /opt/spark-ernie55/vllm/vllm/; \
    git -C /workspace/cutlass init; \
    git -C /workspace/cutlass remote add origin "${CUTLASS_UPSTREAM}"; \
    git -C /workspace/cutlass fetch --depth 1 origin "${CUTLASS_REV}"; \
    git -C /workspace/cutlass checkout FETCH_HEAD; \
    grep -q '#define CUTLASS_MAJOR 4' /workspace/cutlass/include/cutlass/version.h; \
    python_path=$(python3 -c 'import sys; print(":".join(p for p in sys.path if "/opt/spark-ernie55" not in p))'); \
    cp -a /opt/spark-ernie55/vllm/CMakeLists.txt /tmp/CMakeLists.orig; \
    sed -i -E 's#^([[:space:]]*)include\(cmake/external_projects/[a-z0-9_]+\.cmake\)#\1message(STATUS "spark-ernie55: external project skipped")#' \
      /opt/spark-ernie55/vllm/CMakeLists.txt; \
    if grep -n 'include(cmake/external_projects/' /opt/spark-ernie55/vllm/CMakeLists.txt; then exit 1; fi; \
    export TORCH_CUDA_ARCH_LIST=12.1a VLLM_CUTLASS_SRC_DIR=/workspace/cutlass; \
    attempt=1; \
    until cmake -S /opt/spark-ernie55/vllm -B /tmp/vllm-native -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DVLLM_TARGET_DEVICE=cuda \
      -DVLLM_PYTHON_EXECUTABLE=/usr/bin/python3 \
      "-DVLLM_PYTHON_PATH=$python_path" \
      -DFETCHCONTENT_BASE_DIR=/tmp/vllm-deps \
      -DCMAKE_JOB_POOL_COMPILE:STRING=compile \
      -DCMAKE_JOB_POOLS:STRING=compile=${VLLM_COMPILE_JOBS} \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DNVCC_THREADS=${VLLM_NVCC_THREADS}; do \
      if [ "$attempt" -ge 5 ]; then exit 1; fi; \
      echo "cmake configure attempt $attempt failed; retrying in 30s"; \
      attempt=$((attempt + 1)); sleep 30; \
    done; \
    cmake --build /tmp/vllm-native -j=${VLLM_COMPILE_JOBS} \
      --target _C_stable_libtorch _moe_C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native --component _C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native --component _moe_C_stable_libtorch; \
    cp -f /opt/vllm-native/vllm/_C_stable_libtorch.abi3.so /opt/spark-ernie55/vllm/vllm/_C_stable_libtorch.abi3.so; \
    cp -f /opt/vllm-native/vllm/_moe_C_stable_libtorch.abi3.so /opt/spark-ernie55/vllm/vllm/_moe_C_stable_libtorch.abi3.so; \
    mv /tmp/CMakeLists.orig /opt/spark-ernie55/vllm/CMakeLists.txt; \
    rm -rf /tmp/vllm-native /tmp/vllm-deps /opt/vllm-native /workspace/cutlass

# 3. Build & install patched SM121 NCCL 2.30.7
RUN set -eux; \
    mkdir -p /tmp/spark-src /workspace/nccl /opt/spark-ernie55/nccl; \
    tar -xzf /tmp/spark-ernie55.tgz -C /tmp/spark-src --strip-components=1; \
    git -C /workspace/nccl init; \
    git -C /workspace/nccl remote add origin "${NCCL_UPSTREAM}"; \
    git -C /workspace/nccl fetch --depth 1 origin "${NCCL_REV}"; \
    git -C /workspace/nccl checkout FETCH_HEAD; \
    for p in /tmp/spark-src/patches/nccl/*.patch; do git -C /workspace/nccl apply "$p"; done; \
    make -C /workspace/nccl -j${NCCL_COMPILE_JOBS} src.build \
      CUDA_HOME=/usr/local/cuda \
      NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"; \
    target=/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2; \
    test -f "$target"; \
    install -m 0755 /workspace/nccl/build/lib/libnccl.so.2 "$target"; \
    sha256sum "$target" | cut -d" " -f1 > /opt/spark-ernie55/nccl/libnccl.so.2.sha256; \
    rm -rf /workspace/nccl /tmp/spark-src

# 4. Build & install patched TileLang 0.1.15 + TileKernels 2.0.0 + sparknet 0.5.0 + CuTe DSL + FlashInfer + base overlay
RUN set -eux; \
    mkdir -p /tmp/spark-src /workspace/tilelang /workspace/tile_kernels /workspace/sparknet /opt/wheels; \
    tar -xzf /tmp/spark-ernie55.tgz -C /tmp/spark-src --strip-components=1; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall --require-hashes \
      -r /tmp/spark-src/requirements/cutlass-dsl-aarch64.txt; \
    /usr/local/sbin/spark-wire-cuda-13-5; \
    git -C /workspace/tilelang init; \
    git -C /workspace/tilelang remote add origin "${TILELANG_UPSTREAM}"; \
    git -C /workspace/tilelang fetch --depth 1 origin "${TILELANG_REV}"; \
    git -C /workspace/tilelang checkout FETCH_HEAD; \
    git -C /workspace/tilelang submodule update --init --recursive --depth 1 \
      || git -C /workspace/tilelang submodule update --init --recursive; \
    for p in /tmp/spark-src/patches/tilelang/*.patch; do git -C /workspace/tilelang apply "$p"; done; \
    git -C /workspace/tile_kernels init; \
    git -C /workspace/tile_kernels remote add origin "${TILE_KERNELS_UPSTREAM}"; \
    git -C /workspace/tile_kernels fetch --depth 1 origin "${TILE_KERNELS_REV}"; \
    git -C /workspace/tile_kernels checkout FETCH_HEAD; \
    for p in /tmp/spark-src/patches/tile_kernels/*.patch; do git -C /workspace/tile_kernels apply "$p"; done; \
    z3=$(python3 -c 'import importlib.metadata as m; print(m.version("z3-solver"))'); \
    printf 'z3-solver==%s\n' "$z3" > /tmp/tilelang-build-constraints.txt; \
    export PIP_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    export PIP_BUILD_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    CMAKE_BUILD_PARALLEL_LEVEL=${TILELANG_COMPILE_JOBS} \
    CMAKE_ARGS="-DUSE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" \
    NO_VERSION_LABEL=1 \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/wheels /workspace/tilelang; \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TILE_KERNELS=${TILE_KERNELS_VERSION} \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/wheels /workspace/tile_kernels; \
    unset PIP_CONSTRAINT PIP_BUILD_CONSTRAINT; \
    git -C /workspace/sparknet init; \
    git -C /workspace/sparknet remote add origin "${SPARKNET_UPSTREAM}"; \
    git -C /workspace/sparknet fetch --depth 1 origin "${SPARKNET_REV}"; \
    git -C /workspace/sparknet checkout FETCH_HEAD; \
    for p in /tmp/spark-src/patches/sparknet/*.patch; do git -C /workspace/sparknet apply "$p"; done; \
    python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/wheels /workspace/sparknet; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /opt/wheels/tilelang-*.whl /opt/wheels/tile_kernels-*.whl /opt/wheels/dgx_spark_networking-*.whl; \
    fi_dir=/usr/local/lib/python3.12/dist-packages/flashinfer; \
    for p in /tmp/spark-src/patches/flashinfer/*.patch; do (cd "$fi_dir" && git apply "$p"); done; \
    mkdir -p /tmp/fi-build /opt/spark-ernie55/flashinfer; \
    CUDA_VISIBLE_DEVICES="" \
    FLASHINFER_WORKSPACE_BASE=/tmp/fi-build \
    FLASHINFER_CUDA_ARCH_LIST="12.1a" \
    TORCH_CUDA_ARCH_LIST="12.1a" \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    python3 /opt/spark-ernie55/build_helpers.py build_flashinfer; \
    so_path=/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so; \
    chmod 0755 "$so_path"; \
    sha256sum "$so_path" | cut -d" " -f1 > /opt/spark-ernie55/flashinfer/sparse_mla_sm120.so.sha256; \
    cp -a /tmp/spark-src/overlay/vllm/. /opt/spark-ernie55/vllm/vllm/; \
    cp -a /tmp/spark-src/overlay/requirements/cuda.txt /opt/spark-ernie55/vllm/requirements/cuda.txt; \
    while read -r rel; do \
      [ -n "$rel" ] || continue; \
      rm -f "/opt/spark-ernie55/vllm/vllm/$rel"; \
    done < /tmp/spark-src/overlay/deleted.txt; \
    rm -rf /workspace/tilelang /workspace/tile_kernels /workspace/sparknet /opt/wheels /tmp/fi-build /tmp/spark-src /tmp/spark-ernie55.tgz /tmp/tilelang-build-constraints.txt

# 5. Compile AOT sm_121a 512-expert top-10 PDL routing kernel + install verified GB10 TP=2 & TP=4 overlays
COPY kernels/ernie55_fast_routing_sm120.cu /opt/spark-ernie55/kernels/ernie55_fast_routing_sm120.cu
RUN nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a -lineinfo --shared -Xcompiler -fPIC \
    /opt/spark-ernie55/kernels/ernie55_fast_routing_sm120.cu \
    -o /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/ernie55_fast_routing_sm120.so

COPY overlay_opt/attention.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/attention.py
COPY overlay_opt/moe.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/moe.py
COPY overlay_opt/mhc.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/mhc.py
COPY overlay_opt/fast_routing.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/fast_routing.py
COPY overlay_opt/dsa_sm120.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/dsa_sm120.py
COPY overlay_opt/model.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/model.py
COPY overlay_opt/dspark.py /opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/dspark.py

# 6. Prebuild native helpers (io_uring direct_io + sparknet RoCE proxy) and verify runtime
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    NCCL_VERSION_CODE=${NCCL_VERSION_CODE} \
    TILELANG_VERSION=${TILELANG_VERSION} \
    TILE_KERNELS_VERSION=${TILE_KERNELS_VERSION} \
    SPARKNET_VERSION=${SPARKNET_VERSION} \
    python3 /opt/spark-ernie55/build_helpers.py verify

LABEL org.opencontainers.image.title="vLLM ERNIE 5.5 Spark SM121" \
      org.opencontainers.image.description="ERNIE-5.5-Flash-Preview (280B/14B MoE, 1M ctx, DSpark k=7) lossless SM121 stack for 2x & 4x NVIDIA DGX Spark" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images" \
      local.ernie.speedclimb="gb10-sm121-cg128-fastroute-tp2-tp4-v2"
