# syntax=docker/dockerfile:1.7

# ghcr.io/sybil-solutions/vllm-ernie55-sm120: ERNIE-5.5-Flash-Preview (280B/14B MoE, 640K ctx,
# 37 HCA + 6 MLA-DSA + 4-stream mHC + 3-layer DSpark k=7) optimized lossless SM120 image for
# 2x NVIDIA RTX PRO 6000 Blackwell (linux/amd64, TP=2 over PCIe Gen5 P2P).
#
# Built on docker.io/vllm/vllm-openai:v0.32.0 (pinned by @sha256 amd64 digest), adapting
# lastingchild/spark-ernie55@dafbe1a6518eda54c8789d0cb53a884a6fe7a403 for x86_64 SM120a plus
# 5 AOT sm_120a CUDA extensions and lossless 188-SM TileLang/vLLM overlays.
# No GPU needed to build (every CUDA extension compiles AOT for sm_120a).

ARG VLLM_UPSTREAM=https://github.com/local-inference-lab/vllm.git
ARG VLLM_BASE_REV=19f2c20ed4d64ae22bd009ceacadd85e2a81e354
ARG CUTLASS_UPSTREAM=https://github.com/NVIDIA/cutlass.git
ARG CUTLASS_REV=cb4247394dd82148787aed73e5dc7cef33cbf862
ARG TILELANG_UPSTREAM=https://github.com/tile-ai/tilelang.git
ARG TILELANG_REV=2123e412ce2217b324c50c4ec967213906456ac5
ARG TILELANG_VERSION=0.1.15+snapshot.35f15411cf3af0fc06a1cb0097215b1372a40464
ARG TILE_KERNELS_UPSTREAM=https://github.com/deepseek-ai/TileKernels.git
ARG TILE_KERNELS_REV=66258df6175d2f630ffecb04c5ab66bff8a2ae6a
ARG TILE_KERNELS_VERSION=2.0.0

# -----------------------------------------------------------------------------
# Stage 1: Rebuild vLLM stable CUDA extensions for SM120a (RTX PRO 6000)
# -----------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9 AS vllm-native-builder

ARG VLLM_UPSTREAM
ARG VLLM_BASE_REV
ARG CUTLASS_UPSTREAM
ARG CUTLASS_REV
ARG VLLM_COMPILE_JOBS=2
ARG VLLM_NVCC_THREADS=1

USER root
ENV TORCH_CUDA_ARCH_LIST=12.0a \
    VLLM_CUTLASS_SRC_DIR=/workspace/cutlass

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake git ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN set -eu; \
    mkdir -p /workspace/vllm /workspace/cutlass; \
    git -C /workspace/vllm init; \
    git -C /workspace/vllm remote add origin "${VLLM_UPSTREAM}"; \
    git -C /workspace/vllm fetch --depth 1 origin "${VLLM_BASE_REV}"; \
    git -C /workspace/vllm checkout FETCH_HEAD; \
    git -C /workspace/cutlass init; \
    git -C /workspace/cutlass remote add origin "${CUTLASS_UPSTREAM}"; \
    git -C /workspace/cutlass fetch --depth 1 origin "${CUTLASS_REV}"; \
    git -C /workspace/cutlass checkout FETCH_HEAD; \
    grep -q '#define CUTLASS_MAJOR 4' /workspace/cutlass/include/cutlass/version.h; \
    python_path=$(python3 -c 'import sys; print(":".join(sys.path))'); \
    sed -i -E 's#^([[:space:]]*)include\(cmake/external_projects/[a-z0-9_]+\.cmake\)#\1message(STATUS "ernie55-sm120: external project skipped")#' \
      /workspace/vllm/CMakeLists.txt; \
    if grep -n 'include(cmake/external_projects/' /workspace/vllm/CMakeLists.txt; then exit 1; fi; \
    attempt=1; \
    until cmake -S /workspace/vllm -B /tmp/vllm-native -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DVLLM_TARGET_DEVICE=cuda \
      -DVLLM_PYTHON_EXECUTABLE=/usr/bin/python3 \
      "-DVLLM_PYTHON_PATH=$python_path" \
      -DFETCHCONTENT_BASE_DIR=/workspace/vllm/.deps \
      -DCMAKE_JOB_POOL_COMPILE:STRING=compile \
      -DCMAKE_JOB_POOLS:STRING=compile=${VLLM_COMPILE_JOBS} \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DNVCC_THREADS=${VLLM_NVCC_THREADS}; do \
      if [ "$attempt" -ge 5 ]; then exit 1; fi; \
      echo "cmake configure attempt $attempt failed; retrying in 20s"; \
      attempt=$((attempt + 1)); sleep 20; \
    done; \
    cmake --build /tmp/vllm-native -j=${VLLM_COMPILE_JOBS} \
      --target _C_stable_libtorch _moe_C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native --component _C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native --component _moe_C_stable_libtorch; \
    test -f /opt/vllm-native/vllm/_C_stable_libtorch.abi3.so; \
    test -f /opt/vllm-native/vllm/_moe_C_stable_libtorch.abi3.so; \
    rm -rf /tmp/vllm-native /workspace/vllm /workspace/cutlass

# -----------------------------------------------------------------------------
# Stage 2: Build patched TileLang 0.1.15 (SM120 MXFP8/MXFP4) + TileKernels 2.0.0
# -----------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9 AS tilelang-builder

ARG TILELANG_UPSTREAM
ARG TILELANG_REV
ARG TILE_KERNELS_UPSTREAM
ARG TILE_KERNELS_REV
ARG TILE_KERNELS_VERSION
ARG TILELANG_COMPILE_JOBS=2

USER root

ADD --checksum=sha256:8c224ec22cf74925e0117be79f65cf2617b309e7cadb6e39e0f103410f1fbad8 \
    https://github.com/lastingchild/spark-ernie55/archive/dafbe1a6518eda54c8789d0cb53a884a6fe7a403.tar.gz \
    /tmp/spark-ernie55.tgz

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake git ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /tmp/spark-src /workspace/tilelang /workspace/tile_kernels; \
    tar -xzf /tmp/spark-ernie55.tgz -C /tmp/spark-src --strip-components=1; \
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
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tilelang; \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TILE_KERNELS=${TILE_KERNELS_VERSION} \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tile_kernels; \
    ls /opt/tilelang/tilelang-*.whl /opt/tilelang/tile_kernels-*.whl; \
    rm -rf /workspace/tilelang /workspace/tile_kernels /tmp/spark-src /tmp/spark-ernie55.tgz /tmp/tilelang-build-constraints.txt

# -----------------------------------------------------------------------------
# Stage 3: Final x86_64 SM120 ERNIE 5.5 Runtime + AOT SM120 Kernels + Overlays
# -----------------------------------------------------------------------------
FROM docker.io/vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9 AS runtime

ARG VLLM_UPSTREAM
ARG VLLM_BASE_REV

USER root

ENV VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    PYTHONPATH=/opt/ernie55-sm120/vllm \
    VLLM_NATIVE_CACHE_DIR=/opt/ernie55-sm120/native

ADD --checksum=sha256:8c224ec22cf74925e0117be79f65cf2617b309e7cadb6e39e0f103410f1fbad8 \
    https://github.com/lastingchild/spark-ernie55/archive/dafbe1a6518eda54c8789d0cb53a884a6fe7a403.tar.gz \
    /tmp/spark-ernie55.tgz

COPY build_helpers.py /opt/ernie55-sm120/build_helpers.py

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git patch liburing-dev liburing2 pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Populate base vLLM source tree + prebuilt base .so extensions (no .py shadowing)
RUN set -eux; \
    mkdir -p /opt/ernie55-sm120/vllm; \
    git -C /opt/ernie55-sm120/vllm init; \
    git -C /opt/ernie55-sm120/vllm remote add origin "${VLLM_UPSTREAM}"; \
    git -C /opt/ernie55-sm120/vllm fetch --depth 1 origin "${VLLM_BASE_REV}"; \
    git -C /opt/ernie55-sm120/vllm checkout FETCH_HEAD; \
    rm -rf /opt/ernie55-sm120/vllm/.git; \
    installed=$(python3 -c 'import pathlib, sys; sys.path = [p for p in sys.path if "/opt/ernie55-sm120" not in p]; import vllm; print(pathlib.Path(vllm.__file__).parent)'); \
    (cd "$installed" && find . -type f \( -name "*.so" -o -name "_version.py" \) -exec cp --parents -a --no-clobber {} /opt/ernie55-sm120/vllm/vllm/ \;); \
    for sub in third_party vllm_flash_attn; do \
      if [ -d "$installed/$sub" ]; then cp -a --no-clobber "$installed/$sub"/. "/opt/ernie55-sm120/vllm/vllm/$sub/"; fi; \
    done

COPY --from=vllm-native-builder \
  /opt/vllm-native/vllm/_C_stable_libtorch.abi3.so \
  /opt/ernie55-sm120/vllm/vllm/_C_stable_libtorch.abi3.so
COPY --from=vllm-native-builder \
  /opt/vllm-native/vllm/_moe_C_stable_libtorch.abi3.so \
  /opt/ernie55-sm120/vllm/vllm/_moe_C_stable_libtorch.abi3.so

# Install patched TileLang (SM120 MXFP8/MXFP4) and DeepSeek TileKernels 2.0.0
RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/tilelang-wheels/tilelang-*.whl /tmp/tilelang-wheels/tile_kernels-*.whl

# Patch FlashInfer 0.7.0.post1 SM120 sparse MLA decode launchers and rebuild AOT sm_120a
RUN set -eux; \
    python3 /opt/ernie55-sm120/build_helpers.py patch_sources; \
    mkdir -p /tmp/fi-build /opt/ernie55-sm120/flashinfer; \
    CUDA_VISIBLE_DEVICES="" \
    FLASHINFER_WORKSPACE_BASE=/tmp/fi-build \
    FLASHINFER_CUDA_ARCH_LIST="12.0a" \
    TORCH_CUDA_ARCH_LIST="12.0a" \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    python3 /opt/ernie55-sm120/build_helpers.py build_aot; \
    rm -rf /tmp/fi-build

# Apply base ERNIE 5.5 vLLM Python overlay from spark-ernie55 + FlashInfer 0.7.0.post1 guard
RUN set -eux; \
    mkdir -p /tmp/spark-src; \
    tar -xzf /tmp/spark-ernie55.tgz -C /tmp/spark-src --strip-components=1; \
    cp -a /tmp/spark-src/overlay/vllm/. /opt/ernie55-sm120/vllm/vllm/; \
    cp -a /tmp/spark-src/overlay/requirements/cuda.txt /opt/ernie55-sm120/vllm/requirements/cuda.txt; \
    while read -r rel; do \
      [ -n "$rel" ] || continue; \
      rm -f "/opt/ernie55-sm120/vllm/vllm/$rel"; \
    done < /tmp/spark-src/overlay/deleted.txt; \
    rm -rf /tmp/spark-src /tmp/spark-ernie55.tgz; \
    python3 /opt/ernie55-sm120/build_helpers.py patch_vllm_guard

# Compile all 5 SM120a custom CUDA kernels AOT (no GPU needed)
COPY kernels/ /opt/ernie55-sm120/kernels/
RUN set -eux; \
    TORCH_DIR=$(python3 -c "import os, torch; print(os.path.dirname(torch.__file__))"); \
    TORCH_INC="$TORCH_DIR/include"; \
    TORCH_API="$TORCH_DIR/include/torch/csrc/api/include"; \
    TORCH_LIB="$TORCH_DIR/lib"; \
    PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))"); \
    mkdir -p /opt/ernie55-sm120/overlay_v2 \
             /opt/ernie55-sm120/overlay_v4 \
             /opt/ernie55-sm120/overlay_v5 \
             /opt/ernie55-sm120/overlay_v6 \
             /opt/ernie55-sm120/overlay_v7; \
    nvcc -O3 -std=c++20 --expt-relaxed-constexpr -gencode=arch=compute_120a,code=sm_120a -lineinfo \
        -DTORCH_EXTENSION_NAME=ernie55_p2p_ar_sm120 -DTORCH_API_INCLUDE_EXTENSION_H \
        -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
        -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
        -isystem "$TORCH_INC" -isystem "$TORCH_API" -isystem /usr/local/cuda/include -isystem "$PY_INC" \
        -Xcompiler -fPIC -shared \
        -L"$TORCH_LIB" -Xlinker -rpath,"$TORCH_LIB" -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch -ltorch_python \
        -L/usr/local/cuda/lib64 -lcudart \
        /opt/ernie55-sm120/kernels/ernie55_p2p_ar_sm120.cu \
        -o /opt/ernie55-sm120/overlay_v2/ernie55_p2p_ar_sm120.so; \
    nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -lineinfo --shared -Xcompiler -fPIC \
        /opt/ernie55-sm120/kernels/ernie55_sp_p2p_sm120.cu \
        -o /opt/ernie55-sm120/overlay_v4/ernie55_sp_p2p_sm120.so; \
    nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -lineinfo --shared -Xcompiler -fPIC \
        /opt/ernie55-sm120/kernels/ernie55_fused_ar_sm120.cu \
        -o /opt/ernie55-sm120/overlay_v5/ernie55_fused_ar_sm120.so; \
    nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -lineinfo --shared -Xcompiler -fPIC \
        /opt/ernie55-sm120/kernels/ernie55_fast_router_sm120.cu \
        -o /opt/ernie55-sm120/overlay_v6/ernie55_fast_router_sm120.so; \
    nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -lineinfo --shared -Xcompiler -fPIC \
        /opt/ernie55-sm120/kernels/ernie55_fast_routing_sm120.cu \
        -o /opt/ernie55-sm120/overlay_v7/ernie55_fast_routing_sm120.so

# Install verified SM120 lossless Python overlays
COPY overlay/cuda_communicator.py /opt/ernie55-sm120/vllm/vllm/distributed/device_communicators/cuda_communicator.py
COPY overlay/ernie55_p2p_comm.py /opt/ernie55-sm120/vllm/vllm/distributed/device_communicators/ernie55_p2p_comm.py
COPY overlay/tilelang_moe_layer.py /opt/ernie55-sm120/vllm/vllm/model_executor/layers/fused_moe/tilelang.py
COPY overlay/gemm.py /opt/ernie55-sm120/vllm/vllm/models/deepseek_v4_1/tilelang/gemm.py
COPY overlay/linear.py /opt/ernie55-sm120/vllm/vllm/models/deepseek_v4_1/tilelang/linear.py
COPY overlay/indexer.py /opt/ernie55-sm120/vllm/vllm/models/deepseek_v4_1/tilelang/indexer.py
COPY overlay/l2_discard.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/l2_discard.py
COPY overlay/sp_p2p_channel.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/sp_p2p_channel.py
COPY overlay/sp_prefill.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/sp_prefill.py
COPY overlay/fast_router.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/fast_router.py
COPY overlay/fast_routing.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/fast_routing.py
COPY overlay/attention.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/attention.py
COPY overlay/moe.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/moe.py
COPY overlay/mhc.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/mhc.py
COPY overlay/quant_config.py /opt/ernie55-sm120/vllm/vllm/models/ernie5_5/nvidia/quant_config.py

# Optimal verified SM120 runtime defaults (100% lossless)
ENV CUDA_DEVICE_ORDER=PCI_BUS_ID \
    VLLM_ENGINE_READY_TIMEOUT_S=3600 \
    VLLM_ROCE_CPU_AFFINITY=0 \
    VLLM_TILELANG_DEV_UNFREEZE=1 \
    ERNIE55_SM120_P2P_AR=1 \
    ERNIE55_SM120_P2P_PDL=1 \
    ERNIE55_SM120_P2P_AG=1 \
    ERNIE55_SM120_FUSED_AR=1 \
    ERNIE55_SM120_FAST_ROUTER=1 \
    ERNIE55_SM120_FAST_ROUTING=1 \
    ERNIE55_SM120_SP_P2P=1 \
    ERNIE55_SM120_SP_P2P_SLOT_MB=18 \
    ERNIE55_MOE_DEC_STAGES=3 \
    ERNIE55_MOE_DEC_DOWN_STAGES=3 \
    ERNIE55_MOE_SWIZZLE=16 \
    ERNIE55_MOE_PREFILL_BM=64 \
    SPARK_ERNIE_MHC_FN_SCRATCH=1 \
    SPARK_ERNIE_PF_DISCARD_L2=1 \
    SPARK_ERNIE_TREE_MAX_REQS=2 \
    SPARK_ERNIE_TREE_ALT_CONT=0 \
    SPARK_ERNIE_BATCH_INVARIANT_VERIFY=0 \
    SPARK_ERNIE_COPY_MAX_DRAFTS=7 \
    SPARK_ERNIE_INVARIANT_PREFILL_DENSE=0 \
    SPARK_ERNIE_INVARIANT_PREFILL_MISC=0 \
    SPARK_ERNIE_FLASHINDEXER_MIN_KV_LEN=262144 \
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
    VLLM_DS41_L2_PREFETCH=0 \
    TILELANG_CACHE_DIR=/root/.cache/tilelang \
    TRITON_CACHE_DIR=/root/.cache/triton \
    CUDA_CACHE_PATH=/root/.cache/nv/ComputeCache \
    VLLM_USE_DEEP_GEMM=1 \
    VLLM_SHARE_PYNCCL_COMMS=1 \
    VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=67108864 \
    VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=sparse_mla_sm120_decode_dsv4 \
    PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=131072 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    NCCL_P2P_LEVEL=SYS \
    NCCL_PROTO=^LL128 \
    NCCL_LL128_BUFFSIZE=262144 \
    NCCL_BUFFSIZE=1048576 \
    NCCL_MAX_NCHANNELS=8

# Verify runtime imports, native helpers, and all 5 AOT SM120a shared libraries
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    python3 /opt/ernie55-sm120/build_helpers.py verify

LABEL org.opencontainers.image.title="vLLM ERNIE 5.5 SM120" \
      org.opencontainers.image.description="ERNIE-5.5-Flash-Preview (280B/14B MoE, 640K ctx, DSpark k=7) lossless SM120 stack for 2x RTX PRO 6000 Blackwell" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"
