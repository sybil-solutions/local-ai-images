#!/usr/bin/env bash
# Build all 8 SM103a (NVIDIA Blackwell B300) shared kernel libraries from source.
# Runs on CPU-only build hosts (no GPU required; only CUDA toolkit nvcc >= 13.0).
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-/opt/kimi-b300/lib}"
MAX_JOBS="${NVCC_JOBS:-$(nproc)}"
if [ "$MAX_JOBS" -gt 8 ]; then MAX_JOBS=8; fi
mkdir -p "$OUT_DIR"

NVCC_FLAGS=(
  -O3
  -std=c++17
  -gencode arch=compute_103a,code=sm_103a
  --shared
  -Xcompiler -fPIC
)

echo "[kimi-b300] Compiling 8 SM103a CUDA libraries into $OUT_DIR (jobs=$MAX_JOBS) ..."

pids=()
run_job() {
  while [ "${#pids[@]}" -ge "$MAX_JOBS" ]; do
    wait -n
    alive=()
    for pid in "${pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        alive+=("$pid")
      fi
    done
    pids=("${alive[@]}")
  done
  "$@" &
  pids+=($!)
}

run_job nvcc "${NVCC_FLAGS[@]}" "$SRC_DIR/attn_res_b300.cu" -o "$OUT_DIR/libattn_res_b300.so"
run_job nvcc "${NVCC_FLAGS[@]}" "$SRC_DIR/sampling_b300.cu" -o "$OUT_DIR/libsampling_b300.so"
run_job nvcc "${NVCC_FLAGS[@]}" "$SRC_DIR/mx_fusions_b300.cu" -o "$OUT_DIR/libmx_fusions_b300.so"
run_job nvcc "${NVCC_FLAGS[@]}" "$SRC_DIR/kda_commit_b300_prod.cu" -o "$OUT_DIR/libkda_commit_b300_prod.so"
run_job nvcc "${NVCC_FLAGS[@]}" "$SRC_DIR/mxfp4_quant_b300.cu" -o "$OUT_DIR/libmxfp4_quant_b300.so"
run_job nvcc "${NVCC_FLAGS[@]}" "$SRC_DIR/router_topk_3e_b300.cu" -o "$OUT_DIR/librouter_topk_3e_b300.so"
run_job nvcc "${NVCC_FLAGS[@]}" "$SRC_DIR/mamba_conv_fast_b300.cu" -o "$OUT_DIR/libmamba_conv_fast_b300.so"
run_job nvcc "${NVCC_FLAGS[@]}" -I"$SRC_DIR/comm" \
  "$SRC_DIR/comm/dcp_a2a_persistent.cu" \
  "$SRC_DIR/comm/dcp_q_gather_fast.cu" \
  "$SRC_DIR/comm/topk_fused_wait.cu" \
  "$SRC_DIR/comm/tp4_head_gather.cu" \
  "$SRC_DIR/comm/nvls_allreduce_bf16.cu" \
  -o "$OUT_DIR/libstage3d_comm_b300.so"

for pid in "${pids[@]}"; do
  wait "$pid"
done
chmod 755 "$OUT_DIR"/*.so
ls -lh "$OUT_DIR"/*.so
