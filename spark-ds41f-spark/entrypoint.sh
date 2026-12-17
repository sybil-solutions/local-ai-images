#!/usr/bin/env bash
set -euo pipefail

# spark-ds41f-spark container entrypoint (4x DGX Spark / GB10, sm_121a, RoCEv2)
#
# Lossless (KL = 0.0000 nats), full 1M context, 32 active streams, native TP4 vision,
# TileLang + DSpark + yield-gated HybridCopyExtension + sparknet one-shot RoCEv2.
#
# Subcommands:
#   serve [extra vllm serve args...]  Launch one TP4 rank (NODE_RANK=0..3) with validated
#                                     candidate-86-r1 lossless defaults.
#   vllm|python3|bash|sh [args...]    Exec binary directly.
#   help                              Show usage.

usage() {
  cat <<'EOF'
spark-ds41f-spark (candidate-86-r1-tuned) - Lossless 1M-Context DeepSeek-V4.1-Flash-1214 on 4x DGX Spark (GB10, sm_121a)

Usage (run one container per node, NODE_RANK=0..3):
  docker run --rm --gpus all --network host --ipc host \
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
    --device /dev/infiniband:/dev/infiniband:rwm --shm-size 16g \
    -v /path/to/DeepSeek-V4.1-Flash-1214:/models/DeepSeek-V4.1-Flash-1214:ro \
    -v /path/to/spark-cache:/cache \
    -e NODE_RANK=0 \
    -e MASTER_ADDR=10.0.1.1 \
    -e IFNAME=enp1s0f0np0 \
    -e ROCE_HCA=rocep1s0f0,roceP2p1s0f0 \
    -e ROCE_SUBNETS='{"rocep1s0f0":"10.0.1.0/24","roceP2p1s0f0":"10.0.2.0/24"}' \
    ghcr.io/sybil-solutions/spark-ds41f-spark@sha256:<digest> serve

Key environment variables:
  PROFILE              tp4-switched (default) or tp4-ring
  MODEL_PATH           Mounted model directory (default: /models/DeepSeek-V4.1-Flash-1214)
  SERVED_MODEL_NAME    OpenAI model ID (default: deepseek-v4.1-flash)
  HOST                 Bind address (default: 0.0.0.0)
  PORT                 OpenAI HTTP port (default: 8000)
  NNODES               Number of nodes (default: 4)
  TP_SIZE              Tensor parallel size (default: 4)
  NODE_RANK            Rank of this node: 0..3 (default: 0)
  MASTER_ADDR          Rank-0 fabric IPv4 address (default: 10.0.1.1)
  MASTER_PORT          Distributed rendezvous port (default: 9999)
  IFNAME               Socket interface for Gloo/NCCL bootstrap (default: enp1s0f0np0)
  ROCE_HCA             Comma-separated RoCE HCA list (default: rocep1s0f0,roceP2p1s0f0)
  ROCE_SUBNETS         JSON map of HCA -> CIDR subnet for sparknet one-shot RoCEv2
  ROCE_TC              RoCEv2 traffic class (default: 106 = DSCP 26 lossless TC3)
  KV_CACHE_BYTES       KV pool bytes per rank (default: 17716740096 = 16.5 GiB, 17.86x 1M ctx)
  MAX_MODEL_LEN        Max context length (default: 1048576)
  MAX_NUM_SEQS         Max active sequences (default: 32)
  NUM_SPEC_TOKENS      DSpark speculative draft horizon (default: 6; supports 5/6/7)
  MOE_SLICE_TOKENS     SP prefill MoE slice size (default: 16384)
  MAX_IMAGES           Max images per prompt (default: 67)
  ENABLE_HYBRID_COPY   1 (default) to enable yield-gated HybridCopyExtension (max 31 drafts)
EOF
}

export_runtime_env() {
  local profile="${PROFILE:-tp4-switched}"
  local ifname="${IFNAME:-enp1s0f0np0}"
  local roce_hca="${ROCE_HCA:-rocep1s0f0,roceP2p1s0f0}"
  local roce_tc="${ROCE_TC:-106}"

  export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/cache/spark-ds41f/jit/nv-compute}"
  export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"
  export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
  export HF_HOME="${HF_HOME:-/cache/huggingface}"
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
  export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
  export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-1048576}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-garbage_collection_threshold:0.6}"
  export SAFETENSORS_FAST_GPU="${SAFETENSORS_FAST_GPU:-1}"

  # RoCEv2 / NCCL fabric defaults (DSCP 26 / TC 106 for lossless PFC+ECN switches)
  export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${ifname}}"
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-=${ifname}}"
  export NCCL_IB_HCA="${NCCL_IB_HCA:-=${roce_hca}}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
  export NCCL_IB_ROCE_VERSION_NUM="${NCCL_IB_ROCE_VERSION_NUM:-2}"
  export NCCL_IB_ADDR_FAMILY="${NCCL_IB_ADDR_FAMILY:-AF_INET}"
  export NCCL_IB_TC="${NCCL_IB_TC:-${roce_tc}}"
  export NCCL_IB_MERGE_NICS="${NCCL_IB_MERGE_NICS:-1}"
  export NCCL_IB_SUBNET_AWARE_ROUTING="${NCCL_IB_SUBNET_AWARE_ROUTING:-1}"
  export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
  export NCCL_NET="${NCCL_NET:-IB}"
  export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
  export NCCL_PROTO="${NCCL_PROTO:-^LL128}"
  export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-2097152}"
  export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-8}"
  export NCCL_PROXY_CPUSET="${NCCL_PROXY_CPUSET:-0-4}"
  export NCCL_IGNORE_CPU_AFFINITY="${NCCL_IGNORE_CPU_AFFINITY:-1}"
  export NCCL_COLLNET_ENABLE="${NCCL_COLLNET_ENABLE:-0}"
  export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
  export NCCL_GIN_ENABLE="${NCCL_GIN_ENABLE:-0}"
  export NCCL_MNNVL_ENABLE="${NCCL_MNNVL_ENABLE:-0}"
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
  export NCCL_PAT_ENABLE="${NCCL_PAT_ENABLE:-0}"
  export NCCL_RMA_DISABLE="${NCCL_RMA_DISABLE:-1}"
  export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
  export NCCL_RUNTIME_CONNECT="${NCCL_RUNTIME_CONNECT:-1}"
  export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
  export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT}"

  # sparknet one-shot RoCEv2 collectives
  if [ "${profile}" = "tp4-ring" ]; then
    export SPARK_DEPLOYMENT_TRANSPORT="${SPARK_DEPLOYMENT_TRANSPORT:-oneshot-ring4}"
  else
    export SPARK_DEPLOYMENT_TRANSPORT="${SPARK_DEPLOYMENT_TRANSPORT:-oneshot-switched}"
  fi
  export SPARKNET_ROCE_HCA="${SPARKNET_ROCE_HCA:-${roce_hca}}"
  if [ -n "${ROCE_SUBNETS:-}" ] && [ -z "${SPARKNET_ROCE_SUBNETS:-}" ]; then
    export SPARKNET_ROCE_SUBNETS="${ROCE_SUBNETS}"
  fi
  export SPARKNET_ROCE_HOST_WAKE="${SPARKNET_ROCE_HOST_WAKE:-1}"
  export SPARKNET_ROCE_IDLE_SPIN_MS="${SPARKNET_ROCE_IDLE_SPIN_MS:-200}"
  export SPARKNET_ROCE_PREFILL_POLL_BUSY="${SPARKNET_ROCE_PREFILL_POLL_BUSY:-1}"
  export SPARKNET_ROCE_PROXY_CPU="${SPARKNET_ROCE_PROXY_CPU:-big}"
  export SPARKNET_ROCE_ALLGATHER_MAX_BYTES="${SPARKNET_ROCE_ALLGATHER_MAX_BYTES:-4194304}"
  export SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES="${SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES:-2097152}"
  export SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES="${SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES:-2097152}"
  export SPARKNET_ROCE_MAX_COLLECTIVE_BYTES="${SPARKNET_ROCE_MAX_COLLECTIVE_BYTES:-4194304}"
  export SPARKNET_ROCE_TIMEOUT_MS="${SPARKNET_ROCE_TIMEOUT_MS:-100}"

  # Lossless candidate-86-r1 runtime tuning defaults (multi-horizon k=6 validated)
  local max_seqs="${MAX_NUM_SEQS:-32}"
  local spec_k="${NUM_SPEC_TOKENS:-6}"
  local default_cg_rows=$(( max_seqs * (1 + spec_k) ))
  export SPARK_DS41F_C1_ROW_COST_SCALE="${SPARK_DS41F_C1_ROW_COST_SCALE:-2.0}"
  export SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU="${SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU:-1}"
  export SPARK_DS41F_MARGINAL_TAU="${SPARK_DS41F_MARGINAL_TAU:-1}"
  export SPARK_DS41F_MARGINAL_TAU_CAP="${SPARK_DS41F_MARGINAL_TAU_CAP:-0.28}"
  export SPARK_DS41F_ASYNC_SINKHORN_MAX_ROWS="${SPARK_DS41F_ASYNC_SINKHORN_MAX_ROWS:-${default_cg_rows}}"
  export SPARK_DS41F_DSPARK_TAIL_PREFETCH="${SPARK_DS41F_DSPARK_TAIL_PREFETCH:-1}"
  export SPARK_DS41F_HYBRID_COPY="${SPARK_DS41F_HYBRID_COPY:-${ENABLE_HYBRID_COPY:-1}}"
  export SPARK_DS41F_HYBRID_SHARED_CORPUS="${SPARK_DS41F_HYBRID_SHARED_CORPUS:-0}"
  export SPARK_DS41F_HYBRID_MAX_DRAFTS="${SPARK_DS41F_HYBRID_MAX_DRAFTS:-31}"
  export SPARK_DS41F_HYBRID_MAX_CG_ROWS="${SPARK_DS41F_HYBRID_MAX_CG_ROWS:-${default_cg_rows}}"
  export SPARK_DS41F_HYBRID_MIN_YIELD_GAIN="${SPARK_DS41F_HYBRID_MIN_YIELD_GAIN:-0.35}"
  export SPARK_DS41F_HYBRID_MIN_DS_CONF="${SPARK_DS41F_HYBRID_MIN_DS_CONF:-0.20}"
}

build_cg_sizes() {
  local max_rows="$1"
  local sizes="1,2,3,4,6,8,12,16,20,24,28,32"
  local r=40
  while [ "${r}" -le "${max_rows}" ]; do
    sizes="${sizes},${r}"
    r=$(( r + 8 ))
  done
  if [ $(( (max_rows - 32) % 8 )) -ne 0 ] && [ "${max_rows}" -gt 32 ]; then
    sizes="${sizes},${max_rows}"
  fi
  printf '[%s]' "${sizes}"
}

cmd="${1:-help}"
case "${cmd}" in
  help|-h|--help)
    usage
    exit 0
    ;;
  serve)
    shift
    export_runtime_env
    model_path="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1214}"
    served_name="${SERVED_MODEL_NAME:-deepseek-v4.1-flash}"
    host="${HOST:-0.0.0.0}"
    port="${PORT:-8000}"
    nnodes="${NNODES:-4}"
    tp_size="${TP_SIZE:-4}"
    node_rank="${NODE_RANK:-0}"
    master_addr="${MASTER_ADDR:-10.0.1.1}"
    master_port="${MASTER_PORT:-9999}"
    max_model_len="${MAX_MODEL_LEN:-1048576}"
    max_num_seqs="${MAX_NUM_SEQS:-32}"
    num_spec_tokens="${NUM_SPEC_TOKENS:-6}"
    kv_cache_bytes="${KV_CACHE_BYTES:-17716740096}"
    max_images="${MAX_IMAGES:-67}"
    moe_slice="${MOE_SLICE_TOKENS:-16384}"
    max_cg_rows=$(( max_num_seqs * (1 + num_spec_tokens) ))
    cg_sizes="$(build_cg_sizes "${max_cg_rows}")"
    long_prefill_threshold=$(( 32768 - max_cg_rows ))

    exec vllm serve "${model_path}" \
      --served-model-name "${served_name}" \
      --host "${host}" \
      --port "${port}" \
      --tokenizer-mode deepseek_v41 \
      --dtype bfloat16 \
      --tensor-parallel-size "${tp_size}" \
      --load-format direct \
      --block-size 256 \
      --enable-prefix-caching \
      --enable-prompt-tokens-details \
      --enable-per-request-metrics \
      --enable-chunked-prefill \
      --max-model-len "${max_model_len}" \
      --max-num-seqs "${max_num_seqs}" \
      --max-parallel-prefills 1 \
      --gpu-memory-utilization 0.82 \
      --max-num-batched-tokens 32768 \
      --kv-cache-memory-bytes "${kv_cache_bytes}" \
      --max-cudagraph-capture-size "${max_cg_rows}" \
      --generation-config vllm \
      --override-generation-config '{"temperature":1.0,"top_p":1.0}' \
      --engram-config '{"table_memory":"disk","disk_resident_scales":false,"projection_tp":true}' \
      --attention-backend TILELANG \
      --linear-backend tilelang \
      --moe-backend tilelang \
      --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${num_spec_tokens},\"draft_tensor_parallel_size\":${tp_size},\"attention_backend\":\"TILELANG\",\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":true,\"adaptive_verification_row_cost\":0.035,\"copy_drafts_max_drafts\":31,\"adaptive_verification_c1_concave\":true}" \
      --jit-monitor-mode off \
      --compilation-config "{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"custom_ops\":[\"all\"],\"cudagraph_capture_sizes\":${cg_sizes}}" \
      --prefix-cache-retention-interval 8192 \
      --long-prefill-token-threshold "${long_prefill_threshold}" \
      --async-scheduling \
      --reasoning-parser deepseek_v41 \
      --tool-call-parser deepseek_v41 \
      --enable-auto-tool-choice \
      --distributed-executor-backend mp \
      --nnodes "${nnodes}" \
      --no-scheduler-reserve-full-isl \
      --no-enable-flashinfer-autotune \
      --limit-mm-per-prompt "{\"image\":${max_images}}" \
      --mm-processor-cache-gb 0 \
      --prefill-yield short \
      --prefill-yield-limit-s 10 \
      --renderer-num-workers 8 \
      --additional-config "{\"ced\":{\"prefix_extend\":false,\"replay_window\":128},\"dead_rows_tau\":0.15,\"display_carveout_weights\":false,\"l2_prefetch\":{\"enabled\":true,\"ffn_mb\":16,\"grid\":2,\"next_mb\":16,\"wo_bands\":\"1-16=17,17-32=14\",\"wo_mb\":18},\"scheduler\":{\"idle_burst_coalesce_ms\":20,\"idle_burst_quiet_ms\":0.4,\"late_admission_layer\":26,\"prefill_layer_segments\":{\"boundaries\":[2,5,8,11,14,17,20],\"enabled\":true,\"max_interleave_steps\":1,\"min_tokens\":4096}},\"sink\":{\"bos_cos_threshold\":0.7,\"enabled\":true,\"low_threshold\":40000.0,\"threshold\":70000.0},\"sp_prefill\":{\"moe_slice_tokens\":${moe_slice}}}" \
      --node-rank "${node_rank}" \
      --master-addr "${master_addr}" \
      --master-port "${master_port}" \
      "$@"
    ;;
  vllm|python3|bash|sh)
    exec "$@"
    ;;
  *)
    echo "error: unknown subcommand '${cmd}' (run with 'help' for usage)" >&2
    exit 2
    ;;
esac
