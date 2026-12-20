#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace sm120_fast_ops {

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

template <bool USE_PDL>
__device__ __forceinline__ void maybe_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (USE_PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <bool USE_PDL>
__device__ __forceinline__ void maybe_pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (USE_PDL) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
inline void launch_with_pdl(KernelT kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kernel, args...);
}

// ============================================================================
// 1. Fast Humming MoE Weighted Sum (replaces moe_fused_mul_sum_kernel)
// ============================================================================
template <bool USE_PDL>
__global__ void __launch_bounds__(256) humming_moe_mul_sum_kernel(
    const __nv_bfloat16* __restrict__ inputs,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ outputs,
    int topk,
    int H) {
  maybe_pdl_wait<USE_PDL>();
  const int m = blockIdx.x;
  const int col8 = threadIdx.x * 8;
  if (col8 >= H) return;

  const int base = m * topk;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < topk; ++k) {
    if (__ldg(topk_ids + base + k) < 0) continue;
    const float w = __ldg(topk_weights + base + k);
    const uint4 v = *reinterpret_cast<const uint4*>(
        inputs + ((int64_t)(base + k) * H + col8));
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[2 * i] = fmaf(__uint_as_float((u[i] & 0xFFFFu) << 16), w, acc[2 * i]);
      acc[2 * i + 1] = fmaf(__uint_as_float(u[i] & 0xFFFF0000u), w, acc[2 * i + 1]);
    }
  }
  uint4 o;
  o.x = pack_bf16x2(acc[0], acc[1]);
  o.y = pack_bf16x2(acc[2], acc[3]);
  o.z = pack_bf16x2(acc[4], acc[5]);
  o.w = pack_bf16x2(acc[6], acc[7]);
  *reinterpret_cast<uint4*>(outputs + (int64_t)m * H + col8) = o;
  maybe_pdl_launch<USE_PDL>();
}

// ============================================================================
// 2. Single-CTA Fused moe_align_block_size for small N (E <= 512, N <= 512)
//    v7: bounded int4-vectorized sorted_ids fill (only fills 0..actual_padded)
// ============================================================================
template <bool USE_PDL>
__global__ void __launch_bounds__(256, 1) fast_align_block_size_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_padded,
    int N,
    int E,
    int B,
    int max_padded) {
  maybe_pdl_wait<USE_PDL>();
  const int tid = threadIdx.x;  // 0..255
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_blk_off[512];
  __shared__ int32_t s_pos[512];
  __shared__ int32_t s_eid[512];
  __shared__ int32_t s_warp_tot[8];

  s_cnt[tid] = 0;
  s_cnt[tid + 256] = 0;
  __syncthreads();

  for (int p = tid; p < N; p += 256) {
    int32_t e = topk_ids[p];
    s_eid[p] = e;
    if (e >= 0 && e < E) {
      s_pos[p] = atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  int e0 = tid * 2;
  int b0 = (e0 < E && s_cnt[e0] > 0) ? ((s_cnt[e0] + B - 1) / B) : 0;
  int b1 = (e0 + 1 < E && s_cnt[e0 + 1] > 0) ? ((s_cnt[e0 + 1] + B - 1) / B) : 0;
  int pair_sum = b0 + b1;

  int lane = tid & 31;
  int warp = tid >> 5;
  int v = pair_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int x = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += x;
  }
  if (lane == 31) s_warp_tot[warp] = v;
  __syncthreads();

  if (warp == 0) {
    int wt = (lane < 8) ? s_warp_tot[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      int x = __shfl_up_sync(0xffffffffu, wt, off);
      if (lane >= off) wt += x;
    }
    if (lane < 8) s_warp_tot[lane] = wt;
  }
  __syncthreads();

  int warp_base = (warp > 0) ? s_warp_tot[warp - 1] : 0;
  int excl0 = warp_base + v - pair_sum;
  int excl1 = excl0 + b0;
  if (e0 < E) s_blk_off[e0] = excl0;
  if (e0 + 1 < E) s_blk_off[e0 + 1] = excl1;

  for (int j = 0; j < b0; ++j) expert_ids[excl0 + j] = e0;
  for (int j = 0; j < b1; ++j) expert_ids[excl1 + j] = e0 + 1;

  const int actual_padded = s_warp_tot[7] * B;
  if (tid == 255) {
    num_tokens_post_padded[0] = actual_padded;
  }
  // Bounded vectorized int4 fill of only the active padded region!
  if ((actual_padded & 3) == 0) {
    const int n4 = actual_padded >> 2;
    const int4 fill4 = make_int4(N, N, N, N);
    int4* out4 = reinterpret_cast<int4*>(sorted_ids);
    for (int i = tid; i < n4; i += 256) {
      out4[i] = fill4;
    }
  } else {
    for (int i = tid; i < actual_padded; i += 256) {
      sorted_ids[i] = N;
    }
  }
  __syncthreads();

  for (int p = tid; p < N; p += 256) {
    int32_t e = s_eid[p];
    if (e >= 0 && e < E) {
      sorted_ids[s_blk_off[e] * B + s_pos[p]] = p;
    }
  }
  maybe_pdl_launch<USE_PDL>();
}

// ============================================================================
// 3. 4-Warp 1-Barrier uint32 Sigmoid-Bias TopK (E <= 512, topk <= 16)
//    128 threads x 4 elems/thread, 2 float4 loads, pure uint32 (zero int64!),
//    per-warp top-k in registers -> 1 __syncthreads() -> warp 0 final top-k, PDL!
// ============================================================================
__device__ __forceinline__ uint32_t float_to_ordered_u32(float key) {
  if (isnan(key)) key = INFINITY;
  uint32_t u = __float_as_uint(key);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ bool better_pair(uint32_t o1, int i1, uint32_t o2, int i2) {
  return (o1 > o2) || (o1 == o2 && i1 < i2);
}

template <bool USE_PDL, bool BIAS_ON_LOGITS, bool HAS_PADDING>
__global__ void __launch_bounds__(128) sigmoid_bias_topk_512_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const bool* __restrict__ is_padding,
    int64_t logits_stride,
    float routed_scale,
    int E,
    int topk) {
  maybe_pdl_wait<USE_PDL>();
  const int row = blockIdx.x;
  const int tid = threadIdx.x;    // 0..127
  const int lane = tid & 31;      // 0..31
  const int warp = tid >> 5;      // 0..3
  const float* row_ptr = logits + (int64_t)row * logits_stride;

  uint32_t ord[4];
  int idx[4];
  float orig_l[4];

  if (E == 512 && ((logits_stride & 3) == 0)) {
    const int base = tid * 4;
    const float4 lv = *reinterpret_cast<const float4*>(row_ptr + base);
    const float4 bv = *reinterpret_cast<const float4*>(bias + base);
    const float ls[4] = {lv.x, lv.y, lv.z, lv.w};
    const float bs[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      orig_l[j] = ls[j];
      idx[j] = base + j;
      const float key = BIAS_ON_LOGITS ? (ls[j] + bs[j]) : (sigmoid_f32(ls[j]) + bs[j]);
      ord[j] = float_to_ordered_u32(key);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = tid * 4 + j;
      if (c < E) {
        const float l = row_ptr[c];
        const float b = bias[c];
        orig_l[j] = l;
        idx[j] = c;
        const float key = BIAS_ON_LOGITS ? (l + b) : (sigmoid_f32(l) + b);
        ord[j] = float_to_ordered_u32(key);
      } else {
        orig_l[j] = 0.0f;
        idx[j] = 0x7fffffff;
        ord[j] = 0u;
      }
    }
  }

  // Local max among 4 elements
  uint32_t b_ord = ord[0];
  int b_idx = idx[0];
  float b_l = orig_l[0];
  int b_slot = 0;
#pragma unroll
  for (int j = 1; j < 4; ++j) {
    if (better_pair(ord[j], idx[j], b_ord, b_idx)) {
      b_ord = ord[j]; b_idx = idx[j]; b_l = orig_l[j]; b_slot = j;
    }
  }

  // Shared staging for 4 warps x topk (max 64)
  __shared__ uint32_t s_ord[64];
  __shared__ int s_idx[64];
  __shared__ float s_l[64];

  // Phase 1: Each warp independently extracts its own topk winners (zero syncthreads!)
  for (int k = 0; k < topk; ++k) {
    uint32_t wo = b_ord;
    int wi = b_idx;
    float wl = b_l;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      uint32_t oo = __shfl_xor_sync(0xffffffffu, wo, off);
      int oi = __shfl_xor_sync(0xffffffffu, wi, off);
      float ol = __shfl_xor_sync(0xffffffffu, wl, off);
      if (better_pair(oo, oi, wo, wi)) {
        wo = oo; wi = oi; wl = ol;
      }
    }
    if (lane == 0) {
      const int pos = warp * topk + k;
      s_ord[pos] = wo;
      s_idx[pos] = wi;
      s_l[pos] = wl;
    }
    if (b_idx == wi) {
      ord[b_slot] = 0u;
      idx[b_slot] = 0x7fffffff;
      b_ord = ord[0]; b_idx = idx[0]; b_l = orig_l[0]; b_slot = 0;
#pragma unroll
      for (int j = 1; j < 4; ++j) {
        if (better_pair(ord[j], idx[j], b_ord, b_idx)) {
          b_ord = ord[j]; b_idx = idx[j]; b_l = orig_l[j]; b_slot = j;
        }
      }
    }
  }
  __syncthreads();

  // Phase 2: Warp 0 merges 4 * topk (<= 64) candidates into global topk (2 elems/lane!)
  if (warp == 0) {
    const int n_cand = 4 * topk;
    uint32_t o0 = (lane < n_cand) ? s_ord[lane] : 0u;
    int i0 = (lane < n_cand) ? s_idx[lane] : 0x7fffffff;
    float l0 = (lane < n_cand) ? s_l[lane] : 0.0f;

    uint32_t o1 = (lane + 32 < n_cand) ? s_ord[lane + 32] : 0u;
    int i1 = (lane + 32 < n_cand) ? s_idx[lane + 32] : 0x7fffffff;
    float l1 = (lane + 32 < n_cand) ? s_l[lane + 32] : 0.0f;

    uint32_t co = better_pair(o1, i1, o0, i0) ? o1 : o0;
    int ci = better_pair(o1, i1, o0, i0) ? i1 : i0;
    float cl = better_pair(o1, i1, o0, i0) ? l1 : l0;
    int cslot = better_pair(o1, i1, o0, i0) ? 1 : 0;

    int32_t out_id = 0;
    float out_w = 0.0f;
    for (int k = 0; k < topk; ++k) {
      uint32_t wo = co;
      int wi = ci;
      float wl = cl;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        uint32_t oo = __shfl_xor_sync(0xffffffffu, wo, off);
        int oi = __shfl_xor_sync(0xffffffffu, wi, off);
        float ol = __shfl_xor_sync(0xffffffffu, wl, off);
        if (better_pair(oo, oi, wo, wi)) {
          wo = oo; wi = oi; wl = ol;
        }
      }
      if (lane == k) {
        out_id = wi;
        out_w = sigmoid_f32(wl);
      }
      if (ci == wi) {
        if (cslot == 0) { o0 = 0u; i0 = 0x7fffffff; }
        else { o1 = 0u; i1 = 0x7fffffff; }
        if (better_pair(o1, i1, o0, i0)) {
          co = o1; ci = i1; cl = l1; cslot = 1;
        } else {
          co = o0; ci = i0; cl = l0; cslot = 0;
        }
      }
    }

    float w_sum = out_w;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
    }
    out_w = (out_w / w_sum) * routed_scale;

    if constexpr (HAS_PADDING) {
      if (is_padding[row]) {
        out_id = -1;
        out_w = 0.0f;
      }
    }
    if (lane < topk) {
      topk_ids[(int64_t)row * topk + lane] = out_id;
      topk_weights[(int64_t)row * topk + lane] = out_w;
    }
  }
  maybe_pdl_launch<USE_PDL>();
}

// 4. Fused Single-Warp cake_window_slots (replaces 5 PyTorch kernels!)
// ============================================================================
template <bool USE_PDL, typename TIdx, typename TAcc>
__global__ void __launch_bounds__(64) cake_window_slots_kernel(
    const TIdx* __restrict__ state_indices,
    const TAcc* __restrict__ num_accepted,
    int32_t* __restrict__ snapshot_slots,
    int32_t* __restrict__ read_slots,
    int64_t null_block_id,
    int B,
    int W) {
  maybe_pdl_wait<USE_PDL>();
  const int tid = threadIdx.x;
  const int total = B * W;
  for (int i = tid; i < total; i += blockDim.x) {
    int64_t v = static_cast<int64_t>(state_indices[i]);
    snapshot_slots[i] = (v == null_block_id) ? -1 : static_cast<int32_t>(v);
  }
  for (int b = tid; b < B; b += blockDim.x) {
    int64_t last_idx = static_cast<int64_t>(num_accepted[b]) - 1;
    int64_t v = static_cast<int64_t>(state_indices[(int64_t)b * W + last_idx]);
    read_slots[b] = (v == null_block_id) ? -1 : static_cast<int32_t>(v);
  }
  maybe_pdl_launch<USE_PDL>();
}

// ============================================================================
// C++ Launch Wrappers
// ============================================================================
void launch_humming_mul_sum(
    torch::Tensor inputs,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor outputs,
    bool use_pdl) {
  const int M = (int)inputs.size(0);
  const int topk = (int)inputs.size(1);
  const int H = (int)inputs.size(2);
  if (M == 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(inputs.device().index());
  const int threads = H / 8;
  if (use_pdl) {  // v20: restored PDL for all M (T18d beat T19d on C=16)
    launch_with_pdl(
        humming_moe_mul_sum_kernel<true>, dim3(M), dim3(threads), 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(inputs.data_ptr()),
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(outputs.data_ptr()),
        topk, H);
  } else {
    humming_moe_mul_sum_kernel<false><<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inputs.data_ptr()),
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(outputs.data_ptr()),
        topk, H);
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> launch_fast_align_block_size(
    torch::Tensor topk_ids,
    int block_size,
    int num_experts,
    bool use_pdl) {
  const int N = (int)topk_ids.numel();
  const int max_padded = std::min(N * block_size, N + num_experts * (block_size - 1));
  const int max_blocks = (max_padded + block_size - 1) / block_size;
  const int padded_aligned = max_blocks * block_size;
  auto opts = torch::TensorOptions().dtype(torch::kInt32).device(topk_ids.device());
  auto sorted_ids = torch::empty({padded_aligned}, opts);
  auto expert_ids = torch::empty({max_blocks}, opts);
  auto num_post = torch::empty({1}, opts);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(topk_ids.device().index());
  if (use_pdl) {  // v20: restored PDL
    launch_with_pdl(
        fast_align_block_size_512_kernel<true>, dim3(1), dim3(256), 0, stream,
        topk_ids.data_ptr<int32_t>(),
        sorted_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(),
        num_post.data_ptr<int32_t>(),
        N, num_experts, block_size, padded_aligned);
  } else {
    fast_align_block_size_512_kernel<false><<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        sorted_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(),
        num_post.data_ptr<int32_t>(),
        N, num_experts, block_size, padded_aligned);
  }
  return {sorted_ids, expert_ids, num_post};
}

std::tuple<torch::Tensor, torch::Tensor> launch_sigmoid_bias_topk(
    torch::Tensor logits,
    torch::Tensor bias,
    int topk,
    double routed_scale,
    bool bias_on_logits,
    c10::optional<torch::Tensor> is_padding,
    bool use_pdl) {
  const int M = (int)logits.size(0);
  const int E = (int)logits.size(1);
  TORCH_CHECK(E <= 512 && topk > 0 && topk <= 16);
  auto f_opts = torch::TensorOptions().dtype(torch::kFloat32).device(logits.device());
  auto i_opts = torch::TensorOptions().dtype(torch::kInt32).device(logits.device());
  auto topk_weights = torch::empty({M, topk}, f_opts);
  auto topk_ids = torch::empty({M, topk}, i_opts);
  if (M == 0) return {topk_weights, topk_ids};

  const int64_t lstride = logits.stride(0);
  const bool has_pad = is_padding.has_value() && is_padding->defined();
  const bool* pad_ptr = has_pad ? is_padding->data_ptr<bool>() : nullptr;
  const float rscale = static_cast<float>(routed_scale);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());

  auto dispatch = [&]<bool PDL, bool BOL, bool PAD>() {
    if constexpr (PDL) {
      launch_with_pdl(
          sigmoid_bias_topk_512_kernel<true, BOL, PAD>, dim3(M), dim3(128), 0, stream,
          logits.data_ptr<float>(), bias.data_ptr<float>(),
          topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
          pad_ptr, lstride, rscale, E, topk);
    } else {
      sigmoid_bias_topk_512_kernel<false, BOL, PAD><<<M, 128, 0, stream>>>(
          logits.data_ptr<float>(), bias.data_ptr<float>(),
          topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
          pad_ptr, lstride, rscale, E, topk);
    }
  };

  if (use_pdl) {
    if (bias_on_logits) {
      if (has_pad) dispatch.template operator()<true, true, true>();
      else dispatch.template operator()<true, true, false>();
    } else {
      if (has_pad) dispatch.template operator()<true, false, true>();
      else dispatch.template operator()<true, false, false>();
    }
  } else {
    if (bias_on_logits) {
      if (has_pad) dispatch.template operator()<false, true, true>();
      else dispatch.template operator()<false, true, false>();
    } else {
      if (has_pad) dispatch.template operator()<false, false, true>();
      else dispatch.template operator()<false, false, false>();
    }
  }
  return {topk_weights, topk_ids};
}

std::tuple<torch::Tensor, torch::Tensor> launch_cake_window_slots(
    torch::Tensor state_indices,
    torch::Tensor num_accepted,
    int64_t null_block_id,
    bool use_pdl) {
  auto si = state_indices.contiguous();
  auto na = num_accepted.contiguous();
  const int B = (int)si.size(0);
  const int W = (int)si.size(1);
  auto opts = torch::TensorOptions().dtype(torch::kInt32).device(si.device());
  auto snapshot_slots = torch::empty({B, W}, opts);
  auto read_slots = torch::empty({B}, opts);
  if (B == 0) return {snapshot_slots, read_slots};

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(si.device().index());
  const bool si64 = (si.scalar_type() == torch::kInt64);
  const bool na64 = (na.scalar_type() == torch::kInt64);

  auto go = [&]<typename TIdx, typename TAcc>() {
    if (use_pdl) {
      launch_with_pdl(
          cake_window_slots_kernel<true, TIdx, TAcc>, dim3(1), dim3(64), 0, stream,
          si.data_ptr<TIdx>(), na.data_ptr<TAcc>(),
          snapshot_slots.data_ptr<int32_t>(), read_slots.data_ptr<int32_t>(),
          null_block_id, B, W);
    } else {
      cake_window_slots_kernel<false, TIdx, TAcc><<<1, 64, 0, stream>>>(
          si.data_ptr<TIdx>(), na.data_ptr<TAcc>(),
          snapshot_slots.data_ptr<int32_t>(), read_slots.data_ptr<int32_t>(),
          null_block_id, B, W);
    }
  };
  if (si64 && na64) go.template operator()<int64_t, int64_t>();
  else if (si64 && !na64) go.template operator()<int64_t, int32_t>();
  else if (!si64 && na64) go.template operator()<int32_t, int64_t>();
  else go.template operator()<int32_t, int32_t>();

  return {snapshot_slots, read_slots};
}


// =============================================================================
// 5. 1-Warp PDL RMSNormGated (group_size=64, activation="silu", BF16 x/z/y)
//    Replaces Triton layer_norm_fwd_kernel on all 32 GDP layers/step!
//    Pre-loads weight + strided z and computes silu(z) BEFORE griddepcontrol.wait!
// =============================================================================
template <bool PDL, bool NORM_BEFORE_GATE, typename TW>
__global__ void __launch_bounds__(32)
rms_norm_gated_bf16_g64_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const TW* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int64_t x_row_stride,
    int64_t z_row_stride,
    int64_t y_row_stride,
    int64_t w_group_stride,
    int num_groups,
    float eps) {
  const int blk = blockIdx.x;
  const int m = blk / num_groups;
  const int g = blk - m * num_groups;
  const int lane = threadIdx.x;  // 0..31 -> 2 elements per lane (64 total!)
  const int col = g * 64 + lane * 2;
  const int w_col = (int)(g * w_group_stride) + lane * 2;

  // Pre-load constant weight AND strided gate z (already ready from wqkv_gate!) BEFORE PDL wait!
  float w0, w1;
  if constexpr (std::is_same_v<TW, __nv_bfloat16>) {
    const __nv_bfloat162 wv = *reinterpret_cast<const __nv_bfloat162*>(w + w_col);
    w0 = __bfloat162float(wv.x);
    w1 = __bfloat162float(wv.y);
  } else {
    const float2 wv = *reinterpret_cast<const float2*>(w + w_col);
    w0 = wv.x;
    w1 = wv.y;
  }

  float gz0 = 1.0f, gz1 = 1.0f;
  if (z != nullptr) {
    const __nv_bfloat162 zv = *reinterpret_cast<const __nv_bfloat162*>(z + (int64_t)m * z_row_stride + col);
    const float z0 = __bfloat162float(zv.x);
    const float z1 = __bfloat162float(zv.y);
    gz0 = z0 / (1.0f + expf(-z0));
    gz1 = z1 / (1.0f + expf(-z1));
  }

  if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  }

  const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(x + (int64_t)m * x_row_stride + col);
  float x0 = __bfloat162float(xv.x);
  float x1 = __bfloat162float(xv.y);

  if constexpr (!NORM_BEFORE_GATE) {
    if (z != nullptr) {
      x0 *= gz0;
      x1 *= gz1;
    }
  }

  float sq = x0 * x0 + x1 * x1;
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, mask);
  }
  const float rstd = rsqrtf(sq * (1.0f / 64.0f) + eps);

  float o0 = x0 * rstd * w0;
  float o1 = x1 * rstd * w1;
  if constexpr (NORM_BEFORE_GATE) {
    if (z != nullptr) {
      o0 *= gz0;
      o1 *= gz1;
    }
  }

  *reinterpret_cast<__nv_bfloat162*>(y + (int64_t)m * y_row_stride + col) = __floats2bfloat162_rn(o0, o1);

  if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  }
}


// 8-warp packed variant for M > 8 (e.g. C=16 M=48: 144 CTAs instead of 1152 on TP=1, 72 instead of 576 on TP=2!)
template <bool NORM_BEFORE_GATE, typename TW>
__global__ void __launch_bounds__(256)
rms_norm_gated_bf16_g64_packed8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const TW* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int64_t x_row_stride,
    int64_t z_row_stride,
    int64_t y_row_stride,
    int64_t w_group_stride,
    int num_groups,
    int total_blks,
    float eps) {
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 8 + warp_in_cta;
  if (blk >= total_blks) return;
  const int m = blk / num_groups;
  const int g = blk - m * num_groups;
  const int col = g * 64 + lane * 2;
  const int w_col = (int)(g * w_group_stride) + lane * 2;

  float w0, w1;
  if constexpr (std::is_same_v<TW, __nv_bfloat16>) {
    const __nv_bfloat162 wv = *reinterpret_cast<const __nv_bfloat162*>(w + w_col);
    w0 = __bfloat162float(wv.x);
    w1 = __bfloat162float(wv.y);
  } else {
    const float2 wv = *reinterpret_cast<const float2*>(w + w_col);
    w0 = wv.x;
    w1 = wv.y;
  }

  float gz0 = 1.0f, gz1 = 1.0f;
  if (z != nullptr) {
    const __nv_bfloat162 zv = *reinterpret_cast<const __nv_bfloat162*>(z + (int64_t)m * z_row_stride + col);
    const float z0 = __bfloat162float(zv.x);
    const float z1 = __bfloat162float(zv.y);
    gz0 = z0 / (1.0f + expf(-z0));
    gz1 = z1 / (1.0f + expf(-z1));
  }

  const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(x + (int64_t)m * x_row_stride + col);
  float x0 = __bfloat162float(xv.x);
  float x1 = __bfloat162float(xv.y);

  if constexpr (!NORM_BEFORE_GATE) {
    if (z != nullptr) {
      x0 *= gz0;
      x1 *= gz1;
    }
  }

  float sq = x0 * x0 + x1 * x1;
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, mask);
  }
  const float rstd = rsqrtf(sq * (1.0f / 64.0f) + eps);

  float o0 = x0 * rstd * w0;
  float o1 = x1 * rstd * w1;
  if constexpr (NORM_BEFORE_GATE) {
    if (z != nullptr) {
      o0 *= gz0;
      o1 *= gz1;
    }
  }
  *reinterpret_cast<__nv_bfloat162*>(y + (int64_t)m * y_row_stride + col) = __floats2bfloat162_rn(o0, o1);
}

torch::Tensor launch_rms_norm_gated_bf16_g64(
    torch::Tensor x,
    c10::optional<torch::Tensor> z_opt,
    torch::Tensor w,
    double eps,
    bool norm_before_gate,
    bool use_pdl) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1);
  const int M = (int)x.size(0);
  const int D = (int)x.size(1);
  TORCH_CHECK((D % 64) == 0);
  const int num_groups = D / 64;
  auto y = torch::empty({M, D}, x.options());
  if (M == 0) return y;

  const __nv_bfloat16* zp = nullptr;
  int64_t z_row_stride = 0;
  if (z_opt.has_value()) {
    const auto& z = *z_opt;
    TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.dim() == 2 && z.stride(1) == 1);
    zp = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr());
    z_row_stride = z.stride(0);
  }
  const int64_t w_group_stride = (w.numel() == D) ? 64 : 0;
  const int total_blks = M * num_groups;
  const bool use_packed8 = (M > 8);
  const bool do_pdl = use_pdl && !use_packed8 && (total_blks <= 256);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  const int64_t xs = x.stride(0), ys = y.stride(0);
  const float eps_f = (float)eps;

  auto go = [&]<bool PDL, bool NBG, typename TW>(const TW* wp) {
    if (use_packed8) {
      const int grid8 = (total_blks + 7) / 8;
      rms_norm_gated_bf16_g64_packed8_kernel<NBG, TW><<<grid8, 256, 0, stream>>>(
          xp, zp, wp, yp, xs, z_row_stride, ys, w_group_stride, num_groups, total_blks, eps_f);
    } else if constexpr (PDL) {
      launch_with_pdl(rms_norm_gated_bf16_g64_kernel<true, NBG, TW>, dim3(total_blks), dim3(32), 0, stream,
                      xp, zp, wp, yp, xs, z_row_stride, ys, w_group_stride, num_groups, eps_f);
    } else {
      rms_norm_gated_bf16_g64_kernel<false, NBG, TW><<<total_blks, 32, 0, stream>>>(
          xp, zp, wp, yp, xs, z_row_stride, ys, w_group_stride, num_groups, eps_f);
    }
  };

  if (w.scalar_type() == torch::kBFloat16) {
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    if (do_pdl) {
      if (norm_before_gate) go.template operator()<true, true, __nv_bfloat16>(wp);
      else go.template operator()<true, false, __nv_bfloat16>(wp);
    } else {
      if (norm_before_gate) go.template operator()<false, true, __nv_bfloat16>(wp);
      else go.template operator()<false, false, __nv_bfloat16>(wp);
    }
  } else {
    TORCH_CHECK(w.scalar_type() == torch::kFloat32);
    const auto* wp = w.data_ptr<float>();
    if (do_pdl) {
      if (norm_before_gate) go.template operator()<true, true, float>(wp);
      else go.template operator()<true, false, float>(wp);
    } else {
      if (norm_before_gate) go.template operator()<false, true, float>(wp);
      else go.template operator()<false, false, float>(wp);
    }
  }
  return y;
}

// =============================================================================
// 6. 6-Warp Coalesced uint4 PDL LayerNorm (D=3072 BF16, 10 Sparse MLA layers/step)
//    Pre-loads weight + bias BEFORE griddepcontrol.wait!
// =============================================================================
template <bool PDL>
__global__ void __launch_bounds__(192)
layernorm_bf16_3072_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    int64_t x_row_stride,
    int64_t y_row_stride,
    float eps) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;  // 0..191 -> 16 BF16 elements (2 uint4) per thread = 3072!
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c = tid * 16;

  // Pre-load constant weight & bias BEFORE PDL wait!
  const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(w + c));
  const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(w + c + 8));
  const uint4 bv0 = __ldg(reinterpret_cast<const uint4*>(b + c));
  const uint4 bv1 = __ldg(reinterpret_cast<const uint4*>(b + c + 8));

  if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  }

  const uint4 xv0 = *reinterpret_cast<const uint4*>(x + (int64_t)m * x_row_stride + c);
  const uint4 xv1 = *reinterpret_cast<const uint4*>(x + (int64_t)m * x_row_stride + c + 8);

  auto unpack8 = [](uint4 v, float (&out)[8]) {
    const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[2 * i] = __uint_as_float((ww[i] & 0xFFFFu) << 16);
      out[2 * i + 1] = __uint_as_float(ww[i] & 0xFFFF0000u);
    }
  };
  float xf0[8], xf1[8];
  unpack8(xv0, xf0);
  unpack8(xv1, xf1);

  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += xf0[i] + xf1[i];
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, mask);

  __shared__ float s_buf[6];
  if (lane == 0) s_buf[warp] = sum;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int wp = 0; wp < 6; ++wp) tot += s_buf[wp];
  const float mean = tot * (1.0f / 3072.0f);

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xf0[i] -= mean;
    xf1[i] -= mean;
    sq = fmaf(xf0[i], xf0[i], sq);
    sq = fmaf(xf1[i], xf1[i], sq);
  }
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
  if (lane == 0) s_buf[warp] = sq;
  __syncthreads();
  float vtot = 0.0f;
#pragma unroll
  for (int wp = 0; wp < 6; ++wp) vtot += s_buf[wp];
  const float rstd = rsqrtf(vtot * (1.0f / 3072.0f) + eps);

  float wf0[8], wf1[8], bf0[8], bf1[8];
  unpack8(wv0, wf0); unpack8(wv1, wf1);
  unpack8(bv0, bf0); unpack8(bv1, bf1);

  auto pack8 = [](const float (&in)[8]) -> uint4 {
    uint4 out;
    uint32_t* ww = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 p = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
      ww[i] = *reinterpret_cast<uint32_t*>(&p);
    }
    return out;
  };
  float o0[8], o1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o0[i] = fmaf(xf0[i] * rstd, wf0[i], bf0[i]);
    o1[i] = fmaf(xf1[i] * rstd, wf1[i], bf1[i]);
  }

  *reinterpret_cast<uint4*>(y + (int64_t)m * y_row_stride + c) = pack8(o0);
  *reinterpret_cast<uint4*>(y + (int64_t)m * y_row_stride + c + 8) = pack8(o1);

  if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  }
}

torch::Tensor launch_layernorm_bf16_3072(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor b,
    double eps,
    bool use_pdl) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.size(1) == 3072 && x.stride(1) == 1);
  TORCH_CHECK(w.is_cuda() && b.is_cuda() && w.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16);
  const int M = (int)x.size(0);
  auto y = torch::empty({M, 3072}, x.options());
  if (M == 0) return y;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  const auto* bp = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  const bool do_pdl = use_pdl && (M <= 16);
  if (do_pdl) {
    launch_with_pdl(layernorm_bf16_3072_kernel<true>, dim3(M), dim3(192), 0, stream,
                    xp, wp, bp, yp, x.stride(0), y.stride(0), (float)eps);
  } else {
    layernorm_bf16_3072_kernel<false><<<M, 192, 0, stream>>>(
        xp, wp, bp, yp, x.stride(0), y.stride(0), (float)eps);
  }
  return y;
}


// =============================================================================
// 7. Vectorized 8-elem/thread (2x float4 -> uint4) PDL Split-K Reduce
//    Replaces b12x scalar 2-byte-store WeightOnlySplitKReduce (~96 calls/step!)
//    8x fewer CTAs, 8x fewer load/store ops, hardware PDL!
// =============================================================================
template <bool PDL, int SLICES>
__global__ void __launch_bounds__(256)
splitk_reduce_f32_to_bf16_kernel(
    const float4* __restrict__ partials,
    uint4* __restrict__ output,
    int64_t size8,
    int slices_dyn) {
  const int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  }
  if (idx < size8) {
    const int64_t stride4 = size8 * 2;
    const int64_t base4 = idx * 2;
    float4 a0 = partials[base4];
    float4 a1 = partials[base4 + 1];
    if constexpr (SLICES > 0) {
#pragma unroll
      for (int s = 1; s < SLICES; ++s) {
        const float4 b0 = partials[(int64_t)s * stride4 + base4];
        const float4 b1 = partials[(int64_t)s * stride4 + base4 + 1];
        a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
        a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
      }
    } else {
      for (int s = 1; s < slices_dyn; ++s) {
        const float4 b0 = partials[(int64_t)s * stride4 + base4];
        const float4 b1 = partials[(int64_t)s * stride4 + base4 + 1];
        a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
        a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
      }
    }
    uint4 out_v;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(a0.x, a0.y);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(a0.z, a0.w);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(a1.x, a1.y);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(a1.z, a1.w);
    out_v.x = *reinterpret_cast<uint32_t*>(&p0);
    out_v.y = *reinterpret_cast<uint32_t*>(&p1);
    out_v.z = *reinterpret_cast<uint32_t*>(&p2);
    out_v.w = *reinterpret_cast<uint32_t*>(&p3);
    output[idx] = out_v;
  }
  if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  }
}

template <bool PDL, int SLICES>
__global__ void __launch_bounds__(64)
splitk_reduce_vec4_b64_kernel(
    const float4* __restrict__ partials,
    uint2* __restrict__ output,
    int64_t size4,
    int slices_dyn) {
  const int64_t idx = (int64_t)blockIdx.x * 64 + threadIdx.x;
  if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  }
  if (idx < size4) {
    float4 a = partials[idx];
    if constexpr (SLICES > 0) {
#pragma unroll
      for (int s = 1; s < SLICES; ++s) {
        const float4 b = partials[(int64_t)s * size4 + idx];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      }
    } else {
      for (int s = 1; s < slices_dyn; ++s) {
        const float4 b = partials[(int64_t)s * size4 + idx];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      }
    }
    uint2 out_v;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
    out_v.x = *reinterpret_cast<uint32_t*>(&p0);
    out_v.y = *reinterpret_cast<uint32_t*>(&p1);
    output[idx] = out_v;
  }
  if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  }
}

void launch_splitk_reduce_f32_to_bf16(
    torch::Tensor partials,
    torch::Tensor output,
    int64_t m,
    int64_t n,
    int64_t slices,
    bool use_pdl) {
  const int64_t size = m * n;
  if (size == 0) return;
  TORCH_CHECK((size & 3) == 0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(output.device().index());
  const auto* pp = reinterpret_cast<const float4*>(partials.data_ptr());

  // Use vec8 block=256 for large slices==2 tensors; use vec4 block=64 for slices>=4 & small tensors (higher SM wave parallelism!)
  if (slices == 2 && (size & 7) == 0) {  // v19: vec8_b256 wins all slices==2 (5 CTAs vs 36 CTAs @ M=3 N=3072!)
    const int64_t size8 = size >> 3;
    const int grid = (int)((size8 + 255) >> 8);
    const bool do_pdl = use_pdl && (grid <= 128);
    auto* op = reinterpret_cast<uint4*>(output.data_ptr());
    if (do_pdl) {
      launch_with_pdl(splitk_reduce_f32_to_bf16_kernel<true, 2>, dim3(grid), dim3(256), 0, stream, pp, op, size8, 2);
    } else {
      splitk_reduce_f32_to_bf16_kernel<false, 2><<<grid, 256, 0, stream>>>(pp, op, size8, 2);
    }
    return;
  }

  const int64_t size4 = size >> 2;
  const int grid = (int)((size4 + 63) >> 6);
  const bool do_pdl = use_pdl && (grid <= 256);
  auto* op4 = reinterpret_cast<uint2*>(output.data_ptr());
  auto go4 = [&]<bool PDL, int S>() {
    if constexpr (PDL) {
      launch_with_pdl(splitk_reduce_vec4_b64_kernel<true, S>, dim3(grid), dim3(64), 0, stream, pp, op4, size4, (int)slices);
    } else {
      splitk_reduce_vec4_b64_kernel<false, S><<<grid, 64, 0, stream>>>(pp, op4, size4, (int)slices);
    }
  };
  if (do_pdl) {
    if (slices == 2) go4.template operator()<true, 2>();
    else if (slices == 4) go4.template operator()<true, 4>();
    else if (slices == 8) go4.template operator()<true, 8>();
    else go4.template operator()<true, 0>();
  } else {
    if (slices == 2) go4.template operator()<false, 2>();
    else if (slices == 4) go4.template operator()<false, 4>();
    else if (slices == 8) go4.template operator()<false, 8>();
    else go4.template operator()<false, 0>();
  }
}

}  // namespace sm120_fast_ops

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("humming_mul_sum", &sm120_fast_ops::launch_humming_mul_sum,
        py::arg("inputs"), py::arg("topk_weights"), py::arg("topk_ids"), py::arg("outputs"), py::arg("use_pdl") = true);
  m.def("fast_align_block_size", &sm120_fast_ops::launch_fast_align_block_size,
        py::arg("topk_ids"), py::arg("block_size"), py::arg("num_experts"), py::arg("use_pdl") = true);
  m.def("sigmoid_bias_topk", &sm120_fast_ops::launch_sigmoid_bias_topk,
        py::arg("logits"), py::arg("bias"), py::arg("topk"), py::arg("routed_scale"),
        py::arg("bias_on_logits"), py::arg("is_padding") = py::none(), py::arg("use_pdl") = true);
  m.def("cake_window_slots", &sm120_fast_ops::launch_cake_window_slots,
        py::arg("state_indices"), py::arg("num_accepted"), py::arg("null_block_id"), py::arg("use_pdl") = true);
  m.def("rms_norm_gated_bf16_g64", &sm120_fast_ops::launch_rms_norm_gated_bf16_g64,
        py::arg("x"), py::arg("z"), py::arg("w"), py::arg("eps"), py::arg("norm_before_gate") = false, py::arg("use_pdl") = true);
  m.def("layernorm_bf16_3072", &sm120_fast_ops::launch_layernorm_bf16_3072,
        py::arg("x"), py::arg("w"), py::arg("b"), py::arg("eps"), py::arg("use_pdl") = true);
  m.def("splitk_reduce_f32_to_bf16", &sm120_fast_ops::launch_splitk_reduce_f32_to_bf16,
        py::arg("partials"), py::arg("output"), py::arg("m"), py::arg("n"), py::arg("slices"), py::arg("use_pdl") = true);
}
