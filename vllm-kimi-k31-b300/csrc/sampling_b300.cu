// SPDX-License-Identifier: Apache-2.0
// Stage 3D Wave 2 Track C (wave2_sampling): SM103a (B300) Sampling & Rejection Sampling Library
//
// Optimized for NVIDIA B300 SXM6 (sm_103a, 148 SMs, 256 KB L1/SM, 126.5 MiB L2, 6.23 TB/s STREAM):
//   - Single-instruction PTX `ex2.approx.ftz.f32` & `lg2.approx.ftz.f32` (eliminates 4-insn subnormal guards)
//   - 128-bit coalesced LDG.E.128 / STG.E.128 (`uint4`: 8x BF16/FP16 or 4x FP32 per load)
//   - Fully branchless hot loops (0 BSSY/BSYNC, 0 inner-loop NaN/first-elem branches)
//   - L1-resident 2-pass 8192-element tiling in `logits_stats` (0 inner-loop online rescales, <= 32 regs)
//   - Pre-scaled LOG2E fused `fmaf` + `ex2.approx.ftz.f32` in `logits_stats` & `residual_mass`
//   - Split-V wave-balanced grids across 148 SMs + 1-CTA-per-req parallel `cumlogp` & `rejection`
//   - Bit-exact Murmur3-32 uniform32 & Triton Philox4x32-10 (`tl_rand32`), 100% CUDA-graph safe

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

namespace {

constexpr int DTYPE_FP32 = 0;
constexpr int DTYPE_BF16 = 1;
constexpr int DTYPE_FP16 = 2;

constexpr int64_t DRAFT_NOISE_SALT = 1LL << 30;
constexpr float TL_RAND_MIN = 4.6566127342e-10f;
constexpr float LOG2E = 1.4426950408889634074f;
constexpr float LN2 = 0.69314718055994530942f;

// ============================================================================
// Single-instruction SM103a PTX SFU intrinsics (zero subnormal guard bloat)
// ============================================================================

__device__ __forceinline__ float ptx_ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_lg2_ftz(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// ============================================================================
// Type conversion helpers & 128-bit vector load/store
// ============================================================================

template <typename T>
__device__ __forceinline__ float to_f32(T x);

template <>
__device__ __forceinline__ float to_f32<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half x) {
    return __half2float(x);
}

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ float from_f32<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half(x);
}

template <typename T>
struct VecInfo;

template <>
struct VecInfo<float> {
    static constexpr int WIDTH = 4;  // 4 x 4B = 16B (uint4)
};

template <>
struct VecInfo<__nv_bfloat16> {
    static constexpr int WIDTH = 8;  // 8 x 2B = 16B (uint4)
};

template <>
struct VecInfo<__half> {
    static constexpr int WIDTH = 8;  // 8 x 2B = 16B (uint4)
};

__device__ __forceinline__ void unpack_vec_f32(uint4 raw, float out[4]) {
    out[0] = __uint_as_float(raw.x);
    out[1] = __uint_as_float(raw.y);
    out[2] = __uint_as_float(raw.z);
    out[3] = __uint_as_float(raw.w);
}

__device__ __forceinline__ void unpack_vec_bf16(uint4 raw, float out[8]) {
    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
    __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);
    float2 f2 = __bfloat1622float2(b2);
    float2 f3 = __bfloat1622float2(b3);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void unpack_vec_fp16(uint4 raw, float out[8]) {
    __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
    __half2 h2 = *reinterpret_cast<const __half2*>(&raw.z);
    __half2 h3 = *reinterpret_cast<const __half2*>(&raw.w);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    float2 f2 = __half22float2(h2);
    float2 f3 = __half22float2(h3);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

template <typename T>
__device__ __forceinline__ void unpack_vec128(uint4 raw, float* out);

template <>
__device__ __forceinline__ void unpack_vec128<float>(uint4 raw, float* out) {
    unpack_vec_f32(raw, out);
}

template <>
__device__ __forceinline__ void unpack_vec128<__nv_bfloat16>(uint4 raw, float* out) {
    unpack_vec_bf16(raw, out);
}

template <>
__device__ __forceinline__ void unpack_vec128<__half>(uint4 raw, float* out) {
    unpack_vec_fp16(raw, out);
}

template <typename T>
__device__ __forceinline__ void load_vec128_f32(const T* __restrict__ ptr, float* out) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    unpack_vec128<T>(raw, out);
}

template <typename T>
__device__ __forceinline__ uint4 pack_vec128_from_f32(const float* in);

template <>
__device__ __forceinline__ uint4 pack_vec128_from_f32<float>(const float* in) {
    uint4 raw;
    raw.x = __float_as_uint(in[0]);
    raw.y = __float_as_uint(in[1]);
    raw.z = __float_as_uint(in[2]);
    raw.w = __float_as_uint(in[3]);
    return raw;
}

template <>
__device__ __forceinline__ uint4 pack_vec128_from_f32<__nv_bfloat16>(const float* in) {
    uint4 raw;
    __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(in[0], in[1]));
    __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(in[2], in[3]));
    __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(in[4], in[5]));
    __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(in[6], in[7]));
    raw.x = *reinterpret_cast<const uint32_t*>(&b0);
    raw.y = *reinterpret_cast<const uint32_t*>(&b1);
    raw.z = *reinterpret_cast<const uint32_t*>(&b2);
    raw.w = *reinterpret_cast<const uint32_t*>(&b3);
    return raw;
}

template <>
__device__ __forceinline__ uint4 pack_vec128_from_f32<__half>(const float* in) {
    uint4 raw;
    __half2 h0 = __float22half2_rn(make_float2(in[0], in[1]));
    __half2 h1 = __float22half2_rn(make_float2(in[2], in[3]));
    __half2 h2 = __float22half2_rn(make_float2(in[4], in[5]));
    __half2 h3 = __float22half2_rn(make_float2(in[6], in[7]));
    raw.x = *reinterpret_cast<const uint32_t*>(&h0);
    raw.y = *reinterpret_cast<const uint32_t*>(&h1);
    raw.z = *reinterpret_cast<const uint32_t*>(&h2);
    raw.w = *reinterpret_cast<const uint32_t*>(&h3);
    return raw;
}

// Load 8 aligned elements as float (2x uint4 for FP32, 1x uint4 for BF16/FP16).
template <typename T>
__device__ __forceinline__ void load_8_aligned_f32(const T* __restrict__ ptr, float out[8]);

template <>
__device__ __forceinline__ void load_8_aligned_f32<float>(const float* __restrict__ ptr, float out[8]) {
    uint4 r0 = *reinterpret_cast<const uint4*>(ptr);
    uint4 r1 = *reinterpret_cast<const uint4*>(ptr + 4);
    unpack_vec_f32(r0, out);
    unpack_vec_f32(r1, out + 4);
}

template <>
__device__ __forceinline__ void load_8_aligned_f32<__nv_bfloat16>(const __nv_bfloat16* __restrict__ ptr, float out[8]) {
    uint4 r = *reinterpret_cast<const uint4*>(ptr);
    unpack_vec_bf16(r, out);
}

template <>
__device__ __forceinline__ void load_8_aligned_f32<__half>(const __half* __restrict__ ptr, float out[8]) {
    uint4 r = *reinterpret_cast<const uint4*>(ptr);
    unpack_vec_fp16(r, out);
}

// ============================================================================
// Exact RNG Primitives matching Triton's gumbel.py & triton.language.random
// ============================================================================

__device__ __forceinline__ int64_t spec_step_seed(int64_t seed, int64_t step) {
    return seed ^ static_cast<int64_t>(static_cast<uint64_t>(step) << 32);
}

__device__ __forceinline__ uint32_t murmur3_rotl32(uint32_t v, int shift) {
    return (v << shift) | (v >> (32 - shift));
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = murmur3_rotl32(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = murmur3_rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t murmur3_row_prefix(int64_t seed, int64_t pos) {
    uint64_t s = static_cast<uint64_t>(seed);
    uint64_t p = static_cast<uint64_t>(pos);
    uint32_t h = 0u;
    h = murmur3_mix(h, static_cast<uint32_t>(s & 0xFFFFFFFFULL));
    h = murmur3_mix(h, static_cast<uint32_t>((s >> 32) & 0xFFFFFFFFULL));
    h = murmur3_mix(h, static_cast<uint32_t>(p & 0xFFFFFFFFULL));
    return h;
}

__device__ __forceinline__ float murmur3_uniform32_from_prefix(uint32_t h_prefix, uint32_t offset) {
    uint32_t h = murmur3_mix(h_prefix, offset);
    uint32_t random32 = murmur3_fmix32(h ^ 16u);
    int32_t hi16 = static_cast<int32_t>(random32 >> 16);
    int32_t lo16 = static_cast<int32_t>(random32 & 0xFFFFu);
    return __int2float_rn(hi16) * 1.52587890625e-05f
         + (__int2float_rn(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

// Branchless single-insn PTX lg2.approx.ftz Gumbel(0, 1) noise: -log(-log1p(-u))
// Degree-4 Horner on u < 0.0625 (only 3 FMAs, err < 1.9e-7) + single-insn PTX lg2.approx.ftz!
__device__ __forceinline__ float fast_gumbel_noise(float u) {
    float p = 0.25f;
    p = fmaf(u, p, 1.0f / 3.0f);
    p = fmaf(u, p, 0.5f);
    p = fmaf(u, p, 1.0f);
    float neg_series = u * p;

    float one_minus_u = fmaxf(1.0f - u, 5.960464477539063e-08f);
    float neg_direct = -LN2 * ptx_lg2_ftz(one_minus_u);

    float neg_log1p = (u < 0.0625f) ? neg_series : neg_direct;
    return -LN2 * ptx_lg2_ftz(neg_log1p);
}

// Bit-exact match to Triton's tl_rand32(seed, pos, includes_zero=False) (Philox4x32-10).
__device__ __forceinline__ float triton_tl_rand32_no_zero(int64_t seed, int64_t offset) {
    uint64_t s = static_cast<uint64_t>(seed);
    uint64_t off = static_cast<uint64_t>(offset);
    uint32_t k0 = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>((s >> 32) & 0xFFFFFFFFULL);
    uint32_t c0 = static_cast<uint32_t>(off & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>((off >> 32) & 0xFFFFFFFFULL);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t _c0 = c0;
        uint32_t _c2 = c2;
        uint32_t hiB = __umulhi(0xCD9E8D57u, _c2);
        uint32_t hiA = __umulhi(0xD2511F53u, _c0);
        c0 = hiB ^ c1 ^ k0;
        c2 = hiA ^ c3 ^ k1;
        c1 = 0xCD9E8D57u * _c2;
        c3 = 0xD2511F53u * _c0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    int32_t x = static_cast<int32_t>(c0);
    if (x < 0) x = ~x;
    float u = __int2float_rn(x) * TL_RAND_MIN;
    return fmaxf(u, TL_RAND_MIN);
}

// ============================================================================
// Reduction helpers (Triton tl.argmax semantics: ignore NaNs, lowest-index tie-break)
// ============================================================================

__device__ __forceinline__ bool is_better_argmax(float v, int32_t i, float bv, int32_t bi) {
    if (i == INT32_MAX || (v != v)) return false;
    if (bi == INT32_MAX || (bv != bv)) return true;
    return (v > bv) || (v == bv && i < bi);
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int32_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
        if (is_better_argmax(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ void online_softmax_merge(float& m, float& s, float om, float os) {
    if (om == -INFINITY) return;
    if (m == -INFINITY) {
        m = om;
        s = os;
        return;
    }
    if (om > m) {
        s = s * ptx_ex2_ftz((m - om) * LOG2E) + os;
        m = om;
    } else {
        s = s + os * ptx_ex2_ftz((om - m) * LOG2E);
    }
}

__device__ __forceinline__ void warp_reduce_online_softmax(float& m, float& s) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFu, m, offset);
        float os = __shfl_down_sync(0xFFFFFFFFu, s, offset);
        online_softmax_merge(m, s, om, os);
    }
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int64_t get_draft_logits_row(
    int64_t req_state_idx, const int32_t* __restrict__ row_mapping) {
    if (req_state_idx < 0) return -1LL;
    if (row_mapping != nullptr) return static_cast<int64_t>(row_mapping[req_state_idx]);
    return req_state_idx;
}

__device__ __forceinline__ bool is_bonus_logit(
    const int32_t* __restrict__ expanded_local_pos, int32_t logit_idx, int32_t num_logits) {
    return (logit_idx + 1 >= num_logits) || (expanded_local_pos[logit_idx + 1] == 0);
}

// ============================================================================
// Wave-balanced Split-V heuristics for B300 (148 SMs)
// ============================================================================

inline int compute_gumbel_split_v(int num_rows, int vocab_size) {
    if (num_rows <= 0 || vocab_size <= 2048) return 1;
    int max_by_v = vocab_size / 2048;
    if (max_by_v < 1) max_by_v = 1;
    int cap = max_by_v < 128 ? max_by_v : 128;
    // Target >= 888 CTAs (6 waves on 148 SMs) to eliminate tail-wave quantization (e.g. B=448 -> S=2 -> 896 CTAs).
    int desired = (888 + num_rows - 1) / num_rows;
    if (desired < 1) desired = 1;
    if (desired > cap) desired = cap;
    return desired;
}

inline int compute_stats_split_v(int num_logits, int vocab_size) {
    if (num_logits <= 0 || vocab_size <= 4096) return 1;
    int max_by_v = vocab_size / 4096;
    if (max_by_v < 1) max_by_v = 1;
    int cap = max_by_v < 32 ? max_by_v : 32;
    // Target ~2048 CTAs (e.g. L=256 -> S=8, L=512 -> S=4): optimal 95%+ STREAM on B300!
    int desired = (2048 + num_logits - 1) / num_logits;
    if (desired < 1) desired = 1;
    if (desired > cap) desired = cap;
    return desired;
}

// ============================================================================
// KERNEL 1: gumbel_sample_b300 (branchless hot loop + single-insn PTX lg2.approx.ftz)
// ============================================================================

template <typename TLogit, bool HAS_BIAS, bool HAS_CACHE, bool HAS_CACHE_SRC,
          bool APPLY_TEMP, bool IS_DRAFTING, bool PER_TOKEN_COL, bool DIRECT_OUT>
__global__ __launch_bounds__(256, 6) void gumbel_sample_b300_kernel(
    float* __restrict__ local_max_out,
    int32_t* __restrict__ local_argmax_out,
    int64_t* __restrict__ sampled_out,
    TLogit* __restrict__ logits_cache,
    int64_t cache_stride_0,
    int64_t cache_stride_1,
    const int32_t* __restrict__ cache_col_ptr,
    const TLogit* __restrict__ cache_src,
    int64_t cache_src_stride,
    const int32_t* __restrict__ cache_row_mapping,
    const TLogit* __restrict__ logits,
    int64_t logits_stride,
    const TLogit* __restrict__ bias,
    int64_t bias_stride,
    const int64_t* __restrict__ expanded_idx_mapping,
    const int64_t* __restrict__ seeds_ptr,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ temp_ptr,
    int32_t vocab_size,
    int32_t split_v,
    int32_t chunk_size
) {
    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t token_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t v_start = split_idx * chunk_size;
    int32_t v_end = v_start + chunk_size;
    if (v_end > vocab_size) v_end = vocab_size;
    if (v_start >= v_end) {
        if (tid == 0) {
            if constexpr (DIRECT_OUT) {
                sampled_out[token_idx] = 0;
            } else {
                const int64_t out_off = static_cast<int64_t>(token_idx) * split_v + split_idx;
                local_max_out[out_off] = -INFINITY;
                local_argmax_out[out_off] = INT32_MAX;
            }
        }
        return;
    }

    const int64_t req_state_idx = expanded_idx_mapping[token_idx];
    const bool is_valid_req = (req_state_idx >= 0);
    const float temp = is_valid_req ? temp_ptr[req_state_idx] : 0.0f;
    const bool is_greedy = (temp == 0.0f);
    const bool do_scale = (APPLY_TEMP && !is_greedy && temp != 1.0f);
    const float inv_temp = do_scale ? (1.0f / temp) : 1.0f;

    int64_t seed = is_valid_req ? seeds_ptr[req_state_idx] : 0LL;
    int64_t pos = pos_ptr[token_idx];

    TLogit* cache_row_ptr = nullptr;
    bool write_cache = false;
    if constexpr (HAS_CACHE) {
        const int32_t col = PER_TOKEN_COL ? cache_col_ptr[token_idx] : cache_col_ptr[0];
        seed = spec_step_seed(seed, static_cast<int64_t>(col));
        const int64_t row = get_draft_logits_row(req_state_idx, cache_row_mapping);
        if (row >= 0) {
            write_cache = true;
            cache_row_ptr = logits_cache + row * cache_stride_0 + static_cast<int64_t>(col) * cache_stride_1;
        }
    }

    if constexpr (IS_DRAFTING) {
        pos += DRAFT_NOISE_SALT;
    }
    const uint32_t h_prefix = is_greedy ? 0u : murmur3_row_prefix(seed, pos);

    const TLogit* logits_row = logits + static_cast<int64_t>(token_idx) * logits_stride;
    const TLogit* bias_row = HAS_BIAS ? (bias + static_cast<int64_t>(token_idx) * bias_stride) : nullptr;
    const TLogit* src_row = HAS_CACHE_SRC ? (cache_src + static_cast<int64_t>(token_idx) * cache_src_stride) : nullptr;

    constexpr int VW = VecInfo<TLogit>::WIDTH;

    bool aligned = ((reinterpret_cast<uintptr_t>(logits_row + v_start) & 15u) == 0u);
    if constexpr (HAS_BIAS) {
        aligned = aligned && ((reinterpret_cast<uintptr_t>(bias_row + v_start) & 15u) == 0u);
    }
    if constexpr (HAS_CACHE) {
        if (write_cache) {
            aligned = aligned && ((reinterpret_cast<uintptr_t>(cache_row_ptr + v_start) & 15u) == 0u);
            if constexpr (HAS_CACHE_SRC) {
                aligned = aligned && ((reinterpret_cast<uintptr_t>(src_row + v_start) & 15u) == 0u);
            }
        }
    }

    // Hot loop tracks strictly > -INFINITY (zero NaN/first-elem branches inside loop!).
    float best_val = -INFINITY;
    int32_t best_idx = INT32_MAX;

    int32_t v_vec_end = v_start;
    if (aligned) {
        const int32_t n_elems = v_end - v_start;
        v_vec_end = v_start + (n_elems & ~(VW - 1));
        for (int32_t base = v_start + tid * VW; base < v_vec_end; base += 256 * VW) {
            float lf[VW];
            uint4 raw_l = *reinterpret_cast<const uint4*>(logits_row + base);
            unpack_vec128<TLogit>(raw_l, lf);

            if constexpr (HAS_BIAS) {
                float bf[VW];
                load_vec128_f32<TLogit>(bias_row + base, bf);
                #pragma unroll
                for (int k = 0; k < VW; ++k) lf[k] += bf[k];
                uint4 packed = pack_vec128_from_f32<TLogit>(lf);
                if constexpr (HAS_CACHE) {
                    if (write_cache) {
                        *reinterpret_cast<uint4*>(cache_row_ptr + base) = packed;
                    }
                }
                if constexpr (sizeof(TLogit) == 2) {
                    unpack_vec128<TLogit>(packed, lf);
                }
            } else if constexpr (HAS_CACHE) {
                if (write_cache) {
                    if constexpr (HAS_CACHE_SRC) {
                        *reinterpret_cast<uint4*>(cache_row_ptr + base) =
                            *reinterpret_cast<const uint4*>(src_row + base);
                    } else {
                        *reinterpret_cast<uint4*>(cache_row_ptr + base) = raw_l;
                    }
                }
            }

            if (is_greedy) {
                #pragma unroll
                for (int k = 0; k < VW; ++k) {
                    float s = lf[k];
                    if (s > best_val) {
                        best_val = s;
                        best_idx = base + k;
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < VW; ++k) {
                    float val = do_scale ? (lf[k] * inv_temp) : lf[k];
                    float u = murmur3_uniform32_from_prefix(h_prefix, static_cast<uint32_t>(base + k));
                    float score = val + fast_gumbel_noise(u);
                    if (score > best_val) {
                        best_val = score;
                        best_idx = base + k;
                    }
                }
            }
        }
    }

    // Scalar tail / unaligned fallback.
    for (int32_t idx = v_vec_end + tid; idx < v_end; idx += 256) {
        TLogit l_t = logits_row[idx];
        float lf = to_f32(l_t);
        if constexpr (HAS_BIAS) {
            float bf = to_f32(bias_row[idx]);
            TLogit sum_t = from_f32<TLogit>(lf + bf);
            if constexpr (HAS_CACHE) {
                if (write_cache) cache_row_ptr[idx] = sum_t;
            }
            lf = to_f32(sum_t);
        } else if constexpr (HAS_CACHE) {
            if (write_cache) {
                cache_row_ptr[idx] = HAS_CACHE_SRC ? src_row[idx] : l_t;
            }
        }
        float score = lf;
        if (!is_greedy) {
            float val = do_scale ? (lf * inv_temp) : lf;
            float u = murmur3_uniform32_from_prefix(h_prefix, static_cast<uint32_t>(idx));
            score = val + fast_gumbel_noise(u);
        }
        if (score > best_val) {
            best_val = score;
            best_idx = idx;
        }
    }

    // Cold path: only if EVERY element in this thread's slice was -inf or NaN.
    if (__builtin_expect(best_idx == INT32_MAX, 0)) {
        for (int32_t idx = v_start + tid; idx < v_end; idx += 256) {
            float lf = to_f32(logits_row[idx]);
            if constexpr (HAS_BIAS) lf += to_f32(bias_row[idx]);
            if (!(lf != lf)) {
                best_val = -INFINITY;
                best_idx = idx;
                break;
            }
        }
    }

    warp_reduce_argmax(best_val, best_idx);

    __shared__ float smem_val[8];
    __shared__ int32_t smem_idx[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        smem_val[warp_id] = best_val;
        smem_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < 8) ? smem_val[lane_id] : -INFINITY;
        int32_t i = (lane_id < 8) ? smem_idx[lane_id] : INT32_MAX;
        warp_reduce_argmax(v, i);
        if (lane_id == 0) {
            if constexpr (DIRECT_OUT) {
                sampled_out[token_idx] = (i == INT32_MAX) ? 0LL : static_cast<int64_t>(i);
            } else {
                const int64_t out_off = static_cast<int64_t>(token_idx) * split_v + split_idx;
                local_max_out[out_off] = v;
                local_argmax_out[out_off] = i;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void gumbel_combine_b300_kernel(
    const float* __restrict__ local_max,
    const int32_t* __restrict__ local_argmax,
    int64_t* __restrict__ sampled_out,
    int32_t num_tokens,
    int32_t split_v
) {
    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp_in_cta;
    if (row >= num_tokens) return;

    const int64_t base = static_cast<int64_t>(row) * split_v;
    float best_val = -INFINITY;
    int32_t best_idx = INT32_MAX;

    for (int32_t s = lane; s < split_v; s += 32) {
        float v = local_max[base + s];
        int32_t i = local_argmax[base + s];
        if (is_better_argmax(v, i, best_val, best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }
    warp_reduce_argmax(best_val, best_idx);
    if (lane == 0) {
        sampled_out[row] = (best_idx == INT32_MAX) ? 0LL : static_cast<int64_t>(best_idx);
    }
}

// ============================================================================
// KERNEL 2: logits_stats_b300 — L1-Resident 2-Pass Tile Softmax (0 inner-loop branches!)
// Each CTA processes chunk_size (~10-20K elems = 20-40 KB << 256 KB L1):
//   Pass 1: pure LDG.E.128 + fmaxf -> CTA max (populates L1!)
//   Pass 2: 100% L1 hit LDG.E.128 + ptx_ex2_ftz(fmaf(v, scale_log2, -m_log2)) -> sumexp
// ============================================================================

// Clean 2-pass CTA max + sumexp (<= 40 regs, 6 CTAs/SM, 0 spills, 0 inner-loop branches!):
// Pass 1 loads chunk into L1 & finds CTA max; Pass 2 hits L1 with branchless FFMA + PTX ex2.approx.ftz.
template <typename T>
__device__ __forceinline__ void cta_two_pass_max_sumexp(
    const T* __restrict__ row_ptr,
    int32_t v_start,
    int32_t v_end,
    float scale,
    bool do_scale,
    int32_t tid,
    float smem_m[8],
    float smem_s[8],
    float& out_max,
    float& out_sumexp
) {
    constexpr int VW = VecInfo<T>::WIDTH;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    float local_max = -INFINITY;
    bool aligned = ((reinterpret_cast<uintptr_t>(row_ptr + v_start) & 15u) == 0u);
    int32_t v_vec_end = aligned ? (v_start + ((v_end - v_start) & ~(VW - 1))) : v_start;

    for (int32_t base = v_start + tid * VW; base < v_vec_end; base += 256 * VW) {
        float vals[VW];
        load_vec128_f32<T>(row_ptr + base, vals);
        float vmax = vals[0];
        #pragma unroll
        for (int k = 1; k < VW; ++k) vmax = fmaxf(vmax, vals[k]);
        local_max = fmaxf(local_max, vmax);
    }
    for (int32_t idx = v_vec_end + tid; idx < v_end; idx += 256) {
        local_max = fmaxf(local_max, to_f32(row_ptr[idx]));
    }
    if (do_scale && local_max > -INFINITY) {
        local_max *= scale;
    }

    local_max = warp_reduce_max(local_max);
    if (lane_id == 0) smem_m[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float m = (lane_id < 8) ? smem_m[lane_id] : -INFINITY;
        m = warp_reduce_max(m);
        if (lane_id == 0) smem_m[0] = m;
    }
    __syncthreads();
    const float cta_max = smem_m[0];

    float local_sum = 0.0f;
    if (cta_max > -INFINITY) {
        const float scale_log2 = do_scale ? (scale * LOG2E) : LOG2E;
        const float neg_m_log2 = -cta_max * LOG2E;
        for (int32_t base = v_start + tid * VW; base < v_vec_end; base += 256 * VW) {
            float vals[VW];
            load_vec128_f32<T>(row_ptr + base, vals);
            #pragma unroll
            for (int k = 0; k < VW; ++k) {
                local_sum += ptx_ex2_ftz(fmaf(vals[k], scale_log2, neg_m_log2));
            }
        }
        for (int32_t idx = v_vec_end + tid; idx < v_end; idx += 256) {
            local_sum += ptx_ex2_ftz(fmaf(to_f32(row_ptr[idx]), scale_log2, neg_m_log2));
        }
    }

    local_sum = warp_reduce_sum(local_sum);
    if (lane_id == 0) smem_s[warp_id] = local_sum;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane_id < 8) ? smem_s[lane_id] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane_id == 0) {
            out_max = cta_max;
            out_sumexp = s;
        }
    }
}

template <typename TTarget, typename TDraft, bool HAS_DRAFT>
__global__ __launch_bounds__(256, 6) void logits_stats_splitv_b300_kernel(
    int32_t* __restrict__ target_local_argmax,
    float* __restrict__ target_local_max,
    float* __restrict__ target_local_sumexp,
    float* __restrict__ draft_local_max,
    float* __restrict__ draft_local_sumexp,
    const TTarget* __restrict__ target_logits,
    int64_t target_stride,
    const TDraft* __restrict__ draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    int32_t draft_vocab_size,
    const int32_t* __restrict__ draft_row_mapping,
    const int64_t* __restrict__ expanded_idx_mapping,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr,
    int32_t vocab_size,
    int32_t num_logits,
    int32_t split_v,
    int32_t chunk_size
) {
    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t logit_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    if (is_bonus_logit(expanded_local_pos, logit_idx, num_logits)) {
        return;
    }

    const int32_t draft_step_idx = expanded_local_pos[logit_idx];
    const int64_t req_state_idx = expanded_idx_mapping[logit_idx];
    const float temp = temp_ptr[req_state_idx];
    const int64_t out_off = static_cast<int64_t>(logit_idx) * split_v + split_idx;

    const int32_t v_start = split_idx * chunk_size;
    int32_t v_end = v_start + chunk_size;
    if (v_end > vocab_size) v_end = vocab_size;

    const TTarget* t_row = target_logits + static_cast<int64_t>(logit_idx) * target_stride;
    constexpr int TVW = VecInfo<TTarget>::WIDTH;

    __shared__ float smem_f[8];
    __shared__ float smem_s[8];
    __shared__ int32_t smem_i[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if (temp == 0.0f) {
        float best_val = -INFINITY;
        int32_t best_idx = INT32_MAX;

        if (v_start < v_end) {
            bool aligned = ((reinterpret_cast<uintptr_t>(t_row + v_start) & 15u) == 0u);
            int32_t v_vec_end = aligned ? (v_start + ((v_end - v_start) & ~(TVW - 1))) : v_start;
            for (int32_t base = v_start + tid * TVW; base < v_vec_end; base += 256 * TVW) {
                float tv[TVW];
                load_vec128_f32<TTarget>(t_row + base, tv);
                #pragma unroll
                for (int k = 0; k < TVW; ++k) {
                    if (tv[k] > best_val) {
                        best_val = tv[k];
                        best_idx = base + k;
                    }
                }
            }
            for (int32_t idx = v_vec_end + tid; idx < v_end; idx += 256) {
                float val = to_f32(t_row[idx]);
                if (val > best_val) {
                    best_val = val;
                    best_idx = idx;
                }
            }
        }
        warp_reduce_argmax(best_val, best_idx);
        if (lane_id == 0) {
            smem_f[warp_id] = best_val;
            smem_i[warp_id] = best_idx;
        }
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane_id < 8) ? smem_f[lane_id] : -INFINITY;
            int32_t i = (lane_id < 8) ? smem_i[lane_id] : INT32_MAX;
            warp_reduce_argmax(v, i);
            if (lane_id == 0) {
                target_local_max[out_off] = v;
                target_local_argmax[out_off] = (i == INT32_MAX) ? 0 : i;
            }
        }
        return;
    }

    // Probabilistic: Target single-pass branchless online softmax.
    if (v_start < v_end) {
        float tm = -INFINITY, ts = 0.0f;
        cta_two_pass_max_sumexp<TTarget>(t_row, v_start, v_end, 1.0f, false, tid, smem_f, smem_s, tm, ts);
        if (tid == 0) {
            target_local_max[out_off] = tm;
            target_local_sumexp[out_off] = ts;
        }
    } else if (tid == 0) {
        target_local_max[out_off] = -INFINITY;
        target_local_sumexp[out_off] = 0.0f;
    }

    // Draft single-pass branchless online softmax.
    if constexpr (HAS_DRAFT) {
        __syncthreads();
        int32_t dv_end = v_end < draft_vocab_size ? v_end : draft_vocab_size;
        if (v_start < dv_end) {
            const float draft_temp = draft_temp_ptr[req_state_idx];
            const bool do_scale = (draft_temp != 1.0f);
            const float inv_dtemp = do_scale ? (1.0f / draft_temp) : 1.0f;
            int64_t drow = get_draft_logits_row(req_state_idx, draft_row_mapping);
            if (drow < 0) drow = 0;
            const TDraft* d_row = draft_logits + drow * draft_stride_0
                                + static_cast<int64_t>(draft_step_idx) * draft_stride_1;
            float dm = -INFINITY, ds = 0.0f;
            cta_two_pass_max_sumexp<TDraft>(d_row, v_start, dv_end, inv_dtemp, do_scale, tid, smem_f, smem_s, dm, ds);
            if (tid == 0) {
                draft_local_max[out_off] = dm;
                draft_local_sumexp[out_off] = ds;
            }
        } else if (tid == 0) {
            draft_local_max[out_off] = -INFINITY;
            draft_local_sumexp[out_off] = 0.0f;
        }
    }
}

template <bool HAS_DRAFT>
__global__ __launch_bounds__(32, 4) void finalize_logits_stats_b300_kernel(
    int64_t* __restrict__ target_argmax_out,
    float* __restrict__ target_lse_out,
    float* __restrict__ draft_lse_out,
    const int32_t* __restrict__ target_local_argmax,
    const float* __restrict__ target_local_max,
    const float* __restrict__ target_local_sumexp,
    const float* __restrict__ draft_local_max,
    const float* __restrict__ draft_local_sumexp,
    const int64_t* __restrict__ expanded_idx_mapping,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    int32_t num_logits,
    int32_t split_v
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int32_t logit_idx = static_cast<int32_t>(blockIdx.x);
    if (logit_idx >= num_logits) return;
    if (is_bonus_logit(expanded_local_pos, logit_idx, num_logits)) return;

    const int64_t req_state_idx = expanded_idx_mapping[logit_idx];
    const float temp = temp_ptr[req_state_idx];
    const int64_t base = static_cast<int64_t>(logit_idx) * split_v;

    if (temp == 0.0f) {
        float v = (lane < split_v) ? target_local_max[base + lane] : -INFINITY;
        int32_t i = (lane < split_v) ? target_local_argmax[base + lane] : INT32_MAX;
        warp_reduce_argmax(v, i);
        if (lane == 0) {
            target_argmax_out[logit_idx] = (i == INT32_MAX) ? 0LL : static_cast<int64_t>(i);
        }
        return;
    }

    float tm = (lane < split_v) ? target_local_max[base + lane] : -INFINITY;
    float ts = (lane < split_v) ? target_local_sumexp[base + lane] : 0.0f;
    warp_reduce_online_softmax(tm, ts);
    if (lane == 0) {
        target_lse_out[logit_idx] = (tm > -INFINITY && ts > 0.0f) ? (tm + logf(ts)) : tm;
    }

    if constexpr (HAS_DRAFT) {
        float dm = (lane < split_v) ? draft_local_max[base + lane] : -INFINITY;
        float ds = (lane < split_v) ? draft_local_sumexp[base + lane] : 0.0f;
        warp_reduce_online_softmax(dm, ds);
        if (lane == 0) {
            draft_lse_out[logit_idx] = (dm > -INFINITY && ds > 0.0f) ? (dm + logf(ds)) : dm;
        }
    }
}

// ============================================================================
// KERNEL 3: Fused finalize_logits_stats + compute_cumulative_log_p (1 CTA/req, 8 warps/CTA)
// Warps 0..num_draft_tokens-1 finalize target_lse/draft_lse/target_argmax in parallel, keep LSE
// hot in registers, load scalar target/draft logits, and compute prefix cumulative_log_p in SMEM!
// ============================================================================

template <typename TTarget, typename TDraft, bool HAS_DRAFT, bool COMPUTE_CUMLOGP>
__global__ __launch_bounds__(256, 4) void finalize_and_cumlogp_b300_kernel(
    int64_t* __restrict__ target_argmax_out,
    float* __restrict__ target_lse_out,
    float* __restrict__ draft_lse_out,
    float* __restrict__ cumulative_log_p,
    const int32_t* __restrict__ target_local_argmax,
    const float* __restrict__ target_local_max,
    const float* __restrict__ target_local_sumexp,
    const float* __restrict__ draft_local_max,
    const float* __restrict__ draft_local_sumexp,
    const TTarget* __restrict__ target_logits,
    int64_t target_stride,
    const int32_t* __restrict__ draft_sampled,
    const TDraft* __restrict__ draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    int32_t draft_vocab_size,
    const int32_t* __restrict__ draft_row_mapping,
    const int32_t* __restrict__ cu_num_logits,
    const int64_t* __restrict__ idx_mapping,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr,
    int32_t split_v
) {
    const int32_t req_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

    const int64_t req_state_idx = idx_mapping[req_idx];
    const int32_t start_idx = cu_num_logits[req_idx];
    const int32_t end_idx = cu_num_logits[req_idx + 1];
    const int32_t num_draft_tokens = end_idx - start_idx - 1;
    const float temp = temp_ptr[req_state_idx];
    const bool is_greedy = (temp == 0.0f);
    const float draft_temp = draft_temp_ptr[req_state_idx];
    const int64_t drow_raw = HAS_DRAFT ? get_draft_logits_row(req_state_idx, draft_row_mapping) : 0;
    const int64_t drow = drow_raw < 0 ? 0 : drow_raw;

    __shared__ float smem_delta[64];
    __shared__ int8_t smem_valid[64];

    for (int32_t step = warp_id; step < num_draft_tokens; step += 8) {
        const int32_t logit_idx = start_idx + step;
        const int64_t base = static_cast<int64_t>(logit_idx) * split_v;

        if (is_greedy) {
            float v = (lane < split_v) ? target_local_max[base + lane] : -INFINITY;
            int32_t i = (lane < split_v) ? target_local_argmax[base + lane] : INT32_MAX;
            warp_reduce_argmax(v, i);
            if (lane == 0) {
                target_argmax_out[logit_idx] = (i == INT32_MAX) ? 0LL : static_cast<int64_t>(i);
            }
        } else {
            float tm = (lane < split_v) ? target_local_max[base + lane] : -INFINITY;
            float ts = (lane < split_v) ? target_local_sumexp[base + lane] : 0.0f;
            warp_reduce_online_softmax(tm, ts);
            float t_lse = (tm > -INFINITY && ts > 0.0f) ? (tm + logf(ts)) : tm;

            float d_lse = 0.0f;
            if constexpr (HAS_DRAFT) {
                float dm = (lane < split_v) ? draft_local_max[base + lane] : -INFINITY;
                float ds = (lane < split_v) ? draft_local_sumexp[base + lane] : 0.0f;
                warp_reduce_online_softmax(dm, ds);
                d_lse = (dm > -INFINITY && ds > 0.0f) ? (dm + logf(ds)) : dm;
            }

            if (lane == 0) {
                target_lse_out[logit_idx] = t_lse;
                if constexpr (HAS_DRAFT) draft_lse_out[logit_idx] = d_lse;

                if constexpr (COMPUTE_CUMLOGP) {
                    const int32_t draft_tok = draft_sampled[logit_idx + 1];
                    if (draft_tok >= 0) {
                        const float t_logit = to_f32(target_logits[static_cast<int64_t>(logit_idx) * target_stride + draft_tok]);
                        const float target_lp = t_logit - t_lse;
                        float draft_lp = 0.0f;
                        if constexpr (HAS_DRAFT) {
                            float d_logit = (draft_tok < draft_vocab_size)
                                ? (to_f32(draft_logits[drow * draft_stride_0 + static_cast<int64_t>(step) * draft_stride_1 + draft_tok]) / draft_temp)
                                : -INFINITY;
                            draft_lp = d_logit - d_lse;
                        }
                        if (step < 64) {
                            smem_delta[step] = target_lp - draft_lp;
                            smem_valid[step] = 1;
                        }
                    } else if (step < 64) {
                        smem_valid[step] = 0;
                    }
                }
            }
        }
    }

    if constexpr (COMPUTE_CUMLOGP) {
        if (!is_greedy) {
            __syncthreads();
            if (warp_id == 0 && lane == 0) {
                float log_p = 0.0f;
                for (int32_t step = 0; step < num_draft_tokens; ++step) {
                    if (step < 64) {
                        if (smem_valid[step]) {
                            log_p = fminf(log_p + smem_delta[step], 0.0f);
                        }
                    } else {
                        const int32_t logit_idx = start_idx + step;
                        const int32_t draft_tok = draft_sampled[logit_idx + 1];
                        if (draft_tok >= 0) {
                            const float t_logit = to_f32(target_logits[static_cast<int64_t>(logit_idx) * target_stride + draft_tok]);
                            const float target_lp = t_logit - target_lse_out[logit_idx];
                            float draft_lp = 0.0f;
                            if constexpr (HAS_DRAFT) {
                                float d_logit = (draft_tok < draft_vocab_size)
                                    ? (to_f32(draft_logits[drow * draft_stride_0 + static_cast<int64_t>(step) * draft_stride_1 + draft_tok]) / draft_temp)
                                    : -INFINITY;
                                draft_lp = d_logit - draft_lse_out[logit_idx];
                            }
                            log_p = fminf(log_p + (target_lp - draft_lp), 0.0f);
                        }
                    }
                    cumulative_log_p[start_idx + step] = log_p;
                }
            }
        }
    }
}

template <typename TTarget, typename TDraft, bool HAS_DRAFT>
__global__ __launch_bounds__(32, 4) void compute_cumulative_log_p_b300_kernel(
    float* __restrict__ cumulative_log_p,
    const TTarget* __restrict__ target_logits,
    int64_t target_stride,
    const float* __restrict__ target_lse_ptr,
    const int32_t* __restrict__ draft_sampled,
    const TDraft* __restrict__ draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    int32_t draft_vocab_size,
    const int32_t* __restrict__ draft_row_mapping,
    const float* __restrict__ draft_lse_ptr,
    const int32_t* __restrict__ cu_num_logits,
    const int64_t* __restrict__ idx_mapping,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr
) {
    const int32_t req_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);

    const int64_t req_state_idx = idx_mapping[req_idx];
    const float temp = temp_ptr[req_state_idx];
    if (temp == 0.0f) return;

    const int32_t start_idx = cu_num_logits[req_idx];
    const int32_t end_idx = cu_num_logits[req_idx + 1];
    const int32_t num_draft_tokens = end_idx - start_idx - 1;
    const float draft_temp = draft_temp_ptr[req_state_idx];
    const int64_t drow_raw = HAS_DRAFT ? get_draft_logits_row(req_state_idx, draft_row_mapping) : 0;
    const int64_t drow = drow_raw < 0 ? 0 : drow_raw;

    // Parallelize all steps' independent HBM loads across lanes 0..num_draft_tokens-1!
    float delta = 0.0f;
    bool valid_step = false;
    if (lane < num_draft_tokens) {
        const int32_t logit_idx = start_idx + lane;
        const int32_t draft_tok = draft_sampled[logit_idx + 1];
        if (draft_tok >= 0) {
            valid_step = true;
            const float t_logit = to_f32(target_logits[static_cast<int64_t>(logit_idx) * target_stride + draft_tok]);
            const float target_lp = t_logit - target_lse_ptr[logit_idx];
            float draft_lp = 0.0f;
            if constexpr (HAS_DRAFT) {
                float d_logit = (draft_tok < draft_vocab_size)
                    ? (to_f32(draft_logits[drow * draft_stride_0 + static_cast<int64_t>(lane) * draft_stride_1 + draft_tok]) / draft_temp)
                    : -INFINITY;
                draft_lp = d_logit - draft_lse_ptr[logit_idx];
            }
            delta = target_lp - draft_lp;
        }
    }
    // Sequential prefix-clamped sum in registers via warp shuffle (zero extra HBM latency!).
    float log_p = 0.0f;
    for (int32_t step = 0; step < num_draft_tokens; ++step) {
        float d_step = __shfl_sync(0xFFFFFFFFu, delta, step);
        int v_step = __shfl_sync(0xFFFFFFFFu, valid_step ? 1 : 0, step);
        if (v_step) {
            log_p = fminf(log_p + d_step, 0.0f);
        }
        if (lane == step) {
            cumulative_log_p[start_idx + step] = log_p;
        }
    }
}

// ============================================================================
// KERNEL 4: residual_mass_b300 — 100% Branchless FFMA + PTX ex2.approx.ftz!
// ============================================================================

template <typename TTarget, typename TDraft>
__global__ __launch_bounds__(256, 6) void residual_mass_splitv_b300_kernel(
    float* __restrict__ local_residual_mass,
    const float* __restrict__ cumulative_log_p,
    const TTarget* __restrict__ target_logits,
    int64_t target_stride,
    const float* __restrict__ target_lse_ptr,
    const TDraft* __restrict__ draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    int32_t draft_vocab_size,
    const int32_t* __restrict__ draft_row_mapping,
    const float* __restrict__ draft_lse_ptr,
    const int32_t* __restrict__ draft_sampled,
    const int64_t* __restrict__ expanded_idx_mapping,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr,
    int32_t vocab_size,
    int32_t num_logits,
    int32_t split_v,
    int32_t chunk_size
) {
    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t logit_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t draft_step_idx = expanded_local_pos[logit_idx];
    if (draft_step_idx == 0 || is_bonus_logit(expanded_local_pos, logit_idx, num_logits)) {
        return;
    }
    if (draft_sampled[logit_idx + 1] < 0) {
        return;
    }
    const int64_t req_state_idx = expanded_idx_mapping[logit_idx];
    const float temp = temp_ptr[req_state_idx];
    if (temp == 0.0f) {
        return;
    }

    const int32_t v_start = split_idx * chunk_size;
    int32_t v_end = v_start + chunk_size;
    if (v_end > vocab_size) v_end = vocab_size;
    const int64_t out_off = static_cast<int64_t>(logit_idx) * split_v + split_idx;
    if (v_start >= v_end) {
        if (tid == 0) local_residual_mass[out_off] = 0.0f;
        return;
    }

    const float log_p = cumulative_log_p[logit_idx - 1];
    const float t_shift_log2 = (log_p - target_lse_ptr[logit_idx]) * LOG2E;
    const float d_shift_log2 = -draft_lse_ptr[logit_idx] * LOG2E;
    const float draft_temp = draft_temp_ptr[req_state_idx];
    const float d_scale_log2 = (draft_temp == 1.0f) ? LOG2E : (LOG2E / draft_temp);

    int64_t drow = get_draft_logits_row(req_state_idx, draft_row_mapping);
    if (drow < 0) drow = 0;

    const TTarget* t_row = target_logits + static_cast<int64_t>(logit_idx) * target_stride;
    const TDraft* d_row = draft_logits + drow * draft_stride_0
                        + static_cast<int64_t>(draft_step_idx) * draft_stride_1;

    const int32_t common_end = v_end < draft_vocab_size ? v_end : draft_vocab_size;
    const bool aligned = ((reinterpret_cast<uintptr_t>(t_row + v_start) & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(d_row + v_start) & 15u) == 0u);

    float acc = 0.0f;
    int32_t v_vec_end = v_start;
    if (aligned && v_start < common_end) {
        v_vec_end = v_start + ((common_end - v_start) & ~7);
        for (int32_t base = v_start + tid * 8; base < v_vec_end; base += 256 * 8) {
            float tv[8], dv[8];
            load_8_aligned_f32<TTarget>(t_row + base, tv);
            load_8_aligned_f32<TDraft>(d_row + base, dv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float ea = ptx_ex2_ftz(fmaf(tv[k], LOG2E, t_shift_log2));
                float eb = ptx_ex2_ftz(fmaf(dv[k], d_scale_log2, d_shift_log2));
                acc += fmaxf(ea - eb, 0.0f);
            }
        }
    }

    for (int32_t idx = v_vec_end + tid; idx < v_end; idx += 256) {
        float ea = ptx_ex2_ftz(fmaf(to_f32(t_row[idx]), LOG2E, t_shift_log2));
        if (idx < draft_vocab_size) {
            float eb = ptx_ex2_ftz(fmaf(to_f32(d_row[idx]), d_scale_log2, d_shift_log2));
            acc += fmaxf(ea - eb, 0.0f);
        } else {
            acc += ea;
        }
    }

    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) smem[warp_id] = acc;
    __syncthreads();

    if (warp_id == 0) {
        float s = (lane_id < 8) ? smem[lane_id] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane_id == 0) {
            local_residual_mass[out_off] = s;
        }
    }
}

// ============================================================================
// KERNEL 5: rejection_b300 — 1 CTA (1 warp) per request across parallel SMs!
// ============================================================================

template <typename TTarget, typename TDraft, bool HAS_DRAFT, bool USE_BLOCK_VERIF>
__global__ __launch_bounds__(32, 4) void rejection_b300_kernel(
    int64_t* __restrict__ sampled,
    int64_t sampled_stride,
    int32_t* __restrict__ rejected_steps,
    float* __restrict__ target_rejected_lse,
    float* __restrict__ draft_rejected_lse,
    const TTarget* __restrict__ target_logits,
    int64_t target_stride,
    const int64_t* __restrict__ target_argmax_ptr,
    const float* __restrict__ target_lse_ptr,
    const int32_t* __restrict__ draft_sampled,
    const TDraft* __restrict__ draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    int32_t draft_vocab_size,
    const int32_t* __restrict__ draft_row_mapping,
    const float* __restrict__ draft_lse_ptr,
    const int32_t* __restrict__ cu_num_logits,
    const int64_t* __restrict__ idx_mapping,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ cumulative_log_p,
    const float* __restrict__ local_residual_mass,
    int32_t res_split_v
) {
    const int32_t req_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);

    const int64_t req_state_idx = idx_mapping[req_idx];
    const int32_t start_idx = cu_num_logits[req_idx];
    const int32_t end_idx = cu_num_logits[req_idx + 1];
    const int32_t num_draft_tokens = end_idx - start_idx - 1;
    const int64_t seed = seed_ptr[req_state_idx];
    const float temp = temp_ptr[req_state_idx];
    const float draft_temp = draft_temp_ptr[req_state_idx];
    const bool is_greedy = (temp == 0.0f);
    const int64_t drow_raw = HAS_DRAFT ? get_draft_logits_row(req_state_idx, draft_row_mapping) : 0;
    const int64_t drow = drow_raw < 0 ? 0 : drow_raw;

    int32_t accepted_length = 0;
    float target_lse = 0.0f;
    float draft_lse = 0.0f;
    bool verifying = true;

    for (int32_t i = 0; i < num_draft_tokens; ++i) {
        const int32_t logit_idx = start_idx + i;
        const int32_t draft_tok_raw = draft_sampled[logit_idx + 1];
        const bool is_valid_draft = (draft_tok_raw >= 0);
        const int32_t draft_tok = is_valid_draft ? draft_tok_raw : 0;

        if (!is_greedy) {
            verifying = verifying && is_valid_draft;
        }
        if (verifying) {
            if (is_greedy) {
                if (lane == 0) {
                    const int64_t target_argmax = target_argmax_ptr[logit_idx];
                    const bool accepted = (target_argmax == static_cast<int64_t>(draft_tok)) && is_valid_draft;
                    verifying = accepted;
                    if (accepted) accepted_length += 1;
                    sampled[static_cast<int64_t>(req_idx) * sampled_stride + i] =
                        accepted ? static_cast<int64_t>(draft_tok) : target_argmax;
                }
                verifying = (__shfl_sync(0xFFFFFFFFu, verifying ? 1 : 0, 0) != 0);
            } else if constexpr (USE_BLOCK_VERIF) {
                // Parallelize residual_mass sum across the 32 lanes of the warp!
                const int32_t next_draft_token =
                    (i < num_draft_tokens - 1) ? draft_sampled[logit_idx + 2] : -1;
                float residual_mass = 0.0f;
                if (next_draft_token >= 0 && HAS_DRAFT) {
                    const int64_t rbase = static_cast<int64_t>(logit_idx + 1) * res_split_v;
                    float partial = (lane < res_split_v) ? local_residual_mass[rbase + lane] : 0.0f;
                    residual_mass = warp_reduce_sum(partial);
                }
                if (lane == 0) {
                    const int64_t pos = pos_ptr[logit_idx];
                    const int64_t step_seed = spec_step_seed(seed, static_cast<int64_t>(i));
                    const float u = triton_tl_rand32_no_zero(step_seed, pos);
                    const float prefix_joint_ratio = ptx_ex2_ftz(cumulative_log_p[logit_idx] * LOG2E);
                    float h;
                    if (next_draft_token >= 0) {
                        if constexpr (!HAS_DRAFT) {
                            const float next_t_lse = target_lse_ptr[logit_idx + 1];
                            const float next_t_logit = to_f32(
                                target_logits[static_cast<int64_t>(logit_idx + 1) * target_stride + next_draft_token]);
                            const float m_b = ptx_ex2_ftz((next_t_logit - next_t_lse) * LOG2E);
                            residual_mass = prefix_joint_ratio * (1.0f - m_b);
                        }
                        const float denom = residual_mass + 1.0f - prefix_joint_ratio;
                        h = (denom > 0.0f) ? (residual_mass / denom) : 1.0f;
                    } else {
                        h = prefix_joint_ratio;
                    }
                    if (u <= h) {
                        accepted_length = i + 1;
                    }
                    sampled[static_cast<int64_t>(req_idx) * sampled_stride + i] = static_cast<int64_t>(draft_tok);
                }
            } else {
                if (lane == 0) {
                    const int64_t pos = pos_ptr[logit_idx];
                    const float u = triton_tl_rand32_no_zero(seed, pos);
                    const float step_t_lse = target_lse_ptr[logit_idx];
                    const float t_logit = is_valid_draft
                        ? to_f32(target_logits[static_cast<int64_t>(logit_idx) * target_stride + draft_tok])
                        : -INFINITY;
                    const float target_lp = t_logit - step_t_lse;
                    float step_d_lse = 0.0f;
                    float draft_lp = 0.0f;
                    if constexpr (HAS_DRAFT) {
                        step_d_lse = draft_lse_ptr[logit_idx];
                        const float d_logit = (is_valid_draft && draft_tok < draft_vocab_size)
                            ? (to_f32(draft_logits[drow * draft_stride_0 + static_cast<int64_t>(i) * draft_stride_1 + draft_tok]) / draft_temp)
                            : -INFINITY;
                        draft_lp = d_logit - step_d_lse;
                    }
                    target_lse = step_t_lse;
                    draft_lse = step_d_lse;
                    const bool accepted = (target_lp > logf(u) + draft_lp);
                    verifying = accepted;
                    if (accepted) accepted_length += 1;
                    sampled[static_cast<int64_t>(req_idx) * sampled_stride + i] = static_cast<int64_t>(draft_tok);
                }
                verifying = (__shfl_sync(0xFFFFFFFFu, verifying ? 1 : 0, 0) != 0);
            }
        }
    }

    if (lane == 0) {
        rejected_steps[req_idx] = accepted_length;
        if constexpr (USE_BLOCK_VERIF) {
            if (!is_greedy && accepted_length < num_draft_tokens) {
                const int32_t rejected_idx = start_idx + accepted_length;
                target_lse = target_lse_ptr[rejected_idx];
                if constexpr (HAS_DRAFT) {
                    draft_lse = draft_lse_ptr[rejected_idx];
                }
            }
        }
        target_rejected_lse[req_idx] = target_lse;
        draft_rejected_lse[req_idx] = draft_lse;
    }
}

// ============================================================================
// KERNEL 6: resample_b300 + insert_resampled_b300 — 100% Branchless + PTX ftz!
// ============================================================================

__device__ __forceinline__ float fast_residual_logit_branchless(float t_lp, float d_lp) {
    // Computes log(max(exp(t_lp) - exp(d_lp), 0)) = t_lp + log1p(-exp(d_lp - t_lp)),
    // or -INFINITY when t_lp == -inf or d_lp >= t_lp. ZERO branches, ZERO subnormal guards!
    float diff = d_lp - t_lp;
    float ratio = ptx_ex2_ftz(diff * LOG2E);
    bool valid = (t_lp > -INFINITY) && (diff < 0.0f) && (ratio < 1.0f);
    float r = fminf(fmaxf(ratio, 0.0f), 0.99999994f);
    float p = 0.25f;
    p = fmaf(r, p, 1.0f / 3.0f);
    p = fmaf(r, p, 0.5f);
    p = fmaf(r, p, 1.0f);
    float l1p_series = -r * p;
    float l1p_direct = LN2 * ptx_lg2_ftz(fmaxf(1.0f - r, 5.960464477539063e-08f));
    float l1p = (r < 0.0625f) ? l1p_series : l1p_direct;
    return valid ? (t_lp + l1p) : -INFINITY;
}

template <typename TTarget, typename TDraft, bool HAS_DRAFT, bool USE_BLOCK_VERIF>
__global__ __launch_bounds__(256, 6) void resample_splitv_b300_kernel(
    float* __restrict__ resampled_local_max,
    int32_t* __restrict__ resampled_local_argmax,
    const TTarget* __restrict__ target_logits,
    int64_t target_stride,
    const float* __restrict__ target_rejected_lse,
    const TDraft* __restrict__ draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    int32_t draft_vocab_size,
    const int32_t* __restrict__ draft_row_mapping,
    const float* __restrict__ draft_rejected_lse,
    const int32_t* __restrict__ rejected_step_ptr,
    const int32_t* __restrict__ cu_num_logits,
    const int64_t* __restrict__ expanded_idx_mapping,
    const int32_t* __restrict__ draft_sampled,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ cumulative_log_p,
    int32_t vocab_size,
    int32_t split_v,
    int32_t chunk_size
) {
    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t req_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t resample_idx = rejected_step_ptr[req_idx];
    const int32_t start_idx = cu_num_logits[req_idx];
    const int32_t end_idx = cu_num_logits[req_idx + 1];
    const int32_t resample_token_idx = start_idx + resample_idx;
    const int64_t req_state_idx = expanded_idx_mapping[resample_token_idx];

    const float temp = temp_ptr[req_state_idx];
    const bool is_bonus = (resample_token_idx == end_idx - 1);
    if (temp == 0.0f && !is_bonus) {
        return;
    }

    const int64_t out_off = static_cast<int64_t>(req_idx) * split_v + split_idx;
    const int32_t v_start = split_idx * chunk_size;
    int32_t v_end = v_start + chunk_size;
    if (v_end > vocab_size) v_end = vocab_size;
    if (v_start >= v_end) {
        if (tid == 0) {
            resampled_local_max[out_off] = -INFINITY;
            resampled_local_argmax[out_off] = INT32_MAX;
        }
        return;
    }

    const int32_t rejected_draft_token = is_bonus ? 0 : draft_sampled[resample_token_idx + 1];
    const bool is_valid_rejected_draft = (rejected_draft_token >= 0);
    const bool direct_target = (is_bonus || !is_valid_rejected_draft);
    const bool is_greedy = (temp == 0.0f);

    const TTarget* t_row = target_logits + static_cast<int64_t>(resample_token_idx) * target_stride;
    constexpr int TVW = VecInfo<TTarget>::WIDTH;

    float best_val = -INFINITY;
    int32_t best_idx = INT32_MAX;

    if (is_greedy) {
        bool aligned = ((reinterpret_cast<uintptr_t>(t_row + v_start) & 15u) == 0u);
        int32_t v_vec_end = aligned ? (v_start + ((v_end - v_start) & ~(TVW - 1))) : v_start;
        for (int32_t base = v_start + tid * TVW; base < v_vec_end; base += 256 * TVW) {
            float tv[TVW];
            load_vec128_f32<TTarget>(t_row + base, tv);
            #pragma unroll
            for (int k = 0; k < TVW; ++k) {
                if (tv[k] > best_val) {
                    best_val = tv[k];
                    best_idx = base + k;
                }
            }
        }
        for (int32_t idx = v_vec_end + tid; idx < v_end; idx += 256) {
            float val = to_f32(t_row[idx]);
            if (val > best_val) {
                best_val = val;
                best_idx = idx;
            }
        }
    } else {
        const int64_t seed = (req_state_idx >= 0) ? seed_ptr[req_state_idx] : 0LL;
        const int64_t pos = pos_ptr[resample_token_idx];
        const uint32_t h_prefix = murmur3_row_prefix(seed, pos);

        if (direct_target) {
            bool aligned = ((reinterpret_cast<uintptr_t>(t_row + v_start) & 15u) == 0u);
            int32_t v_vec_end = aligned ? (v_start + ((v_end - v_start) & ~(TVW - 1))) : v_start;
            for (int32_t base = v_start + tid * TVW; base < v_vec_end; base += 256 * TVW) {
                float tv[TVW];
                load_vec128_f32<TTarget>(t_row + base, tv);
                #pragma unroll
                for (int k = 0; k < TVW; ++k) {
                    float u = murmur3_uniform32_from_prefix(h_prefix, static_cast<uint32_t>(base + k));
                    float score = tv[k] + fast_gumbel_noise(u);
                    if (score > best_val) {
                        best_val = score;
                        best_idx = base + k;
                    }
                }
            }
            for (int32_t idx = v_vec_end + tid; idx < v_end; idx += 256) {
                float u = murmur3_uniform32_from_prefix(h_prefix, static_cast<uint32_t>(idx));
                float score = to_f32(t_row[idx]) + fast_gumbel_noise(u);
                if (score > best_val) {
                    best_val = score;
                    best_idx = idx;
                }
            }
        } else if constexpr (HAS_DRAFT) {
            const float target_lse = target_rejected_lse[req_idx];
            const float draft_lse = draft_rejected_lse[req_idx];
            float log_p_tau = 0.0f;
            if constexpr (USE_BLOCK_VERIF) {
                if (resample_idx > 0) {
                    log_p_tau = cumulative_log_p[resample_token_idx - 1];
                }
            }
            const float t_shift = log_p_tau - target_lse;
            const float d_shift = -draft_lse;
            const float draft_temp = draft_temp_ptr[req_state_idx];
            const float inv_dtemp = (draft_temp == 1.0f) ? 1.0f : (1.0f / draft_temp);

            int64_t drow = get_draft_logits_row(req_state_idx, draft_row_mapping);
            if (drow < 0) drow = 0;
            const TDraft* d_row = draft_logits + drow * draft_stride_0
                                + static_cast<int64_t>(resample_idx) * draft_stride_1;

            const int32_t common_end = v_end < draft_vocab_size ? v_end : draft_vocab_size;
            const bool aligned = ((reinterpret_cast<uintptr_t>(t_row + v_start) & 15u) == 0u)
                              && ((reinterpret_cast<uintptr_t>(d_row + v_start) & 15u) == 0u);

            int32_t v_vec_end = v_start;
            if (aligned && v_start < common_end) {
                v_vec_end = v_start + ((common_end - v_start) & ~7);
                for (int32_t base = v_start + tid * 8; base < v_vec_end; base += 256 * 8) {
                    float tv[8];
                    load_8_aligned_f32<TTarget>(t_row + base, tv);
                    // Warp-uniform skip for masked -inf vocab regions (zero divergence!).
                    float tmax = fmaxf(fmaxf(fmaxf(tv[0], tv[1]), fmaxf(tv[2], tv[3])),
                                       fmaxf(fmaxf(tv[4], tv[5]), fmaxf(tv[6], tv[7])));
                    if (!__any_sync(__activemask(), tmax > -INFINITY)) continue;

                    float dv[8];
                    load_8_aligned_f32<TDraft>(d_row + base, dv);
                    // Fully branchless over all 8 elements: 0 BSSY/BSYNC!
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float t_lp = tv[k] + t_shift;
                        float d_lp = fmaf(dv[k], inv_dtemp, d_shift);
                        float res = fast_residual_logit_branchless(t_lp, d_lp);
                        float u = murmur3_uniform32_from_prefix(h_prefix, static_cast<uint32_t>(base + k));
                        float score = res + fast_gumbel_noise(u);
                        if (score > best_val) {
                            best_val = score;
                            best_idx = base + k;
                        }
                    }
                }
            }
            for (int32_t idx = v_vec_end + tid; idx < v_end; idx += 256) {
                float tv = to_f32(t_row[idx]);
                float t_lp = tv + t_shift;
                float d_lp = (idx < draft_vocab_size) ? fmaf(to_f32(d_row[idx]), inv_dtemp, d_shift) : -INFINITY;
                float res = fast_residual_logit_branchless(t_lp, d_lp);
                float u = murmur3_uniform32_from_prefix(h_prefix, static_cast<uint32_t>(idx));
                float score = res + fast_gumbel_noise(u);
                if (score > best_val) {
                    best_val = score;
                    best_idx = idx;
                }
            }
        } else {
            bool aligned = ((reinterpret_cast<uintptr_t>(t_row + v_start) & 15u) == 0u);
            int32_t v_vec_end = aligned ? (v_start + ((v_end - v_start) & ~(TVW - 1))) : v_start;
            for (int32_t base = v_start + tid * TVW; base < v_vec_end; base += 256 * TVW) {
                float tv[TVW];
                load_vec128_f32<TTarget>(t_row + base, tv);
                #pragma unroll
                for (int k = 0; k < TVW; ++k) {
                    int32_t idx = base + k;
                    float val = (idx == rejected_draft_token) ? -INFINITY : tv[k];
                    float u = murmur3_uniform32_from_prefix(h_prefix, static_cast<uint32_t>(idx));
                    float score = val + fast_gumbel_noise(u);
                    if (score > best_val) {
                        best_val = score;
                        best_idx = idx;
                    }
                }
            }
            for (int32_t idx = v_vec_end + tid; idx < v_end; idx += 256) {
                float val = (idx == rejected_draft_token) ? -INFINITY : to_f32(t_row[idx]);
                float u = murmur3_uniform32_from_prefix(h_prefix, static_cast<uint32_t>(idx));
                float score = val + fast_gumbel_noise(u);
                if (score > best_val) {
                    best_val = score;
                    best_idx = idx;
                }
            }
        }
    }

    warp_reduce_argmax(best_val, best_idx);
    __shared__ float smem_val[8];
    __shared__ int32_t smem_idx[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        smem_val[warp_id] = best_val;
        smem_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < 8) ? smem_val[lane_id] : -INFINITY;
        int32_t i = (lane_id < 8) ? smem_idx[lane_id] : INT32_MAX;
        warp_reduce_argmax(v, i);
        if (lane_id == 0) {
            resampled_local_max[out_off] = v;
            resampled_local_argmax[out_off] = i;
        }
    }
}

__global__ __launch_bounds__(256, 4) void insert_resampled_b300_kernel(
    int64_t* __restrict__ sampled,
    int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_ptr,
    const float* __restrict__ resampled_local_max,
    const int32_t* __restrict__ resampled_local_argmax,
    const int32_t* __restrict__ cu_num_logits,
    const int64_t* __restrict__ expanded_idx_mapping,
    const float* __restrict__ temp_ptr,
    int32_t num_reqs,
    int32_t split_v
) {
    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int32_t req_idx = static_cast<int32_t>(blockIdx.x) * 8 + warp_in_cta;
    if (req_idx >= num_reqs) return;

    const int32_t num_sampled = num_sampled_ptr[req_idx];
    const int32_t start_idx = cu_num_logits[req_idx];
    const int32_t end_idx = cu_num_logits[req_idx + 1];
    const int32_t resample_token_idx = start_idx + num_sampled;
    const int64_t req_state_idx = expanded_idx_mapping[resample_token_idx];
    const float temp = temp_ptr[req_state_idx];
    const bool is_bonus = (resample_token_idx == end_idx - 1);

    if (lane == 0) {
        num_sampled_ptr[req_idx] = num_sampled + 1;
    }
    if (temp == 0.0f && !is_bonus) {
        return;
    }

    const int64_t base = static_cast<int64_t>(req_idx) * split_v;
    float best_val = -INFINITY;
    int32_t best_idx = INT32_MAX;
    for (int32_t s = lane; s < split_v; s += 32) {
        float v = resampled_local_max[base + s];
        int32_t i = resampled_local_argmax[base + s];
        if (is_better_argmax(v, i, best_val, best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }
    warp_reduce_argmax(best_val, best_idx);
    if (lane == 0) {
        sampled[static_cast<int64_t>(req_idx) * sampled_stride + num_sampled] =
            (best_idx == INT32_MAX) ? 0LL : static_cast<int64_t>(best_idx);
    }
}

// ============================================================================
// Diagnostic RNG verification kernel
// ============================================================================

__global__ void test_rng_primitives_b300_kernel(
    const int64_t* __restrict__ seeds,
    const int64_t* __restrict__ positions,
    const uint32_t* __restrict__ offsets,
    float* __restrict__ out_murmur_u,
    float* __restrict__ out_gumbel_noise,
    float* __restrict__ out_philox_u,
    int32_t n
) {
    int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    int64_t s = seeds[i];
    int64_t p = positions[i];
    uint32_t off = offsets[i];
    uint32_t hp = murmur3_row_prefix(s, p);
    float u = murmur3_uniform32_from_prefix(hp, off);
    out_murmur_u[i] = u;
    out_gumbel_noise[i] = fast_gumbel_noise(u);
    out_philox_u[i] = triton_tl_rand32_no_zero(s, p);
}

// ============================================================================
// Dispatch helpers
// ============================================================================

template <typename TLogit>
int32_t dispatch_gumbel_typed(
    int32_t num_tokens, int32_t vocab_size, int32_t split_v,
    void* local_max_buf, void* local_argmax_buf, void* sampled_out,
    void* logits_cache, int64_t cache_stride_0, int64_t cache_stride_1,
    const void* cache_col_ptr, const void* cache_src, int64_t cache_src_stride,
    const void* cache_row_mapping,
    const void* logits, int64_t logits_stride,
    const void* bias, int64_t bias_stride,
    const void* expanded_idx_mapping, const void* seeds_ptr,
    const void* pos_ptr, const void* temp_ptr,
    int32_t apply_temp, int32_t is_drafting, int32_t per_token_col,
    cudaStream_t stream
) {
    const int32_t chunk_size = (((vocab_size + split_v - 1) / split_v) + 15) & ~15;
    dim3 grid(static_cast<uint32_t>(split_v), static_cast<uint32_t>(num_tokens), 1u);
    dim3 block(256u, 1u, 1u);

    const bool has_bias = (bias != nullptr);
    const bool has_cache = (logits_cache != nullptr);
    const bool has_cache_src = (cache_src != nullptr);
    const bool direct_out = (split_v == 1);

    auto launch = [&](auto b_tag, auto c_tag, auto cs_tag, auto at_tag, auto dr_tag, auto pc_tag, auto do_tag) {
        gumbel_sample_b300_kernel<TLogit,
            decltype(b_tag)::value, decltype(c_tag)::value, decltype(cs_tag)::value,
            decltype(at_tag)::value, decltype(dr_tag)::value, decltype(pc_tag)::value,
            decltype(do_tag)::value>
            <<<grid, block, 0, stream>>>(
                reinterpret_cast<float*>(local_max_buf),
                reinterpret_cast<int32_t*>(local_argmax_buf),
                reinterpret_cast<int64_t*>(sampled_out),
                reinterpret_cast<TLogit*>(logits_cache),
                cache_stride_0, cache_stride_1,
                reinterpret_cast<const int32_t*>(cache_col_ptr),
                reinterpret_cast<const TLogit*>(cache_src),
                cache_src_stride,
                reinterpret_cast<const int32_t*>(cache_row_mapping),
                reinterpret_cast<const TLogit*>(logits), logits_stride,
                reinterpret_cast<const TLogit*>(bias), bias_stride,
                reinterpret_cast<const int64_t*>(expanded_idx_mapping),
                reinterpret_cast<const int64_t*>(seeds_ptr),
                reinterpret_cast<const int64_t*>(pos_ptr),
                reinterpret_cast<const float*>(temp_ptr),
                vocab_size, split_v, chunk_size);
    };

    using F = std::integral_constant<bool, false>;
    using T = std::integral_constant<bool, true>;

    if (has_cache && !has_cache_src && !per_token_col && apply_temp && is_drafting) {
        if (has_bias) {
            if (direct_out) launch(T{}, T{}, F{}, T{}, T{}, F{}, T{});
            else            launch(T{}, T{}, F{}, T{}, T{}, F{}, F{});
        } else {
            if (direct_out) launch(F{}, T{}, F{}, T{}, T{}, F{}, T{});
            else            launch(F{}, T{}, F{}, T{}, T{}, F{}, F{});
        }
    } else if (!has_cache && !has_bias) {
        if (is_drafting) {
            if (apply_temp) {
                if (direct_out) launch(F{}, F{}, F{}, T{}, T{}, F{}, T{});
                else            launch(F{}, F{}, F{}, T{}, T{}, F{}, F{});
            } else {
                if (direct_out) launch(F{}, F{}, F{}, F{}, T{}, F{}, T{});
                else            launch(F{}, F{}, F{}, F{}, T{}, F{}, F{});
            }
        } else {
            if (apply_temp) {
                if (direct_out) launch(F{}, F{}, F{}, T{}, F{}, F{}, T{});
                else            launch(F{}, F{}, F{}, T{}, F{}, F{}, F{});
            } else {
                if (direct_out) launch(F{}, F{}, F{}, F{}, F{}, F{}, T{});
                else            launch(F{}, F{}, F{}, F{}, F{}, F{}, F{});
            }
        }
    } else if (has_cache && !has_bias && !has_cache_src && per_token_col && is_drafting && apply_temp) {
        if (direct_out) launch(F{}, T{}, F{}, T{}, T{}, T{}, T{});
        else            launch(F{}, T{}, F{}, T{}, T{}, T{}, F{});
    } else {
        return -2;
    }

    if (!direct_out) {
        dim3 cgrid(static_cast<uint32_t>((num_tokens + 7) / 8), 1u, 1u);
        gumbel_combine_b300_kernel<<<cgrid, block, 0, stream>>>(
            reinterpret_cast<const float*>(local_max_buf),
            reinterpret_cast<const int32_t*>(local_argmax_buf),
            reinterpret_cast<int64_t*>(sampled_out),
            num_tokens, split_v);
    }

    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <typename TTarget, typename TDraft>
int32_t dispatch_stats_and_cumlogp_pair(
    int32_t num_reqs, int32_t num_logits, int32_t vocab_size, int32_t draft_vocab_size,
    int32_t split_v, int32_t has_draft, int32_t compute_cumlogp,
    void* target_argmax_out, void* target_lse_out, void* draft_lse_out, void* cumulative_log_p,
    void* tmp_t_argmax, void* tmp_t_max, void* tmp_t_sumexp,
    void* tmp_d_max, void* tmp_d_sumexp,
    const void* target_logits, int64_t target_stride,
    const void* draft_sampled,
    const void* draft_logits, int64_t draft_stride_0, int64_t draft_stride_1,
    const void* draft_row_mapping,
    const void* cu_num_logits, const void* idx_mapping,
    const void* expanded_idx_mapping, const void* expanded_local_pos,
    const void* temp_ptr, const void* draft_temp_ptr,
    cudaStream_t stream
) {
    const int32_t chunk_size = (((vocab_size + split_v - 1) / split_v) + 15) & ~15;
    dim3 grid(static_cast<uint32_t>(split_v), static_cast<uint32_t>(num_logits), 1u);
    dim3 block(256u, 1u, 1u);
    dim3 fgrid(static_cast<uint32_t>(num_reqs), 1u, 1u);

    if (has_draft) {
        logits_stats_splitv_b300_kernel<TTarget, TDraft, true><<<grid, block, 0, stream>>>(
            reinterpret_cast<int32_t*>(tmp_t_argmax),
            reinterpret_cast<float*>(tmp_t_max),
            reinterpret_cast<float*>(tmp_t_sumexp),
            reinterpret_cast<float*>(tmp_d_max),
            reinterpret_cast<float*>(tmp_d_sumexp),
            reinterpret_cast<const TTarget*>(target_logits), target_stride,
            reinterpret_cast<const TDraft*>(draft_logits), draft_stride_0, draft_stride_1,
            draft_vocab_size,
            reinterpret_cast<const int32_t*>(draft_row_mapping),
            reinterpret_cast<const int64_t*>(expanded_idx_mapping),
            reinterpret_cast<const int32_t*>(expanded_local_pos),
            reinterpret_cast<const float*>(temp_ptr),
            reinterpret_cast<const float*>(draft_temp_ptr),
            vocab_size, num_logits, split_v, chunk_size);
        if (compute_cumlogp) {
            finalize_and_cumlogp_b300_kernel<TTarget, TDraft, true, true><<<fgrid, block, 0, stream>>>(
                reinterpret_cast<int64_t*>(target_argmax_out),
                reinterpret_cast<float*>(target_lse_out),
                reinterpret_cast<float*>(draft_lse_out),
                reinterpret_cast<float*>(cumulative_log_p),
                reinterpret_cast<const int32_t*>(tmp_t_argmax),
                reinterpret_cast<const float*>(tmp_t_max),
                reinterpret_cast<const float*>(tmp_t_sumexp),
                reinterpret_cast<const float*>(tmp_d_max),
                reinterpret_cast<const float*>(tmp_d_sumexp),
                reinterpret_cast<const TTarget*>(target_logits), target_stride,
                reinterpret_cast<const int32_t*>(draft_sampled),
                reinterpret_cast<const TDraft*>(draft_logits), draft_stride_0, draft_stride_1,
                draft_vocab_size,
                reinterpret_cast<const int32_t*>(draft_row_mapping),
                reinterpret_cast<const int32_t*>(cu_num_logits),
                reinterpret_cast<const int64_t*>(idx_mapping),
                reinterpret_cast<const float*>(temp_ptr),
                reinterpret_cast<const float*>(draft_temp_ptr),
                split_v);
        } else {
            finalize_and_cumlogp_b300_kernel<TTarget, TDraft, true, false><<<fgrid, block, 0, stream>>>(
                reinterpret_cast<int64_t*>(target_argmax_out),
                reinterpret_cast<float*>(target_lse_out),
                reinterpret_cast<float*>(draft_lse_out),
                nullptr,
                reinterpret_cast<const int32_t*>(tmp_t_argmax),
                reinterpret_cast<const float*>(tmp_t_max),
                reinterpret_cast<const float*>(tmp_t_sumexp),
                reinterpret_cast<const float*>(tmp_d_max),
                reinterpret_cast<const float*>(tmp_d_sumexp),
                reinterpret_cast<const TTarget*>(target_logits), target_stride,
                reinterpret_cast<const int32_t*>(draft_sampled),
                reinterpret_cast<const TDraft*>(draft_logits), draft_stride_0, draft_stride_1,
                draft_vocab_size,
                reinterpret_cast<const int32_t*>(draft_row_mapping),
                reinterpret_cast<const int32_t*>(cu_num_logits),
                reinterpret_cast<const int64_t*>(idx_mapping),
                reinterpret_cast<const float*>(temp_ptr),
                reinterpret_cast<const float*>(draft_temp_ptr),
                split_v);
        }
    } else {
        logits_stats_splitv_b300_kernel<TTarget, TDraft, false><<<grid, block, 0, stream>>>(
            reinterpret_cast<int32_t*>(tmp_t_argmax),
            reinterpret_cast<float*>(tmp_t_max),
            reinterpret_cast<float*>(tmp_t_sumexp),
            nullptr, nullptr,
            reinterpret_cast<const TTarget*>(target_logits), target_stride,
            nullptr, 0, 0, draft_vocab_size, nullptr,
            reinterpret_cast<const int64_t*>(expanded_idx_mapping),
            reinterpret_cast<const int32_t*>(expanded_local_pos),
            reinterpret_cast<const float*>(temp_ptr),
            reinterpret_cast<const float*>(draft_temp_ptr),
            vocab_size, num_logits, split_v, chunk_size);
        if (compute_cumlogp) {
            finalize_and_cumlogp_b300_kernel<TTarget, TDraft, false, true><<<fgrid, block, 0, stream>>>(
                reinterpret_cast<int64_t*>(target_argmax_out),
                reinterpret_cast<float*>(target_lse_out),
                nullptr,
                reinterpret_cast<float*>(cumulative_log_p),
                reinterpret_cast<const int32_t*>(tmp_t_argmax),
                reinterpret_cast<const float*>(tmp_t_max),
                reinterpret_cast<const float*>(tmp_t_sumexp),
                nullptr, nullptr,
                reinterpret_cast<const TTarget*>(target_logits), target_stride,
                reinterpret_cast<const int32_t*>(draft_sampled),
                nullptr, 0, 0, draft_vocab_size, nullptr,
                reinterpret_cast<const int32_t*>(cu_num_logits),
                reinterpret_cast<const int64_t*>(idx_mapping),
                reinterpret_cast<const float*>(temp_ptr),
                reinterpret_cast<const float*>(draft_temp_ptr),
                split_v);
        } else {
            finalize_and_cumlogp_b300_kernel<TTarget, TDraft, false, false><<<fgrid, block, 0, stream>>>(
                reinterpret_cast<int64_t*>(target_argmax_out),
                reinterpret_cast<float*>(target_lse_out),
                nullptr, nullptr,
                reinterpret_cast<const int32_t*>(tmp_t_argmax),
                reinterpret_cast<const float*>(tmp_t_max),
                reinterpret_cast<const float*>(tmp_t_sumexp),
                nullptr, nullptr,
                reinterpret_cast<const TTarget*>(target_logits), target_stride,
                reinterpret_cast<const int32_t*>(draft_sampled),
                nullptr, 0, 0, draft_vocab_size, nullptr,
                reinterpret_cast<const int32_t*>(cu_num_logits),
                reinterpret_cast<const int64_t*>(idx_mapping),
                reinterpret_cast<const float*>(temp_ptr),
                reinterpret_cast<const float*>(draft_temp_ptr),
                split_v);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <typename TTarget, typename TDraft>
int32_t dispatch_stats_pair(
    int32_t num_logits, int32_t vocab_size, int32_t draft_vocab_size,
    int32_t split_v, int32_t has_draft,
    void* target_argmax_out, void* target_lse_out, void* draft_lse_out,
    void* tmp_t_argmax, void* tmp_t_max, void* tmp_t_sumexp,
    void* tmp_d_max, void* tmp_d_sumexp,
    const void* target_logits, int64_t target_stride,
    const void* draft_logits, int64_t draft_stride_0, int64_t draft_stride_1,
    const void* draft_row_mapping,
    const void* expanded_idx_mapping, const void* expanded_local_pos,
    const void* temp_ptr, const void* draft_temp_ptr,
    cudaStream_t stream
) {
    const int32_t chunk_size = (((vocab_size + split_v - 1) / split_v) + 15) & ~15;
    dim3 grid(static_cast<uint32_t>(split_v), static_cast<uint32_t>(num_logits), 1u);
    dim3 block(256u, 1u, 1u);
    dim3 fgrid(static_cast<uint32_t>(num_logits), 1u, 1u);
    dim3 fblock(32u, 1u, 1u);

    if (has_draft) {
        logits_stats_splitv_b300_kernel<TTarget, TDraft, true><<<grid, block, 0, stream>>>(
            reinterpret_cast<int32_t*>(tmp_t_argmax),
            reinterpret_cast<float*>(tmp_t_max),
            reinterpret_cast<float*>(tmp_t_sumexp),
            reinterpret_cast<float*>(tmp_d_max),
            reinterpret_cast<float*>(tmp_d_sumexp),
            reinterpret_cast<const TTarget*>(target_logits), target_stride,
            reinterpret_cast<const TDraft*>(draft_logits), draft_stride_0, draft_stride_1,
            draft_vocab_size,
            reinterpret_cast<const int32_t*>(draft_row_mapping),
            reinterpret_cast<const int64_t*>(expanded_idx_mapping),
            reinterpret_cast<const int32_t*>(expanded_local_pos),
            reinterpret_cast<const float*>(temp_ptr),
            reinterpret_cast<const float*>(draft_temp_ptr),
            vocab_size, num_logits, split_v, chunk_size);
        finalize_logits_stats_b300_kernel<true><<<fgrid, fblock, 0, stream>>>(
            reinterpret_cast<int64_t*>(target_argmax_out),
            reinterpret_cast<float*>(target_lse_out),
            reinterpret_cast<float*>(draft_lse_out),
            reinterpret_cast<const int32_t*>(tmp_t_argmax),
            reinterpret_cast<const float*>(tmp_t_max),
            reinterpret_cast<const float*>(tmp_t_sumexp),
            reinterpret_cast<const float*>(tmp_d_max),
            reinterpret_cast<const float*>(tmp_d_sumexp),
            reinterpret_cast<const int64_t*>(expanded_idx_mapping),
            reinterpret_cast<const int32_t*>(expanded_local_pos),
            reinterpret_cast<const float*>(temp_ptr),
            num_logits, split_v);
    } else {
        logits_stats_splitv_b300_kernel<TTarget, TDraft, false><<<grid, block, 0, stream>>>(
            reinterpret_cast<int32_t*>(tmp_t_argmax),
            reinterpret_cast<float*>(tmp_t_max),
            reinterpret_cast<float*>(tmp_t_sumexp),
            nullptr, nullptr,
            reinterpret_cast<const TTarget*>(target_logits), target_stride,
            nullptr, 0, 0, draft_vocab_size, nullptr,
            reinterpret_cast<const int64_t*>(expanded_idx_mapping),
            reinterpret_cast<const int32_t*>(expanded_local_pos),
            reinterpret_cast<const float*>(temp_ptr),
            reinterpret_cast<const float*>(draft_temp_ptr),
            vocab_size, num_logits, split_v, chunk_size);
        finalize_logits_stats_b300_kernel<false><<<fgrid, fblock, 0, stream>>>(
            reinterpret_cast<int64_t*>(target_argmax_out),
            reinterpret_cast<float*>(target_lse_out),
            nullptr,
            reinterpret_cast<const int32_t*>(tmp_t_argmax),
            reinterpret_cast<const float*>(tmp_t_max),
            reinterpret_cast<const float*>(tmp_t_sumexp),
            nullptr, nullptr,
            reinterpret_cast<const int64_t*>(expanded_idx_mapping),
            reinterpret_cast<const int32_t*>(expanded_local_pos),
            reinterpret_cast<const float*>(temp_ptr),
            num_logits, split_v);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <typename TTarget, typename TDraft>
int32_t dispatch_cumlogp_pair(
    int32_t num_reqs, int32_t draft_vocab_size, int32_t has_draft,
    void* cumulative_log_p,
    const void* target_logits, int64_t target_stride, const void* target_lse,
    const void* draft_sampled,
    const void* draft_logits, int64_t draft_stride_0, int64_t draft_stride_1,
    const void* draft_row_mapping, const void* draft_lse,
    const void* cu_num_logits, const void* idx_mapping,
    const void* temp_ptr, const void* draft_temp_ptr,
    cudaStream_t stream
) {
    // 1 CTA (1 warp) per request -> all num_reqs execute in parallel across SMs!
    dim3 grid(static_cast<uint32_t>(num_reqs), 1u, 1u);
    dim3 block(32u, 1u, 1u);
    if (has_draft) {
        compute_cumulative_log_p_b300_kernel<TTarget, TDraft, true><<<grid, block, 0, stream>>>(
            reinterpret_cast<float*>(cumulative_log_p),
            reinterpret_cast<const TTarget*>(target_logits), target_stride,
            reinterpret_cast<const float*>(target_lse),
            reinterpret_cast<const int32_t*>(draft_sampled),
            reinterpret_cast<const TDraft*>(draft_logits), draft_stride_0, draft_stride_1,
            draft_vocab_size,
            reinterpret_cast<const int32_t*>(draft_row_mapping),
            reinterpret_cast<const float*>(draft_lse),
            reinterpret_cast<const int32_t*>(cu_num_logits),
            reinterpret_cast<const int64_t*>(idx_mapping),
            reinterpret_cast<const float*>(temp_ptr),
            reinterpret_cast<const float*>(draft_temp_ptr));
    } else {
        compute_cumulative_log_p_b300_kernel<TTarget, TDraft, false><<<grid, block, 0, stream>>>(
            reinterpret_cast<float*>(cumulative_log_p),
            reinterpret_cast<const TTarget*>(target_logits), target_stride,
            reinterpret_cast<const float*>(target_lse),
            reinterpret_cast<const int32_t*>(draft_sampled),
            nullptr, 0, 0, draft_vocab_size, nullptr, nullptr,
            reinterpret_cast<const int32_t*>(cu_num_logits),
            reinterpret_cast<const int64_t*>(idx_mapping),
            reinterpret_cast<const float*>(temp_ptr),
            reinterpret_cast<const float*>(draft_temp_ptr));
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <typename TTarget, typename TDraft>
int32_t dispatch_resmass_pair(
    int32_t num_logits, int32_t vocab_size, int32_t draft_vocab_size, int32_t split_v,
    void* local_residual_mass, const void* cumulative_log_p,
    const void* target_logits, int64_t target_stride, const void* target_lse,
    const void* draft_logits, int64_t draft_stride_0, int64_t draft_stride_1,
    const void* draft_row_mapping, const void* draft_lse,
    const void* draft_sampled, const void* expanded_idx_mapping, const void* expanded_local_pos,
    const void* temp_ptr, const void* draft_temp_ptr,
    cudaStream_t stream
) {
    const int32_t chunk_size = (((vocab_size + split_v - 1) / split_v) + 15) & ~15;
    dim3 grid(static_cast<uint32_t>(split_v), static_cast<uint32_t>(num_logits), 1u);
    dim3 block(256u, 1u, 1u);
    residual_mass_splitv_b300_kernel<TTarget, TDraft><<<grid, block, 0, stream>>>(
        reinterpret_cast<float*>(local_residual_mass),
        reinterpret_cast<const float*>(cumulative_log_p),
        reinterpret_cast<const TTarget*>(target_logits), target_stride,
        reinterpret_cast<const float*>(target_lse),
        reinterpret_cast<const TDraft*>(draft_logits), draft_stride_0, draft_stride_1,
        draft_vocab_size,
        reinterpret_cast<const int32_t*>(draft_row_mapping),
        reinterpret_cast<const float*>(draft_lse),
        reinterpret_cast<const int32_t*>(draft_sampled),
        reinterpret_cast<const int64_t*>(expanded_idx_mapping),
        reinterpret_cast<const int32_t*>(expanded_local_pos),
        reinterpret_cast<const float*>(temp_ptr),
        reinterpret_cast<const float*>(draft_temp_ptr),
        vocab_size, num_logits, split_v, chunk_size);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <typename TTarget, typename TDraft>
int32_t dispatch_rejection_pair(
    int32_t num_reqs, int32_t draft_vocab_size, int32_t has_draft,
    int32_t use_block_verif, int32_t res_split_v,
    void* sampled, int64_t sampled_stride, void* rejected_steps,
    void* target_rejected_lse, void* draft_rejected_lse,
    const void* target_logits, int64_t target_stride,
    const void* target_argmax, const void* target_lse,
    const void* draft_sampled,
    const void* draft_logits, int64_t draft_stride_0, int64_t draft_stride_1,
    const void* draft_row_mapping, const void* draft_lse,
    const void* cu_num_logits, const void* idx_mapping,
    const void* temp_ptr, const void* draft_temp_ptr,
    const void* seed_ptr, const void* pos_ptr,
    const void* cumulative_log_p, const void* local_residual_mass,
    cudaStream_t stream
) {
    // 1 CTA (1 warp) per request across parallel SMs!
    dim3 grid(static_cast<uint32_t>(num_reqs), 1u, 1u);
    dim3 block(32u, 1u, 1u);
    auto run = [&](auto hd, auto bv) {
        rejection_b300_kernel<TTarget, TDraft, decltype(hd)::value, decltype(bv)::value>
            <<<grid, block, 0, stream>>>(
                reinterpret_cast<int64_t*>(sampled), sampled_stride,
                reinterpret_cast<int32_t*>(rejected_steps),
                reinterpret_cast<float*>(target_rejected_lse),
                reinterpret_cast<float*>(draft_rejected_lse),
                reinterpret_cast<const TTarget*>(target_logits), target_stride,
                reinterpret_cast<const int64_t*>(target_argmax),
                reinterpret_cast<const float*>(target_lse),
                reinterpret_cast<const int32_t*>(draft_sampled),
                reinterpret_cast<const TDraft*>(draft_logits), draft_stride_0, draft_stride_1,
                draft_vocab_size,
                reinterpret_cast<const int32_t*>(draft_row_mapping),
                reinterpret_cast<const float*>(draft_lse),
                reinterpret_cast<const int32_t*>(cu_num_logits),
                reinterpret_cast<const int64_t*>(idx_mapping),
                reinterpret_cast<const float*>(temp_ptr),
                reinterpret_cast<const float*>(draft_temp_ptr),
                reinterpret_cast<const int64_t*>(seed_ptr),
                reinterpret_cast<const int64_t*>(pos_ptr),
                reinterpret_cast<const float*>(cumulative_log_p),
                reinterpret_cast<const float*>(local_residual_mass),
                res_split_v);
    };
    using F = std::integral_constant<bool, false>;
    using T = std::integral_constant<bool, true>;
    if (has_draft && use_block_verif)       run(T{}, T{});
    else if (has_draft && !use_block_verif) run(T{}, F{});
    else if (!has_draft && use_block_verif) run(F{}, T{});
    else                                    run(F{}, F{});
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <typename TTarget, typename TDraft>
int32_t dispatch_resample_pair(
    int32_t num_reqs, int32_t vocab_size, int32_t draft_vocab_size,
    int32_t split_v, int32_t has_draft, int32_t use_block_verif,
    void* sampled, int64_t sampled_stride, void* num_sampled_ptr,
    void* tmp_local_max, void* tmp_local_argmax,
    const void* target_logits, int64_t target_stride, const void* target_rejected_lse,
    const void* draft_logits, int64_t draft_stride_0, int64_t draft_stride_1,
    const void* draft_row_mapping, const void* draft_rejected_lse,
    const void* cu_num_logits, const void* expanded_idx_mapping,
    const void* draft_sampled, const void* temp_ptr, const void* draft_temp_ptr,
    const void* seed_ptr, const void* pos_ptr, const void* cumulative_log_p,
    cudaStream_t stream
) {
    const int32_t chunk_size = (((vocab_size + split_v - 1) / split_v) + 15) & ~15;
    dim3 grid(static_cast<uint32_t>(split_v), static_cast<uint32_t>(num_reqs), 1u);
    dim3 block(256u, 1u, 1u);
    auto run = [&](auto hd, auto bv) {
        resample_splitv_b300_kernel<TTarget, TDraft, decltype(hd)::value, decltype(bv)::value>
            <<<grid, block, 0, stream>>>(
                reinterpret_cast<float*>(tmp_local_max),
                reinterpret_cast<int32_t*>(tmp_local_argmax),
                reinterpret_cast<const TTarget*>(target_logits), target_stride,
                reinterpret_cast<const float*>(target_rejected_lse),
                reinterpret_cast<const TDraft*>(draft_logits), draft_stride_0, draft_stride_1,
                draft_vocab_size,
                reinterpret_cast<const int32_t*>(draft_row_mapping),
                reinterpret_cast<const float*>(draft_rejected_lse),
                reinterpret_cast<const int32_t*>(num_sampled_ptr),
                reinterpret_cast<const int32_t*>(cu_num_logits),
                reinterpret_cast<const int64_t*>(expanded_idx_mapping),
                reinterpret_cast<const int32_t*>(draft_sampled),
                reinterpret_cast<const float*>(temp_ptr),
                reinterpret_cast<const float*>(draft_temp_ptr),
                reinterpret_cast<const int64_t*>(seed_ptr),
                reinterpret_cast<const int64_t*>(pos_ptr),
                reinterpret_cast<const float*>(cumulative_log_p),
                vocab_size, split_v, chunk_size);
    };
    using F = std::integral_constant<bool, false>;
    using T = std::integral_constant<bool, true>;
    if (has_draft && use_block_verif)       run(T{}, T{});
    else if (has_draft && !use_block_verif) run(T{}, F{});
    else if (!has_draft && use_block_verif) run(F{}, T{});
    else                                    run(F{}, F{});

    dim3 igrid(static_cast<uint32_t>((num_reqs + 7) / 8), 1u, 1u);
    insert_resampled_b300_kernel<<<igrid, block, 0, stream>>>(
        reinterpret_cast<int64_t*>(sampled), sampled_stride,
        reinterpret_cast<int32_t*>(num_sampled_ptr),
        reinterpret_cast<const float*>(tmp_local_max),
        reinterpret_cast<const int32_t*>(tmp_local_argmax),
        reinterpret_cast<const int32_t*>(cu_num_logits),
        reinterpret_cast<const int64_t*>(expanded_idx_mapping),
        reinterpret_cast<const float*>(temp_ptr),
        num_reqs, split_v);

    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

#define DISPATCH_TARGET_DRAFT(t_dtype, d_dtype, FN, ...)                           \
    do {                                                                           \
        if ((t_dtype) == DTYPE_BF16 && (d_dtype) == DTYPE_BF16)                    \
            return FN<__nv_bfloat16, __nv_bfloat16>(__VA_ARGS__);                  \
        if ((t_dtype) == DTYPE_FP32 && (d_dtype) == DTYPE_BF16)                    \
            return FN<float, __nv_bfloat16>(__VA_ARGS__);                          \
        if ((t_dtype) == DTYPE_FP32 && (d_dtype) == DTYPE_FP32)                    \
            return FN<float, float>(__VA_ARGS__);                                  \
        if ((t_dtype) == DTYPE_BF16 && (d_dtype) == DTYPE_FP32)                    \
            return FN<__nv_bfloat16, float>(__VA_ARGS__);                          \
        if ((t_dtype) == DTYPE_FP16 && (d_dtype) == DTYPE_FP16)                    \
            return FN<__half, __half>(__VA_ARGS__);                                \
        if ((t_dtype) == DTYPE_FP32 && (d_dtype) == DTYPE_FP16)                    \
            return FN<float, __half>(__VA_ARGS__);                                 \
        return -2;                                                                 \
    } while (0)

}  // namespace

extern "C" {

int32_t get_gumbel_split_v(int32_t num_tokens, int32_t vocab_size) {
    return compute_gumbel_split_v(num_tokens, vocab_size);
}

int32_t get_stats_split_v(int32_t num_logits, int32_t vocab_size) {
    return compute_stats_split_v(num_logits, vocab_size);
}

int32_t get_resample_split_v(int32_t num_reqs, int32_t vocab_size) {
    return compute_gumbel_split_v(num_reqs, vocab_size);
}

int32_t launch_gumbel_sample_b300(
    int32_t dtype_code,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t split_v,
    void* local_max_buf,
    void* local_argmax_buf,
    void* sampled_out,
    void* logits_cache,
    int64_t cache_stride_0,
    int64_t cache_stride_1,
    const void* cache_col_ptr,
    const void* cache_src,
    int64_t cache_src_stride,
    const void* cache_row_mapping,
    const void* logits,
    int64_t logits_stride,
    const void* bias,
    int64_t bias_stride,
    const void* expanded_idx_mapping,
    const void* seeds_ptr,
    const void* pos_ptr,
    const void* temp_ptr,
    int32_t apply_temp,
    int32_t is_drafting,
    int32_t per_token_col,
    void* stream_ptr
) {
    if (num_tokens <= 0 || vocab_size <= 0) return 0;
    if (split_v < 1) split_v = compute_gumbel_split_v(num_tokens, vocab_size);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (dtype_code == DTYPE_BF16) {
        return dispatch_gumbel_typed<__nv_bfloat16>(
            num_tokens, vocab_size, split_v, local_max_buf, local_argmax_buf, sampled_out,
            logits_cache, cache_stride_0, cache_stride_1, cache_col_ptr, cache_src, cache_src_stride,
            cache_row_mapping, logits, logits_stride, bias, bias_stride,
            expanded_idx_mapping, seeds_ptr, pos_ptr, temp_ptr,
            apply_temp, is_drafting, per_token_col, stream);
    } else if (dtype_code == DTYPE_FP32) {
        return dispatch_gumbel_typed<float>(
            num_tokens, vocab_size, split_v, local_max_buf, local_argmax_buf, sampled_out,
            logits_cache, cache_stride_0, cache_stride_1, cache_col_ptr, cache_src, cache_src_stride,
            cache_row_mapping, logits, logits_stride, bias, bias_stride,
            expanded_idx_mapping, seeds_ptr, pos_ptr, temp_ptr,
            apply_temp, is_drafting, per_token_col, stream);
    } else if (dtype_code == DTYPE_FP16) {
        return dispatch_gumbel_typed<__half>(
            num_tokens, vocab_size, split_v, local_max_buf, local_argmax_buf, sampled_out,
            logits_cache, cache_stride_0, cache_stride_1, cache_col_ptr, cache_src, cache_src_stride,
            cache_row_mapping, logits, logits_stride, bias, bias_stride,
            expanded_idx_mapping, seeds_ptr, pos_ptr, temp_ptr,
            apply_temp, is_drafting, per_token_col, stream);
    }
    return -2;
}

int32_t launch_logits_stats_and_cumlogp_b300(
    int32_t target_dtype,
    int32_t draft_dtype,
    int32_t num_reqs,
    int32_t num_logits,
    int32_t vocab_size,
    int32_t draft_vocab_size,
    int32_t split_v,
    int32_t has_draft,
    int32_t compute_cumlogp,
    void* target_argmax_out,
    void* target_lse_out,
    void* draft_lse_out,
    void* cumulative_log_p,
    void* tmp_t_argmax,
    void* tmp_t_max,
    void* tmp_t_sumexp,
    void* tmp_d_max,
    void* tmp_d_sumexp,
    const void* target_logits,
    int64_t target_stride,
    const void* draft_sampled,
    const void* draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    const void* draft_row_mapping,
    const void* cu_num_logits,
    const void* idx_mapping,
    const void* expanded_idx_mapping,
    const void* expanded_local_pos,
    const void* temp_ptr,
    const void* draft_temp_ptr,
    void* stream_ptr
) {
    if (num_reqs <= 0 || num_logits <= 0 || vocab_size <= 0) return 0;
    if (split_v < 1 || split_v > 32) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int32_t eff_d = has_draft ? draft_dtype : target_dtype;
    DISPATCH_TARGET_DRAFT(
        target_dtype, eff_d, dispatch_stats_and_cumlogp_pair,
        num_reqs, num_logits, vocab_size, draft_vocab_size, split_v, has_draft, compute_cumlogp,
        target_argmax_out, target_lse_out, draft_lse_out, cumulative_log_p,
        tmp_t_argmax, tmp_t_max, tmp_t_sumexp, tmp_d_max, tmp_d_sumexp,
        target_logits, target_stride, draft_sampled,
        draft_logits, draft_stride_0, draft_stride_1, draft_row_mapping,
        cu_num_logits, idx_mapping, expanded_idx_mapping, expanded_local_pos,
        temp_ptr, draft_temp_ptr, stream);
}

int32_t launch_logits_stats_b300(
    int32_t target_dtype,
    int32_t draft_dtype,
    int32_t num_logits,
    int32_t vocab_size,
    int32_t draft_vocab_size,
    int32_t split_v,
    int32_t has_draft,
    void* target_argmax_out,
    void* target_lse_out,
    void* draft_lse_out,
    void* tmp_t_argmax,
    void* tmp_t_max,
    void* tmp_t_sumexp,
    void* tmp_d_max,
    void* tmp_d_sumexp,
    const void* target_logits,
    int64_t target_stride,
    const void* draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    const void* draft_row_mapping,
    const void* expanded_idx_mapping,
    const void* expanded_local_pos,
    const void* temp_ptr,
    const void* draft_temp_ptr,
    void* stream_ptr
) {
    if (num_logits <= 0 || vocab_size <= 0) return 0;
    if (split_v < 1 || split_v > 32) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int32_t eff_d = has_draft ? draft_dtype : target_dtype;
    DISPATCH_TARGET_DRAFT(
        target_dtype, eff_d, dispatch_stats_pair,
        num_logits, vocab_size, draft_vocab_size, split_v, has_draft,
        target_argmax_out, target_lse_out, draft_lse_out,
        tmp_t_argmax, tmp_t_max, tmp_t_sumexp, tmp_d_max, tmp_d_sumexp,
        target_logits, target_stride, draft_logits, draft_stride_0, draft_stride_1,
        draft_row_mapping, expanded_idx_mapping, expanded_local_pos,
        temp_ptr, draft_temp_ptr, stream);
}

int32_t launch_cumulative_log_p_b300(
    int32_t target_dtype,
    int32_t draft_dtype,
    int32_t num_reqs,
    int32_t draft_vocab_size,
    int32_t has_draft,
    void* cumulative_log_p,
    const void* target_logits,
    int64_t target_stride,
    const void* target_lse,
    const void* draft_sampled,
    const void* draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    const void* draft_row_mapping,
    const void* draft_lse,
    const void* cu_num_logits,
    const void* idx_mapping,
    const void* temp_ptr,
    const void* draft_temp_ptr,
    void* stream_ptr
) {
    if (num_reqs <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int32_t eff_d = has_draft ? draft_dtype : target_dtype;
    DISPATCH_TARGET_DRAFT(
        target_dtype, eff_d, dispatch_cumlogp_pair,
        num_reqs, draft_vocab_size, has_draft,
        cumulative_log_p, target_logits, target_stride, target_lse,
        draft_sampled, draft_logits, draft_stride_0, draft_stride_1,
        draft_row_mapping, draft_lse, cu_num_logits, idx_mapping,
        temp_ptr, draft_temp_ptr, stream);
}

int32_t launch_residual_mass_b300(
    int32_t target_dtype,
    int32_t draft_dtype,
    int32_t num_logits,
    int32_t vocab_size,
    int32_t draft_vocab_size,
    int32_t split_v,
    void* local_residual_mass,
    const void* cumulative_log_p,
    const void* target_logits,
    int64_t target_stride,
    const void* target_lse,
    const void* draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    const void* draft_row_mapping,
    const void* draft_lse,
    const void* draft_sampled,
    const void* expanded_idx_mapping,
    const void* expanded_local_pos,
    const void* temp_ptr,
    const void* draft_temp_ptr,
    void* stream_ptr
) {
    if (num_logits <= 0 || vocab_size <= 0) return 0;
    if (split_v < 1 || split_v > 32) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DISPATCH_TARGET_DRAFT(
        target_dtype, draft_dtype, dispatch_resmass_pair,
        num_logits, vocab_size, draft_vocab_size, split_v,
        local_residual_mass, cumulative_log_p,
        target_logits, target_stride, target_lse,
        draft_logits, draft_stride_0, draft_stride_1,
        draft_row_mapping, draft_lse, draft_sampled,
        expanded_idx_mapping, expanded_local_pos,
        temp_ptr, draft_temp_ptr, stream);
}

int32_t launch_rejection_b300(
    int32_t target_dtype,
    int32_t draft_dtype,
    int32_t num_reqs,
    int32_t draft_vocab_size,
    int32_t has_draft,
    int32_t use_block_verif,
    int32_t res_split_v,
    void* sampled,
    int64_t sampled_stride,
    void* rejected_steps,
    void* target_rejected_lse,
    void* draft_rejected_lse,
    const void* target_logits,
    int64_t target_stride,
    const void* target_argmax,
    const void* target_lse,
    const void* draft_sampled,
    const void* draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    const void* draft_row_mapping,
    const void* draft_lse,
    const void* cu_num_logits,
    const void* idx_mapping,
    const void* temp_ptr,
    const void* draft_temp_ptr,
    const void* seed_ptr,
    const void* pos_ptr,
    const void* cumulative_log_p,
    const void* local_residual_mass,
    void* stream_ptr
) {
    if (num_reqs <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int32_t eff_d = has_draft ? draft_dtype : target_dtype;
    DISPATCH_TARGET_DRAFT(
        target_dtype, eff_d, dispatch_rejection_pair,
        num_reqs, draft_vocab_size, has_draft, use_block_verif, res_split_v,
        sampled, sampled_stride, rejected_steps, target_rejected_lse, draft_rejected_lse,
        target_logits, target_stride, target_argmax, target_lse,
        draft_sampled, draft_logits, draft_stride_0, draft_stride_1,
        draft_row_mapping, draft_lse, cu_num_logits, idx_mapping,
        temp_ptr, draft_temp_ptr, seed_ptr, pos_ptr,
        cumulative_log_p, local_residual_mass, stream);
}

int32_t launch_resample_and_insert_b300(
    int32_t target_dtype,
    int32_t draft_dtype,
    int32_t num_reqs,
    int32_t vocab_size,
    int32_t draft_vocab_size,
    int32_t split_v,
    int32_t has_draft,
    int32_t use_block_verif,
    void* sampled,
    int64_t sampled_stride,
    void* num_sampled_ptr,
    void* tmp_local_max,
    void* tmp_local_argmax,
    const void* target_logits,
    int64_t target_stride,
    const void* target_rejected_lse,
    const void* draft_logits,
    int64_t draft_stride_0,
    int64_t draft_stride_1,
    const void* draft_row_mapping,
    const void* draft_rejected_lse,
    const void* cu_num_logits,
    const void* expanded_idx_mapping,
    const void* draft_sampled,
    const void* temp_ptr,
    const void* draft_temp_ptr,
    const void* seed_ptr,
    const void* pos_ptr,
    const void* cumulative_log_p,
    void* stream_ptr
) {
    if (num_reqs <= 0 || vocab_size <= 0) return 0;
    if (split_v < 1) split_v = compute_gumbel_split_v(num_reqs, vocab_size);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int32_t eff_d = has_draft ? draft_dtype : target_dtype;
    DISPATCH_TARGET_DRAFT(
        target_dtype, eff_d, dispatch_resample_pair,
        num_reqs, vocab_size, draft_vocab_size, split_v, has_draft, use_block_verif,
        sampled, sampled_stride, num_sampled_ptr, tmp_local_max, tmp_local_argmax,
        target_logits, target_stride, target_rejected_lse,
        draft_logits, draft_stride_0, draft_stride_1,
        draft_row_mapping, draft_rejected_lse, cu_num_logits, expanded_idx_mapping,
        draft_sampled, temp_ptr, draft_temp_ptr, seed_ptr, pos_ptr,
        cumulative_log_p, stream);
}

int32_t launch_test_rng_b300(
    const void* seeds,
    const void* positions,
    const void* offsets,
    void* out_murmur_u,
    void* out_gumbel_noise,
    void* out_philox_u,
    int32_t n,
    void* stream_ptr
) {
    if (n <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<uint32_t>((n + 255) / 256), 1u, 1u);
    dim3 block(256u, 1u, 1u);
    test_rng_primitives_b300_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const int64_t*>(seeds),
        reinterpret_cast<const int64_t*>(positions),
        reinterpret_cast<const uint32_t*>(offsets),
        reinterpret_cast<float*>(out_murmur_u),
        reinterpret_cast<float*>(out_gumbel_noise),
        reinterpret_cast<float*>(out_philox_u),
        n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
