#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kE = 512;
constexpr int kTopK = 10;

// Bijection float -> uint32 preserving IEEE total order (with -0 == +0 handled via +0.0f)
__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f == 0.0f ? 0.0f : f);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint64_t make_key(float val, int idx) {
    // Higher val -> higher upper 32 bits; smaller idx -> higher lower 16 bits!
    return (static_cast<uint64_t>(float_to_sortable_u32(val)) << 16) |
           static_cast<uint64_t>(511 - idx);
}

// 256-thread (8 warps, ONLY 2 elements/thread!) + uint64_t packed (val, -idx) key!
// ZERO register arrays, ZERO serial 16-elem loops, 100% coalesced 512-float load!
template <bool IS_FP16, bool RENORM, bool HAS_PAD, bool USE_PDL>
__global__ void __launch_bounds__(256) ernie55_routing_512_top10_256t_kernel(
    const void* __restrict__ scores_raw,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ pad_ptr,
    float* __restrict__ weights_out,
    int32_t* __restrict__ ids_out,
    int64_t stride
) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;       // 0..255
    const int lane = tid & 31;
    const int wid = tid >> 5;          // 0..7

#if __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) {
        cudaGridDependencySynchronize();
    }
#endif

    if constexpr (HAS_PAD) {
        if (pad_ptr[row] != 0) {
            if (tid < kTopK) {
                weights_out[row * kTopK + tid] = 0.0f;
                ids_out[row * kTopK + tid] = -1;
            }
#if __CUDA_ARCH__ >= 900
            if constexpr (USE_PDL) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
#endif
            return;
        }
    }

    const int64_t row_off = row * stride;
    float sc0, sc1;
    if constexpr (IS_FP16) {
        const __half* __restrict__ sp = reinterpret_cast<const __half*>(scores_raw) + row_off;
        sc0 = __half2float(sp[tid]);
        sc1 = __half2float(sp[tid + 256]);
    } else {
        const float* __restrict__ sp = reinterpret_cast<const float*>(scores_raw) + row_off;
        sc0 = sp[tid];
        sc1 = sp[tid + 256];
    }

    float s0 = sc0 + bias[tid];
    float s1 = sc1 + bias[tid + 256];
    s0 = (s0 == s0 && s0 > -3.4028234663852886e38f) ? s0 : -3.4028234663852886e38f;
    s1 = (s1 == s1 && s1 > -3.4028234663852886e38f) ? s1 : -3.4028234663852886e38f;

    uint64_t k0 = make_key(s0, tid);
    uint64_t k1 = make_key(s1, tid + 256);

    __shared__ uint64_t s_warp_max[8];
    __shared__ uint64_t s_win_key;
    __shared__ float s_win_sc;
    __shared__ int32_t s_top_ids[16];
    __shared__ float s_top_vals[16];
    __shared__ float s_top_ws[16];

    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        uint64_t best = (k0 > k1) ? k0 : k1;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            uint64_t o = __shfl_xor_sync(0xffffffffu, best, off);
            best = (o > best) ? o : best;
        }
        if (lane == 0) s_warp_max[wid] = best;
        __syncthreads();

        if (wid == 0) {
            uint64_t v = (lane < 8) ? s_warp_max[lane] : 0ULL;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                uint64_t o = __shfl_xor_sync(0xffffffffu, v, off);
                v = (o > v) ? o : v;
            }
            if (lane == 0) s_win_key = v;
        }
        __syncthreads();

        uint64_t win = s_win_key;
        int win_idx = 511 - static_cast<int>(win & 0xffffULL);
        if (tid == win_idx) {
            s_win_sc = sc0;
            k0 = 0ULL;
        } else if (tid + 256 == win_idx) {
            s_win_sc = sc1;
            k1 = 0ULL;
        }
        __syncthreads();

        if (tid == 0) {
            s_top_ids[k] = win_idx;
            // Reconstruct exact float value (or compare upper 32 bits directly!)
            s_top_vals[k] = __uint_as_float(static_cast<uint32_t>(win >> 16)); // store sortable u32 bits in val!
            s_top_ws[k] = s_win_sc;
        }
    }
    __syncthreads();

    // Only warp 0 does the 10-element reorder + renorm + scale + store!
    if (wid == 0) {
        uint32_t my_uval = (lane < kTopK) ? __float_as_uint(s_top_vals[lane]) : 0u;
        uint32_t kth_uval = __shfl_sync(0xffffffffu, my_uval, kTopK - 1);
        int my_id = (lane < kTopK) ? s_top_ids[lane] : kE;
        float my_w = (lane < kTopK) ? s_top_ws[lane] : 0.0f;

        int my_key = (lane < kTopK) ? ((my_uval > kth_uval) ? my_id : (my_id + kE)) : 1000000;
        int slot = 0;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            int ok = __shfl_sync(0xffffffffu, my_key, k);
            if (ok < my_key) slot += 1;
        }

        if (lane < 16) {
            s_top_ws[lane] = 0.0f;
            s_top_ids[lane] = 0;
        }
        __syncwarp();
        if (lane < kTopK) {
            s_top_ids[slot] = my_id;
            s_top_ws[slot] = my_w;
        }
        __syncwarp();

        float w_ord = (lane < 16) ? s_top_ws[lane] : 0.0f;
        int32_t id_ord = (lane < kTopK) ? s_top_ids[lane] : 0;

        if constexpr (RENORM) {
            float sum = w_ord;
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            sum += __shfl_xor_sync(0xffffffffu, sum, 8);
            float denom = fmaxf(sum, 1e-20f);
            w_ord = __fdiv_rn(w_ord, denom);
        }
        if (lane < kTopK) {
            weights_out[row * kTopK + lane] = w_ord * scale[id_ord];
            ids_out[row * kTopK + lane] = id_ord;
        }
    }

#if __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

// 1-warp (32-thread) uint64_t packed variant (ZERO __syncthreads()!!) for comparison!
template <bool IS_FP16, bool RENORM, bool HAS_PAD, bool USE_PDL>
__global__ void __launch_bounds__(32) ernie55_routing_512_top10_32t_kernel(
    const void* __restrict__ scores_raw,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ pad_ptr,
    float* __restrict__ weights_out,
    int32_t* __restrict__ ids_out,
    int64_t stride
) {
    const int64_t row = blockIdx.x;
    const int lane = threadIdx.x;
#if __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) cudaGridDependencySynchronize();
#endif
    if constexpr (HAS_PAD) {
        if (pad_ptr[row] != 0) {
            if (lane < kTopK) { weights_out[row * kTopK + lane] = 0.0f; ids_out[row * kTopK + lane] = -1; }
#if __CUDA_ARCH__ >= 900
            if constexpr (USE_PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
    }
    uint64_t keys[16];
    float scs[16];
    const int64_t row_off = row * stride;
    if constexpr (IS_FP16) {
        const __half* __restrict__ sp = reinterpret_cast<const __half*>(scores_raw) + row_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int e = lane + j * 32;
            float sc = __half2float(sp[e]);
            float s = sc + bias[e];
            s = (s == s && s > -3.4028234663852886e38f) ? s : -3.4028234663852886e38f;
            scs[j] = sc;
            keys[j] = make_key(s, e);
        }
    } else {
        const float* __restrict__ sp = reinterpret_cast<const float*>(scores_raw) + row_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int e = lane + j * 32;
            float sc = sp[e];
            float s = sc + bias[e];
            s = (s == s && s > -3.4028234663852886e38f) ? s : -3.4028234663852886e38f;
            scs[j] = sc;
            keys[j] = make_key(s, e);
        }
    }

    int my_id = kE;
    uint32_t my_uval = 0u;
    float my_w = 0.0f;

    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        uint64_t best = keys[0];
        #pragma unroll
        for (int j = 1; j < 16; ++j) best = (keys[j] > best) ? keys[j] : best;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            uint64_t o = __shfl_xor_sync(0xffffffffu, best, off);
            best = (o > best) ? o : best;
        }
        int win_idx = 511 - static_cast<int>(best & 0xffffULL);
        int win_lane = win_idx & 31;
        int win_j = win_idx >> 5;
        float win_sc = 0.0f;
        if (lane == win_lane) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j == win_j) { win_sc = scs[j]; keys[j] = 0ULL; }
            }
        }
        win_sc = __shfl_sync(0xffffffffu, win_sc, win_lane);
        if (lane == k) {
            my_id = win_idx;
            my_uval = static_cast<uint32_t>(best >> 16);
            my_w = win_sc;
        }
    }

    uint32_t kth_uval = __shfl_sync(0xffffffffu, my_uval, kTopK - 1);
    int my_key = (lane < kTopK) ? ((my_uval > kth_uval) ? my_id : (my_id + kE)) : 1000000;
    int slot = 0;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        int ok = __shfl_sync(0xffffffffu, my_key, k);
        if (ok < my_key) slot += 1;
    }
    __shared__ int32_t s_ids[16];
    __shared__ float s_ws[16];
    if (lane < 16) { s_ws[lane] = 0.0f; s_ids[lane] = 0; }
    __syncwarp();
    if (lane < kTopK) { s_ids[slot] = my_id; s_ws[slot] = my_w; }
    __syncwarp();
    float w_ord = (lane < 16) ? s_ws[lane] : 0.0f;
    int32_t id_ord = (lane < kTopK) ? s_ids[lane] : 0;
    if constexpr (RENORM) {
        float sum = w_ord;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        w_ord = __fdiv_rn(w_ord, fmaxf(sum, 1e-20f));
    }
    if (lane < kTopK) {
        weights_out[row * kTopK + lane] = w_ord * scale[id_ord];
        ids_out[row * kTopK + lane] = id_ord;
    }
#if __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename Fn, typename... Args>
inline void launch_pdl(int grid, int block, cudaStream_t stream, Fn fn, Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.blockDim = dim3(block, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, fn, args...);
}

template <bool IS_FP16, bool RENORM, bool HAS_PAD>
inline void dispatch_routing(
    const void* scores, const float* bias, const float* scale, const uint8_t* pad,
    float* weights, int32_t* ids, int64_t num_tokens, int64_t stride, int use_pdl, int mode, cudaStream_t stream
) {
    int grid = static_cast<int>(num_tokens);
    if (mode == 256) {
        if (use_pdl) {
            launch_pdl(grid, 256, stream, ernie55_routing_512_top10_256t_kernel<IS_FP16, RENORM, HAS_PAD, true>,
                       scores, bias, scale, pad, weights, ids, stride);
        } else {
            ernie55_routing_512_top10_256t_kernel<IS_FP16, RENORM, HAS_PAD, false><<<grid, 256, 0, stream>>>(
                scores, bias, scale, pad, weights, ids, stride);
        }
    } else {
        if (use_pdl) {
            launch_pdl(grid, 32, stream, ernie55_routing_512_top10_32t_kernel<IS_FP16, RENORM, HAS_PAD, true>,
                       scores, bias, scale, pad, weights, ids, stride);
        } else {
            ernie55_routing_512_top10_32t_kernel<IS_FP16, RENORM, HAS_PAD, false><<<grid, 32, 0, stream>>>(
                scores, bias, scale, pad, weights, ids, stride);
        }
    }
}

} // namespace

extern "C" {

void ernie55_fast_routing_512_top10(
    uint64_t scores_ptr, uint64_t bias_ptr, uint64_t scale_ptr, uint64_t pad_ptr,
    uint64_t weights_ptr, uint64_t ids_ptr, int64_t num_tokens, int64_t stride,
    int is_fp16, int renorm, int use_pdl, uint64_t stream_u64
) {
    if (num_tokens <= 0) return;
    const void* scores = reinterpret_cast<const void*>(scores_ptr);
    const float* bias = reinterpret_cast<const float*>(bias_ptr);
    const float* scale = reinterpret_cast<const float*>(scale_ptr);
    const uint8_t* pad = reinterpret_cast<const uint8_t*>(pad_ptr);
    float* weights = reinterpret_cast<float*>(weights_ptr);
    int32_t* ids = reinterpret_cast<int32_t*>(ids_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const int has_pad = (pad_ptr != 0) ? 1 : 0;
    // Use 256-thread (8-warp) for decode (<=512 tokens -> 2 elems/thread!), 32-thread for huge prefill!
    int mode = 32;
    int key = (is_fp16 ? 4 : 0) | (renorm ? 2 : 0) | has_pad;
    switch (key) {
        case 0: dispatch_routing<false, false, false>(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 1: dispatch_routing<false, false, true >(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 2: dispatch_routing<false, true,  false>(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 3: dispatch_routing<false, true,  true >(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 4: dispatch_routing<true,  false, false>(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 5: dispatch_routing<true,  false, true >(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 6: dispatch_routing<true,  true,  false>(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 7: dispatch_routing<true,  true,  true >(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
    }
}

void ernie55_fast_routing_bench_mode(
    uint64_t scores_ptr, uint64_t bias_ptr, uint64_t scale_ptr, uint64_t pad_ptr,
    uint64_t weights_ptr, uint64_t ids_ptr, int64_t num_tokens, int64_t stride,
    int is_fp16, int renorm, int use_pdl, int mode, uint64_t stream_u64
) {
    if (num_tokens <= 0) return;
    const void* scores = reinterpret_cast<const void*>(scores_ptr);
    const float* bias = reinterpret_cast<const float*>(bias_ptr);
    const float* scale = reinterpret_cast<const float*>(scale_ptr);
    const uint8_t* pad = reinterpret_cast<const uint8_t*>(pad_ptr);
    float* weights = reinterpret_cast<float*>(weights_ptr);
    int32_t* ids = reinterpret_cast<int32_t*>(ids_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const int has_pad = (pad_ptr != 0) ? 1 : 0;
    int key = (is_fp16 ? 4 : 0) | (renorm ? 2 : 0) | has_pad;
    switch (key) {
        case 0: dispatch_routing<false, false, false>(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 1: dispatch_routing<false, false, true >(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 2: dispatch_routing<false, true,  false>(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 3: dispatch_routing<false, true,  true >(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 4: dispatch_routing<true,  false, false>(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 5: dispatch_routing<true,  false, true >(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 6: dispatch_routing<true,  true,  false>(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
        case 7: dispatch_routing<true,  true,  true >(scores, bias, scale, pad, weights, ids, num_tokens, stride, use_pdl, mode, stream); break;
    }
}

} // extern "C"
