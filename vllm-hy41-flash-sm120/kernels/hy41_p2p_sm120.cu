// hy41_p2p_sm120.cu — SM120 TP=2 PCIe P2P IPC fused collectives for Hy4.1-Flash (Wave 3):
//   1. hy41_fused_ar_rmsnorm_tp2:     1-kernel P2P AllReduce + optional residual + RMSNorm (H=3072, M<=512)
//   2. hy41_fast_ar_tp2:              1-kernel P2P AllReduce for arbitrary BF16 shapes (up to 8 MiB, 5 tiers)
//   3. hy41_fast_allgather_tp2:       1-kernel P2P AllGather (dim=0 or dim=-1, dtype-agnostic uint4, up to 32 MiB/rank)
//   4. hy41_fast_argmax_tp2:          1-CTA P2P vocab-parallel greedy argmax (batch<=128)
//   5. hy41_fused_add_p2p_argmax_tp2: 2-stage fused BF16 (base+delta) multi-CTA local argmax + P2P global argmax
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace {

constexpr int kNSlots = 4;
constexpr int kMaxNormRows = 512;
constexpr int kNormH = 3072;
constexpr int kNormThreads = 384; // 384 * 8 bf16 = 3072 (exact 1 uint4/thread!)
constexpr int kNormWarps = 12;

constexpr int kARThreads = 256;
constexpr int kNTiers = 5;
// Tier 0: <=   256 u4 (  4 KiB, DFly LC [B, 128])            ->   1 CTA
// Tier 1: <= 16384 u4 (256 KiB, [8, 3072], [8, 15360])       ->  16 CTAs (reg cached!)
// Tier 2: <= 65536 u4 (  1 MiB, [64, 3072])                  ->  64 CTAs (reg cached!)
// Tier 3: <=262144 u4 (  4 MiB, Engram C8 [64, 15360] 1.97M) -> 128 CTAs (reg cached up to 2 MiB!)
// Tier 4: <=524288 u4 (  8 MiB, Engram C16 [128, 15360])     -> 128 CTAs
constexpr int kTierCtas[kNTiers]  = {1, 16, 64, 128, 128};
constexpr int kTierMaxU4[kNTiers] = {256, 16384, 65536, 262144, 524288};

// AllGather tiers (per-rank payload in uint4 = 16 bytes):
// AG Tier 0: <=  65536 u4 ( 1 MiB, C1 target lm_head BF16)          ->  64 CTAs
// AG Tier 1: <=2097152 u4 (32 MiB, C4..C16 target lm_head BF16/FP32)-> 128 CTAs
constexpr int kAGThreads = 256;
constexpr int kNAGTiers = 2;
constexpr int kAGTierCtas[kNAGTiers]  = {64, 128};
constexpr int kAGTierMaxU4[kNAGTiers] = {65536, 2097152};

constexpr int kMaxArgmaxBatch = 128;
constexpr int kMaxArgmaxSplitK = 32;

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 add_bf16_u4(uint4 a, uint4 b) {
    uint4 r;
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r2[i] = __hadd2(a2[i], b2[i]);
    }
    return r;
}

template <bool HAS_RESIDUAL, bool WRITE_RES>
__global__ void __launch_bounds__(kNormThreads) hy41_fused_ar_rmsnorm_tp2_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ residual,
    const uint4* __restrict__ gamma,
    uint4* __restrict__ norm_out,
    uint4* __restrict__ res_out,
    float eps,
    uint4* __restrict__ peer_rbuf,
    uint32_t* __restrict__ peer_flags,
    const uint4* __restrict__ my_rbuf,
    const uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ ctrl,
    uint32_t* __restrict__ err_flag
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..383

    __shared__ uint32_t s_seq;
    __shared__ float s_warp[kNormWarps];
    __shared__ float s_inv_rms;

    if (tid == 0) {
        uint32_t seq = ctrl[row] + 1u;
        ctrl[row] = seq;
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & (kNSlots - 1));

    const size_t row_off = static_cast<size_t>(row) * kNormThreads + tid;
    const size_t buf_off = (static_cast<size_t>(slot) * kMaxNormRows + row) * kNormThreads + tid;

    // 1. Load local partial into register & push coalesced 6 KiB row to peer over PCIe
    uint4 v = x[row_off];
    peer_rbuf[buf_off] = v;

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(peer_flags + slot * kMaxNormRows + row, seq);
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        const uint32_t* mf = my_flags + slot * kMaxNormRows + row;
        while (ld_acquire_sys_u32(mf) < seq) {
            uint64_t now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - t0 > 30000000000ULL) {
                atomicAdd(err_flag, 1u);
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    // 2. Read peer partial, reduce in BF16 (matching TP all-reduce), optional residual add
    uint4 p = __ldcg(my_rbuf + buf_off);
    uint4 s = add_bf16_u4(v, p);
    if constexpr (HAS_RESIDUAL) {
        s = add_bf16_u4(s, residual[row_off]);
    }
    if constexpr (WRITE_RES) {
        res_out[row_off] = s;
    }

    // 3. FP32 sum-of-squares across 8 elements per thread -> warp + block reduce
    const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&s);
    float vals[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float f = __bfloat162float(sb[i]);
        vals[i] = f;
        sq += f * f;
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_warp[warp] = sq;
    }
    __syncthreads();

    if (warp == 0) {
        float wsum = (lane < kNormWarps) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, mask);
        }
        if (lane == 0) {
            s_inv_rms = rsqrtf(wsum * (1.0f / static_cast<float>(kNormH)) + eps);
        }
    }
    __syncthreads();

    // 4. Scale by inv_rms * gamma and write norm_out
    const float inv_rms = s_inv_rms;
    uint4 g = gamma[tid];
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&g);
    uint4 out_v;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16(vals[i] * inv_rms * __bfloat162float(gb[i]));
    }
    norm_out[row_off] = out_v;
}

template <int N_CTAS>
__global__ void __launch_bounds__(kARThreads) hy41_fast_ar_tp2_kernel(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    int n_u4,
    int max_slot_u4,
    uint4* __restrict__ peer_rbuf,
    uint32_t* __restrict__ peer_flags,
    const uint4* __restrict__ my_rbuf,
    const uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ ctrl,
    uint32_t* __restrict__ err_flag
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t seq = ctrl[b] + 1u;
        ctrl[b] = seq;
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & (kNSlots - 1));

    const int base = static_cast<int>((static_cast<int64_t>(n_u4) * b) / N_CTAS);
    const int end  = static_cast<int>((static_cast<int64_t>(n_u4) * (b + 1)) / N_CTAS);
    const int count = end - base;

    uint4* __restrict__ p_dst = peer_rbuf + static_cast<size_t>(slot) * max_slot_u4 + base;
    const uint4* __restrict__ m_src = my_rbuf + static_cast<size_t>(slot) * max_slot_u4 + base;
    const uint4* __restrict__ x_base = x + base;
    uint4* __restrict__ o_base = out + base;

    if (count <= 4 * kARThreads) {
        uint4 reg[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * kARThreads;
            if (i < count) {
                uint4 v = x_base[i];
                reg[k] = v;
                p_dst[i] = v;
            }
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_release_sys_u32(peer_flags + slot * N_CTAS + b, seq);
            uint64_t t0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            const uint32_t* mf = my_flags + slot * N_CTAS + b;
            while (ld_acquire_sys_u32(mf) < seq) {
                uint64_t now;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                if (now - t0 > 30000000000ULL) {
                    atomicAdd(err_flag, 1u);
                    break;
                }
            }
            __threadfence_system();
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * kARThreads;
            if (i < count) {
                o_base[i] = add_bf16_u4(reg[k], __ldcg(m_src + i));
            }
        }
    } else {
        for (int i = tid; i < count; i += kARThreads) {
            p_dst[i] = x_base[i];
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_release_sys_u32(peer_flags + slot * N_CTAS + b, seq);
            uint64_t t0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            const uint32_t* mf = my_flags + slot * N_CTAS + b;
            while (ld_acquire_sys_u32(mf) < seq) {
                uint64_t now;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                if (now - t0 > 30000000000ULL) {
                    atomicAdd(err_flag, 1u);
                    break;
                }
            }
            __threadfence_system();
        }
        __syncthreads();
        for (int i = tid; i < count; i += kARThreads) {
            o_base[i] = add_bf16_u4(x_base[i], __ldcg(m_src + i));
        }
    }
}

// Single-kernel TP=2 P2P AllGather (dtype-agnostic uint4):
//   - LAST_DIM == false (dim == 0): out is [2, total_u4]; writes local to rank*total_u4, peer to (1-rank)*total_u4.
//   - LAST_DIM == true  (dim == -1): in is [M, row_u4], out is [M, 2*row_u4]; writes directly into interleaved contiguous [M, 2*row_u4].
template <int N_CTAS, bool LAST_DIM>
__global__ void __launch_bounds__(kAGThreads) hy41_fast_allgather_tp2_kernel(
    const uint4* __restrict__ in_buf,
    uint4* __restrict__ out_buf,
    int total_u4,
    int row_u4,
    int rank,
    int max_slot_u4,
    uint4* __restrict__ peer_rbuf,
    uint32_t* __restrict__ peer_flags,
    const uint4* __restrict__ my_rbuf,
    const uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ ctrl,
    uint32_t* __restrict__ err_flag
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t seq = ctrl[b] + 1u;
        ctrl[b] = seq;
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & (kNSlots - 1));

    const int base = static_cast<int>((static_cast<int64_t>(total_u4) * b) / N_CTAS);
    const int end  = static_cast<int>((static_cast<int64_t>(total_u4) * (b + 1)) / N_CTAS);
    const int count = end - base;

    uint4* __restrict__ p_dst = peer_rbuf + static_cast<size_t>(slot) * max_slot_u4 + base;
    const uint4* __restrict__ m_src = my_rbuf + static_cast<size_t>(slot) * max_slot_u4 + base;
    const uint4* __restrict__ in_base = in_buf + base;

    // 1. Push to peer FIRST so PCIe link starts transferring immediately
    for (int i = tid; i < count; i += kAGThreads) {
        p_dst[i] = in_base[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(peer_flags + slot * N_CTAS + b, seq);
    }

    // 2. While peer PCIe transfer is in flight, write local half directly into out_buf
    const int my_half = rank;
    const int peer_half = 1 - rank;
    if constexpr (!LAST_DIM) {
        uint4* __restrict__ my_out = out_buf + static_cast<size_t>(my_half) * total_u4 + base;
        for (int i = tid; i < count; i += kAGThreads) {
            my_out[i] = in_base[i];
        }
    } else {
        const size_t my_col_off = static_cast<size_t>(my_half) * row_u4;
        const size_t out_stride = static_cast<size_t>(row_u4) * 2;
        for (int i = tid; i < count; i += kAGThreads) {
            int g = base + i;
            int row = g / row_u4;
            int col = g - row * row_u4;
            out_buf[static_cast<size_t>(row) * out_stride + my_col_off + col] = in_base[i];
        }
    }

    // 3. Wait for peer chunk to arrive in my_rbuf
    if (tid == 0) {
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        const uint32_t* mf = my_flags + slot * N_CTAS + b;
        while (ld_acquire_sys_u32(mf) < seq) {
            uint64_t now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - t0 > 30000000000ULL) {
                atomicAdd(err_flag, 1u);
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    // 4. Write peer chunk directly into final contiguous out_buf
    if constexpr (!LAST_DIM) {
        uint4* __restrict__ peer_out = out_buf + static_cast<size_t>(peer_half) * total_u4 + base;
        for (int i = tid; i < count; i += kAGThreads) {
            peer_out[i] = __ldcg(m_src + i);
        }
    } else {
        const size_t peer_col_off = static_cast<size_t>(peer_half) * row_u4;
        const size_t out_stride = static_cast<size_t>(row_u4) * 2;
        for (int i = tid; i < count; i += kAGThreads) {
            int g = base + i;
            int row = g / row_u4;
            int col = g - row * row_u4;
            out_buf[static_cast<size_t>(row) * out_stride + peer_col_off + col] = __ldcg(m_src + i);
        }
    }
}

struct alignas(16) ArgmaxPair {
    float val;
    int32_t pad;
    int64_t idx;
};

__global__ void __launch_bounds__(kMaxArgmaxBatch) hy41_fast_argmax_tp2_kernel(
    const float* __restrict__ local_vals,
    const int64_t* __restrict__ local_idxs,
    int64_t* __restrict__ out_idxs,
    int batch,
    uint4* __restrict__ peer_rbuf,
    uint32_t* __restrict__ peer_flags,
    const uint4* __restrict__ my_rbuf,
    const uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ ctrl,
    uint32_t* __restrict__ err_flag
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t seq = ctrl[0] + 1u;
        ctrl[0] = seq;
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & (kNSlots - 1));

    float my_val = 0.0f;
    int64_t my_idx = 0;
    if (tid < batch) {
        my_val = local_vals[tid];
        my_idx = local_idxs[tid];
        ArgmaxPair pair{my_val, 0, my_idx};
        peer_rbuf[slot * kMaxArgmaxBatch + tid] = *reinterpret_cast<const uint4*>(&pair);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(peer_flags + slot, seq);
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        const uint32_t* mf = my_flags + slot;
        while (ld_acquire_sys_u32(mf) < seq) {
            uint64_t now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - t0 > 30000000000ULL) {
                atomicAdd(err_flag, 1u);
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    if (tid < batch) {
        uint4 raw = __ldcg(my_rbuf + slot * kMaxArgmaxBatch + tid);
        const ArgmaxPair* pp = reinterpret_cast<const ArgmaxPair*>(&raw);
        bool take_peer = (pp->val > my_val) || (pp->val == my_val && pp->idx < my_idx);
        out_idxs[tid] = take_peer ? pp->idx : my_idx;
    }
}

// Stage 1 of fused BF16 (base + delta) multi-CTA local argmax:
// Grid: (split_k, batch), Block: 256 threads.
template <bool HAS_DELTA>
__global__ void __launch_bounds__(256) hy41_add_argmax_stage1_kernel(
    const uint4* __restrict__ base,
    const uint4* __restrict__ delta,
    int v_u4,
    int64_t vocab_start,
    int split_k,
    float* __restrict__ partial_vals,
    int64_t* __restrict__ partial_idxs
) {
    const int k = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;

    const int start_u4 = (v_u4 * k) / split_k;
    const int end_u4   = (v_u4 * (k + 1)) / split_k;
    const uint4* b_row = base + static_cast<size_t>(row) * v_u4;
    const uint4* d_row = HAS_DELTA ? (delta + static_cast<size_t>(row) * v_u4) : nullptr;

    float best_val = -3.402823466e+38f;
    int64_t best_idx = 0x7fffffffffffffffLL;

    for (int i = start_u4 + tid; i < end_u4; i += 256) {
        uint4 v = b_row[i];
        if constexpr (HAS_DELTA) {
            v = add_bf16_u4(v, d_row[i]);
        }
        const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&v);
        int64_t base_col = vocab_start + (static_cast<int64_t>(i) << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float f = __bfloat162float(vb[j]);
            int64_t idx = base_col + j;
            if (f > best_val || (f == best_val && idx < best_idx)) {
                best_val = f;
                best_idx = idx;
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_val, mask);
        int64_t oi = __shfl_xor_sync(0xffffffffu, best_idx, mask);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ int64_t s_idx[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_val[lane] : -3.402823466e+38f;
        int64_t bi = (lane < 8) ? s_idx[lane] : 0x7fffffffffffffffLL;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            int64_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            partial_vals[row * split_k + k] = bv;
            partial_idxs[row * split_k + k] = bi;
        }
    }
}

__global__ void __launch_bounds__(kMaxArgmaxBatch) hy41_add_argmax_stage2_p2p_kernel(
    const float* __restrict__ partial_vals,
    const int64_t* __restrict__ partial_idxs,
    int64_t* __restrict__ out_idxs,
    int batch,
    int split_k,
    uint4* __restrict__ peer_rbuf,
    uint32_t* __restrict__ peer_flags,
    const uint4* __restrict__ my_rbuf,
    const uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ ctrl,
    uint32_t* __restrict__ err_flag
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t seq = ctrl[0] + 1u;
        ctrl[0] = seq;
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const int slot = static_cast<int>(seq & (kNSlots - 1));

    float my_val = -3.402823466e+38f;
    int64_t my_idx = 0x7fffffffffffffffLL;
    if (tid < batch) {
        const float* pv = partial_vals + tid * split_k;
        const int64_t* pi = partial_idxs + tid * split_k;
        for (int k = 0; k < split_k; ++k) {
            float v = pv[k];
            int64_t idx = pi[k];
            if (v > my_val || (v == my_val && idx < my_idx)) {
                my_val = v;
                my_idx = idx;
            }
        }
        ArgmaxPair pair{my_val, 0, my_idx};
        peer_rbuf[slot * kMaxArgmaxBatch + tid] = *reinterpret_cast<const uint4*>(&pair);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(peer_flags + slot, seq);
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        const uint32_t* mf = my_flags + slot;
        while (ld_acquire_sys_u32(mf) < seq) {
            uint64_t now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - t0 > 30000000000ULL) {
                atomicAdd(err_flag, 1u);
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    if (tid < batch) {
        uint4 raw = __ldcg(my_rbuf + slot * kMaxArgmaxBatch + tid);
        const ArgmaxPair* pp = reinterpret_cast<const ArgmaxPair*>(&raw);
        bool take_peer = (pp->val > my_val) || (pp->val == my_val && pp->idx < my_idx);
        out_idxs[tid] = take_peer ? pp->idx : my_idx;
    }
}

} // namespace

struct TierBuf {
    int n_ctas;
    int max_slot_u4;
    uint4* my_rbuf;
    uint4* peer_rbuf;
    uint32_t* my_flags;
    uint32_t* peer_flags;
    uint32_t* ctrl;
};

struct Hy41P2PState {
    int rank;
    int my_dev;
    int peer_dev;
    bool attached;

    uint4* my_rbuf_base;
    uint4* peer_rbuf_base;
    uint32_t* my_flags_base;
    uint32_t* peer_flags_base;
    uint32_t* ctrl_base;
    uint32_t* err_flag;

    float* am_partial_vals;
    int64_t* am_partial_idxs;

    uint4* norm_my_rbuf;
    uint4* norm_peer_rbuf;
    uint32_t* norm_my_flags;
    uint32_t* norm_peer_flags;
    uint32_t* norm_ctrl;

    TierBuf tiers[kNTiers];
    TierBuf ag_tiers[kNAGTiers];

    uint4* am_my_rbuf;
    uint4* am_peer_rbuf;
    uint32_t* am_my_flags;
    uint32_t* am_peer_flags;
    uint32_t* am_ctrl;
};

static inline int pick_ar_tier(int n_u4) {
    for (int t = 0; t < kNTiers - 1; ++t) {
        if (n_u4 <= kTierMaxU4[t]) return t;
    }
    return kNTiers - 1;
}

static inline int pick_ag_tier(int n_u4) {
    return (n_u4 <= kAGTierMaxU4[0]) ? 0 : 1;
}

extern "C" {

void* hy41_p2p_create(int rank, int my_dev, int peer_dev, uint8_t* out_rbuf_ipc, uint8_t* out_flags_ipc) {
    if (cudaSetDevice(my_dev) != cudaSuccess) return nullptr;
    int can = 0;
    cudaDeviceCanAccessPeer(&can, my_dev, peer_dev);
    if (!can) return nullptr;
    cudaError_t e = cudaDeviceEnablePeerAccess(peer_dev, 0);
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return nullptr;
    cudaGetLastError();

    Hy41P2PState* st = new Hy41P2PState();
    memset(st, 0, sizeof(*st));
    st->rank = rank;
    st->my_dev = my_dev;
    st->peer_dev = peer_dev;

    size_t norm_u4 = static_cast<size_t>(kNSlots) * kMaxNormRows * kNormThreads;
    size_t norm_f  = static_cast<size_t>(kNSlots) * kMaxNormRows;
    size_t norm_c  = static_cast<size_t>(kMaxNormRows);

    size_t ar_u4 = 0, ar_f = 0, ar_c = 0;
    for (int t = 0; t < kNTiers; ++t) {
        ar_u4 += static_cast<size_t>(kNSlots) * kTierMaxU4[t];
        ar_f  += static_cast<size_t>(kNSlots) * kTierCtas[t];
        ar_c  += static_cast<size_t>(kTierCtas[t]);
    }

    size_t ag_u4 = 0, ag_f = 0, ag_c = 0;
    for (int t = 0; t < kNAGTiers; ++t) {
        ag_u4 += static_cast<size_t>(kNSlots) * kAGTierMaxU4[t];
        ag_f  += static_cast<size_t>(kNSlots) * kAGTierCtas[t];
        ag_c  += static_cast<size_t>(kAGTierCtas[t]);
    }

    size_t am_u4 = static_cast<size_t>(kNSlots) * kMaxArgmaxBatch;
    size_t am_f  = static_cast<size_t>(kNSlots);
    size_t am_c  = 1;

    size_t tot_u4 = norm_u4 + ar_u4 + ag_u4 + am_u4;
    size_t tot_f  = norm_f + ar_f + ag_f + am_f;
    size_t tot_c  = norm_c + ar_c + ag_c + am_c;

    if (cudaMalloc(&st->my_rbuf_base, tot_u4 * sizeof(uint4)) != cudaSuccess ||
        cudaMalloc(&st->my_flags_base, tot_f * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&st->ctrl_base, tot_c * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&st->err_flag, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&st->am_partial_vals, static_cast<size_t>(kMaxArgmaxBatch) * kMaxArgmaxSplitK * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&st->am_partial_idxs, static_cast<size_t>(kMaxArgmaxBatch) * kMaxArgmaxSplitK * sizeof(int64_t)) != cudaSuccess) {
        if (st->my_rbuf_base) cudaFree(st->my_rbuf_base);
        if (st->my_flags_base) cudaFree(st->my_flags_base);
        if (st->ctrl_base) cudaFree(st->ctrl_base);
        if (st->err_flag) cudaFree(st->err_flag);
        if (st->am_partial_vals) cudaFree(st->am_partial_vals);
        if (st->am_partial_idxs) cudaFree(st->am_partial_idxs);
        delete st;
        return nullptr;
    }
    cudaMemset(st->my_flags_base, 0, tot_f * sizeof(uint32_t));
    cudaMemset(st->ctrl_base, 0, tot_c * sizeof(uint32_t));
    cudaMemset(st->err_flag, 0, sizeof(uint32_t));

    size_t off_u4 = 0, off_f = 0, off_c = 0;
    st->norm_my_rbuf  = st->my_rbuf_base + off_u4; off_u4 += norm_u4;
    st->norm_my_flags = st->my_flags_base + off_f; off_f  += norm_f;
    st->norm_ctrl     = st->ctrl_base + off_c;     off_c  += norm_c;

    for (int t = 0; t < kNTiers; ++t) {
        st->tiers[t].n_ctas = kTierCtas[t];
        st->tiers[t].max_slot_u4 = kTierMaxU4[t];
        st->tiers[t].my_rbuf  = st->my_rbuf_base + off_u4; off_u4 += static_cast<size_t>(kNSlots) * kTierMaxU4[t];
        st->tiers[t].my_flags = st->my_flags_base + off_f; off_f  += static_cast<size_t>(kNSlots) * kTierCtas[t];
        st->tiers[t].ctrl     = st->ctrl_base + off_c;     off_c  += static_cast<size_t>(kTierCtas[t]);
    }

    for (int t = 0; t < kNAGTiers; ++t) {
        st->ag_tiers[t].n_ctas = kAGTierCtas[t];
        st->ag_tiers[t].max_slot_u4 = kAGTierMaxU4[t];
        st->ag_tiers[t].my_rbuf  = st->my_rbuf_base + off_u4; off_u4 += static_cast<size_t>(kNSlots) * kAGTierMaxU4[t];
        st->ag_tiers[t].my_flags = st->my_flags_base + off_f; off_f  += static_cast<size_t>(kNSlots) * kAGTierCtas[t];
        st->ag_tiers[t].ctrl     = st->ctrl_base + off_c;     off_c  += static_cast<size_t>(kAGTierCtas[t]);
    }

    st->am_my_rbuf  = st->my_rbuf_base + off_u4;
    st->am_my_flags = st->my_flags_base + off_f;
    st->am_ctrl     = st->ctrl_base + off_c;

    cudaIpcMemHandle_t h_rbuf, h_flags;
    if (cudaIpcGetMemHandle(&h_rbuf, st->my_rbuf_base) != cudaSuccess ||
        cudaIpcGetMemHandle(&h_flags, st->my_flags_base) != cudaSuccess) {
        cudaFree(st->my_rbuf_base);
        cudaFree(st->my_flags_base);
        cudaFree(st->ctrl_base);
        cudaFree(st->err_flag);
        cudaFree(st->am_partial_vals);
        cudaFree(st->am_partial_idxs);
        delete st;
        return nullptr;
    }
    memcpy(out_rbuf_ipc, &h_rbuf, sizeof(h_rbuf));
    memcpy(out_flags_ipc, &h_flags, sizeof(h_flags));
    return st;
}

int hy41_p2p_attach(void* handle, const uint8_t* peer_rbuf_ipc, const uint8_t* peer_flags_ipc) {
    Hy41P2PState* st = reinterpret_cast<Hy41P2PState*>(handle);
    if (!st) return -1;
    cudaSetDevice(st->my_dev);
    cudaIpcMemHandle_t h_rbuf, h_flags;
    memcpy(&h_rbuf, peer_rbuf_ipc, sizeof(h_rbuf));
    memcpy(&h_flags, peer_flags_ipc, sizeof(h_flags));
    if (cudaIpcOpenMemHandle(reinterpret_cast<void**>(&st->peer_rbuf_base), h_rbuf, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess) return -2;
    if (cudaIpcOpenMemHandle(reinterpret_cast<void**>(&st->peer_flags_base), h_flags, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess) return -3;

    size_t norm_u4 = static_cast<size_t>(kNSlots) * kMaxNormRows * kNormThreads;
    size_t norm_f  = static_cast<size_t>(kNSlots) * kMaxNormRows;
    size_t off_u4 = 0, off_f = 0;

    st->norm_peer_rbuf  = st->peer_rbuf_base + off_u4; off_u4 += norm_u4;
    st->norm_peer_flags = st->peer_flags_base + off_f; off_f  += norm_f;

    for (int t = 0; t < kNTiers; ++t) {
        st->tiers[t].peer_rbuf  = st->peer_rbuf_base + off_u4; off_u4 += static_cast<size_t>(kNSlots) * kTierMaxU4[t];
        st->tiers[t].peer_flags = st->peer_flags_base + off_f; off_f  += static_cast<size_t>(kNSlots) * kTierCtas[t];
    }

    for (int t = 0; t < kNAGTiers; ++t) {
        st->ag_tiers[t].peer_rbuf  = st->peer_rbuf_base + off_u4; off_u4 += static_cast<size_t>(kNSlots) * kAGTierMaxU4[t];
        st->ag_tiers[t].peer_flags = st->peer_flags_base + off_f; off_f  += static_cast<size_t>(kNSlots) * kAGTierCtas[t];
    }

    st->am_peer_rbuf  = st->peer_rbuf_base + off_u4;
    st->am_peer_flags = st->peer_flags_base + off_f;
    st->attached = true;
    return 0;
}

int hy41_fused_ar_rmsnorm(
    void* handle, const void* x, const void* residual, const void* gamma,
    void* norm_out, void* res_out, float eps, int M, int use_pdl, void* stream_ptr
) {
    (void)use_pdl;
    Hy41P2PState* st = reinterpret_cast<Hy41P2PState*>(handle);
    if (!st || !st->attached || M <= 0 || M > kMaxNormRows) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint4* xp = reinterpret_cast<const uint4*>(x);
    const uint4* rp = reinterpret_cast<const uint4*>(residual);
    const uint4* gp = reinterpret_cast<const uint4*>(gamma);
    uint4* np = reinterpret_cast<uint4*>(norm_out);
    uint4* rop = reinterpret_cast<uint4*>(res_out);

    auto launch = [&](auto has_res_tag, auto write_res_tag) {
        constexpr bool HR = decltype(has_res_tag)::value;
        constexpr bool WR = decltype(write_res_tag)::value;
        hy41_fused_ar_rmsnorm_tp2_kernel<HR, WR><<<M, kNormThreads, 0, stream>>>(
            xp, rp, gp, np, rop, eps,
            st->norm_peer_rbuf, st->norm_peer_flags,
            st->norm_my_rbuf, st->norm_my_flags, st->norm_ctrl, st->err_flag);
    };
    if (rp != nullptr) {
        if (rop != nullptr) launch(std::true_type{}, std::true_type{});
        else                launch(std::true_type{}, std::false_type{});
    } else {
        if (rop != nullptr) launch(std::false_type{}, std::true_type{});
        else                launch(std::false_type{}, std::false_type{});
    }
    return 0;
}

int hy41_fast_ar(void* handle, const void* x, void* out, int numel_bf16, int use_pdl, void* stream_ptr) {
    (void)use_pdl;
    Hy41P2PState* st = reinterpret_cast<Hy41P2PState*>(handle);
    if (!st || !st->attached || numel_bf16 <= 0 || (numel_bf16 & 7) != 0) return -1;
    int n_u4 = numel_bf16 >> 3;
    if (n_u4 > kTierMaxU4[kNTiers - 1]) return -2;
    int t = pick_ar_tier(n_u4);
    TierBuf& tb = st->tiers[t];
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint4* xp = reinterpret_cast<const uint4*>(x);
    uint4* op = reinterpret_cast<uint4*>(out);

    auto run_tier = [&](auto ctas_tag) {
        constexpr int NC = decltype(ctas_tag)::value;
        hy41_fast_ar_tp2_kernel<NC><<<NC, kARThreads, 0, stream>>>(
            xp, op, n_u4, tb.max_slot_u4, tb.peer_rbuf, tb.peer_flags, tb.my_rbuf, tb.my_flags, tb.ctrl, st->err_flag);
    };
    if (t == 0)      run_tier(std::integral_constant<int, kTierCtas[0]>{});
    else if (t == 1) run_tier(std::integral_constant<int, kTierCtas[1]>{});
    else if (t == 2) run_tier(std::integral_constant<int, kTierCtas[2]>{});
    else             run_tier(std::integral_constant<int, kTierCtas[3]>{});
    return 0;
}

int hy41_fast_allgather(
    void* handle, const void* in_buf, void* out_buf,
    int total_u4, int row_u4, int last_dim, void* stream_ptr
) {
    Hy41P2PState* st = reinterpret_cast<Hy41P2PState*>(handle);
    if (!st || !st->attached || total_u4 <= 0 || total_u4 > kAGTierMaxU4[kNAGTiers - 1]) return -1;
    if (last_dim && (row_u4 <= 0 || (total_u4 % row_u4) != 0)) return -2;
    int t = pick_ag_tier(total_u4);
    TierBuf& tb = st->ag_tiers[t];
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint4* ip = reinterpret_cast<const uint4*>(in_buf);
    uint4* op = reinterpret_cast<uint4*>(out_buf);

    if (t == 0) {
        if (last_dim) {
            hy41_fast_allgather_tp2_kernel<kAGTierCtas[0], true><<<kAGTierCtas[0], kAGThreads, 0, stream>>>(
                ip, op, total_u4, row_u4, st->rank, tb.max_slot_u4,
                tb.peer_rbuf, tb.peer_flags, tb.my_rbuf, tb.my_flags, tb.ctrl, st->err_flag);
        } else {
            hy41_fast_allgather_tp2_kernel<kAGTierCtas[0], false><<<kAGTierCtas[0], kAGThreads, 0, stream>>>(
                ip, op, total_u4, row_u4, st->rank, tb.max_slot_u4,
                tb.peer_rbuf, tb.peer_flags, tb.my_rbuf, tb.my_flags, tb.ctrl, st->err_flag);
        }
    } else {
        if (last_dim) {
            hy41_fast_allgather_tp2_kernel<kAGTierCtas[1], true><<<kAGTierCtas[1], kAGThreads, 0, stream>>>(
                ip, op, total_u4, row_u4, st->rank, tb.max_slot_u4,
                tb.peer_rbuf, tb.peer_flags, tb.my_rbuf, tb.my_flags, tb.ctrl, st->err_flag);
        } else {
            hy41_fast_allgather_tp2_kernel<kAGTierCtas[1], false><<<kAGTierCtas[1], kAGThreads, 0, stream>>>(
                ip, op, total_u4, row_u4, st->rank, tb.max_slot_u4,
                tb.peer_rbuf, tb.peer_flags, tb.my_rbuf, tb.my_flags, tb.ctrl, st->err_flag);
        }
    }
    return 0;
}

int hy41_fast_argmax(
    void* handle, const float* local_vals, const int64_t* local_idxs,
    int64_t* out_idxs, int batch, int use_pdl, void* stream_ptr
) {
    (void)use_pdl;
    Hy41P2PState* st = reinterpret_cast<Hy41P2PState*>(handle);
    if (!st || !st->attached || batch <= 0 || batch > kMaxArgmaxBatch) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    hy41_fast_argmax_tp2_kernel<<<1, kMaxArgmaxBatch, 0, stream>>>(
        local_vals, local_idxs, out_idxs, batch,
        st->am_peer_rbuf, st->am_peer_flags, st->am_my_rbuf, st->am_my_flags, st->am_ctrl, st->err_flag);
    return 0;
}

int hy41_fused_add_p2p_argmax(
    void* handle, const void* base_bf16, const void* delta_bf16,
    int64_t* out_idxs, int batch, int vocab_local, int64_t vocab_start, void* stream_ptr
) {
    Hy41P2PState* st = reinterpret_cast<Hy41P2PState*>(handle);
    if (!st || !st->attached || batch <= 0 || batch > kMaxArgmaxBatch) return -1;
    if (vocab_local <= 0 || (vocab_local & 7) != 0) return -2;
    int v_u4 = vocab_local >> 3;
    int split_k = (batch <= 4) ? 32 : ((batch <= 16) ? 16 : 8);
    if (split_k > v_u4) split_k = 1;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint4* bp = reinterpret_cast<const uint4*>(base_bf16);
    const uint4* dp = reinterpret_cast<const uint4*>(delta_bf16);
    dim3 grid1(static_cast<unsigned>(split_k), static_cast<unsigned>(batch));
    if (dp != nullptr) {
        hy41_add_argmax_stage1_kernel<true><<<grid1, 256, 0, stream>>>(
            bp, dp, v_u4, vocab_start, split_k, st->am_partial_vals, st->am_partial_idxs);
    } else {
        hy41_add_argmax_stage1_kernel<false><<<grid1, 256, 0, stream>>>(
            bp, nullptr, v_u4, vocab_start, split_k, st->am_partial_vals, st->am_partial_idxs);
    }
    hy41_add_argmax_stage2_p2p_kernel<<<1, kMaxArgmaxBatch, 0, stream>>>(
        st->am_partial_vals, st->am_partial_idxs, out_idxs, batch, split_k,
        st->am_peer_rbuf, st->am_peer_flags, st->am_my_rbuf, st->am_my_flags, st->am_ctrl, st->err_flag);
    return 0;
}

uint32_t hy41_p2p_err_count(void* handle) {
    Hy41P2PState* st = reinterpret_cast<Hy41P2PState*>(handle);
    if (!st) return 0;
    uint32_t v = 0;
    cudaMemcpy(&v, st->err_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    return v;
}

void hy41_p2p_destroy(void* handle) {
    Hy41P2PState* st = reinterpret_cast<Hy41P2PState*>(handle);
    if (!st) return;
    cudaSetDevice(st->my_dev);
    if (st->attached) {
        cudaIpcCloseMemHandle(st->peer_rbuf_base);
        cudaIpcCloseMemHandle(st->peer_flags_base);
    }
    if (st->my_rbuf_base) cudaFree(st->my_rbuf_base);
    if (st->my_flags_base) cudaFree(st->my_flags_base);
    if (st->ctrl_base) cudaFree(st->ctrl_base);
    if (st->err_flag) cudaFree(st->err_flag);
    if (st->am_partial_vals) cudaFree(st->am_partial_vals);
    if (st->am_partial_idxs) cudaFree(st->am_partial_idxs);
    delete st;
}

} // extern "C"
