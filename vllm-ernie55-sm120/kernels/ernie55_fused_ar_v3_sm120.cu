#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kNSlots = 4;
constexpr int kThreads = 256;
constexpr int kNTiers = 3;
// Tier 0: <= 256 KiB (16384 uint4), 16 CTAs (reg cache up to 16*256*4 = 256 KiB!)
// Tier 1: <= 1 MiB   (65536 uint4), 64 CTAs (reg cache up to 64*256*4 = 1 MiB!)
// Tier 2: <= 4 MiB   (262144 uint4), 128 CTAs (reg cache up to 128*256*4 = 2 MiB!)
constexpr int kTierCtas[kNTiers]      = {16, 64, 64};
constexpr int kTierMaxU4[kNTiers]     = {16384, 65536, 262144};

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

template <bool USE_PDL, bool EXTRA_FENCE, int N_CTAS>
__global__ void __launch_bounds__(kThreads) allreduce_fused_tp2_v3_kernel(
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

    const int base = (n_u4 * b) / N_CTAS;
    const int end  = (n_u4 * (b + 1)) / N_CTAS;
    const int count = end - base;

    uint4* __restrict__ p_dst = peer_rbuf + static_cast<size_t>(slot) * max_slot_u4 + base;
    const uint4* __restrict__ m_src = my_rbuf + static_cast<size_t>(slot) * max_slot_u4 + base;
    const uint4* __restrict__ x_base = x + base;
    uint4* __restrict__ o_base = out + base;

#if __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) {
        cudaGridDependencySynchronize();
    }
#endif

    if (count <= 4 * kThreads) {
        uint4 reg[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * kThreads;
            if (i < count) {
                uint4 v = x_base[i];
                reg[k] = v;
                p_dst[i] = v;
            }
        }
        __syncthreads();
        if (tid == 0) {
            if constexpr (EXTRA_FENCE) __threadfence_system();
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
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * kThreads;
            if (i < count) {
                o_base[i] = add_bf16_u4(reg[k], __ldcg(m_src + i));
            }
        }
    } else {
        for (int i = tid; i < count; i += kThreads) {
            p_dst[i] = x_base[i];
        }
        __syncthreads();
        if (tid == 0) {
            if constexpr (EXTRA_FENCE) __threadfence_system();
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
        }
        __syncthreads();

        for (int i = tid; i < count; i += kThreads) {
            o_base[i] = add_bf16_u4(x_base[i], __ldcg(m_src + i));
        }
    }

#if __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <bool USE_PDL, bool EXTRA_FENCE, int N_CTAS>
__global__ void __launch_bounds__(kThreads) p2p_exchange_tp2_kernel(
    const uint4* __restrict__ send_buf,
    uint4* __restrict__ recv_buf,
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

    const int base = (n_u4 * b) / N_CTAS;
    const int end  = (n_u4 * (b + 1)) / N_CTAS;
    const int count = end - base;

    uint4* __restrict__ p_dst = peer_rbuf + static_cast<size_t>(slot) * max_slot_u4 + base;
    const uint4* __restrict__ m_src = my_rbuf + static_cast<size_t>(slot) * max_slot_u4 + base;
    const uint4* __restrict__ s_base = send_buf + base;
    uint4* __restrict__ r_base = recv_buf + base;

#if __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) {
        cudaGridDependencySynchronize();
    }
#endif

    for (int i = tid; i < count; i += kThreads) {
        p_dst[i] = s_base[i];
    }
    __syncthreads();
    if (tid == 0) {
        if constexpr (EXTRA_FENCE) __threadfence_system();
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
        if constexpr (EXTRA_FENCE) __threadfence_system();
    }
    __syncthreads();

    for (int i = tid; i < count; i += kThreads) {
        r_base[i] = __ldcg(m_src + i);
    }

#if __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <typename Kernel, typename... Args>
inline void launch_pdl_1d(int grid, int block, cudaStream_t stream, Kernel fn, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(grid));
    cfg.blockDim = dim3(static_cast<unsigned>(block));
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, fn, args...);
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

struct FusedARv3State {
    int rank;
    int my_dev;
    int peer_dev;
    int extra_fence;
    uint4* my_rbuf_base;
    uint4* peer_rbuf_base;
    uint32_t* my_flags_base;
    uint32_t* peer_flags_base;
    uint32_t* ctrl_base;
    uint32_t* err_flag;
    TierBuf tiers[kNTiers];
    bool attached;
};

static inline int pick_tier(int n_u4) {
    if (n_u4 <= kTierMaxU4[0]) return 0;
    if (n_u4 <= kTierMaxU4[1]) return 1;
    return 2;
}

template <bool EXTRA_FENCE, int N_CTAS>
static inline void dispatch_ar(TierBuf& tb, const uint4* x, uint4* out, int n_u4, int use_pdl, uint32_t* err_flag, cudaStream_t stream) {
    if (use_pdl) {
        launch_pdl_1d(N_CTAS, kThreads, stream, allreduce_fused_tp2_v3_kernel<true, EXTRA_FENCE, N_CTAS>,
                      x, out, n_u4, tb.max_slot_u4,
                      tb.peer_rbuf, tb.peer_flags, tb.my_rbuf, tb.my_flags, tb.ctrl, err_flag);
    } else {
        allreduce_fused_tp2_v3_kernel<false, EXTRA_FENCE, N_CTAS><<<N_CTAS, kThreads, 0, stream>>>(
            x, out, n_u4, tb.max_slot_u4,
            tb.peer_rbuf, tb.peer_flags, tb.my_rbuf, tb.my_flags, tb.ctrl, err_flag);
    }
}

template <bool EXTRA_FENCE, int N_CTAS>
static inline void dispatch_exch(TierBuf& tb, const uint4* s, uint4* r, int n_u4, int use_pdl, uint32_t* err_flag, cudaStream_t stream) {
    if (use_pdl) {
        launch_pdl_1d(N_CTAS, kThreads, stream, p2p_exchange_tp2_kernel<true, EXTRA_FENCE, N_CTAS>,
                      s, r, n_u4, tb.max_slot_u4,
                      tb.peer_rbuf, tb.peer_flags, tb.my_rbuf, tb.my_flags, tb.ctrl, err_flag);
    } else {
        p2p_exchange_tp2_kernel<false, EXTRA_FENCE, N_CTAS><<<N_CTAS, kThreads, 0, stream>>>(
            s, r, n_u4, tb.max_slot_u4,
            tb.peer_rbuf, tb.peer_flags, tb.my_rbuf, tb.my_flags, tb.ctrl, err_flag);
    }
}

extern "C" {

void* fused_ar_create(
    int rank, int my_dev, int peer_dev, int max_slot_u4,
    uint8_t* out_rbuf_ipc, uint8_t* out_flags_ipc
) {
    (void)max_slot_u4;
    if (cudaSetDevice(my_dev) != cudaSuccess) return nullptr;
    int can = 0;
    cudaDeviceCanAccessPeer(&can, my_dev, peer_dev);
    if (!can) return nullptr;
    cudaError_t e = cudaDeviceEnablePeerAccess(peer_dev, 0);
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return nullptr;
    cudaGetLastError();

    FusedARv3State* st = new FusedARv3State();
    memset(st, 0, sizeof(*st));
    st->rank = rank;
    st->my_dev = my_dev;
    st->peer_dev = peer_dev;
    st->extra_fence = 1;

    size_t total_rbuf_u4 = 0;
    size_t total_flags = 0;
    size_t total_ctrl = 0;
    for (int t = 0; t < kNTiers; ++t) {
        total_rbuf_u4 += static_cast<size_t>(kNSlots) * kTierMaxU4[t];
        total_flags   += static_cast<size_t>(kNSlots) * kTierCtas[t];
        total_ctrl    += static_cast<size_t>(kTierCtas[t]);
    }

    if (cudaMalloc(&st->my_rbuf_base, total_rbuf_u4 * sizeof(uint4)) != cudaSuccess ||
        cudaMalloc(&st->my_flags_base, total_flags * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&st->ctrl_base, total_ctrl * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&st->err_flag, sizeof(uint32_t)) != cudaSuccess) {
        if (st->my_rbuf_base) cudaFree(st->my_rbuf_base);
        if (st->my_flags_base) cudaFree(st->my_flags_base);
        if (st->ctrl_base) cudaFree(st->ctrl_base);
        if (st->err_flag) cudaFree(st->err_flag);
        delete st;
        return nullptr;
    }
    cudaMemset(st->my_flags_base, 0, total_flags * sizeof(uint32_t));
    cudaMemset(st->ctrl_base, 0, total_ctrl * sizeof(uint32_t));
    cudaMemset(st->err_flag, 0, sizeof(uint32_t));

    size_t off_u4 = 0, off_f = 0, off_c = 0;
    for (int t = 0; t < kNTiers; ++t) {
        st->tiers[t].n_ctas = kTierCtas[t];
        st->tiers[t].max_slot_u4 = kTierMaxU4[t];
        st->tiers[t].my_rbuf = st->my_rbuf_base + off_u4;
        st->tiers[t].my_flags = st->my_flags_base + off_f;
        st->tiers[t].ctrl = st->ctrl_base + off_c;
        off_u4 += static_cast<size_t>(kNSlots) * kTierMaxU4[t];
        off_f  += static_cast<size_t>(kNSlots) * kTierCtas[t];
        off_c  += static_cast<size_t>(kTierCtas[t]);
    }

    cudaIpcMemHandle_t rh, fh;
    cudaIpcGetMemHandle(&rh, st->my_rbuf_base);
    cudaIpcGetMemHandle(&fh, st->my_flags_base);
    memcpy(out_rbuf_ipc, &rh, sizeof(cudaIpcMemHandle_t));
    memcpy(out_flags_ipc, &fh, sizeof(cudaIpcMemHandle_t));
    return st;
}

void fused_ar_set_extra_fence(void* handle, int extra_fence) {
    reinterpret_cast<FusedARv3State*>(handle)->extra_fence = 1;
}

int fused_ar_attach(void* handle, const uint8_t* peer_rbuf_ipc, const uint8_t* peer_flags_ipc) {
    FusedARv3State* st = reinterpret_cast<FusedARv3State*>(handle);
    cudaSetDevice(st->my_dev);
    cudaIpcMemHandle_t rh, fh;
    memcpy(&rh, peer_rbuf_ipc, sizeof(cudaIpcMemHandle_t));
    memcpy(&fh, peer_flags_ipc, sizeof(cudaIpcMemHandle_t));
    if (cudaIpcOpenMemHandle(reinterpret_cast<void**>(&st->peer_rbuf_base), rh, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess ||
        cudaIpcOpenMemHandle(reinterpret_cast<void**>(&st->peer_flags_base), fh, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess) {
        return -1;
    }
    size_t off_u4 = 0, off_f = 0;
    for (int t = 0; t < kNTiers; ++t) {
        st->tiers[t].peer_rbuf = st->peer_rbuf_base + off_u4;
        st->tiers[t].peer_flags = st->peer_flags_base + off_f;
        off_u4 += static_cast<size_t>(kNSlots) * kTierMaxU4[t];
        off_f  += static_cast<size_t>(kNSlots) * kTierCtas[t];
    }
    st->attached = true;
    return 0;
}



void fused_ar_run(void* handle, uint64_t x_ptr, uint64_t out_ptr, int n_u4, int use_pdl, uint64_t stream_u64) {
    FusedARv3State* st = reinterpret_cast<FusedARv3State*>(handle);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const uint4* x = reinterpret_cast<const uint4*>(x_ptr);
    uint4* out = reinterpret_cast<uint4*>(out_ptr);
    int tier = pick_tier(n_u4);
    TierBuf& tb = st->tiers[tier];
    if (st->extra_fence) {
        if (tier == 0)      dispatch_ar<true, 16>(tb, x, out, n_u4, use_pdl, st->err_flag, stream);
        else if (tier == 1) dispatch_ar<true, 64>(tb, x, out, n_u4, use_pdl, st->err_flag, stream);
        else                dispatch_ar<true, 64>(tb, x, out, n_u4, use_pdl, st->err_flag, stream);
    } else {
        if (tier == 0)      dispatch_ar<false, 16>(tb, x, out, n_u4, use_pdl, st->err_flag, stream);
        else if (tier == 1) dispatch_ar<false, 64>(tb, x, out, n_u4, use_pdl, st->err_flag, stream);
        else                dispatch_ar<false, 64>(tb, x, out, n_u4, use_pdl, st->err_flag, stream);
    }
}

void fused_p2p_exchange_run(void* handle, uint64_t send_ptr, uint64_t recv_ptr, int n_u4, int use_pdl, uint64_t stream_u64) {
    FusedARv3State* st = reinterpret_cast<FusedARv3State*>(handle);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const uint4* s = reinterpret_cast<const uint4*>(send_ptr);
    uint4* r = reinterpret_cast<uint4*>(recv_ptr);
    int tier = pick_tier(n_u4);
    TierBuf& tb = st->tiers[tier];
    if (st->extra_fence) {
        if (tier == 0)      dispatch_exch<true, 16>(tb, s, r, n_u4, use_pdl, st->err_flag, stream);
        else if (tier == 1) dispatch_exch<true, 64>(tb, s, r, n_u4, use_pdl, st->err_flag, stream);
        else                dispatch_exch<true, 64>(tb, s, r, n_u4, use_pdl, st->err_flag, stream);
    } else {
        if (tier == 0)      dispatch_exch<false, 16>(tb, s, r, n_u4, use_pdl, st->err_flag, stream);
        else if (tier == 1) dispatch_exch<false, 64>(tb, s, r, n_u4, use_pdl, st->err_flag, stream);
        else                dispatch_exch<false, 64>(tb, s, r, n_u4, use_pdl, st->err_flag, stream);
    }
}

uint32_t fused_ar_err_count(void* handle) {
    FusedARv3State* st = reinterpret_cast<FusedARv3State*>(handle);
    uint32_t v = 0;
    cudaMemcpy(&v, st->err_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    return v;
}

void fused_ar_destroy(void* handle) {
    if (!handle) return;
    FusedARv3State* st = reinterpret_cast<FusedARv3State*>(handle);
    cudaSetDevice(st->my_dev);
    if (st->attached) {
        if (st->peer_rbuf_base) cudaIpcCloseMemHandle(st->peer_rbuf_base);
        if (st->peer_flags_base) cudaIpcCloseMemHandle(st->peer_flags_base);
    }
    if (st->my_rbuf_base) cudaFree(st->my_rbuf_base);
    if (st->my_flags_base) cudaFree(st->my_flags_base);
    if (st->ctrl_base) cudaFree(st->ctrl_base);
    if (st->err_flag) cudaFree(st->err_flag);
    delete st;
}

} // extern "C"
