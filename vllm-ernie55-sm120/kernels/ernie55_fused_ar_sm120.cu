#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kNSlots = 4;
constexpr int kMaxCtas = 64;
constexpr int kThreads = 256;
constexpr int kFlagStride = 64;  // 1 flag per CTA per slot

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

template <bool USE_PDL>
__global__ void __launch_bounds__(kThreads) allreduce_fused_tp2_kernel(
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

    const int base = (n_u4 * b) / kMaxCtas;
    const int end  = (n_u4 * (b + 1)) / kMaxCtas;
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

    // Register-cache fast path: up to 4 uint4/thread across 64 CTAs x 256 threads = 1.0 MiB!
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
            __threadfence_system();
            st_release_sys_u32(peer_flags + slot * kFlagStride + b, seq);
            uint64_t t0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            const uint32_t* mf = my_flags + slot * kFlagStride + b;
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
            int i = tid + k * kThreads;
            if (i < count) {
                o_base[i] = add_bf16_u4(reg[k], __ldcg(m_src + i));
            }
        }
    } else {
        // Large tensor path (1 MiB .. 4 MiB): push then re-read x from 128 MiB L2
        for (int i = tid; i < count; i += kThreads) {
            p_dst[i] = x_base[i];
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_release_sys_u32(peer_flags + slot * kFlagStride + b, seq);
            uint64_t t0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            const uint32_t* mf = my_flags + slot * kFlagStride + b;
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

template <typename KernelFn, typename... Args>
inline void launch_pdl_1d(int grid, int block, cudaStream_t stream, KernelFn fn, Args... args) {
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

struct FusedARState {
    int rank;
    int my_dev;
    int peer_dev;
    int max_slot_u4;

    uint4* my_rbuf;
    uint4* peer_rbuf;
    uint32_t* my_flags;
    uint32_t* peer_flags;
    uint32_t* ctrl;
    uint32_t* err_flag;
    bool attached;
};

extern "C" {

void* fused_ar_create(
    int rank, int my_dev, int peer_dev, int max_slot_u4,
    uint8_t* out_rbuf_ipc, uint8_t* out_flags_ipc
) {
    if (cudaSetDevice(my_dev) != cudaSuccess) return nullptr;
    int can = 0;
    cudaDeviceCanAccessPeer(&can, my_dev, peer_dev);
    if (!can) return nullptr;
    cudaError_t e = cudaDeviceEnablePeerAccess(peer_dev, 0);
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return nullptr;
    cudaGetLastError();

    FusedARState* st = new FusedARState();
    memset(st, 0, sizeof(*st));
    st->rank = rank;
    st->my_dev = my_dev;
    st->peer_dev = peer_dev;
    st->max_slot_u4 = max_slot_u4;

    size_t rbuf_bytes = static_cast<size_t>(kNSlots) * max_slot_u4 * sizeof(uint4);
    size_t flag_bytes = static_cast<size_t>(kNSlots) * kFlagStride * sizeof(uint32_t);
    if (cudaMalloc(&st->my_rbuf, rbuf_bytes) != cudaSuccess ||
        cudaMalloc(&st->my_flags, flag_bytes) != cudaSuccess ||
        cudaMalloc(&st->ctrl, kMaxCtas * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&st->err_flag, sizeof(uint32_t)) != cudaSuccess) {
        if (st->my_rbuf) cudaFree(st->my_rbuf);
        if (st->my_flags) cudaFree(st->my_flags);
        if (st->ctrl) cudaFree(st->ctrl);
        if (st->err_flag) cudaFree(st->err_flag);
        delete st;
        return nullptr;
    }
    cudaMemset(st->my_flags, 0, flag_bytes);
    cudaMemset(st->ctrl, 0, kMaxCtas * sizeof(uint32_t));
    cudaMemset(st->err_flag, 0, sizeof(uint32_t));

    cudaIpcMemHandle_t rh, fh;
    cudaIpcGetMemHandle(&rh, st->my_rbuf);
    cudaIpcGetMemHandle(&fh, st->my_flags);
    memcpy(out_rbuf_ipc, &rh, sizeof(cudaIpcMemHandle_t));
    memcpy(out_flags_ipc, &fh, sizeof(cudaIpcMemHandle_t));
    return st;
}

int fused_ar_attach(void* handle, const uint8_t* peer_rbuf_ipc, const uint8_t* peer_flags_ipc) {
    FusedARState* st = reinterpret_cast<FusedARState*>(handle);
    cudaSetDevice(st->my_dev);
    cudaIpcMemHandle_t rh, fh;
    memcpy(&rh, peer_rbuf_ipc, sizeof(cudaIpcMemHandle_t));
    memcpy(&fh, peer_flags_ipc, sizeof(cudaIpcMemHandle_t));
    if (cudaIpcOpenMemHandle(reinterpret_cast<void**>(&st->peer_rbuf), rh, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess ||
        cudaIpcOpenMemHandle(reinterpret_cast<void**>(&st->peer_flags), fh, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess) {
        return -1;
    }
    st->attached = true;
    return 0;
}

void fused_ar_run(void* handle, uint64_t x_ptr, uint64_t out_ptr, int n_u4, int use_pdl, uint64_t stream_u64) {
    FusedARState* st = reinterpret_cast<FusedARState*>(handle);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const uint4* x = reinterpret_cast<const uint4*>(x_ptr);
    uint4* out = reinterpret_cast<uint4*>(out_ptr);
    if (use_pdl) {
        launch_pdl_1d(kMaxCtas, kThreads, stream, allreduce_fused_tp2_kernel<true>,
                      x, out, n_u4, st->max_slot_u4,
                      st->peer_rbuf, st->peer_flags, st->my_rbuf, st->my_flags,
                      st->ctrl, st->err_flag);
    } else {
        allreduce_fused_tp2_kernel<false><<<kMaxCtas, kThreads, 0, stream>>>(
            x, out, n_u4, st->max_slot_u4,
            st->peer_rbuf, st->peer_flags, st->my_rbuf, st->my_flags,
            st->ctrl, st->err_flag);
    }
}

uint32_t fused_ar_err_count(void* handle) {
    FusedARState* st = reinterpret_cast<FusedARState*>(handle);
    uint32_t v = 0;
    cudaMemcpy(&v, st->err_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    return v;
}

void fused_ar_destroy(void* handle) {
    if (!handle) return;
    FusedARState* st = reinterpret_cast<FusedARState*>(handle);
    cudaSetDevice(st->my_dev);
    if (st->attached) {
        if (st->peer_rbuf) cudaIpcCloseMemHandle(st->peer_rbuf);
        if (st->peer_flags) cudaIpcCloseMemHandle(st->peer_flags);
    }
    if (st->my_rbuf) cudaFree(st->my_rbuf);
    if (st->my_flags) cudaFree(st->my_flags);
    if (st->ctrl) cudaFree(st->ctrl);
    if (st->err_flag) cudaFree(st->err_flag);
    delete st;
}

} // extern "C"
