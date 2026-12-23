#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace stage3d_comm {

static constexpr uint32_t kSpinLimit = 100000000u;

struct alignas(16) u32x4 {
    uint32_t x, y, z, w;
};

__device__ __forceinline__ u32x4 ld_global_nc_v4(uint64_t addr) {
    u32x4 out;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(addr)
    );
    return out;
}

__device__ __forceinline__ void st_global_v4(uint64_t addr, const u32x4& v) {
    asm volatile(
        "st.global.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ void st_relaxed_sys_v4(uint64_t addr, const u32x4& v) {
    asm volatile(
        "st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ void multimem_st_relaxed_sys_v4(uint64_t addr, const u32x4& v) {
    asm volatile(
        "multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ u32x4 multimem_ld_reduce_add_bf16x2_v4(uint64_t addr) {
    u32x4 out;
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(addr)
        : "memory"
    );
#else
    out = ld_global_nc_v4(addr);
#endif
    return out;
}

__device__ __forceinline__ void multimem_st_release_sys_u32(uint64_t addr, uint32_t val) {
    asm volatile(
        "multimem.st.release.sys.global.b32 [%0], %1;"
        :: "l"(addr), "r"(val)
        : "memory"
    );
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu_u32(uint64_t addr, uint32_t val) {
    uint32_t old;
    asm volatile(
        "atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
        : "=r"(old)
        : "l"(addr), "r"(val)
        : "memory"
    );
    return old;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint64_t addr, uint32_t val) {
    asm volatile(
        "st.relaxed.gpu.global.u32 [%0], %1;"
        :: "l"(addr), "r"(val)
        : "memory"
    );
}

__device__ __forceinline__ void st_relaxed_gpu_s64(uint64_t addr, int64_t val) {
    asm volatile(
        "st.relaxed.gpu.global.s64 [%0], %1;"
        :: "l"(addr), "l"(val)
        : "memory"
    );
}

__device__ __forceinline__ void st_release_sys_s32(uint64_t addr, int32_t val) {
    asm volatile(
        "st.release.sys.global.s32 [%0], %1;"
        :: "l"(addr), "r"(val)
        : "memory"
    );
}

__device__ __forceinline__ void st_release_gpu_s32(uint64_t addr, int32_t val) {
    asm volatile(
        "st.release.gpu.global.s32 [%0], %1;"
        :: "l"(addr), "r"(val)
        : "memory"
    );
}

__device__ __forceinline__ int32_t ld_acquire_gpu_s32(uint64_t addr) {
    int32_t val;
    asm volatile(
        "ld.acquire.gpu.global.s32 %0, [%1];"
        : "=r"(val)
        : "l"(addr)
        : "memory"
    );
    return val;
}

__device__ __forceinline__ void st_release_sys_s64(uint64_t addr, int64_t val) {
    asm volatile(
        "st.release.sys.global.s64 [%0], %1;"
        :: "l"(addr), "l"(val)
        : "memory"
    );
}

__device__ __forceinline__ void st_release_gpu_s64(uint64_t addr, int64_t val) {
    asm volatile(
        "st.release.gpu.global.s64 [%0], %1;"
        :: "l"(addr), "l"(val)
        : "memory"
    );
}

__device__ __forceinline__ int32_t ld_acquire_sys_s32(uint64_t addr) {
    int32_t val;
    asm volatile(
        "ld.acquire.sys.global.s32 %0, [%1];"
        : "=r"(val)
        : "l"(addr)
        : "memory"
    );
    return val;
}

__device__ __forceinline__ int64_t ld_acquire_sys_s64(uint64_t addr) {
    int64_t val;
    asm volatile(
        "ld.acquire.sys.global.s64 %0, [%1];"
        : "=l"(val)
        : "l"(addr)
        : "memory"
    );
    return val;
}

__device__ __forceinline__ void st_relaxed_sys_f32(uint64_t addr, float val) {
    asm volatile(
        "st.relaxed.sys.global.f32 [%0], %1;"
        :: "l"(addr), "f"(val)
        : "memory"
    );
}

__device__ __forceinline__ void st_global_f32(uint64_t addr, float val) {
    asm volatile(
        "st.global.f32 [%0], %1;"
        :: "l"(addr), "f"(val)
        : "memory"
    );
}

__device__ __forceinline__ void gdc_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void gdc_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void bf16x2_to_fp32x2(uint32_t word, float& lo, float& hi) {
    uint32_t lo_bits = word << 16;
    uint32_t hi_bits = word & 0xFFFF0000u;
    lo = __uint_as_float(lo_bits);
    hi = __uint_as_float(hi_bits);
}

__device__ __forceinline__ uint32_t fp32x2_to_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

template <typename KernelFunc, typename... Args>
static inline cudaError_t launch_with_optional_pdl(
    KernelFunc kernel,
    int grid_x,
    int block_x,
    bool use_pdl,
    cudaStream_t stream,
    Args... args
) {
    if (!use_pdl) {
        kernel<<<dim3(grid_x, 1, 1), dim3(block_x, 1, 1), 0, stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(grid_x, 1, 1);
    config.blockDim = dim3(block_x, 1, 1);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, args...);
}

}  // namespace stage3d_comm
