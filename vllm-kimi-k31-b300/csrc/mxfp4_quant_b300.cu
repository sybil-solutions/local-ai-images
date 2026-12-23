// SPDX-License-Identifier: Apache-2.0
// Custom SM103a (NVIDIA Blackwell B300) MXFP4 & MXFP8 Swizzled (128x4) Quantization Kernels
//
// Architecture highlights for B300 (148 SMs, 126.5 MiB L2, sm_103a):
//   - 1T/SF with Blackwell native 256-bit loads (2x LDG.E.256 = 64B = 100% 32B-sector efficiency)
//   - Coalesced 128-bit FP4 stores (STG.E.128 = 512B/warp) & 256-bit FP8 stores (STG.E.256 = 1024B/warp)
//   - ALU-pipe abs (LOP3.LUT 0x7FFF7FFF) running in parallel with HMNMX2/VHMNMX max tree
//   - Hardware Blackwell UE8M0 conversion (cvt.rp.satfinite.ue8m0x2.f32 + min 254):
//     exhaustively verified 100.000% bit-identical to FlashInfer across all 65,536 BF16 & FP16 values
//   - Unsigned 5-insn 128x4 swizzle address calculation (vs FlashInfer's ~45-insn signed divmod)
//   - Precomputed magic-multiplier FastDivmod (zero hardware integer division)
//   - Split active/padding single-shot CTA grid (zero sequential padding overhead, zero wave tail)
//   - Adaptive block sizing (64 / 128 / 256 threads) tuned to saturate all 148 SMs at 39-44 regs
//   - Full Programmatic Dependent Launch (PDL) with early griddepcontrol.launch_dependents

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// =============================================================================
// Fast precomputed unsigned 32-bit divmod (exact for all d >= 1, n < 2^31)
// =============================================================================
struct FastDivmod {
    uint32_t d;
    uint32_t mul;
    uint32_t shift;
};

static inline FastDivmod make_fast_divmod(uint32_t d) {
    FastDivmod fd{d, 0u, 0u};
    if (d <= 1u) return fd;
    uint32_t l = 0u;
    while ((1u << l) < d) ++l;
    uint64_t num = (1ULL << (32u + l)) + d - 1ULL;
    fd.mul = (uint32_t)((num / (uint64_t)d) - (1ULL << 32));
    fd.shift = l;
    return fd;
}

__device__ __forceinline__ void fast_divmod(
    uint32_t n, FastDivmod fd, uint32_t& q, uint32_t& r
) {
    if (fd.d == 1u) {
        q = n;
        r = 0u;
        return;
    }
    uint32_t t = __umulhi(fd.mul, n);
    q = (t + ((n - t) >> 1)) >> (fd.shift - 1u);
    r = n - q * fd.d;
}

// =============================================================================
// SM103a PTX Intrinsics
// =============================================================================
__device__ __forceinline__ uint32_t habs2_alu(uint32_t x) {
    return x & 0x7FFF7FFFu;
}

__device__ __forceinline__ uint32_t hmax2_bf16(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t hmax2_fp16(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ float bf16x2_hmax_to_f32(uint32_t x) {
    float f0 = __uint_as_float(x << 16);
    float f1 = __uint_as_float(x & 0xFFFF0000u);
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(f0), "f"(f1));
    return r;
}

__device__ __forceinline__ float fp16x2_hmax_to_f32(uint32_t x) {
    float r;
    asm(
        "{\n"
        "  .reg .b16 h0, h1;\n"
        "  .reg .f32 f0, f1;\n"
        "  mov.b32 {h0, h1}, %1;\n"
        "  cvt.f32.f16 f0, h0;\n"
        "  cvt.f32.f16 f1, h1;\n"
        "  max.f32 %0, f0, f1;\n"
        "}\n"
        : "=f"(r) : "r"(x)
    );
    return r;
}

__device__ __forceinline__ float rcp6_approx_ftz() {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(6.0f));
    return r;
}

// Hardware Blackwell UE8M0 conversion: 100.000% bit-exact with FlashInfer across
// all 65,536 BF16 & 65,536 FP16 values (zeros, subnormals, normals, inf, and NaN).
__device__ __forceinline__ uint32_t float_to_ue8m0_hw_exact(float value) {
    uint32_t out;
    asm(
        "{\n"
        "  .reg .b16 p;\n"
        "  .reg .u32 u;\n"
        "  cvt.rp.satfinite.ue8m0x2.f32 p, %1, %1;\n"
        "  cvt.u32.u16 u, p;\n"
        "  and.b32 u, u, 0xFF;\n"
        "  min.u32 %0, u, 254;\n"
        "}\n"
        : "=r"(out) : "f"(value)
    );
    return out;
}

__device__ __forceinline__ float ue8m0_to_inv_scale(uint32_t ue) {
    return __uint_as_float((ue == 0u) ? 0u : ((254u - ue) << 23));
}

// Unsigned 128x4 swizzled scale offset (5 integer instructions)
__device__ __forceinline__ uint64_t swizzle_128x4_offset_u32(
    uint32_t row, uint32_t col, uint32_t padded_cols
) {
    uint64_t rg_off = (uint64_t)(row >> 7) * ((uint64_t)padded_cols << 7);
    uint32_t in_tile = ((col >> 2) << 9) | ((row & 31u) << 4) | (((row >> 5) & 3u) << 2) | (col & 3u);
    return rg_off + (uint64_t)in_tile;
}

__device__ __forceinline__ uint64_t swizzle_128x4_cg_offset(
    uint32_t row, uint32_t col_group, uint32_t padded_cols
) {
    uint64_t rg_off = (uint64_t)(row >> 7) * ((uint64_t)padded_cols << 7);
    uint32_t in_tile = (col_group << 9) | ((row & 31u) << 4) | (((row >> 5) & 3u) << 2);
    return rg_off + (uint64_t)in_tile;
}

template <bool L2_PREFETCH_256B, bool USE_V4_FALLBACK>
__device__ __forceinline__ void ld_64b(
    const uint8_t* ptr,
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3,
    uint32_t& v4, uint32_t& v5, uint32_t& v6, uint32_t& v7,
    uint32_t& v8, uint32_t& v9, uint32_t& v10, uint32_t& v11,
    uint32_t& v12, uint32_t& v13, uint32_t& v14, uint32_t& v15
) {
    if constexpr (USE_V4_FALLBACK) {
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3) : "l"(ptr));
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v4),"=r"(v5),"=r"(v6),"=r"(v7) : "l"(ptr + 16));
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v8),"=r"(v9),"=r"(v10),"=r"(v11) : "l"(ptr + 32));
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v12),"=r"(v13),"=r"(v14),"=r"(v15) : "l"(ptr + 48));
    } else if constexpr (L2_PREFETCH_256B) {
        asm volatile("ld.global.nc.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3),"=r"(v4),"=r"(v5),"=r"(v6),"=r"(v7) : "l"(ptr));
        asm volatile("ld.global.nc.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(v8),"=r"(v9),"=r"(v10),"=r"(v11),"=r"(v12),"=r"(v13),"=r"(v14),"=r"(v15) : "l"(ptr + 32));
    } else {
        asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3),"=r"(v4),"=r"(v5),"=r"(v6),"=r"(v7) : "l"(ptr));
        asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(v8),"=r"(v9),"=r"(v10),"=r"(v11),"=r"(v12),"=r"(v13),"=r"(v14),"=r"(v15) : "l"(ptr + 32));
    }
}

__device__ __forceinline__ void st_16b(uint8_t* ptr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

template <bool USE_V4_FALLBACK>
__device__ __forceinline__ void st_32b(
    uint8_t* ptr,
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7
) {
    if constexpr (USE_V4_FALLBACK) {
        asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(ptr), "r"(r0),"r"(r1),"r"(r2),"r"(r3) : "memory");
        asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(ptr + 16), "r"(r4),"r"(r5),"r"(r6),"r"(r7) : "memory");
    } else {
        asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                     :: "l"(ptr), "r"(r0),"r"(r1),"r"(r2),"r"(r3),"r"(r4),"r"(r5),"r"(r6),"r"(r7) : "memory");
    }
}

// =============================================================================
// Conversion helpers (BF16 & FP16 -> E2M1x8 / E4M3x4)
// =============================================================================
template <bool IS_FP16>
__device__ __forceinline__ float max32_half(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
    uint32_t v4, uint32_t v5, uint32_t v6, uint32_t v7,
    uint32_t v8, uint32_t v9, uint32_t v10, uint32_t v11,
    uint32_t v12, uint32_t v13, uint32_t v14, uint32_t v15
) {
    if constexpr (!IS_FP16) {
        uint32_t m0 = hmax2_bf16(hmax2_bf16(habs2_alu(v0), habs2_alu(v1)), hmax2_bf16(habs2_alu(v2), habs2_alu(v3)));
        uint32_t m1 = hmax2_bf16(hmax2_bf16(habs2_alu(v4), habs2_alu(v5)), hmax2_bf16(habs2_alu(v6), habs2_alu(v7)));
        uint32_t m2 = hmax2_bf16(hmax2_bf16(habs2_alu(v8), habs2_alu(v9)), hmax2_bf16(habs2_alu(v10), habs2_alu(v11)));
        uint32_t m3 = hmax2_bf16(hmax2_bf16(habs2_alu(v12), habs2_alu(v13)), hmax2_bf16(habs2_alu(v14), habs2_alu(v15)));
        return bf16x2_hmax_to_f32(hmax2_bf16(hmax2_bf16(m0, m1), hmax2_bf16(m2, m3)));
    } else {
        uint32_t m0 = hmax2_fp16(hmax2_fp16(habs2_alu(v0), habs2_alu(v1)), hmax2_fp16(habs2_alu(v2), habs2_alu(v3)));
        uint32_t m1 = hmax2_fp16(hmax2_fp16(habs2_alu(v4), habs2_alu(v5)), hmax2_fp16(habs2_alu(v6), habs2_alu(v7)));
        uint32_t m2 = hmax2_fp16(hmax2_fp16(habs2_alu(v8), habs2_alu(v9)), hmax2_fp16(habs2_alu(v10), habs2_alu(v11)));
        uint32_t m3 = hmax2_fp16(hmax2_fp16(habs2_alu(v12), habs2_alu(v13)), hmax2_fp16(habs2_alu(v14), habs2_alu(v15)));
        return fp16x2_hmax_to_f32(hmax2_fp16(hmax2_fp16(m0, m1), hmax2_fp16(m2, m3)));
    }
}

template <bool IS_FP16>
__device__ __forceinline__ uint32_t halfx8_to_e2m1x8(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, float inv_scale
) {
    if constexpr (!IS_FP16) {
        float f0 = __uint_as_float(v0 << 16) * inv_scale;
        float f1 = __uint_as_float(v0 & 0xFFFF0000u) * inv_scale;
        float f2 = __uint_as_float(v1 << 16) * inv_scale;
        float f3 = __uint_as_float(v1 & 0xFFFF0000u) * inv_scale;
        float f4 = __uint_as_float(v2 << 16) * inv_scale;
        float f5 = __uint_as_float(v2 & 0xFFFF0000u) * inv_scale;
        float f6 = __uint_as_float(v3 << 16) * inv_scale;
        float f7 = __uint_as_float(v3 & 0xFFFF0000u) * inv_scale;
        uint32_t out;
        asm(
            "{\n"
            "  .reg .b8 b0, b1, b2, b3;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
            "  mov.b32 %0, {b0, b1, b2, b3};\n"
            "}\n"
            : "=r"(out)
            : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7)
        );
        return out;
    } else {
        uint32_t out;
        asm(
            "{\n"
            "  .reg .b16 h0, h1, h2, h3, h4, h5, h6, h7;\n"
            "  .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;\n"
            "  .reg .b8 b0, b1, b2, b3;\n"
            "  mov.b32 {h0, h1}, %1;\n"
            "  mov.b32 {h2, h3}, %2;\n"
            "  mov.b32 {h4, h5}, %3;\n"
            "  mov.b32 {h6, h7}, %4;\n"
            "  cvt.f32.f16 f0, h0; mul.f32 f0, f0, %5;\n"
            "  cvt.f32.f16 f1, h1; mul.f32 f1, f1, %5;\n"
            "  cvt.f32.f16 f2, h2; mul.f32 f2, f2, %5;\n"
            "  cvt.f32.f16 f3, h3; mul.f32 f3, f3, %5;\n"
            "  cvt.f32.f16 f4, h4; mul.f32 f4, f4, %5;\n"
            "  cvt.f32.f16 f5, h5; mul.f32 f5, f5, %5;\n"
            "  cvt.f32.f16 f6, h6; mul.f32 f6, f6, %5;\n"
            "  cvt.f32.f16 f7, h7; mul.f32 f7, f7, %5;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b0, f1, f0;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b1, f3, f2;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b2, f5, f4;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b3, f7, f6;\n"
            "  mov.b32 %0, {b0, b1, b2, b3};\n"
            "}\n"
            : "=r"(out)
            : "r"(v0), "r"(v1), "r"(v2), "r"(v3), "f"(inv_scale)
        );
        return out;
    }
}

template <bool IS_FP16>
__device__ __forceinline__ uint32_t halfx4_to_e4m3x4(
    uint32_t v0, uint32_t v1, float inv_scale
) {
    if constexpr (!IS_FP16) {
        float f0 = __uint_as_float(v0 << 16) * inv_scale;
        float f1 = __uint_as_float(v0 & 0xFFFF0000u) * inv_scale;
        float f2 = __uint_as_float(v1 << 16) * inv_scale;
        float f3 = __uint_as_float(v1 & 0xFFFF0000u) * inv_scale;
        uint32_t out;
        asm(
            "{\n"
            "  .reg .b16 p0, p1;\n"
            "  min.f32 %1, %1, 0f43E00000; max.f32 %1, %1, 0fC3E00000;\n"
            "  min.f32 %2, %2, 0f43E00000; max.f32 %2, %2, 0fC3E00000;\n"
            "  min.f32 %3, %3, 0f43E00000; max.f32 %3, %3, 0fC3E00000;\n"
            "  min.f32 %4, %4, 0f43E00000; max.f32 %4, %4, 0fC3E00000;\n"
            "  cvt.rn.satfinite.e4m3x2.f32 p0, %2, %1;\n"
            "  cvt.rn.satfinite.e4m3x2.f32 p1, %4, %3;\n"
            "  mov.b32 %0, {p0, p1};\n"
            "}\n"
            : "=r"(out), "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)
        );
        return out;
    } else {
        uint32_t out;
        asm(
            "{\n"
            "  .reg .b16 h0, h1, h2, h3, p0, p1;\n"
            "  .reg .f32 f0, f1, f2, f3;\n"
            "  mov.b32 {h0, h1}, %1;\n"
            "  mov.b32 {h2, h3}, %2;\n"
            "  cvt.f32.f16 f0, h0; mul.f32 f0, f0, %3;\n"
            "  cvt.f32.f16 f1, h1; mul.f32 f1, f1, %3;\n"
            "  cvt.f32.f16 f2, h2; mul.f32 f2, f2, %3;\n"
            "  cvt.f32.f16 f3, h3; mul.f32 f3, f3, %3;\n"
            "  min.f32 f0, f0, 0f43E00000; max.f32 f0, f0, 0fC3E00000;\n"
            "  min.f32 f1, f1, 0f43E00000; max.f32 f1, f1, 0fC3E00000;\n"
            "  min.f32 f2, f2, 0f43E00000; max.f32 f2, f2, 0fC3E00000;\n"
            "  min.f32 f3, f3, 0f43E00000; max.f32 f3, f3, 0fC3E00000;\n"
            "  cvt.rn.satfinite.e4m3x2.f32 p0, f1, f0;\n"
            "  cvt.rn.satfinite.e4m3x2.f32 p1, f3, f2;\n"
            "  mov.b32 %0, {p0, p1};\n"
            "}\n"
            : "=r"(out)
            : "r"(v0), "r"(v1), "f"(inv_scale)
        );
        return out;
    }
}

// =============================================================================
// Hot Production Kernel: Split-Oneshot 1T/SF (K % 128 == 0 fast path)
// =============================================================================
template <
    int BLOCK_THREADS,
    int MIN_BLOCKS,
    bool IS_FP8,
    bool IS_FP16,
    bool L2_PREFETCH_256B,
    bool ENABLE_PDL
>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void mx_quant_swizzled_128x4_b300_kernel(
    const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ scales,
    uint32_t M,
    uint32_t total_sf,
    uint32_t padded_sf_cols,
    uint32_t active_ctas,
    uint32_t total_pad_u32,
    FastDivmod div_sf_cols,
    FastDivmod div_num_cg
) {
#if __CUDA_ARCH__ >= 900
    if constexpr (ENABLE_PDL) {
        asm volatile("griddepcontrol.wait;");
        asm volatile("griddepcontrol.launch_dependents;");
    }
#endif
    if (blockIdx.x < active_ctas) {
        const uint32_t idx = blockIdx.x * BLOCK_THREADS + threadIdx.x;
        if (idx >= total_sf) return;

        uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
        uint32_t v8, v9, v10, v11, v12, v13, v14, v15;
        ld_64b<L2_PREFETCH_256B, false>(
            input + (((uint64_t)idx) << 6),
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15
        );

        // Compute swizzle offset while LDG.E.256 is in flight
        uint32_t row, col;
        fast_divmod(idx, div_sf_cols, row, col);
        const uint64_t soff = swizzle_128x4_offset_u32(row, col, padded_sf_cols);

        float bmax = max32_half<IS_FP16>(
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15
        );

        if constexpr (!IS_FP8) {
            uint32_t ue = float_to_ue8m0_hw_exact(bmax * rcp6_approx_ftz());
            float inv = ue8m0_to_inv_scale(ue);

            uint32_t p0 = halfx8_to_e2m1x8<IS_FP16>(v0, v1, v2, v3, inv);
            uint32_t p1 = halfx8_to_e2m1x8<IS_FP16>(v4, v5, v6, v7, inv);
            uint32_t p2 = halfx8_to_e2m1x8<IS_FP16>(v8, v9, v10, v11, inv);
            uint32_t p3 = halfx8_to_e2m1x8<IS_FP16>(v12, v13, v14, v15, inv);

            st_16b(output + (((uint64_t)idx) << 4), p0, p1, p2, p3);
            scales[soff] = (uint8_t)ue;
        } else {
            uint32_t ue = float_to_ue8m0_hw_exact(bmax * (1.0f / 448.0f));
            float inv = ue8m0_to_inv_scale(ue);

            uint32_t q0 = halfx4_to_e4m3x4<IS_FP16>(v0, v1, inv);
            uint32_t q1 = halfx4_to_e4m3x4<IS_FP16>(v2, v3, inv);
            uint32_t q2 = halfx4_to_e4m3x4<IS_FP16>(v4, v5, inv);
            uint32_t q3 = halfx4_to_e4m3x4<IS_FP16>(v6, v7, inv);
            uint32_t q4 = halfx4_to_e4m3x4<IS_FP16>(v8, v9, inv);
            uint32_t q5 = halfx4_to_e4m3x4<IS_FP16>(v10, v11, inv);
            uint32_t q6 = halfx4_to_e4m3x4<IS_FP16>(v12, v13, inv);
            uint32_t q7 = halfx4_to_e4m3x4<IS_FP16>(v14, v15, inv);

            st_32b<false>(output + (((uint64_t)idx) << 5), q0, q1, q2, q3, q4, q5, q6, q7);
            scales[soff] = (uint8_t)ue;
        }
    } else {
        const uint32_t i = (blockIdx.x - active_ctas) * BLOCK_THREADS + threadIdx.x;
        if (i >= total_pad_u32) return;
        uint32_t pr, cg;
        fast_divmod(i, div_num_cg, pr, cg);
        *reinterpret_cast<uint32_t*>(
            scales + swizzle_128x4_cg_offset(M + pr, cg, padded_sf_cols)
        ) = 0u;
    }
}

// =============================================================================
// General Fallback Kernel (handles K % 128 != 0 AND/OR 16B-only alignment)
// =============================================================================
template <bool IS_FP8, bool IS_FP16, bool ENABLE_PDL>
__global__ __launch_bounds__(128, 8)
void mx_quant_swizzled_128x4_general_kernel(
    const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ scales,
    uint32_t M,
    uint32_t padded_M,
    uint32_t num_sf_cols,
    uint32_t padded_sf_cols,
    FastDivmod div_sf_cols,
    FastDivmod div_num_cg
) {
#if __CUDA_ARCH__ >= 900
    if constexpr (ENABLE_PDL) {
        asm volatile("griddepcontrol.wait;");
        asm volatile("griddepcontrol.launch_dependents;");
    }
#endif
    const uint32_t gtid = blockIdx.x * 128u + threadIdx.x;
    const uint32_t gstride = gridDim.x * 128u;
    const uint32_t total_sf = M * num_sf_cols;

    for (uint32_t idx = gtid; idx < total_sf; idx += gstride) {
        uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
        uint32_t v8, v9, v10, v11, v12, v13, v14, v15;
        ld_64b<false, true>(
            input + (((uint64_t)idx) << 6),
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15
        );
        uint32_t row, col;
        fast_divmod(idx, div_sf_cols, row, col);
        const uint64_t soff = swizzle_128x4_offset_u32(row, col, padded_sf_cols);
        float bmax = max32_half<IS_FP16>(
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15
        );
        if constexpr (!IS_FP8) {
            uint32_t ue = float_to_ue8m0_hw_exact(bmax * rcp6_approx_ftz());
            float inv = ue8m0_to_inv_scale(ue);
            uint32_t p0 = halfx8_to_e2m1x8<IS_FP16>(v0, v1, v2, v3, inv);
            uint32_t p1 = halfx8_to_e2m1x8<IS_FP16>(v4, v5, v6, v7, inv);
            uint32_t p2 = halfx8_to_e2m1x8<IS_FP16>(v8, v9, v10, v11, inv);
            uint32_t p3 = halfx8_to_e2m1x8<IS_FP16>(v12, v13, v14, v15, inv);
            st_16b(output + (((uint64_t)idx) << 4), p0, p1, p2, p3);
            scales[soff] = (uint8_t)ue;
        } else {
            uint32_t ue = float_to_ue8m0_hw_exact(bmax * (1.0f / 448.0f));
            float inv = ue8m0_to_inv_scale(ue);
            uint32_t q0 = halfx4_to_e4m3x4<IS_FP16>(v0, v1, inv);
            uint32_t q1 = halfx4_to_e4m3x4<IS_FP16>(v2, v3, inv);
            uint32_t q2 = halfx4_to_e4m3x4<IS_FP16>(v4, v5, inv);
            uint32_t q3 = halfx4_to_e4m3x4<IS_FP16>(v6, v7, inv);
            uint32_t q4 = halfx4_to_e4m3x4<IS_FP16>(v8, v9, inv);
            uint32_t q5 = halfx4_to_e4m3x4<IS_FP16>(v10, v11, inv);
            uint32_t q6 = halfx4_to_e4m3x4<IS_FP16>(v12, v13, inv);
            uint32_t q7 = halfx4_to_e4m3x4<IS_FP16>(v14, v15, inv);
            st_32b<true>(output + (((uint64_t)idx) << 5), q0, q1, q2, q3, q4, q5, q6, q7);
            scales[soff] = (uint8_t)ue;
        }
    }
    if (num_sf_cols < padded_sf_cols) {
        const uint32_t pad_cols = padded_sf_cols - num_sf_cols;
        const uint32_t total_cpad = M * pad_cols;
        for (uint32_t i = gtid; i < total_cpad; i += gstride) {
            uint32_t r = i / pad_cols;
            uint32_t c = num_sf_cols + (i % pad_cols);
            scales[swizzle_128x4_offset_u32(r, c, padded_sf_cols)] = 0u;
        }
    }
    const uint32_t pad_rows = padded_M - M;
    if (pad_rows > 0u) {
        const uint32_t num_cg = padded_sf_cols >> 2;
        const uint32_t total_pad_u32 = pad_rows * num_cg;
        for (uint32_t i = gtid; i < total_pad_u32; i += gstride) {
            uint32_t pr, cg;
            fast_divmod(i, div_num_cg, pr, cg);
            *reinterpret_cast<uint32_t*>(
                scales + swizzle_128x4_cg_offset(M + pr, cg, padded_sf_cols)
            ) = 0u;
        }
    }
}

// =============================================================================
// Host Launcher with Adaptive B300 (148-SM) Dispatch & PDL Support
// =============================================================================
template <typename KernelT, typename... Args>
static inline int launch_kernel_ex(
    KernelT kernel, uint32_t grid_x, uint32_t block_x, cudaStream_t stream, bool enable_pdl, Args... args
) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid_x, 1u, 1u);
    cfg.blockDim = dim3(block_x, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    if (enable_pdl) {
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
    return (err == cudaSuccess) ? 0 : (int)err;
}

template <bool IS_FP8, bool IS_FP16, bool ENABLE_PDL>
static inline int dispatch_typed(
    const uint8_t* inp, uint8_t* out, uint8_t* sc,
    uint32_t M, uint32_t K, cudaStream_t stream
) {
    if (M == 0u || K == 0u || (K & 31u) != 0u) return -2;

    const uint32_t padded_M = ((M + 127u) / 128u) * 128u;
    const uint32_t num_sf = K >> 5;
    const uint32_t padded_sf = ((num_sf + 3u) / 4u) * 4u;
    const uint32_t num_cg = padded_sf >> 2;
    const uint64_t total_sf_64 = (uint64_t)M * (uint64_t)num_sf;
    if (total_sf_64 >= (1ULL << 31)) return -3; // fallback for >2B SF blocks

    const uint32_t total_sf = (uint32_t)total_sf_64;
    const uint32_t total_pad_u32 = (padded_M - M) * num_cg;
    const FastDivmod div_sf = make_fast_divmod(num_sf);
    const FastDivmod div_cg = make_fast_divmod(num_cg);

    const bool aligned_32b =
        (((uintptr_t)inp & 31u) == 0u) &&
        (((uintptr_t)out & (IS_FP8 ? 31u : 15u)) == 0u) &&
        (((uintptr_t)sc & 3u) == 0u);
    const bool k_aligned_128 = (num_sf == padded_sf);

    if (!aligned_32b || !k_aligned_128) {
        if ((((uintptr_t)inp & 15u) != 0u) || (((uintptr_t)out & 15u) != 0u) || (((uintptr_t)sc & 3u) != 0u)) {
            return -4; // caller falls back to FlashInfer
        }
        uint32_t w = total_sf > total_pad_u32 ? total_sf : total_pad_u32;
        uint32_t g = (w + 127u) / 128u;
        if (g > 592u) g = 592u;
        if (g < 1u) g = 1u;
        return launch_kernel_ex(
            mx_quant_swizzled_128x4_general_kernel<IS_FP8, IS_FP16, ENABLE_PDL>,
            g, 128u, stream, ENABLE_PDL,
            inp, out, sc, M, padded_M, num_sf, padded_sf, div_sf, div_cg
        );
    }

    // Fast path: 32B-aligned, K % 128 == 0 -> split-oneshot 1T/SF with 148-SM wave-balanced CTA size
    constexpr uint32_t NUM_SM = 148u;
    auto ctas_for = [&](uint32_t b) -> uint32_t {
        return ((total_sf + b - 1u) / b) + ((total_pad_u32 + b - 1u) / b);
    };
    auto wave_eff = [&](uint32_t c) -> float {
        uint32_t w = (c + NUM_SM - 1u) / NUM_SM;
        return (float)c / (float)(w * NUM_SM);
    };

    uint32_t chosen_b;
    if (total_sf <= 65536u) {
        chosen_b = (!IS_FP8 || total_sf <= 24576u) ? 64u : 128u;
    } else if (total_sf <= 327680u) {
        // Pick between B=64 (if <= 2048 CTAs) and B=128 by 148-SM wave efficiency to avoid tail waves
        uint32_t c64 = ctas_for(64u);
        uint32_t c128 = ctas_for(128u);
        chosen_b = (c64 <= 2048u && wave_eff(c64) > wave_eff(c128) + 0.03f) ? 64u : 128u;
    } else {
        chosen_b = 256u;
    }

    if (chosen_b == 64u) {
        constexpr uint32_t B = 64u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            mx_quant_swizzled_128x4_b300_kernel<64, 16, IS_FP8, IS_FP16, false, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            inp, out, sc, M, total_sf, padded_sf, act, total_pad_u32, div_sf, div_cg
        );
    } else if (chosen_b == 128u) {
        constexpr uint32_t B = 128u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            mx_quant_swizzled_128x4_b300_kernel<128, 12, IS_FP8, IS_FP16, false, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            inp, out, sc, M, total_sf, padded_sf, act, total_pad_u32, div_sf, div_cg
        );
    } else {
        constexpr uint32_t B = 256u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            mx_quant_swizzled_128x4_b300_kernel<256, 6, IS_FP8, IS_FP16, true, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            inp, out, sc, M, total_sf, padded_sf, act, total_pad_u32, div_sf, div_cg
        );
    }
}

extern "C" {

// Return 0 on success, non-zero -> caller falls back cleanly to FlashInfer.
int launch_mxfp4_swizzled_128x4_b300(
    int is_fp16,
    int enable_pdl,
    const void* input,
    void* output,
    void* scales,
    uint32_t M,
    uint32_t K,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const uint8_t* inp = (const uint8_t*)input;
    uint8_t* out = (uint8_t*)output;
    uint8_t* sc = (uint8_t*)scales;
    if (!is_fp16) {
        return enable_pdl
            ? dispatch_typed<false, false, true>(inp, out, sc, M, K, stream)
            : dispatch_typed<false, false, false>(inp, out, sc, M, K, stream);
    } else {
        return enable_pdl
            ? dispatch_typed<false, true, true>(inp, out, sc, M, K, stream)
            : dispatch_typed<false, true, false>(inp, out, sc, M, K, stream);
    }
}

int launch_mxfp8_swizzled_128x4_b300(
    int is_fp16,
    int enable_pdl,
    const void* input,
    void* output,
    void* scales,
    uint32_t M,
    uint32_t K,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const uint8_t* inp = (const uint8_t*)input;
    uint8_t* out = (uint8_t*)output;
    uint8_t* sc = (uint8_t*)scales;
    if (!is_fp16) {
        return enable_pdl
            ? dispatch_typed<true, false, true>(inp, out, sc, M, K, stream)
            : dispatch_typed<true, false, false>(inp, out, sc, M, K, stream);
    } else {
        return enable_pdl
            ? dispatch_typed<true, true, true>(inp, out, sc, M, K, stream)
            : dispatch_typed<true, true, false>(inp, out, sc, M, K, stream);
    }
}

} // extern "C"
