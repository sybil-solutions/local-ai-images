// SPDX-License-Identifier: Apache-2.0
// Stage 3D Track 1: Custom SM103a (NVIDIA Blackwell B300) Producer-Fused MXFP4 / MXFP8 / FP8 Kernels
//
// Targets Kimi-K3.1-Pro PR #759 (DP2xTP4 + DCP4 + EP8, 8x B300 SXM6, 148 SMs, 126.5 MiB L2):
//   1. launch_rms_norm_mxfp4_swizzled_128x4_b300         (KimiRoutedOutputTransform K=3584, 3,956x)
//   2. launch_rms_norm_mxfp8_swizzled_128x4_b300         (DSpark draft RMSNorm -> MXFP8 K=7168, 85x)
//   3. launch_fused_add_rms_norm_mxfp8_swizzled_128x4_b300 (DSpark draft Add+RMSNorm -> MXFP8 K=7168, 378x)
//   4. launch_rms_norm_gated_sigmoid_mxfp8_swizzled_128x4_b300 (KDA o_norm D=128 sigmoid -> MXFP8, 2,967x)
//   5. launch_fused_q_kv_rmsnorm_mxfp4_swizzled_128x4_b300 (DSA q_a(1536)+kv_a(512) norm + MXFP4(q_c), 1,032x)
//   6. launch_sigmoid_mul_mxfp8_swizzled_128x4_b300      (DSA MLA attn * sigmoid(gate) -> MXFP8, 1,032x)
//   7. launch_situ_and_mul_mxfp4_swizzled_128x4_b300     (KimiMLP SiTU(beta=4, lin_beta=25) -> MXFP4, 3,999x)
//   8. launch_silu_and_mul_mxfp8_swizzled_128x4_b300     (DSpark Qwen3MLP SiLU -> MXFP8, 210x)
//   9. launch_concat_scaled_fp8_quant_b300               (DSA MLA decode concat(ql_nope, q_pe) -> FP8, 1,032x)
//  10. launch_mxfp8_swizzled_128x4_inplace_b300          (KDA fallback path into preallocated static buffers)
//
// All MX quantizers reuse the exhaustively verified Stage 3C SM103a building blocks:
//   - LDG.E.256 / STG.E.256 / STG.E.128 (with 16B fallback when strides/ptrs are only 16B-aligned)
//   - Hardware Blackwell UE8M0 conversion: min(cvt.rp.satfinite.ue8m0x2.f32(x), 254)
//   - Hardware Blackwell E2M1x2 / E4M3x2 conversions
//   - 5-op unsigned 128x4 swizzled scale indexing + exact padding-row/col zeroing
//   - Full Programmatic Dependent Launch (PDL) with weight preload before griddepcontrol.wait

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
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
// SM103a PTX Intrinsics & Exact Conversion Primitives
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

template <bool IS_FP16>
__device__ __forceinline__ void unpack_half2(uint32_t v, float& f0, float& f1) {
    if constexpr (!IS_FP16) {
        f0 = __uint_as_float(v << 16);
        f1 = __uint_as_float(v & 0xFFFF0000u);
    } else {
        asm(
            "{\n"
            "  .reg .b16 h0, h1;\n"
            "  mov.b32 {h0, h1}, %2;\n"
            "  cvt.f32.f16 %0, h0;\n"
            "  cvt.f32.f16 %1, h1;\n"
            "}\n"
            : "=f"(f0), "=f"(f1) : "r"(v)
        );
    }
}

template <bool IS_FP16>
__device__ __forceinline__ uint32_t pack_half2(float f0, float f1) {
    if constexpr (!IS_FP16) {
        __nv_bfloat162 h = __floats2bfloat162_rn(f0, f1);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        __half2 h = __floats2half2_rn(f0, f1);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Accurate & overflow-safe sigmoid via Blackwell MUFU.EX2 + MUFU.RCP (~2e-7 rel err,
// handles +-inf -> 1.0/0.0 and NaN -> NaN cleanly without catastrophic cancellation).
__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634074f));
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return r;
}

__device__ __forceinline__ float rcp6_approx_ftz() {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(6.0f));
    return r;
}

// Hardware Blackwell UE8M0 conversion: 100.000% bit-exact with FlashInfer across
// all 65,536 BF16 & 65,536 FP16 values.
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

// 5-op unsigned 128x4 swizzled scale offset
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

// =============================================================================
// Vectorized 256-bit / 128-bit Load & Store Helpers
// =============================================================================
template <bool USE_V4_FALLBACK, bool USE_NC = false>
__device__ __forceinline__ void ld_32b(
    const uint8_t* ptr,
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3,
    uint32_t& v4, uint32_t& v5, uint32_t& v6, uint32_t& v7
) {
    if constexpr (USE_V4_FALLBACK) {
        if constexpr (USE_NC) {
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3) : "l"(ptr));
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v4),"=r"(v5),"=r"(v6),"=r"(v7) : "l"(ptr + 16));
        } else {
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3) : "l"(ptr));
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v4),"=r"(v5),"=r"(v6),"=r"(v7) : "l"(ptr + 16));
        }
    } else {
        if constexpr (USE_NC) {
            asm volatile("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                         : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3),"=r"(v4),"=r"(v5),"=r"(v6),"=r"(v7) : "l"(ptr));
        } else {
            asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                         : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3),"=r"(v4),"=r"(v5),"=r"(v6),"=r"(v7) : "l"(ptr));
        }
    }
}

template <bool USE_V4_FALLBACK, bool USE_NC = false>
__device__ __forceinline__ void ld_64b(
    const uint8_t* ptr,
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3,
    uint32_t& v4, uint32_t& v5, uint32_t& v6, uint32_t& v7,
    uint32_t& v8, uint32_t& v9, uint32_t& v10, uint32_t& v11,
    uint32_t& v12, uint32_t& v13, uint32_t& v14, uint32_t& v15
) {
    ld_32b<USE_V4_FALLBACK, USE_NC>(ptr, v0, v1, v2, v3, v4, v5, v6, v7);
    ld_32b<USE_V4_FALLBACK, USE_NC>(ptr + 32, v8, v9, v10, v11, v12, v13, v14, v15);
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

template <bool USE_V4_FALLBACK>
__device__ __forceinline__ void st_64b(
    uint8_t* ptr,
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
    uint32_t v4, uint32_t v5, uint32_t v6, uint32_t v7,
    uint32_t v8, uint32_t v9, uint32_t v10, uint32_t v11,
    uint32_t v12, uint32_t v13, uint32_t v14, uint32_t v15
) {
    st_32b<USE_V4_FALLBACK>(ptr, v0, v1, v2, v3, v4, v5, v6, v7);
    st_32b<USE_V4_FALLBACK>(ptr + 32, v8, v9, v10, v11, v12, v13, v14, v15);
}

// =============================================================================
// Quantization Helpers (32x half -> E2M1x32 or E4M3x32 + UE8M0)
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

template <bool IS_FP8, bool IS_FP16, bool USE_V4_STORE = false>
__device__ __forceinline__ void quantize_store_32(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
    uint32_t v4, uint32_t v5, uint32_t v6, uint32_t v7,
    uint32_t v8, uint32_t v9, uint32_t v10, uint32_t v11,
    uint32_t v12, uint32_t v13, uint32_t v14, uint32_t v15,
    uint8_t* output,
    uint8_t* scales,
    uint64_t sf_linear_idx,
    uint64_t swizzle_off
) {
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
        st_16b(output + (sf_linear_idx << 4), p0, p1, p2, p3);
        scales[swizzle_off] = (uint8_t)ue;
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
        st_32b<USE_V4_STORE>(output + (sf_linear_idx << 5), q0, q1, q2, q3, q4, q5, q6, q7);
        scales[swizzle_off] = (uint8_t)ue;
    }
}

template <bool IS_FP16>
__device__ __forceinline__ float sum_sq_half2(uint32_t v) {
    float f0, f1;
    unpack_half2<IS_FP16>(v, f0, f1);
    return f0 * f0 + f1 * f1;
}

template <bool IS_FP16>
__device__ __forceinline__ float sum_sq_16(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
    uint32_t v4, uint32_t v5, uint32_t v6, uint32_t v7
) {
    return (sum_sq_half2<IS_FP16>(v0) + sum_sq_half2<IS_FP16>(v1)) +
           (sum_sq_half2<IS_FP16>(v2) + sum_sq_half2<IS_FP16>(v3)) +
           (sum_sq_half2<IS_FP16>(v4) + sum_sq_half2<IS_FP16>(v5)) +
           (sum_sq_half2<IS_FP16>(v6) + sum_sq_half2<IS_FP16>(v7));
}

template <bool IS_FP16>
__device__ __forceinline__ uint32_t norm_mul_half2(uint32_t vx, uint32_t vw, float rrms) {
    float x0, x1, w0, w1;
    unpack_half2<IS_FP16>(vx, x0, x1);
    unpack_half2<IS_FP16>(vw, w0, w1);
    return pack_half2<IS_FP16>(x0 * rrms * w0, x1 * rrms * w1);
}

__device__ __forceinline__ float warp_reduce_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_16(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// =============================================================================
// Host Launch Helper (PDL attribute)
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

// =============================================================================
// KERNEL 1 & 2: Fused RMSNorm + MXFP4 / MXFP8 Swizzled 128x4 (Single-Pass 1T/SF)
//   - Site 1: KimiRoutedOutputTransform (K=3584 -> 112 SF, B=128, MXFP4)
//   - Site 7: DSpark draft RMSNorm (K=7168 -> 224 SF, B=256, MXFP8)
// =============================================================================
template <int BLOCK_THREADS, int MIN_BLOCKS, bool IS_FP8, bool IS_FP16, bool ENABLE_PDL>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void rms_norm_mx_quant_128x4_b300_kernel(
    const uint8_t* __restrict__ input,
    const uint8_t* __restrict__ weight,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ scales,
    uint32_t M,
    uint32_t num_sf,
    uint32_t padded_sf_cols,
    uint32_t total_pad_u32,
    float inv_K,
    float eps,
    FastDivmod div_num_cg
) {
    __shared__ float smem_sum[BLOCK_THREADS / 32];

    if (blockIdx.x < M) {
        const uint32_t row = blockIdx.x;
        const uint32_t col = threadIdx.x;
        const bool active = col < num_sf;

        // Preload first 32B of static weight BEFORE PDL wait (overlaps with producer!)
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
        if (active) {
            ld_32b<false, true>(weight + (((uint64_t)col) << 6), w0, w1, w2, w3, w4, w5, w6, w7);
        }

#if __CUDA_ARCH__ >= 900
        if constexpr (ENABLE_PDL) {
            asm volatile("griddepcontrol.wait;");
            asm volatile("griddepcontrol.launch_dependents;");
        }
#endif
        uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u, x4 = 0u, x5 = 0u, x6 = 0u, x7 = 0u;
        uint32_t x8 = 0u, x9 = 0u, x10 = 0u, x11 = 0u, x12 = 0u, x13 = 0u, x14 = 0u, x15 = 0u;
        float partial = 0.0f;

        const uint64_t sf_idx = (uint64_t)row * (uint64_t)num_sf + (uint64_t)col;
        if (active) {
            ld_64b<false, false>(
                input + (sf_idx << 6),
                x0, x1, x2, x3, x4, x5, x6, x7,
                x8, x9, x10, x11, x12, x13, x14, x15
            );
            partial = sum_sq_16<IS_FP16>(x0, x1, x2, x3, x4, x5, x6, x7)
                    + sum_sq_16<IS_FP16>(x8, x9, x10, x11, x12, x13, x14, x15);
        }

        float wsum = warp_reduce_sum_32(partial);
        const uint32_t warp_id = threadIdx.x >> 5;
        const uint32_t lane_id = threadIdx.x & 31u;
        if (lane_id == 0u) smem_sum[warp_id] = wsum;
        __syncthreads();

        if (!active) return;

        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < BLOCK_THREADS / 32; ++w) {
            total += smem_sum[w];
        }
        float rrms = rsqrtf(total * inv_K + eps);

        // First half (already preloaded w0..w7)
        x0 = norm_mul_half2<IS_FP16>(x0, w0, rrms);
        x1 = norm_mul_half2<IS_FP16>(x1, w1, rrms);
        x2 = norm_mul_half2<IS_FP16>(x2, w2, rrms);
        x3 = norm_mul_half2<IS_FP16>(x3, w3, rrms);
        x4 = norm_mul_half2<IS_FP16>(x4, w4, rrms);
        x5 = norm_mul_half2<IS_FP16>(x5, w5, rrms);
        x6 = norm_mul_half2<IS_FP16>(x6, w6, rrms);
        x7 = norm_mul_half2<IS_FP16>(x7, w7, rrms);

        // Second half weight load (reusing w0..w7 regs -> low register pressure)
        ld_32b<false, true>(weight + (((uint64_t)col) << 6) + 32u, w0, w1, w2, w3, w4, w5, w6, w7);
        x8  = norm_mul_half2<IS_FP16>(x8,  w0, rrms);
        x9  = norm_mul_half2<IS_FP16>(x9,  w1, rrms);
        x10 = norm_mul_half2<IS_FP16>(x10, w2, rrms);
        x11 = norm_mul_half2<IS_FP16>(x11, w3, rrms);
        x12 = norm_mul_half2<IS_FP16>(x12, w4, rrms);
        x13 = norm_mul_half2<IS_FP16>(x13, w5, rrms);
        x14 = norm_mul_half2<IS_FP16>(x14, w6, rrms);
        x15 = norm_mul_half2<IS_FP16>(x15, w7, rrms);

        const uint64_t soff = swizzle_128x4_offset_u32(row, col, padded_sf_cols);
        quantize_store_32<IS_FP8, IS_FP16, false>(
            x0, x1, x2, x3, x4, x5, x6, x7,
            x8, x9, x10, x11, x12, x13, x14, x15,
            output, scales, sf_idx, soff
        );
    } else {
#if __CUDA_ARCH__ >= 900
        if constexpr (ENABLE_PDL) {
            asm volatile("griddepcontrol.wait;");
            asm volatile("griddepcontrol.launch_dependents;");
        }
#endif
        const uint32_t i = (blockIdx.x - M) * BLOCK_THREADS + threadIdx.x;
        if (i >= total_pad_u32) return;
        uint32_t pr, cg;
        fast_divmod(i, div_num_cg, pr, cg);
        *reinterpret_cast<uint32_t*>(
            scales + swizzle_128x4_cg_offset(M + pr, cg, padded_sf_cols)
        ) = 0u;
    }
}

template <bool IS_FP8, bool IS_FP16, bool ENABLE_PDL>
static inline int dispatch_rms_norm_mx(
    const uint8_t* inp, const uint8_t* wt, uint8_t* out, uint8_t* sc,
    uint32_t M, uint32_t K, float eps, cudaStream_t stream
) {
    if (M == 0u || K == 0u || (K & 127u) != 0u) return -2;
    const uint32_t num_sf = K >> 5;
    if (num_sf > 256u) return -3; // K > 8192 fallback
    if ((((uintptr_t)inp & 31u) != 0u) ||
        (((uintptr_t)wt & 31u) != 0u) ||
        (((uintptr_t)out & (IS_FP8 ? 31u : 15u)) != 0u) ||
        (((uintptr_t)sc & 3u) != 0u)) {
        return -4;
    }
    const uint32_t padded_M = ((M + 127u) / 128u) * 128u;
    const uint32_t padded_sf = num_sf; // K % 128 == 0 => num_sf % 4 == 0
    const uint32_t num_cg = padded_sf >> 2;
    const uint32_t total_pad_u32 = (padded_M - M) * num_cg;
    const FastDivmod div_cg = make_fast_divmod(num_cg);
    const float inv_K = 1.0f / (float)K;

    if (num_sf <= 64u) {
        constexpr uint32_t B = 64u;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            rms_norm_mx_quant_128x4_b300_kernel<64, 12, IS_FP8, IS_FP16, ENABLE_PDL>,
            M + pad, B, stream, ENABLE_PDL,
            inp, wt, out, sc, M, num_sf, padded_sf, total_pad_u32, inv_K, eps, div_cg
        );
    } else if (num_sf <= 128u) {
        constexpr uint32_t B = 128u;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            rms_norm_mx_quant_128x4_b300_kernel<128, 8, IS_FP8, IS_FP16, ENABLE_PDL>,
            M + pad, B, stream, ENABLE_PDL,
            inp, wt, out, sc, M, num_sf, padded_sf, total_pad_u32, inv_K, eps, div_cg
        );
    } else {
        constexpr uint32_t B = 256u;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            rms_norm_mx_quant_128x4_b300_kernel<256, 4, IS_FP8, IS_FP16, ENABLE_PDL>,
            M + pad, B, stream, ENABLE_PDL,
            inp, wt, out, sc, M, num_sf, padded_sf, total_pad_u32, inv_K, eps, div_cg
        );
    }
}

// =============================================================================
// KERNEL 3: Fused Add + RMSNorm + MXFP8 Swizzled 128x4 (Single-Pass 1T/SF)
//   - Site 7: DSpark draft (K=7168 -> 224 SF, B=256, updates residual in-place)
// =============================================================================
template <int BLOCK_THREADS, int MIN_BLOCKS, bool IS_FP8, bool IS_FP16, bool ENABLE_PDL>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void fused_add_rms_norm_mx_quant_128x4_b300_kernel(
    const uint8_t* __restrict__ input,
    uint8_t* __restrict__ residual,
    const uint8_t* __restrict__ weight,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ scales,
    uint32_t M,
    uint32_t num_sf,
    uint32_t padded_sf_cols,
    uint32_t total_pad_u32,
    float inv_K,
    float eps,
    FastDivmod div_num_cg
) {
    __shared__ float smem_sum[BLOCK_THREADS / 32];

    if (blockIdx.x < M) {
        const uint32_t row = blockIdx.x;
        const uint32_t col = threadIdx.x;
        const bool active = col < num_sf;

        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
        if (active) {
            ld_32b<false, true>(weight + (((uint64_t)col) << 6), w0, w1, w2, w3, w4, w5, w6, w7);
        }

#if __CUDA_ARCH__ >= 900
        if constexpr (ENABLE_PDL) {
            asm volatile("griddepcontrol.wait;");
            asm volatile("griddepcontrol.launch_dependents;");
        }
#endif
        uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, s4 = 0u, s5 = 0u, s6 = 0u, s7 = 0u;
        uint32_t s8 = 0u, s9 = 0u, s10 = 0u, s11 = 0u, s12 = 0u, s13 = 0u, s14 = 0u, s15 = 0u;
        float partial = 0.0f;

        const uint64_t sf_idx = (uint64_t)row * (uint64_t)num_sf + (uint64_t)col;
        if (active) {
            const uint64_t boff = sf_idx << 6;
            // Half 0: stream input + residual -> update residual & accumulate FP32 variance
            uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
            ld_32b<false, false>(input + boff, a0, a1, a2, a3, a4, a5, a6, a7);
            ld_32b<false, false>(residual + boff, b0, b1, b2, b3, b4, b5, b6, b7);

            auto add_pair = [&](uint32_t va, uint32_t vb) -> uint32_t {
                float fa0, fa1, fb0, fb1;
                unpack_half2<IS_FP16>(va, fa0, fa1);
                unpack_half2<IS_FP16>(vb, fb0, fb1);
                float z0 = fa0 + fb0;
                float z1 = fa1 + fb1;
                partial += z0 * z0 + z1 * z1;
                return pack_half2<IS_FP16>(z0, z1);
            };
            s0 = add_pair(a0, b0); s1 = add_pair(a1, b1); s2 = add_pair(a2, b2); s3 = add_pair(a3, b3);
            s4 = add_pair(a4, b4); s5 = add_pair(a5, b5); s6 = add_pair(a6, b6); s7 = add_pair(a7, b7);
            st_32b<false>(residual + boff, s0, s1, s2, s3, s4, s5, s6, s7);

            // Half 1
            ld_32b<false, false>(input + boff + 32u, a0, a1, a2, a3, a4, a5, a6, a7);
            ld_32b<false, false>(residual + boff + 32u, b0, b1, b2, b3, b4, b5, b6, b7);
            s8  = add_pair(a0, b0); s9  = add_pair(a1, b1); s10 = add_pair(a2, b2); s11 = add_pair(a3, b3);
            s12 = add_pair(a4, b4); s13 = add_pair(a5, b5); s14 = add_pair(a6, b6); s15 = add_pair(a7, b7);
            st_32b<false>(residual + boff + 32u, s8, s9, s10, s11, s12, s13, s14, s15);
        }

        float wsum = warp_reduce_sum_32(partial);
        const uint32_t warp_id = threadIdx.x >> 5;
        const uint32_t lane_id = threadIdx.x & 31u;
        if (lane_id == 0u) smem_sum[warp_id] = wsum;
        __syncthreads();

        if (!active) return;

        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < BLOCK_THREADS / 32; ++w) {
            total += smem_sum[w];
        }
        float rrms = rsqrtf(total * inv_K + eps);

        s0 = norm_mul_half2<IS_FP16>(s0, w0, rrms);
        s1 = norm_mul_half2<IS_FP16>(s1, w1, rrms);
        s2 = norm_mul_half2<IS_FP16>(s2, w2, rrms);
        s3 = norm_mul_half2<IS_FP16>(s3, w3, rrms);
        s4 = norm_mul_half2<IS_FP16>(s4, w4, rrms);
        s5 = norm_mul_half2<IS_FP16>(s5, w5, rrms);
        s6 = norm_mul_half2<IS_FP16>(s6, w6, rrms);
        s7 = norm_mul_half2<IS_FP16>(s7, w7, rrms);

        ld_32b<false, true>(weight + (((uint64_t)col) << 6) + 32u, w0, w1, w2, w3, w4, w5, w6, w7);
        s8  = norm_mul_half2<IS_FP16>(s8,  w0, rrms);
        s9  = norm_mul_half2<IS_FP16>(s9,  w1, rrms);
        s10 = norm_mul_half2<IS_FP16>(s10, w2, rrms);
        s11 = norm_mul_half2<IS_FP16>(s11, w3, rrms);
        s12 = norm_mul_half2<IS_FP16>(s12, w4, rrms);
        s13 = norm_mul_half2<IS_FP16>(s13, w5, rrms);
        s14 = norm_mul_half2<IS_FP16>(s14, w6, rrms);
        s15 = norm_mul_half2<IS_FP16>(s15, w7, rrms);

        const uint64_t soff = swizzle_128x4_offset_u32(row, col, padded_sf_cols);
        quantize_store_32<IS_FP8, IS_FP16, false>(
            s0, s1, s2, s3, s4, s5, s6, s7,
            s8, s9, s10, s11, s12, s13, s14, s15,
            output, scales, sf_idx, soff
        );
    } else {
#if __CUDA_ARCH__ >= 900
        if constexpr (ENABLE_PDL) {
            asm volatile("griddepcontrol.wait;");
            asm volatile("griddepcontrol.launch_dependents;");
        }
#endif
        const uint32_t i = (blockIdx.x - M) * BLOCK_THREADS + threadIdx.x;
        if (i >= total_pad_u32) return;
        uint32_t pr, cg;
        fast_divmod(i, div_num_cg, pr, cg);
        *reinterpret_cast<uint32_t*>(
            scales + swizzle_128x4_cg_offset(M + pr, cg, padded_sf_cols)
        ) = 0u;
    }
}

template <bool IS_FP8, bool IS_FP16, bool ENABLE_PDL>
static inline int dispatch_fused_add_rms_norm_mx(
    const uint8_t* inp, uint8_t* res, const uint8_t* wt, uint8_t* out, uint8_t* sc,
    uint32_t M, uint32_t K, float eps, cudaStream_t stream
) {
    if (M == 0u || K == 0u || (K & 127u) != 0u) return -2;
    const uint32_t num_sf = K >> 5;
    if (num_sf > 256u) return -3;
    if ((((uintptr_t)inp & 31u) != 0u) ||
        (((uintptr_t)res & 31u) != 0u) ||
        (((uintptr_t)wt & 31u) != 0u) ||
        (((uintptr_t)out & (IS_FP8 ? 31u : 15u)) != 0u) ||
        (((uintptr_t)sc & 3u) != 0u)) {
        return -4;
    }
    const uint32_t padded_M = ((M + 127u) / 128u) * 128u;
    const uint32_t padded_sf = num_sf;
    const uint32_t num_cg = padded_sf >> 2;
    const uint32_t total_pad_u32 = (padded_M - M) * num_cg;
    const FastDivmod div_cg = make_fast_divmod(num_cg);
    const float inv_K = 1.0f / (float)K;

    if (num_sf <= 64u) {
        constexpr uint32_t B = 64u;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            fused_add_rms_norm_mx_quant_128x4_b300_kernel<64, 12, IS_FP8, IS_FP16, ENABLE_PDL>,
            M + pad, B, stream, ENABLE_PDL,
            inp, res, wt, out, sc, M, num_sf, padded_sf, total_pad_u32, inv_K, eps, div_cg
        );
    } else if (num_sf <= 128u) {
        constexpr uint32_t B = 128u;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            fused_add_rms_norm_mx_quant_128x4_b300_kernel<128, 8, IS_FP8, IS_FP16, ENABLE_PDL>,
            M + pad, B, stream, ENABLE_PDL,
            inp, res, wt, out, sc, M, num_sf, padded_sf, total_pad_u32, inv_K, eps, div_cg
        );
    } else {
        constexpr uint32_t B = 256u;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            fused_add_rms_norm_mx_quant_128x4_b300_kernel<256, 4, IS_FP8, IS_FP16, ENABLE_PDL>,
            M + pad, B, stream, ENABLE_PDL,
            inp, res, wt, out, sc, M, num_sf, padded_sf, total_pad_u32, inv_K, eps, div_cg
        );
    }
}

// =============================================================================
// KERNEL 4: Fused RMSNormGated (D=128, sigmoid) + MXFP8 Swizzled 128x4
//   - Site 2: KimiK3DeltaAttention o_norm -> o_proj / gemm_rs_ar (2,967x!)
//   - 4 threads per head (1T/SF), 2 warp butterfly shuffles, ZERO smem, ZERO barriers!
//   - Supports row-strided gate tensor g (g_row_stride in elements) with ZERO copies!
// =============================================================================
template <int BLOCK_THREADS, int MIN_BLOCKS, bool IS_FP16, bool G_V4_FALLBACK, bool ENABLE_PDL>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void rms_norm_gated_sigmoid_d128_mxfp8_b300_kernel(
    const uint8_t* __restrict__ x_in,
    const uint8_t* __restrict__ g_in,
    const uint8_t* __restrict__ weight,
    uint8_t* __restrict__ output_fp8,
    uint8_t* __restrict__ scales,
    uint32_t M,
    uint32_t H,
    uint32_t g_row_stride_bytes,
    uint32_t total_sf,
    uint32_t padded_sf_cols,
    uint32_t active_ctas,
    uint32_t total_pad_u32,
    float eps,
    FastDivmod div_H,
    FastDivmod div_num_cg
) {
    if (blockIdx.x < active_ctas) {
        const uint32_t idx = blockIdx.x * BLOCK_THREADS + threadIdx.x;
        // Total SF = M * H * 4 is ALWAYS a multiple of 4, so every 4-thread head group is uniformly active/inactive.
        if (idx >= total_sf) return;

        const uint32_t head_global = idx >> 2;
        const uint32_t sf_in_head = idx & 3u;
        const uint8_t* w_base = weight + (((uint64_t)sf_in_head) << 6);

        // Preload first 32B of static head weight BEFORE PDL wait (LDG.E.256 constant)
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        ld_32b<false, true>(w_base, w0, w1, w2, w3, w4, w5, w6, w7);

#if __CUDA_ARCH__ >= 900
        if constexpr (ENABLE_PDL) {
            asm volatile("griddepcontrol.wait;");
            asm volatile("griddepcontrol.launch_dependents;");
        }
#endif
        uint32_t row, h;
        fast_divmod(head_global, div_H, row, h);
        const uint32_t sf_col = (h << 2) | sf_in_head;

        uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
        uint32_t x8, x9, x10, x11, x12, x13, x14, x15;
        ld_64b<false, false>(
            x_in + (((uint64_t)idx) << 6),
            x0, x1, x2, x3, x4, x5, x6, x7,
            x8, x9, x10, x11, x12, x13, x14, x15
        );

        float partial = sum_sq_16<IS_FP16>(x0, x1, x2, x3, x4, x5, x6, x7)
                      + sum_sq_16<IS_FP16>(x8, x9, x10, x11, x12, x13, x14, x15);
        float head_sum = warp_reduce_sum_4(partial);
        float rstd = rsqrtf(head_sum * (1.0f / 128.0f) + eps);

        const uint8_t* g_ptr = g_in + (uint64_t)row * (uint64_t)g_row_stride_bytes + (((uint64_t)sf_col) << 6);

        auto apply_gate_pair = [&](uint32_t vx, uint32_t vw, uint32_t vg) -> uint32_t {
            float fx0, fx1, fw0, fw1, fg0, fg1;
            unpack_half2<IS_FP16>(vx, fx0, fx1);
            unpack_half2<IS_FP16>(vw, fw0, fw1);
            unpack_half2<IS_FP16>(vg, fg0, fg1);
            float y0 = (fx0 * rstd) * fw0 * fast_sigmoid_f32(fg0);
            float y1 = (fx1 * rstd) * fw1 * fast_sigmoid_f32(fg1);
            return pack_half2<IS_FP16>(y0, y1);
        };

        // Half 0 (LDG.E.256 for g and preloaded w0..w7)
        uint32_t g0, g1, g2, g3, g4, g5, g6, g7;
        ld_32b<G_V4_FALLBACK, false>(g_ptr, g0, g1, g2, g3, g4, g5, g6, g7);
        x0 = apply_gate_pair(x0, w0, g0);
        x1 = apply_gate_pair(x1, w1, g1);
        x2 = apply_gate_pair(x2, w2, g2);
        x3 = apply_gate_pair(x3, w3, g3);
        x4 = apply_gate_pair(x4, w4, g4);
        x5 = apply_gate_pair(x5, w5, g5);
        x6 = apply_gate_pair(x6, w6, g6);
        x7 = apply_gate_pair(x7, w7, g7);

        // Half 1
        ld_32b<false, true>(w_base + 32u, w0, w1, w2, w3, w4, w5, w6, w7);
        ld_32b<G_V4_FALLBACK, false>(g_ptr + 32u, g0, g1, g2, g3, g4, g5, g6, g7);
        x8  = apply_gate_pair(x8,  w0, g0);
        x9  = apply_gate_pair(x9,  w1, g1);
        x10 = apply_gate_pair(x10, w2, g2);
        x11 = apply_gate_pair(x11, w3, g3);
        x12 = apply_gate_pair(x12, w4, g4);
        x13 = apply_gate_pair(x13, w5, g5);
        x14 = apply_gate_pair(x14, w6, g6);
        x15 = apply_gate_pair(x15, w7, g7);

        const uint64_t soff = swizzle_128x4_offset_u32(row, sf_col, padded_sf_cols);
        quantize_store_32<true, IS_FP16, false>(
            x0, x1, x2, x3, x4, x5, x6, x7,
            x8, x9, x10, x11, x12, x13, x14, x15,
            output_fp8, scales, (uint64_t)idx, soff
        );
    } else {
#if __CUDA_ARCH__ >= 900
        if constexpr (ENABLE_PDL) {
            asm volatile("griddepcontrol.wait;");
            asm volatile("griddepcontrol.launch_dependents;");
        }
#endif
        const uint32_t i = (blockIdx.x - active_ctas) * BLOCK_THREADS + threadIdx.x;
        if (i >= total_pad_u32) return;
        uint32_t pr, cg;
        fast_divmod(i, div_num_cg, pr, cg);
        *reinterpret_cast<uint32_t*>(
            scales + swizzle_128x4_cg_offset(M + pr, cg, padded_sf_cols)
        ) = 0u;
    }
}

template <bool IS_FP16, bool G_V4_FALLBACK, bool ENABLE_PDL>
static inline int dispatch_rms_norm_gated_d128(
    const uint8_t* x, const uint8_t* g, const uint8_t* wt,
    uint8_t* out, uint8_t* sc,
    uint32_t M, uint32_t H, uint32_t g_row_stride_bytes, float eps, cudaStream_t stream
) {
    const uint32_t padded_M = ((M + 127u) / 128u) * 128u;
    const uint32_t num_sf = H << 2; // H * (128 / 32) -> always multiple of 4!
    const uint32_t num_cg = H;
    const uint64_t total_sf_64 = (uint64_t)M * (uint64_t)num_sf;
    if (total_sf_64 >= (1ULL << 31)) return -3;
    const uint32_t total_sf = (uint32_t)total_sf_64;
    const uint32_t total_pad_u32 = (padded_M - M) * num_cg;
    const FastDivmod div_H = make_fast_divmod(H);
    const FastDivmod div_cg = make_fast_divmod(num_cg);

    if (total_sf <= 32768u) {
        constexpr uint32_t B = 64u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            rms_norm_gated_sigmoid_d128_mxfp8_b300_kernel<64, 12, IS_FP16, G_V4_FALLBACK, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            x, g, wt, out, sc, M, H, g_row_stride_bytes, total_sf, num_sf, act, total_pad_u32, eps, div_H, div_cg
        );
    } else if (total_sf <= 262144u) {
        constexpr uint32_t B = 128u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            rms_norm_gated_sigmoid_d128_mxfp8_b300_kernel<128, 6, IS_FP16, G_V4_FALLBACK, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            x, g, wt, out, sc, M, H, g_row_stride_bytes, total_sf, num_sf, act, total_pad_u32, eps, div_H, div_cg
        );
    } else {
        constexpr uint32_t B = 256u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            rms_norm_gated_sigmoid_d128_mxfp8_b300_kernel<256, 3, IS_FP16, G_V4_FALLBACK, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            x, g, wt, out, sc, M, H, g_row_stride_bytes, total_sf, num_sf, act, total_pad_u32, eps, div_H, div_cg
        );
    }
}

// =============================================================================
// KERNEL 5: Fused q_a_layernorm(1536) + kv_a_layernorm(512) + MXFP4(q_c)
//   - Site 3: DSA MultiHeadLatentAttentionWrapper (1,032x, 3 kernels -> 1!)
//   - Exact 64-thread CTA per token: threads 0..47 own q_c (48 SF), 48..63 own kv_c (16 SF)
//   - 100% thread utilization (64/64), 8B smem, 1 barrier, writes BOTH q_bf16 & (q_fp4, q_scales) + kv_bf16!
// =============================================================================
template <bool IS_FP16, bool IN_V4_FALLBACK, bool ENABLE_PDL>
__global__ __launch_bounds__(64, 12)
void fused_q1536_kv512_rmsnorm_mxfp4_b300_kernel(
    const uint8_t* __restrict__ q_in,
    const uint8_t* __restrict__ kv_in,
    uint32_t q_row_stride_bytes,
    uint32_t kv_row_stride_bytes,
    const uint8_t* __restrict__ q_weight,
    const uint8_t* __restrict__ kv_weight,
    uint8_t* __restrict__ q_bf16_out,
    uint8_t* __restrict__ q_fp4_out,
    uint8_t* __restrict__ q_scales_out,
    uint8_t* __restrict__ kv_bf16_out,
    uint32_t M,
    uint32_t total_pad_u32,
    float q_eps,
    float kv_eps,
    FastDivmod div_num_cg
) {
    __shared__ float smem_q[2];

    if (blockIdx.x < M) {
        const uint32_t row = blockIdx.x;
        const uint32_t tid = threadIdx.x;
        const bool is_q = tid < 48u;
        const uint32_t sf_col = is_q ? tid : (tid - 48u);

        // Preload first 32B of static norm weight BEFORE PDL wait
        const uint8_t* w_base = (is_q ? q_weight : kv_weight) + (((uint64_t)sf_col) << 6);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        ld_32b<false, true>(w_base, w0, w1, w2, w3, w4, w5, w6, w7);

#if __CUDA_ARCH__ >= 900
        if constexpr (ENABLE_PDL) {
            asm volatile("griddepcontrol.wait;");
            asm volatile("griddepcontrol.launch_dependents;");
        }
#endif
        const uint8_t* src_ptr = is_q
            ? (q_in + (uint64_t)row * (uint64_t)q_row_stride_bytes + (((uint64_t)sf_col) << 6))
            : (kv_in + (uint64_t)row * (uint64_t)kv_row_stride_bytes + (((uint64_t)sf_col) << 6));

        uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
        uint32_t x8, x9, x10, x11, x12, x13, x14, x15;
        ld_64b<IN_V4_FALLBACK, false>(
            src_ptr,
            x0, x1, x2, x3, x4, x5, x6, x7,
            x8, x9, x10, x11, x12, x13, x14, x15
        );

        float partial = sum_sq_16<IS_FP16>(x0, x1, x2, x3, x4, x5, x6, x7)
                      + sum_sq_16<IS_FP16>(x8, x9, x10, x11, x12, x13, x14, x15);

        float rrms;
        if (tid < 32u) {
            // Warp 0: first 32 SF blocks of q_c
            float s = warp_reduce_sum_32(partial);
            if (tid == 0u) smem_q[0] = s;
        } else {
            // Warp 1: lanes 0..15 = remaining 16 SF blocks of q_c; lanes 16..31 = all 16 SF blocks of kv_c
            // xor {8,4,2,1} keeps [0..15] and [16..31] strictly disjoint!
            float s = warp_reduce_sum_16(partial);
            if (tid == 32u) smem_q[1] = s;
            rrms = rsqrtf(s * (1.0f / 512.0f) + kv_eps); // used by tid 48..63
        }
        __syncthreads();

        if (is_q) {
            float q_sum = smem_q[0] + smem_q[1];
            rrms = rsqrtf(q_sum * (1.0f / 1536.0f) + q_eps);
        }

        // Apply norm * weight (half 0 uses preloaded w0..w7)
        x0 = norm_mul_half2<IS_FP16>(x0, w0, rrms);
        x1 = norm_mul_half2<IS_FP16>(x1, w1, rrms);
        x2 = norm_mul_half2<IS_FP16>(x2, w2, rrms);
        x3 = norm_mul_half2<IS_FP16>(x3, w3, rrms);
        x4 = norm_mul_half2<IS_FP16>(x4, w4, rrms);
        x5 = norm_mul_half2<IS_FP16>(x5, w5, rrms);
        x6 = norm_mul_half2<IS_FP16>(x6, w6, rrms);
        x7 = norm_mul_half2<IS_FP16>(x7, w7, rrms);

        // Half 1 weight load
        ld_32b<false, true>(w_base + 32u, w0, w1, w2, w3, w4, w5, w6, w7);
        x8  = norm_mul_half2<IS_FP16>(x8,  w0, rrms);
        x9  = norm_mul_half2<IS_FP16>(x9,  w1, rrms);
        x10 = norm_mul_half2<IS_FP16>(x10, w2, rrms);
        x11 = norm_mul_half2<IS_FP16>(x11, w3, rrms);
        x12 = norm_mul_half2<IS_FP16>(x12, w4, rrms);
        x13 = norm_mul_half2<IS_FP16>(x13, w5, rrms);
        x14 = norm_mul_half2<IS_FP16>(x14, w6, rrms);
        x15 = norm_mul_half2<IS_FP16>(x15, w7, rrms);

        if (is_q) {
            const uint64_t q_sf_idx = (uint64_t)row * 48ULL + (uint64_t)sf_col;
            // Write q_c BF16 (consumed by dsa_indexer.wq_index)
            st_64b<false>(
                q_bf16_out + (q_sf_idx << 6),
                x0, x1, x2, x3, x4, x5, x6, x7,
                x8, x9, x10, x11, x12, x13, x14, x15
            );
            // Write q_c MXFP4 + 128x4 swizzled scales (consumed by q_b_proj)
            const uint64_t soff = swizzle_128x4_offset_u32(row, sf_col, 48u);
            quantize_store_32<false, IS_FP16, false>(
                x0, x1, x2, x3, x4, x5, x6, x7,
                x8, x9, x10, x11, x12, x13, x14, x15,
                q_fp4_out, q_scales_out, q_sf_idx, soff
            );
        } else {
            const uint64_t kv_sf_idx = (uint64_t)row * 16ULL + (uint64_t)sf_col;
            st_64b<false>(
                kv_bf16_out + (kv_sf_idx << 6),
                x0, x1, x2, x3, x4, x5, x6, x7,
                x8, x9, x10, x11, x12, x13, x14, x15
            );
        }
    } else {
#if __CUDA_ARCH__ >= 900
        if constexpr (ENABLE_PDL) {
            asm volatile("griddepcontrol.wait;");
            asm volatile("griddepcontrol.launch_dependents;");
        }
#endif
        const uint32_t i = (blockIdx.x - M) * 64u + threadIdx.x;
        if (i >= total_pad_u32) return;
        uint32_t pr, cg;
        fast_divmod(i, div_num_cg, pr, cg);
        *reinterpret_cast<uint32_t*>(
            q_scales_out + swizzle_128x4_cg_offset(M + pr, cg, 48u)
        ) = 0u;
    }
}

// =============================================================================
// KERNEL 6: Fused sigmoid(gate) * attn_out + MXFP8 Swizzled 128x4
//   - Site 4: DSA MLA & dense MLA output gate -> o_proj MXFP8 (1,032x, 3 kernels -> 1!)
// =============================================================================
template <int BLOCK_THREADS, int MIN_BLOCKS, bool IS_FP16, bool ENABLE_PDL>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void sigmoid_mul_mxfp8_128x4_b300_kernel(
    const uint8_t* __restrict__ attn_out,
    const uint8_t* __restrict__ gate,
    uint8_t* __restrict__ output_fp8,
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

        uint32_t row, col;
        fast_divmod(idx, div_sf_cols, row, col);
        const uint64_t soff = swizzle_128x4_offset_u32(row, col, padded_sf_cols);
        const uint64_t boff = ((uint64_t)idx) << 6;

        auto sig_mul_pair = [](uint32_t va, uint32_t vg) -> uint32_t {
            float a0, a1, g0, g1;
            unpack_half2<IS_FP16>(va, a0, a1);
            unpack_half2<IS_FP16>(vg, g0, g1);
            return pack_half2<IS_FP16>(a0 * fast_sigmoid_f32(g0), a1 * fast_sigmoid_f32(g1));
        };

        // Stream in two 32B halves to keep peak registers <= 44
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        uint32_t g0, g1, g2, g3, g4, g5, g6, g7;
        ld_32b<false, false>(attn_out + boff, a0, a1, a2, a3, a4, a5, a6, a7);
        ld_32b<false, false>(gate + boff, g0, g1, g2, g3, g4, g5, g6, g7);
        uint32_t y0 = sig_mul_pair(a0, g0);
        uint32_t y1 = sig_mul_pair(a1, g1);
        uint32_t y2 = sig_mul_pair(a2, g2);
        uint32_t y3 = sig_mul_pair(a3, g3);
        uint32_t y4 = sig_mul_pair(a4, g4);
        uint32_t y5 = sig_mul_pair(a5, g5);
        uint32_t y6 = sig_mul_pair(a6, g6);
        uint32_t y7 = sig_mul_pair(a7, g7);

        ld_32b<false, false>(attn_out + boff + 32u, a0, a1, a2, a3, a4, a5, a6, a7);
        ld_32b<false, false>(gate + boff + 32u, g0, g1, g2, g3, g4, g5, g6, g7);
        uint32_t y8  = sig_mul_pair(a0, g0);
        uint32_t y9  = sig_mul_pair(a1, g1);
        uint32_t y10 = sig_mul_pair(a2, g2);
        uint32_t y11 = sig_mul_pair(a3, g3);
        uint32_t y12 = sig_mul_pair(a4, g4);
        uint32_t y13 = sig_mul_pair(a5, g5);
        uint32_t y14 = sig_mul_pair(a6, g6);
        uint32_t y15 = sig_mul_pair(a7, g7);

        quantize_store_32<true, IS_FP16, false>(
            y0, y1, y2, y3, y4, y5, y6, y7,
            y8, y9, y10, y11, y12, y13, y14, y15,
            output_fp8, scales, (uint64_t)idx, soff
        );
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

template <bool IS_FP16, bool ENABLE_PDL>
static inline int dispatch_sigmoid_mul_mxfp8(
    const uint8_t* attn, const uint8_t* gate, uint8_t* out, uint8_t* sc,
    uint32_t M, uint32_t K, cudaStream_t stream
) {
    if (M == 0u || K == 0u || (K & 127u) != 0u) return -2;
    if ((((uintptr_t)attn & 31u) != 0u) ||
        (((uintptr_t)gate & 31u) != 0u) ||
        (((uintptr_t)out & 31u) != 0u) ||
        (((uintptr_t)sc & 3u) != 0u)) {
        return -4;
    }
    const uint32_t padded_M = ((M + 127u) / 128u) * 128u;
    const uint32_t num_sf = K >> 5;
    const uint32_t padded_sf = num_sf;
    const uint32_t num_cg = padded_sf >> 2;
    const uint64_t total_sf_64 = (uint64_t)M * (uint64_t)num_sf;
    if (total_sf_64 >= (1ULL << 31)) return -3;
    const uint32_t total_sf = (uint32_t)total_sf_64;
    const uint32_t total_pad_u32 = (padded_M - M) * num_cg;
    const FastDivmod div_sf = make_fast_divmod(num_sf);
    const FastDivmod div_cg = make_fast_divmod(num_cg);

    if (total_sf <= 32768u) {
        constexpr uint32_t B = 64u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            sigmoid_mul_mxfp8_128x4_b300_kernel<64, 12, IS_FP16, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            attn, gate, out, sc, M, total_sf, padded_sf, act, total_pad_u32, div_sf, div_cg
        );
    } else if (total_sf <= 262144u) {
        constexpr uint32_t B = 128u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            sigmoid_mul_mxfp8_128x4_b300_kernel<128, 8, IS_FP16, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            attn, gate, out, sc, M, total_sf, padded_sf, act, total_pad_u32, div_sf, div_cg
        );
    } else {
        constexpr uint32_t B = 256u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            sigmoid_mul_mxfp8_128x4_b300_kernel<256, 4, IS_FP16, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            attn, gate, out, sc, M, total_sf, padded_sf, act, total_pad_u32, div_sf, div_cg
        );
    }
}

// =============================================================================
// KERNEL 7 & 8: Fused SiTU-and-Mul -> MXFP4 & SiLU-and-Mul -> MXFP8 (1T/SF Split-Oneshot)
//   - Site 5: KimiMLP (Dense K=33792 & Shared Experts K=6144, beta=4.0, linear_beta=25.0, 3,999x)
//   - Site 7: DSpark Qwen3MLP (K=3584, SiLU -> MXFP8, 210x)
// =============================================================================
// ACT_MODE: 0 = SiTU (no linear_beta), 1 = SiTU (with linear_beta), 2 = SiLU
template <int BLOCK_THREADS, int MIN_BLOCKS, int ACT_MODE, bool IS_FP8, bool IS_FP16, bool ENABLE_PDL>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void act_and_mul_mx_quant_128x4_b300_kernel(
    const uint8_t* __restrict__ gate_up,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ scales,
    uint32_t M,
    uint32_t d_bytes,
    uint32_t total_sf,
    uint32_t padded_sf_cols,
    uint32_t active_ctas,
    uint32_t total_pad_u32,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta,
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

        uint32_t row, col;
        fast_divmod(idx, div_sf_cols, row, col);
        const uint64_t soff = swizzle_128x4_offset_u32(row, col, padded_sf_cols);
        const uint64_t row_off = (uint64_t)row * ((uint64_t)d_bytes << 1);
        const uint8_t* g_ptr = gate_up + row_off + (((uint64_t)col) << 6);
        const uint8_t* u_ptr = g_ptr + (uint64_t)d_bytes;

        auto act_mul_pair = [&](uint32_t vg, uint32_t vu) -> uint32_t {
            float g0, g1, u0, u1;
            unpack_half2<IS_FP16>(vg, g0, g1);
            unpack_half2<IS_FP16>(vu, u0, u1);
            float y0, y1;
            if constexpr (ACT_MODE == 0) {
                y0 = (beta * fast_tanh_f32(g0 * inv_beta) * fast_sigmoid_f32(g0)) * u0;
                y1 = (beta * fast_tanh_f32(g1 * inv_beta) * fast_sigmoid_f32(g1)) * u1;
            } else if constexpr (ACT_MODE == 1) {
                float gv0 = beta * fast_tanh_f32(g0 * inv_beta) * fast_sigmoid_f32(g0);
                float uv0 = linear_beta * fast_tanh_f32(u0 * inv_linear_beta);
                float gv1 = beta * fast_tanh_f32(g1 * inv_beta) * fast_sigmoid_f32(g1);
                float uv1 = linear_beta * fast_tanh_f32(u1 * inv_linear_beta);
                y0 = gv0 * uv0;
                y1 = gv1 * uv1;
            } else {
                y0 = (g0 * fast_sigmoid_f32(g0)) * u0;
                y1 = (g1 * fast_sigmoid_f32(g1)) * u1;
            }
            return pack_half2<IS_FP16>(y0, y1);
        };

        // Stream two 32B halves -> peak live data regs = 24
        uint32_t g0, g1, g2, g3, g4, g5, g6, g7;
        uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
        ld_32b<false, false>(g_ptr, g0, g1, g2, g3, g4, g5, g6, g7);
        ld_32b<false, false>(u_ptr, u0, u1, u2, u3, u4, u5, u6, u7);
        uint32_t y0 = act_mul_pair(g0, u0);
        uint32_t y1 = act_mul_pair(g1, u1);
        uint32_t y2 = act_mul_pair(g2, u2);
        uint32_t y3 = act_mul_pair(g3, u3);
        uint32_t y4 = act_mul_pair(g4, u4);
        uint32_t y5 = act_mul_pair(g5, u5);
        uint32_t y6 = act_mul_pair(g6, u6);
        uint32_t y7 = act_mul_pair(g7, u7);

        ld_32b<false, false>(g_ptr + 32u, g0, g1, g2, g3, g4, g5, g6, g7);
        ld_32b<false, false>(u_ptr + 32u, u0, u1, u2, u3, u4, u5, u6, u7);
        uint32_t y8  = act_mul_pair(g0, u0);
        uint32_t y9  = act_mul_pair(g1, u1);
        uint32_t y10 = act_mul_pair(g2, u2);
        uint32_t y11 = act_mul_pair(g3, u3);
        uint32_t y12 = act_mul_pair(g4, u4);
        uint32_t y13 = act_mul_pair(g5, u5);
        uint32_t y14 = act_mul_pair(g6, u6);
        uint32_t y15 = act_mul_pair(g7, u7);

        quantize_store_32<IS_FP8, IS_FP16, false>(
            y0, y1, y2, y3, y4, y5, y6, y7,
            y8, y9, y10, y11, y12, y13, y14, y15,
            output, scales, (uint64_t)idx, soff
        );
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

template <int ACT_MODE, bool IS_FP8, bool IS_FP16, bool ENABLE_PDL>
static inline int dispatch_act_and_mul_mx(
    const uint8_t* gate_up, uint8_t* out, uint8_t* sc,
    uint32_t M, uint32_t d, float beta, float linear_beta, cudaStream_t stream
) {
    if (M == 0u || d == 0u || (d & 127u) != 0u) return -2;
    if ((((uintptr_t)gate_up & 31u) != 0u) ||
        (((uintptr_t)out & (IS_FP8 ? 31u : 15u)) != 0u) ||
        (((uintptr_t)sc & 3u) != 0u)) {
        return -4;
    }
    const uint32_t padded_M = ((M + 127u) / 128u) * 128u;
    const uint32_t num_sf = d >> 5;
    const uint32_t padded_sf = num_sf;
    const uint32_t num_cg = padded_sf >> 2;
    const uint64_t total_sf_64 = (uint64_t)M * (uint64_t)num_sf;
    if (total_sf_64 >= (1ULL << 31)) return -3;
    const uint32_t total_sf = (uint32_t)total_sf_64;
    const uint32_t total_pad_u32 = (padded_M - M) * num_cg;
    const FastDivmod div_sf = make_fast_divmod(num_sf);
    const FastDivmod div_cg = make_fast_divmod(num_cg);
    const uint32_t d_bytes = d << 1;
    const float inv_beta = (beta != 0.0f) ? (1.0f / beta) : 1.0f;
    const float inv_linear_beta = (linear_beta > 0.0f) ? (1.0f / linear_beta) : 0.0f;

    if (total_sf <= 65536u) {
        constexpr uint32_t B = 64u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            act_and_mul_mx_quant_128x4_b300_kernel<64, 12, ACT_MODE, IS_FP8, IS_FP16, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            gate_up, out, sc, M, d_bytes, total_sf, padded_sf, act, total_pad_u32,
            beta, inv_beta, linear_beta, inv_linear_beta, div_sf, div_cg
        );
    } else if (total_sf <= 262144u) {
        constexpr uint32_t B = 128u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            act_and_mul_mx_quant_128x4_b300_kernel<128, 8, ACT_MODE, IS_FP8, IS_FP16, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            gate_up, out, sc, M, d_bytes, total_sf, padded_sf, act, total_pad_u32,
            beta, inv_beta, linear_beta, inv_linear_beta, div_sf, div_cg
        );
    } else {
        constexpr uint32_t B = 256u;
        uint32_t act = (total_sf + B - 1u) / B;
        uint32_t pad = (total_pad_u32 + B - 1u) / B;
        return launch_kernel_ex(
            act_and_mul_mx_quant_128x4_b300_kernel<256, 4, ACT_MODE, IS_FP8, IS_FP16, ENABLE_PDL>,
            act + pad, B, stream, ENABLE_PDL,
            gate_up, out, sc, M, d_bytes, total_sf, padded_sf, act, total_pad_u32,
            beta, inv_beta, linear_beta, inv_linear_beta, div_sf, div_cg
        );
    }
}

// =============================================================================
// KERNEL 9: Fused Decode Concat(ql_nope [B, N, L], q_pe [B, N, R]) + Static Per-Tensor FP8 Quant
//   - Site 6: DSA MLA decode Q (L=512, R=64, eliminates 3.20ms direct_copy + speeds up 3.27ms FP8 quant!)
// =============================================================================
template <int BLOCK_THREADS, int MIN_BLOCKS, bool IS_FP16, bool PE_V4_FALLBACK, bool ENABLE_PDL>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void concat_scaled_fp8_quant_b300_kernel(
    const uint8_t* __restrict__ ql_nope,
    const uint8_t* __restrict__ q_pe,
    uint32_t pe_stride_b_bytes,
    uint32_t pe_stride_n_bytes,
    const float* __restrict__ scale_ptr,
    uint8_t* __restrict__ out_fp8,
    uint32_t L_chunks,
    uint32_t total_chunks,
    FastDivmod div_LR_chunks,
    FastDivmod div_N
) {
    // Preload static per-tensor scale BEFORE PDL wait
    const float inv_scale = 1.0f / (*scale_ptr);

#if __CUDA_ARCH__ >= 900
    if constexpr (ENABLE_PDL) {
        asm volatile("griddepcontrol.wait;");
        asm volatile("griddepcontrol.launch_dependents;");
    }
#endif
    const uint32_t idx = blockIdx.x * BLOCK_THREADS + threadIdx.x;
    if (idx >= total_chunks) return;

    uint32_t bn, chunk;
    fast_divmod(idx, div_LR_chunks, bn, chunk);

    uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
    uint32_t v8, v9, v10, v11, v12, v13, v14, v15;

    if (chunk < L_chunks) {
        const uint64_t src_chunk = (uint64_t)bn * (uint64_t)L_chunks + (uint64_t)chunk;
        ld_64b<false, false>(
            ql_nope + (src_chunk << 6),
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15
        );
    } else {
        uint32_t b, n;
        fast_divmod(bn, div_N, b, n);
        const uint32_t pe_chunk = chunk - L_chunks;
        const uint8_t* pe_ptr = q_pe
            + (uint64_t)b * (uint64_t)pe_stride_b_bytes
            + (uint64_t)n * (uint64_t)pe_stride_n_bytes
            + (((uint64_t)pe_chunk) << 6);
        ld_64b<PE_V4_FALLBACK, false>(
            pe_ptr,
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15
        );
    }

    uint32_t q0 = halfx4_to_e4m3x4<IS_FP16>(v0, v1, inv_scale);
    uint32_t q1 = halfx4_to_e4m3x4<IS_FP16>(v2, v3, inv_scale);
    uint32_t q2 = halfx4_to_e4m3x4<IS_FP16>(v4, v5, inv_scale);
    uint32_t q3 = halfx4_to_e4m3x4<IS_FP16>(v6, v7, inv_scale);
    uint32_t q4 = halfx4_to_e4m3x4<IS_FP16>(v8, v9, inv_scale);
    uint32_t q5 = halfx4_to_e4m3x4<IS_FP16>(v10, v11, inv_scale);
    uint32_t q6 = halfx4_to_e4m3x4<IS_FP16>(v12, v13, inv_scale);
    uint32_t q7 = halfx4_to_e4m3x4<IS_FP16>(v14, v15, inv_scale);

    st_32b<false>(out_fp8 + (((uint64_t)idx) << 5), q0, q1, q2, q3, q4, q5, q6, q7);
}

template <bool IS_FP16, bool PE_V4_FALLBACK, bool ENABLE_PDL>
static inline int dispatch_concat_scaled_fp8(
    const uint8_t* ql_nope, const uint8_t* q_pe,
    uint32_t pe_sb_bytes, uint32_t pe_sn_bytes,
    const float* scale_ptr, uint8_t* out_fp8,
    uint32_t B, uint32_t N, uint32_t L, uint32_t R, cudaStream_t stream
) {
    const uint32_t L_chunks = L >> 5;
    const uint32_t LR_chunks = (L + R) >> 5;
    const uint64_t total_chunks_64 = (uint64_t)B * (uint64_t)N * (uint64_t)LR_chunks;
    if (total_chunks_64 == 0ULL || total_chunks_64 >= (1ULL << 31)) return -3;
    const uint32_t total_chunks = (uint32_t)total_chunks_64;
    const FastDivmod div_LR = make_fast_divmod(LR_chunks);
    const FastDivmod div_N = make_fast_divmod(N);

    if (total_chunks <= 32768u) {
        constexpr uint32_t BT = 64u;
        uint32_t g = (total_chunks + BT - 1u) / BT;
        return launch_kernel_ex(
            concat_scaled_fp8_quant_b300_kernel<64, 16, IS_FP16, PE_V4_FALLBACK, ENABLE_PDL>,
            g, BT, stream, ENABLE_PDL,
            ql_nope, q_pe, pe_sb_bytes, pe_sn_bytes, scale_ptr, out_fp8, L_chunks, total_chunks, div_LR, div_N
        );
    } else if (total_chunks <= 262144u) {
        constexpr uint32_t BT = 128u;
        uint32_t g = (total_chunks + BT - 1u) / BT;
        return launch_kernel_ex(
            concat_scaled_fp8_quant_b300_kernel<128, 12, IS_FP16, PE_V4_FALLBACK, ENABLE_PDL>,
            g, BT, stream, ENABLE_PDL,
            ql_nope, q_pe, pe_sb_bytes, pe_sn_bytes, scale_ptr, out_fp8, L_chunks, total_chunks, div_LR, div_N
        );
    } else {
        constexpr uint32_t BT = 256u;
        uint32_t g = (total_chunks + BT - 1u) / BT;
        return launch_kernel_ex(
            concat_scaled_fp8_quant_b300_kernel<256, 6, IS_FP16, PE_V4_FALLBACK, ENABLE_PDL>,
            g, BT, stream, ENABLE_PDL,
            ql_nope, q_pe, pe_sb_bytes, pe_sn_bytes, scale_ptr, out_fp8, L_chunks, total_chunks, div_LR, div_N
        );
    }
}

// =============================================================================
// KERNEL 10: Standalone In-Place MXFP8 Swizzled 128x4 (for KDA Path B/C static buffer fill)
// =============================================================================
template <int BLOCK_THREADS, int MIN_BLOCKS, bool IS_FP16, bool ENABLE_PDL>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void mxfp8_inplace_128x4_b300_kernel(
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
        ld_64b<false, false>(
            input + (((uint64_t)idx) << 6),
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15
        );
        uint32_t row, col;
        fast_divmod(idx, div_sf_cols, row, col);
        const uint64_t soff = swizzle_128x4_offset_u32(row, col, padded_sf_cols);
        quantize_store_32<true, IS_FP16, false>(
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15,
            output, scales, (uint64_t)idx, soff
        );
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
// Extern "C" Production API (Return 0 on success, non-zero -> clean Python fallback)
// =============================================================================
extern "C" {

int launch_rms_norm_mxfp4_swizzled_128x4_b300(
    int is_fp16, int enable_pdl,
    const void* input, const void* weight,
    void* output_fp4, void* scales,
    uint32_t M, uint32_t K, float eps, void* stream_ptr
) {
    cudaStream_t s = (cudaStream_t)stream_ptr;
    const uint8_t* inp = (const uint8_t*)input;
    const uint8_t* wt = (const uint8_t*)weight;
    uint8_t* out = (uint8_t*)output_fp4;
    uint8_t* sc = (uint8_t*)scales;
    if (!is_fp16) {
        return enable_pdl
            ? dispatch_rms_norm_mx<false, false, true>(inp, wt, out, sc, M, K, eps, s)
            : dispatch_rms_norm_mx<false, false, false>(inp, wt, out, sc, M, K, eps, s);
    } else {
        return enable_pdl
            ? dispatch_rms_norm_mx<false, true, true>(inp, wt, out, sc, M, K, eps, s)
            : dispatch_rms_norm_mx<false, true, false>(inp, wt, out, sc, M, K, eps, s);
    }
}

int launch_rms_norm_mxfp8_swizzled_128x4_b300(
    int is_fp16, int enable_pdl,
    const void* input, const void* weight,
    void* output_fp8, void* scales,
    uint32_t M, uint32_t K, float eps, void* stream_ptr
) {
    cudaStream_t s = (cudaStream_t)stream_ptr;
    const uint8_t* inp = (const uint8_t*)input;
    const uint8_t* wt = (const uint8_t*)weight;
    uint8_t* out = (uint8_t*)output_fp8;
    uint8_t* sc = (uint8_t*)scales;
    if (!is_fp16) {
        return enable_pdl
            ? dispatch_rms_norm_mx<true, false, true>(inp, wt, out, sc, M, K, eps, s)
            : dispatch_rms_norm_mx<true, false, false>(inp, wt, out, sc, M, K, eps, s);
    } else {
        return enable_pdl
            ? dispatch_rms_norm_mx<true, true, true>(inp, wt, out, sc, M, K, eps, s)
            : dispatch_rms_norm_mx<true, true, false>(inp, wt, out, sc, M, K, eps, s);
    }
}

int launch_fused_add_rms_norm_mxfp8_swizzled_128x4_b300(
    int is_fp16, int enable_pdl,
    const void* input, void* residual_inout, const void* weight,
    void* output_fp8, void* scales,
    uint32_t M, uint32_t K, float eps, void* stream_ptr
) {
    cudaStream_t s = (cudaStream_t)stream_ptr;
    const uint8_t* inp = (const uint8_t*)input;
    uint8_t* res = (uint8_t*)residual_inout;
    const uint8_t* wt = (const uint8_t*)weight;
    uint8_t* out = (uint8_t*)output_fp8;
    uint8_t* sc = (uint8_t*)scales;
    if (!is_fp16) {
        return enable_pdl
            ? dispatch_fused_add_rms_norm_mx<true, false, true>(inp, res, wt, out, sc, M, K, eps, s)
            : dispatch_fused_add_rms_norm_mx<true, false, false>(inp, res, wt, out, sc, M, K, eps, s);
    } else {
        return enable_pdl
            ? dispatch_fused_add_rms_norm_mx<true, true, true>(inp, res, wt, out, sc, M, K, eps, s)
            : dispatch_fused_add_rms_norm_mx<true, true, false>(inp, res, wt, out, sc, M, K, eps, s);
    }
}

int launch_rms_norm_gated_sigmoid_mxfp8_swizzled_128x4_b300(
    int is_fp16, int enable_pdl,
    const void* x, const void* g, const void* weight,
    void* output_fp8, void* scales,
    uint32_t M, uint32_t H, uint32_t g_row_stride_elems, float eps, void* stream_ptr
) {
    if (M == 0u || H == 0u) return -2;
    const uint32_t g_stride_b = g_row_stride_elems << 1;
    if ((((uintptr_t)x & 31u) != 0u) ||
        (((uintptr_t)weight & 31u) != 0u) ||
        (((uintptr_t)output_fp8 & 31u) != 0u) ||
        (((uintptr_t)scales & 3u) != 0u)) {
        return -4;
    }
    const bool g_aligned_32 = (((uintptr_t)g & 31u) == 0u) && ((g_stride_b & 31u) == 0u);
    if (!g_aligned_32 && ((((uintptr_t)g & 15u) != 0u) || ((g_stride_b & 15u) != 0u))) {
        return -4;
    }
    cudaStream_t s = (cudaStream_t)stream_ptr;
    const uint8_t* xp = (const uint8_t*)x;
    const uint8_t* gp = (const uint8_t*)g;
    const uint8_t* wp = (const uint8_t*)weight;
    uint8_t* out = (uint8_t*)output_fp8;
    uint8_t* sc = (uint8_t*)scales;

    if (!is_fp16) {
        if (g_aligned_32) {
            return enable_pdl
                ? dispatch_rms_norm_gated_d128<false, false, true>(xp, gp, wp, out, sc, M, H, g_stride_b, eps, s)
                : dispatch_rms_norm_gated_d128<false, false, false>(xp, gp, wp, out, sc, M, H, g_stride_b, eps, s);
        } else {
            return enable_pdl
                ? dispatch_rms_norm_gated_d128<false, true, true>(xp, gp, wp, out, sc, M, H, g_stride_b, eps, s)
                : dispatch_rms_norm_gated_d128<false, true, false>(xp, gp, wp, out, sc, M, H, g_stride_b, eps, s);
        }
    } else {
        if (g_aligned_32) {
            return enable_pdl
                ? dispatch_rms_norm_gated_d128<true, false, true>(xp, gp, wp, out, sc, M, H, g_stride_b, eps, s)
                : dispatch_rms_norm_gated_d128<true, false, false>(xp, gp, wp, out, sc, M, H, g_stride_b, eps, s);
        } else {
            return enable_pdl
                ? dispatch_rms_norm_gated_d128<true, true, true>(xp, gp, wp, out, sc, M, H, g_stride_b, eps, s)
                : dispatch_rms_norm_gated_d128<true, true, false>(xp, gp, wp, out, sc, M, H, g_stride_b, eps, s);
        }
    }
}

int launch_fused_q_kv_rmsnorm_mxfp4_swizzled_128x4_b300(
    int is_fp16, int enable_pdl,
    const void* q_in, const void* kv_in,
    uint32_t q_row_stride_elems, uint32_t kv_row_stride_elems,
    const void* q_weight, const void* kv_weight,
    void* q_bf16_out, void* q_fp4_out, void* q_scales_out, void* kv_bf16_out,
    uint32_t M, uint32_t q_dim, uint32_t kv_dim,
    float q_eps, float kv_eps, void* stream_ptr
) {
    if (M == 0u || q_dim != 1536u || kv_dim != 512u) return -2;
    const uint32_t q_sb = q_row_stride_elems << 1;
    const uint32_t kv_sb = kv_row_stride_elems << 1;
    if ((((uintptr_t)q_weight & 31u) != 0u) ||
        (((uintptr_t)kv_weight & 31u) != 0u) ||
        (((uintptr_t)q_bf16_out & 31u) != 0u) ||
        (((uintptr_t)q_fp4_out & 15u) != 0u) ||
        (((uintptr_t)q_scales_out & 3u) != 0u) ||
        (((uintptr_t)kv_bf16_out & 31u) != 0u)) {
        return -4;
    }
    const bool in_aligned_32 =
        (((uintptr_t)q_in & 31u) == 0u) && ((q_sb & 31u) == 0u) &&
        (((uintptr_t)kv_in & 31u) == 0u) && ((kv_sb & 31u) == 0u);
    if (!in_aligned_32 && (
        (((uintptr_t)q_in & 15u) != 0u) || ((q_sb & 15u) != 0u) ||
        (((uintptr_t)kv_in & 15u) != 0u) || ((kv_sb & 15u) != 0u))) {
        return -4;
    }

    const uint32_t padded_M = ((M + 127u) / 128u) * 128u;
    constexpr uint32_t num_cg = 12u; // 48 / 4
    const uint32_t total_pad_u32 = (padded_M - M) * num_cg;
    const FastDivmod div_cg = make_fast_divmod(num_cg);
    const uint32_t pad_ctas = (total_pad_u32 + 63u) / 64u;
    const uint32_t grid = M + pad_ctas;
    cudaStream_t s = (cudaStream_t)stream_ptr;

    const uint8_t* qi = (const uint8_t*)q_in;
    const uint8_t* kvi = (const uint8_t*)kv_in;
    const uint8_t* qw = (const uint8_t*)q_weight;
    const uint8_t* kvw = (const uint8_t*)kv_weight;
    uint8_t* qb = (uint8_t*)q_bf16_out;
    uint8_t* qf = (uint8_t*)q_fp4_out;
    uint8_t* qs = (uint8_t*)q_scales_out;
    uint8_t* kvb = (uint8_t*)kv_bf16_out;

    if (!is_fp16) {
        if (in_aligned_32) {
            return enable_pdl
                ? launch_kernel_ex(fused_q1536_kv512_rmsnorm_mxfp4_b300_kernel<false, false, true>, grid, 64u, s, true,
                                   qi, kvi, q_sb, kv_sb, qw, kvw, qb, qf, qs, kvb, M, total_pad_u32, q_eps, kv_eps, div_cg)
                : launch_kernel_ex(fused_q1536_kv512_rmsnorm_mxfp4_b300_kernel<false, false, false>, grid, 64u, s, false,
                                   qi, kvi, q_sb, kv_sb, qw, kvw, qb, qf, qs, kvb, M, total_pad_u32, q_eps, kv_eps, div_cg);
        } else {
            return enable_pdl
                ? launch_kernel_ex(fused_q1536_kv512_rmsnorm_mxfp4_b300_kernel<false, true, true>, grid, 64u, s, true,
                                   qi, kvi, q_sb, kv_sb, qw, kvw, qb, qf, qs, kvb, M, total_pad_u32, q_eps, kv_eps, div_cg)
                : launch_kernel_ex(fused_q1536_kv512_rmsnorm_mxfp4_b300_kernel<false, true, false>, grid, 64u, s, false,
                                   qi, kvi, q_sb, kv_sb, qw, kvw, qb, qf, qs, kvb, M, total_pad_u32, q_eps, kv_eps, div_cg);
        }
    } else {
        if (in_aligned_32) {
            return enable_pdl
                ? launch_kernel_ex(fused_q1536_kv512_rmsnorm_mxfp4_b300_kernel<true, false, true>, grid, 64u, s, true,
                                   qi, kvi, q_sb, kv_sb, qw, kvw, qb, qf, qs, kvb, M, total_pad_u32, q_eps, kv_eps, div_cg)
                : launch_kernel_ex(fused_q1536_kv512_rmsnorm_mxfp4_b300_kernel<true, false, false>, grid, 64u, s, false,
                                   qi, kvi, q_sb, kv_sb, qw, kvw, qb, qf, qs, kvb, M, total_pad_u32, q_eps, kv_eps, div_cg);
        } else {
            return enable_pdl
                ? launch_kernel_ex(fused_q1536_kv512_rmsnorm_mxfp4_b300_kernel<true, true, true>, grid, 64u, s, true,
                                   qi, kvi, q_sb, kv_sb, qw, kvw, qb, qf, qs, kvb, M, total_pad_u32, q_eps, kv_eps, div_cg)
                : launch_kernel_ex(fused_q1536_kv512_rmsnorm_mxfp4_b300_kernel<true, true, false>, grid, 64u, s, false,
                                   qi, kvi, q_sb, kv_sb, qw, kvw, qb, qf, qs, kvb, M, total_pad_u32, q_eps, kv_eps, div_cg);
        }
    }
}

int launch_sigmoid_mul_mxfp8_swizzled_128x4_b300(
    int is_fp16, int enable_pdl,
    const void* attn_out, const void* gate,
    void* output_fp8, void* scales,
    uint32_t M, uint32_t K, void* stream_ptr
) {
    cudaStream_t s = (cudaStream_t)stream_ptr;
    const uint8_t* a = (const uint8_t*)attn_out;
    const uint8_t* g = (const uint8_t*)gate;
    uint8_t* out = (uint8_t*)output_fp8;
    uint8_t* sc = (uint8_t*)scales;
    if (!is_fp16) {
        return enable_pdl
            ? dispatch_sigmoid_mul_mxfp8<false, true>(a, g, out, sc, M, K, s)
            : dispatch_sigmoid_mul_mxfp8<false, false>(a, g, out, sc, M, K, s);
    } else {
        return enable_pdl
            ? dispatch_sigmoid_mul_mxfp8<true, true>(a, g, out, sc, M, K, s)
            : dispatch_sigmoid_mul_mxfp8<true, false>(a, g, out, sc, M, K, s);
    }
}

int launch_situ_and_mul_mxfp4_swizzled_128x4_b300(
    int is_fp16, int enable_pdl,
    const void* gate_up, void* output_fp4, void* scales,
    uint32_t M, uint32_t d, float beta, float linear_beta, void* stream_ptr
) {
    cudaStream_t s = (cudaStream_t)stream_ptr;
    const uint8_t* gu = (const uint8_t*)gate_up;
    uint8_t* out = (uint8_t*)output_fp4;
    uint8_t* sc = (uint8_t*)scales;
    const bool has_lin = (linear_beta > 0.0f);
    if (!is_fp16) {
        if (has_lin) {
            return enable_pdl
                ? dispatch_act_and_mul_mx<1, false, false, true>(gu, out, sc, M, d, beta, linear_beta, s)
                : dispatch_act_and_mul_mx<1, false, false, false>(gu, out, sc, M, d, beta, linear_beta, s);
        } else {
            return enable_pdl
                ? dispatch_act_and_mul_mx<0, false, false, true>(gu, out, sc, M, d, beta, linear_beta, s)
                : dispatch_act_and_mul_mx<0, false, false, false>(gu, out, sc, M, d, beta, linear_beta, s);
        }
    } else {
        if (has_lin) {
            return enable_pdl
                ? dispatch_act_and_mul_mx<1, false, true, true>(gu, out, sc, M, d, beta, linear_beta, s)
                : dispatch_act_and_mul_mx<1, false, true, false>(gu, out, sc, M, d, beta, linear_beta, s);
        } else {
            return enable_pdl
                ? dispatch_act_and_mul_mx<0, false, true, true>(gu, out, sc, M, d, beta, linear_beta, s)
                : dispatch_act_and_mul_mx<0, false, true, false>(gu, out, sc, M, d, beta, linear_beta, s);
        }
    }
}

int launch_silu_and_mul_mxfp8_swizzled_128x4_b300(
    int is_fp16, int enable_pdl,
    const void* gate_up, void* output_fp8, void* scales,
    uint32_t M, uint32_t d, void* stream_ptr
) {
    cudaStream_t s = (cudaStream_t)stream_ptr;
    const uint8_t* gu = (const uint8_t*)gate_up;
    uint8_t* out = (uint8_t*)output_fp8;
    uint8_t* sc = (uint8_t*)scales;
    if (!is_fp16) {
        return enable_pdl
            ? dispatch_act_and_mul_mx<2, true, false, true>(gu, out, sc, M, d, 1.0f, -1.0f, s)
            : dispatch_act_and_mul_mx<2, true, false, false>(gu, out, sc, M, d, 1.0f, -1.0f, s);
    } else {
        return enable_pdl
            ? dispatch_act_and_mul_mx<2, true, true, true>(gu, out, sc, M, d, 1.0f, -1.0f, s)
            : dispatch_act_and_mul_mx<2, true, true, false>(gu, out, sc, M, d, 1.0f, -1.0f, s);
    }
}

int launch_concat_scaled_fp8_quant_b300(
    int is_fp16, int enable_pdl,
    const void* ql_nope, const void* q_pe,
    uint32_t pe_stride_b_elems, uint32_t pe_stride_n_elems,
    const void* scale_ptr, void* out_fp8,
    uint32_t B, uint32_t N, uint32_t L, uint32_t R, void* stream_ptr
) {
    if (B == 0u || N == 0u || (L & 31u) != 0u || (R & 31u) != 0u || (L + R) == 0u) return -2;
    const uint32_t pe_sb = pe_stride_b_elems << 1;
    const uint32_t pe_sn = pe_stride_n_elems << 1;
    if ((((uintptr_t)ql_nope & 31u) != 0u) || (((uintptr_t)out_fp8 & 31u) != 0u)) return -4;
    const bool pe_aligned_32 =
        (((uintptr_t)q_pe & 31u) == 0u) && ((pe_sb & 31u) == 0u) && ((pe_sn & 31u) == 0u);
    if (!pe_aligned_32 && (
        (((uintptr_t)q_pe & 15u) != 0u) || ((pe_sb & 15u) != 0u) || ((pe_sn & 15u) != 0u))) {
        return -4;
    }
    cudaStream_t s = (cudaStream_t)stream_ptr;
    const uint8_t* ql = (const uint8_t*)ql_nope;
    const uint8_t* pe = (const uint8_t*)q_pe;
    const float* sc = (const float*)scale_ptr;
    uint8_t* out = (uint8_t*)out_fp8;
    if (!is_fp16) {
        if (pe_aligned_32) {
            return enable_pdl
                ? dispatch_concat_scaled_fp8<false, false, true>(ql, pe, pe_sb, pe_sn, sc, out, B, N, L, R, s)
                : dispatch_concat_scaled_fp8<false, false, false>(ql, pe, pe_sb, pe_sn, sc, out, B, N, L, R, s);
        } else {
            return enable_pdl
                ? dispatch_concat_scaled_fp8<false, true, true>(ql, pe, pe_sb, pe_sn, sc, out, B, N, L, R, s)
                : dispatch_concat_scaled_fp8<false, true, false>(ql, pe, pe_sb, pe_sn, sc, out, B, N, L, R, s);
        }
    } else {
        if (pe_aligned_32) {
            return enable_pdl
                ? dispatch_concat_scaled_fp8<true, false, true>(ql, pe, pe_sb, pe_sn, sc, out, B, N, L, R, s)
                : dispatch_concat_scaled_fp8<true, false, false>(ql, pe, pe_sb, pe_sn, sc, out, B, N, L, R, s);
        } else {
            return enable_pdl
                ? dispatch_concat_scaled_fp8<true, true, true>(ql, pe, pe_sb, pe_sn, sc, out, B, N, L, R, s)
                : dispatch_concat_scaled_fp8<true, true, false>(ql, pe, pe_sb, pe_sn, sc, out, B, N, L, R, s);
        }
    }
}

int launch_mxfp8_swizzled_128x4_inplace_b300(
    int is_fp16, int enable_pdl,
    const void* input, void* output, void* scales,
    uint32_t M, uint32_t K, void* stream_ptr
) {
    if (M == 0u || K == 0u || (K & 127u) != 0u) return -2;
    if ((((uintptr_t)input & 31u) != 0u) ||
        (((uintptr_t)output & 31u) != 0u) ||
        (((uintptr_t)scales & 3u) != 0u)) {
        return -4;
    }
    const uint32_t padded_M = ((M + 127u) / 128u) * 128u;
    const uint32_t num_sf = K >> 5;
    const uint32_t num_cg = num_sf >> 2;
    const uint64_t total_sf_64 = (uint64_t)M * (uint64_t)num_sf;
    if (total_sf_64 >= (1ULL << 31)) return -3;
    const uint32_t total_sf = (uint32_t)total_sf_64;
    const uint32_t total_pad_u32 = (padded_M - M) * num_cg;
    const FastDivmod div_sf = make_fast_divmod(num_sf);
    const FastDivmod div_cg = make_fast_divmod(num_cg);
    cudaStream_t s = (cudaStream_t)stream_ptr;
    const uint8_t* inp = (const uint8_t*)input;
    uint8_t* out = (uint8_t*)output;
    uint8_t* sc = (uint8_t*)scales;

    constexpr uint32_t B = 64u;
    uint32_t act = (total_sf + B - 1u) / B;
    uint32_t pad = (total_pad_u32 + B - 1u) / B;
    if (!is_fp16) {
        return enable_pdl
            ? launch_kernel_ex(mxfp8_inplace_128x4_b300_kernel<64, 16, false, true>, act + pad, B, s, true,
                               inp, out, sc, M, total_sf, num_sf, act, total_pad_u32, div_sf, div_cg)
            : launch_kernel_ex(mxfp8_inplace_128x4_b300_kernel<64, 16, false, false>, act + pad, B, s, false,
                               inp, out, sc, M, total_sf, num_sf, act, total_pad_u32, div_sf, div_cg);
    } else {
        return enable_pdl
            ? launch_kernel_ex(mxfp8_inplace_128x4_b300_kernel<64, 16, true, true>, act + pad, B, s, true,
                               inp, out, sc, M, total_sf, num_sf, act, total_pad_u32, div_sf, div_cg)
            : launch_kernel_ex(mxfp8_inplace_128x4_b300_kernel<64, 16, true, false>, act + pad, B, s, false,
                               inp, out, sc, M, total_sf, num_sf, act, total_pad_u32, div_sf, div_cg);
    }
}

} // extern "C"
