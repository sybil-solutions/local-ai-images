// Stage 3E Track 2 — Native SM103a (B300) High-Occupancy Block AttnRes v5 + Fused 2-Delta Add
// Also includes fused BF16 gated_sigmoid_mul (attn_out * sigmoid(gate)) for MLA layers.
//
// v5 Architecture (designed to beat stock `_C` on BOTH 1-delta AND 2-delta across T=32..256, NB=0..8):
//   1. `algo=1` (`v5_ldg448` — DEFAULT for 32-byte aligned inputs):
//      - 448 threads (14 warps x 32 lanes x 16 BF16 = 7168 exact), `__launch_bounds__(448, 2)`
//        -> <= 64 regs/thread, 0 spills, **2 CTAs/SM** (28 warps/SM = 296 concurrent CTAs across 148 SMs)!
//      - Native Blackwell 256-bit `LDG.E.256` / `STG.E.256` (`ld.global.v4.b64` / `st.global.v4.b64`):
//        ONE single 256-bit memory instruction loads/stores all 16 BF16 elements per thread!
//      - ZERO dynamic SMEM (~1 KB static SMEM only for warp sums) -> leaves full **~228 KB L1 cache/SM**!
//        All 8 saved blocks per token (112 KB) fit completely inside L1 after Pass 1!
//      - Register-resident `NB=1,2` (zero Pass-2 reload!); 2-stage software-pipelined L1/L2 streaming for `NB=3..8`.
//      - Single-token-per-CTA (`grid = num_tokens`): eliminates persistent loop overhead & cross-iter liveness,
//        letting `w_qk[8]` (Pass 1) and `acc[8]` (Pass 2) share the same 16 registers and deferring `out_norm_w`
//        load right behind BARRIER #2!
//      - Fast bit-manipulation BF16->FP32 unpack (`packed << 16`, `packed & 0xFFFF0000u`): 33% fewer ALU ops vs PRMT+SHF!
//      - Full PDL overlap: ALL NB saved blocks loaded & reduced BEFORE `ACQBULK`, immediate `PREEXIT` after `ACQBULK`.
//   2. `algo=2` (`v5_ldg256` — 16-byte aligned fallback & 4-CTA/SM high-occupancy contender):
//      - 256 threads (8 warps = power-of-2 reduction!), `__launch_bounds__(256, 4)` -> <= 64 regs/thread,
//        0 spills, **4 CTAs/SM** (32 warps/SM = 1,024 threads/SM = 592 concurrent CTAs!), 0 dyn SMEM!
//      - 128-bit `LDG.E.128`/`STG.E.128` streaming from L1/L2, zero register spills.
//   3. `algo=3` (`v5_tma448` — fixed single-thread TMA contender for Cold-L2 / high-NB):
//      - Single-thread `if (tid == 0)` TMA producer (eliminates v4's 8-iteration `ELECT` peeling loop!),
//        `<= 64` regs/thread (`__launch_bounds__(448, 2)` -> **2 CTAs/SM** for `NB <= 4`!), 0 spills!
//   - Optional fused `delta + delta2` (`DELTA_MODE == 2`): bit-exact BF16 intermediate rounding
//     `bf16(prefix + bf16(delta + delta2))` eliminating all standalone MoE `BF16_Add` kernels.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace attn_res_b300 {

static constexpr int HIDDEN = 7168;
static constexpr int ROW_BYTES = HIDDEN * 2;  // 14,336 B (128-byte & 32-byte aligned)
static constexpr float INV_HIDDEN = 1.0f / 7168.0f;

struct alignas(32) bf16x16_t {
    uint64_t q0;
    uint64_t q1;
    uint64_t q2;
    uint64_t q3;
};

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t arrive_count) {
    uint32_t addr = smem_u32(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(arrive_count));
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
    uint32_t addr = smem_u32(bar);
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(addr), "r"(tx_bytes) : "memory"
    );
}

__device__ __forceinline__ void tma_bulk_g2s(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
    uint32_t dst_addr = smem_u32(smem_dst);
    uint32_t bar_addr = smem_u32(bar);
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(bar_addr) : "memory"
    );
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t phase) {
    uint32_t addr = smem_u32(bar);
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "WAIT_LOOP:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra WAIT_LOOP;\n\t"
        "}\n\t"
        :: "r"(addr), "r"(phase) : "memory"
    );
}

// Blackwell 256-bit global load/store (LDG.E.256 / STG.E.256) — requires 32-byte alignment
// Note: `volatile` prevents ptxas from CSE-ing Pass-1 and Pass-2 loads across the CTA
// barrier into local-memory spills (Pass 2 reloads straight from the 228 KB L1 cache!).
__device__ __forceinline__ bf16x16_t ld_global_256_nc(const bf16x16_t* ptr) {
    bf16x16_t v;
    asm volatile("ld.global.nc.v4.b64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(v.q0), "=l"(v.q1), "=l"(v.q2), "=l"(v.q3)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ bf16x16_t ld_global_256_volatile(const bf16x16_t* ptr) {
    // volatile + memory barrier prevents hoisting above pdl_wait() (ACQBULK)
    bf16x16_t v;
    asm volatile("ld.global.v4.b64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(v.q0), "=l"(v.q1), "=l"(v.q2), "=l"(v.q3)
                 : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_global_256(bf16x16_t* ptr, bf16x16_t v) {
    asm volatile("st.global.v4.b64 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "l"(v.q0), "l"(v.q1), "l"(v.q2), "l"(v.q3)
                 : "memory");
}

// 128-bit global load/store (for 16-byte aligned paths)
__device__ __forceinline__ uint4 ld_global_128_nc(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_128_volatile(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_global_128(uint4* ptr, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

// Native SM100/SM103a packed FP32x2 operations (emit FFMA2 / FMUL2 / FADD2)
__device__ __forceinline__ float2 fma2_rn(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float2 d;
    asm("fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(*reinterpret_cast<uint64_t*>(&d))
        : "l"(*reinterpret_cast<const uint64_t*>(&a)),
          "l"(*reinterpret_cast<const uint64_t*>(&b)),
          "l"(*reinterpret_cast<const uint64_t*>(&c)));
    return d;
#else
    return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
#endif
}

__device__ __forceinline__ float2 mul2_rn(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float2 d;
    asm("mul.rn.f32x2 %0, %1, %2;"
        : "=l"(*reinterpret_cast<uint64_t*>(&d))
        : "l"(*reinterpret_cast<const uint64_t*>(&a)),
          "l"(*reinterpret_cast<const uint64_t*>(&b)));
    return d;
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ float2 add2_rn(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float2 d;
    asm("add.rn.f32x2 %0, %1, %2;"
        : "=l"(*reinterpret_cast<uint64_t*>(&d))
        : "l"(*reinterpret_cast<const uint64_t*>(&a)),
          "l"(*reinterpret_cast<const uint64_t*>(&b)));
    return d;
#else
    return make_float2(a.x + b.x, a.y + b.y);
#endif
}

// Fast BF16x2 -> FP32x2 unpack: 2 instructions (SHF.L + LOP3) instead of 3 (PRMT + 2x SHF.L)
__device__ __forceinline__ float2 bf16x2_to_f2(uint32_t packed) {
    float2 out;
    out.x = __uint_as_float(packed << 16);
    out.y = __uint_as_float(packed & 0xFFFF0000u);
    return out;
}

__device__ __forceinline__ uint32_t f2_to_bf16x2(float2 f) {
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ uint32_t bf16x2_add_rn(uint32_t a, uint32_t b) {
    return f2_to_bf16x2(add2_rn(bf16x2_to_f2(a), bf16x2_to_f2(b)));
}

__device__ __forceinline__ uint64_t bf16x4_add_rn(uint64_t a, uint64_t b) {
    uint32_t lo = bf16x2_add_rn(static_cast<uint32_t>(a), static_cast<uint32_t>(b));
    uint32_t hi = bf16x2_add_rn(static_cast<uint32_t>(a >> 32), static_cast<uint32_t>(b >> 32));
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ bf16x16_t bf16x16_add_rn(bf16x16_t a, bf16x16_t b) {
    bf16x16_t c;
    c.q0 = bf16x4_add_rn(a.q0, b.q0);
    c.q1 = bf16x4_add_rn(a.q1, b.q1);
    c.q2 = bf16x4_add_rn(a.q2, b.q2);
    c.q3 = bf16x4_add_rn(a.q3, b.q3);
    return c;
}

__device__ __forceinline__ uint4 bf16_add_u4(uint4 a, uint4 b) {
    uint4 c;
    c.x = bf16x2_add_rn(a.x, b.x);
    c.y = bf16x2_add_rn(a.y, b.y);
    c.z = bf16x2_add_rn(a.z, b.z);
    c.w = bf16x2_add_rn(a.w, b.w);
    return c;
}

__device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Lean 1-pair-at-a-time ss + dot on bf16x16_t (keeps unpack temps to 2 regs!)
__device__ __forceinline__ void ss_dot_bf16x16(
    bf16x16_t u, const float2 w[8], float& ss_out, float& dot_out
) {
    float2 v;
    v = bf16x2_to_f2(static_cast<uint32_t>(u.q0));       float2 ss0 = mul2_rn(v, v); float2 dt0 = mul2_rn(v, w[0]);
    v = bf16x2_to_f2(static_cast<uint32_t>(u.q0 >> 32)); float2 ss1 = mul2_rn(v, v); float2 dt1 = mul2_rn(v, w[1]);
    v = bf16x2_to_f2(static_cast<uint32_t>(u.q1));       ss0 = fma2_rn(v, v, ss0);   dt0 = fma2_rn(v, w[2], dt0);
    v = bf16x2_to_f2(static_cast<uint32_t>(u.q1 >> 32)); ss1 = fma2_rn(v, v, ss1);   dt1 = fma2_rn(v, w[3], dt1);
    v = bf16x2_to_f2(static_cast<uint32_t>(u.q2));       ss0 = fma2_rn(v, v, ss0);   dt0 = fma2_rn(v, w[4], dt0);
    v = bf16x2_to_f2(static_cast<uint32_t>(u.q2 >> 32)); ss1 = fma2_rn(v, v, ss1);   dt1 = fma2_rn(v, w[5], dt1);
    v = bf16x2_to_f2(static_cast<uint32_t>(u.q3));       ss0 = fma2_rn(v, v, ss0);   dt0 = fma2_rn(v, w[6], dt0);
    v = bf16x2_to_f2(static_cast<uint32_t>(u.q3 >> 32)); ss1 = fma2_rn(v, v, ss1);   dt1 = fma2_rn(v, w[7], dt1);
    float2 ss = add2_rn(ss0, ss1);
    float2 dt = add2_rn(dt0, dt1);
    ss_out = ss.x + ss.y;
    dot_out = dt.x + dt.y;
}

__device__ __forceinline__ void init_acc_bf16x16(bf16x16_t u, float2 sc2, float2 acc[8]) {
    acc[0] = mul2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q0)));
    acc[1] = mul2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q0 >> 32)));
    acc[2] = mul2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q1)));
    acc[3] = mul2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q1 >> 32)));
    acc[4] = mul2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q2)));
    acc[5] = mul2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q2 >> 32)));
    acc[6] = mul2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q3)));
    acc[7] = mul2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q3 >> 32)));
}

__device__ __forceinline__ void accum_bf16x16(bf16x16_t u, float2 sc2, float2 acc[8]) {
    acc[0] = fma2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q0)),       acc[0]);
    acc[1] = fma2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q0 >> 32)), acc[1]);
    acc[2] = fma2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q1)),       acc[2]);
    acc[3] = fma2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q1 >> 32)), acc[3]);
    acc[4] = fma2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q2)),       acc[4]);
    acc[5] = fma2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q2 >> 32)), acc[5]);
    acc[6] = fma2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q3)),       acc[6]);
    acc[7] = fma2_rn(sc2, bf16x2_to_f2(static_cast<uint32_t>(u.q3 >> 32)), acc[7]);
}

__device__ __forceinline__ bf16x16_t pack_acc_scaled(const float2 acc[8], float2 sc2) {
    bf16x16_t o;
    uint32_t a0 = f2_to_bf16x2(mul2_rn(acc[0], sc2));
    uint32_t a1 = f2_to_bf16x2(mul2_rn(acc[1], sc2));
    uint32_t a2 = f2_to_bf16x2(mul2_rn(acc[2], sc2));
    uint32_t a3 = f2_to_bf16x2(mul2_rn(acc[3], sc2));
    uint32_t a4 = f2_to_bf16x2(mul2_rn(acc[4], sc2));
    uint32_t a5 = f2_to_bf16x2(mul2_rn(acc[5], sc2));
    uint32_t a6 = f2_to_bf16x2(mul2_rn(acc[6], sc2));
    uint32_t a7 = f2_to_bf16x2(mul2_rn(acc[7], sc2));
    o.q0 = static_cast<uint64_t>(a0) | (static_cast<uint64_t>(a1) << 32);
    o.q1 = static_cast<uint64_t>(a2) | (static_cast<uint64_t>(a3) << 32);
    o.q2 = static_cast<uint64_t>(a4) | (static_cast<uint64_t>(a5) << 32);
    o.q3 = static_cast<uint64_t>(a6) | (static_cast<uint64_t>(a7) << 32);
    return o;
}

__device__ __forceinline__ bf16x16_t pack_acc_normed(const float2 acc[8], float2 sc2, bf16x16_t g) {
    bf16x16_t o;
    uint32_t a0 = f2_to_bf16x2(mul2_rn(mul2_rn(acc[0], sc2), bf16x2_to_f2(static_cast<uint32_t>(g.q0))));
    uint32_t a1 = f2_to_bf16x2(mul2_rn(mul2_rn(acc[1], sc2), bf16x2_to_f2(static_cast<uint32_t>(g.q0 >> 32))));
    uint32_t a2 = f2_to_bf16x2(mul2_rn(mul2_rn(acc[2], sc2), bf16x2_to_f2(static_cast<uint32_t>(g.q1))));
    uint32_t a3 = f2_to_bf16x2(mul2_rn(mul2_rn(acc[3], sc2), bf16x2_to_f2(static_cast<uint32_t>(g.q1 >> 32))));
    uint32_t a4 = f2_to_bf16x2(mul2_rn(mul2_rn(acc[4], sc2), bf16x2_to_f2(static_cast<uint32_t>(g.q2))));
    uint32_t a5 = f2_to_bf16x2(mul2_rn(mul2_rn(acc[5], sc2), bf16x2_to_f2(static_cast<uint32_t>(g.q2 >> 32))));
    uint32_t a6 = f2_to_bf16x2(mul2_rn(mul2_rn(acc[6], sc2), bf16x2_to_f2(static_cast<uint32_t>(g.q3))));
    uint32_t a7 = f2_to_bf16x2(mul2_rn(mul2_rn(acc[7], sc2), bf16x2_to_f2(static_cast<uint32_t>(g.q3 >> 32))));
    o.q0 = static_cast<uint64_t>(a0) | (static_cast<uint64_t>(a1) << 32);
    o.q1 = static_cast<uint64_t>(a2) | (static_cast<uint64_t>(a3) << 32);
    o.q2 = static_cast<uint64_t>(a4) | (static_cast<uint64_t>(a5) << 32);
    o.q3 = static_cast<uint64_t>(a6) | (static_cast<uint64_t>(a7) << 32);
    return o;
}

__device__ __forceinline__ float acc8_ss(const float2 acc[8]) {
    float2 s0 = mul2_rn(acc[0], acc[0]);
    float2 s1 = mul2_rn(acc[1], acc[1]);
    s0 = fma2_rn(acc[2], acc[2], s0); s1 = fma2_rn(acc[3], acc[3], s1);
    s0 = fma2_rn(acc[4], acc[4], s0); s1 = fma2_rn(acc[5], acc[5], s1);
    s0 = fma2_rn(acc[6], acc[6], s0); s1 = fma2_rn(acc[7], acc[7], s1);
    float2 st = add2_rn(s0, s1);
    return st.x + st.y;
}

// =========================================================================
// ALGO 1: `attn_res_v5_ldg448_kernel` — 448 threads, <= 64 regs, 2 CTAs/SM,
//         0 dyn SMEM (full ~228 KB L1/SM), 256-bit LDG.E.256 / STG.E.256!
// =========================================================================
template <int NB, int DELTA_MODE, bool WRITE_BLOCK, bool APPLY_OUT_NORM>
__global__ __launch_bounds__(448, 2)
void attn_res_v5_ldg448_kernel(
    __nv_bfloat16* prefix,                         // [T, 7168] (after ACQBULK)
    const __nv_bfloat16* delta,                    // [T, 7168] or nullptr
    const __nv_bfloat16* delta2,                   // [T, 7168] or nullptr
    __nv_bfloat16* __restrict__ blocks,            // [T, max_blocks, 7168]
    const __nv_bfloat16* __restrict__ norm_w,      // [7168]
    const __nv_bfloat16* __restrict__ qk_w,        // [7168]
    const __nv_bfloat16* __restrict__ out_norm_w,  // [7168] or nullptr
    __nv_bfloat16* __restrict__ output,            // [T, 7168]
    int num_tokens,
    int64_t stride_block_m,
    int64_t stride_block_r,
    int block_write_idx,
    float eps,
    float out_eps
) {
    static constexpr int N_SRC = NB + 1;
    static constexpr int NUM_WARPS = 14;
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    if (token >= num_tokens) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_red[2 * N_SRC][16];

    // =========================================================================
    // PRE-PDL-WAIT PHASE:
    //   Load norm_w, qk_w & ALL NB saved blocks via 256-bit LDG.E.256 and
    //   compute their (ss, dot) warp partials BEFORE pdl_wait()!
    // =========================================================================
    float2 w_qk[8];
    const int64_t stride_r_v256 = stride_block_r >> 4;  // BF16 elems -> 16-BF16 (32B) units

    if constexpr (NB > 0) {
        const bf16x16_t nw = ld_global_256_nc(reinterpret_cast<const bf16x16_t*>(norm_w) + tid);
        const bf16x16_t qw = ld_global_256_nc(reinterpret_cast<const bf16x16_t*>(qk_w) + tid);
        w_qk[0] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q0)),       bf16x2_to_f2(static_cast<uint32_t>(qw.q0)));
        w_qk[1] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q0 >> 32)), bf16x2_to_f2(static_cast<uint32_t>(qw.q0 >> 32)));
        w_qk[2] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q1)),       bf16x2_to_f2(static_cast<uint32_t>(qw.q1)));
        w_qk[3] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q1 >> 32)), bf16x2_to_f2(static_cast<uint32_t>(qw.q1 >> 32)));
        w_qk[4] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q2)),       bf16x2_to_f2(static_cast<uint32_t>(qw.q2)));
        w_qk[5] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q2 >> 32)), bf16x2_to_f2(static_cast<uint32_t>(qw.q2 >> 32)));
        w_qk[6] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q3)),       bf16x2_to_f2(static_cast<uint32_t>(qw.q3)));
        w_qk[7] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q3 >> 32)), bf16x2_to_f2(static_cast<uint32_t>(qw.q3 >> 32)));

        // Single incrementing pointer + opaque loop bound prevents cicc from
        // unrolling NB=1,2 and merging Pass-1/Pass-2 live ranges (0 spills, <= 64 regs!).
        const bf16x16_t* bp = reinterpret_cast<const bf16x16_t*>(blocks + token * stride_block_m) + tid;
        int nb_lim = NB;
        asm volatile("" : "+r"(nb_lim));
        #pragma unroll 1
        for (int s = 0; s < nb_lim; ++s) {
            bf16x16_t sb = ld_global_256_nc(bp);
            bp += stride_r_v256;
            float l_ss, l_dot;
            ss_dot_bf16x16(sb, w_qk, l_ss, l_dot);
            float ws = warp_sum_32(l_ss);
            float wd = warp_sum_32(l_dot);
            if (lane == 0) {
                smem_red[s][warp] = ws;
                smem_red[N_SRC + s][warp] = wd;
            }
        }
    }

    // =========================================================================
    // PDL WAIT + IMMEDIATE PREEXIT (matches stock _C PDL contract!)
    // =========================================================================
    pdl_wait();
    pdl_launch_dependents();

    const int64_t row_off_v256 = token * (HIDDEN >> 4) + tid;
    bf16x16_t p;
    {
        bf16x16_t* prefix_ptr = reinterpret_cast<bf16x16_t*>(prefix) + row_off_v256;
        if constexpr (DELTA_MODE == 0) {
            p = ld_global_256_volatile(prefix_ptr);
        } else if constexpr (DELTA_MODE == 1) {
            bf16x16_t d = ld_global_256_volatile(reinterpret_cast<const bf16x16_t*>(delta) + row_off_v256);
            p = ld_global_256_volatile(prefix_ptr);
            p = bf16x16_add_rn(p, d);
            st_global_256(prefix_ptr, p);
        } else if constexpr (DELTA_MODE == 2) {
            // Compute d1 + d2 BEFORE loading prefix -> frees 8 regs (keeps <= 64 regs, 0 spills!)
            bf16x16_t d1 = ld_global_256_volatile(reinterpret_cast<const bf16x16_t*>(delta) + row_off_v256);
            bf16x16_t d2 = ld_global_256_volatile(reinterpret_cast<const bf16x16_t*>(delta2) + row_off_v256);
            bf16x16_t d = bf16x16_add_rn(d1, d2);
            p = ld_global_256_volatile(prefix_ptr);
            p = bf16x16_add_rn(p, d);
            st_global_256(prefix_ptr, p);
        }
    }

    if constexpr (WRITE_BLOCK) {
        bf16x16_t* blk_dst = reinterpret_cast<bf16x16_t*>(
            blocks + token * stride_block_m + static_cast<int64_t>(block_write_idx) * stride_block_r
        ) + tid;
        st_global_256(blk_dst, p);
    }

    if constexpr (NB == 0) {
        bf16x16_t* out_ptr = reinterpret_cast<bf16x16_t*>(output) + row_off_v256;
        if constexpr (!APPLY_OUT_NORM) {
            st_global_256(out_ptr, p);
        } else {
            float2 pf[8];
            pf[0] = bf16x2_to_f2(static_cast<uint32_t>(p.q0));
            pf[1] = bf16x2_to_f2(static_cast<uint32_t>(p.q0 >> 32));
            pf[2] = bf16x2_to_f2(static_cast<uint32_t>(p.q1));
            pf[3] = bf16x2_to_f2(static_cast<uint32_t>(p.q1 >> 32));
            pf[4] = bf16x2_to_f2(static_cast<uint32_t>(p.q2));
            pf[5] = bf16x2_to_f2(static_cast<uint32_t>(p.q2 >> 32));
            pf[6] = bf16x2_to_f2(static_cast<uint32_t>(p.q3));
            pf[7] = bf16x2_to_f2(static_cast<uint32_t>(p.q3 >> 32));
            float l_ss = warp_sum_32(acc8_ss(pf));
            // Issue out_norm_w load BEFORE barrier so its latency hides behind BAR.SYNC!
            bf16x16_t g = ld_global_256_nc(reinterpret_cast<const bf16x16_t*>(out_norm_w) + tid);
            if (lane == 0) smem_red[0][warp] = l_ss;
            __syncthreads();
            float tot_ss = warp_sum_32(lane < NUM_WARPS ? smem_red[0][lane] : 0.0f);
            float scale = rsqrtf(tot_ss * INV_HIDDEN + out_eps);
            st_global_256(out_ptr, pack_acc_normed(pf, make_float2(scale, scale), g));
        }
        return;
    }

    if constexpr (NB > 0) {
        // Prefix (ss, dot) — after this, w_qk[8] is DEAD (16 regs freed for acc[8]!)
        {
            float l_ss, l_dot;
            ss_dot_bf16x16(p, w_qk, l_ss, l_dot);
            float ws = warp_sum_32(l_ss);
            float wd = warp_sum_32(l_dot);
            if (lane == 0) {
                smem_red[NB][warp] = ws;
                smem_red[N_SRC + NB][warp] = wd;
            }
        }
        __syncthreads();  // BARRIER #1

        // Parallel cross-warp reduction inside EVERY warp (no extra barrier needed)
        float my_row_sum = 0.0f;
        if (lane < 2 * N_SRC) {
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; w += 2) {
                a0 += smem_red[lane][w];
                a1 += smem_red[lane][w + 1];
            }
            my_row_sum = a0 + a1;
        }
        float my_dot = __shfl_down_sync(0xffffffffu, my_row_sum, N_SRC);
        float my_logit = (lane < N_SRC) ? (my_dot * rsqrtf(my_row_sum * INV_HIDDEN + eps)) : -1e38f;

        float max_l = my_logit;
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 8));
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 4));
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 2));
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 1));
        max_l = __shfl_sync(0xffffffffu, max_l, 0);

        float my_e = (lane < N_SRC) ? __expf(my_logit - max_l) : 0.0f;
        float denom = my_e;
        denom += __shfl_xor_sync(0xffffffffu, denom, 8);
        denom += __shfl_xor_sync(0xffffffffu, denom, 4);
        denom += __shfl_xor_sync(0xffffffffu, denom, 2);
        denom += __shfl_xor_sync(0xffffffffu, denom, 1);
        denom = __shfl_sync(0xffffffffu, denom, 0);

        // Pass 2: Initialize acc[8] directly from prefix (frees p immediately!)
        float2 acc[8];
        {
            float ep = __shfl_sync(0xffffffffu, my_e, NB);
            init_acc_bf16x16(p, make_float2(ep, ep), acc);
        }

        // L1-hot reload of blocks[0..NB-1] with single incrementing pointer (0 spills, <= 64 regs!)
        {
            const bf16x16_t* bp = reinterpret_cast<const bf16x16_t*>(blocks + token * stride_block_m) + tid;
            int nb_lim = NB;
            asm volatile("" : "+r"(nb_lim));
            #pragma unroll 1
            for (int s = 0; s < nb_lim; ++s) {
                bf16x16_t sb = ld_global_256_nc(bp);
                bp += stride_r_v256;
                float es = __shfl_sync(0xffffffffu, my_e, s);
                accum_bf16x16(sb, make_float2(es, es), acc);
            }
        }

        bf16x16_t* out_ptr = reinterpret_cast<bf16x16_t*>(output) + row_off_v256;
        if constexpr (APPLY_OUT_NORM) {
            float acc_ss = warp_sum_32(acc8_ss(acc));
            // Issue out_norm_w load BEFORE BARRIER #2 so its latency is completely hidden!
            bf16x16_t g = ld_global_256_nc(reinterpret_cast<const bf16x16_t*>(out_norm_w) + tid);
            if (lane == 0) smem_red[0][warp] = acc_ss;
            __syncthreads();  // BARRIER #2

            float tot_acc_ss = warp_sum_32(lane < NUM_WARPS ? smem_red[0][lane] : 0.0f);
            float scale = rsqrtf(tot_acc_ss * INV_HIDDEN + (out_eps * denom) * denom);
            st_global_256(out_ptr, pack_acc_normed(acc, make_float2(scale, scale), g));
        } else {
            float inv_d = __frcp_rn(denom);
            st_global_256(out_ptr, pack_acc_scaled(acc, make_float2(inv_d, inv_d)));
        }
    }
}

// =========================================================================
// ALGO 2: `attn_res_v5_ldg256_kernel` — 256 threads (8 warps = power of 2),
//         <= 64 regs, **4 CTAs/SM** (1024 thr/SM = 592 CTAs!), 0 dyn SMEM,
//         128-bit LDG.E.128 / STG.E.128 (16-byte aligned safe!)
// =========================================================================
__device__ __forceinline__ void ss_dot_u4_chunk(
    uint4 u, uint4 nw, uint4 qw, float2& ss_acc, float2& dt_acc
) {
    float2 v, w;
    v = bf16x2_to_f2(u.x); w = mul2_rn(bf16x2_to_f2(nw.x), bf16x2_to_f2(qw.x)); ss_acc = fma2_rn(v, v, ss_acc); dt_acc = fma2_rn(v, w, dt_acc);
    v = bf16x2_to_f2(u.y); w = mul2_rn(bf16x2_to_f2(nw.y), bf16x2_to_f2(qw.y)); ss_acc = fma2_rn(v, v, ss_acc); dt_acc = fma2_rn(v, w, dt_acc);
    v = bf16x2_to_f2(u.z); w = mul2_rn(bf16x2_to_f2(nw.z), bf16x2_to_f2(qw.z)); ss_acc = fma2_rn(v, v, ss_acc); dt_acc = fma2_rn(v, w, dt_acc);
    v = bf16x2_to_f2(u.w); w = mul2_rn(bf16x2_to_f2(nw.w), bf16x2_to_f2(qw.w)); ss_acc = fma2_rn(v, v, ss_acc); dt_acc = fma2_rn(v, w, dt_acc);
}

__device__ __forceinline__ void accum_u4_into_f2(uint4 u, float2 sc2, float2 acc[4]) {
    acc[0] = fma2_rn(sc2, bf16x2_to_f2(u.x), acc[0]);
    acc[1] = fma2_rn(sc2, bf16x2_to_f2(u.y), acc[1]);
    acc[2] = fma2_rn(sc2, bf16x2_to_f2(u.z), acc[2]);
    acc[3] = fma2_rn(sc2, bf16x2_to_f2(u.w), acc[3]);
}

__device__ __forceinline__ uint4 pack_u4_normed(const float2 acc[4], float2 sc2, uint4 g) {
    uint4 o;
    o.x = f2_to_bf16x2(mul2_rn(mul2_rn(acc[0], sc2), bf16x2_to_f2(g.x)));
    o.y = f2_to_bf16x2(mul2_rn(mul2_rn(acc[1], sc2), bf16x2_to_f2(g.y)));
    o.z = f2_to_bf16x2(mul2_rn(mul2_rn(acc[2], sc2), bf16x2_to_f2(g.z)));
    o.w = f2_to_bf16x2(mul2_rn(mul2_rn(acc[3], sc2), bf16x2_to_f2(g.w)));
    return o;
}

__device__ __forceinline__ uint4 pack_u4_scaled(const float2 acc[4], float2 sc2) {
    uint4 o;
    o.x = f2_to_bf16x2(mul2_rn(acc[0], sc2));
    o.y = f2_to_bf16x2(mul2_rn(acc[1], sc2));
    o.z = f2_to_bf16x2(mul2_rn(acc[2], sc2));
    o.w = f2_to_bf16x2(mul2_rn(acc[3], sc2));
    return o;
}

template <int NB, int DELTA_MODE, bool WRITE_BLOCK, bool APPLY_OUT_NORM>
__global__ __launch_bounds__(256, DELTA_MODE == 0 ? 3 : 4)
void attn_res_v5_ldg256_kernel(
    __nv_bfloat16* prefix,
    const __nv_bfloat16* delta,
    const __nv_bfloat16* delta2,
    __nv_bfloat16* __restrict__ blocks,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ qk_w,
    const __nv_bfloat16* __restrict__ out_norm_w,
    __nv_bfloat16* __restrict__ output,
    int num_tokens,
    int64_t stride_block_m,
    int64_t stride_block_r,
    int block_write_idx,
    float eps,
    float out_eps
) {
    // 7168 BF16 = 896 uint4 = 3 * 256 + 128 -> each thread owns 3 (tid>=128) or 4 (tid<128) uint4 chunks.
    static constexpr int N_SRC = NB + 1;
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    if (token >= num_tokens) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool has_c3 = (tid < 128);

    __shared__ float smem_red[2 * N_SRC][8];

    const int64_t stride_r_u4 = stride_block_r >> 3;

    // Pre-PDL-Wait: stream NB saved blocks with single incrementing pointer (0 spills, <= 64 regs!)
    if constexpr (NB > 0) {
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);
        const uint4* qw_u4 = reinterpret_cast<const uint4*>(qk_w);
        const uint4* bp = reinterpret_cast<const uint4*>(blocks + token * stride_block_m);
        int nb_lim = NB;
        asm volatile("" : "+r"(nb_lim));
        #pragma unroll 1
        for (int s = 0; s < nb_lim; ++s) {
            float2 ss = make_float2(0.0f, 0.0f);
            float2 dt = make_float2(0.0f, 0.0f);
            ss_dot_u4_chunk(ld_global_128_nc(bp + tid),       ld_global_128_nc(nw_u4 + tid),       ld_global_128_nc(qw_u4 + tid),       ss, dt);
            ss_dot_u4_chunk(ld_global_128_nc(bp + tid + 256), ld_global_128_nc(nw_u4 + tid + 256), ld_global_128_nc(qw_u4 + tid + 256), ss, dt);
            ss_dot_u4_chunk(ld_global_128_nc(bp + tid + 512), ld_global_128_nc(nw_u4 + tid + 512), ld_global_128_nc(qw_u4 + tid + 512), ss, dt);
            if (has_c3) {
                ss_dot_u4_chunk(ld_global_128_nc(bp + tid + 768), ld_global_128_nc(nw_u4 + tid + 768), ld_global_128_nc(qw_u4 + tid + 768), ss, dt);
            }
            bp += stride_r_u4;
            float ws = warp_sum_32(ss.x + ss.y);
            float wd = warp_sum_32(dt.x + dt.y);
            if (lane == 0) {
                smem_red[s][warp] = ws;
                smem_red[N_SRC + s][warp] = wd;
            }
        }
    }

    pdl_wait();
    pdl_launch_dependents();

    const int64_t row_u4 = token * (HIDDEN >> 3);

    // Load & update prefix chunks + compute prefix (ss, dot) on the fly.
    // Keep delta/bw/out/nw/qw pointers strictly local to avoid live pointer reg pressure (<= 64 regs, 0 spills!).
    float2 p_ss = make_float2(0.0f, 0.0f);
    float2 p_dt = make_float2(0.0f, 0.0f);
    {
        uint4* p_u4 = reinterpret_cast<uint4*>(prefix) + row_u4;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);
        const uint4* qw_u4 = reinterpret_cast<const uint4*>(qk_w);
        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            if (c == 3 && !has_c3) break;
            const int off = tid + c * 256;
            uint4 pv;
            if constexpr (DELTA_MODE == 0) {
                pv = ld_global_128_volatile(p_u4 + off);
            } else if constexpr (DELTA_MODE == 1) {
                uint4 d1 = ld_global_128_volatile(reinterpret_cast<const uint4*>(delta) + row_u4 + off);
                pv = bf16_add_u4(ld_global_128_volatile(p_u4 + off), d1);
                st_global_128(p_u4 + off, pv);
            } else if constexpr (DELTA_MODE == 2) {
                uint4 d1 = ld_global_128_volatile(reinterpret_cast<const uint4*>(delta) + row_u4 + off);
                uint4 d2 = ld_global_128_volatile(reinterpret_cast<const uint4*>(delta2) + row_u4 + off);
                uint4 dv = bf16_add_u4(d1, d2);
                pv = bf16_add_u4(ld_global_128_volatile(p_u4 + off), dv);
                st_global_128(p_u4 + off, pv);
            }
            if constexpr (WRITE_BLOCK) {
                uint4* bw_u4 = reinterpret_cast<uint4*>(
                    blocks + token * stride_block_m + static_cast<int64_t>(block_write_idx) * stride_block_r
                );
                st_global_128(bw_u4 + off, pv);
            }
            if constexpr (NB == 0) {
                if constexpr (!APPLY_OUT_NORM) {
                    uint4* out_u4 = reinterpret_cast<uint4*>(output) + row_u4;
                    st_global_128(out_u4 + off, pv);
                } else {
                    float2 v;
                    v = bf16x2_to_f2(pv.x); p_ss = fma2_rn(v, v, p_ss);
                    v = bf16x2_to_f2(pv.y); p_ss = fma2_rn(v, v, p_ss);
                    v = bf16x2_to_f2(pv.z); p_ss = fma2_rn(v, v, p_ss);
                    v = bf16x2_to_f2(pv.w); p_ss = fma2_rn(v, v, p_ss);
                }
            } else {
                ss_dot_u4_chunk(pv, ld_global_128_nc(nw_u4 + off), ld_global_128_nc(qw_u4 + off), p_ss, p_dt);
            }
        }
    }
    asm volatile("" ::: "memory");

    if constexpr (NB == 0) {
        if constexpr (APPLY_OUT_NORM) {
            float ws = warp_sum_32(p_ss.x + p_ss.y);
            if (lane == 0) smem_red[0][warp] = ws;
            __syncthreads();
            float tot_ss = (lane < 8) ? smem_red[0][lane] : 0.0f;
            tot_ss += __shfl_xor_sync(0xffffffffu, tot_ss, 4);
            tot_ss += __shfl_xor_sync(0xffffffffu, tot_ss, 2);
            tot_ss += __shfl_xor_sync(0xffffffffu, tot_ss, 1);
            tot_ss = __shfl_sync(0xffffffffu, tot_ss, 0);
            float scale = rsqrtf(tot_ss * INV_HIDDEN + out_eps);
            float2 sc2 = make_float2(scale, scale);
            const uint4* onw_u4 = reinterpret_cast<const uint4*>(out_norm_w);
            uint4* p_u4 = reinterpret_cast<uint4*>(prefix) + row_u4;
            uint4* out_u4 = reinterpret_cast<uint4*>(output) + row_u4;
            #pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                if (c == 3 && !has_c3) break;
                const int off = tid + c * 256;
                uint4 pv = ld_global_128_volatile(p_u4 + off);
                float2 pf[4] = { bf16x2_to_f2(pv.x), bf16x2_to_f2(pv.y), bf16x2_to_f2(pv.z), bf16x2_to_f2(pv.w) };
                st_global_128(out_u4 + off, pack_u4_normed(pf, sc2, ld_global_128_nc(onw_u4 + off)));
            }
        }
        return;
    }

    if constexpr (NB > 0) {
        float ws = warp_sum_32(p_ss.x + p_ss.y);
        float wd = warp_sum_32(p_dt.x + p_dt.y);
        if (lane == 0) {
            smem_red[NB][warp] = ws;
            smem_red[N_SRC + NB][warp] = wd;
        }
        __syncthreads();  // BARRIER #1

        float my_row_sum = 0.0f;
        if (lane < 2 * N_SRC) {
            float a0 = smem_red[lane][0] + smem_red[lane][2] + smem_red[lane][4] + smem_red[lane][6];
            float a1 = smem_red[lane][1] + smem_red[lane][3] + smem_red[lane][5] + smem_red[lane][7];
            my_row_sum = a0 + a1;
        }
        float my_dot = __shfl_down_sync(0xffffffffu, my_row_sum, N_SRC);
        float my_logit = (lane < N_SRC) ? (my_dot * rsqrtf(my_row_sum * INV_HIDDEN + eps)) : -1e38f;

        float max_l = my_logit;
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 8));
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 4));
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 2));
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 1));
        max_l = __shfl_sync(0xffffffffu, max_l, 0);

        float my_e = (lane < N_SRC) ? __expf(my_logit - max_l) : 0.0f;
        float denom = my_e;
        denom += __shfl_xor_sync(0xffffffffu, denom, 8);
        denom += __shfl_xor_sync(0xffffffffu, denom, 4);
        denom += __shfl_xor_sync(0xffffffffu, denom, 2);
        denom += __shfl_xor_sync(0xffffffffu, denom, 1);
        denom = __shfl_sync(0xffffffffu, denom, 0);

        // Pass 2: accumulate into 4 chunks (strictly local pointers + #pragma unroll 1 -> <= 64 regs, 0 spills!)
        float2 acc0[4], acc1[4], acc2[4], acc3[4];
        {
            const uint4* p_u4 = reinterpret_cast<const uint4*>(prefix) + row_u4;
            float ep = __shfl_sync(0xffffffffu, my_e, NB);
            float2 ep2 = make_float2(ep, ep);
            {
                uint4 pv = ld_global_128_volatile(p_u4 + tid);
                acc0[0] = mul2_rn(ep2, bf16x2_to_f2(pv.x)); acc0[1] = mul2_rn(ep2, bf16x2_to_f2(pv.y));
                acc0[2] = mul2_rn(ep2, bf16x2_to_f2(pv.z)); acc0[3] = mul2_rn(ep2, bf16x2_to_f2(pv.w));
            }
            {
                uint4 pv = ld_global_128_volatile(p_u4 + tid + 256);
                acc1[0] = mul2_rn(ep2, bf16x2_to_f2(pv.x)); acc1[1] = mul2_rn(ep2, bf16x2_to_f2(pv.y));
                acc1[2] = mul2_rn(ep2, bf16x2_to_f2(pv.z)); acc1[3] = mul2_rn(ep2, bf16x2_to_f2(pv.w));
            }
            {
                uint4 pv = ld_global_128_volatile(p_u4 + tid + 512);
                acc2[0] = mul2_rn(ep2, bf16x2_to_f2(pv.x)); acc2[1] = mul2_rn(ep2, bf16x2_to_f2(pv.y));
                acc2[2] = mul2_rn(ep2, bf16x2_to_f2(pv.z)); acc2[3] = mul2_rn(ep2, bf16x2_to_f2(pv.w));
            }
            if (has_c3) {
                uint4 pv = ld_global_128_volatile(p_u4 + tid + 768);
                acc3[0] = mul2_rn(ep2, bf16x2_to_f2(pv.x)); acc3[1] = mul2_rn(ep2, bf16x2_to_f2(pv.y));
                acc3[2] = mul2_rn(ep2, bf16x2_to_f2(pv.z)); acc3[3] = mul2_rn(ep2, bf16x2_to_f2(pv.w));
            } else {
                acc3[0] = acc3[1] = acc3[2] = acc3[3] = make_float2(0.0f, 0.0f);
            }
        }
        {
            const uint4* bp = reinterpret_cast<const uint4*>(blocks + token * stride_block_m);
            int nb_lim = NB;
            asm volatile("" : "+r"(nb_lim));
            #pragma unroll 1
            for (int s = 0; s < nb_lim; ++s) {
                float es = __shfl_sync(0xffffffffu, my_e, s);
                float2 es2 = make_float2(es, es);
                accum_u4_into_f2(ld_global_128_nc(bp + tid),       es2, acc0);
                accum_u4_into_f2(ld_global_128_nc(bp + tid + 256), es2, acc1);
                accum_u4_into_f2(ld_global_128_nc(bp + tid + 512), es2, acc2);
                if (has_c3) {
                    accum_u4_into_f2(ld_global_128_nc(bp + tid + 768), es2, acc3);
                }
                bp += stride_r_u4;
            }
        }

        if constexpr (APPLY_OUT_NORM) {
            float2 s0 = mul2_rn(acc0[0], acc0[0]);
            float2 s1 = mul2_rn(acc0[1], acc0[1]);
            s0 = fma2_rn(acc0[2], acc0[2], s0); s1 = fma2_rn(acc0[3], acc0[3], s1);
            s0 = fma2_rn(acc1[0], acc1[0], s0); s1 = fma2_rn(acc1[1], acc1[1], s1);
            s0 = fma2_rn(acc1[2], acc1[2], s0); s1 = fma2_rn(acc1[3], acc1[3], s1);
            s0 = fma2_rn(acc2[0], acc2[0], s0); s1 = fma2_rn(acc2[1], acc2[1], s1);
            s0 = fma2_rn(acc2[2], acc2[2], s0); s1 = fma2_rn(acc2[3], acc2[3], s1);
            if (has_c3) {
                s0 = fma2_rn(acc3[0], acc3[0], s0); s1 = fma2_rn(acc3[1], acc3[1], s1);
                s0 = fma2_rn(acc3[2], acc3[2], s0); s1 = fma2_rn(acc3[3], acc3[3], s1);
            }
            float2 st = add2_rn(s0, s1);
            float w_ss = warp_sum_32(st.x + st.y);
            if (lane == 0) smem_red[0][warp] = w_ss;
            __syncthreads();  // BARRIER #2

            float tot_acc_ss = (lane < 8) ? smem_red[0][lane] : 0.0f;
            tot_acc_ss += __shfl_xor_sync(0xffffffffu, tot_acc_ss, 4);
            tot_acc_ss += __shfl_xor_sync(0xffffffffu, tot_acc_ss, 2);
            tot_acc_ss += __shfl_xor_sync(0xffffffffu, tot_acc_ss, 1);
            tot_acc_ss = __shfl_sync(0xffffffffu, tot_acc_ss, 0);
            float scale = rsqrtf(tot_acc_ss * INV_HIDDEN + (out_eps * denom) * denom);
            float2 sc2 = make_float2(scale, scale);
            const uint4* onw_u4 = reinterpret_cast<const uint4*>(out_norm_w);
            uint4* out_u4 = reinterpret_cast<uint4*>(output) + row_u4;
            st_global_128(out_u4 + tid,       pack_u4_normed(acc0, sc2, ld_global_128_nc(onw_u4 + tid)));
            st_global_128(out_u4 + tid + 256, pack_u4_normed(acc1, sc2, ld_global_128_nc(onw_u4 + tid + 256)));
            st_global_128(out_u4 + tid + 512, pack_u4_normed(acc2, sc2, ld_global_128_nc(onw_u4 + tid + 512)));
            if (has_c3) {
                st_global_128(out_u4 + tid + 768, pack_u4_normed(acc3, sc2, ld_global_128_nc(onw_u4 + tid + 768)));
            }
        } else {
            float inv_d = __frcp_rn(denom);
            float2 inv2 = make_float2(inv_d, inv_d);
            uint4* out_u4 = reinterpret_cast<uint4*>(output) + row_u4;
            st_global_128(out_u4 + tid,       pack_u4_scaled(acc0, inv2));
            st_global_128(out_u4 + tid + 256, pack_u4_scaled(acc1, inv2));
            st_global_128(out_u4 + tid + 512, pack_u4_scaled(acc2, inv2));
            if (has_c3) {
                st_global_128(out_u4 + tid + 768, pack_u4_scaled(acc3, inv2));
            }
        }
    }
}

// =========================================================================
// ALGO 3: `attn_res_v5_tma448_kernel` — Fixed Single-Thread TMA (`if (tid == 0)`
//         eliminates v4's ELECT peeling loop!), 448 threads, <= 64 regs, 0 spills!
//         Caps TMA SMEM staging at `TMA_NB = min(NB, 7)` (100.35 KB + 1.28 KB
//         = 101.6 KB -> 203.2 KB <= 228 KB -> **2 CTAs/SM EVEN AT NB=8**!),
//         streaming the 8th block directly via 256-bit LDG.E.256!
// =========================================================================
template <int NB, int DELTA_MODE, bool WRITE_BLOCK, bool APPLY_OUT_NORM>
__global__ __launch_bounds__(448, 2)
void attn_res_v5_tma448_kernel(
    __nv_bfloat16* prefix,
    const __nv_bfloat16* delta,
    const __nv_bfloat16* delta2,
    __nv_bfloat16* __restrict__ blocks,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ qk_w,
    const __nv_bfloat16* __restrict__ out_norm_w,
    __nv_bfloat16* __restrict__ output,
    int num_tokens,
    int64_t stride_block_m,
    int64_t stride_block_r,
    int block_write_idx,
    float eps,
    float out_eps
) {
    static constexpr int N_SRC = NB + 1;
    static constexpr int TMA_NB = (NB <= 7) ? NB : 7;
    static constexpr int NUM_WARPS = 14;
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    if (token >= num_tokens) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_red[2 * N_SRC][16];
    __shared__ alignas(8) uint64_t mbar_blk[TMA_NB > 0 ? TMA_NB : 1];
    extern __shared__ __align__(128) bf16x16_t smem_blocks_v5[];

    // Single-thread TMA producer (ZERO ELECT peeling loop!)
    if constexpr (TMA_NB > 0) {
        if (tid == 0) {
            const __nv_bfloat16* blk_base = blocks + token * stride_block_m;
            #pragma unroll
            for (int s = 0; s < TMA_NB; ++s) {
                mbar_init(&mbar_blk[s], 1);
                tma_bulk_g2s(
                    smem_blocks_v5 + s * 448,
                    blk_base + s * stride_block_r,
                    ROW_BYTES,
                    &mbar_blk[s]
                );
                mbar_arrive_expect_tx(&mbar_blk[s], ROW_BYTES);
            }
        }
    }

    float2 w_qk[8];
    if constexpr (NB > 0) {
        const bf16x16_t nw = ld_global_256_nc(reinterpret_cast<const bf16x16_t*>(norm_w) + tid);
        const bf16x16_t qw = ld_global_256_nc(reinterpret_cast<const bf16x16_t*>(qk_w) + tid);
        w_qk[0] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q0)),       bf16x2_to_f2(static_cast<uint32_t>(qw.q0)));
        w_qk[1] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q0 >> 32)), bf16x2_to_f2(static_cast<uint32_t>(qw.q0 >> 32)));
        w_qk[2] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q1)),       bf16x2_to_f2(static_cast<uint32_t>(qw.q1)));
        w_qk[3] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q1 >> 32)), bf16x2_to_f2(static_cast<uint32_t>(qw.q1 >> 32)));
        w_qk[4] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q2)),       bf16x2_to_f2(static_cast<uint32_t>(qw.q2)));
        w_qk[5] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q2 >> 32)), bf16x2_to_f2(static_cast<uint32_t>(qw.q2 >> 32)));
        w_qk[6] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q3)),       bf16x2_to_f2(static_cast<uint32_t>(qw.q3)));
        w_qk[7] = mul2_rn(bf16x2_to_f2(static_cast<uint32_t>(nw.q3 >> 32)), bf16x2_to_f2(static_cast<uint32_t>(qw.q3 >> 32)));

        __syncthreads();  // Make mbar_init visible to all warps
        #pragma unroll
        for (int s = 0; s < TMA_NB; ++s) {
            mbar_wait_parity(&mbar_blk[s], 0u);
            bf16x16_t sb = smem_blocks_v5[s * 448 + tid];
            float l_ss, l_dot;
            ss_dot_bf16x16(sb, w_qk, l_ss, l_dot);
            float ws = warp_sum_32(l_ss);
            float wd = warp_sum_32(l_dot);
            if (lane == 0) {
                smem_red[s][warp] = ws;
                smem_red[N_SRC + s][warp] = wd;
            }
        }
        // For NB == 8, stream overflow block 7 directly via 256-bit LDG.E.256 so SMEM stays <= 101.6 KB (2 CTAs/SM!)
        if constexpr (NB > TMA_NB) {
            const bf16x16_t* bp7 = reinterpret_cast<const bf16x16_t*>(
                blocks + token * stride_block_m + static_cast<int64_t>(TMA_NB) * stride_block_r
            ) + tid;
            bf16x16_t sb = ld_global_256_nc(bp7);
            float l_ss, l_dot;
            ss_dot_bf16x16(sb, w_qk, l_ss, l_dot);
            float ws = warp_sum_32(l_ss);
            float wd = warp_sum_32(l_dot);
            if (lane == 0) {
                smem_red[TMA_NB][warp] = ws;
                smem_red[N_SRC + TMA_NB][warp] = wd;
            }
        }
    }

    pdl_wait();
    pdl_launch_dependents();

    const int64_t row_off_v256 = token * (HIDDEN >> 4) + tid;
    bf16x16_t* prefix_ptr = reinterpret_cast<bf16x16_t*>(prefix) + row_off_v256;
    bf16x16_t p = ld_global_256_volatile(prefix_ptr);

    if constexpr (DELTA_MODE == 1) {
        bf16x16_t d = ld_global_256_volatile(reinterpret_cast<const bf16x16_t*>(delta) + row_off_v256);
        p = bf16x16_add_rn(p, d);
        st_global_256(prefix_ptr, p);
    } else if constexpr (DELTA_MODE == 2) {
        bf16x16_t d1 = ld_global_256_volatile(reinterpret_cast<const bf16x16_t*>(delta) + row_off_v256);
        bf16x16_t d2 = ld_global_256_volatile(reinterpret_cast<const bf16x16_t*>(delta2) + row_off_v256);
        p = bf16x16_add_rn(p, bf16x16_add_rn(d1, d2));
        st_global_256(prefix_ptr, p);
    }

    if constexpr (WRITE_BLOCK) {
        bf16x16_t* blk_dst = reinterpret_cast<bf16x16_t*>(
            blocks + token * stride_block_m + static_cast<int64_t>(block_write_idx) * stride_block_r
        ) + tid;
        st_global_256(blk_dst, p);
    }

    bf16x16_t* out_ptr = reinterpret_cast<bf16x16_t*>(output) + row_off_v256;

    if constexpr (NB > 0) {
        {
            float l_ss, l_dot;
            ss_dot_bf16x16(p, w_qk, l_ss, l_dot);
            float ws = warp_sum_32(l_ss);
            float wd = warp_sum_32(l_dot);
            if (lane == 0) {
                smem_red[NB][warp] = ws;
                smem_red[N_SRC + NB][warp] = wd;
            }
        }
        __syncthreads();

        float my_row_sum = 0.0f;
        if (lane < 2 * N_SRC) {
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; w += 2) {
                a0 += smem_red[lane][w];
                a1 += smem_red[lane][w + 1];
            }
            my_row_sum = a0 + a1;
        }
        float my_dot = __shfl_down_sync(0xffffffffu, my_row_sum, N_SRC);
        float my_logit = (lane < N_SRC) ? (my_dot * rsqrtf(my_row_sum * INV_HIDDEN + eps)) : -1e38f;

        float max_l = my_logit;
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 8));
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 4));
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 2));
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, 1));
        max_l = __shfl_sync(0xffffffffu, max_l, 0);

        float my_e = (lane < N_SRC) ? __expf(my_logit - max_l) : 0.0f;
        float denom = my_e;
        denom += __shfl_xor_sync(0xffffffffu, denom, 8);
        denom += __shfl_xor_sync(0xffffffffu, denom, 4);
        denom += __shfl_xor_sync(0xffffffffu, denom, 2);
        denom += __shfl_xor_sync(0xffffffffu, denom, 1);
        denom = __shfl_sync(0xffffffffu, denom, 0);

        float2 acc[8];
        {
            float ep = __shfl_sync(0xffffffffu, my_e, NB);
            init_acc_bf16x16(p, make_float2(ep, ep), acc);
        }
        #pragma unroll
        for (int s = 0; s < TMA_NB; ++s) {
            float es = __shfl_sync(0xffffffffu, my_e, s);
            accum_bf16x16(smem_blocks_v5[s * 448 + tid], make_float2(es, es), acc);
        }
        if constexpr (NB > TMA_NB) {
            const bf16x16_t* bp7 = reinterpret_cast<const bf16x16_t*>(
                blocks + token * stride_block_m + static_cast<int64_t>(TMA_NB) * stride_block_r
            ) + tid;
            float e7 = __shfl_sync(0xffffffffu, my_e, TMA_NB);
            accum_bf16x16(ld_global_256_nc(bp7), make_float2(e7, e7), acc);
        }

        if constexpr (APPLY_OUT_NORM) {
            float acc_ss = warp_sum_32(acc8_ss(acc));
            bf16x16_t g = ld_global_256_nc(reinterpret_cast<const bf16x16_t*>(out_norm_w) + tid);
            if (lane == 0) smem_red[0][warp] = acc_ss;
            __syncthreads();

            float tot_acc_ss = warp_sum_32(lane < NUM_WARPS ? smem_red[0][lane] : 0.0f);
            float scale = rsqrtf(tot_acc_ss * INV_HIDDEN + (out_eps * denom) * denom);
            st_global_256(out_ptr, pack_acc_normed(acc, make_float2(scale, scale), g));
        } else {
            float inv_d = __frcp_rn(denom);
            st_global_256(out_ptr, pack_acc_scaled(acc, make_float2(inv_d, inv_d)));
        }
    }
}

// =========================================================================
// Bonus fused BF16 gated sigmoid-mul for MLA layers: out = x * sigmoid(g)
// =========================================================================
__device__ __forceinline__ float fast_tanh_f32(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__global__ void bf16_gated_sigmoid_mul_b300_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    __nv_bfloat16* out,
    int64_t num_u4
) {
    pdl_wait();
    pdl_launch_dependents();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_u4) return;
    const uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
    const uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    uint4 ov;
    float2 xf, gf;
    xf = bf16x2_to_f2(xv.x); gf = bf16x2_to_f2(gv.x);
    ov.x = f2_to_bf16x2(mul2_rn(xf, make_float2(fmaf(0.5f, fast_tanh_f32(0.5f * gf.x), 0.5f), fmaf(0.5f, fast_tanh_f32(0.5f * gf.y), 0.5f))));
    xf = bf16x2_to_f2(xv.y); gf = bf16x2_to_f2(gv.y);
    ov.y = f2_to_bf16x2(mul2_rn(xf, make_float2(fmaf(0.5f, fast_tanh_f32(0.5f * gf.x), 0.5f), fmaf(0.5f, fast_tanh_f32(0.5f * gf.y), 0.5f))));
    xf = bf16x2_to_f2(xv.z); gf = bf16x2_to_f2(gv.z);
    ov.z = f2_to_bf16x2(mul2_rn(xf, make_float2(fmaf(0.5f, fast_tanh_f32(0.5f * gf.x), 0.5f), fmaf(0.5f, fast_tanh_f32(0.5f * gf.y), 0.5f))));
    xf = bf16x2_to_f2(xv.w); gf = bf16x2_to_f2(gv.w);
    ov.w = f2_to_bf16x2(mul2_rn(xf, make_float2(fmaf(0.5f, fast_tanh_f32(0.5f * gf.x), 0.5f), fmaf(0.5f, fast_tanh_f32(0.5f * gf.y), 0.5f))));
    reinterpret_cast<uint4*>(out)[idx] = ov;
}

// =========================================================================
// Host Launch Dispatchers
// =========================================================================
template <int NB, int DELTA_MODE, bool WRITE_BLOCK, bool APPLY_OUT_NORM>
static inline cudaError_t launch_impl(
    int algo,
    int num_tokens,
    void* prefix, const void* delta, const void* delta2, void* blocks,
    const void* norm_w, const void* qk_w, const void* out_norm_w, void* output,
    int64_t stride_block_m, int64_t stride_block_r, int block_write_idx,
    float eps, float out_eps, cudaStream_t stream
) {
    // Check 32-byte alignment for LDG.E.256 / TMA paths
    const uintptr_t p_mask =
        reinterpret_cast<uintptr_t>(prefix) |
        reinterpret_cast<uintptr_t>(blocks) |
        reinterpret_cast<uintptr_t>(norm_w) |
        reinterpret_cast<uintptr_t>(qk_w) |
        reinterpret_cast<uintptr_t>(output) |
        (DELTA_MODE >= 1 ? reinterpret_cast<uintptr_t>(delta) : 0u) |
        (DELTA_MODE == 2 ? reinterpret_cast<uintptr_t>(delta2) : 0u) |
        (APPLY_OUT_NORM ? reinterpret_cast<uintptr_t>(out_norm_w) : 0u);
    const bool aligned_32 = ((p_mask & 31u) == 0u) && ((stride_block_m & 15) == 0) && ((stride_block_r & 15) == 0);

    int eff_algo = algo;
    if (eff_algo == 0) {
        // Silicon-tuned B300 auto dispatch:
        //   NB <= 1: v5_ldg448 (zero TMA mbar overhead, 1.06-1.40x dm=1, 1.69-2.34x dm=2)
        //   NB >= 2: v5_tma448 (2 CTAs/SM across ALL NB=2..8 via TMA_NB=min(NB,7), beats stock on both Warm & Cold!)
        eff_algo = aligned_32 ? ((NB <= 1) ? 1 : 3) : 2;
    } else if ((eff_algo == 1 || eff_algo == 3) && !aligned_32) {
        eff_algo = 2;
    }
    if constexpr (NB == 0) {
        if (eff_algo == 3) eff_algo = aligned_32 ? 1 : 2;
    }

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(num_tokens), 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    if (eff_algo == 1) {
        cfg.blockDim = dim3(448, 1, 1);
        cfg.dynamicSmemBytes = 0;
        return cudaLaunchKernelEx(
            &cfg,
            attn_res_v5_ldg448_kernel<NB, DELTA_MODE, WRITE_BLOCK, APPLY_OUT_NORM>,
            reinterpret_cast<__nv_bfloat16*>(prefix),
            reinterpret_cast<const __nv_bfloat16*>(delta),
            reinterpret_cast<const __nv_bfloat16*>(delta2),
            reinterpret_cast<__nv_bfloat16*>(blocks),
            reinterpret_cast<const __nv_bfloat16*>(norm_w),
            reinterpret_cast<const __nv_bfloat16*>(qk_w),
            reinterpret_cast<const __nv_bfloat16*>(out_norm_w),
            reinterpret_cast<__nv_bfloat16*>(output),
            num_tokens, stride_block_m, stride_block_r, block_write_idx, eps, out_eps
        );
    } else if (eff_algo == 2) {
        cfg.blockDim = dim3(256, 1, 1);
        cfg.dynamicSmemBytes = 0;
        return cudaLaunchKernelEx(
            &cfg,
            attn_res_v5_ldg256_kernel<NB, DELTA_MODE, WRITE_BLOCK, APPLY_OUT_NORM>,
            reinterpret_cast<__nv_bfloat16*>(prefix),
            reinterpret_cast<const __nv_bfloat16*>(delta),
            reinterpret_cast<const __nv_bfloat16*>(delta2),
            reinterpret_cast<__nv_bfloat16*>(blocks),
            reinterpret_cast<const __nv_bfloat16*>(norm_w),
            reinterpret_cast<const __nv_bfloat16*>(qk_w),
            reinterpret_cast<const __nv_bfloat16*>(out_norm_w),
            reinterpret_cast<__nv_bfloat16*>(output),
            num_tokens, stride_block_m, stride_block_r, block_write_idx, eps, out_eps
        );
    } else {
        if constexpr (NB > 0) {
            static constexpr int TMA_NB = (NB <= 7) ? NB : 7;
            static constexpr size_t DYN_SMEM = static_cast<size_t>(TMA_NB) * ROW_BYTES;
            if constexpr (DYN_SMEM > 49152) {
                static uint32_t attr_dev_mask = 0;
                int dev = 0;
                cudaGetDevice(&dev);
                uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
                if (bit == 0u || (attr_dev_mask & bit) == 0u) {
                    cudaError_t aerr = cudaFuncSetAttribute(
                        attn_res_v5_tma448_kernel<NB, DELTA_MODE, WRITE_BLOCK, APPLY_OUT_NORM>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(DYN_SMEM)
                    );
                    if (aerr != cudaSuccess) return aerr;
                    attr_dev_mask |= bit;
                }
            }
            cfg.blockDim = dim3(448, 1, 1);
            cfg.dynamicSmemBytes = DYN_SMEM;
            return cudaLaunchKernelEx(
                &cfg,
                attn_res_v5_tma448_kernel<NB, DELTA_MODE, WRITE_BLOCK, APPLY_OUT_NORM>,
                reinterpret_cast<__nv_bfloat16*>(prefix),
                reinterpret_cast<const __nv_bfloat16*>(delta),
                reinterpret_cast<const __nv_bfloat16*>(delta2),
                reinterpret_cast<__nv_bfloat16*>(blocks),
                reinterpret_cast<const __nv_bfloat16*>(norm_w),
                reinterpret_cast<const __nv_bfloat16*>(qk_w),
                reinterpret_cast<const __nv_bfloat16*>(out_norm_w),
                reinterpret_cast<__nv_bfloat16*>(output),
                num_tokens, stride_block_m, stride_block_r, block_write_idx, eps, out_eps
            );
        }
        return cudaErrorInvalidValue;
    }
}

template <int NB>
static inline int dispatch_flags(
    int algo, int num_tokens, int delta_mode, int write_block, int apply_out_norm,
    void* prefix, const void* delta, const void* delta2, void* blocks,
    const void* norm_w, const void* qk_w, const void* out_norm_w, void* output,
    int64_t stride_block_m, int64_t stride_block_r, int block_write_idx,
    float eps, float out_eps, cudaStream_t stream
) {
    cudaError_t err = cudaErrorInvalidValue;
#define CASE_FLAGS(DM, WB, ON) \
    if (delta_mode == (DM) && (write_block != 0) == (WB) && (apply_out_norm != 0) == (ON)) { \
        err = launch_impl<NB, DM, WB, ON>(algo, num_tokens, prefix, delta, delta2, blocks, \
            norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, \
            block_write_idx, eps, out_eps, stream); \
        return err == cudaSuccess ? 0 : static_cast<int>(err); \
    }
    CASE_FLAGS(1, false, true);
    CASE_FLAGS(2, false, true);
    CASE_FLAGS(0, false, true);
    CASE_FLAGS(1, true,  true);
    CASE_FLAGS(2, true,  true);
    CASE_FLAGS(0, true,  true);
    CASE_FLAGS(1, false, false);
    CASE_FLAGS(2, false, false);
    CASE_FLAGS(0, false, false);
    CASE_FLAGS(1, true,  false);
    CASE_FLAGS(2, true,  false);
    CASE_FLAGS(0, true,  false);
#undef CASE_FLAGS
    return -2;
}

}  // namespace attn_res_b300

extern "C" {

int launch_attn_res_b300_ex(
    int num_tokens,
    int num_blocks,
    int delta_mode,
    int block_write_idx,
    int apply_out_norm,
    void* prefix,
    const void* delta,
    const void* delta2,
    void* blocks,
    const void* norm_w,
    const void* qk_w,
    const void* out_norm_w,
    void* output,
    int64_t stride_block_m,
    int64_t stride_block_r,
    float eps,
    float out_eps,
    int algo,
    void* stream_ptr
) {
    if (num_tokens <= 0) return 0;
    if (num_blocks < 0 || num_blocks > 8) return -1;
    if (algo < 0 || algo > 3) return -3;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int wb = (block_write_idx >= 0) ? 1 : 0;
    switch (num_blocks) {
        case 0: return attn_res_b300::dispatch_flags<0>(algo, num_tokens, delta_mode, wb, apply_out_norm, prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, block_write_idx, eps, out_eps, stream);
        case 1: return attn_res_b300::dispatch_flags<1>(algo, num_tokens, delta_mode, wb, apply_out_norm, prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, block_write_idx, eps, out_eps, stream);
        case 2: return attn_res_b300::dispatch_flags<2>(algo, num_tokens, delta_mode, wb, apply_out_norm, prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, block_write_idx, eps, out_eps, stream);
        case 3: return attn_res_b300::dispatch_flags<3>(algo, num_tokens, delta_mode, wb, apply_out_norm, prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, block_write_idx, eps, out_eps, stream);
        case 4: return attn_res_b300::dispatch_flags<4>(algo, num_tokens, delta_mode, wb, apply_out_norm, prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, block_write_idx, eps, out_eps, stream);
        case 5: return attn_res_b300::dispatch_flags<5>(algo, num_tokens, delta_mode, wb, apply_out_norm, prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, block_write_idx, eps, out_eps, stream);
        case 6: return attn_res_b300::dispatch_flags<6>(algo, num_tokens, delta_mode, wb, apply_out_norm, prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, block_write_idx, eps, out_eps, stream);
        case 7: return attn_res_b300::dispatch_flags<7>(algo, num_tokens, delta_mode, wb, apply_out_norm, prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, block_write_idx, eps, out_eps, stream);
        case 8: return attn_res_b300::dispatch_flags<8>(algo, num_tokens, delta_mode, wb, apply_out_norm, prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output, stride_block_m, stride_block_r, block_write_idx, eps, out_eps, stream);
        default: return -1;
    }
}

int launch_attn_res_b300(
    int num_tokens,
    int num_blocks,
    int delta_mode,
    int block_write_idx,
    int apply_out_norm,
    void* prefix,
    const void* delta,
    const void* delta2,
    void* blocks,
    const void* norm_w,
    const void* qk_w,
    const void* out_norm_w,
    void* output,
    int64_t stride_block_m,
    int64_t stride_block_r,
    float eps,
    float out_eps,
    void* stream_ptr
) {
    return launch_attn_res_b300_ex(
        num_tokens, num_blocks, delta_mode, block_write_idx, apply_out_norm,
        prefix, delta, delta2, blocks, norm_w, qk_w, out_norm_w, output,
        stride_block_m, stride_block_r, eps, out_eps, /*algo=*/0, stream_ptr
    );
}

int launch_bf16_gated_sigmoid_mul_b300(
    int64_t num_elems,
    const void* x,
    const void* gate,
    void* out,
    void* stream_ptr
) {
    if (num_elems <= 0) return 0;
    if ((num_elems & 7) != 0) return -1;
    const int64_t num_u4 = num_elems >> 3;
    const int threads = 256;
    const int blocks = static_cast<int>((num_u4 + threads - 1) / threads);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(blocks), 1, 1);
    cfg.blockDim = dim3(threads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        attn_res_b300::bf16_gated_sigmoid_mul_b300_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<__nv_bfloat16*>(out),
        num_u4
    );
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

}  // extern "C"
