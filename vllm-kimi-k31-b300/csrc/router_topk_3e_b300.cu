// SPDX-License-Identifier: Apache-2.0
// Stage 3E Track 1 (`tcgen05_router_topk`): Native SM103a (NVIDIA Blackwell B300)
//   Part 1: 7-Warp (E=896, K=16) & 8-Warp (generic E<=1024, K<=32) Bit-Exact FP32
//           single_group_topk using single-CREDUX.MAX + VOTE.BALLOT + 1 BAR.SYNC
//   Part 2: Single-Kernel tcgen05.mma (UMMA) + 2D TMA + Symmetric Reduce-Scatter
//           Cluster-DSMEM BF16xBF16->FP32 MoE Router GEMM (M=1..512, N=896, K=7168;
//           generic K%64==0, N%16==0)
//
// Compile (sm_103a, NO --use_fast_math):
//   nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a \
//        --shared -Xcompiler -fPIC -Xptxas=-v \
//        router_topk_3e_b300.cu -o librouter_topk_3e_b300.so

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <atomic>
#include <mutex>

namespace {

// ============================================================================
// Low-level SM103a PTX helpers: PDL, mbarrier, TMA, tcgen05, Cluster DSMEM
// ============================================================================

constexpr uint64_t TMA_CACHE_EVICT_FIRST  = 0x12f0000000000000ULL;
constexpr uint64_t TMA_CACHE_EVICT_LAST   = 0x14f0000000000000ULL;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ bool elect_one_sync() {
    uint32_t pred = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "elect.sync _|p, 0xffffffff;\n\t"
        "selp.b32 %0, 1, 0, p;\n\t"
        "}\n"
        : "=r"(pred)
    );
    return pred != 0;
}

__device__ __forceinline__ uint32_t cluster_cta_rank() {
    uint32_t r;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t mapa_shared_cluster(
    uint32_t smem_addr, uint32_t peer_rank
) {
    uint32_t dst;
    asm("mapa.shared::cluster.u32 %0, %1, %2;"
        : "=r"(dst) : "r"(smem_addr), "r"(peer_rank));
    return dst;
}

__device__ __forceinline__ void mbarrier_init(uint32_t mbar_s, uint32_t count) {
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;\n"
        :: "r"(mbar_s), "r"(count) : "memory"
    );
}

__device__ __forceinline__ void mbarrier_init_fence_cluster() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint32_t mbar_s) {
    asm volatile(
        "mbarrier.arrive.shared::cta.b64 _, [%0];\n"
        :: "r"(mbar_s) : "memory"
    );
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(
    uint32_t mbar_s, uint32_t tx_bytes
) {
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(mbar_s), "r"(tx_bytes) : "memory"
    );
}

__device__ __forceinline__ void mbarrier_wait_cta(uint32_t mbar_s, uint32_t phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "WAIT_CTA_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
        "@p bra DONE_CTA_%=;\n\t"
        "bra WAIT_CTA_%=;\n\t"
        "DONE_CTA_%=:\n\t"
        "}\n"
        :: "r"(mbar_s), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void mbarrier_wait_cluster(uint32_t mbar_s, uint32_t phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "WAIT_CLU_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
        "@p bra DONE_CLU_%=;\n\t"
        "bra WAIT_CLU_%=;\n\t"
        "DONE_CLU_%=:\n\t"
        "}\n"
        :: "r"(mbar_s), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t smem_s,
    const CUtensorMap* tma_desc,
    int32_t c0,
    int32_t c1,
    uint32_t mbar_s,
    uint64_t cache_hint
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(smem_s), "l"(tma_desc), "r"(c0), "r"(c1), "r"(mbar_s), "l"(cache_hint)
        : "memory"
    );
}

__device__ __forceinline__ void st_async_cluster_v4(
    uint32_t local_smem_s,
    float v0, float v1, float v2, float v3,
    uint32_t local_mbar_s,
    uint32_t peer_rank
) {
    const uint32_t remote_smem = mapa_shared_cluster(local_smem_s, peer_rank);
    const uint32_t remote_mbar = mapa_shared_cluster(local_mbar_s, peer_rank);
    const uint32_t b0 = __float_as_uint(v0);
    const uint32_t b1 = __float_as_uint(v1);
    const uint32_t b2 = __float_as_uint(v2);
    const uint32_t b3 = __float_as_uint(v3);
    asm volatile(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[%0], {%1, %2, %3, %4}, [%5];\n"
        :: "r"(remote_smem), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(remote_mbar)
        : "memory"
    );
}

__device__ __forceinline__ void st_async_cluster_v2(
    uint32_t local_smem_s,
    float v0, float v1,
    uint32_t local_mbar_s,
    uint32_t peer_rank
) {
    const uint32_t remote_smem = mapa_shared_cluster(local_smem_s, peer_rank);
    const uint32_t remote_mbar = mapa_shared_cluster(local_mbar_s, peer_rank);
    const uint32_t b0 = __float_as_uint(v0);
    const uint32_t b1 = __float_as_uint(v1);
    asm volatile(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 "
        "[%0], {%1, %2}, [%3];\n"
        :: "r"(remote_smem), "r"(b0), "r"(b1), "r"(remote_mbar)
        : "memory"
    );
}

// ============================================================================
// SM100/SM103a tcgen05 (UMMA + TMEM) PTX Helpers
// Verified bit-for-bit against CUTLASS mma_sm100_desc.hpp & vllm._tcgen05
// ============================================================================

template <int MMA_M, int MMA_N>
__device__ __forceinline__ constexpr uint32_t make_bf16_idesc() {
    // c_format=1 (F32) << 4, a_format=1 (BF16) << 7, b_format=1 (BF16) << 10,
    // a_major=0 (K-major), b_major=0 (K-major),
    // n_dim = (MMA_N >> 3) << 17, m_dim = (MMA_M >> 4) << 24
    return (1u << 4) | (1u << 7) | (1u << 10)
         | (static_cast<uint32_t>(MMA_N >> 3) << 17)
         | (static_cast<uint32_t>(MMA_M >> 4) << 24);
}

__device__ __forceinline__ uint64_t make_sdesc_128b(uint32_t smem_u32) {
    // K-major SWIZZLE_128B single atom (64 BF16 = 128 B):
    //   start_address = (smem_u32 >> 4) & 0x3FFF
    //   LBO = 0
    //   SBO = (8 * 128) >> 4 = 64  (bits [32..46))
    //   version = 1                (bits [46..48))
    //   layout_type = 2 (SWZ_128B) (bits [61..64))
    constexpr uint64_t BASE = (64ULL << 32) | (1ULL << 46) | (2ULL << 61);
    return BASE | static_cast<uint64_t>((smem_u32 >> 4) & 0x3FFFu);
}

template <int TMEM_COLS>
__device__ __forceinline__ void tcgen05_alloc_1sm(uint32_t tmem_slot_s) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :: "r"(tmem_slot_s), "n"(TMEM_COLS) : "memory"
    );
}

__device__ __forceinline__ void tcgen05_relinquish_alloc_permit_1sm() {
    asm volatile(
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n"
        ::: "memory"
    );
}

template <int TMEM_COLS>
__device__ __forceinline__ void tcgen05_dealloc_1sm(uint32_t tmem_base) {
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
        :: "r"(tmem_base), "n"(TMEM_COLS) : "memory"
    );
}

__device__ __forceinline__ void tcgen05_fence_before_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_after_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_mma_f16_1sm(
    uint32_t d_tmem,
    uint64_t a_desc,
    uint64_t b_desc,
    uint32_t idesc,
    uint32_t enable_d
) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(enable_d)
        : "memory"
    );
}

__device__ __forceinline__ void tcgen05_commit_1sm(uint32_t mbar_s) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
        :: "r"(mbar_s) : "memory"
    );
}

__device__ __forceinline__ void tcgen05_ld_16x256b_x1(
    uint32_t tmem_addr, float& r0, float& r1, float& r2, float& r3
) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3)
        : "r"(tmem_addr) : "memory"
    );
}

__device__ __forceinline__ void tcgen05_ld_16x128b_x1(
    uint32_t tmem_addr, float& r0, float& r1
) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x128b.x1.b32 {%0, %1}, [%2];\n"
        : "=f"(r0), "=f"(r1)
        : "r"(tmem_addr) : "memory"
    );
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x8(
    uint32_t tmem_addr,
    float& r0, float& r1, float& r2, float& r3,
    float& r4, float& r5, float& r6, float& r7
) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3),
          "=f"(r4), "=f"(r5), "=f"(r6), "=f"(r7)
        : "r"(tmem_addr) : "memory"
    );
}

// ============================================================================
// PART 1: 7-Warp (E=896, K=16) & 8-Warp (Generic E<=1024, K<=32)
//         Bit-Exact FP32 single_group_topk (1 CREDUX.MAX + VOTE.BALLOT, 1 BAR)
//
// Exact match to stock vllm::moe::single_group_topk_block_kernel:
//   - scoring_func == 1 (SIGMOID): score = 0.5f * tanhf(0.5f * logit) + 0.5f
//   - scoring_func == 0 (NONE):    score = logit
//   - !isfinite(logit) || !isfinite(bias) => score = 0.0f, choice = -INFINITY
//   - choice = score + bias; canonicalize -0.0f -> +0.0f
//   - Tie-break: smallest expert index wins (monotone lane-index invariant!)
//   - Renormalize: scale = routed_scaling_factor / (sum + 1e-20f)
//     (if all top-k invalid & renormalize: weight = 1.0f / topk, else 0.0f)
//   - is_padding[tok] == true => topk_weights = 0.0f, topk_ids = -1
// ============================================================================

constexpr uint32_t ORD_NEG_INF = 0x007fffffu;

__device__ __forceinline__ uint32_t fp32_to_sortable_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float exact_sigmoid_f32(float x) {
    return fmaf(tanhf(0.5f * x), 0.5f, 0.5f);
}

template <bool USE_SIGMOID>
__device__ __forceinline__ uint32_t compute_choice_and_score(
    float logit, float bias_val, float& score_out
) {
    if (!isfinite(logit) || !isfinite(bias_val)) {
        score_out = 0.0f;
        return ORD_NEG_INF;
    }
    const float s = USE_SIGMOID ? exact_sigmoid_f32(logit) : logit;
    score_out = s;
    const float c = s + bias_val;
    if (isnan(c)) {
        score_out = 0.0f;
        return ORD_NEG_INF;
    }
    return fp32_to_sortable_u32(c);
}

__device__ __forceinline__ void stable_cswap_desc(
    uint32_t& oa, float& sa, uint32_t& ja,
    uint32_t& ob, float& sb, uint32_t& jb
) {
    // Strictly `<` guarantees stability (equal keys preserve ascending original idx!)
    const bool sw = (oa < ob);
    const uint32_t noa = sw ? ob : oa;
    const uint32_t nob = sw ? oa : ob;
    const float    nsa = sw ? sb : sa;
    const float    nsb = sw ? sa : sb;
    const uint32_t nja = sw ? jb : ja;
    const uint32_t njb = sw ? ja : jb;
    oa = noa; ob = nob;
    sa = nsa; sb = nsb;
    ja = nja; jb = njb;
}

__device__ __forceinline__ void stable_sort4_desc(
    uint32_t& o0, float& s0, uint32_t& j0,
    uint32_t& o1, float& s1, uint32_t& j1,
    uint32_t& o2, float& s2, uint32_t& j2,
    uint32_t& o3, float& s3, uint32_t& j3
) {
    // 6-comparator adjacent-only odd-even transposition network (depth 4, 100% stable)
    stable_cswap_desc(o0, s0, j0, o1, s1, j1);
    stable_cswap_desc(o2, s2, j2, o3, s3, j3);
    stable_cswap_desc(o1, s1, j1, o2, s2, j2);
    stable_cswap_desc(o0, s0, j0, o1, s1, j1);
    stable_cswap_desc(o2, s2, j2, o3, s3, j3);
    stable_cswap_desc(o1, s1, j1, o2, s2, j2);
}

// Hot Kimi-K3.1-Pro specialization: E=896, K=16, 7 warps (224 threads), 1 BAR.SYNC!
// Every thread owns exactly 4 consecutive experts [4*tid .. 4*tid+3] (1x LDG.E.128).
// Monotone lane-index invariant => single CREDUX.MAX + VOTE.BALLOT + lowbit per round!
template <bool USE_SIGMOID>
__global__
__launch_bounds__(224, 4)
void single_group_topk_896_16_3e_kernel(
    const float* logits,
    const float* __restrict__ bias,
    const bool* is_padding,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_ids,
    int64_t num_tokens,
    bool renormalize,
    float routed_scaling_factor,
    int enable_pdl
) {
    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    if (tok >= num_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);  // 0..223
    const int warp_id = tid >> 5;                   // 0..6
    const int lane = tid & 31;                      // 0..31
    const int base_idx = tid << 2;                  // 0, 4, ..., 892

    // Step 0 (BEFORE ACQBULK): 100% coalesced 128-bit static bias prefetch!
    const float4 b4 = *reinterpret_cast<const float4*>(&bias[base_idx]);

    if (enable_pdl) {
        pdl_wait();
    }

    // Early fast-exit for padded rows
    if (is_padding != nullptr && is_padding[tok]) {
        if (tid < 16) {
            out_weights[tok * 16 + tid] = 0.0f;
            out_ids[tok * 16 + tid] = -1;
        }
        if (enable_pdl) {
            pdl_launch_dependents();
        }
        return;
    }

    // Step 1: 100% coalesced 128-bit logits load + branchless 4-way ILP exact sigmoid + stable 4-sort
    const float4 l4 = *reinterpret_cast<const float4*>(&logits[tok * 896 + base_idx]);

    const bool fin0 = isfinite(l4.x) && isfinite(b4.x);
    const bool fin1 = isfinite(l4.y) && isfinite(b4.y);
    const bool fin2 = isfinite(l4.z) && isfinite(b4.z);
    const bool fin3 = isfinite(l4.w) && isfinite(b4.w);

    const float x0 = fin0 ? l4.x : 0.0f;
    const float x1 = fin1 ? l4.y : 0.0f;
    const float x2 = fin2 ? l4.z : 0.0f;
    const float x3 = fin3 ? l4.w : 0.0f;

    float s0 = USE_SIGMOID ? exact_sigmoid_f32(x0) : x0;
    float s1 = USE_SIGMOID ? exact_sigmoid_f32(x1) : x1;
    float s2 = USE_SIGMOID ? exact_sigmoid_f32(x2) : x2;
    float s3 = USE_SIGMOID ? exact_sigmoid_f32(x3) : x3;

    s0 = fin0 ? s0 : 0.0f;
    s1 = fin1 ? s1 : 0.0f;
    s2 = fin2 ? s2 : 0.0f;
    s3 = fin3 ? s3 : 0.0f;

    uint32_t o0 = fin0 ? fp32_to_sortable_u32(s0 + b4.x) : ORD_NEG_INF;
    uint32_t o1 = fin1 ? fp32_to_sortable_u32(s1 + b4.y) : ORD_NEG_INF;
    uint32_t o2 = fin2 ? fp32_to_sortable_u32(s2 + b4.z) : ORD_NEG_INF;
    uint32_t o3 = fin3 ? fp32_to_sortable_u32(s3 + b4.w) : ORD_NEG_INF;

    uint32_t j0 = 0u, j1 = 1u, j2 = 2u, j3 = 3u;
    stable_sort4_desc(o0, s0, j0, o1, s1, j1, o2, s2, j2, o3, s3, j3);
    uint32_t sub_order = j0 | (j1 << 2) | (j2 << 4) | (j3 << 6);

    // Compact 1,408 B static SMEM (6.2x smaller than stock's 8,704 B)
    __shared__ __align__(16) uint32_t smem_ord[112];
    __shared__ __align__(16) int32_t  smem_idx[112];
    __shared__ __align__(16) float    smem_score[112];
    __shared__ __align__(16) int32_t  smem_win_slot[16];

    // Step 2: 16 rounds of single CREDUX.MAX + VOTE.BALLOT + lowbit per warp!
    // Rolled (#pragma unroll 1) to stay tiny inside L0 I-cache (~2 KB total SASS).
    const uint32_t lane_bit = 1u << lane;
    const int warp_out_base = warp_id << 4;  // warp_id * 16

    #pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        const uint32_t max_o = __reduce_max_sync(0xFFFFFFFFu, o0);
        const uint32_t tie = __ballot_sync(0xFFFFFFFFu, o0 == max_o);
        const uint32_t lowbit = tie & (0u - tie);
        const bool is_win = (lowbit == lane_bit);
        if (is_win) {
            const int slot = warp_out_base + k;
            smem_ord[slot] = max_o;
            smem_idx[slot] = base_idx + static_cast<int>(sub_order & 3u);
            smem_score[slot] = s0;
        }
        o0 = is_win ? o1 : o0;
        o1 = is_win ? o2 : o1;
        o2 = is_win ? o3 : o2;
        o3 = is_win ? 0u : o3;
        s0 = is_win ? s1 : s0;
        s1 = is_win ? s2 : s1;
        s2 = is_win ? s3 : s2;
        sub_order = is_win ? (sub_order >> 2) : sub_order;
    }

    // ONE SINGLE BAR.SYNC across the 7 warps!
    __syncthreads();

    // Warps 1..6 exit immediately; Warp 0 merges 7 x 16 = 112 pre-sorted candidates!
    if (warp_id != 0) return;

    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    int cur_slot = lane << 2;
    if (lane < 28) {
        const uint4 v = *reinterpret_cast<const uint4*>(&smem_ord[cur_slot]);
        m0 = v.x; m1 = v.y; m2 = v.z; m3 = v.w;
    }

    #pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        const uint32_t max_o = __reduce_max_sync(0xFFFFFFFFu, m0);
        const uint32_t tie = __ballot_sync(0xFFFFFFFFu, m0 == max_o);
        const uint32_t lowbit = tie & (0u - tie);
        const bool is_win = (lowbit == lane_bit);
        if (is_win) {
            smem_win_slot[k] = cur_slot;
        }
        cur_slot += is_win ? 1 : 0;
        m0 = is_win ? m1 : m0;
        m1 = is_win ? m2 : m1;
        m2 = is_win ? m3 : m2;
        m3 = is_win ? 0u : m3;
    }
    __syncwarp();

    // Step 4: Lanes 0..15 fetch winning (ord, idx, score) from SMEM, renorm & store!
    int win_idx = 0;
    bool is_valid = false;
    float my_score = 0.0f;
    if (lane < 16) {
        const int ws = smem_win_slot[lane];
        const uint32_t win_ord = smem_ord[ws];
        win_idx = smem_idx[ws];
        is_valid = (win_ord > ORD_NEG_INF);
        my_score = is_valid ? smem_score[ws] : 0.0f;
    }

    // Exact bit-identical warp butterfly sum matching stock SASS
    float sum = my_score;
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 16);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);

    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, is_valid);

    if (lane < 16) {
        float w_out = 0.0f;
        if (valid_mask == 0u) {
            w_out = renormalize ? (1.0f / 16.0f) : 0.0f;
        } else if (is_valid) {
            const float scale = renormalize
                ? (routed_scaling_factor / (sum + 1e-20f))
                : routed_scaling_factor;
            w_out = my_score * scale;
        }
        out_weights[tok * 16 + lane] = w_out;
        out_ids[tok * 16 + lane] = win_idx;
    }

    if (enable_pdl) {
        pdl_launch_dependents();
    }
}

// Generic 8-warp (256 threads) kernel for any 1 <= E <= 1024, 1 <= K <= 32
template <bool USE_SIGMOID>
__global__
__launch_bounds__(256, 4)
void single_group_topk_generic_3e_kernel(
    const float* logits,
    const float* __restrict__ bias,
    const bool* is_padding,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_ids,
    int64_t num_tokens,
    int num_experts,
    int topk,
    bool renormalize,
    float routed_scaling_factor,
    int enable_pdl
) {
    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    if (tok >= num_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);  // 0..255
    const int warp_id = tid >> 5;                   // 0..7
    const int lane = tid & 31;                      // 0..31
    const int base_idx = tid << 2;                  // 0, 4, ..., 1020

    // Prefetch static bias before ACQBULK
    float bv[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = base_idx + j;
        bv[j] = (e < num_experts) ? bias[e] : 0.0f;
    }

    if (enable_pdl) {
        pdl_wait();
    }

    if (is_padding != nullptr && is_padding[tok]) {
        if (tid < topk) {
            out_weights[tok * topk + tid] = 0.0f;
            out_ids[tok * topk + tid] = -1;
        }
        if (enable_pdl) {
            pdl_launch_dependents();
        }
        return;
    }

    const float* tok_logits = logits + tok * num_experts;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t o0 = (base_idx + 0 < num_experts) ? compute_choice_and_score<USE_SIGMOID>(tok_logits[base_idx + 0], bv[0], s0) : 0u;
    uint32_t o1 = (base_idx + 1 < num_experts) ? compute_choice_and_score<USE_SIGMOID>(tok_logits[base_idx + 1], bv[1], s1) : 0u;
    uint32_t o2 = (base_idx + 2 < num_experts) ? compute_choice_and_score<USE_SIGMOID>(tok_logits[base_idx + 2], bv[2], s2) : 0u;
    uint32_t o3 = (base_idx + 3 < num_experts) ? compute_choice_and_score<USE_SIGMOID>(tok_logits[base_idx + 3], bv[3], s3) : 0u;

    uint32_t j0 = 0u, j1 = 1u, j2 = 2u, j3 = 3u;
    stable_sort4_desc(o0, s0, j0, o1, s1, j1, o2, s2, j2, o3, s3, j3);
    uint32_t sub_order = j0 | (j1 << 2) | (j2 << 4) | (j3 << 6);

    __shared__ __align__(16) uint32_t smem_ord[256];
    __shared__ __align__(16) int32_t  smem_idx[256];
    __shared__ __align__(16) float    smem_score[256];
    __shared__ __align__(16) int32_t  smem_win_slot[32];

    const uint32_t lane_bit = 1u << lane;
    const int warp_stride = (topk <= 16) ? 16 : 32;
    const int warp_out_base = warp_id * warp_stride;

    // Zero unused tail slots in this warp's SMEM slice
    if (lane >= topk && lane < warp_stride) {
        smem_ord[warp_out_base + lane] = 0u;
    }

    #pragma unroll 1
    for (int k = 0; k < topk; ++k) {
        const uint32_t max_o = __reduce_max_sync(0xFFFFFFFFu, o0);
        const uint32_t tie = __ballot_sync(0xFFFFFFFFu, o0 == max_o);
        const uint32_t lowbit = tie & (0u - tie);
        const bool is_win = (lowbit == lane_bit);
        if (is_win) {
            const int slot = warp_out_base + k;
            smem_ord[slot] = max_o;
            smem_idx[slot] = base_idx + static_cast<int>(sub_order & 3u);
            smem_score[slot] = s0;
        }
        o0 = is_win ? o1 : o0;
        o1 = is_win ? o2 : o1;
        o2 = is_win ? o3 : o2;
        o3 = is_win ? 0u : o3;
        s0 = is_win ? s1 : s0;
        s1 = is_win ? s2 : s1;
        s2 = is_win ? s3 : s2;
        sub_order = is_win ? (sub_order >> 2) : sub_order;
    }

    __syncthreads();
    if (warp_id != 0) return;

    if (topk <= 16) {
        int cur_slot = lane << 2;
        const uint4 v = *reinterpret_cast<const uint4*>(&smem_ord[cur_slot]);
        uint32_t m0 = v.x, m1 = v.y, m2 = v.z, m3 = v.w;
        #pragma unroll 1
        for (int k = 0; k < topk; ++k) {
            const uint32_t max_o = __reduce_max_sync(0xFFFFFFFFu, m0);
            const uint32_t tie = __ballot_sync(0xFFFFFFFFu, m0 == max_o);
            const uint32_t lowbit = tie & (0u - tie);
            const bool is_win = (lowbit == lane_bit);
            if (is_win) smem_win_slot[k] = cur_slot;
            cur_slot += is_win ? 1 : 0;
            m0 = is_win ? m1 : m0;
            m1 = is_win ? m2 : m1;
            m2 = is_win ? m3 : m2;
            m3 = is_win ? 0u : m3;
        }
    } else {
        int cur_slot = lane << 3;
        const uint4 va = *reinterpret_cast<const uint4*>(&smem_ord[cur_slot]);
        const uint4 vb = *reinterpret_cast<const uint4*>(&smem_ord[cur_slot + 4]);
        uint32_t m0 = va.x, m1 = va.y, m2 = va.z, m3 = va.w;
        uint32_t m4 = vb.x, m5 = vb.y, m6 = vb.z, m7 = vb.w;
        #pragma unroll 1
        for (int k = 0; k < topk; ++k) {
            const uint32_t max_o = __reduce_max_sync(0xFFFFFFFFu, m0);
            const uint32_t tie = __ballot_sync(0xFFFFFFFFu, m0 == max_o);
            const uint32_t lowbit = tie & (0u - tie);
            const bool is_win = (lowbit == lane_bit);
            if (is_win) smem_win_slot[k] = cur_slot;
            cur_slot += is_win ? 1 : 0;
            m0 = is_win ? m1 : m0;
            m1 = is_win ? m2 : m1;
            m2 = is_win ? m3 : m2;
            m3 = is_win ? m4 : m3;
            m4 = is_win ? m5 : m4;
            m5 = is_win ? m6 : m5;
            m6 = is_win ? m7 : m6;
            m7 = is_win ? 0u : m7;
        }
    }
    __syncwarp();

    int win_idx = 0;
    bool is_valid = false;
    float my_score = 0.0f;
    if (lane < topk) {
        const int ws = smem_win_slot[lane];
        const uint32_t win_ord = smem_ord[ws];
        win_idx = smem_idx[ws];
        is_valid = (win_ord > ORD_NEG_INF);
        my_score = is_valid ? smem_score[ws] : 0.0f;
    }

    float sum = my_score;
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 16);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);

    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, is_valid);

    if (lane < topk) {
        float w_out = 0.0f;
        if (valid_mask == 0u) {
            w_out = renormalize ? (1.0f / static_cast<float>(topk)) : 0.0f;
        } else if (is_valid) {
            const float scale = renormalize
                ? (routed_scaling_factor / (sum + 1e-20f))
                : routed_scaling_factor;
            w_out = my_score * scale;
        }
        out_weights[tok * topk + lane] = w_out;
        out_ids[tok * topk + lane] = win_idx;
    }

    if (enable_pdl) {
        pdl_launch_dependents();
    }
}

// ============================================================================
// PART 2: Native SM103a tcgen05.mma (UMMA) + 2D TMA + Symmetric Reduce-Scatter
//         Cluster-DSMEM BF16xBF16->FP32 MoE Router GEMM
//
// Computes Y[M, N] (FP32) = X[M, K] (BF16) @ W[N, K]^T (BF16).
//   - SWAP == false: A = X[M, K] (MMA_M), B = W[N, K] (MMA_N)
//                    Grid = (ceil(M/MMA_M), ceil(N/MMA_N), SPLIT_K)
//   - SWAP == true:  A = W[N, K] (MMA_M), B = X[M, K] (MMA_N)
//                    Grid = (ceil(N/MMA_M), ceil(M/MMA_N), SPLIT_K)
//
// Warp Specialization (256 threads = 8 warps):
//   - Warp 0: W TMA producer (NO ACQBULK -> prefetches W before producer finishes!)
//   - Warp 1: X TMA producer (ACQBULK first -> loads X strictly after producer!)
//   - Warp 2: tcgen05.alloc + tcgen05.mma.cta_group::1.kind::f16 + tcgen05.dealloc
//   - Warp 3: idle (exits immediately after CTA mbarrier init sync)
//   - Warps 4..7 (aligned warpgroup 1, 128 threads):
//             cluster_wait (hidden behind TMA+MMA) -> tcgen05.ld ->
//             st.async.shared::cluster reduce-scatter (or rank-0 gather) ->
//             coalesced STG -> PREEXIT
// ============================================================================

__host__ __device__ constexpr uint32_t align_up_u32(uint32_t x, uint32_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

template <bool SWAP, int MMA_M, int MMA_N, int BK, int STAGES, int SPLIT_K, bool SYM_RS>
struct RouterGemmLayout {
    static constexpr int TMEM_COLS = (MMA_N <= 32) ? 32 : 64;
    static constexpr uint32_t STAGE_A_BYTES = MMA_M * BK * 2;
    static constexpr uint32_t STAGE_B_BYTES = MMA_N * BK * 2;
    static constexpr uint32_t ALL_A_BYTES = STAGES * STAGE_A_BYTES;
    static constexpr uint32_t ALL_B_BYTES = STAGES * STAGE_B_BYTES;

    // Floats sent per epilogue thread per remote peer:
    //   - SYM_RS: total tile floats = MMA_M * MMA_N; split across SPLIT_K ranks
    //             and 128 epilogue threads => (MMA_M * MMA_N) / (SPLIT_K * 128)
    //   - Flat rank-0 gather (!SYM_RS): all (MMA_M * MMA_N) / 128 floats per peer
    static constexpr int FLOATS_PER_THR_PEER = (SPLIT_K == 1)
        ? 0
        : (SYM_RS ? ((MMA_M * MMA_N) / (SPLIT_K * 128))
                  : ((MMA_M * MMA_N) / 128));
    static constexpr uint32_t CHUNK_BYTES = 128u * FLOATS_PER_THR_PEER * 4u;
    static constexpr uint32_t MAILBOX_BYTES = (SPLIT_K > 1)
        ? static_cast<uint32_t>(SPLIT_K - 1) * CHUNK_BYTES
        : 0u;

    static constexpr uint32_t OFF_A = 0u;
    static constexpr uint32_t OFF_B = align_up_u32(OFF_A + ALL_A_BYTES, 1024u);
    static constexpr uint32_t OFF_MAILBOX = align_up_u32(OFF_B + ALL_B_BYTES, 128u);
    static constexpr uint32_t OFF_MBAR = align_up_u32(OFF_MAILBOX + MAILBOX_BYTES, 8u);
    // Barriers: STAGES*(a_full + b_full + empty) + mma_done + tmem_alloc + tmem_free + reduce
    static constexpr uint32_t NUM_MBARS = 3u * STAGES + 4u;
    static constexpr uint32_t OFF_TMEM_SLOT = OFF_MBAR + NUM_MBARS * 8u;
    static constexpr uint32_t RAW_BYTES = align_up_u32(OFF_TMEM_SLOT + 4u, 128u);
    // +1024B slack so runtime 1024B alignment of dynamic SMEM base is always in-bounds
    static constexpr uint32_t DYNAMIC_SMEM_BYTES = RAW_BYTES + 1024u;
};

template <bool SWAP, int MMA_M, int MMA_N, int BK, int STAGES, int SPLIT_K, bool SYM_RS>
__global__
__launch_bounds__(256, 1)
__cluster_dims__(1, 1, SPLIT_K)
void router_gemm_tcgen05_3e_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    float* __restrict__ Y,
    int M,
    int N,
    int K,
    int enable_pdl
) {
    using L = RouterGemmLayout<SWAP, MMA_M, MMA_N, BK, STAGES, SPLIT_K, SYM_RS>;
    static_assert(MMA_M == 64 || MMA_M == 128, "MMA_M must be 64 or 128");
    static_assert(BK == 64 || BK == 128, "BK must be 64 or 128");
    static_assert(L::DYNAMIC_SMEM_BYTES <= 232448u, "SMEM exceeds SM103a 232448B capacity");

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_raw_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t smem_base = align_up_u32(smem_raw_u32, 1024u);

    const uint32_t sA_base = smem_base + L::OFF_A;
    const uint32_t sB_base = smem_base + L::OFF_B;
    const uint32_t mailbox_s = smem_base + L::OFF_MAILBOX;
    const uint32_t mbar_base = smem_base + L::OFF_MBAR;
    const uint32_t bar_a_full_s  = mbar_base + 0u * STAGES * 8u;
    const uint32_t bar_b_full_s  = mbar_base + 1u * STAGES * 8u;
    const uint32_t bar_empty_s   = mbar_base + 2u * STAGES * 8u;
    const uint32_t bar_mma_done  = mbar_base + (3u * STAGES + 0u) * 8u;
    const uint32_t bar_tmem_alloc = mbar_base + (3u * STAGES + 1u) * 8u;
    const uint32_t bar_tmem_free  = mbar_base + (3u * STAGES + 2u) * 8u;
    const uint32_t bar_reduce    = mbar_base + (3u * STAGES + 3u) * 8u;
    const uint32_t tmem_slot_s   = smem_base + L::OFF_TMEM_SLOT;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int a_row_block = static_cast<int>(blockIdx.x) * MMA_M;
    const int b_row_block = static_cast<int>(blockIdx.y) * MMA_N;
    const int m_block = SWAP ? b_row_block : a_row_block;
    const int n_block = SWAP ? a_row_block : b_row_block;
    const uint32_t split_rank = (SPLIT_K > 1) ? cluster_cta_rank() : 0u;

    const int total_k_tiles = K / BK;
    const int k_tile_start = (total_k_tiles * static_cast<int>(split_rank)) / SPLIT_K;
    const int k_tile_end   = (total_k_tiles * static_cast<int>(split_rank + 1)) / SPLIT_K;
    const int num_k_tiles  = k_tile_end - k_tile_start;

    // Prologue: initialize all mbarriers once on warp 0 elected thread
    if (warp_id == 0 && elect_one_sync()) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(bar_a_full_s + s * 8u, 1u);
            mbarrier_init(bar_b_full_s + s * 8u, 1u);
            mbarrier_init(bar_empty_s  + s * 8u, 1u);
        }
        mbarrier_init(bar_mma_done,   1u);
        mbarrier_init(bar_tmem_alloc, 1u);
        mbarrier_init(bar_tmem_free,  128u);
        if constexpr (SPLIT_K > 1) {
            mbarrier_init(bar_reduce, 1u);
        }
    }
    mbarrier_init_fence_cluster();
    if constexpr (SPLIT_K > 1) {
        // Publish bar_reduce to peers; cluster_wait is deferred to Warps 4..7!
        cluster_arrive_relaxed();
    }
    __syncthreads();

    // ========================================================================
    // Warp 0: Static Weight W TMA Producer (STRICTLY BEFORE ACQBULK!)
    // ========================================================================
    if (warp_id == 0) {
        if (elect_one_sync()) {
            constexpr uint32_t W_ROWS = SWAP ? MMA_M : MMA_N;
            constexpr uint32_t W_STAGE_BYTES = SWAP ? L::STAGE_A_BYTES : L::STAGE_B_BYTES;
            const uint32_t sW_base = SWAP ? sA_base : sB_base;
            const uint32_t bar_w_full = SWAP ? bar_a_full_s : bar_b_full_s;
            const CUtensorMap* tma_w = SWAP ? &tma_a : &tma_b;
            const int w_row_block = n_block;

            uint32_t empty_phase = 1u;
            int stage = 0;
            #pragma unroll 1
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                mbarrier_wait_cta(bar_empty_s + stage * 8u, empty_phase);
                const uint32_t mbar = bar_w_full + stage * 8u;
                mbarrier_arrive_expect_tx(mbar, W_STAGE_BYTES);
                const uint32_t dst_stage = sW_base + stage * W_STAGE_BYTES;
                const int k_base = (k_tile_start + kt) * BK;
                #pragma unroll
                for (int atom = 0; atom < BK / 64; ++atom) {
                    tma_load_2d(
                        dst_stage + atom * W_ROWS * 128u,
                        tma_w,
                        k_base + atom * 64,
                        w_row_block,
                        mbar,
                        TMA_CACHE_EVICT_FIRST
                    );
                }
                ++stage;
                if (stage == STAGES) {
                    stage = 0;
                    empty_phase ^= 1u;
                }
            }
        }
        return;
    }

    // ========================================================================
    // Warp 1: Activation X TMA Producer (STRICTLY AFTER ACQBULK!)
    // ========================================================================
    if (warp_id == 1) {
        if (enable_pdl) {
            pdl_wait();
        }
        if (elect_one_sync()) {
            constexpr uint32_t X_ROWS = SWAP ? MMA_N : MMA_M;
            constexpr uint32_t X_STAGE_BYTES = SWAP ? L::STAGE_B_BYTES : L::STAGE_A_BYTES;
            const uint32_t sX_base = SWAP ? sB_base : sA_base;
            const uint32_t bar_x_full = SWAP ? bar_b_full_s : bar_a_full_s;
            const CUtensorMap* tma_x = SWAP ? &tma_b : &tma_a;
            const int x_row_block = m_block;

            uint32_t empty_phase = 1u;
            int stage = 0;
            #pragma unroll 1
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                mbarrier_wait_cta(bar_empty_s + stage * 8u, empty_phase);
                const uint32_t mbar = bar_x_full + stage * 8u;
                mbarrier_arrive_expect_tx(mbar, X_STAGE_BYTES);
                const uint32_t dst_stage = sX_base + stage * X_STAGE_BYTES;
                const int k_base = (k_tile_start + kt) * BK;
                #pragma unroll
                for (int atom = 0; atom < BK / 64; ++atom) {
                    tma_load_2d(
                        dst_stage + atom * X_ROWS * 128u,
                        tma_x,
                        k_base + atom * 64,
                        x_row_block,
                        mbar,
                        TMA_CACHE_EVICT_LAST
                    );
                }
                ++stage;
                if (stage == STAGES) {
                    stage = 0;
                    empty_phase ^= 1u;
                }
            }
        }
        return;
    }

    // ========================================================================
    // Warp 2: tcgen05.mma Consumer (UMMA + TMEM lifecycle)
    // ========================================================================
    if (warp_id == 2) {
        tcgen05_alloc_1sm<L::TMEM_COLS>(tmem_slot_s);
        tcgen05_relinquish_alloc_permit_1sm();
        tcgen05_fence_before_sync();

        uint32_t tmem_base = 0u;
        asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(tmem_base) : "r"(tmem_slot_s));

        if (elect_one_sync()) {
            mbarrier_arrive(bar_tmem_alloc);

            constexpr uint32_t idesc = make_bf16_idesc<MMA_M, MMA_N>();
            uint32_t full_phase = 0u;
            int stage = 0;

            #pragma unroll 1
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                mbarrier_wait_cta(bar_a_full_s + stage * 8u, full_phase);
                mbarrier_wait_cta(bar_b_full_s + stage * 8u, full_phase);
                tcgen05_fence_after_sync();

                const uint32_t a_stage_s = sA_base + stage * L::STAGE_A_BYTES;
                const uint32_t b_stage_s = sB_base + stage * L::STAGE_B_BYTES;
                #pragma unroll
                for (int atom = 0; atom < BK / 64; ++atom) {
                    const uint64_t a_desc = make_sdesc_128b(a_stage_s + atom * MMA_M * 128u);
                    const uint64_t b_desc = make_sdesc_128b(b_stage_s + atom * MMA_N * 128u);
                    #pragma unroll
                    for (int ki = 0; ki < 4; ++ki) {
                        const uint32_t enable_d = (kt > 0 || atom > 0 || ki > 0) ? 1u : 0u;
                        tcgen05_mma_f16_1sm(
                            tmem_base,
                            a_desc + static_cast<uint64_t>(ki * 2),
                            b_desc + static_cast<uint64_t>(ki * 2),
                            idesc,
                            enable_d
                        );
                    }
                }
                tcgen05_commit_1sm(bar_empty_s + stage * 8u);

                ++stage;
                if (stage == STAGES) {
                    stage = 0;
                    full_phase ^= 1u;
                }
            }

            tcgen05_commit_1sm(bar_mma_done);
            mbarrier_wait_cta(bar_tmem_free, 0u);
        }
        __syncwarp();
        tcgen05_fence_after_sync();
        tcgen05_dealloc_1sm<L::TMEM_COLS>(tmem_base);
        return;
    }

    // Warp 3 is idle (frees warp slot while keeping Warps 4..7 warpgroup-aligned)
    if (warp_id == 3) {
        return;
    }

    // ========================================================================
    // Warps 4..7 (Aligned Warpgroup 1): TMEM Load + Cluster-DSMEM Reduce + STG
    // ========================================================================
    const int ew = warp_id - 4;       // 0..3
    const int epi_tid = tid - 128;    // 0..127

    mbarrier_wait_cta(bar_tmem_alloc, 0u);
    uint32_t tmem_base = 0u;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(tmem_base) : "r"(tmem_slot_s));

    if constexpr (SPLIT_K > 1) {
        // Completely overlapped with TMA + tcgen05.mma K-loop!
        cluster_wait();
        if (SYM_RS || split_rank == 0u) {
            if (epi_tid == 0) {
                mbarrier_arrive_expect_tx(bar_reduce, L::MAILBOX_BYTES);
            }
        }
    }

    mbarrier_wait_cta(bar_mma_done, 0u);
    tcgen05_fence_after_sync();

    const uint32_t tmem_warp_base = tmem_base + (static_cast<uint32_t>(ew * 32) << 16);

    // ------------------------------------------------------------------------
    // Epilogue Case A: MMA_M == 128, MMA_N == 64, !SWAP (M = 65..512 + fallback)
    //   Each thread owns 1 full row (m = m_block + ew*32 + lane) and SLICE_N cols!
    // ------------------------------------------------------------------------
    if constexpr (!SWAP && MMA_M == 128 && MMA_N == 64) {
        constexpr int SLICE_N = MMA_N / SPLIT_K;  // 8 (SK=8), 16 (SK=4), 32 (SK=2), 64 (SK=1)
        static_assert(SLICE_N % 8 == 0, "SLICE_N must be a multiple of 8");
        float acc[SLICE_N];

        if constexpr (SPLIT_K == 1) {
            #pragma unroll
            for (int c = 0; c < SLICE_N; c += 8) {
                tcgen05_ld_32x32b_x8(
                    tmem_warp_base + static_cast<uint32_t>(c),
                    acc[c + 0], acc[c + 1], acc[c + 2], acc[c + 3],
                    acc[c + 4], acc[c + 5], acc[c + 6], acc[c + 7]
                );
            }
            tcgen05_wait_ld();
            tcgen05_fence_before_sync();
            mbarrier_arrive(bar_tmem_free);
        } else {
            // Symmetric Reduce-Scatter across SPLIT_K ranks!
            // Batch all 8 LDTM.x8 back-to-back -> 1 wait::ld -> instant TMEM release -> STAS.128!
            float all_vals[64];
            if (num_k_tiles > 0) {
                #pragma unroll
                for (int c = 0; c < 64; c += 8) {
                    tcgen05_ld_32x32b_x8(
                        tmem_warp_base + static_cast<uint32_t>(c),
                        all_vals[c + 0], all_vals[c + 1], all_vals[c + 2], all_vals[c + 3],
                        all_vals[c + 4], all_vals[c + 5], all_vals[c + 6], all_vals[c + 7]
                    );
                }
                tcgen05_wait_ld();
            } else {
                #pragma unroll
                for (int c = 0; c < 64; ++c) all_vals[c] = 0.0f;
            }
            tcgen05_fence_before_sync();
            mbarrier_arrive(bar_tmem_free);

            #pragma unroll
            for (int r = 0; r < SPLIT_K; ++r) {
                if (r == static_cast<int>(split_rank)) {
                    #pragma unroll
                    for (int c = 0; c < SLICE_N; ++c) acc[c] = all_vals[r * SLICE_N + c];
                } else {
                    const int peer_slot = (static_cast<int>(split_rank) < r)
                        ? static_cast<int>(split_rank)
                        : (static_cast<int>(split_rank) - 1);
                    const uint32_t peer_base = mailbox_s
                        + static_cast<uint32_t>((peer_slot * 128 + epi_tid) * SLICE_N * 4);
                    #pragma unroll
                    for (int c = 0; c < SLICE_N; c += 4) {
                        st_async_cluster_v4(
                            peer_base + static_cast<uint32_t>(c * 4),
                            all_vals[r * SLICE_N + c + 0],
                            all_vals[r * SLICE_N + c + 1],
                            all_vals[r * SLICE_N + c + 2],
                            all_vals[r * SLICE_N + c + 3],
                            bar_reduce,
                            static_cast<uint32_t>(r)
                        );
                    }
                }
            }

            mbarrier_wait_cluster(bar_reduce, 0u);
            const float* mb = reinterpret_cast<const float*>(smem_raw + (mailbox_s - smem_raw_u32));
            #pragma unroll
            for (int p = 0; p < SPLIT_K - 1; ++p) {
                const float* p_ptr = mb + (p * 128 + epi_tid) * SLICE_N;
                #pragma unroll
                for (int c = 0; c < SLICE_N; c += 4) {
                    const float4 v = *reinterpret_cast<const float4*>(p_ptr + c);
                    acc[c + 0] += v.x;
                    acc[c + 1] += v.y;
                    acc[c + 2] += v.z;
                    acc[c + 3] += v.w;
                }
            }
        }

        // 100% coalesced STG.E.128 (float4) along N
        const int row_g = m_block + epi_tid;
        if (row_g < M) {
            const int col_base = n_block + static_cast<int>(split_rank) * SLICE_N;
            float* row_out = Y + static_cast<int64_t>(row_g) * N + col_base;
            #pragma unroll
            for (int c = 0; c < SLICE_N; c += 4) {
                if (col_base + c < N) {
                    *reinterpret_cast<float4*>(row_out + c) =
                        make_float4(acc[c + 0], acc[c + 1], acc[c + 2], acc[c + 3]);
                }
            }
        }
    }
    // ------------------------------------------------------------------------
    // Epilogue Case B: MMA_M == 64, MMA_N == 64, !SWAP (C64 HOT + SK=1 fallback)
    //   16x256b.x1: each thread holds (v0,v1) at m0 and (v2,v3) at m0+8,
    //               at columns col_base + 2*t0 + {0, 1} => aligned STG.E.64!
    // ------------------------------------------------------------------------
    else if constexpr (!SWAP && MMA_M == 64 && MMA_N == 64) {
        const int t0 = lane & 3;   // 0..3 -> col pair 2*t0, 2*t0+1
        const int t1 = lane >> 2;  // 0..7 -> rows 16*ew + t1 and 16*ew + t1 + 8
        const int m0 = m_block + ew * 16 + t1;
        const int m1 = m0 + 8;

        if constexpr (SPLIT_K == 1) {
            float acc[32];  // 8 slices x 4 floats
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                tcgen05_ld_16x256b_x1(
                    tmem_warp_base + static_cast<uint32_t>(s * 8),
                    acc[s * 4 + 0], acc[s * 4 + 1], acc[s * 4 + 2], acc[s * 4 + 3]
                );
            }
            tcgen05_wait_ld();
            tcgen05_fence_before_sync();
            mbarrier_arrive(bar_tmem_free);

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int col_g = n_block + s * 8 + t0 * 2;
                if (col_g < N) {
                    if (m0 < M) {
                        *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(m0) * N + col_g]) =
                            make_float2(acc[s * 4 + 0], acc[s * 4 + 1]);
                    }
                    if (m1 < M) {
                        *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(m1) * N + col_g]) =
                            make_float2(acc[s * 4 + 2], acc[s * 4 + 3]);
                    }
                }
            }
        } else {
            // SPLIT_K == 8 Symmetric Reduce-Scatter:
            // Batch all 8 LDTM.16dp256bit back-to-back -> 1 wait::ld -> instant TMEM release -> 7x STAS.128!
            static_assert(SPLIT_K == 8 && SYM_RS, "Expected SPLIT_K=8 SYM_RS for 64x64");
            float vals[8][4];
            if (num_k_tiles > 0) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    tcgen05_ld_16x256b_x1(
                        tmem_warp_base + static_cast<uint32_t>(r * 8),
                        vals[r][0], vals[r][1], vals[r][2], vals[r][3]
                    );
                }
                tcgen05_wait_ld();
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    vals[r][0] = 0.0f; vals[r][1] = 0.0f; vals[r][2] = 0.0f; vals[r][3] = 0.0f;
                }
            }
            tcgen05_fence_before_sync();
            mbarrier_arrive(bar_tmem_free);

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r == static_cast<int>(split_rank)) {
                    acc0 = vals[r][0]; acc1 = vals[r][1]; acc2 = vals[r][2]; acc3 = vals[r][3];
                } else {
                    const int peer_slot = (static_cast<int>(split_rank) < r)
                        ? static_cast<int>(split_rank)
                        : (static_cast<int>(split_rank) - 1);
                    const uint32_t dst_s = mailbox_s
                        + static_cast<uint32_t>((peer_slot * 128 + epi_tid) * 16);
                    st_async_cluster_v4(
                        dst_s, vals[r][0], vals[r][1], vals[r][2], vals[r][3],
                        bar_reduce, static_cast<uint32_t>(r)
                    );
                }
            }

            mbarrier_wait_cluster(bar_reduce, 0u);
            const float4* mb4 = reinterpret_cast<const float4*>(smem_raw + (mailbox_s - smem_raw_u32));
            #pragma unroll
            for (int p = 0; p < 7; ++p) {
                const float4 v = mb4[p * 128 + epi_tid];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }

            const int col_g = n_block + static_cast<int>(split_rank) * 8 + t0 * 2;
            if (col_g < N) {
                if (m0 < M) {
                    *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(m0) * N + col_g]) =
                        make_float2(acc0, acc1);
                }
                if (m1 < M) {
                    *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(m1) * N + col_g]) =
                        make_float2(acc2, acc3);
                }
            }
        }
    }
    // ------------------------------------------------------------------------
    // Epilogue Case C: SWAP == true, MMA_M == 64 (N), MMA_N == 32 (M), SK == 8
    //   Symmetric Reduce-Scatter with 16x128b.x1 + st.async.v2.b32 (7 KB mailbox!)
    // ------------------------------------------------------------------------
    else if constexpr (SWAP && MMA_M == 64 && MMA_N == 32 && SPLIT_K == 8 && SYM_RS) {
        const int t0 = lane & 3;   // 0..3 -> m_local inside 4-col slice
        const int t1 = lane >> 2;  // 0..7 -> n0 = n_block + ew*16 + t1, n1 = n0 + 8
        const int n0 = n_block + ew * 16 + t1;
        const int n1 = n0 + 8;

        float vals[8][2];
        if (num_k_tiles > 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                tcgen05_ld_16x128b_x1(
                    tmem_warp_base + static_cast<uint32_t>(r * 4),
                    vals[r][0], vals[r][1]
                );
            }
            tcgen05_wait_ld();
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) { vals[r][0] = 0.0f; vals[r][1] = 0.0f; }
        }
        tcgen05_fence_before_sync();
        mbarrier_arrive(bar_tmem_free);

        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r == static_cast<int>(split_rank)) {
                acc0 = vals[r][0]; acc1 = vals[r][1];
            } else {
                const int peer_slot = (static_cast<int>(split_rank) < r)
                    ? static_cast<int>(split_rank)
                    : (static_cast<int>(split_rank) - 1);
                const uint32_t dst_s = mailbox_s
                    + static_cast<uint32_t>((peer_slot * 128 + epi_tid) * 8);
                st_async_cluster_v2(
                    dst_s, vals[r][0], vals[r][1], bar_reduce, static_cast<uint32_t>(r)
                );
            }
        }

        mbarrier_wait_cluster(bar_reduce, 0u);
        const float2* mb2 = reinterpret_cast<const float2*>(smem_raw + (mailbox_s - smem_raw_u32));
        #pragma unroll
        for (int p = 0; p < 7; ++p) {
            const float2 v = mb2[p * 128 + epi_tid];
            acc0 += v.x;
            acc1 += v.y;
        }

        const int m_g = m_block + static_cast<int>(split_rank) * 4 + t0;
        if (m_g < M) {
            if (n0 < N) Y[static_cast<int64_t>(m_g) * N + n0] = acc0;
            if (n1 < N) Y[static_cast<int64_t>(m_g) * N + n1] = acc1;
        }
    }
    // ------------------------------------------------------------------------
    // Epilogue Case D: SWAP == true, MMA_M == 64 (N), MMA_N == 16 (M), SK == 8
    //   Flat rank-0 gather with 2x 16x256b.x1 + 2x st.async.v4 (28 KB mailbox!)
    // ------------------------------------------------------------------------
    else if constexpr (SWAP && MMA_M == 64 && MMA_N == 16 && SPLIT_K == 8 && !SYM_RS) {
        const int t0 = lane & 3;
        const int t1 = lane >> 2;
        const int n0 = n_block + ew * 16 + t1;
        const int n1 = n0 + 8;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (num_k_tiles > 0) {
            tcgen05_ld_16x256b_x1(tmem_warp_base + 0u, a0, a1, a2, a3);
            tcgen05_ld_16x256b_x1(tmem_warp_base + 8u, b0, b1, b2, b3);
            tcgen05_wait_ld();
        }
        tcgen05_fence_before_sync();
        mbarrier_arrive(bar_tmem_free);

        if (split_rank != 0u) {
            const uint32_t dst_s = mailbox_s
                + static_cast<uint32_t>(((split_rank - 1u) * 128u + epi_tid) * 32u);
            st_async_cluster_v4(dst_s + 0u,  a0, a1, a2, a3, bar_reduce, 0u);
            st_async_cluster_v4(dst_s + 16u, b0, b1, b2, b3, bar_reduce, 0u);
        } else {
            mbarrier_wait_cluster(bar_reduce, 0u);
            const float4* mb4 = reinterpret_cast<const float4*>(smem_raw + (mailbox_s - smem_raw_u32));
            #pragma unroll
            for (int p = 0; p < 7; ++p) {
                const float4 va = mb4[(p * 128 + epi_tid) * 2 + 0];
                const float4 vb = mb4[(p * 128 + epi_tid) * 2 + 1];
                a0 += va.x; a1 += va.y; a2 += va.z; a3 += va.w;
                b0 += vb.x; b1 += vb.y; b2 += vb.z; b3 += vb.w;
            }
            const int ma0 = m_block + t0 * 2;
            const int ma1 = ma0 + 1;
            const int mb0 = m_block + 8 + t0 * 2;
            const int mb1 = mb0 + 1;
            if (n0 < N) {
                if (ma0 < M) Y[static_cast<int64_t>(ma0) * N + n0] = a0;
                if (ma1 < M) Y[static_cast<int64_t>(ma1) * N + n0] = a1;
                if (mb0 < M) Y[static_cast<int64_t>(mb0) * N + n0] = b0;
                if (mb1 < M) Y[static_cast<int64_t>(mb1) * N + n0] = b1;
            }
            if (n1 < N) {
                if (ma0 < M) Y[static_cast<int64_t>(ma0) * N + n1] = a2;
                if (ma1 < M) Y[static_cast<int64_t>(ma1) * N + n1] = a3;
                if (mb0 < M) Y[static_cast<int64_t>(mb0) * N + n1] = b2;
                if (mb1 < M) Y[static_cast<int64_t>(mb1) * N + n1] = b3;
            }
        }
    }

    if (enable_pdl) {
        pdl_launch_dependents();
    }
}

// ============================================================================
// Host-side TMA descriptor builder (driver entry point via libcudart — no -lcuda!)
// ============================================================================

using PFN_cuTensorMapEncodeTiled_t = CUresult (*)(
    CUtensorMap*,
    CUtensorMapDataType,
    cuuint32_t,
    void*,
    const cuuint64_t*,
    const cuuint64_t*,
    const cuuint32_t*,
    const cuuint32_t*,
    CUtensorMapInterleave,
    CUtensorMapSwizzle,
    CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill
);

PFN_cuTensorMapEncodeTiled_t get_tma_encode_fn() {
    static std::atomic<PFN_cuTensorMapEncodeTiled_t> cached{nullptr};
    auto fn = cached.load(std::memory_order_acquire);
    if (fn != nullptr) return fn;

    void* pfn = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    cudaError_t err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled",
        &pfn,
        12000,
        cudaEnableDefault,
        &status
    );
    if (err != cudaSuccess || status != cudaDriverEntryPointSuccess || pfn == nullptr) {
        return nullptr;
    }
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_t>(pfn);
    cached.store(fn, std::memory_order_release);
    return fn;
}

bool encode_tma_bf16_2d(
    CUtensorMap& desc,
    const void* gmem_ptr,
    int rows,
    int cols_k,
    int box_rows,
    CUtensorMapL2promotion l2_promo
) {
    // Tiny thread-local cache (256 entries, covers all 92 layers x 2 tensors!)
    struct Entry {
        const void* ptr;
        int rows, cols_k, box_rows;
        int promo;
        CUtensorMap map;
    };
    thread_local Entry cache[256] = {};
    const uint64_t h = (reinterpret_cast<uintptr_t>(gmem_ptr) >> 6)
                     ^ (static_cast<uint64_t>(rows) * 1315423911ULL)
                     ^ (static_cast<uint64_t>(box_rows) * 2654435761ULL)
                     ^ static_cast<uint64_t>(l2_promo);
    Entry& e = cache[h & 255u];
    if (e.ptr == gmem_ptr && e.rows == rows && e.cols_k == cols_k
        && e.box_rows == box_rows && e.promo == static_cast<int>(l2_promo)) {
        desc = e.map;
        return true;
    }

    auto encode_fn = get_tma_encode_fn();
    if (encode_fn == nullptr) return false;

    const cuuint64_t global_dim[2]     = { static_cast<cuuint64_t>(cols_k), static_cast<cuuint64_t>(rows) };
    const cuuint64_t global_strides[1] = { static_cast<cuuint64_t>(cols_k) * 2ULL };
    const cuuint32_t box_dim[2]        = { 64u, static_cast<cuuint32_t>(box_rows) };
    const cuuint32_t elem_strides[2]   = { 1u, 1u };

    CUresult cr = encode_fn(
        &desc,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2u,
        const_cast<void*>(gmem_ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        l2_promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    if (cr != CUDA_SUCCESS) return false;

    e.ptr = gmem_ptr;
    e.rows = rows;
    e.cols_k = cols_k;
    e.box_rows = box_rows;
    e.promo = static_cast<int>(l2_promo);
    e.map = desc;
    return true;
}

template <bool SWAP, int MMA_M, int MMA_N, int BK, int STAGES, int SPLIT_K, bool SYM_RS>
int launch_tcgen05_gemm_inst(
    const void* X_ptr,
    const void* W_ptr,
    float* Y,
    int M,
    int N,
    int K,
    int enable_pdl,
    cudaStream_t stream
) {
    using L = RouterGemmLayout<SWAP, MMA_M, MMA_N, BK, STAGES, SPLIT_K, SYM_RS>;
    auto kernel = router_gemm_tcgen05_3e_kernel<SWAP, MMA_M, MMA_N, BK, STAGES, SPLIT_K, SYM_RS>;

    // Configure dynamic SMEM + cluster attributes once per device
    static std::atomic<uint32_t> configured_dev_mask{0};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if (bit == 0u || (configured_dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
        static std::mutex attr_mu;
        std::lock_guard<std::mutex> lock(attr_mu);
        if (bit == 0u || (configured_dev_mask.load(std::memory_order_relaxed) & bit) == 0u) {
            cudaError_t aerr = cudaFuncSetAttribute(
                kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(L::DYNAMIC_SMEM_BYTES)
            );
            if (aerr != cudaSuccess) return static_cast<int>(aerr);
            if constexpr (SPLIT_K > 1) {
                cudaFuncSetAttribute(
                    kernel,
                    cudaFuncAttributeNonPortableClusterSizeAllowed,
                    1
                );
            }
            if (bit != 0u) {
                configured_dev_mask.fetch_or(bit, std::memory_order_release);
            }
        }
    }

    CUtensorMap tma_a{}, tma_b{};
    if constexpr (SWAP) {
        // A = W[N, K], B = X[M, K]
        if (!encode_tma_bf16_2d(tma_a, W_ptr, N, K, MMA_M, CU_TENSOR_MAP_L2_PROMOTION_NONE)) return -2;
        if (!encode_tma_bf16_2d(tma_b, X_ptr, M, K, MMA_N, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return -2;
    } else {
        // A = X[M, K], B = W[N, K]
        if (!encode_tma_bf16_2d(tma_a, X_ptr, M, K, MMA_M, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return -2;
        if (!encode_tma_bf16_2d(tma_b, W_ptr, N, K, MMA_N, CU_TENSOR_MAP_L2_PROMOTION_NONE)) return -2;
    }

    const uint32_t grid_x = SWAP
        ? static_cast<uint32_t>((N + MMA_M - 1) / MMA_M)
        : static_cast<uint32_t>((M + MMA_M - 1) / MMA_M);
    const uint32_t grid_y = SWAP
        ? static_cast<uint32_t>((M + MMA_N - 1) / MMA_N)
        : static_cast<uint32_t>((N + MMA_N - 1) / MMA_N);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_x, grid_y, static_cast<uint32_t>(SPLIT_K));
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = L::DYNAMIC_SMEM_BYTES;
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2]{};
    int num_attrs = 0;
    if constexpr (SPLIT_K > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim.x = 1;
        attrs[num_attrs].val.clusterDim.y = 1;
        attrs[num_attrs].val.clusterDim.z = SPLIT_K;
        num_attrs++;
    }
    if (enable_pdl) {
        attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        num_attrs++;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = num_attrs;

    cudaError_t err = cudaLaunchKernelEx(
        &cfg, kernel, tma_a, tma_b, Y, M, N, K, enable_pdl
    );
    return static_cast<int>(err);
}

}  // namespace

// ============================================================================
// C ABI entry points for ctypes binding
// ============================================================================

extern "C" {

int launch_router_gemm_tcgen05_3e_b300(
    const void* x_ptr,
    const void* w_ptr,
    void* y_ptr,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t enable_pdl,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 63) != 0 || (N & 15) != 0) return -1;
    if (M > 512) return -1;
    if ((reinterpret_cast<uintptr_t>(x_ptr) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(w_ptr) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(y_ptr) & 15) != 0) {
        return -1;
    }

    auto* Y = static_cast<float*>(y_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    const bool k128 = ((K & 127) == 0);

    if (k128 && K >= 1024) {
        if (M <= 16) {
            return launch_tcgen05_gemm_inst<true, 64, 16, 128, 8, 8, false>(
                x_ptr, w_ptr, Y, M, N, K, enable_pdl, stream
            );
        } else if (M <= 32) {
            return launch_tcgen05_gemm_inst<true, 64, 32, 128, 8, 8, true>(
                x_ptr, w_ptr, Y, M, N, K, enable_pdl, stream
            );
        } else if (M <= 64) {
            return launch_tcgen05_gemm_inst<false, 64, 64, 128, 6, 8, true>(
                x_ptr, w_ptr, Y, M, N, K, enable_pdl, stream
            );
        } else if (M <= 128) {
            return launch_tcgen05_gemm_inst<false, 128, 64, 128, 4, 8, true>(
                x_ptr, w_ptr, Y, M, N, K, enable_pdl, stream
            );
        } else if (M <= 256) {
            return launch_tcgen05_gemm_inst<false, 128, 64, 128, 4, 4, true>(
                x_ptr, w_ptr, Y, M, N, K, enable_pdl, stream
            );
        } else {
            return launch_tcgen05_gemm_inst<false, 128, 64, 128, 4, 2, true>(
                x_ptr, w_ptr, Y, M, N, K, enable_pdl, stream
            );
        }
    }

    // Generic fallback for small K (< 1024) or K % 128 != 0 (e.g., K=64, 192, 512)
    if (M <= 64) {
        return launch_tcgen05_gemm_inst<false, 64, 64, 64, 8, 1, false>(
            x_ptr, w_ptr, Y, M, N, K, enable_pdl, stream
        );
    } else {
        return launch_tcgen05_gemm_inst<false, 128, 64, 64, 6, 1, false>(
            x_ptr, w_ptr, Y, M, N, K, enable_pdl, stream
        );
    }
}

int launch_single_group_topk_3e_b300(
    const void* logits_ptr,
    const void* bias_ptr,
    const void* is_padding_ptr,
    void* out_weights_ptr,
    void* out_ids_ptr,
    int64_t num_tokens,
    int32_t num_experts,
    int32_t topk,
    int32_t scoring_func,  // 0 = NONE, 1 = SIGMOID
    int32_t renormalize,
    float routed_scaling_factor,
    int32_t enable_pdl,
    void* stream_ptr
) {
    if (num_tokens <= 0) return 0;
    if (num_experts <= 0 || num_experts > 1024) return -1;
    if (topk <= 0 || topk > 32 || topk > num_experts) return -1;
    if (scoring_func != 0 && scoring_func != 1) return -1;
    if (bias_ptr == nullptr) return -1;

    const auto* logits = static_cast<const float*>(logits_ptr);
    const auto* bias = static_cast<const float*>(bias_ptr);
    const auto* is_padding = static_cast<const bool*>(is_padding_ptr);
    auto* out_weights = static_cast<float*>(out_weights_ptr);
    auto* out_ids = static_cast<int32_t*>(out_ids_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    const bool renorm_b = (renormalize != 0);
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(logits_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(bias_ptr) & 15) == 0);
    const bool use_hot_896_16 = (num_experts == 896 && topk == 16 && aligned16);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<uint32_t>(num_tokens), 1, 1);
    cfg.blockDim = dim3(use_hot_896_16 ? 224u : 256u, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    if (enable_pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }

    cudaError_t err;
    if (use_hot_896_16) {
        if (scoring_func == 1) {
            err = cudaLaunchKernelEx(
                &cfg,
                single_group_topk_896_16_3e_kernel<true>,
                logits, bias, is_padding, out_weights, out_ids,
                num_tokens, renorm_b, routed_scaling_factor, enable_pdl
            );
        } else {
            err = cudaLaunchKernelEx(
                &cfg,
                single_group_topk_896_16_3e_kernel<false>,
                logits, bias, is_padding, out_weights, out_ids,
                num_tokens, renorm_b, routed_scaling_factor, enable_pdl
            );
        }
    } else {
        if (scoring_func == 1) {
            err = cudaLaunchKernelEx(
                &cfg,
                single_group_topk_generic_3e_kernel<true>,
                logits, bias, is_padding, out_weights, out_ids,
                num_tokens, num_experts, topk, renorm_b, routed_scaling_factor, enable_pdl
            );
        } else {
            err = cudaLaunchKernelEx(
                &cfg,
                single_group_topk_generic_3e_kernel<false>,
                logits, bias, is_padding, out_weights, out_ids,
                num_tokens, num_experts, topk, renorm_b, routed_scaling_factor, enable_pdl
            );
        }
    }
    return static_cast<int>(err);
}

}  // extern "C"
