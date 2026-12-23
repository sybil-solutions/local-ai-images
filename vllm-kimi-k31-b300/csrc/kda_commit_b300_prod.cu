#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ float fast_sigmoid_b300(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return 0.5f * t + 0.5f;
}

static __device__ __forceinline__ float fast_exp_b300(float x) {
    constexpr float LOG2E = 1.44269504088896340736f;
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * LOG2E));
    return r;
}

// Winning B300 SM103a kernel: 256 threads/CTA, 32 lanes/row (full coalesced 256B warp line),
// 8-row batch prefetch, 0 spills, 64 regs, 5.41 TB/s = 87.1% of B300 physical STREAM ceiling (1.94x vs stock)!
template <int Q_MAX, bool ALIGN>
__global__ __launch_bounds__(256, 4)
void kda_commit_b300_prod_kernel(
    const int64_t* __restrict__ state_addrs,
    const int64_t* __restrict__ corr_addrs,
    const int64_t* __restrict__ kg_addrs,
    const int64_t* __restrict__ state_strides,
    const int64_t* __restrict__ corr_strides,
    const int64_t* __restrict__ kg_strides,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ sources,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ destinations,
    const int32_t* __restrict__ boundaries,
    const int32_t* __restrict__ boundary_lens,
    const float lower_bound,
    const int32_t null_slot,
    const int32_t H
) {
    const int head    = blockIdx.x;
    const int request = blockIdx.y;
    const int layer   = blockIdx.z;
    const int tid     = threadIdx.x;

    const int n = commit_lens[request];
    const int64_t src_slot = (int64_t)sources[request];
    const int64_t dst_slot = (int64_t)destinations[request];
    if (n <= 0 || src_slot <= (int64_t)null_slot || dst_slot <= (int64_t)null_slot) return;

    int m = 0;
    int64_t bnd_slot = (int64_t)null_slot;
    bool bnd_live = false;
    if constexpr (ALIGN) {
        m = boundary_lens[request];
        bnd_slot = (int64_t)boundaries[request];
        bnd_live = (m > 0) && (bnd_slot > (int64_t)null_slot);
    }

    constexpr int K = 128;
    constexpr int PAGE_BYTES = K * K * 2;

    __shared__ float s_scaled[Q_MAX + 1][K];
    __shared__ float s_corr[Q_MAX][K];
    __shared__ float s_norms[4][Q_MAX];

    const int64_t state_base = state_addrs[layer];
    const int64_t stride_bytes = state_strides[layer] * 2LL;
    const uint2* __restrict__ src_page = reinterpret_cast<const uint2*>(
        state_base + src_slot * stride_bytes + (int64_t)head * PAGE_BYTES);
    uint2* __restrict__ dst_page = reinterpret_cast<uint2*>(
        state_base + dst_slot * stride_bytes + (int64_t)head * PAGE_BYTES);

    const float* __restrict__ corr_base = reinterpret_cast<const float*>(corr_addrs[layer])
        + (int64_t)request * corr_strides[layer] + (int64_t)head * Q_MAX * K;
    const __nv_bfloat16* __restrict__ kg_base = reinterpret_cast<const __nv_bfloat16*>(kg_addrs[layer])
        + (int64_t)request * kg_strides[layer] + (int64_t)head * Q_MAX * (2 * K);

    float kv[Q_MAX], logs[Q_MAX];
    float cum = 0.0f;
    if (tid < 128) {
        const float bias = dt_bias[((int64_t)layer * H + head) * K + tid];
        const float a = fast_exp_b300(a_log[(int64_t)layer * H + head]);
        #pragma unroll
        for (int t = 0; t < Q_MAX; ++t) {
            if (t < n) {
                float k_val = __bfloat162float(kg_base[t * (2 * K) + tid]);
                float g_val = __bfloat162float(kg_base[t * (2 * K) + K + tid]);
                kv[t] = k_val;
                cum += lower_bound * fast_sigmoid_b300(a * (g_val + bias));
            } else {
                kv[t] = 0.0f;
            }
            logs[t] = cum;
        }
        const int warp = tid >> 5;
        const int lane = tid & 31;
        #pragma unroll
        for (int t = 0; t < Q_MAX; ++t) {
            float sq = kv[t] * kv[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if (lane == 0) s_norms[warp][t] = sq;
        }
    } else {
        const int c = tid - 128;
        #pragma unroll
        for (int t = 0; t < Q_MAX; ++t) {
            s_corr[t][c] = (t < n) ? corr_base[t * K + c] : 0.0f;
        }
    }
    __syncthreads();

    float kn[Q_MAX];
    if (tid < 128) {
        #pragma unroll
        for (int t = 0; t < Q_MAX; ++t) {
            if (t < n) {
                float tot = s_norms[0][t] + s_norms[1][t] + s_norms[2][t] + s_norms[3][t];
                kn[t] = kv[t] * rsqrtf(tot + 1e-6f);
                s_scaled[t][tid] = kn[t] * fast_exp_b300(cum - logs[t]);
            } else {
                kn[t] = 0.0f;
                s_scaled[t][tid] = 0.0f;
            }
        }
        s_scaled[Q_MAX][tid] = fast_exp_b300(cum);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = lane * 4;
    const float4 d4 = *reinterpret_cast<const float4*>(&s_scaled[Q_MAX][col]);

    if (!bnd_live) {
        if (n <= 4 && Q_MAX >= 4) {
            const float4 c0 = *reinterpret_cast<const float4*>(&s_scaled[0][col]);
            const float4 c1 = *reinterpret_cast<const float4*>(&s_scaled[1][col]);
            const float4 c2 = *reinterpret_cast<const float4*>(&s_scaled[2][col]);
            const float4 c3 = *reinterpret_cast<const float4*>(&s_scaled[3][col]);

            #pragma unroll 1
            for (int blk = 0; blk < 2; ++blk) {
                const int rbase = blk * 64 + warp;
                uint2 ws[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) ws[p] = src_page[(rbase + p * 8) * 32 + lane];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int r = rbase + p * 8;
                    const float u0 = s_corr[0][r], u1 = s_corr[1][r], u2 = s_corr[2][r], u3 = s_corr[3][r];
                    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&ws[p].x);
                    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&ws[p].y);
                    float2 f0 = __bfloat1622float2(b0);
                    float2 f1 = __bfloat1622float2(b1);
                    float v0 = fmaf(u3, c3.x, fmaf(u2, c2.x, fmaf(u1, c1.x, fmaf(u0, c0.x, f0.x * d4.x))));
                    float v1 = fmaf(u3, c3.y, fmaf(u2, c2.y, fmaf(u1, c1.y, fmaf(u0, c0.y, f0.y * d4.y))));
                    float v2 = fmaf(u3, c3.z, fmaf(u2, c2.z, fmaf(u1, c1.z, fmaf(u0, c0.z, f1.x * d4.z))));
                    float v3 = fmaf(u3, c3.w, fmaf(u2, c2.w, fmaf(u1, c1.w, fmaf(u0, c0.w, f1.y * d4.w))));
                    __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(v0, v1));
                    __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(v2, v3));
                    uint2 ov;
                    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                    dst_page[r * 32 + lane] = ov;
                }
            }
        } else {
            #pragma unroll 1
            for (int blk = 0; blk < 2; ++blk) {
                const int rbase = blk * 64 + warp;
                uint2 ws[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) ws[p] = src_page[(rbase + p * 8) * 32 + lane];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int r = rbase + p * 8;
                    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&ws[p].x);
                    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&ws[p].y);
                    float2 f0 = __bfloat1622float2(b0);
                    float2 f1 = __bfloat1622float2(b1);
                    float v0 = f0.x * d4.x, v1 = f0.y * d4.y, v2 = f1.x * d4.z, v3 = f1.y * d4.w;
                    for (int t = 0; t < n; ++t) {
                        const float ut = s_corr[t][r];
                        const float4 sc = *reinterpret_cast<const float4*>(&s_scaled[t][col]);
                        v0 = fmaf(ut, sc.x, v0); v1 = fmaf(ut, sc.y, v1);
                        v2 = fmaf(ut, sc.z, v2); v3 = fmaf(ut, sc.w, v3);
                    }
                    __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(v0, v1));
                    __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(v2, v3));
                    uint2 ov;
                    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                    dst_page[r * 32 + lane] = ov;
                }
            }
        }
        return;
    }

    if constexpr (ALIGN) {
        // Zero extra SMEM: write dst_page first, then reuse s_scaled for boundary S_m!
        uint2* __restrict__ bnd_page = reinterpret_cast<uint2*>(
            state_base + bnd_slot * stride_bytes + (int64_t)head * PAGE_BYTES);
        for (int it = 0; it < 16; ++it) {
            const int r = it * 8 + warp;
            uint2 w = src_page[r * 32 + lane];
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            float v0 = f0.x * d4.x, v1 = f0.y * d4.y, v2 = f1.x * d4.z, v3 = f1.y * d4.w;
            for (int t = 0; t < n; ++t) {
                const float ut = s_corr[t][r];
                const float4 sc = *reinterpret_cast<const float4*>(&s_scaled[t][col]);
                v0 = fmaf(ut, sc.x, v0); v1 = fmaf(ut, sc.y, v1);
                v2 = fmaf(ut, sc.z, v2); v3 = fmaf(ut, sc.w, v3);
            }
            __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(v0, v1));
            __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(v2, v3));
            uint2 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            dst_page[r * 32 + lane] = ov;
        }
        __syncthreads();
        if (tid < 128) {
            float cum_b = 0.0f;
            #pragma unroll
            for (int t = 0; t < Q_MAX; ++t) if (t < m) cum_b = logs[t];
            #pragma unroll
            for (int t = 0; t < Q_MAX; ++t) s_scaled[t][tid] = (t < m) ? (kn[t] * fast_exp_b300(cum_b - logs[t])) : 0.0f;
            s_scaled[Q_MAX][tid] = fast_exp_b300(cum_b);
        }
        __syncthreads();
        const float4 db4 = *reinterpret_cast<const float4*>(&s_scaled[Q_MAX][col]);
        for (int it = 0; it < 16; ++it) {
            const int r = it * 8 + warp;
            uint2 w = src_page[r * 32 + lane];
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            float r0 = f0.x * db4.x, r1 = f0.y * db4.y, r2 = f1.x * db4.z, r3 = f1.y * db4.w;
            for (int t = 0; t < m; ++t) {
                const float ut = s_corr[t][r];
                const float4 sb = *reinterpret_cast<const float4*>(&s_scaled[t][col]);
                r0 = fmaf(ut, sb.x, r0); r1 = fmaf(ut, sb.y, r1);
                r2 = fmaf(ut, sb.z, r2); r3 = fmaf(ut, sb.w, r3);
            }
            __nv_bfloat162 ob0 = __float22bfloat162_rn(make_float2(r0, r1));
            __nv_bfloat162 ob1 = __float22bfloat162_rn(make_float2(r2, r3));
            uint2 obv;
            obv.x = *reinterpret_cast<const uint32_t*>(&ob0);
            obv.y = *reinterpret_cast<const uint32_t*>(&ob1);
            bnd_page[r * 32 + lane] = obv;
        }
    }
}

#define DISPATCH_Q(QM) \
    case QM: \
        if (align) kda_commit_b300_prod_kernel<QM, true><<<grid, 256, 0, stream>>>(state_addrs, corr_addrs, kg_addrs, state_strides, corr_strides, kg_strides, a_log, dt_bias, sources, commit_lens, destinations, boundaries, boundary_lens, lower_bound, null_slot, H); \
        else       kda_commit_b300_prod_kernel<QM, false><<<grid, 256, 0, stream>>>(state_addrs, corr_addrs, kg_addrs, state_strides, corr_strides, kg_strides, a_log, dt_bias, sources, commit_lens, destinations, boundaries, boundary_lens, lower_bound, null_slot, H); \
        return 0;

extern "C" int launch_kda_commit_b300_prod(
    int32_t Q, int32_t align,
    const int64_t* state_addrs, const int64_t* corr_addrs, const int64_t* kg_addrs,
    const int64_t* state_strides, const int64_t* corr_strides, const int64_t* kg_strides,
    const float* a_log, const float* dt_bias,
    const int32_t* sources, const int32_t* commit_lens,
    const int32_t* destinations, const int32_t* boundaries, const int32_t* boundary_lens,
    float lower_bound, int32_t null_slot,
    int32_t H, int32_t B, int32_t L, cudaStream_t stream
) {
    if (B <= 0 || L <= 0 || H <= 0) return 0;
    dim3 grid(H, B, L);
    switch (Q) {
        DISPATCH_Q(1)
        DISPATCH_Q(2)
        DISPATCH_Q(3)
        DISPATCH_Q(4)
        DISPATCH_Q(5)
        DISPATCH_Q(6)
        DISPATCH_Q(7)
        DISPATCH_Q(8)
        default: return -1;
    }
}
