#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

// 188-SM Hardware-PDL BF16->FP32 GEMM (2 output rows per CTA -> halves A loads, 128-256 CTAs!).
// C[M, N] (fp32) = A[M, K] (bf16) @ W[N, K]^T (bf16), N % 2 == 0, K % 1024 == 0.
template <int BM>
__global__ void __launch_bounds__(128) fast_bf16_fp32_gemm_n2_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ C,
    int M, int N, int K
) {
    const int n0 = blockIdx.x * 2;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int K_u4 = K >> 3;
    const uint4* __restrict__ w_row0 = reinterpret_cast<const uint4*>(W + (size_t)n0 * K);
    const uint4* __restrict__ w_row1 = reinterpret_cast<const uint4*>(W + (size_t)(n0 + 1) * K);

    float acc0[BM];
    float acc1[BM];
    #pragma unroll
    for (int i = 0; i < BM; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    const uint4* a_rows[BM];
    #pragma unroll
    for (int i = 0; i < BM; ++i) {
        int mi = m0 + i;
        a_rows[i] = reinterpret_cast<const uint4*>(A + (size_t)(mi < M ? mi : (M - 1)) * K);
    }

#if __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    for (int k = tid; k < K_u4; k += 128) {
        uint4 wv0 = w_row0[k];
        uint4 wv1 = w_row1[k];
        const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* w1_2 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        float wf0[8], wf1[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(w0_2[j]);
            float2 f1 = __bfloat1622float2(w1_2[j]);
            wf0[2 * j] = f0.x; wf0[2 * j + 1] = f0.y;
            wf1[2 * j] = f1.x; wf1[2 * j + 1] = f1.y;
        }
        #pragma unroll
        for (int i = 0; i < BM; ++i) {
            uint4 av = __ldg(a_rows[i] + k);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            float s0 = acc0[i];
            float s1 = acc1[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(a2[j]);
                s0 = fmaf(af.x, wf0[2 * j], s0);
                s0 = fmaf(af.y, wf0[2 * j + 1], s0);
                s1 = fmaf(af.x, wf1[2 * j], s1);
                s1 = fmaf(af.y, wf1[2 * j + 1], s1);
            }
            acc0[i] = s0;
            acc1[i] = s1;
        }
    }

    #pragma unroll
    for (int i = 0; i < BM; ++i) {
        float v0 = acc0[i];
        float v1 = acc1[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, off);
            v1 += __shfl_down_sync(0xffffffffu, v1, off);
        }
        acc0[i] = v0;
        acc1[i] = v1;
    }

    __shared__ float smem0[4][BM];
    __shared__ float smem1[4][BM];
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < BM; ++i) {
            smem0[warp][i] = acc0[i];
            smem1[warp][i] = acc1[i];
        }
    }
    __syncthreads();

    if (tid < BM) {
        int mi = m0 + tid;
        if (mi < M) {
            C[(size_t)mi * N + n0]     = smem0[0][tid] + smem0[1][tid] + smem0[2][tid] + smem0[3][tid];
            C[(size_t)mi * N + n0 + 1] = smem1[0][tid] + smem1[1][tid] + smem1[2][tid] + smem1[3][tid];
        }
    }

#if __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelFn, typename... Args>
inline void launch_pdl_2d(dim3 grid, dim3 block, cudaStream_t stream, KernelFn fn, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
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

extern "C" {

void fast_bf16_fp32_gemm(
    uint64_t a_ptr, uint64_t w_ptr, uint64_t c_ptr,
    int M, int N, int K, uint64_t stream_u64
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const auto* A = reinterpret_cast<const __nv_bfloat16*>(a_ptr);
    const auto* W = reinterpret_cast<const __nv_bfloat16*>(w_ptr);
    auto* C = reinterpret_cast<float*>(c_ptr);
    int gx = N >> 1;

    if (M <= 1) {
        launch_pdl_2d(dim3(gx, 1), dim3(128), stream, fast_bf16_fp32_gemm_n2_kernel<1>, A, W, C, M, N, K);
    } else if (M <= 4) {
        launch_pdl_2d(dim3(gx, 1), dim3(128), stream, fast_bf16_fp32_gemm_n2_kernel<4>, A, W, C, M, N, K);
    } else if (M <= 8) {
        launch_pdl_2d(dim3(gx, 1), dim3(128), stream, fast_bf16_fp32_gemm_n2_kernel<8>, A, W, C, M, N, K);
    } else {
        int gy = (M + 15) / 16;
        launch_pdl_2d(dim3(gx, gy), dim3(128), stream, fast_bf16_fp32_gemm_n2_kernel<16>, A, W, C, M, N, K);
    }
}

} // extern "C"
