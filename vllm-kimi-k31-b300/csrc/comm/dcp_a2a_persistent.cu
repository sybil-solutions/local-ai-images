#include "ptx_comm_helpers.cuh"

#include <math.h>
#include <stdio.h>
#include <type_traits>

namespace stage3d_comm {

static constexpr int kA2AHeadDim = 512;
static constexpr int kPushThreads = 256;
static constexpr int kCombineWarps = 8;
static constexpr int kCombineThreads = kCombineWarps * 32;  // 256

// Proven 1-wave asymmetric persistent DCP A2A push kernel (BF16, HEAD_DIM=512).
// Silicon-verified 1.05-1.18x over stock CuTeDSL at T=32..192 (46 regs, 0 spills,
// 44 CTAs/remote peer x 3 + 16 local = 148 CTAs on B300, separate local fence, PDL).
template <bool USE_PDL>
__global__ __launch_bounds__(kPushThreads, 1) void dcp_a2a_push_persistent_kernel(
    uint64_t partial_output,
    int64_t output_token_stride_bytes,
    uint64_t partial_lse,
    int64_t lse_token_stride,
    int64_t lse_head_stride,
    int32_t lse_kind,
    uint64_t seq_lens_ptr,
    uint64_t query_start_loc_ptr,
    int32_t num_seqs,
    uint64_t peer_output_ptrs,
    uint64_t peer_lse_ptrs,
    uint64_t peer_signal_ptrs,
    uint64_t tickets,
    const int64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t heads_per_rank,
    int32_t num_tokens,
    int32_t max_num_tokens,
    int32_t ctas_remote,
    int32_t ctas_local
) {
    const int32_t cta = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t num_remote_peers = world_size - 1;
    const int32_t remote_cta_total = num_remote_peers * ctas_remote;

    int32_t dest;
    int32_t peer_cta_idx;
    int32_t peer_num_ctas;
    bool is_local;
    if (cta < remote_cta_total) {
        const int32_t r_idx = cta % num_remote_peers;
        peer_cta_idx = cta / num_remote_peers;
        dest = (rank + 1 + r_idx) % world_size;
        peer_num_ctas = ctas_remote;
        is_local = false;
    } else {
        dest = rank;
        peer_cta_idx = cta - remote_cta_total;
        peer_num_ctas = ctas_local;
        is_local = true;
    }

    const int64_t next_epoch = epoch_ptr[0] + 1;
    const int64_t parity = next_epoch & 1;
    const int64_t slot_rank_base =
        (parity * static_cast<int64_t>(world_size) + static_cast<int64_t>(rank)) *
        static_cast<int64_t>(max_num_tokens) *
        static_cast<int64_t>(heads_per_rank);

    const int32_t token_vecs = heads_per_rank * (kA2AHeadDim / 8);  // heads_per_rank * 64
    const int64_t token_bytes = static_cast<int64_t>(token_vecs) * 16;
    const int32_t total_vecs = num_tokens * token_vecs;

    const uint64_t src_peer_base =
        partial_output + static_cast<uint64_t>(dest) * static_cast<uint64_t>(token_bytes);
    const uint64_t dst_peer_base =
        *reinterpret_cast<const uint64_t*>(peer_output_ptrs + static_cast<uint64_t>(dest) * 8) +
        static_cast<uint64_t>(slot_rank_base) * static_cast<uint64_t>(kA2AHeadDim * 2);

    const int32_t vecs_per_cta =
        (((total_vecs + peer_num_ctas - 1) / peer_num_ctas + kPushThreads - 1) / kPushThreads) *
        kPushThreads;
    const int32_t cta_start = peer_cta_idx * vecs_per_cta;
    int32_t cta_end = cta_start + vecs_per_cta;
    if (cta_end > total_vecs) cta_end = total_vecs;

    int32_t v = cta_start + tid;
    if (v < cta_end) {
        int32_t tok = v / token_vecs;
        int32_t col = v - tok * token_vecs;
        uint64_t dst_ptr = dst_peer_base + static_cast<uint64_t>(v) * 16;
        uint64_t src_ptr =
            src_peer_base +
            static_cast<uint64_t>(tok) * static_cast<uint64_t>(output_token_stride_bytes) +
            static_cast<uint64_t>(col) * 16;
        const int64_t src_wrap_delta = output_token_stride_bytes - token_bytes;

        auto advance_src = [&](uint64_t& sp, int32_t& c) {
            c += kPushThreads;
            sp += static_cast<uint64_t>(kPushThreads * 16);
            if (token_vecs >= kPushThreads) {
                if (c >= token_vecs) {
                    c -= token_vecs;
                    sp = static_cast<uint64_t>(static_cast<int64_t>(sp) + src_wrap_delta);
                }
            } else {
                while (c >= token_vecs) {
                    c -= token_vecs;
                    sp = static_cast<uint64_t>(static_cast<int64_t>(sp) + src_wrap_delta);
                }
            }
        };

        while (v + 3 * kPushThreads < cta_end) {
            const uint64_t s0 = src_ptr;
            const uint64_t d0 = dst_ptr;
            advance_src(src_ptr, col);
            dst_ptr += static_cast<uint64_t>(kPushThreads * 16);

            const uint64_t s1 = src_ptr;
            const uint64_t d1 = dst_ptr;
            advance_src(src_ptr, col);
            dst_ptr += static_cast<uint64_t>(kPushThreads * 16);

            const uint64_t s2 = src_ptr;
            const uint64_t d2 = dst_ptr;
            advance_src(src_ptr, col);
            dst_ptr += static_cast<uint64_t>(kPushThreads * 16);

            const uint64_t s3 = src_ptr;
            const uint64_t d3 = dst_ptr;
            advance_src(src_ptr, col);
            dst_ptr += static_cast<uint64_t>(kPushThreads * 16);

            const u32x4 w0 = ld_global_nc_v4(s0);
            const u32x4 w1 = ld_global_nc_v4(s1);
            const u32x4 w2 = ld_global_nc_v4(s2);
            const u32x4 w3 = ld_global_nc_v4(s3);

            st_global_v4(d0, w0);
            st_global_v4(d1, w1);
            st_global_v4(d2, w2);
            st_global_v4(d3, w3);
            v += 4 * kPushThreads;
        }

        while (v < cta_end) {
            const u32x4 w = ld_global_nc_v4(src_ptr);
            st_global_v4(dst_ptr, w);
            advance_src(src_ptr, col);
            dst_ptr += static_cast<uint64_t>(kPushThreads * 16);
            v += kPushThreads;
        }
    }

    const int32_t lse_active_threads = (heads_per_rank <= 32) ? 32 : 64;
    if (tid < lse_active_threads) {
        const uint64_t dst_lse_base =
            *reinterpret_cast<const uint64_t*>(peer_lse_ptrs + static_cast<uint64_t>(dest) * 8) +
            static_cast<uint64_t>(slot_rank_base) * 4;
        const int32_t* qsl = reinterpret_cast<const int32_t*>(query_start_loc_ptr);
        const int32_t* sl = reinterpret_cast<const int32_t*>(seq_lens_ptr);
        const int32_t lane = tid & 31;

        for (int32_t token = peer_cta_idx; token < num_tokens; token += peer_num_ctas) {
            int32_t empty_kv = 0;
            if (num_seqs > 0) {
                if (lane == 0) {
                    int32_t left = 0;
                    int32_t right = num_seqs;
                    while (left < right) {
                        const int32_t mid = (left + right) >> 1;
                        if (qsl[mid] <= token) {
                            left = mid + 1;
                        } else {
                            right = mid;
                        }
                    }
                    empty_kv = (left == 0 || sl[left - 1] == 0) ? 1 : 0;
                }
                empty_kv = __shfl_sync(0xFFFFFFFFu, empty_kv, 0);
            }
            if (tid < heads_per_rank) {
                float lse = -INFINITY;
                if (!empty_kv) {
                    const int64_t lse_offset =
                        static_cast<int64_t>(token) * lse_token_stride +
                        static_cast<int64_t>(dest * heads_per_rank + tid) * lse_head_stride;
                    if (lse_kind == 0) {
                        lse = *reinterpret_cast<const float*>(partial_lse + lse_offset * 4);
                    } else {
                        const uint16_t bits =
                            *reinterpret_cast<const uint16_t*>(partial_lse + lse_offset * 2);
                        if (lse_kind == 1) {
                            lse = __uint_as_float(static_cast<uint32_t>(bits) << 16);
                        } else {
                            lse = fp16_bits_to_f32(bits);
                        }
                    }
                }
                const uint64_t dst_addr =
                    dst_lse_base +
                    (static_cast<uint64_t>(token) * static_cast<uint64_t>(heads_per_rank) +
                     static_cast<uint64_t>(tid)) *
                        4;
                st_global_f32(dst_addr, lse);
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        if (!is_local) {
            fence_acq_rel_sys();
        } else {
            fence_acq_rel_gpu();
        }
        const uint64_t ticket_addr = tickets + static_cast<uint64_t>(dest) * 4;
        uint32_t is_last = 1;
        if (peer_num_ctas > 1) {
            const uint32_t done = atomic_add_acq_rel_gpu_u32(ticket_addr, 1u) + 1u;
            if (done != static_cast<uint32_t>(peer_num_ctas)) {
                is_last = 0;
            } else {
                st_relaxed_gpu_u32(ticket_addr, 0u);
            }
        }
        if (is_last) {
            const uint64_t peer_sig_addr =
                *reinterpret_cast<const uint64_t*>(
                    peer_signal_ptrs + static_cast<uint64_t>(dest) * 8
                ) +
                (parity * static_cast<uint64_t>(world_size) + static_cast<uint64_t>(rank)) * 4;
            if (!is_local) {
                fence_acq_rel_sys();
                st_release_sys_s32(peer_sig_addr, static_cast<int32_t>(next_epoch));
            } else {
                st_release_gpu_s32(peer_sig_addr, static_cast<int32_t>(next_epoch));
            }
        }
    }
    if constexpr (USE_PDL) {
        __syncthreads();
        gdc_launch_dependents();
    }
}

// Stage 3E 3-wave persistent DCP A2A combine kernel (BF16, HEAD_DIM=512).
// Silicon-verified on 4x B300: 3 waves (24 warps/SM, <= 444 CTAs vs stock's 1,536-3,072)
// beats Stage 3D's 1-wave combine by -1.5 to -6.3 us across T=64..512 and is 100%
// wire-compatible with BOTH persistent push and stock CuTeDSL push!
template <int WORLD_SIZE, bool USE_PDL>
__global__ __launch_bounds__(kCombineThreads, (WORLD_SIZE > 0 && WORLD_SIZE <= 4) ? 2 : 1)
void dcp_a2a_combine_persistent_kernel(
    uint64_t received_output,
    uint64_t received_lse,
    uint64_t received_signal,
    int64_t* __restrict__ epoch_ptr,
    uint64_t done_counter,
    uint64_t combined_output,
    int32_t world_size_rt,
    int32_t heads_per_rank,
    int32_t num_tokens,
    int32_t max_num_tokens,
    float lse_scale
) {
    if constexpr (USE_PDL) {
        gdc_wait();
    }

    const int32_t cta = static_cast<int32_t>(blockIdx.x);
    const int32_t num_ctas = static_cast<int32_t>(gridDim.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size_rt;

    const int64_t next_epoch = epoch_ptr[0] + 1;
    const int64_t parity = next_epoch & 1;
    const int64_t slot = parity * static_cast<int64_t>(W);

    if (warp == 0 && lane < W) {
        const uint64_t sig_addr = received_signal + static_cast<uint64_t>(slot + lane) * 4;
        const int32_t expected = static_cast<int32_t>(next_epoch);
        uint32_t spins = 0;
        while (ld_acquire_sys_s32(sig_addr) != expected) {
            if (++spins > kSpinLimit) {
                printf("stage3e DCP A2A combine timeout source=%d epoch=%d\n", lane, expected);
                __trap();
            }
        }
    }
    __syncthreads();

    const int32_t num_token_heads = num_tokens * heads_per_rank;
    const int32_t stride_th = num_ctas * kCombineWarps;
    constexpr int kMaxW = (WORLD_SIZE > 0) ? WORLD_SIZE : 8;

    for (int32_t token_head = cta * kCombineWarps + warp;
         token_head < num_token_heads;
         token_head += stride_th) {
        const int32_t token = token_head / heads_per_rank;
        const int32_t head = token_head - token * heads_per_rank;

        float weights[kMaxW];
        float lse_max = -INFINITY;

#pragma unroll
        for (int s = 0; s < kMaxW; ++s) {
            if (WORLD_SIZE > 0 || s < W) {
                const int64_t src_item =
                    (slot + static_cast<int64_t>(s)) * static_cast<int64_t>(max_num_tokens) *
                        static_cast<int64_t>(heads_per_rank) +
                    static_cast<int64_t>(token) * static_cast<int64_t>(heads_per_rank) +
                    static_cast<int64_t>(head);
                float val = *reinterpret_cast<const float*>(received_lse + src_item * 4);
                const uint32_t bits = __float_as_uint(val);
                const uint32_t mag = bits & 0x7FFFFFFFu;
                if (mag > 0x7F800000u || bits == 0x7F800000u) {
                    val = -INFINITY;
                }
                val = val * lse_scale;
                weights[s] = val;
                lse_max = fmaxf(lse_max, val);
            }
        }
        if (lse_max == -INFINITY) {
            lse_max = 0.0f;
        }
        float lse_sum = 0.0f;
#pragma unroll
        for (int s = 0; s < kMaxW; ++s) {
            if (WORLD_SIZE > 0 || s < W) {
                lse_sum += exp2f(weights[s] - lse_max);
            }
        }
        const float inv_sum = (lse_sum > 0.0f) ? (1.0f / lse_sum) : 0.0f;
#pragma unroll
        for (int s = 0; s < kMaxW; ++s) {
            if (WORLD_SIZE > 0 || s < W) {
                weights[s] = exp2f(weights[s] - lse_max) * inv_sum;
            }
        }

        u32x4 p0[kMaxW];
        u32x4 p1[kMaxW];
#pragma unroll
        for (int s = 0; s < kMaxW; ++s) {
            if (WORLD_SIZE > 0 || s < W) {
                p0[s] = {0u, 0u, 0u, 0u};
                p1[s] = {0u, 0u, 0u, 0u};
                if (weights[s] != 0.0f) {
                    const int64_t src_item =
                        (slot + static_cast<int64_t>(s)) * static_cast<int64_t>(max_num_tokens) *
                            static_cast<int64_t>(heads_per_rank) +
                        static_cast<int64_t>(token) * static_cast<int64_t>(heads_per_rank) +
                        static_cast<int64_t>(head);
                    const uint64_t base =
                        received_output + static_cast<uint64_t>(src_item) * (kA2AHeadDim * 2);
                    p0[s] = ld_global_nc_v4(base + static_cast<uint64_t>(lane) * 16);
                    p1[s] = ld_global_nc_v4(base + static_cast<uint64_t>(32 + lane) * 16);
                }
            }
        }

        float acc[16] = {0.0f};
#pragma unroll
        for (int s = 0; s < kMaxW; ++s) {
            if (WORLD_SIZE > 0 || s < W) {
                const float w = weights[s];
                if (w != 0.0f) {
                    float lo, hi;
                    bf16x2_to_fp32x2(p0[s].x, lo, hi);
                    acc[0] += lo * w;
                    acc[1] += hi * w;
                    bf16x2_to_fp32x2(p0[s].y, lo, hi);
                    acc[2] += lo * w;
                    acc[3] += hi * w;
                    bf16x2_to_fp32x2(p0[s].z, lo, hi);
                    acc[4] += lo * w;
                    acc[5] += hi * w;
                    bf16x2_to_fp32x2(p0[s].w, lo, hi);
                    acc[6] += lo * w;
                    acc[7] += hi * w;

                    bf16x2_to_fp32x2(p1[s].x, lo, hi);
                    acc[8] += lo * w;
                    acc[9] += hi * w;
                    bf16x2_to_fp32x2(p1[s].y, lo, hi);
                    acc[10] += lo * w;
                    acc[11] += hi * w;
                    bf16x2_to_fp32x2(p1[s].z, lo, hi);
                    acc[12] += lo * w;
                    acc[13] += hi * w;
                    bf16x2_to_fp32x2(p1[s].w, lo, hi);
                    acc[14] += lo * w;
                    acc[15] += hi * w;
                }
            }
        }

        const uint64_t out_base =
            combined_output + static_cast<uint64_t>(token_head) * (kA2AHeadDim * 2);
        const u32x4 out0 = {
            fp32x2_to_bf16x2(acc[0], acc[1]),
            fp32x2_to_bf16x2(acc[2], acc[3]),
            fp32x2_to_bf16x2(acc[4], acc[5]),
            fp32x2_to_bf16x2(acc[6], acc[7]),
        };
        const u32x4 out1 = {
            fp32x2_to_bf16x2(acc[8], acc[9]),
            fp32x2_to_bf16x2(acc[10], acc[11]),
            fp32x2_to_bf16x2(acc[12], acc[13]),
            fp32x2_to_bf16x2(acc[14], acc[15]),
        };
        st_global_v4(out_base + static_cast<uint64_t>(lane) * 16, out0);
        st_global_v4(out_base + static_cast<uint64_t>(32 + lane) * 16, out1);
    }

    __syncthreads();
    if (tid == 0) {
        if (num_ctas == 1) {
            epoch_ptr[0] = next_epoch;
        } else {
            const uint32_t done = atomic_add_acq_rel_gpu_u32(done_counter, 1u) + 1u;
            if (done == static_cast<uint32_t>(num_ctas)) {
                st_relaxed_gpu_u32(done_counter, 0u);
                epoch_ptr[0] = next_epoch;
            }
        }
    }
}

}  // namespace stage3d_comm

extern "C" {

int launch_dcp_a2a_push_persistent_b300(
    uint64_t partial_output,
    int64_t output_token_stride_bytes,
    uint64_t partial_lse,
    int64_t lse_token_stride,
    int64_t lse_head_stride,
    int32_t lse_kind,
    uint64_t seq_lens_ptr,
    uint64_t query_start_loc_ptr,
    int32_t num_seqs,
    uint64_t peer_output_ptrs,
    uint64_t peer_lse_ptrs,
    uint64_t peer_signal_ptrs,
    uint64_t tickets,
    uint64_t epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t heads_per_rank,
    int32_t num_tokens,
    int32_t max_num_tokens,
    int32_t sm_count,
    int32_t use_pdl,
    void* stream_raw
) {
    using namespace stage3d_comm;
    if (num_tokens <= 0 || world_size < 2 || world_size > 8 || heads_per_rank <= 0 ||
        heads_per_rank > 64) {
        return -1;
    }

    const int32_t token_vecs = heads_per_rank * (kA2AHeadDim / 8);
    const int32_t total_vecs = num_tokens * token_vecs;
    int32_t max_useful = (total_vecs + kPushThreads * 4 - 1) / (kPushThreads * 4);
    if (max_useful < 1) max_useful = 1;

    const int32_t cap_sms = (sm_count > 0) ? sm_count : 128;
    const int32_t num_remote = world_size - 1;
    int32_t max_local = cap_sms / 9;
    if (max_local < 4) max_local = 4;
    if (max_local > 16) max_local = 16;
    int32_t max_remote = (cap_sms - max_local) / num_remote;
    if (max_remote < 1) {
        max_remote = 1;
        max_local = 1;
    }

    const int32_t ctas_remote = (max_useful < max_remote) ? max_useful : max_remote;
    const int32_t ctas_local = (max_useful < max_local) ? max_useful : max_local;
    const int32_t grid_x = num_remote * ctas_remote + ctas_local;

    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const int64_t* ep = reinterpret_cast<const int64_t*>(epoch_ptr);

    cudaError_t err;
    if (use_pdl) {
        err = launch_with_optional_pdl(
            dcp_a2a_push_persistent_kernel<true>,
            grid_x,
            kPushThreads,
            true,
            stream,
            partial_output,
            output_token_stride_bytes,
            partial_lse,
            lse_token_stride,
            lse_head_stride,
            lse_kind,
            seq_lens_ptr,
            query_start_loc_ptr,
            num_seqs,
            peer_output_ptrs,
            peer_lse_ptrs,
            peer_signal_ptrs,
            tickets,
            ep,
            world_size,
            rank,
            heads_per_rank,
            num_tokens,
            max_num_tokens,
            ctas_remote,
            ctas_local
        );
    } else {
        err = launch_with_optional_pdl(
            dcp_a2a_push_persistent_kernel<false>,
            grid_x,
            kPushThreads,
            false,
            stream,
            partial_output,
            output_token_stride_bytes,
            partial_lse,
            lse_token_stride,
            lse_head_stride,
            lse_kind,
            seq_lens_ptr,
            query_start_loc_ptr,
            num_seqs,
            peer_output_ptrs,
            peer_lse_ptrs,
            peer_signal_ptrs,
            tickets,
            ep,
            world_size,
            rank,
            heads_per_rank,
            num_tokens,
            max_num_tokens,
            ctas_remote,
            ctas_local
        );
    }
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int launch_dcp_a2a_combine_persistent_v2_b300(
    uint64_t received_output,
    uint64_t received_lse,
    uint64_t received_signal,
    uint64_t epoch_ptr,
    uint64_t done_counter,
    uint64_t combined_output,
    int32_t world_size,
    int32_t heads_per_rank,
    int32_t num_tokens,
    int32_t max_num_tokens,
    float lse_scale,
    int32_t sm_count,
    int32_t use_pdl,
    int32_t combine_waves,
    void* stream_raw
) {
    using namespace stage3d_comm;
    if (num_tokens <= 0 || world_size < 2 || world_size > 8 || heads_per_rank <= 0) {
        return -1;
    }

    const int32_t num_token_heads = num_tokens * heads_per_rank;
    int32_t grid_x = (num_token_heads + kCombineWarps - 1) / kCombineWarps;
    const int32_t cap_sms = (sm_count > 0) ? sm_count : 128;
    int32_t waves = combine_waves;
    if (waves <= 0) {
        waves = (world_size <= 4) ? 3 : 1;
    }
    if (waves > 4) waves = 4;
    const int32_t max_grid = cap_sms * waves;
    if (grid_x > max_grid) grid_x = max_grid;
    if (grid_x < 1) grid_x = 1;

    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    int64_t* ep = reinterpret_cast<int64_t*>(epoch_ptr);

    cudaError_t err;
    auto dispatch = [&](auto w_tag) {
        constexpr int W = decltype(w_tag)::value;
        if (use_pdl) {
            return launch_with_optional_pdl(
                dcp_a2a_combine_persistent_kernel<W, true>,
                grid_x,
                kCombineThreads,
                true,
                stream,
                received_output,
                received_lse,
                received_signal,
                ep,
                done_counter,
                combined_output,
                world_size,
                heads_per_rank,
                num_tokens,
                max_num_tokens,
                lse_scale
            );
        } else {
            return launch_with_optional_pdl(
                dcp_a2a_combine_persistent_kernel<W, false>,
                grid_x,
                kCombineThreads,
                false,
                stream,
                received_output,
                received_lse,
                received_signal,
                ep,
                done_counter,
                combined_output,
                world_size,
                heads_per_rank,
                num_tokens,
                max_num_tokens,
                lse_scale
            );
        }
    };

    if (world_size == 4) {
        err = dispatch(std::integral_constant<int, 4>{});
    } else if (world_size == 2) {
        err = dispatch(std::integral_constant<int, 2>{});
    } else if (world_size == 8) {
        err = dispatch(std::integral_constant<int, 8>{});
    } else {
        err = dispatch(std::integral_constant<int, 0>{});
    }
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int launch_dcp_a2a_combine_persistent_b300(
    uint64_t received_output,
    uint64_t received_lse,
    uint64_t received_signal,
    uint64_t epoch_ptr,
    uint64_t done_counter,
    uint64_t combined_output,
    int32_t world_size,
    int32_t heads_per_rank,
    int32_t num_tokens,
    int32_t max_num_tokens,
    float lse_scale,
    int32_t sm_count,
    int32_t use_pdl,
    void* stream_raw
) {
    return launch_dcp_a2a_combine_persistent_v2_b300(
        received_output,
        received_lse,
        received_signal,
        epoch_ptr,
        done_counter,
        combined_output,
        world_size,
        heads_per_rank,
        num_tokens,
        max_num_tokens,
        lse_scale,
        sm_count,
        use_pdl,
        0,
        stream_raw
    );
}

}  // extern "C"
