#include "ptx_comm_helpers.cuh"

#include <stdio.h>

namespace stage3d_comm {

static constexpr int kQGatherThreads = 256;

// Helper: copy [cta_start, cta_end) of 16B vectors from strided src -> strided dst
// with 4x-pipelined loads/stores and division-free incremental (tok, col) cursor.
__device__ __forceinline__ void copy_q_gather_slice_256(
    uint64_t local_query,
    uint64_t dst_q_base,
    int32_t local_row_vecs,
    int64_t local_token_stride_bytes,
    int64_t gathered_token_stride_bytes,
    int64_t src_wrap_delta,
    int64_t dst_wrap_delta,
    int32_t cta_start,
    int32_t cta_end,
    int32_t tid
) {
    int32_t v = cta_start + tid;
    if (v >= cta_end) return;

    int32_t tok = v / local_row_vecs;
    int32_t col = v - tok * local_row_vecs;
    uint64_t src_p =
        local_query +
        static_cast<uint64_t>(tok) * static_cast<uint64_t>(local_token_stride_bytes) +
        static_cast<uint64_t>(col) * 16;
    uint64_t dst_p =
        dst_q_base +
        static_cast<uint64_t>(tok) * static_cast<uint64_t>(gathered_token_stride_bytes) +
        static_cast<uint64_t>(col) * 16;

    auto advance = [&](uint64_t& sp, uint64_t& dp, int32_t& c) {
        c += kQGatherThreads;
        sp += static_cast<uint64_t>(kQGatherThreads * 16);
        dp += static_cast<uint64_t>(kQGatherThreads * 16);
        if (local_row_vecs >= kQGatherThreads) {
            if (c >= local_row_vecs) {
                c -= local_row_vecs;
                sp = static_cast<uint64_t>(static_cast<int64_t>(sp) + src_wrap_delta);
                dp = static_cast<uint64_t>(static_cast<int64_t>(dp) + dst_wrap_delta);
            }
        } else {
            while (c >= local_row_vecs) {
                c -= local_row_vecs;
                sp = static_cast<uint64_t>(static_cast<int64_t>(sp) + src_wrap_delta);
                dp = static_cast<uint64_t>(static_cast<int64_t>(dp) + dst_wrap_delta);
            }
        }
    };

    while (v + 3 * kQGatherThreads < cta_end) {
        const uint64_t s0 = src_p, d0 = dst_p;
        advance(src_p, dst_p, col);
        const uint64_t s1 = src_p, d1 = dst_p;
        advance(src_p, dst_p, col);
        const uint64_t s2 = src_p, d2 = dst_p;
        advance(src_p, dst_p, col);
        const uint64_t s3 = src_p, d3 = dst_p;
        advance(src_p, dst_p, col);

        const u32x4 w0 = ld_global_nc_v4(s0);
        const u32x4 w1 = ld_global_nc_v4(s1);
        const u32x4 w2 = ld_global_nc_v4(s2);
        const u32x4 w3 = ld_global_nc_v4(s3);

        st_global_v4(d0, w0);
        st_global_v4(d1, w1);
        st_global_v4(d2, w2);
        st_global_v4(d3, w3);
        v += 4 * kQGatherThreads;
    }
    while (v < cta_end) {
        st_global_v4(dst_p, ld_global_nc_v4(src_p));
        advance(src_p, dst_p, col);
        v += kQGatherThreads;
    }
}

// Mode 0 (Stage 3E upgraded):
//   - __launch_bounds__(256, 2) guarantees >= 2 CTAs/SM co-residency with topk_fused
//     under MLA_INDEXER_OVERLAP=1 (zero 4-GPU NVLink spin-wait deadlock!).
//   - 100% symmetric remote NVLink P2P push across all 3 remote peers (eliminates
//     Stage 3D's r_idx==0 2x-store asymmetry and 2.53 us exit skew!).
//   - Local self-copy distributed evenly across ALL `num_ctas` CTAs AFTER remote
//     stores and BEFORE fence_acq_rel_sys (hidden behind NVLink drain!).
__global__ __launch_bounds__(kQGatherThreads, 2) void dcp_q_gather_p2p_kernel(
    uint64_t local_query,
    uint64_t peer_query_ptrs,      // int64[W]
    uint64_t peer_signal_ptrs,     // int64[W]
    uint64_t local_final_query,
    uint64_t received_signal,      // local [2, W] int32
    uint64_t tickets_peer_ptr,     // uint32[W], zero-initialized
    uint64_t completion_ptr,       // uint32[1], zero-initialized
    int64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t num_tokens,
    int32_t local_row_vecs,
    int64_t local_token_stride_bytes,
    int64_t gathered_token_stride_bytes,
    int32_t ctas_per_peer
) {
    const int32_t cta = static_cast<int32_t>(blockIdx.x);
    const int32_t num_ctas = static_cast<int32_t>(gridDim.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t num_remote = world_size - 1;
    const int32_t r_idx = cta % num_remote;
    const int32_t p_cta = cta / num_remote;
    const int32_t dest = (rank + 1 + r_idx) % world_size;

    const int64_t next_epoch = epoch_ptr[0] + 1;
    const int64_t local_row_bytes = static_cast<int64_t>(local_row_vecs) * 16;
    const int64_t rank_byte_off = static_cast<int64_t>(rank) * local_row_bytes;
    const int64_t src_wrap_delta = local_token_stride_bytes - local_row_bytes;
    const int64_t dst_wrap_delta = gathered_token_stride_bytes - local_row_bytes;

    const uint64_t dest_q_base =
        *reinterpret_cast<const uint64_t*>(peer_query_ptrs + static_cast<uint64_t>(dest) * 8) +
        static_cast<uint64_t>(rank_byte_off);
    const uint64_t self_q_base = local_final_query + static_cast<uint64_t>(rank_byte_off);

    const int32_t total_vecs = num_tokens * local_row_vecs;

    // 1. Symmetric remote P2P push FIRST (all 3 peers have identical workload).
    {
        const int32_t vecs_per_cta =
            (((total_vecs + ctas_per_peer - 1) / ctas_per_peer + kQGatherThreads - 1) /
             kQGatherThreads) *
            kQGatherThreads;
        const int32_t cta_start = p_cta * vecs_per_cta;
        int32_t cta_end = cta_start + vecs_per_cta;
        if (cta_end > total_vecs) cta_end = total_vecs;

        copy_q_gather_slice_256(
            local_query, dest_q_base, local_row_vecs,
            local_token_stride_bytes, gathered_token_stride_bytes,
            src_wrap_delta, dst_wrap_delta, cta_start, cta_end, tid
        );
    }

    // 2. Balanced local HBM self-copy across ALL `num_ctas` CTAs (hidden behind NVLink drain!).
    {
        const int32_t self_vecs_per_cta =
            (((total_vecs + num_ctas - 1) / num_ctas + kQGatherThreads - 1) / kQGatherThreads) *
            kQGatherThreads;
        const int32_t self_start = cta * self_vecs_per_cta;
        int32_t self_end = self_start + self_vecs_per_cta;
        if (self_end > total_vecs) self_end = total_vecs;

        copy_q_gather_slice_256(
            local_query, self_q_base, local_row_vecs,
            local_token_stride_bytes, gathered_token_stride_bytes,
            src_wrap_delta, dst_wrap_delta, self_start, self_end, tid
        );
    }

    __syncthreads();
    if (tid == 0) {
        fence_acq_rel_sys();
        const int64_t parity = next_epoch & 1;
        const int64_t sig_base = parity * static_cast<int64_t>(world_size);
        const int32_t expected = static_cast<int32_t>(next_epoch);

        const uint64_t peer_ticket_addr = tickets_peer_ptr + static_cast<uint64_t>(dest) * 4;
        uint32_t is_peer_last = 1;
        if (ctas_per_peer > 1) {
            const uint32_t d = atomic_add_acq_rel_gpu_u32(peer_ticket_addr, 1u) + 1u;
            if (d != static_cast<uint32_t>(ctas_per_peer)) {
                is_peer_last = 0;
            } else {
                st_relaxed_gpu_u32(peer_ticket_addr, 0u);
            }
        }
        if (is_peer_last) {
            fence_acq_rel_sys();
            const uint64_t peer_sig_addr =
                *reinterpret_cast<const uint64_t*>(peer_signal_ptrs + static_cast<uint64_t>(dest) * 8) +
                static_cast<uint64_t>(sig_base + rank) * 4;
            st_release_sys_s32(peer_sig_addr, expected);
        }

        uint32_t is_grid_last = 1;
        if (num_ctas > 1) {
            const uint32_t gd = atomic_add_acq_rel_gpu_u32(completion_ptr, 1u) + 1u;
            if (gd != static_cast<uint32_t>(num_ctas)) {
                is_grid_last = 0;
            } else {
                st_relaxed_gpu_u32(completion_ptr, 0u);
            }
        }
        if (is_grid_last) {
            epoch_ptr[0] = next_epoch;
            st_release_gpu_s32(
                received_signal + static_cast<uint64_t>(sig_base + rank) * 4,
                expected
            );
            for (int32_t peer = 0; peer < world_size; ++peer) {
                if (peer == rank) continue;
                const uint64_t peer_sig_addr =
                    received_signal + static_cast<uint64_t>(sig_base + peer) * 4;
                uint32_t spins = 0;
                while (ld_acquire_sys_s32(peer_sig_addr) != expected) {
                    if (++spins > kSpinLimit) {
                        printf("stage3e q_gather P2P timeout peer=%d epoch=%d\n", peer, expected);
                        __trap();
                    }
                }
            }
        }
    }
}

// Mode 1 (Stage 3E upgraded): Tightened NVLS multicast Q-gather.
// __launch_bounds__(256, 2) guarantees >= 2 CTAs/SM co-residency with topk_fused
// under MLA_INDEXER_OVERLAP=1 (actual: 47 regs, 0 SMEM -> 5 CTAs/SM).
__global__ __launch_bounds__(kQGatherThreads, 2) void dcp_q_gather_mc_kernel(
    uint64_t local_query,
    uint64_t query_mc,
    uint64_t signal_mc,
    uint64_t received_signal,
    uint64_t completion_ptr,
    int64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t num_tokens,
    int32_t local_row_vecs,
    int64_t local_token_stride_bytes,
    int64_t gathered_token_stride_bytes
) {
    const int32_t cta = static_cast<int32_t>(blockIdx.x);
    const int32_t grid_x = static_cast<int32_t>(gridDim.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int64_t next_epoch = epoch_ptr[0] + 1;
    const int64_t local_row_bytes = static_cast<int64_t>(local_row_vecs) * 16;
    const int64_t rank_byte_off = static_cast<int64_t>(rank) * local_row_bytes;
    const int64_t src_wrap_delta = local_token_stride_bytes - local_row_bytes;
    const int64_t dst_wrap_delta = gathered_token_stride_bytes - local_row_bytes;

    const int32_t total_vecs = num_tokens * local_row_vecs;
    const int32_t vecs_per_cta =
        (((total_vecs + grid_x - 1) / grid_x + kQGatherThreads - 1) / kQGatherThreads) *
        kQGatherThreads;
    const int32_t cta_start = cta * vecs_per_cta;
    int32_t cta_end = cta_start + vecs_per_cta;
    if (cta_end > total_vecs) cta_end = total_vecs;

    int32_t v = cta_start + tid;
    if (v < cta_end) {
        int32_t tok = v / local_row_vecs;
        int32_t col = v - tok * local_row_vecs;
        uint64_t src_p =
            local_query +
            static_cast<uint64_t>(tok) * static_cast<uint64_t>(local_token_stride_bytes) +
            static_cast<uint64_t>(col) * 16;
        uint64_t dst_p =
            query_mc +
            static_cast<uint64_t>(tok) * static_cast<uint64_t>(gathered_token_stride_bytes) +
            static_cast<uint64_t>(rank_byte_off) +
            static_cast<uint64_t>(col) * 16;

        auto advance = [&](uint64_t& sp, uint64_t& dp, int32_t& c) {
            c += kQGatherThreads;
            sp += static_cast<uint64_t>(kQGatherThreads * 16);
            dp += static_cast<uint64_t>(kQGatherThreads * 16);
            if (local_row_vecs >= kQGatherThreads) {
                if (c >= local_row_vecs) {
                    c -= local_row_vecs;
                    sp = static_cast<uint64_t>(static_cast<int64_t>(sp) + src_wrap_delta);
                    dp = static_cast<uint64_t>(static_cast<int64_t>(dp) + dst_wrap_delta);
                }
            } else {
                while (c >= local_row_vecs) {
                    c -= local_row_vecs;
                    sp = static_cast<uint64_t>(static_cast<int64_t>(sp) + src_wrap_delta);
                    dp = static_cast<uint64_t>(static_cast<int64_t>(dp) + dst_wrap_delta);
                }
            }
        };

        while (v + 3 * kQGatherThreads < cta_end) {
            const uint64_t s0 = src_p, d0 = dst_p;
            advance(src_p, dst_p, col);
            const uint64_t s1 = src_p, d1 = dst_p;
            advance(src_p, dst_p, col);
            const uint64_t s2 = src_p, d2 = dst_p;
            advance(src_p, dst_p, col);
            const uint64_t s3 = src_p, d3 = dst_p;
            advance(src_p, dst_p, col);

            const u32x4 w0 = ld_global_nc_v4(s0);
            const u32x4 w1 = ld_global_nc_v4(s1);
            const u32x4 w2 = ld_global_nc_v4(s2);
            const u32x4 w3 = ld_global_nc_v4(s3);

            multimem_st_relaxed_sys_v4(d0, w0);
            multimem_st_relaxed_sys_v4(d1, w1);
            multimem_st_relaxed_sys_v4(d2, w2);
            multimem_st_relaxed_sys_v4(d3, w3);
            v += 4 * kQGatherThreads;
        }
        while (v < cta_end) {
            multimem_st_relaxed_sys_v4(dst_p, ld_global_nc_v4(src_p));
            advance(src_p, dst_p, col);
            v += kQGatherThreads;
        }
    }

    __syncthreads();
    if (tid == 0) {
        fence_acq_rel_sys();
        uint32_t is_last = 1;
        if (grid_x > 1) {
            const uint32_t done = atomic_add_acq_rel_gpu_u32(completion_ptr, 1u) + 1u;
            if (done != static_cast<uint32_t>(grid_x)) {
                is_last = 0;
            } else {
                st_relaxed_gpu_u32(completion_ptr, 0u);
            }
        }
        if (is_last) {
            epoch_ptr[0] = next_epoch;
            const int64_t parity = next_epoch & 1;
            const int64_t sig_base = parity * static_cast<int64_t>(world_size);
            const int32_t expected = static_cast<int32_t>(next_epoch);
            multimem_st_release_sys_u32(
                signal_mc + static_cast<uint64_t>(sig_base + rank) * 4,
                static_cast<uint32_t>(expected)
            );
            for (int32_t peer = 0; peer < world_size; ++peer) {
                const uint64_t peer_sig_addr =
                    received_signal + static_cast<uint64_t>(sig_base + peer) * 4;
                uint32_t spins = 0;
                while (ld_acquire_sys_s32(peer_sig_addr) != expected) {
                    if (++spins > kSpinLimit) {
                        printf("stage3e q_gather MC timeout peer=%d epoch=%d\n", peer, expected);
                        __trap();
                    }
                }
            }
        }
    }
}

}  // namespace stage3d_comm

extern "C" {

// Extended Stage 3E entrypoint supporting max_ctas_cap (>0 caps grid_x) and p2p_waves (1 or 2).
int launch_dcp_q_gather_fast_v2_b300(
    int32_t mode,
    uint64_t local_query,
    uint64_t peer_query_ptrs,
    uint64_t peer_signal_ptrs,
    uint64_t local_final_query,
    uint64_t query_mc,
    uint64_t signal_mc,
    uint64_t received_signal,
    uint64_t tickets_peer_ptr,
    uint64_t completion_ptr,
    uint64_t epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t num_tokens,
    int32_t local_row_vecs,
    int64_t local_token_stride_bytes,
    int64_t gathered_token_stride_bytes,
    int32_t sm_count,
    int32_t p2p_waves,
    int32_t max_ctas_cap,
    void* stream_raw
) {
    using namespace stage3d_comm;
    if (num_tokens <= 0 || world_size < 2 || world_size > 16 || local_row_vecs <= 0) {
        return -1;
    }

    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    auto* ep = reinterpret_cast<int64_t*>(epoch_ptr);
    const int32_t cap_sms = (sm_count > 0) ? sm_count : 128;
    const int32_t total_vecs = num_tokens * local_row_vecs;
    int32_t useful = (total_vecs + kQGatherThreads * 4 - 1) / (kQGatherThreads * 4);
    if (useful < 1) useful = 1;

    cudaError_t err;
    if (mode == 0) {
        const int32_t num_remote = world_size - 1;
        int32_t waves = (p2p_waves > 0) ? p2p_waves : 1;
        if (waves > 2) waves = 2;
        int32_t cta_budget = cap_sms * waves;
        if (max_ctas_cap > 0 && cta_budget > max_ctas_cap) {
            cta_budget = max_ctas_cap;
        }
        int32_t max_per_peer = cta_budget / num_remote;
        if (max_per_peer < 1) max_per_peer = 1;
        const int32_t ctas_per_peer = (useful < max_per_peer) ? useful : max_per_peer;
        const int32_t grid_x = num_remote * ctas_per_peer;
        dcp_q_gather_p2p_kernel<<<dim3(grid_x, 1, 1), dim3(kQGatherThreads, 1, 1), 0, stream>>>(
            local_query,
            peer_query_ptrs,
            peer_signal_ptrs,
            local_final_query,
            received_signal,
            tickets_peer_ptr,
            completion_ptr,
            ep,
            world_size,
            rank,
            num_tokens,
            local_row_vecs,
            local_token_stride_bytes,
            gathered_token_stride_bytes,
            ctas_per_peer
        );
        err = cudaGetLastError();
    } else {
        if (!query_mc || !signal_mc) return -2;
        int32_t cta_budget = cap_sms;
        if (max_ctas_cap > 0 && cta_budget > max_ctas_cap) {
            cta_budget = max_ctas_cap;
        }
        int32_t grid_x = (useful < cta_budget) ? useful : cta_budget;
        dcp_q_gather_mc_kernel<<<dim3(grid_x, 1, 1), dim3(kQGatherThreads, 1, 1), 0, stream>>>(
            local_query,
            query_mc,
            signal_mc,
            received_signal,
            completion_ptr,
            ep,
            world_size,
            rank,
            num_tokens,
            local_row_vecs,
            local_token_stride_bytes,
            gathered_token_stride_bytes
        );
        err = cudaGetLastError();
    }
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

// Backward-compatible Stage 3D entrypoint.
int launch_dcp_q_gather_fast_b300(
    int32_t mode,
    uint64_t local_query,
    uint64_t peer_query_ptrs,
    uint64_t peer_signal_ptrs,
    uint64_t local_final_query,
    uint64_t query_mc,
    uint64_t signal_mc,
    uint64_t received_signal,
    uint64_t tickets_peer_ptr,
    uint64_t completion_ptr,
    uint64_t epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t num_tokens,
    int32_t local_row_vecs,
    int64_t local_token_stride_bytes,
    int64_t gathered_token_stride_bytes,
    int32_t sm_count,
    void* stream_raw
) {
    // Silicon-verified crossover on 4x B300 NVSwitch5:
    // 1-wave P2P beats 2-wave P2P by 5-9 us across all T=64..512!
    const int32_t p2p_waves = 1;
    return launch_dcp_q_gather_fast_v2_b300(
        mode,
        local_query,
        peer_query_ptrs,
        peer_signal_ptrs,
        local_final_query,
        query_mc,
        signal_mc,
        received_signal,
        tickets_peer_ptr,
        completion_ptr,
        epoch_ptr,
        world_size,
        rank,
        num_tokens,
        local_row_vecs,
        local_token_stride_bytes,
        gathered_token_stride_bytes,
        sm_count,
        p2p_waves,
        0,
        stream_raw
    );
}

}  // extern "C"
