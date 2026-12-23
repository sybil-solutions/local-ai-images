#include "ptx_comm_helpers.cuh"

#include <stdio.h>

namespace stage3d_comm {

static constexpr int kTopKThreads = 256;

// Helper: copy [cta_start, cta_end) of packed 16B vectors -> strided inbox slot.
__device__ __forceinline__ void copy_topk_slice_256(
    uint64_t packed_ptr,
    uint64_t inbox_base,
    int32_t local_row_vecs,
    int64_t row_stride_bytes,
    int64_t row_wrap_delta,
    int32_t cta_start,
    int32_t cta_end,
    int32_t tid
) {
    int32_t v = cta_start + tid;
    if (v >= cta_end) return;

    int32_t r = v / local_row_vecs;
    int32_t c = v - r * local_row_vecs;
    uint64_t src_p = packed_ptr + static_cast<uint64_t>(v) * 16;
    uint64_t dst_p =
        inbox_base +
        static_cast<uint64_t>(r) * static_cast<uint64_t>(row_stride_bytes) +
        static_cast<uint64_t>(c) * 16;

    auto advance_dst = [&](uint64_t& dp, int32_t& col) {
        col += kTopKThreads;
        dp += static_cast<uint64_t>(kTopKThreads * 16);
        if (local_row_vecs >= kTopKThreads) {
            if (col >= local_row_vecs) {
                col -= local_row_vecs;
                dp = static_cast<uint64_t>(static_cast<int64_t>(dp) + row_wrap_delta);
            }
        } else {
            while (col >= local_row_vecs) {
                col -= local_row_vecs;
                dp = static_cast<uint64_t>(static_cast<int64_t>(dp) + row_wrap_delta);
            }
        }
    };

    while (v + 3 * kTopKThreads < cta_end) {
        const uint64_t d0 = dst_p;
        advance_dst(dst_p, c);
        const uint64_t d1 = dst_p;
        advance_dst(dst_p, c);
        const uint64_t d2 = dst_p;
        advance_dst(dst_p, c);
        const uint64_t d3 = dst_p;
        advance_dst(dst_p, c);

        const u32x4 w0 = ld_global_nc_v4(src_p);
        const u32x4 w1 = ld_global_nc_v4(src_p + static_cast<uint64_t>(kTopKThreads * 16));
        const u32x4 w2 = ld_global_nc_v4(src_p + static_cast<uint64_t>(2 * kTopKThreads * 16));
        const u32x4 w3 = ld_global_nc_v4(src_p + static_cast<uint64_t>(3 * kTopKThreads * 16));

        st_global_v4(d0, w0);
        st_global_v4(d1, w1);
        st_global_v4(d2, w2);
        st_global_v4(d3, w3);

        src_p += static_cast<uint64_t>(4 * kTopKThreads * 16);
        v += 4 * kTopKThreads;
    }
    while (v < cta_end) {
        st_global_v4(dst_p, ld_global_nc_v4(src_p));
        advance_dst(dst_p, c);
        src_p += static_cast<uint64_t>(kTopKThreads * 16);
        v += kTopKThreads;
    }
}

// Mode 0 (Stage 3E upgraded):
//   - __launch_bounds__(256, 2) guarantees >= 2 CTAs/SM co-residency with dcp_q_gather
//     under MLA_INDEXER_OVERLAP=1 (zero 4-GPU NVLink deadlock!).
//   - Symmetric remote P2P push + balanced post-push local HBM self-copy across all CTAs.
template <bool USE_PDL>
__global__ __launch_bounds__(kTopKThreads, 2) void topk_fused_push_wait_p2p_kernel(
    uint64_t packed_ptr,          // [rows, candidates_per_rank, 2] fp32
    uint64_t peer_inbox_ptrs,     // int64[W]: peer bases of [2, max_rows, W, cand, 2] fp32
    uint64_t peer_sig_ptrs,       // int64[W]: peer bases of [2, W] int64 received_signal
    uint64_t local_inbox_ptr,
    uint64_t local_sig_ptr,       // local [2, W] int64 received_signal
    int64_t* __restrict__ write_seq_ptr,
    uint64_t tickets_peer_ptr,    // uint32[W], zero-initialized
    uint64_t done_all_ptr,        // uint32[1], zero-initialized
    int32_t world_size,
    int32_t my_rank,
    int32_t num_rows,
    int32_t max_rows,
    int32_t local_row_vecs,       // candidates_per_rank * 2 * 4 / 16 (1024 for topk=2048)
    int32_t ctas_per_peer
) {
    const int32_t cta = static_cast<int32_t>(blockIdx.x);
    const int32_t num_ctas = static_cast<int32_t>(gridDim.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t num_remote = world_size - 1;
    const int32_t r_idx = cta % num_remote;
    const int32_t p_cta = cta / num_remote;
    const int32_t dest = (my_rank + 1 + r_idx) % world_size;

    const int64_t cur_seq = write_seq_ptr[0];
    const int32_t slot = static_cast<int32_t>(cur_seq & 1);
    const int64_t next_epoch = cur_seq + 1;

    const int64_t local_row_bytes = static_cast<int64_t>(local_row_vecs) * 16;
    const int64_t row_stride_bytes = static_cast<int64_t>(world_size) * local_row_bytes;
    const int64_t row_wrap_delta = row_stride_bytes - local_row_bytes;
    const int64_t slot_bytes = static_cast<int64_t>(max_rows) * row_stride_bytes;
    const int64_t rank_offset_bytes =
        static_cast<int64_t>(slot) * slot_bytes + static_cast<int64_t>(my_rank) * local_row_bytes;

    const uint64_t dest_inbox_base =
        *reinterpret_cast<const uint64_t*>(peer_inbox_ptrs + static_cast<uint64_t>(dest) * 8) +
        static_cast<uint64_t>(rank_offset_bytes);
    const uint64_t self_inbox_base = local_inbox_ptr + static_cast<uint64_t>(rank_offset_bytes);

    const int32_t total_vecs = num_rows * local_row_vecs;

    if constexpr (USE_PDL) {
        gdc_wait();
    }

    // 1. Symmetric remote P2P push FIRST.
    {
        const int32_t vecs_per_cta =
            (((total_vecs + ctas_per_peer - 1) / ctas_per_peer + kTopKThreads - 1) / kTopKThreads) *
            kTopKThreads;
        const int32_t cta_start = p_cta * vecs_per_cta;
        int32_t cta_end = cta_start + vecs_per_cta;
        if (cta_end > total_vecs) cta_end = total_vecs;

        copy_topk_slice_256(
            packed_ptr, dest_inbox_base, local_row_vecs,
            row_stride_bytes, row_wrap_delta, cta_start, cta_end, tid
        );
    }

    // 2. Balanced local HBM self-copy across ALL `num_ctas` CTAs (hidden behind NVLink drain!).
    {
        const int32_t self_vecs_per_cta =
            (((total_vecs + num_ctas - 1) / num_ctas + kTopKThreads - 1) / kTopKThreads) *
            kTopKThreads;
        const int32_t self_start = cta * self_vecs_per_cta;
        int32_t self_end = self_start + self_vecs_per_cta;
        if (self_end > total_vecs) self_end = total_vecs;

        copy_topk_slice_256(
            packed_ptr, self_inbox_base, local_row_vecs,
            row_stride_bytes, row_wrap_delta, self_start, self_end, tid
        );
    }

    __syncthreads();
    if (tid == 0) {
        fence_acq_rel_sys();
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
                *reinterpret_cast<const uint64_t*>(peer_sig_ptrs + static_cast<uint64_t>(dest) * 8) +
                static_cast<uint64_t>(slot * world_size + my_rank) * 8;
            st_release_sys_s64(peer_sig_addr, next_epoch);
        }

        uint32_t is_grid_last = 1;
        if (num_ctas > 1) {
            const uint32_t gd = atomic_add_acq_rel_gpu_u32(done_all_ptr, 1u) + 1u;
            if (gd != static_cast<uint32_t>(num_ctas)) {
                is_grid_last = 0;
            } else {
                st_relaxed_gpu_u32(done_all_ptr, 0u);
            }
        }
        if (is_grid_last) {
            write_seq_ptr[0] = next_epoch;
            for (int32_t peer = 0; peer < world_size; ++peer) {
                if (peer == my_rank) continue;
                const uint64_t sig_addr =
                    local_sig_ptr + static_cast<uint64_t>(slot * world_size + peer) * 8;
                uint32_t spins = 0;
                while (ld_acquire_sys_s64(sig_addr) != next_epoch) {
                    if (++spins > kSpinLimit) {
                        printf("stage3e topk fused P2P timeout peer=%d epoch=%lld\n",
                               peer, static_cast<long long>(next_epoch));
                        __trap();
                    }
                }
            }
            if constexpr (USE_PDL) {
                gdc_launch_dependents();
            }
        }
    }
}

// Mode 1 (Stage 3E upgraded): Fused NVLS multicast push + multicast signal + local wait.
// __launch_bounds__(256, 2) guarantees >= 2 CTAs/SM co-residency with dcp_q_gather
// under MLA_INDEXER_OVERLAP=1 (actual: 48 regs, 0 SMEM -> 5 CTAs/SM).
template <bool USE_PDL>
__global__ __launch_bounds__(kTopKThreads, 2) void topk_fused_push_wait_mc_kernel(
    uint64_t packed_ptr,
    uint64_t inbox_mc_ptr,
    uint64_t sig_mc_ptr,          // multicast base of [2, W] int64 received_signal
    uint64_t local_sig_ptr,       // local [2, W] int64 received_signal
    int64_t* __restrict__ write_seq_ptr,
    uint64_t done_all_ptr,        // uint32[1], zero-initialized
    int32_t world_size,
    int32_t my_rank,
    int32_t num_rows,
    int32_t max_rows,
    int32_t local_row_vecs
) {
    const int32_t cta = static_cast<int32_t>(blockIdx.x);
    const int32_t num_ctas = static_cast<int32_t>(gridDim.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int64_t cur_seq = write_seq_ptr[0];
    const int32_t slot = static_cast<int32_t>(cur_seq & 1);
    const int64_t next_epoch = cur_seq + 1;

    const int64_t local_row_bytes = static_cast<int64_t>(local_row_vecs) * 16;
    const int64_t row_stride_bytes = static_cast<int64_t>(world_size) * local_row_bytes;
    const int64_t row_wrap_delta = row_stride_bytes - local_row_bytes;
    const int64_t slot_bytes = static_cast<int64_t>(max_rows) * row_stride_bytes;
    const uint64_t base_mc =
        inbox_mc_ptr +
        static_cast<uint64_t>(slot) * static_cast<uint64_t>(slot_bytes) +
        static_cast<uint64_t>(my_rank) * static_cast<uint64_t>(local_row_bytes);

    const int32_t total_vecs = num_rows * local_row_vecs;
    const int32_t vecs_per_cta =
        (((total_vecs + num_ctas - 1) / num_ctas + kTopKThreads - 1) / kTopKThreads) *
        kTopKThreads;
    const int32_t cta_start = cta * vecs_per_cta;
    int32_t cta_end = cta_start + vecs_per_cta;
    if (cta_end > total_vecs) cta_end = total_vecs;

    if constexpr (USE_PDL) {
        gdc_wait();
    }

    int32_t v = cta_start + tid;
    if (v < cta_end) {
        int32_t r = v / local_row_vecs;
        int32_t c = v - r * local_row_vecs;
        uint64_t src_p = packed_ptr + static_cast<uint64_t>(v) * 16;
        uint64_t dst_p =
            base_mc +
            static_cast<uint64_t>(r) * static_cast<uint64_t>(row_stride_bytes) +
            static_cast<uint64_t>(c) * 16;

        auto advance_dst = [&](uint64_t& dp, int32_t& col) {
            col += kTopKThreads;
            dp += static_cast<uint64_t>(kTopKThreads * 16);
            if (local_row_vecs >= kTopKThreads) {
                if (col >= local_row_vecs) {
                    col -= local_row_vecs;
                    dp = static_cast<uint64_t>(static_cast<int64_t>(dp) + row_wrap_delta);
                }
            } else {
                while (col >= local_row_vecs) {
                    col -= local_row_vecs;
                    dp = static_cast<uint64_t>(static_cast<int64_t>(dp) + row_wrap_delta);
                }
            }
        };

        while (v + 3 * kTopKThreads < cta_end) {
            const uint64_t d0 = dst_p;
            advance_dst(dst_p, c);
            const uint64_t d1 = dst_p;
            advance_dst(dst_p, c);
            const uint64_t d2 = dst_p;
            advance_dst(dst_p, c);
            const uint64_t d3 = dst_p;
            advance_dst(dst_p, c);

            const u32x4 w0 = ld_global_nc_v4(src_p);
            const u32x4 w1 = ld_global_nc_v4(src_p + static_cast<uint64_t>(kTopKThreads * 16));
            const u32x4 w2 = ld_global_nc_v4(src_p + static_cast<uint64_t>(2 * kTopKThreads * 16));
            const u32x4 w3 = ld_global_nc_v4(src_p + static_cast<uint64_t>(3 * kTopKThreads * 16));

            multimem_st_relaxed_sys_v4(d0, w0);
            multimem_st_relaxed_sys_v4(d1, w1);
            multimem_st_relaxed_sys_v4(d2, w2);
            multimem_st_relaxed_sys_v4(d3, w3);

            src_p += static_cast<uint64_t>(4 * kTopKThreads * 16);
            v += 4 * kTopKThreads;
        }
        while (v < cta_end) {
            multimem_st_relaxed_sys_v4(dst_p, ld_global_nc_v4(src_p));
            advance_dst(dst_p, c);
            src_p += static_cast<uint64_t>(kTopKThreads * 16);
            v += kTopKThreads;
        }
    }

    __syncthreads();
    if (tid == 0) {
        fence_acq_rel_sys();
        uint32_t is_last = 1;
        if (num_ctas > 1) {
            const uint32_t done = atomic_add_acq_rel_gpu_u32(done_all_ptr, 1u) + 1u;
            if (done != static_cast<uint32_t>(num_ctas)) {
                is_last = 0;
            } else {
                st_relaxed_gpu_u32(done_all_ptr, 0u);
            }
        }
        if (is_last) {
            write_seq_ptr[0] = next_epoch;
            const int32_t sig_val = static_cast<int32_t>(next_epoch);
            multimem_st_release_sys_u32(
                sig_mc_ptr + static_cast<uint64_t>(slot * world_size + my_rank) * 8,
                static_cast<uint32_t>(sig_val)
            );
            for (int32_t peer = 0; peer < world_size; ++peer) {
                const uint64_t sig_addr =
                    local_sig_ptr + static_cast<uint64_t>(slot * world_size + peer) * 8;
                uint32_t spins = 0;
                while (ld_acquire_sys_s32(sig_addr) != sig_val) {
                    if (++spins > kSpinLimit) {
                        printf("stage3e topk fused MC timeout peer=%d epoch=%d\n", peer, sig_val);
                        __trap();
                    }
                }
            }
            if constexpr (USE_PDL) {
                gdc_launch_dependents();
            }
        }
    }
}

}  // namespace stage3d_comm

extern "C" {

int launch_topk_fused_push_wait_v2_b300(
    int32_t mode,
    uint64_t packed_ptr,
    uint64_t peer_inbox_ptrs,
    uint64_t peer_sig_ptrs,
    uint64_t local_inbox_ptr,
    uint64_t inbox_mc_ptr,
    uint64_t sig_mc_ptr,
    uint64_t local_sig_ptr,
    uint64_t write_seq_ptr,
    uint64_t tickets_peer_ptr,
    uint64_t done_all_ptr,
    int32_t world_size,
    int32_t my_rank,
    int32_t num_rows,
    int32_t max_rows,
    int32_t local_row_vecs,
    int32_t sm_count,
    int32_t use_pdl,
    int32_t max_ctas_cap,
    void* stream_raw
) {
    using namespace stage3d_comm;
    if (num_rows <= 0 || world_size < 2 || world_size > 16 || local_row_vecs <= 0) {
        return -1;
    }

    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    auto* ws = reinterpret_cast<int64_t*>(write_seq_ptr);
    int32_t cap_sms = (sm_count > 0) ? sm_count : 128;
    if (max_ctas_cap > 0 && cap_sms > max_ctas_cap) {
        cap_sms = max_ctas_cap;
    }
    const int32_t total_vecs = num_rows * local_row_vecs;
    int32_t useful = (total_vecs + kTopKThreads * 4 - 1) / (kTopKThreads * 4);
    if (useful < 1) useful = 1;

    cudaError_t err;
    if (mode == 0) {
        const int32_t num_remote = world_size - 1;
        int32_t max_per_peer = cap_sms / num_remote;
        if (max_per_peer < 1) max_per_peer = 1;
        const int32_t ctas_per_peer = (useful < max_per_peer) ? useful : max_per_peer;
        const int32_t grid_x = num_remote * ctas_per_peer;
        if (use_pdl) {
            err = launch_with_optional_pdl(
                topk_fused_push_wait_p2p_kernel<true>,
                grid_x,
                kTopKThreads,
                true,
                stream,
                packed_ptr,
                peer_inbox_ptrs,
                peer_sig_ptrs,
                local_inbox_ptr,
                local_sig_ptr,
                ws,
                tickets_peer_ptr,
                done_all_ptr,
                world_size,
                my_rank,
                num_rows,
                max_rows,
                local_row_vecs,
                ctas_per_peer
            );
        } else {
            err = launch_with_optional_pdl(
                topk_fused_push_wait_p2p_kernel<false>,
                grid_x,
                kTopKThreads,
                false,
                stream,
                packed_ptr,
                peer_inbox_ptrs,
                peer_sig_ptrs,
                local_inbox_ptr,
                local_sig_ptr,
                ws,
                tickets_peer_ptr,
                done_all_ptr,
                world_size,
                my_rank,
                num_rows,
                max_rows,
                local_row_vecs,
                ctas_per_peer
            );
        }
    } else {
        if (!inbox_mc_ptr || !sig_mc_ptr) return -2;
        int32_t grid_x = (useful < cap_sms) ? useful : cap_sms;
        if (use_pdl) {
            err = launch_with_optional_pdl(
                topk_fused_push_wait_mc_kernel<true>,
                grid_x,
                kTopKThreads,
                true,
                stream,
                packed_ptr,
                inbox_mc_ptr,
                sig_mc_ptr,
                local_sig_ptr,
                ws,
                done_all_ptr,
                world_size,
                my_rank,
                num_rows,
                max_rows,
                local_row_vecs
            );
        } else {
            err = launch_with_optional_pdl(
                topk_fused_push_wait_mc_kernel<false>,
                grid_x,
                kTopKThreads,
                false,
                stream,
                packed_ptr,
                inbox_mc_ptr,
                sig_mc_ptr,
                local_sig_ptr,
                ws,
                done_all_ptr,
                world_size,
                my_rank,
                num_rows,
                max_rows,
                local_row_vecs
            );
        }
    }
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int launch_topk_fused_push_wait_b300(
    int32_t mode,
    uint64_t packed_ptr,
    uint64_t peer_inbox_ptrs,
    uint64_t peer_sig_ptrs,
    uint64_t local_inbox_ptr,
    uint64_t inbox_mc_ptr,
    uint64_t sig_mc_ptr,
    uint64_t local_sig_ptr,
    uint64_t write_seq_ptr,
    uint64_t tickets_peer_ptr,
    uint64_t done_all_ptr,
    int32_t world_size,
    int32_t my_rank,
    int32_t num_rows,
    int32_t max_rows,
    int32_t local_row_vecs,
    int32_t sm_count,
    int32_t use_pdl,
    void* stream_raw
) {
    return launch_topk_fused_push_wait_v2_b300(
        mode,
        packed_ptr,
        peer_inbox_ptrs,
        peer_sig_ptrs,
        local_inbox_ptr,
        inbox_mc_ptr,
        sig_mc_ptr,
        local_sig_ptr,
        write_seq_ptr,
        tickets_peer_ptr,
        done_all_ptr,
        world_size,
        my_rank,
        num_rows,
        max_rows,
        local_row_vecs,
        sm_count,
        use_pdl,
        0,
        stream_raw
    );
}

}  // extern "C"
