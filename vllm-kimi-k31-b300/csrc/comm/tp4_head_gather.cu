#include "ptx_comm_helpers.cuh"

#include <stdio.h>

namespace stage3d_comm {

static constexpr int kHeadGatherThreads = 256;
static constexpr int kRingSlots = 4;  // 4-slot ring eliminates read_done stalls on K >= 3!

__device__ __forceinline__ int32_t sender_slot_in_peer(int32_t src, int32_t dst) {
    return (src < dst) ? src : (src - 1);
}

// Single-launch 1-wave persistent chunked TP HeadGather [M, S] -> [M, W * S] (BF16).
// - 4-slot symmetric ring inbox [4, W-1, C, S] BF16 (for W=4, C=32, S=40960: 30.0 MiB/rank;
//   C=64: 60.0 MiB/rank; ZERO NVLink multicast objects consumed!).
// - All 3 remote peers push 100% symmetrically across all `num_remote * ctas_per_peer` CTAs
//   using weak st.global.v4.u32 (L2/NVLink write coalescing) + 1 CTA-exit fence.acq_rel.sys.
// - Local rank's 1/W shard is copied evenly across ALL `gridDim.x` CTAs during drain_chunk
//   (at ~7 TB/s HBM, completely off the NVLink push critical path!).
// - 4-slot ring (`slot = cur_epoch & 3`, `need_done = cur_epoch - 4`): chunk k-4 was drained
//   2+ full chunks ago, so read_done is already satisfied with zero NVSwitch round-trip stall!
template <int WORLD_SIZE>
__global__ __launch_bounds__(kHeadGatherThreads, 1) void tp_head_gather_chunked_p2p_kernel(
    uint64_t logits_ptr,         // [M, S] contiguous BF16
    uint64_t out_ptr,            // [M, W * S] contiguous BF16
    uint64_t peer_inbox_ptrs,    // int64[W]: base of each peer's [4, W-1, C, S] BF16 inbox
    uint64_t peer_ready_ptrs,    // int64[W]: base of each peer's [4, W] int64 data_ready
    uint64_t peer_done_ptrs,     // int64[W]: base of each peer's [4, W] int64 read_done
    uint64_t local_inbox_ptr,
    uint64_t local_ready_ptr,
    uint64_t local_done_ptr,
    uint64_t tickets_push_ptr,   // uint32[4 * W], zero-initialized
    uint64_t tickets_copy_ptr,   // uint32[4 * W], zero-initialized
    uint64_t ticket_finish_ptr,  // uint32[1], zero-initialized
    int64_t* __restrict__ epoch_ptr,
    int32_t world_size_rt,
    int32_t rank,
    int32_t num_rows,            // M
    int32_t shard_vecs,          // S * 2 / 16 (S % 8 == 0)
    int32_t chunk_rows,          // C
    int32_t ctas_per_peer
) {
    const int32_t W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size_rt;
    const int32_t num_remote = W - 1;
    const int32_t cta = static_cast<int32_t>(blockIdx.x);
    const int32_t num_ctas = static_cast<int32_t>(gridDim.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t r_idx = cta % num_remote;
    const int32_t p_cta = cta / num_remote;
    const int32_t dest = (rank + 1 + r_idx) % W;

    const int64_t base_epoch = epoch_ptr[0];
    const int32_t num_chunks = (num_rows + chunk_rows - 1) / chunk_rows;

    const int64_t shard_bytes = static_cast<int64_t>(shard_vecs) * 16;
    const int64_t out_row_bytes = shard_bytes * static_cast<int64_t>(W);
    const int64_t out_row_wrap_delta = out_row_bytes - shard_bytes;
    const int64_t peer_slot_bytes = static_cast<int64_t>(chunk_rows) * shard_bytes;
    const int64_t full_slot_bytes = static_cast<int64_t>(num_remote) * peer_slot_bytes;

    const uint64_t dest_inbox_base =
        *reinterpret_cast<const uint64_t*>(peer_inbox_ptrs + static_cast<uint64_t>(dest) * 8) +
        static_cast<uint64_t>(sender_slot_in_peer(rank, dest)) * static_cast<uint64_t>(peer_slot_bytes);
    const uint64_t dest_ready_base =
        *reinterpret_cast<const uint64_t*>(peer_ready_ptrs + static_cast<uint64_t>(dest) * 8);
    const uint64_t dest_done_base =
        *reinterpret_cast<const uint64_t*>(peer_done_ptrs + static_cast<uint64_t>(dest) * 8);

    const uint64_t my_inbox_from_dest =
        local_inbox_ptr +
        static_cast<uint64_t>(sender_slot_in_peer(dest, rank)) * static_cast<uint64_t>(peer_slot_bytes);

    auto advance_out = [&](uint64_t& op, int32_t& col) {
        col += kHeadGatherThreads;
        op += static_cast<uint64_t>(kHeadGatherThreads * 16);
        if (shard_vecs >= kHeadGatherThreads) {
            if (col >= shard_vecs) {
                col -= shard_vecs;
                op = static_cast<uint64_t>(static_cast<int64_t>(op) + out_row_wrap_delta);
            }
        } else {
            while (col >= shard_vecs) {
                col -= shard_vecs;
                op = static_cast<uint64_t>(static_cast<int64_t>(op) + out_row_wrap_delta);
            }
        }
    };

    // Helper: 100% symmetric remote NVLink P2P push for chunk `k` to `dest`.
    auto push_chunk = [&](int32_t k) {
        const int64_t cur_epoch = base_epoch + static_cast<int64_t>(k) + 1;
        const int32_t slot = static_cast<int32_t>(cur_epoch & (kRingSlots - 1));
        const int64_t need_done = cur_epoch - kRingSlots;

        if (need_done > 0) {
            if (tid == 0) {
                const uint64_t done_addr =
                    local_done_ptr + static_cast<uint64_t>(slot * W + dest) * 8;
                uint32_t spins = 0;
                while (ld_acquire_sys_s64(done_addr) < need_done) {
                    if (++spins > kSpinLimit) {
                        printf("stage3d HeadGather wait read_done timeout dest=%d need=%lld\n",
                               dest, static_cast<long long>(need_done));
                        __trap();
                    }
                }
            }
            __syncthreads();
        }

        const int32_t row_start = k * chunk_rows;
        int32_t rows = num_rows - row_start;
        if (rows > chunk_rows) rows = chunk_rows;
        const int32_t total_vecs = rows * shard_vecs;

        const int32_t vecs_per_cta =
            (((total_vecs + ctas_per_peer - 1) / ctas_per_peer + kHeadGatherThreads - 1) /
             kHeadGatherThreads) *
            kHeadGatherThreads;
        const int32_t cta_start = p_cta * vecs_per_cta;
        int32_t cta_end = cta_start + vecs_per_cta;
        if (cta_end > total_vecs) cta_end = total_vecs;

        const uint64_t src_chunk_base =
            logits_ptr + static_cast<uint64_t>(row_start) * static_cast<uint64_t>(shard_bytes);
        const uint64_t dst_chunk_base =
            dest_inbox_base + static_cast<uint64_t>(slot) * static_cast<uint64_t>(full_slot_bytes);

        int32_t v = cta_start + tid;
        if (v < cta_end) {
            uint64_t src_p = src_chunk_base + static_cast<uint64_t>(v) * 16;
            uint64_t dst_p = dst_chunk_base + static_cast<uint64_t>(v) * 16;
            while (v + 3 * kHeadGatherThreads < cta_end) {
                const u32x4 w0 = ld_global_nc_v4(src_p);
                const u32x4 w1 = ld_global_nc_v4(src_p + static_cast<uint64_t>(kHeadGatherThreads * 16));
                const u32x4 w2 = ld_global_nc_v4(src_p + static_cast<uint64_t>(2 * kHeadGatherThreads * 16));
                const u32x4 w3 = ld_global_nc_v4(src_p + static_cast<uint64_t>(3 * kHeadGatherThreads * 16));
                st_global_v4(dst_p, w0);
                st_global_v4(dst_p + static_cast<uint64_t>(kHeadGatherThreads * 16), w1);
                st_global_v4(dst_p + static_cast<uint64_t>(2 * kHeadGatherThreads * 16), w2);
                st_global_v4(dst_p + static_cast<uint64_t>(3 * kHeadGatherThreads * 16), w3);
                src_p += static_cast<uint64_t>(4 * kHeadGatherThreads * 16);
                dst_p += static_cast<uint64_t>(4 * kHeadGatherThreads * 16);
                v += 4 * kHeadGatherThreads;
            }
            while (v < cta_end) {
                st_global_v4(dst_p, ld_global_nc_v4(src_p));
                src_p += static_cast<uint64_t>(kHeadGatherThreads * 16);
                dst_p += static_cast<uint64_t>(kHeadGatherThreads * 16);
                v += kHeadGatherThreads;
            }
        }

        __syncthreads();
        if (tid == 0) {
            fence_acq_rel_sys();
            const uint64_t t_addr =
                tickets_push_ptr + static_cast<uint64_t>(slot * W + dest) * 4;
            uint32_t is_last = 1;
            if (ctas_per_peer > 1) {
                const uint32_t done = atomic_add_acq_rel_gpu_u32(t_addr, 1u) + 1u;
                if (done != static_cast<uint32_t>(ctas_per_peer)) {
                    is_last = 0;
                } else {
                    st_relaxed_gpu_u32(t_addr, 0u);
                }
            }
            if (is_last) {
                // Every CTA already completed fence_acq_rel_sys before atom_acq_rel_gpu;
                // st_release_sys publishes cur_epoch without a redundant second fence.
                st_release_sys_s64(
                    dest_ready_base + static_cast<uint64_t>(slot * W + rank) * 8,
                    cur_epoch
                );
            }
        }
    };

    // Helper: copy chunk `k` local shard (all grid CTAs) + remote inbox from `dest` -> out.
    auto drain_chunk = [&](int32_t k) {
        const int64_t cur_epoch = base_epoch + static_cast<int64_t>(k) + 1;
        const int32_t slot = static_cast<int32_t>(cur_epoch & (kRingSlots - 1));

        const int32_t row_start = k * chunk_rows;
        int32_t rows = num_rows - row_start;
        if (rows > chunk_rows) rows = chunk_rows;
        const int32_t total_vecs = rows * shard_vecs;

        // Overlap local 1/W shard copy (split across ALL grid CTAs!) BEFORE waiting on dest_ready!
        {
            const int32_t self_vecs_per_cta =
                (((total_vecs + num_ctas - 1) / num_ctas + kHeadGatherThreads - 1) /
                 kHeadGatherThreads) *
                kHeadGatherThreads;
            const int32_t s_start = cta * self_vecs_per_cta;
            int32_t s_end = s_start + self_vecs_per_cta;
            if (s_end > total_vecs) s_end = total_vecs;

            int32_t v = s_start + tid;
            if (v < s_end) {
                int32_t r = v / shard_vecs;
                int32_t c = v - r * shard_vecs;
                uint64_t in_p =
                    logits_ptr +
                    static_cast<uint64_t>(row_start) * static_cast<uint64_t>(shard_bytes) +
                    static_cast<uint64_t>(v) * 16;
                uint64_t out_p =
                    out_ptr +
                    static_cast<uint64_t>(row_start + r) * static_cast<uint64_t>(out_row_bytes) +
                    static_cast<uint64_t>(rank) * static_cast<uint64_t>(shard_bytes) +
                    static_cast<uint64_t>(c) * 16;

                while (v + 3 * kHeadGatherThreads < s_end) {
                    const uint64_t o0 = out_p; advance_out(out_p, c);
                    const uint64_t o1 = out_p; advance_out(out_p, c);
                    const uint64_t o2 = out_p; advance_out(out_p, c);
                    const uint64_t o3 = out_p; advance_out(out_p, c);

                    const u32x4 w0 = ld_global_nc_v4(in_p);
                    const u32x4 w1 = ld_global_nc_v4(in_p + static_cast<uint64_t>(kHeadGatherThreads * 16));
                    const u32x4 w2 = ld_global_nc_v4(in_p + static_cast<uint64_t>(2 * kHeadGatherThreads * 16));
                    const u32x4 w3 = ld_global_nc_v4(in_p + static_cast<uint64_t>(3 * kHeadGatherThreads * 16));

                    st_global_v4(o0, w0);
                    st_global_v4(o1, w1);
                    st_global_v4(o2, w2);
                    st_global_v4(o3, w3);
                    in_p += static_cast<uint64_t>(4 * kHeadGatherThreads * 16);
                    v += 4 * kHeadGatherThreads;
                }
                while (v < s_end) {
                    st_global_v4(out_p, ld_global_nc_v4(in_p));
                    advance_out(out_p, c);
                    in_p += static_cast<uint64_t>(kHeadGatherThreads * 16);
                    v += kHeadGatherThreads;
                }
            }
        }

        // Wait until `dest` published data_ready[slot, dest] >= cur_epoch locally.
        if (tid == 0) {
            const uint64_t ready_addr =
                local_ready_ptr + static_cast<uint64_t>(slot * W + dest) * 8;
            uint32_t spins = 0;
            while (ld_acquire_sys_s64(ready_addr) < cur_epoch) {
                if (++spins > kSpinLimit) {
                    printf("stage3d HeadGather wait data_ready timeout dest=%d cur=%lld\n",
                           dest, static_cast<long long>(cur_epoch));
                    __trap();
                }
            }
        }
        __syncthreads();

        const int32_t vecs_per_cta =
            (((total_vecs + ctas_per_peer - 1) / ctas_per_peer + kHeadGatherThreads - 1) /
             kHeadGatherThreads) *
            kHeadGatherThreads;
        const int32_t cta_start = p_cta * vecs_per_cta;
        int32_t cta_end = cta_start + vecs_per_cta;
        if (cta_end > total_vecs) cta_end = total_vecs;

        const uint64_t in_chunk_base =
            my_inbox_from_dest + static_cast<uint64_t>(slot) * static_cast<uint64_t>(full_slot_bytes);
        const uint64_t out_chunk_base =
            out_ptr +
            static_cast<uint64_t>(row_start) * static_cast<uint64_t>(out_row_bytes) +
            static_cast<uint64_t>(dest) * static_cast<uint64_t>(shard_bytes);

        int32_t v = cta_start + tid;
        if (v < cta_end) {
            int32_t r = v / shard_vecs;
            int32_t c = v - r * shard_vecs;
            uint64_t in_p = in_chunk_base + static_cast<uint64_t>(v) * 16;
            uint64_t out_p =
                out_chunk_base +
                static_cast<uint64_t>(r) * static_cast<uint64_t>(out_row_bytes) +
                static_cast<uint64_t>(c) * 16;

            while (v + 3 * kHeadGatherThreads < cta_end) {
                const uint64_t o0 = out_p; advance_out(out_p, c);
                const uint64_t o1 = out_p; advance_out(out_p, c);
                const uint64_t o2 = out_p; advance_out(out_p, c);
                const uint64_t o3 = out_p; advance_out(out_p, c);

                const u32x4 w0 = ld_global_nc_v4(in_p);
                const u32x4 w1 = ld_global_nc_v4(in_p + static_cast<uint64_t>(kHeadGatherThreads * 16));
                const u32x4 w2 = ld_global_nc_v4(in_p + static_cast<uint64_t>(2 * kHeadGatherThreads * 16));
                const u32x4 w3 = ld_global_nc_v4(in_p + static_cast<uint64_t>(3 * kHeadGatherThreads * 16));

                st_global_v4(o0, w0);
                st_global_v4(o1, w1);
                st_global_v4(o2, w2);
                st_global_v4(o3, w3);

                in_p += static_cast<uint64_t>(4 * kHeadGatherThreads * 16);
                v += 4 * kHeadGatherThreads;
            }
            while (v < cta_end) {
                st_global_v4(out_p, ld_global_nc_v4(in_p));
                advance_out(out_p, c);
                in_p += static_cast<uint64_t>(kHeadGatherThreads * 16);
                v += kHeadGatherThreads;
            }
        }

        // Signal `dest` that all local CTAs finished reading inbox[slot].
        // Only local fence_acq_rel_gpu + st_release_sys is required (no redundant fence_sys!).
        __syncthreads();
        if (tid == 0) {
            fence_acq_rel_gpu();
            const uint64_t t_addr =
                tickets_copy_ptr + static_cast<uint64_t>(slot * W + dest) * 4;
            uint32_t is_last = 1;
            if (ctas_per_peer > 1) {
                const uint32_t done = atomic_add_acq_rel_gpu_u32(t_addr, 1u) + 1u;
                if (done != static_cast<uint32_t>(ctas_per_peer)) {
                    is_last = 0;
                } else {
                    st_relaxed_gpu_u32(t_addr, 0u);
                }
            }
            if (is_last) {
                st_release_sys_s64(
                    dest_done_base + static_cast<uint64_t>(slot * W + rank) * 8,
                    cur_epoch
                );
            }
        }
    };

    // 2-stage software-pipelined chunk loop over 4-slot ring:
    //   push(0), then for k=1..K-1: push(k) + drain(k-1), then drain(K-1).
    push_chunk(0);
    for (int32_t k = 1; k < num_chunks; ++k) {
        push_chunk(k);
        drain_chunk(k - 1);
    }
    drain_chunk(num_chunks - 1);

    __syncthreads();
    if (tid == 0) {
        if (num_ctas == 1) {
            epoch_ptr[0] = base_epoch + static_cast<int64_t>(num_chunks);
        } else {
            const uint32_t done = atomic_add_acq_rel_gpu_u32(ticket_finish_ptr, 1u) + 1u;
            if (done == static_cast<uint32_t>(num_ctas)) {
                st_relaxed_gpu_u32(ticket_finish_ptr, 0u);
                epoch_ptr[0] = base_epoch + static_cast<int64_t>(num_chunks);
            }
        }
    }
}

}  // namespace stage3d_comm

extern "C" {

int launch_tp_head_gather_chunked_b300(
    uint64_t logits_ptr,
    uint64_t out_ptr,
    uint64_t peer_inbox_ptrs,
    uint64_t peer_ready_ptrs,
    uint64_t peer_done_ptrs,
    uint64_t local_inbox_ptr,
    uint64_t local_ready_ptr,
    uint64_t local_done_ptr,
    uint64_t tickets_push_ptr,
    uint64_t tickets_copy_ptr,
    uint64_t ticket_finish_ptr,
    uint64_t epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t num_rows,
    int32_t shard_cols,
    int32_t chunk_rows,
    int32_t sm_count,
    void* stream_raw
) {
    using namespace stage3d_comm;
    if (num_rows <= 0 || chunk_rows <= 0 || world_size < 2 || world_size > 8 ||
        shard_cols <= 0 || (shard_cols % 8) != 0) {
        return -1;
    }

    const int32_t shard_vecs = shard_cols / 8;  // BF16: 8 elems = 16 bytes
    const int32_t num_remote = world_size - 1;
    const int32_t cap_sms = (sm_count > 0) ? sm_count : 128;

    int32_t max_ctas_per_peer = cap_sms / num_remote;
    if (max_ctas_per_peer < 1) max_ctas_per_peer = 1;
    const int32_t first_chunk_rows = (num_rows < chunk_rows) ? num_rows : chunk_rows;
    int32_t useful =
        (first_chunk_rows * shard_vecs + kHeadGatherThreads * 4 - 1) / (kHeadGatherThreads * 4);
    if (useful < 1) useful = 1;
    const int32_t ctas_per_peer = (useful < max_ctas_per_peer) ? useful : max_ctas_per_peer;
    const int32_t grid_x = num_remote * ctas_per_peer;

    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    int64_t* ep = reinterpret_cast<int64_t*>(epoch_ptr);

    cudaError_t err;
    if (world_size == 4) {
        tp_head_gather_chunked_p2p_kernel<4><<<dim3(grid_x, 1, 1), dim3(kHeadGatherThreads, 1, 1), 0, stream>>>(
            logits_ptr, out_ptr, peer_inbox_ptrs, peer_ready_ptrs, peer_done_ptrs,
            local_inbox_ptr, local_ready_ptr, local_done_ptr,
            tickets_push_ptr, tickets_copy_ptr, ticket_finish_ptr,
            ep, world_size, rank, num_rows, shard_vecs, chunk_rows, ctas_per_peer
        );
        err = cudaGetLastError();
    } else if (world_size == 2) {
        tp_head_gather_chunked_p2p_kernel<2><<<dim3(grid_x, 1, 1), dim3(kHeadGatherThreads, 1, 1), 0, stream>>>(
            logits_ptr, out_ptr, peer_inbox_ptrs, peer_ready_ptrs, peer_done_ptrs,
            local_inbox_ptr, local_ready_ptr, local_done_ptr,
            tickets_push_ptr, tickets_copy_ptr, ticket_finish_ptr,
            ep, world_size, rank, num_rows, shard_vecs, chunk_rows, ctas_per_peer
        );
        err = cudaGetLastError();
    } else if (world_size == 8) {
        tp_head_gather_chunked_p2p_kernel<8><<<dim3(grid_x, 1, 1), dim3(kHeadGatherThreads, 1, 1), 0, stream>>>(
            logits_ptr, out_ptr, peer_inbox_ptrs, peer_ready_ptrs, peer_done_ptrs,
            local_inbox_ptr, local_ready_ptr, local_done_ptr,
            tickets_push_ptr, tickets_copy_ptr, ticket_finish_ptr,
            ep, world_size, rank, num_rows, shard_vecs, chunk_rows, ctas_per_peer
        );
        err = cudaGetLastError();
    } else {
        tp_head_gather_chunked_p2p_kernel<0><<<dim3(grid_x, 1, 1), dim3(kHeadGatherThreads, 1, 1), 0, stream>>>(
            logits_ptr, out_ptr, peer_inbox_ptrs, peer_ready_ptrs, peer_done_ptrs,
            local_inbox_ptr, local_ready_ptr, local_done_ptr,
            tickets_push_ptr, tickets_copy_ptr, ticket_finish_ptr,
            ep, world_size, rank, num_rows, shard_vecs, chunk_rows, ctas_per_peer
        );
        err = cudaGetLastError();
    }
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

}  // extern "C"
