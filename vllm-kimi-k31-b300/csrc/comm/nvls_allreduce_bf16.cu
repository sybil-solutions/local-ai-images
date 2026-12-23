#include "ptx_comm_helpers.cuh"

#include <stdio.h>

namespace stage3d_comm {

static constexpr int kNvlsARThreads = 256;

// Single-launch 1-wave NVLS 2-shot BF16 AllReduce (SM103a multimem.ld_reduce + multimem.st).
// Eliminates Lamport dirty-clear writes (13.24 MB at M=462), reduces NVLink5 RX by 28.6%
// vs FlashInfer twoshotAllreduceKernel (8.28 MB vs 11.59 MB at M=462, H=7168, TP=4), and
// runs in 1 single resident wave (<= sm_count CTAs vs 3,234 CTAs in twoshotAllreduceKernel).
//
// Protocol (ping-pong slot = next_epoch & 1, 100% CUDA-Graph safe via device epoch_ptr):
//   Stage 1: All `grid_x` CTAs copy `input` -> `symm_in[slot]`. Last CTA issues
//            `multimem.st.release.sys` to `sig_mc[slot, 0, rank]`, waits for all `W` peers,
//            and publishes local `local_phase[0] = next_epoch` (single L2-cached poll for
//            other CTAs — zero NVLink polling storm!).
//   Stage 2: All `grid_x` CTAs reduce this rank's 1/W partition of `mc_in[slot]` using
//            4x-pipelined `multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2`, broadcast
//            via `multimem.st.relaxed.sys.global.v4.f32` into `mc_out[slot]`, AND write
//            this rank's 1/W partition directly into `output` (saving 25% of Stage 3 reads!).
//   Stage 3: Last CTA publishes `sig_mc[slot, 1, rank]`, waits all `W` peers, advances
//            `epoch_ptr[0] = next_epoch`, and publishes `local_phase[1] = next_epoch`.
//            All CTAs copy the remaining (W-1)/W slices from `symm_out[slot]` -> `output`.
//
// Resident-wave invariant: grid_x <= sm_count and __launch_bounds__(256, 2) ensures all
// CTAs are co-resident simultaneously, making intra-kernel CTA barriers deadlock-free.
__global__ __launch_bounds__(kNvlsARThreads, 2) void nvls_allreduce_bf16_2shot_kernel(
    uint64_t input_ptr,
    uint64_t output_ptr,
    uint64_t symm_in_local,   // [2, max_vecs] u32x4
    uint64_t symm_out_local,  // [2, max_vecs] u32x4
    uint64_t mc_in_ptr,       // multicast [2, max_vecs] u32x4
    uint64_t mc_out_ptr,      // multicast [2, max_vecs] u32x4
    uint64_t sig_local_ptr,   // local [2, 2, W] int32
    uint64_t sig_mc_ptr,      // multicast [2, 2, W] int32
    uint64_t barrier_cnt_ptr, // local uint32[2], zero-initialized
    uint64_t local_phase_ptr, // local int32[2], zero-initialized
    int64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t total_vecs,       // (num_elems) / 8 (BF16: 8 elems = 16B)
    int32_t slot_stride_vecs  // max_vecs per ping-pong slot
) {
    const int32_t cta = static_cast<int32_t>(blockIdx.x);
    const int32_t grid_x = static_cast<int32_t>(gridDim.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int64_t next_epoch = epoch_ptr[0] + 1;
    const int32_t expected = static_cast<int32_t>(next_epoch);
    const int64_t parity = next_epoch & 1;
    const uint64_t slot_byte_off = static_cast<uint64_t>(parity) * static_cast<uint64_t>(slot_stride_vecs) * 16;

    const uint64_t in_slot_local = symm_in_local + slot_byte_off;
    const uint64_t out_slot_local = symm_out_local + slot_byte_off;
    const uint64_t in_slot_mc = mc_in_ptr + slot_byte_off;
    const uint64_t out_slot_mc = mc_out_ptr + slot_byte_off;

    // -------------------------------------------------------------------------
    // Stage 1: Copy input -> local symmetric input slot (8 TB/s HBM) + NVLS barrier 0
    // -------------------------------------------------------------------------
    {
        const int32_t vecs_per_cta =
            (((total_vecs + grid_x - 1) / grid_x + kNvlsARThreads - 1) / kNvlsARThreads) *
            kNvlsARThreads;
        const int32_t s = cta * vecs_per_cta;
        int32_t e = s + vecs_per_cta;
        if (e > total_vecs) e = total_vecs;

        int32_t v = s + tid;
        while (v + 3 * kNvlsARThreads < e) {
            const u32x4 w0 = ld_global_nc_v4(input_ptr + static_cast<uint64_t>(v) * 16);
            const u32x4 w1 = ld_global_nc_v4(input_ptr + static_cast<uint64_t>(v + kNvlsARThreads) * 16);
            const u32x4 w2 = ld_global_nc_v4(input_ptr + static_cast<uint64_t>(v + 2 * kNvlsARThreads) * 16);
            const u32x4 w3 = ld_global_nc_v4(input_ptr + static_cast<uint64_t>(v + 3 * kNvlsARThreads) * 16);
            st_global_v4(in_slot_local + static_cast<uint64_t>(v) * 16, w0);
            st_global_v4(in_slot_local + static_cast<uint64_t>(v + kNvlsARThreads) * 16, w1);
            st_global_v4(in_slot_local + static_cast<uint64_t>(v + 2 * kNvlsARThreads) * 16, w2);
            st_global_v4(in_slot_local + static_cast<uint64_t>(v + 3 * kNvlsARThreads) * 16, w3);
            v += 4 * kNvlsARThreads;
        }
        while (v < e) {
            st_global_v4(
                in_slot_local + static_cast<uint64_t>(v) * 16,
                ld_global_nc_v4(input_ptr + static_cast<uint64_t>(v) * 16)
            );
            v += kNvlsARThreads;
        }
    }

    __syncthreads();
    if (tid == 0) {
        fence_acq_rel_sys();
        uint32_t is_last = 1;
        if (grid_x > 1) {
            const uint32_t done = atomic_add_acq_rel_gpu_u32(barrier_cnt_ptr, 1u) + 1u;
            if (done != static_cast<uint32_t>(grid_x)) {
                is_last = 0;
            } else {
                st_relaxed_gpu_u32(barrier_cnt_ptr, 0u);
            }
        }
        if (is_last) {
            const int64_t sig_base0 = (parity * 2 + 0) * static_cast<int64_t>(world_size);
            multimem_st_release_sys_u32(
                sig_mc_ptr + static_cast<uint64_t>(sig_base0 + rank) * 4,
                static_cast<uint32_t>(expected)
            );
            for (int32_t peer = 0; peer < world_size; ++peer) {
                const uint64_t addr = sig_local_ptr + static_cast<uint64_t>(sig_base0 + peer) * 4;
                uint32_t spins = 0;
                while (ld_acquire_sys_s32(addr) != expected) {
                    if (++spins > kSpinLimit) {
                        printf("stage3e nvls_ar phase0 timeout peer=%d epoch=%d\n", peer, expected);
                        __trap();
                    }
                }
            }
            st_release_gpu_s32(local_phase_ptr, expected);
        } else {
            uint32_t spins = 0;
            while (ld_acquire_gpu_s32(local_phase_ptr) != expected) {
                if (++spins > kSpinLimit) {
                    printf("stage3e nvls_ar local phase0 timeout epoch=%d\n", expected);
                    __trap();
                }
            }
        }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Stage 2: NVLS SHARP multimem.ld_reduce on rank's 1/W slice -> multimem.st + local output
    // -------------------------------------------------------------------------
    const int32_t chunk_vecs = (total_vecs + world_size - 1) / world_size;
    const int32_t my_start = rank * chunk_vecs;
    int32_t my_end = my_start + chunk_vecs;
    if (my_end > total_vecs) my_end = total_vecs;
    const int32_t my_len = (my_end > my_start) ? (my_end - my_start) : 0;

    if (my_len > 0) {
        const int32_t vecs_per_cta =
            (((my_len + grid_x - 1) / grid_x + kNvlsARThreads - 1) / kNvlsARThreads) *
            kNvlsARThreads;
        const int32_t s = my_start + cta * vecs_per_cta;
        int32_t e = s + vecs_per_cta;
        if (e > my_end) e = my_end;

        int32_t v = s + tid;
        while (v + 3 * kNvlsARThreads < e) {
            const uint64_t off0 = static_cast<uint64_t>(v) * 16;
            const uint64_t off1 = static_cast<uint64_t>(v + kNvlsARThreads) * 16;
            const uint64_t off2 = static_cast<uint64_t>(v + 2 * kNvlsARThreads) * 16;
            const uint64_t off3 = static_cast<uint64_t>(v + 3 * kNvlsARThreads) * 16;

            const u32x4 r0 = multimem_ld_reduce_add_bf16x2_v4(in_slot_mc + off0);
            const u32x4 r1 = multimem_ld_reduce_add_bf16x2_v4(in_slot_mc + off1);
            const u32x4 r2 = multimem_ld_reduce_add_bf16x2_v4(in_slot_mc + off2);
            const u32x4 r3 = multimem_ld_reduce_add_bf16x2_v4(in_slot_mc + off3);

            multimem_st_relaxed_sys_v4(out_slot_mc + off0, r0);
            multimem_st_relaxed_sys_v4(out_slot_mc + off1, r1);
            multimem_st_relaxed_sys_v4(out_slot_mc + off2, r2);
            multimem_st_relaxed_sys_v4(out_slot_mc + off3, r3);

            st_global_v4(output_ptr + off0, r0);
            st_global_v4(output_ptr + off1, r1);
            st_global_v4(output_ptr + off2, r2);
            st_global_v4(output_ptr + off3, r3);
            v += 4 * kNvlsARThreads;
        }
        while (v < e) {
            const uint64_t off = static_cast<uint64_t>(v) * 16;
            const u32x4 r = multimem_ld_reduce_add_bf16x2_v4(in_slot_mc + off);
            multimem_st_relaxed_sys_v4(out_slot_mc + off, r);
            st_global_v4(output_ptr + off, r);
            v += kNvlsARThreads;
        }
    }

    // -------------------------------------------------------------------------
    // Stage 3: NVLS barrier 1 + copy peers' (W-1)/W reduced slices -> output
    // -------------------------------------------------------------------------
    __syncthreads();
    if (tid == 0) {
        fence_acq_rel_sys();
        uint32_t is_last = 1;
        if (grid_x > 1) {
            const uint32_t done = atomic_add_acq_rel_gpu_u32(barrier_cnt_ptr + 4, 1u) + 1u;
            if (done != static_cast<uint32_t>(grid_x)) {
                is_last = 0;
            } else {
                st_relaxed_gpu_u32(barrier_cnt_ptr + 4, 0u);
            }
        }
        if (is_last) {
            epoch_ptr[0] = next_epoch;
            const int64_t sig_base1 = (parity * 2 + 1) * static_cast<int64_t>(world_size);
            multimem_st_release_sys_u32(
                sig_mc_ptr + static_cast<uint64_t>(sig_base1 + rank) * 4,
                static_cast<uint32_t>(expected)
            );
            for (int32_t peer = 0; peer < world_size; ++peer) {
                const uint64_t addr = sig_local_ptr + static_cast<uint64_t>(sig_base1 + peer) * 4;
                uint32_t spins = 0;
                while (ld_acquire_sys_s32(addr) != expected) {
                    if (++spins > kSpinLimit) {
                        printf("stage3e nvls_ar phase1 timeout peer=%d epoch=%d\n", peer, expected);
                        __trap();
                    }
                }
            }
            st_release_gpu_s32(local_phase_ptr + 4, expected);
        } else {
            uint32_t spins = 0;
            while (ld_acquire_gpu_s32(local_phase_ptr + 4) != expected) {
                if (++spins > kSpinLimit) {
                    printf("stage3e nvls_ar local phase1 timeout epoch=%d\n", expected);
                    __trap();
                }
            }
        }
    }
    __syncthreads();

    // Copy the remaining (W-1) peers' slices from local symm_out -> output.
    for (int32_t peer = 0; peer < world_size; ++peer) {
        if (peer == rank) continue;
        const int32_t p_start = peer * chunk_vecs;
        int32_t p_end = p_start + chunk_vecs;
        if (p_end > total_vecs) p_end = total_vecs;
        const int32_t p_len = (p_end > p_start) ? (p_end - p_start) : 0;
        if (p_len <= 0) continue;

        const int32_t vecs_per_cta =
            (((p_len + grid_x - 1) / grid_x + kNvlsARThreads - 1) / kNvlsARThreads) *
            kNvlsARThreads;
        const int32_t s = p_start + cta * vecs_per_cta;
        int32_t e = s + vecs_per_cta;
        if (e > p_end) e = p_end;

        int32_t v = s + tid;
        while (v + 3 * kNvlsARThreads < e) {
            const uint64_t off0 = static_cast<uint64_t>(v) * 16;
            const uint64_t off1 = static_cast<uint64_t>(v + kNvlsARThreads) * 16;
            const uint64_t off2 = static_cast<uint64_t>(v + 2 * kNvlsARThreads) * 16;
            const uint64_t off3 = static_cast<uint64_t>(v + 3 * kNvlsARThreads) * 16;
            const u32x4 w0 = ld_global_nc_v4(out_slot_local + off0);
            const u32x4 w1 = ld_global_nc_v4(out_slot_local + off1);
            const u32x4 w2 = ld_global_nc_v4(out_slot_local + off2);
            const u32x4 w3 = ld_global_nc_v4(out_slot_local + off3);
            st_global_v4(output_ptr + off0, w0);
            st_global_v4(output_ptr + off1, w1);
            st_global_v4(output_ptr + off2, w2);
            st_global_v4(output_ptr + off3, w3);
            v += 4 * kNvlsARThreads;
        }
        while (v < e) {
            const uint64_t off = static_cast<uint64_t>(v) * 16;
            st_global_v4(output_ptr + off, ld_global_nc_v4(out_slot_local + off));
            v += kNvlsARThreads;
        }
    }
}

}  // namespace stage3d_comm

extern "C" {

int launch_nvls_allreduce_bf16_b300(
    uint64_t input_ptr,
    uint64_t output_ptr,
    uint64_t symm_in_local,
    uint64_t symm_out_local,
    uint64_t mc_in_ptr,
    uint64_t mc_out_ptr,
    uint64_t sig_local_ptr,
    uint64_t sig_mc_ptr,
    uint64_t barrier_cnt_ptr,
    uint64_t local_phase_ptr,
    uint64_t epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t num_elems,
    int32_t max_elems_per_slot,
    int32_t sm_count,
    void* stream_raw
) {
    using namespace stage3d_comm;
    if (num_elems <= 0 || (num_elems % 8) != 0 || world_size < 2 || world_size > 16 ||
        !mc_in_ptr || !mc_out_ptr || !sig_mc_ptr || num_elems > max_elems_per_slot) {
        return -1;
    }
    const int32_t total_vecs = num_elems / 8;
    const int32_t slot_stride_vecs = max_elems_per_slot / 8;
    const int32_t cap_sms = (sm_count > 0) ? sm_count : 128;
    const int32_t chunk_vecs = (total_vecs + world_size - 1) / world_size;
    int32_t useful = (chunk_vecs + kNvlsARThreads - 1) / kNvlsARThreads;
    if (useful < 1) useful = 1;
    // Strictly <= cap_sms (1 single resident wave) for deadlock-free intra-kernel barriers.
    const int32_t grid_x = (useful < cap_sms) ? useful : cap_sms;

    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    auto* ep = reinterpret_cast<int64_t*>(epoch_ptr);
    nvls_allreduce_bf16_2shot_kernel<<<dim3(grid_x, 1, 1), dim3(kNvlsARThreads, 1, 1), 0, stream>>>(
        input_ptr,
        output_ptr,
        symm_in_local,
        symm_out_local,
        mc_in_ptr,
        mc_out_ptr,
        sig_local_ptr,
        sig_mc_ptr,
        barrier_cnt_ptr,
        local_phase_ptr,
        ep,
        world_size,
        rank,
        total_vecs,
        slot_stride_vecs
    );
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

}  // extern "C"
