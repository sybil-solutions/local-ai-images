// Stage 3E Track 2 — Hardened Native SM103a (B300) KDA Conv Compact & Persistent Mamba Align Kernels
//
// Forensic Fixes over Stage 3D Track 4 (resolves Run D1a COLD 8K C=64 Xid 31 MMU Fault):
//   FIX #1 (CRITICAL — Run D1a Xid 31 Root Cause):
//     `state_elem_sizes` is allocated as `torch.int32` in `vllm/v1/worker/mamba_utils.py:888`,
//     NOT `int64`! Reading it as `const int64_t*` packed two int32s (2, 2) -> 0x200000002 (~8.59 GB/elem)
//     -> ~79 TB copy walk past KV-cache VMM bounds -> instant `Xid 31 ACCESS_TYPE_VIRT_READ` on the
//     first 2,304-token Mamba boundary crossing, AND read 2x past end of `state_elem_sizes` for
//     state_idx >= num_states/2. Fixed to `const int32_t*` widened to `int64_t`.
//   FIX #2 (CRITICAL — Second Silent Dtype Mismatch):
//     `idx_mapping` is allocated as `torch.int64` in `vllm/v1/worker/gpu/model_runner.py:1625`
//     and `input_batch.py:162`, NOT `int32`! Reading it as `const int32_t*` dropped the second half
//     of every batch and duplicated req_idx=0 across N/2 CTAs (data races + corruption).
//     Fixed via explicit `idx_mapping_is_i64` supporting both `int64` (prod) and `int32` (tests).
//   FIX #3 (`kda_compact_conv_state_b300_kernel` Aliasing & Negative-Shift Safety):
//     Stage 3D stored `boundary_values` to `bnd_base` BEFORE loading `final_values` from `src_base`.
//     Whenever `bnd_idx == src_idx` (every boundary crossing!) and `commit_len <= conv_history_len`,
//     the boundary write overwrote `src_base` before `final_values` read it!
//     Fixed to match Triton's exact load-all-before-store order:
//       1) load `final_values` from untouched `src_base`
//       2) load `boundary_values` from untouched `src_base` (guarded on `bnd_idx > null_block_id && bnd_idx >= 0 && bnd_len > 0`)
//       3) store `boundary_values` to `bnd_base`
//       4) store `final_values` to `dst_base`
//     Also guards `commit_len <= 0`, `src_idx < 0`, `dst_idx < 0`, `conv_history_len` bounds.
//   FIX #4 (`mamba_align_postprocess` & `precopy` Negative-Index / Bounds Safety):
//     In `postprocess`, when `new_comp < block_size` (`new_blk == 0`) and `num_acc >= new_comp + 1`
//     (e.g. `new_comp == 0, num_acc == 1`), `aligned_new_computed >= num_tok_running` evaluated true
//     and produced `dest_blk_idx = -1` -> OOB negative read `bt[bt_row - 1]`!
//     Also guarded `src_blk_idx < 0`, `dst_col < 0` in `precopy`, `col >= block_table_cols`,
//     `src_col + token_bias >= block_table_cols`, `token_bias < 0`, `req_idx >= max_reqs`,
//     `num_states > MAX_STATES_SMEM`, `elem_size <= 0`, `inner_size <= 0`, and `base_addr == 0`.

#include <cuda_runtime.h>
#include <stdint.h>

namespace mamba_conv_b300 {

static constexpr int MAX_BATCH_SMEM = 512;
static constexpr int MAX_STATES_SMEM = 512;

__device__ __forceinline__ uint4 ld_global_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ int32_t load_req_idx(
    const void* __restrict__ idx_mapping,
    int32_t idx_mapping_is_i64,
    int32_t b
) {
    if (idx_mapping == nullptr) return b;
    if (idx_mapping_is_i64) {
        int64_t v = reinterpret_cast<const int64_t*>(idx_mapping)[b];
        if (v < 0 || v > 0x7fffffffLL) return -1;
        return static_cast<int32_t>(v);
    }
    return reinterpret_cast<const int32_t*>(idx_mapping)[b];
}

// =========================================================================
// Kernel 1: Coalesced 128-bit Global LDG.E.128/STG.E.128 KDA Conv Compaction
// Specialized fast path for conv_history_len <= 3 (Kimi-K3 short_conv_kernel_size=4)
// and zero-spill general path for conv_history_len <= 8.
// 100% overlap-safe for ALL aliasing cases: dst==src, bnd==src, bnd==dst!
// =========================================================================
template <int MAX_HIST, bool ALIGN_MODE>
__global__ __launch_bounds__(128, 8)
void kda_compact_conv_state_b300_kernel(
    const int64_t* __restrict__ conv_state_base_addrs,
    const int64_t* __restrict__ conv_state_block_strides,
    const int64_t* __restrict__ conv_state_token_strides,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ final_state_indices,
    const int32_t* __restrict__ boundary_state_indices,
    const int32_t* __restrict__ boundary_recovery_lens,
    int32_t null_block_id,
    int32_t conv_dim_u4,        // conv_dim / 8 (9216 / 8 = 1152)
    int32_t conv_history_len,   // 3 (Kimi-K3) or <= MAX_HIST
    int64_t stride_state_indices
) {
    const int32_t pid_d = blockIdx.x;
    const int32_t pid_b = blockIdx.y;
    const int32_t pid_l = blockIdx.z;

    if (conv_history_len <= 0 || conv_history_len > MAX_HIST) return;

    const int64_t src_idx = static_cast<int64_t>(state_indices[pid_b * stride_state_indices]);
    if (src_idx <= null_block_id || src_idx < 0) return;

    const int32_t commit_len = commit_lens[pid_b];
    if (commit_len <= 0) return;

    const int64_t dst_idx = static_cast<int64_t>(final_state_indices[pid_b]);
    if (dst_idx <= null_block_id || dst_idx < 0) return;

    const int32_t d_u4 = pid_d * 128 + threadIdx.x;
    if (d_u4 >= conv_dim_u4) return;

    const uintptr_t base_addr = static_cast<uintptr_t>(conv_state_base_addrs[pid_l]);
    if (base_addr == 0) return;
    const int64_t block_stride_u4 = conv_state_block_strides[pid_l] >> 3;
    const int64_t token_stride_u4 = conv_state_token_strides[pid_l] >> 3;

    uint4* base_u4 = reinterpret_cast<uint4*>(base_addr);
    const uint4* src_base = base_u4 + src_idx * block_stride_u4 + d_u4;
    uint4* dst_base = base_u4 + dst_idx * block_stride_u4 + d_u4;

    const int64_t shift_final = static_cast<int64_t>(commit_len - 1);

    if constexpr (MAX_HIST == 3) {
        // STEP 1: Load ALL final_values from untouched src_base into registers BEFORE any store!
        uint4 v0 = (0 < conv_history_len) ? ld_global_u4(src_base + (shift_final + 0) * token_stride_u4) : make_uint4(0, 0, 0, 0);
        uint4 v1 = (1 < conv_history_len) ? ld_global_u4(src_base + (shift_final + 1) * token_stride_u4) : make_uint4(0, 0, 0, 0);
        uint4 v2 = (2 < conv_history_len) ? ld_global_u4(src_base + (shift_final + 2) * token_stride_u4) : make_uint4(0, 0, 0, 0);

        // STEP 2 & 3: If ALIGN_MODE & valid boundary, load boundary_values from untouched src_base
        // BEFORE storing to bnd_base (100% safe for bnd==src, dst==src, bnd==dst!).
        if constexpr (ALIGN_MODE) {
            const int64_t bnd_idx = static_cast<int64_t>(boundary_state_indices[pid_b]);
            const int32_t bnd_len = boundary_recovery_lens[pid_b];
            if (bnd_idx > null_block_id && bnd_idx >= 0 && bnd_len > 0) {
                const int64_t shift_bnd = static_cast<int64_t>(bnd_len - 1);
                uint4* bnd_base = base_u4 + bnd_idx * block_stride_u4 + d_u4;
                uint4 b0 = (0 < conv_history_len) ? ld_global_u4(src_base + (shift_bnd + 0) * token_stride_u4) : make_uint4(0, 0, 0, 0);
                uint4 b1 = (1 < conv_history_len) ? ld_global_u4(src_base + (shift_bnd + 1) * token_stride_u4) : make_uint4(0, 0, 0, 0);
                uint4 b2 = (2 < conv_history_len) ? ld_global_u4(src_base + (shift_bnd + 2) * token_stride_u4) : make_uint4(0, 0, 0, 0);
                if (0 < conv_history_len) st_global_u4(bnd_base + 0 * token_stride_u4, b0);
                if (1 < conv_history_len) st_global_u4(bnd_base + 1 * token_stride_u4, b1);
                if (2 < conv_history_len) st_global_u4(bnd_base + 2 * token_stride_u4, b2);
            }
        }

        // STEP 4: Store final_values to dst_base (if bnd_idx == dst_idx, final wins, matching Triton).
        if (0 < conv_history_len) st_global_u4(dst_base + 0 * token_stride_u4, v0);
        if (1 < conv_history_len) st_global_u4(dst_base + 1 * token_stride_u4, v1);
        if (2 < conv_history_len) st_global_u4(dst_base + 2 * token_stride_u4, v2);
    } else {
        // General path (4 <= conv_history_len <= 8): stage final_values in per-thread SMEM
        // (zero register spills, no __syncthreads needed since each thread owns its own slot).
        __shared__ uint4 s_fv[MAX_HIST][128];
        const int tx = threadIdx.x;
        for (int h = 0; h < conv_history_len; ++h) {
            s_fv[h][tx] = ld_global_u4(src_base + (shift_final + h) * token_stride_u4);
        }
        if constexpr (ALIGN_MODE) {
            const int64_t bnd_idx = static_cast<int64_t>(boundary_state_indices[pid_b]);
            const int32_t bnd_len = boundary_recovery_lens[pid_b];
            if (bnd_idx > null_block_id && bnd_idx >= 0 && bnd_len > 0) {
                const int64_t shift_bnd = static_cast<int64_t>(bnd_len - 1);
                uint4* bnd_base = base_u4 + bnd_idx * block_stride_u4 + d_u4;
                // shift_bnd >= 0 -> ascending h reads (shift_bnd + h) >= h, 100% overlap-safe!
                for (int h = 0; h < conv_history_len; ++h) {
                    uint4 bv = ld_global_u4(src_base + (shift_bnd + h) * token_stride_u4);
                    st_global_u4(bnd_base + h * token_stride_u4, bv);
                }
            }
        }
        for (int h = 0; h < conv_history_len; ++h) {
            st_global_u4(dst_base + h * token_stride_u4, s_fv[h][tx]);
        }
    }
}

// =========================================================================
// Helper: vectorized byte copy (128-bit uint4 fast path + safe misaligned fallback)
// Matches mamba_utils.py's exact alignment safety on Blackwell/B300.
// =========================================================================
__device__ __forceinline__ void copy_region_cta(
    uintptr_t src_addr,
    uintptr_t dst_addr,
    int64_t copy_bytes,
    int tid,
    int nthreads
) {
    if (copy_bytes <= 0 || src_addr == dst_addr) return;
    if (((src_addr ^ dst_addr) & 15) == 0) {
        int64_t head = (16 - (dst_addr & 15)) & 15;
        if (head > copy_bytes) head = copy_bytes;
        uint8_t* d8 = reinterpret_cast<uint8_t*>(dst_addr);
        const uint8_t* s8 = reinterpret_cast<const uint8_t*>(src_addr);
        if (tid < head) {
            d8[tid] = s8[tid];
        }
        int64_t body_bytes = copy_bytes - head;
        int64_t n_u4 = body_bytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst_addr + head);
        const uint4* s4 = reinterpret_cast<const uint4*>(src_addr + head);
        for (int64_t i = tid; i < n_u4; i += nthreads) {
            st_global_u4(d4 + i, ld_global_u4(s4 + i));
        }
        int64_t tail_off = head + (n_u4 << 4);
        int64_t tail = copy_bytes - tail_off;
        if (tid < tail) {
            d8[tail_off + tid] = s8[tail_off + tid];
        }
    } else if (((src_addr ^ dst_addr) & 7) == 0) {
        int64_t head = (8 - (dst_addr & 7)) & 7;
        if (head > copy_bytes) head = copy_bytes;
        uint8_t* d8 = reinterpret_cast<uint8_t*>(dst_addr);
        const uint8_t* s8 = reinterpret_cast<const uint8_t*>(src_addr);
        if (tid < head) d8[tid] = s8[tid];
        int64_t body_bytes = copy_bytes - head;
        int64_t n_u8 = body_bytes >> 3;
        uint64_t* du = reinterpret_cast<uint64_t*>(dst_addr + head);
        const uint64_t* su = reinterpret_cast<const uint64_t*>(src_addr + head);
        for (int64_t i = tid; i < n_u8; i += nthreads) {
            du[i] = su[i];
        }
        int64_t tail_off = head + (n_u8 << 3);
        int64_t tail = copy_bytes - tail_off;
        if (tid < tail) d8[tail_off + tid] = s8[tail_off + tid];
    } else {
        uint8_t* d8 = reinterpret_cast<uint8_t*>(dst_addr);
        const uint8_t* s8 = reinterpret_cast<const uint8_t*>(src_addr);
        for (int64_t i = tid; i < copy_bytes; i += nthreads) {
            d8[i] = s8[i];
        }
    }
}

// Compute copy (src_addr, dst_addr, copy_bytes) for one (req_idx, state_idx) in token-major or dim-first layout.
// Mirrors _copy_mamba_state_block in vllm/v1/worker/mamba_utils.py with full bounds & dtype safety.
__device__ __forceinline__ void copy_one_state_block(
    int32_t state_idx,
    int32_t req_idx,
    int32_t src_col,
    int32_t dst_col,
    int32_t token_bias,
    const int64_t* __restrict__ block_table_ptrs,
    int64_t block_table_stride_req,
    int32_t block_table_cols,
    const int64_t* __restrict__ state_base_addrs,
    const int64_t* __restrict__ state_block_strides,
    const int32_t* __restrict__ state_elem_sizes,   // FIX #1: int32 matching mamba_utils.py:888!
    const int64_t* __restrict__ state_inner_sizes,
    const int32_t* __restrict__ state_conv_widths,
    const int32_t* __restrict__ state_group_indices,
    const int32_t* __restrict__ state_dim_row_count,
    const int64_t* __restrict__ state_dim_row_stride,
    bool conv_state_dim_first,
    int tid,
    int nthreads
) {
    if (req_idx < 0 || src_col < 0 || dst_col < 0 || token_bias < 0) return;
    if (src_col >= block_table_cols || dst_col >= block_table_cols) return;

    const int32_t conv_width = state_conv_widths[state_idx];
    const int32_t group_idx = state_group_indices[state_idx];
    if (group_idx < 0) return;
    const uintptr_t bt_addr = static_cast<uintptr_t>(block_table_ptrs[group_idx]);
    if (bt_addr == 0) return;
    const int32_t* bt = reinterpret_cast<const int32_t*>(bt_addr);
    const int64_t bt_row = static_cast<int64_t>(req_idx) * block_table_stride_req;

    const uintptr_t base_addr = static_cast<uintptr_t>(state_base_addrs[state_idx]);
    const int64_t block_stride = state_block_strides[state_idx];
    const int64_t elem_size = static_cast<int64_t>(state_elem_sizes[state_idx]);
    const int64_t inner_size = state_inner_sizes[state_idx];
    if (base_addr == 0 || block_stride < 0 || elem_size <= 0 || inner_size <= 0) return;

    if (conv_width > 0) {
        // Conv state: shift window by token_bias
        const int32_t src_blk = bt[bt_row + src_col];
        const int32_t dst_blk = bt[bt_row + dst_col];
        if (src_blk < 0 || dst_blk < 0) return;
        const int32_t remain = conv_width - token_bias;
        if (remain <= 0) return;
        if (src_blk == dst_blk && token_bias == 0) return;

        const int32_t dim_rows = state_dim_row_count[state_idx];
        if (conv_state_dim_first && dim_rows > 0) {
            const int64_t row_stride = state_dim_row_stride[state_idx];
            const int64_t src_tok_off = static_cast<int64_t>(token_bias) * elem_size;
            const uintptr_t sb = base_addr + static_cast<int64_t>(src_blk) * block_stride + src_tok_off;
            const uintptr_t db = base_addr + static_cast<int64_t>(dst_blk) * block_stride;
            if (elem_size == 2) {
                for (int32_t r = tid; r < dim_rows; r += nthreads) {
                    const uint16_t* sp = reinterpret_cast<const uint16_t*>(sb + r * row_stride);
                    uint16_t* dp = reinterpret_cast<uint16_t*>(db + r * row_stride);
                    for (int32_t t = 0; t < remain; ++t) dp[t] = sp[t];
                }
            } else if (elem_size == 4) {
                for (int32_t r = tid; r < dim_rows; r += nthreads) {
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(sb + r * row_stride);
                    uint32_t* dp = reinterpret_cast<uint32_t*>(db + r * row_stride);
                    for (int32_t t = 0; t < remain; ++t) dp[t] = sp[t];
                }
            } else {
                const int64_t row_bytes = static_cast<int64_t>(remain) * elem_size;
                for (int32_t r = tid; r < dim_rows; r += nthreads) {
                    const uint8_t* sp = reinterpret_cast<const uint8_t*>(sb + r * row_stride);
                    uint8_t* dp = reinterpret_cast<uint8_t*>(db + r * row_stride);
                    for (int64_t b = 0; b < row_bytes; ++b) dp[b] = sp[b];
                }
            }
        } else {
            // Token-major contiguous region: [remain, d_inner]
            const int64_t row_bytes = inner_size * elem_size;
            if (src_blk != dst_blk || token_bias == 0) {
                const uintptr_t sa = base_addr + static_cast<int64_t>(src_blk) * block_stride
                                   + static_cast<int64_t>(token_bias) * row_bytes;
                const uintptr_t da = base_addr + static_cast<int64_t>(dst_blk) * block_stride;
                copy_region_cta(sa, da, static_cast<int64_t>(remain) * row_bytes, tid, nthreads);
            } else {
                // Memmove-safe left shift within the same block (low-to-high with CTA barrier between tokens)
                const uintptr_t sb = base_addr + static_cast<int64_t>(src_blk) * block_stride;
                for (int32_t t = 0; t < remain; ++t) {
                    const uintptr_t sa = sb + static_cast<int64_t>(t + token_bias) * row_bytes;
                    const uintptr_t da = sb + static_cast<int64_t>(t) * row_bytes;
                    copy_region_cta(sa, da, row_bytes, tid, nthreads);
                    __syncthreads();
                }
            }
        }
    } else if (conv_width == 0) {
        // Temporal SSM state: block [src_col + token_bias] -> [dst_col]
        const int32_t t_src_col = src_col + token_bias;
        if (t_src_col < 0 || t_src_col >= block_table_cols) return;
        const int32_t src_blk = bt[bt_row + t_src_col];
        const int32_t dst_blk = bt[bt_row + dst_col];
        if (src_blk < 0 || dst_blk < 0 || src_blk == dst_blk) return;
        const uintptr_t sa = base_addr + static_cast<int64_t>(src_blk) * block_stride;
        const uintptr_t da = base_addr + static_cast<int64_t>(dst_blk) * block_stride;
        copy_region_cta(sa, da, inner_size * elem_size, tid, nthreads);
    } else {
        // Positional state (conv_width < 0): whole block [src_col] -> [dst_col]
        const int32_t src_blk = bt[bt_row + src_col];
        const int32_t dst_blk = bt[bt_row + dst_col];
        if (src_blk < 0 || dst_blk < 0 || src_blk == dst_blk) return;
        const uintptr_t sa = base_addr + static_cast<int64_t>(src_blk) * block_stride;
        const uintptr_t da = base_addr + static_cast<int64_t>(dst_blk) * block_stride;
        copy_region_cta(sa, da, inner_size * elem_size, tid, nthreads);
    }
}

// =========================================================================
// Kernel 2A: Persistent 148-CTA Mamba Align Precopy
// =========================================================================
__global__ __launch_bounds__(256, 2)
void mamba_align_precopy_persistent_b300_kernel(
    const int32_t* __restrict__ mamba_state_idx,
    const int32_t* __restrict__ src_col_ptr,
    const int32_t* __restrict__ token_bias_ptr,
    const int64_t* __restrict__ block_table_ptrs,
    int64_t block_table_stride_req,
    int32_t block_table_cols,
    const int64_t* __restrict__ state_base_addrs,
    const int64_t* __restrict__ state_block_strides,
    const int32_t* __restrict__ state_elem_sizes,   // FIX #1: int32!
    const int64_t* __restrict__ state_inner_sizes,
    const int32_t* __restrict__ state_conv_widths,
    const int32_t* __restrict__ state_group_indices,
    const int32_t* __restrict__ state_dim_row_count,
    const int64_t* __restrict__ state_dim_row_stride,
    const void* __restrict__ idx_mapping,           // FIX #2: int64 or int32 (nullable)!
    int32_t idx_mapping_is_i64,
    int32_t num_reqs,
    int32_t max_reqs,
    int32_t num_states,
    int32_t conv_state_dim_first,
    int32_t zero_temporal_token_bias
) {
    __shared__ int32_t s_req[MAX_BATCH_SMEM];
    __shared__ int32_t s_src[MAX_BATCH_SMEM];
    __shared__ int32_t s_dst[MAX_BATCH_SMEM];
    __shared__ int32_t s_bias[MAX_BATCH_SMEM];
    __shared__ int32_t s_count;

    const int tid = threadIdx.x;
    // Deterministic parallel Warp-0 ballot compaction: identical ascending order across all 148 CTAs!
    if (tid < 32) {
        int32_t cnt = 0;
        const uint32_t lower_mask = (1u << tid) - 1u;
        for (int32_t base = 0; base < num_reqs; base += 32) {
            int32_t b = base + tid;
            bool active = false;
            int32_t req_idx = -1, sc = -1, dc = -1, bias = 0;
            if (b < num_reqs) {
                req_idx = load_req_idx(idx_mapping, idx_mapping_is_i64, b);
                if (req_idx >= 0 && req_idx < max_reqs) {
                    sc = src_col_ptr[req_idx];
                    dc = mamba_state_idx[req_idx];
                    // FIX #4: guard dc >= 0 and both cols < block_table_cols!
                    if (sc >= 0 && dc >= 0 && sc != dc &&
                        sc < block_table_cols && dc < block_table_cols) {
                        bias = token_bias_ptr[req_idx];
                        if (bias >= 0) {
                            active = true;
                        }
                    }
                }
            }
            uint32_t mask = __ballot_sync(0xffffffffu, active);
            if (active) {
                int32_t pos = cnt + __popc(mask & lower_mask);
                if (pos < MAX_BATCH_SMEM) {
                    s_req[pos] = req_idx;
                    s_src[pos] = sc;
                    s_dst[pos] = dc;
                    s_bias[pos] = bias;
                }
            }
            cnt += __popc(mask);
        }
        if (tid == 0) s_count = cnt < MAX_BATCH_SMEM ? cnt : MAX_BATCH_SMEM;
    }
    __syncthreads();

    const int32_t n_active = s_count;
    if (n_active == 0) return;

    const int32_t total_tasks = n_active * num_states;
    for (int32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int32_t ai = task / num_states;
        const int32_t si = task % num_states;
        int32_t bias = s_bias[ai];
        if (zero_temporal_token_bias && state_conv_widths[si] <= 0) {
            bias = 0;
        }
        copy_one_state_block(
            si, s_req[ai], s_src[ai], s_dst[ai], bias,
            block_table_ptrs, block_table_stride_req, block_table_cols,
            state_base_addrs, state_block_strides, state_elem_sizes,
            state_inner_sizes, state_conv_widths, state_group_indices,
            state_dim_row_count, state_dim_row_stride,
            conv_state_dim_first != 0,
            tid, blockDim.x
        );
    }
}

// =========================================================================
// Kernel 2B: Persistent 148-CTA Mamba Align Postprocess
// Exact mirror of postprocess_mamba_fused_kernel (PRECOMPUTED_NEW_COMPUTED=True)
// =========================================================================
__global__ __launch_bounds__(256, 2)
void mamba_align_postprocess_persistent_b300_kernel(
    const int32_t* __restrict__ num_accepted_snapshot,
    const int32_t* __restrict__ mamba_state_idx,
    const int32_t* __restrict__ new_num_computed_ptr,
    const int64_t* __restrict__ block_table_ptrs,
    int64_t block_table_stride_req,
    int32_t block_table_cols,
    const int64_t* __restrict__ state_base_addrs,
    const int64_t* __restrict__ state_block_strides,
    const int32_t* __restrict__ state_elem_sizes,   // FIX #1: int32!
    const int64_t* __restrict__ state_inner_sizes,
    const int32_t* __restrict__ state_conv_widths,
    const int32_t* __restrict__ state_group_indices,
    const int32_t* __restrict__ state_dim_row_count,
    const int64_t* __restrict__ state_dim_row_stride,
    int32_t* __restrict__ num_accepted_out,
    const void* __restrict__ idx_mapping,           // FIX #2: int64 or int32!
    int32_t idx_mapping_is_i64,
    int32_t num_reqs,
    int32_t max_reqs,
    int32_t num_states,
    int32_t block_size,
    int32_t conv_state_dim_first,
    int32_t skip_temporal_state_copy
) {
    __shared__ int32_t s_req[MAX_BATCH_SMEM];
    __shared__ int32_t s_src[MAX_BATCH_SMEM];
    __shared__ int32_t s_dst[MAX_BATCH_SMEM];
    __shared__ int32_t s_bias[MAX_BATCH_SMEM];
    __shared__ int32_t s_count;
    __shared__ int32_t s_states[MAX_STATES_SMEM];
    __shared__ int32_t s_nstates;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // Warp 0 compacts active requests; Warp 1 compacts active states concurrently!
    if (warp == 0) {
        int32_t cnt = 0;
        const uint32_t lower_mask = (1u << lane) - 1u;
        for (int32_t base = 0; base < num_reqs; base += 32) {
            int32_t b = base + lane;
            bool active = false;
            int32_t req_idx = -1, src_blk_idx = -1, dest_blk_idx = -1, accept_token_bias = 0;
            if (b < num_reqs) {
                req_idx = load_req_idx(idx_mapping, idx_mapping_is_i64, b);
                if (req_idx >= 0 && req_idx < max_reqs) {
                    int32_t num_acc = num_accepted_snapshot[req_idx];
                    src_blk_idx = mamba_state_idx[req_idx];
                    int32_t new_comp = new_num_computed_ptr[req_idx];
                    // FIX #4: require new_comp >= block_size (new_blk >= 1 -> dest_blk_idx >= 0)
                    // so we NEVER form dest_blk_idx == -1 and index bt[bt_row - 1]!
                    if (new_comp >= block_size && src_blk_idx >= 0 && src_blk_idx < block_table_cols) {
                        int32_t num_tok_running = new_comp - num_acc + 1;
                        int32_t new_blk = new_comp / block_size;
                        int32_t aligned_new_computed = new_blk * block_size;
                        if (aligned_new_computed >= num_tok_running) {
                            dest_blk_idx = new_blk - 1;
                            accept_token_bias = aligned_new_computed - num_tok_running;
                            if (dest_blk_idx >= 0 && dest_blk_idx < block_table_cols && accept_token_bias >= 0) {
                                if (src_blk_idx == dest_blk_idx && blockIdx.x == 0) {
                                    num_accepted_out[req_idx] = 1;
                                }
                                if (!(src_blk_idx == dest_blk_idx && accept_token_bias == 0)) {
                                    active = true;
                                }
                            }
                        }
                    }
                }
            }
            uint32_t mask = __ballot_sync(0xffffffffu, active);
            if (active) {
                int32_t pos = cnt + __popc(mask & lower_mask);
                if (pos < MAX_BATCH_SMEM) {
                    s_req[pos] = req_idx;
                    s_src[pos] = src_blk_idx;
                    s_dst[pos] = dest_blk_idx;
                    s_bias[pos] = accept_token_bias;
                }
            }
            cnt += __popc(mask);
        }
        if (lane == 0) s_count = cnt < MAX_BATCH_SMEM ? cnt : MAX_BATCH_SMEM;
    } else if (warp == 1) {
        int32_t ns = 0;
        const uint32_t lower_mask = (1u << lane) - 1u;
        for (int32_t base = 0; base < num_states; base += 32) {
            int32_t s = base + lane;
            bool active = (s < num_states) && (!skip_temporal_state_copy || state_conv_widths[s] != 0);
            uint32_t mask = __ballot_sync(0xffffffffu, active);
            if (active) {
                int32_t pos = ns + __popc(mask & lower_mask);
                if (pos < MAX_STATES_SMEM) s_states[pos] = s;
            }
            ns += __popc(mask);
        }
        if (lane == 0) s_nstates = ns < MAX_STATES_SMEM ? ns : MAX_STATES_SMEM;
    }
    __syncthreads();

    const int32_t n_active = s_count;
    const int32_t n_st = s_nstates;
    if (n_active == 0 || n_st == 0) return;

    const int32_t total_tasks = n_active * n_st;
    for (int32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int32_t ai = task / n_st;
        const int32_t si = s_states[task % n_st];
        copy_one_state_block(
            si, s_req[ai], s_src[ai], s_dst[ai], s_bias[ai],
            block_table_ptrs, block_table_stride_req, block_table_cols,
            state_base_addrs, state_block_strides, state_elem_sizes,
            state_inner_sizes, state_conv_widths, state_group_indices,
            state_dim_row_count, state_dim_row_stride,
            conv_state_dim_first != 0,
            tid, blockDim.x
        );
    }
}

}  // namespace mamba_conv_b300

extern "C" {

int launch_kda_compact_conv_state_b300(
    int32_t batch,
    int32_t num_layers,
    int32_t conv_dim,
    int32_t conv_history_len,
    int32_t align_mode,
    int32_t null_block_id,
    int64_t stride_state_indices,
    const void* conv_state_base_addrs,
    const void* conv_state_block_strides,
    const void* conv_state_token_strides,
    const void* state_indices,
    const void* commit_lens,
    const void* final_state_indices,
    const void* boundary_state_indices,
    const void* boundary_recovery_lens,
    void* stream_ptr
) {
    if (batch <= 0 || num_layers <= 0) return 0;
    if (conv_dim <= 0 || (conv_dim & 7) != 0 || conv_history_len <= 0 || conv_history_len > 8) return -1;
    const int32_t conv_dim_u4 = conv_dim >> 3;
    const int32_t grid_d = (conv_dim_u4 + 127) / 128;
    dim3 grid(static_cast<unsigned int>(grid_d), static_cast<unsigned int>(batch), static_cast<unsigned int>(num_layers));
    dim3 block(128, 1, 1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (conv_history_len <= 3) {
        if (align_mode) {
            mamba_conv_b300::kda_compact_conv_state_b300_kernel<3, true><<<grid, block, 0, stream>>>(
                reinterpret_cast<const int64_t*>(conv_state_base_addrs),
                reinterpret_cast<const int64_t*>(conv_state_block_strides),
                reinterpret_cast<const int64_t*>(conv_state_token_strides),
                reinterpret_cast<const int32_t*>(state_indices),
                reinterpret_cast<const int32_t*>(commit_lens),
                reinterpret_cast<const int32_t*>(final_state_indices),
                reinterpret_cast<const int32_t*>(boundary_state_indices),
                reinterpret_cast<const int32_t*>(boundary_recovery_lens),
                null_block_id, conv_dim_u4, conv_history_len, stride_state_indices
            );
        } else {
            mamba_conv_b300::kda_compact_conv_state_b300_kernel<3, false><<<grid, block, 0, stream>>>(
                reinterpret_cast<const int64_t*>(conv_state_base_addrs),
                reinterpret_cast<const int64_t*>(conv_state_block_strides),
                reinterpret_cast<const int64_t*>(conv_state_token_strides),
                reinterpret_cast<const int32_t*>(state_indices),
                reinterpret_cast<const int32_t*>(commit_lens),
                reinterpret_cast<const int32_t*>(final_state_indices),
                reinterpret_cast<const int32_t*>(boundary_state_indices),
                reinterpret_cast<const int32_t*>(boundary_recovery_lens),
                null_block_id, conv_dim_u4, conv_history_len, stride_state_indices
            );
        }
    } else {
        if (align_mode) {
            mamba_conv_b300::kda_compact_conv_state_b300_kernel<8, true><<<grid, block, 0, stream>>>(
                reinterpret_cast<const int64_t*>(conv_state_base_addrs),
                reinterpret_cast<const int64_t*>(conv_state_block_strides),
                reinterpret_cast<const int64_t*>(conv_state_token_strides),
                reinterpret_cast<const int32_t*>(state_indices),
                reinterpret_cast<const int32_t*>(commit_lens),
                reinterpret_cast<const int32_t*>(final_state_indices),
                reinterpret_cast<const int32_t*>(boundary_state_indices),
                reinterpret_cast<const int32_t*>(boundary_recovery_lens),
                null_block_id, conv_dim_u4, conv_history_len, stride_state_indices
            );
        } else {
            mamba_conv_b300::kda_compact_conv_state_b300_kernel<8, false><<<grid, block, 0, stream>>>(
                reinterpret_cast<const int64_t*>(conv_state_base_addrs),
                reinterpret_cast<const int64_t*>(conv_state_block_strides),
                reinterpret_cast<const int64_t*>(conv_state_token_strides),
                reinterpret_cast<const int32_t*>(state_indices),
                reinterpret_cast<const int32_t*>(commit_lens),
                reinterpret_cast<const int32_t*>(final_state_indices),
                reinterpret_cast<const int32_t*>(boundary_state_indices),
                reinterpret_cast<const int32_t*>(boundary_recovery_lens),
                null_block_id, conv_dim_u4, conv_history_len, stride_state_indices
            );
        }
    }
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

int launch_mamba_align_precopy_b300(
    int32_t num_reqs,
    int32_t max_reqs,
    int32_t num_states,
    int32_t conv_state_dim_first,
    int32_t zero_temporal_token_bias,
    int32_t idx_mapping_is_i64,
    int64_t block_table_stride_req,
    int32_t block_table_cols,
    const void* mamba_state_idx,
    const void* src_col_ptr,
    const void* token_bias_ptr,
    const void* block_table_ptrs,
    const void* state_base_addrs,
    const void* state_block_strides,
    const void* state_elem_sizes,
    const void* state_inner_sizes,
    const void* state_conv_widths,
    const void* state_group_indices,
    const void* state_dim_row_count,
    const void* state_dim_row_stride,
    const void* idx_mapping,
    void* stream_ptr
) {
    if (num_reqs <= 0 || num_states <= 0) return 0;
    if (num_reqs > mamba_conv_b300::MAX_BATCH_SMEM) return -1;
    if (max_reqs <= 0 || block_table_cols <= 0 || block_table_stride_req < block_table_cols) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    mamba_conv_b300::mamba_align_precopy_persistent_b300_kernel<<<148, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(mamba_state_idx),
        reinterpret_cast<const int32_t*>(src_col_ptr),
        reinterpret_cast<const int32_t*>(token_bias_ptr),
        reinterpret_cast<const int64_t*>(block_table_ptrs),
        block_table_stride_req,
        block_table_cols,
        reinterpret_cast<const int64_t*>(state_base_addrs),
        reinterpret_cast<const int64_t*>(state_block_strides),
        reinterpret_cast<const int32_t*>(state_elem_sizes),
        reinterpret_cast<const int64_t*>(state_inner_sizes),
        reinterpret_cast<const int32_t*>(state_conv_widths),
        reinterpret_cast<const int32_t*>(state_group_indices),
        reinterpret_cast<const int32_t*>(state_dim_row_count),
        reinterpret_cast<const int64_t*>(state_dim_row_stride),
        idx_mapping,
        idx_mapping_is_i64,
        num_reqs, max_reqs, num_states, conv_state_dim_first, zero_temporal_token_bias
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

int launch_mamba_align_postprocess_b300(
    int32_t num_reqs,
    int32_t max_reqs,
    int32_t num_states,
    int32_t block_size,
    int32_t conv_state_dim_first,
    int32_t skip_temporal_state_copy,
    int32_t idx_mapping_is_i64,
    int64_t block_table_stride_req,
    int32_t block_table_cols,
    const void* num_accepted_snapshot,
    const void* mamba_state_idx,
    const void* new_num_computed_ptr,
    const void* block_table_ptrs,
    const void* state_base_addrs,
    const void* state_block_strides,
    const void* state_elem_sizes,
    const void* state_inner_sizes,
    const void* state_conv_widths,
    const void* state_group_indices,
    const void* state_dim_row_count,
    const void* state_dim_row_stride,
    void* num_accepted_out,
    const void* idx_mapping,
    void* stream_ptr
) {
    if (num_reqs <= 0 || num_states <= 0) return 0;
    if (num_reqs > mamba_conv_b300::MAX_BATCH_SMEM) return -1;
    if (num_states > mamba_conv_b300::MAX_STATES_SMEM) return -1;
    if (block_size <= 0 || max_reqs <= 0 || block_table_cols <= 0 || block_table_stride_req < block_table_cols) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    mamba_conv_b300::mamba_align_postprocess_persistent_b300_kernel<<<148, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(num_accepted_snapshot),
        reinterpret_cast<const int32_t*>(mamba_state_idx),
        reinterpret_cast<const int32_t*>(new_num_computed_ptr),
        reinterpret_cast<const int64_t*>(block_table_ptrs),
        block_table_stride_req,
        block_table_cols,
        reinterpret_cast<const int64_t*>(state_base_addrs),
        reinterpret_cast<const int64_t*>(state_block_strides),
        reinterpret_cast<const int32_t*>(state_elem_sizes),
        reinterpret_cast<const int64_t*>(state_inner_sizes),
        reinterpret_cast<const int32_t*>(state_conv_widths),
        reinterpret_cast<const int32_t*>(state_group_indices),
        reinterpret_cast<const int32_t*>(state_dim_row_count),
        reinterpret_cast<const int64_t*>(state_dim_row_stride),
        reinterpret_cast<int32_t*>(num_accepted_out),
        idx_mapping,
        idx_mapping_is_i64,
        num_reqs, max_reqs, num_states, block_size, conv_state_dim_first, skip_temporal_state_copy
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

}  // extern "C"
