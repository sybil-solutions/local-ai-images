# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-pass SM120/SM121 TileLang sparse MLA for ERNIE 5.5 DSA (top-k 2048 + SWA 128 = 2176).

Reads ERNIE's strided 656-byte ``fp8_ds_mla`` KV pages directly (512 E4M3 values +
4 fp32 scales per 128 dims + 64 BF16 RoPE dims) with no page packing, no second
2048-padded pass, overlapped cp.async staging, and attention sinks folded directly
into online softmax.
"""

import functools
import os
import tilelang
import tilelang.language as T
import torch

_STRICT_PREFILL_INVARIANCE = (
    os.environ.get("SPARK_ERNIE_STRICT_PREFILL_INVARIANCE", "0") != "0"
)

NOPE_DIM = 512
ROPE_DIM = 64
Q_DIM = NOPE_DIM + ROPE_DIM  # 576
RECORD_BYTES = 656  # 512 E4M3 + 16 B (4x fp32 scales) + 128 B (64x bf16 k_pe)
SCALE_OFFSET = 512
ROPE_OFFSET = 528
PAGE_SIZE = 64
LOG2E = 1.4426950408889634

# Number of split-KV segments for decode (<= 64 rows): 17 * 128 = 2176.
DECODE_SEG_KEYS = 128


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _dsa_extend_kernel(
    heads: int,
    capacity: int,
    sm_scale: float,
    block_H: int = 32,
    block_I: int = 64,
    threads: int = 256,
):
    """Sparse MLA extend kernel.

    When ``block_I == 64``, overlaps Half-0 ``Q @ K0^T`` GEMMs concurrently with
    Half-1 ``cp.async`` and pre-loads ``sl_reg`` outside ``cp.async`` to remove
    all inner-loop ``__syncthreads()`` stalls.
    """
    rows, num_pages, page_stride_bytes = T.dynamic("rows, num_pages, page_stride_bytes")
    scale_log2 = sm_scale * LOG2E
    BI = block_I
    HALF_BI = BI // 2
    chunks = tilelang.cdiv(capacity, BI)
    head_blocks = tilelang.cdiv(heads, block_H)
    segs_per_rec = RECORD_BYTES // 16  # 41 x 16B = 656B (nope + scales + rope)
    half_copies = HALF_BI * segs_per_rec
    half_iters = tilelang.cdiv(half_copies, threads)

    if block_I != 64:

        @T.macro
        def stage_half_rec(KV, slots_arr, row_off, staged, tx):
            for k in T.unroll(half_iters):
                e = k * threads + tx
                if e < half_copies:
                    ri = e // segs_per_rec
                    si = e % segs_per_rec
                    sl = slots_arr[row_off + ri]
                    T.ptx_cp_async(
                        T.access_ptr(staged[ri, si * 16], "w", 16),
                        T.access_ptr(
                            KV[
                                T.max(sl, 0) // PAGE_SIZE,
                                (T.max(sl, 0) % PAGE_SIZE) * RECORD_BYTES + si * 16,
                            ],
                            "r",
                            16,
                        ),
                        16,
                        sl >= 0,
                    )
            T.ptx_commit_group()

        @T.prim_func
        def main_fallback(
            Q: T.Tensor((rows, heads, Q_DIM), T.bfloat16),
            KV: T.StridedTensor(
                (num_pages, PAGE_SIZE * RECORD_BYTES), (page_stride_bytes, 1), T.uint8
            ),
            Indices: T.Tensor((rows, capacity), T.int32),
            Sinks: T.Tensor((heads,), T.float32),
            Output: T.Tensor((heads, rows, NOPE_DIM), T.bfloat16),
        ):
            with T.Kernel(head_blocks, rows, threads=threads) as (hb, row):
                Q_nope = T.alloc_fragment((block_H, NOPE_DIM), T.bfloat16)
                Q_rope = T.alloc_fragment((block_H, ROPE_DIM), T.bfloat16)
                K_nope = T.alloc_shared((BI, NOPE_DIM), T.bfloat16)
                K_rope = T.alloc_shared((BI, ROPE_DIM), T.bfloat16)
                P_shared = T.alloc_shared((block_H, BI), T.bfloat16)
                staged = T.alloc_shared((HALF_BI, RECORD_BYTES), T.uint8)
                staged_fp8 = T.view(staged, (HALF_BI, RECORD_BYTES), T.float8_e4m3fn)
                staged_f32 = T.view(staged, (HALF_BI, RECORD_BYTES // 4), T.float32)
                staged_bf16 = T.view(staged, (HALF_BI, RECORD_BYTES // 2), T.bfloat16)
                slots_cur = T.alloc_shared((BI,), T.int32)
                slots_nxt = T.alloc_shared((BI,), T.int32)

                acc_s = T.alloc_fragment((block_H, BI), T.float32)
                acc_o = T.alloc_fragment((block_H, NOPE_DIM), T.float32)
                m_val = T.alloc_fragment((block_H,), T.float32)
                l_val = T.alloc_fragment((block_H,), T.float32)
                m_prev = T.alloc_fragment((block_H,), T.float32)
                alpha = T.alloc_fragment((block_H,), T.float32)
                row_sum = T.alloc_fragment((block_H,), T.float32)

                h0 = hb * block_H
                tx = T.get_thread_binding()

                for h in T.Parallel(block_H):
                    m_val[h] = (
                        T.if_then_else(h0 + h < heads, Sinks[T.min(h0 + h, heads - 1)], -1e9)
                        * LOG2E
                    )
                    l_val[h] = 1.0
                T.fill(acc_o, 0.0)

                if Indices[row, 0] >= 0:
                    for i in T.Parallel(BI):
                        slots_nxt[i] = T.if_then_else(
                            i < capacity, Indices[row, T.min(i, capacity - 1)], -1
                        )
                    T.sync_threads()
                    stage_half_rec(KV, slots_nxt, 0, staged, tx)

                    for h, d in T.Parallel(block_H, NOPE_DIM):
                        Q_nope[h, d] = T.if_then_else(
                            h0 + h < heads, Q[row, T.min(h0 + h, heads - 1), d], 0
                        )
                    for h, d in T.Parallel(block_H, ROPE_DIM):
                        Q_rope[h, d] = T.if_then_else(
                            h0 + h < heads,
                            Q[row, T.min(h0 + h, heads - 1), NOPE_DIM + d],
                            0,
                        )

                    for chunk in T.serial(chunks):
                        base = chunk * BI
                        if Indices[row, base] < 0:
                            T.ptx_wait_group(0)
                            T.break_loop()

                        T.ptx_wait_group(0)
                        T.sync_threads()

                        for i in T.Parallel(BI):
                            slots_cur[i] = slots_nxt[i]
                        for i, d in T.Parallel(HALF_BI, NOPE_DIM):
                            K_nope[i, d] = T.if_then_else(
                                slots_cur[i] >= 0,
                                T.cast(
                                    T.cast(staged_fp8[i, d], T.float32)
                                    * staged_f32[i, SCALE_OFFSET // 4 + d // 128],
                                    T.bfloat16,
                                ),
                                T.bfloat16(0.0),
                            )
                        for i, d in T.Parallel(HALF_BI, ROPE_DIM):
                            K_rope[i, d] = T.if_then_else(
                                slots_cur[i] >= 0,
                                staged_bf16[i, ROPE_OFFSET // 2 + d],
                                T.bfloat16(0.0),
                            )
                        T.sync_threads()

                        if slots_cur[HALF_BI] >= 0:
                            stage_half_rec(KV, slots_cur, HALF_BI, staged, tx)
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            for i, d in T.Parallel(HALF_BI, NOPE_DIM):
                                K_nope[HALF_BI + i, d] = T.if_then_else(
                                    slots_cur[HALF_BI + i] >= 0,
                                    T.cast(
                                        T.cast(staged_fp8[i, d], T.float32)
                                        * staged_f32[i, SCALE_OFFSET // 4 + d // 128],
                                        T.bfloat16,
                                    ),
                                    T.bfloat16(0.0),
                                )
                            for i, d in T.Parallel(HALF_BI, ROPE_DIM):
                                K_rope[HALF_BI + i, d] = T.if_then_else(
                                    slots_cur[HALF_BI + i] >= 0,
                                    staged_bf16[i, ROPE_OFFSET // 2 + d],
                                    T.bfloat16(0.0),
                                )
                        else:
                            for i, d in T.Parallel(HALF_BI, NOPE_DIM):
                                K_nope[HALF_BI + i, d] = T.bfloat16(0.0)
                            for i, d in T.Parallel(HALF_BI, ROPE_DIM):
                                K_rope[HALF_BI + i, d] = T.bfloat16(0.0)
                        T.sync_threads()

                        next_base = base + BI
                        if next_base < capacity and Indices[row, next_base] >= 0:
                            for i in T.Parallel(BI):
                                pos_n = next_base + i
                                slots_nxt[i] = T.if_then_else(
                                    pos_n < capacity,
                                    Indices[row, T.min(pos_n, capacity - 1)],
                                    -1,
                                )
                            T.sync_threads()
                            stage_half_rec(KV, slots_nxt, 0, staged, tx)

                        T.gemm(
                            Q_nope,
                            K_nope,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            clear_accum=True,
                        )
                        T.gemm(
                            Q_rope,
                            K_rope,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )

                        for h, i in T.Parallel(block_H, BI):
                            acc_s[h, i] = T.if_then_else(
                                slots_cur[i] >= 0,
                                acc_s[h, i] * scale_log2,
                                -T.infinity(T.float32),
                            )
                        T.copy(m_val, m_prev)
                        T.reduce_max(acc_s, m_val, dim=1, clear=True)
                        for h in T.Parallel(block_H):
                            m_val[h] = T.max(m_val[h], m_prev[h])
                            alpha[h] = T.exp2(m_prev[h] - m_val[h])
                        for h, i in T.Parallel(block_H, BI):
                            acc_s[h, i] = T.if_then_else(
                                slots_cur[i] >= 0,
                                T.exp2(acc_s[h, i] - m_val[h]),
                                0.0,
                            )
                        T.reduce_sum(acc_s, row_sum, dim=1)
                        for h in T.Parallel(block_H):
                            l_val[h] = l_val[h] * alpha[h] + row_sum[h]
                        for h, d in T.Parallel(block_H, NOPE_DIM):
                            acc_o[h, d] = acc_o[h, d] * alpha[h]
                        T.copy(acc_s, P_shared)
                        T.gemm(
                            P_shared,
                            K_nope,
                            acc_o,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.sync_threads()

                for h in T.Parallel(block_H):
                    l_val[h] = 1.0 / l_val[h]
                for h, d in T.Parallel(block_H, NOPE_DIM):
                    if h0 + h < heads:
                        Output[h0 + h, row, d] = T.cast(acc_o[h, d] * l_val[h], T.bfloat16)

        return main_fallback

    @T.macro
    def stage_half_nosync(KV, slots_arr, row_off, staged, sl_reg, tx):
        for k in T.unroll(half_iters):
            e = k * threads + tx
            if e < half_copies:
                sl_reg[k] = slots_arr[row_off + e // segs_per_rec]
            else:
                sl_reg[k] = -1
        for k in T.unroll(half_iters):
            e = k * threads + tx
            if e < half_copies:
                ri = e // segs_per_rec
                si = e % segs_per_rec
                sl = sl_reg[k]
                T.ptx_cp_async(
                    T.access_ptr(staged[ri, si * 16], "w", 16),
                    T.access_ptr(
                        KV[
                            T.max(sl, 0) // PAGE_SIZE,
                            (T.max(sl, 0) % PAGE_SIZE) * RECORD_BYTES + si * 16,
                        ],
                        "r",
                        16,
                    ),
                    16,
                    sl >= 0,
                )
        T.ptx_commit_group()

    @T.prim_func
    def main(
        Q: T.Tensor((rows, heads, Q_DIM), T.bfloat16),
        KV: T.StridedTensor(
            (num_pages, PAGE_SIZE * RECORD_BYTES), (page_stride_bytes, 1), T.uint8
        ),
        Indices: T.Tensor((rows, capacity), T.int32),
        Sinks: T.Tensor((heads,), T.float32),
        Output: T.Tensor((heads, rows, NOPE_DIM), T.bfloat16),
    ):
        with T.Kernel(head_blocks, rows, threads=threads) as (hb, row):
            Q_nope = T.alloc_fragment((block_H, NOPE_DIM), T.bfloat16)
            Q_rope = T.alloc_fragment((block_H, ROPE_DIM), T.bfloat16)
            K0_nope = T.alloc_shared((HALF_BI, NOPE_DIM), T.bfloat16)
            K1_nope = T.alloc_shared((HALF_BI, NOPE_DIM), T.bfloat16)
            K_rope = T.alloc_shared((HALF_BI, ROPE_DIM), T.bfloat16)
            P0_shared = T.alloc_shared((block_H, HALF_BI), T.bfloat16)
            P1_shared = T.alloc_shared((block_H, HALF_BI), T.bfloat16)
            staged = T.alloc_shared((HALF_BI, RECORD_BYTES), T.uint8)
            staged_fp8 = T.view(staged, (HALF_BI, RECORD_BYTES), T.float8_e4m3fn)
            staged_f32 = T.view(staged, (HALF_BI, RECORD_BYTES // 4), T.float32)
            staged_bf16 = T.view(staged, (HALF_BI, RECORD_BYTES // 2), T.bfloat16)
            slots_cur = T.alloc_shared((BI,), T.int32)
            slots_nxt = T.alloc_shared((BI,), T.int32)
            sl_reg = T.alloc_local((half_iters,), T.int32)

            acc_s0 = T.alloc_fragment((block_H, HALF_BI), T.float32)
            acc_s1 = T.alloc_fragment((block_H, HALF_BI), T.float32)
            acc_m = T.alloc_fragment((block_H, HALF_BI), T.float32)
            acc_o = T.alloc_fragment((block_H, NOPE_DIM), T.float32)
            m_val = T.alloc_fragment((block_H,), T.float32)
            l_val = T.alloc_fragment((block_H,), T.float32)
            m_prev = T.alloc_fragment((block_H,), T.float32)
            m0 = T.alloc_fragment((block_H,), T.float32)
            m1 = T.alloc_fragment((block_H,), T.float32)
            alpha = T.alloc_fragment((block_H,), T.float32)
            rs0 = T.alloc_fragment((block_H,), T.float32)
            rs1 = T.alloc_fragment((block_H,), T.float32)

            h0 = hb * block_H
            tx = T.get_thread_binding()

            # Initialize online softmax with the attention sink.
            for h in T.Parallel(block_H):
                m_val[h] = (
                    T.if_then_else(h0 + h < heads, Sinks[T.min(h0 + h, heads - 1)], -1e9)
                    * LOG2E
                )
                l_val[h] = 1.0
            T.fill(acc_o, 0.0)

            if Indices[row, 0] >= 0:
                # Prefetch chunk 0 half 0 full records while loading Q fragments.
                for i in T.Parallel(BI):
                    slots_nxt[i] = T.if_then_else(
                        i < capacity, Indices[row, T.min(i, capacity - 1)], -1
                    )
                T.sync_threads()
                stage_half_nosync(KV, slots_nxt, 0, staged, sl_reg, tx)

                for h, d in T.Parallel(block_H, NOPE_DIM):
                    Q_nope[h, d] = T.if_then_else(
                        h0 + h < heads, Q[row, T.min(h0 + h, heads - 1), d], 0
                    )
                for h, d in T.Parallel(block_H, ROPE_DIM):
                    Q_rope[h, d] = T.if_then_else(
                        h0 + h < heads,
                        Q[row, T.min(h0 + h, heads - 1), NOPE_DIM + d],
                        0,
                    )

                for chunk in T.serial(chunks):
                    base = chunk * BI
                    if Indices[row, base] < 0:
                        T.ptx_wait_group(0)
                        T.break_loop()

                    T.ptx_wait_group(0)
                    T.sync_threads()

                    for i in T.Parallel(BI):
                        slots_cur[i] = slots_nxt[i]
                    for i, d in T.Parallel(HALF_BI, NOPE_DIM):
                        K0_nope[i, d] = T.if_then_else(
                            slots_cur[i] >= 0,
                            T.cast(
                                T.cast(staged_fp8[i, d], T.float32)
                                * staged_f32[i, SCALE_OFFSET // 4 + d // 128],
                                T.bfloat16,
                            ),
                            T.bfloat16(0.0),
                        )
                    for i, d in T.Parallel(HALF_BI, ROPE_DIM):
                        K_rope[i, d] = T.if_then_else(
                            slots_cur[i] >= 0,
                            staged_bf16[i, ROPE_OFFSET // 2 + d],
                            T.bfloat16(0.0),
                        )
                    T.sync_threads()

                    has_h1 = slots_cur[HALF_BI] >= 0
                    if has_h1:
                        # Start Half-1 cp.async and IMMEDIATELY run Half-0 QK GEMMs!
                        stage_half_nosync(KV, slots_cur, HALF_BI, staged, sl_reg, tx)

                    T.gemm(
                        Q_nope,
                        K0_nope,
                        acc_s0,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                        clear_accum=True,
                    )
                    T.gemm(
                        Q_rope,
                        K_rope,
                        acc_s0,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                    next_base = base + BI
                    has_next = next_base < capacity and Indices[row, next_base] >= 0
                    if has_next:
                        for i in T.Parallel(BI):
                            pos_n = next_base + i
                            slots_nxt[i] = T.if_then_else(
                                pos_n < capacity,
                                Indices[row, T.min(pos_n, capacity - 1)],
                                -1,
                            )

                    if has_h1:
                        T.ptx_wait_group(0)
                        T.sync_threads()
                        for i, d in T.Parallel(HALF_BI, NOPE_DIM):
                            K1_nope[i, d] = T.if_then_else(
                                slots_cur[HALF_BI + i] >= 0,
                                T.cast(
                                    T.cast(staged_fp8[i, d], T.float32)
                                    * staged_f32[i, SCALE_OFFSET // 4 + d // 128],
                                    T.bfloat16,
                                ),
                                T.bfloat16(0.0),
                            )
                        for i, d in T.Parallel(HALF_BI, ROPE_DIM):
                            K_rope[i, d] = T.if_then_else(
                                slots_cur[HALF_BI + i] >= 0,
                                staged_bf16[i, ROPE_OFFSET // 2 + d],
                                T.bfloat16(0.0),
                            )
                        T.sync_threads()
                        if has_next:
                            stage_half_nosync(KV, slots_nxt, 0, staged, sl_reg, tx)
                        T.gemm(
                            Q_nope,
                            K1_nope,
                            acc_s1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            clear_accum=True,
                        )
                        T.gemm(
                            Q_rope,
                            K_rope,
                            acc_s1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                    else:
                        T.sync_threads()
                        if has_next:
                            stage_half_nosync(KV, slots_nxt, 0, staged, sl_reg, tx)
                        T.fill(acc_s1, -T.infinity(T.float32))

                    for h, i in T.Parallel(block_H, HALF_BI):
                        acc_s0[h, i] = T.if_then_else(
                            slots_cur[i] >= 0,
                            acc_s0[h, i] * scale_log2,
                            -T.infinity(T.float32),
                        )
                        acc_s1[h, i] = T.if_then_else(
                            slots_cur[HALF_BI + i] >= 0,
                            acc_s1[h, i] * scale_log2,
                            -T.infinity(T.float32),
                        )
                    T.copy(m_val, m_prev)
                    for h, i in T.Parallel(block_H, HALF_BI):
                        acc_m[h, i] = T.max(acc_s0[h, i], acc_s1[h, i])
                    T.reduce_max(acc_m, m0, dim=1, clear=True)
                    for h in T.Parallel(block_H):
                        m_val[h] = T.max(m0[h], m_prev[h])
                        alpha[h] = T.exp2(m_prev[h] - m_val[h])
                    for h, i in T.Parallel(block_H, HALF_BI):
                        acc_s0[h, i] = T.if_then_else(
                            slots_cur[i] >= 0, T.exp2(acc_s0[h, i] - m_val[h]), 0.0
                        )
                        acc_s1[h, i] = T.if_then_else(
                            slots_cur[HALF_BI + i] >= 0,
                            T.exp2(acc_s1[h, i] - m_val[h]),
                            0.0,
                        )
                    for h, i in T.Parallel(block_H, HALF_BI):
                        acc_m[h, i] = acc_s0[h, i] + acc_s1[h, i]
                    T.reduce_sum(acc_m, rs0, dim=1)
                    for h in T.Parallel(block_H):
                        l_val[h] = l_val[h] * alpha[h] + rs0[h]
                    for h, d in T.Parallel(block_H, NOPE_DIM):
                        acc_o[h, d] = acc_o[h, d] * alpha[h]
                    T.copy(acc_s0, P0_shared)
                    if has_h1:
                        T.copy(acc_s1, P1_shared)
                    T.gemm(P0_shared, K0_nope, acc_o, policy=T.GemmWarpPolicy.FullRow)
                    if has_h1:
                        T.gemm(P1_shared, K1_nope, acc_o, policy=T.GemmWarpPolicy.FullRow)
                    T.sync_threads()

            for h in T.Parallel(block_H):
                l_val[h] = 1.0 / l_val[h]
            # Write head-major (heads, rows, NOPE_DIM) so MLAAttention._v_up_proj's
            # .transpose(0, 1) becomes already-contiguous with zero 524 MB copy!
            for h, d in T.Parallel(block_H, NOPE_DIM):
                if h0 + h < heads:
                    Output[h0 + h, row, d] = T.cast(acc_o[h, d] * l_val[h], T.bfloat16)

    return main


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _dsa_decode_split_kernel(
    heads: int,
    capacity: int,
    sm_scale: float,
    seg_keys: int = DECODE_SEG_KEYS,
    block_H: int = 32,
    block_I: int = 16,
    threads: int = 128,
):
    rows, num_pages, page_stride_bytes = T.dynamic("rows, num_pages, page_stride_bytes")
    scale_log2 = sm_scale * LOG2E
    BI = block_I
    num_segs = tilelang.cdiv(capacity, seg_keys)
    chunks_per_seg = seg_keys // BI
    head_blocks = tilelang.cdiv(heads, block_H)
    segs_per_rec = RECORD_BYTES // 16
    total_copies = BI * segs_per_rec
    copy_iters = tilelang.cdiv(total_copies, threads)

    @T.macro
    def stage_chunk(KV, Indices, row, base, slots_buf, staged, tx):
        for i in T.Parallel(BI):
            pos = base + i
            slots_buf[i] = T.if_then_else(
                pos < capacity, Indices[row, T.min(pos, capacity - 1)], -1
            )
        T.sync_threads()
        for k in T.unroll(copy_iters):
            e = k * threads + tx
            if e < total_copies:
                ri = e // segs_per_rec
                si = e % segs_per_rec
                sl = slots_buf[ri]
                T.ptx_cp_async(
                    T.access_ptr(staged[ri, si * 16], "w", 16),
                    T.access_ptr(
                        KV[
                            T.max(sl, 0) // PAGE_SIZE,
                            (T.max(sl, 0) % PAGE_SIZE) * RECORD_BYTES + si * 16,
                        ],
                        "r",
                        16,
                    ),
                    16,
                    sl >= 0,
                )
        T.ptx_commit_group()

    @T.prim_func
    def main(
        Q: T.Tensor((rows, heads, Q_DIM), T.bfloat16),
        KV: T.StridedTensor(
            (num_pages, PAGE_SIZE * RECORD_BYTES), (page_stride_bytes, 1), T.uint8
        ),
        Indices: T.Tensor((rows, capacity), T.int32),
        Partial: T.Tensor((rows, num_segs, heads, NOPE_DIM), T.float32),
        PartialStats: T.Tensor((rows, num_segs, heads, 2), T.float32),
    ):
        with T.Kernel(num_segs, head_blocks, rows, threads=threads) as (seg, hb, row):
            Q_nope = T.alloc_shared((block_H, NOPE_DIM), T.bfloat16)
            Q_rope = T.alloc_shared((block_H, ROPE_DIM), T.bfloat16)
            K_nope = T.alloc_shared((BI, NOPE_DIM), T.bfloat16)
            K_rope = T.alloc_shared((BI, ROPE_DIM), T.bfloat16)
            P_shared = T.alloc_shared((block_H, BI), T.bfloat16)
            staged = T.alloc_shared((BI, RECORD_BYTES), T.uint8)
            staged_fp8 = T.view(staged, (BI, RECORD_BYTES), T.float8_e4m3fn)
            staged_f32 = T.view(staged, (BI, RECORD_BYTES // 4), T.float32)
            staged_bf16 = T.view(staged, (BI, RECORD_BYTES // 2), T.bfloat16)
            slots_cur = T.alloc_shared((BI,), T.int32)
            slots_nxt = T.alloc_shared((BI,), T.int32)

            acc_s = T.alloc_fragment((block_H, BI), T.float32)
            acc_o = T.alloc_fragment((block_H, NOPE_DIM), T.float32)
            m_val = T.alloc_fragment((block_H,), T.float32)
            l_val = T.alloc_fragment((block_H,), T.float32)
            m_prev = T.alloc_fragment((block_H,), T.float32)
            alpha = T.alloc_fragment((block_H,), T.float32)
            row_sum = T.alloc_fragment((block_H,), T.float32)

            h0 = hb * block_H
            tx = T.get_thread_binding()
            seg_start = seg * seg_keys

            if Indices[row, seg_start] < 0:
                for h in T.Parallel(block_H):
                    if h0 + h < heads:
                        PartialStats[row, seg, h0 + h, 0] = -T.infinity(T.float32)
                        PartialStats[row, seg, h0 + h, 1] = 0.0
            else:
                stage_chunk(KV, Indices, row, seg_start, slots_nxt, staged, tx)
                for h, d in T.Parallel(block_H, NOPE_DIM):
                    Q_nope[h, d] = T.if_then_else(
                        h0 + h < heads, Q[row, T.min(h0 + h, heads - 1), d], 0
                    )
                for h, d in T.Parallel(block_H, ROPE_DIM):
                    Q_rope[h, d] = T.if_then_else(
                        h0 + h < heads,
                        Q[row, T.min(h0 + h, heads - 1), NOPE_DIM + d],
                        0,
                    )
                for h in T.Parallel(block_H):
                    m_val[h] = -T.infinity(T.float32)
                    l_val[h] = 0.0
                T.fill(acc_o, 0.0)

                for c in T.serial(chunks_per_seg):
                    base = seg_start + c * BI
                    if base >= capacity or Indices[row, base] < 0:
                        T.break_loop()

                    T.ptx_wait_group(0)
                    T.sync_threads()

                    for i in T.Parallel(BI):
                        slots_cur[i] = slots_nxt[i]
                    for i, d in T.Parallel(BI, NOPE_DIM):
                        K_nope[i, d] = T.if_then_else(
                            slots_cur[i] >= 0,
                            T.cast(
                                T.cast(staged_fp8[i, d], T.float32)
                                * staged_f32[i, SCALE_OFFSET // 4 + d // 128],
                                T.bfloat16,
                            ),
                            T.bfloat16(0.0),
                        )
                    for i, d in T.Parallel(BI, ROPE_DIM):
                        K_rope[i, d] = T.if_then_else(
                            slots_cur[i] >= 0,
                            staged_bf16[i, ROPE_OFFSET // 2 + d],
                            T.bfloat16(0.0),
                        )
                    T.sync_threads()

                    if c + 1 < chunks_per_seg:
                        next_base = base + BI
                        if next_base < capacity:
                            if Indices[row, next_base] >= 0:
                                stage_chunk(
                                    KV, Indices, row, next_base, slots_nxt, staged, tx
                                )

                    T.gemm(
                        Q_nope,
                        K_nope,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                        clear_accum=True,
                    )
                    T.gemm(
                        Q_rope,
                        K_rope,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for h, i in T.Parallel(block_H, BI):
                        acc_s[h, i] = T.if_then_else(
                            slots_cur[i] >= 0,
                            acc_s[h, i] * scale_log2,
                            -T.infinity(T.float32),
                        )
                    T.copy(m_val, m_prev)
                    T.reduce_max(acc_s, m_val, dim=1, clear=True)
                    for h in T.Parallel(block_H):
                        m_val[h] = T.max(m_val[h], m_prev[h])
                        alpha[h] = T.if_then_else(
                            m_prev[h] == -T.infinity(T.float32),
                            0.0,
                            T.exp2(m_prev[h] - m_val[h]),
                        )
                    for h, i in T.Parallel(block_H, BI):
                        acc_s[h, i] = T.if_then_else(
                            slots_cur[i] >= 0,
                            T.exp2(acc_s[h, i] - m_val[h]),
                            0.0,
                        )
                    T.reduce_sum(acc_s, row_sum, dim=1)
                    for h in T.Parallel(block_H):
                        l_val[h] = l_val[h] * alpha[h] + row_sum[h]
                    for h, d in T.Parallel(block_H, NOPE_DIM):
                        acc_o[h, d] = acc_o[h, d] * alpha[h]
                    T.copy(acc_s, P_shared)
                    T.gemm(
                        P_shared,
                        K_nope,
                        acc_o,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                for h, d in T.Parallel(block_H, NOPE_DIM):
                    if h0 + h < heads:
                        Partial[row, seg, h0 + h, d] = acc_o[h, d]
                for h in T.Parallel(block_H):
                    if h0 + h < heads:
                        PartialStats[row, seg, h0 + h, 0] = m_val[h]
                        PartialStats[row, seg, h0 + h, 1] = l_val[h]

    return main


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _dsa_decode_merge_kernel(heads: int, num_segs: int, threads: int = 128):
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        Partial: T.Tensor((rows, num_segs, heads, NOPE_DIM), T.float32),
        PartialStats: T.Tensor((rows, num_segs, heads, 2), T.float32),
        Sinks: T.Tensor((heads,), T.float32),
        Output: T.Tensor((rows, heads, NOPE_DIM), T.bfloat16),
    ):
        with T.Kernel(heads, rows, threads=threads) as (h, row):
            m_acc = T.alloc_var(T.float32)
            l_acc = T.alloc_var(T.float32)
            m_acc = Sinks[h] * LOG2E
            for seg in T.serial(num_segs):
                m_s = PartialStats[row, seg, h, 0]
                m_acc = T.max(m_acc, m_s)
            l_acc = T.exp2(Sinks[h] * LOG2E - m_acc)
            for seg in T.serial(num_segs):
                m_s = PartialStats[row, seg, h, 0]
                l_s = PartialStats[row, seg, h, 1]
                if l_s > 0.0:
                    l_acc = l_acc + l_s * T.exp2(m_s - m_acc)
            inv_l = 1.0 / l_acc
            for d in T.Parallel(NOPE_DIM):
                o_val = T.alloc_var(T.float32, init=0.0)
                for seg in T.serial(num_segs):
                    m_s = PartialStats[row, seg, h, 0]
                    l_s = PartialStats[row, seg, h, 1]
                    if l_s > 0.0:
                        o_val = o_val + Partial[row, seg, h, d] * T.exp2(m_s - m_acc)
                Output[row, h, d] = T.cast(o_val * inv_l, T.bfloat16)

    return main


@functools.lru_cache(maxsize=16)
def _get_dsa_kernels(heads: int, capacity: int, sm_scale: float):
    block_H = 32 if heads >= 32 else 16
    num_segs = (capacity + DECODE_SEG_KEYS - 1) // DECODE_SEG_KEYS
    extend_bi = 64 if block_H == 32 else 32
    extend_th = 256 if block_H == 32 else 128
    return (
        _dsa_extend_kernel(
            heads,
            capacity,
            sm_scale,
            block_H=block_H,
            block_I=extend_bi,
            threads=extend_th,
        ),
        _dsa_decode_split_kernel(
            heads,
            capacity,
            sm_scale,
            seg_keys=DECODE_SEG_KEYS,
            block_H=block_H,
            block_I=(16 if block_H == 32 else 32),
            threads=128,
        ),
        _dsa_decode_merge_kernel(heads, num_segs),
        num_segs,
    )


def dsa_sm120_forward(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Single-pass SM120 sparse MLA forward for ERNIE 5.5 DSA."""
    rows, heads, _ = q.shape
    capacity = indices.shape[1]
    if rows == 0:
        return torch.empty((0, heads, NOPE_DIM), dtype=q.dtype, device=q.device)
    kv_flat = kv_cache.view(torch.uint8).view(kv_cache.shape[0], -1)
    extend_k, decode_k, merge_k, num_segs = _get_dsa_kernels(
        heads, capacity, float(sm_scale)
    )
    if rows <= 64 and not _STRICT_PREFILL_INVARIANCE:
        out = torch.empty((rows, heads, NOPE_DIM), dtype=q.dtype, device=q.device)
        partial = torch.empty(
            (rows, num_segs, heads, NOPE_DIM), dtype=torch.float32, device=q.device
        )
        stats = torch.empty(
            (rows, num_segs, heads, 2), dtype=torch.float32, device=q.device
        )
        decode_k(q, kv_flat, indices, partial, stats)
        merge_k(partial, stats, sinks, out)
        return out
    out_h_major = torch.empty((heads, rows, NOPE_DIM), dtype=q.dtype, device=q.device)
    extend_k(q, kv_flat, indices, sinks, out_h_major)
    return out_h_major.transpose(0, 1)
