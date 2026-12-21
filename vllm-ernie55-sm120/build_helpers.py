#!/usr/bin/env python3
"""Patch FlashInfer 0.7.0.post1 SM120 sparse MLA sources, rebuild AOT sm_120a, and patch flashinfer_sparse.py."""
import shutil
import sys
from pathlib import Path


def patch_sources():
    fi = Path("/usr/local/lib/python3.12/dist-packages/flashinfer")

    p1 = fi / "data/csrc/sparse_mla_sm120_decode_dsv3_2.cu"
    s1 = p1.read_text()
    old1 = """  dim3 grid1(num_tokens, h_blocks, num_splits);
  dim3 block1(DSV3_2_BLOCK_THREADS);
  kernel<<<grid1, block1, DYN_SMEM_BYTES, stream>>>(
      Q, KV_cache, indices, mid_out, mid_lse, topk_length, num_tokens, q_heads, topk, num_splits,
      chunks_per_block, sm_scale, stride_kv_block, stride_indices_token, stride_kv_row);
  DSV3_2_CUDA_CHECK(cudaGetLastError());

  // Stage 2: reuse decode-dsv4 merge kernel (D_V=512 identical for both).
  constexpr int MERGE_BLOCK_THREADS = 64;
  constexpr int MERGE_DIMS_PER_THREAD = KV::D_V / MERGE_BLOCK_THREADS;
  auto merge_kernel = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, KV::D_V, MERGE_BLOCK_THREADS,
                                                          MERGE_DIMS_PER_THREAD>;
  dim3 grid2(num_tokens, q_heads);
  dim3 block2(MERGE_BLOCK_THREADS);
  const size_t merge_smem_bytes = (size_t)num_splits * sizeof(float);
  merge_kernel<<<grid2, block2, merge_smem_bytes, stream>>>(
      mid_out, mid_lse, output, out_lse, attn_sink, num_tokens, num_splits, q_heads, h_blocks * HPB,
      stride_out_lse);"""
    new1 = """  const int num_splits_eff = (num_splits + chunks_per_block - 1) / chunks_per_block;
  dim3 grid1(num_tokens, h_blocks, num_splits_eff);
  dim3 block1(DSV3_2_BLOCK_THREADS);
  kernel<<<grid1, block1, DYN_SMEM_BYTES, stream>>>(
      Q, KV_cache, indices, mid_out, mid_lse, topk_length, num_tokens, q_heads, topk, num_splits_eff,
      chunks_per_block, sm_scale, stride_kv_block, stride_indices_token, stride_kv_row);
  DSV3_2_CUDA_CHECK(cudaGetLastError());

  // Stage 2: reuse decode-dsv4 merge kernel (D_V=512 identical for both).
  constexpr int MERGE_BLOCK_THREADS = 64;
  constexpr int MERGE_DIMS_PER_THREAD = KV::D_V / MERGE_BLOCK_THREADS;
  auto merge_kernel = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, KV::D_V, MERGE_BLOCK_THREADS,
                                                          MERGE_DIMS_PER_THREAD>;
  dim3 grid2(num_tokens, q_heads);
  dim3 block2(MERGE_BLOCK_THREADS);
  const size_t merge_smem_bytes = (size_t)num_splits_eff * sizeof(float);
  merge_kernel<<<grid2, block2, merge_smem_bytes, stream>>>(
      mid_out, mid_lse, output, out_lse, attn_sink, num_tokens, num_splits_eff, q_heads, h_blocks * HPB,
      stride_out_lse);"""
    assert old1 in s1, "old1 not found in sparse_mla_sm120_decode_dsv3_2.cu"
    p1.write_text(s1.replace(old1, new1, 1))

    p2 = fi / "data/csrc/sparse_mla_sm120_decode_dsv4.cu"
    s2 = p2.read_text()
    old2 = """  dim3 grid1(num_tokens, h_blocks, num_splits);
  dim3 block1(Cfg::BLOCK_THREADS);
  kernel<<<grid1, block1, DYN_SMEM_BYTES, stream>>>(
      Q, KV_cache, indices, mid_out, mid_lse, topk_length, extra_KV_cache, extra_indices,
      extra_topk_length, extra_topk, pbs_extra, stride_extra_kv_block, num_tokens, q_heads, topk,
      num_splits, chunks_per_block, sm_scale, stride_kv_block, stride_indices_token,
      stride_extra_indices_token);
  CUDA_CHECK_BOOL(cudaGetLastError());

  // Stage 2: merge splits → final output + LSE.
  // Grid: (num_tokens, NUM_HEADS). One block (BLOCK_THREADS=64) covers the
  // full D_V via uint4 vec loads: D_V=512 -> 8 bf16/thread, D_V=1024 (DOTS3_SWA)
  // -> 16, i.e. 2 uint4 per thread. Both keep DIMS_PER_THREAD % 8 == 0, which
  // the merge kernel static_asserts.
  // For h=128/T=16 this is 2048 blocks vs the prior 8192 (4× fewer).
  constexpr int MERGE_BLOCK_THREADS = 64;
  constexpr int MERGE_DIMS_PER_THREAD = KV::D_V / MERGE_BLOCK_THREADS;
  auto merge_kernel = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, KV::D_V, MERGE_BLOCK_THREADS,
                                                          MERGE_DIMS_PER_THREAD>;
  dim3 grid2(num_tokens, q_heads);
  dim3 block2(MERGE_BLOCK_THREADS);
  const size_t merge_smem_bytes = (size_t)num_splits * sizeof(float);
  merge_kernel<<<grid2, block2, merge_smem_bytes, stream>>>(
      mid_out, mid_lse, output, out_lse, attn_sink, num_tokens, num_splits, q_heads, h_blocks * HPB,
      stride_out_lse);"""
    new2 = """  const int num_splits_eff = (num_splits + chunks_per_block - 1) / chunks_per_block;
  dim3 grid1(num_tokens, h_blocks, num_splits_eff);
  dim3 block1(Cfg::BLOCK_THREADS);
  kernel<<<grid1, block1, DYN_SMEM_BYTES, stream>>>(
      Q, KV_cache, indices, mid_out, mid_lse, topk_length, extra_KV_cache, extra_indices,
      extra_topk_length, extra_topk, pbs_extra, stride_extra_kv_block, num_tokens, q_heads, topk,
      num_splits_eff, chunks_per_block, sm_scale, stride_kv_block, stride_indices_token,
      stride_extra_indices_token);
  CUDA_CHECK_BOOL(cudaGetLastError());

  // Stage 2: merge splits → final output + LSE.
  constexpr int MERGE_BLOCK_THREADS = 64;
  constexpr int MERGE_DIMS_PER_THREAD = KV::D_V / MERGE_BLOCK_THREADS;
  auto merge_kernel = sparse_mla_decode_dsv4_merge_kernel<NUM_HEADS, KV::D_V, MERGE_BLOCK_THREADS,
                                                          MERGE_DIMS_PER_THREAD>;
  dim3 grid2(num_tokens, q_heads);
  dim3 block2(MERGE_BLOCK_THREADS);
  const size_t merge_smem_bytes = (size_t)num_splits_eff * sizeof(float);
  merge_kernel<<<grid2, block2, merge_smem_bytes, stream>>>(
      mid_out, mid_lse, output, out_lse, attn_sink, num_tokens, num_splits_eff, q_heads, h_blocks * HPB,
      stride_out_lse);"""
    assert old2 in s2, "old2 not found in sparse_mla_sm120_decode_dsv4.cu"
    p2.write_text(s2.replace(old2, new2, 1))

    for rel in [
        "data/include/flashinfer/attention/sparse_mla_sm120/decode_dsv3_2_kernel.cuh",
        "data/include/flashinfer/attention/sparse_mla_sm120/decode_dsv4_kernel.cuh",
    ]:
        pk = fi / rel
        sk = pk.read_text()
        oldk = """      global_sum[0] = global_sum[0] * alpha0 + block_local_sum0 * block_rescale0;
      global_sum[1] = global_sum[1] * alpha1 + block_local_sum1 * block_rescale1;"""
        newk = """      global_sum[0] = fmaf(global_sum[0], alpha0, __fmul_rn(block_local_sum0, block_rescale0));
      global_sum[1] = fmaf(global_sum[1], alpha1, __fmul_rn(block_local_sum1, block_rescale1));"""
        assert oldk in sk, f"oldk not found in {rel}"
        pk.write_text(sk.replace(oldk, newk, 1))
    print("Patched FlashInfer 0.7.0.post1 SM120 sparse MLA sources cleanly!")


def build_aot():
    from flashinfer.jit.mla import gen_sparse_mla_sm120_module

    spec = gen_sparse_mla_sm120_module()
    spec.build(verbose=False)
    assert spec.jit_library_path.is_file(), f"missing {spec.jit_library_path}"
    installed = []
    for dst in [
        spec.aot_path,
        Path("/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/providers/sm120f/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so"),
        Path("/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so"),
    ]:
        if dst.parent.is_dir():
            shutil.copy2(spec.jit_library_path, dst)
            dst.chmod(0o755)
            installed.append(str(dst))
    assert installed, "No flashinfer_jit_cache destination found!"
    print("Installed patched FlashInfer SM120 sparse MLA to:", installed)


def patch_vllm_guard():
    pf = Path("/opt/ernie55-sm120/vllm/vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py")
    sf = pf.read_text()
    oldf = """    from flashinfer.mla import _sparse_mla_sm120 as sm120

    num_splits = (topk + 63) // 64 + (extra_topk + 63) // 64"""
    newf = """    from flashinfer.mla import _sparse_mla_sm120 as sm120

    if not hasattr(sm120, "_decode_dsv4_num_token_buckets"):
        _PINNED_SM120_DSV4_SHAPES.add(key)
        return

    num_splits = (topk + 63) // 64 + (extra_topk + 63) // 64"""
    assert oldf in sf, "Expected cpb block not found in flashinfer_sparse.py"
    pf.write_text(sf.replace(oldf, newf, 1))
    print("Patched flashinfer_sparse.py for FlashInfer 0.7.0.post1 SM120")


def verify_runtime():
    import ctypes
    import importlib.metadata as metadata
    import subprocess

    print("tilelang:", metadata.version("tilelang"))
    print("tile_kernels:", metadata.version("tile_kernels"))
    print("flashinfer-python:", metadata.version("flashinfer-python"))

    for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
        assert Path(f"/opt/ernie55-sm120/vllm/vllm/{name}.abi3.so").read_bytes()[:4] == b"\x7fELF"

    for p in (
        "/opt/ernie55-sm120/overlay_v2/ernie55_p2p_ar_sm120.so",
        "/opt/ernie55-sm120/overlay_v4/ernie55_sp_p2p_sm120.so",
        "/opt/ernie55-sm120/overlay_v5/ernie55_fused_ar_sm120.so",
        "/opt/ernie55-sm120/overlay_v6/ernie55_fast_router_sm120.so",
        "/opt/ernie55-sm120/overlay_v7/ernie55_fast_routing_sm120.so",
        "/opt/ernie55-sm120/overlay_v10/ernie55_fused_ar_v3_sm120.so",
    ):
        assert Path(p).read_bytes()[:4] == b"\x7fELF", f"missing ELF {p}"
    for p in (
        "/opt/ernie55-sm120/overlay_v4/ernie55_sp_p2p_sm120.so",
        "/opt/ernie55-sm120/overlay_v5/ernie55_fused_ar_sm120.so",
        "/opt/ernie55-sm120/overlay_v6/ernie55_fast_router_sm120.so",
        "/opt/ernie55-sm120/overlay_v7/ernie55_fast_routing_sm120.so",
        "/opt/ernie55-sm120/overlay_v10/ernie55_fused_ar_v3_sm120.so",
    ):
        ctypes.CDLL(p)

    from vllm.model_executor.model_loader.direct_io import _native as direct_native

    native_path = getattr(direct_native, "prebuild", direct_native._build)()
    assert "liburing.so" in subprocess.check_output(["ldd", str(native_path)], text=True)

    import vllm.models.ernie5_5  # noqa: F401
    from vllm.models.ernie5_5.nvidia.model import Ernie5_5ForCausalLM  # noqa: F401

    print("vllm-ernie55-sm120 standalone build checks PASSED!")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"patch_sources": patch_sources, "build_aot": build_aot, "patch_vllm_guard": patch_vllm_guard, "verify": verify_runtime}[cmd]()
