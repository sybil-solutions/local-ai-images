"""188-SM SM120 BF16->FP32 fast router & HCA gate linear.

Cold-weight GPU 1 verified winners:
- M <= 8: custom 1-launch PDL CUDA kernel (fast_bf16_fp32_gemm, ~3-4 us)
- 9 <= M <= 128, N >= 1024 (ERNIE-5.5 split-feature MoE router + HCA fused_wkv_wgate):
    TileLang bf16_gemm_partials(shards=4, bM=64, bN=64) + splitk_reduce(4) -> 7.6-9.5 us cold!
    (vs 12-17 us with shards=8, bN=32 and 14-19 us with SM80 cuBLASLt!)
- 9 <= M <= 128, N <= 512:
    TileLang bf16_gemm_partials(shards=8, bM=32/64, bN=32) + splitk_reduce(8) -> 2.4-6.4 us cold!
Pre-compiles outside CUDA graph capture so graph capture is 100% JIT-free.
"""
import ctypes
import os
import torch

_LIB = None
_TRIED_LOAD = False
_TL_SPLITK_CACHE: dict[tuple[int, int, int, int, int], tuple] = {}
_TL_REDUCE_CACHE: dict[tuple[int, int], object] = {}


def _get_lib():
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True
    for p in (
        "/opt/ernie55-sm120/overlay_v6/ernie55_fast_router_sm120.so",
        "/opt/ernie55-sm120/ernie55_fast_router_sm120.so",
    ):
        if os.path.exists(p):
            lib = ctypes.CDLL(p)
            lib.fast_bf16_fp32_gemm.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
            ]
            lib.fast_bf16_fp32_gemm.restype = None
            _LIB = lib
            return _LIB
    return None


def _pick_cfg(N: int, M: int) -> tuple[int, int, int]:
    if N >= 1024:
        # Cold-weight GPU 1 winner: shards=4, bN=64 (32 for M<=32, 64 for M>32)
        return (4, 32 if M <= 32 else 64, 64)
    return (8, 32 if (M <= 64 or N <= 128) else 64, 32)


def _get_tl_splitk(N: int, K: int, shards: int, bM: int, bN: int):
    key = (N, K, shards, bM, bN)
    hit = _TL_SPLITK_CACHE.get(key)
    if hit is not None:
        return hit
    if torch.cuda.is_current_stream_capturing():
        return None
    from vllm.models.deepseek_v4_1.tilelang.gemm import bf16_gemm_partials, splitk_reduce

    rkey = (N, shards)
    red = _TL_REDUCE_CACHE.get(rkey)
    if red is None:
        red = splitk_reduce(N, shards, out_dtype="float32")
        _TL_REDUCE_CACHE[rkey] = red
    for m_tile in (32, 64):
        k2 = (N, K, shards, m_tile, bN)
        if k2 not in _TL_SPLITK_CACHE:
            part = bf16_gemm_partials(
                N, K, shards, block_M=m_tile, block_N=bN, num_stages=3, threads=128
            )
            _TL_SPLITK_CACHE[k2] = (shards, part, red)
    return _TL_SPLITK_CACHE[key]


def fast_bf16_fp32_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Compute x @ weight.T in FP32 using SM120 PDL split-K / Tensor Cores."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if x.ndim != 2:
        x = x.reshape(-1, weight.shape[1])
    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(weight.shape[0])
    if M == 0:
        return torch.empty((0, N), dtype=torch.float32, device=x.device)
    xc = x if x.is_contiguous() else x.contiguous()
    wc = weight if weight.is_contiguous() else weight.contiguous()

    if (K % 512) == 0 and (N % 64 if N >= 1024 else N % 32) == 0:
        sh0, bm0, bn0 = _pick_cfg(N, 64)
        if (N, K, sh0, 32, bn0) not in _TL_SPLITK_CACHE and not torch.cuda.is_current_stream_capturing():
            _get_tl_splitk(N, K, sh0, 32, bn0)
        if 9 <= M <= 128:
            sh, bM, bN = _pick_cfg(N, M)
            entry = _get_tl_splitk(N, K, sh, bM, bN)
            if entry is not None:
                shards, part, red = entry
                partials = torch.empty((shards, M, N), dtype=torch.float32, device=xc.device)
                out = torch.empty((M, N), dtype=torch.float32, device=xc.device)
                part(xc, wc, partials)
                red(partials, out)
                return out

    if (K % 1024) == 0 and M <= 8:
        lib = _get_lib()
        if lib is not None:
            out = torch.empty((M, N), dtype=torch.float32, device=xc.device)
            stream_ptr = int(torch.cuda.current_stream().cuda_stream)
            lib.fast_bf16_fp32_gemm(
                int(xc.data_ptr()),
                int(wc.data_ptr()),
                int(out.data_ptr()),
                M,
                N,
                K,
                stream_ptr,
            )
            return out

    return torch.mm(xc, wc.T, out_dtype=torch.float32)
