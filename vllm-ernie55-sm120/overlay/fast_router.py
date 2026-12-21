"""Fast 188-SM BF16->FP32 linear for ERNIE-5.5 router & compressor gates on RTX PRO 6000."""
from __future__ import annotations

import ctypes
import os

import torch

_LIB = None
_SO_CANDIDATES = (
    "/opt/ernie55-sm120/overlay_v6/ernie55_fast_router_sm120.so",
)


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    for path in _SO_CANDIDATES:
        if os.path.isfile(path):
            lib = ctypes.CDLL(path)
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


def fast_bf16_fp32_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Compute x @ weight.T in FP32 using custom 188-SM split-K kernel (small M) or cuBLAS."""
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
    if (K % 1024) == 0 and (M <= 32 or (M <= 64 and N <= 256)):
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
