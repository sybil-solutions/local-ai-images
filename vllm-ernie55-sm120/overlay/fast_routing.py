# SPDX-License-Identifier: Apache-2.0
"""SM120 1-warp bit-exact 512-expert top-10 routing kernel wrapper (PDL)."""
from __future__ import annotations

import ctypes
import os
from typing import Any

import torch

_LIB: Any = None
_SO_CANDIDATES = (
    os.path.join(os.path.dirname(__file__), "ernie55_fast_routing_sm120.so"),
    "/opt/ernie55-sm120/overlay_v7/ernie55_fast_routing_sm120.so",
)


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    for p in _SO_CANDIDATES:
        if os.path.isfile(p):
            lib = ctypes.CDLL(p)
            lib.ernie55_fast_routing_512_top10.argtypes = [
                ctypes.c_uint64,  # scores_ptr
                ctypes.c_uint64,  # bias_ptr
                ctypes.c_uint64,  # scale_ptr
                ctypes.c_uint64,  # pad_ptr (0 if None)
                ctypes.c_uint64,  # weights_ptr
                ctypes.c_uint64,  # ids_ptr
                ctypes.c_int64,   # num_tokens
                ctypes.c_int64,   # stride
                ctypes.c_int,     # is_fp16
                ctypes.c_int,     # renorm
                ctypes.c_int,     # use_pdl
                ctypes.c_uint64,  # stream
            ]
            lib.ernie55_fast_routing_512_top10.restype = None
            _LIB = lib
            return _LIB
    return None


def fast_ernie55_routing_512_top10(
    gating_output: torch.Tensor,
    bias: torch.Tensor,
    scale: torch.Tensor,
    renormalize: bool,
    is_padding: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if os.environ.get("ERNIE55_SM120_FAST_ROUTING", "1") == "0":
        return None
    if (
        not gating_output.is_cuda
        or gating_output.shape[1] != 512
        or gating_output.stride(1) != 1
        or gating_output.dtype not in (torch.float32, torch.float16)
        or bias.dtype != torch.float32
        or scale.dtype != torch.float32
        or not bias.is_contiguous()
        or not scale.is_contiguous()
    ):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    num_tokens = int(gating_output.shape[0])
    weights = torch.empty((num_tokens, 10), dtype=torch.float32, device=gating_output.device)
    ids = torch.empty((num_tokens, 10), dtype=torch.int32, device=gating_output.device)
    if num_tokens == 0:
        return weights, ids
    pad_ptr = 0
    if is_padding is not None:
        if not is_padding.is_contiguous() or is_padding.element_size() != 1:
            is_padding = is_padding.to(torch.uint8).contiguous()
        pad_ptr = int(is_padding.data_ptr())
    use_pdl = 1 if os.environ.get("ERNIE55_SM120_P2P_PDL", "1") != "0" else 0
    stream = int(torch.cuda.current_stream(gating_output.device).cuda_stream)
    lib.ernie55_fast_routing_512_top10(
        int(gating_output.data_ptr()),
        int(bias.data_ptr()),
        int(scale.data_ptr()),
        pad_ptr,
        int(weights.data_ptr()),
        int(ids.data_ptr()),
        num_tokens,
        int(gating_output.stride(0)),
        1 if gating_output.dtype == torch.float16 else 0,
        1 if renormalize else 0,
        use_pdl,
        stream,
    )
    return weights, ids
