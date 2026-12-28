# SPDX-License-Identifier: Apache-2.0
"""SM120 TP=2 PCIe P2P IPC fused collectives for Hy4.1-Flash (Wave 3).

Provides five CUDA-Graph-safe P2P IPC ops (zero NCCL in decode):
  1. fused_ar_rmsnorm: 1-kernel AllReduce + optional residual + RMSNorm (H=3072, M<=512)
  2. all_reduce:       1-kernel arbitrary-shape BF16 AllReduce (up to 8 MiB, 5 tiers)
  3. all_gather:       1-kernel dtype-agnostic AllGather (dim=0 or dim=-1, up to 32 MiB/rank)
  4. fast_argmax:      1-CTA vocab-parallel greedy argmax (batch<=128, exact tie-breaking)
  5. fused_add_argmax: 2-stage fused BF16 (base+delta) multi-CTA local + P2P global argmax
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.all_reduce_utils import gpu_p2p_access_check
from vllm.distributed.device_communicators.custom_all_reduce import _all_ranks_true
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_SO_PATH = Path(__file__).with_name("hy41_p2p_sm120.so")
_MAX_FUSED_NORM_ROWS = 512
_NORM_HIDDEN = 3072
_MAX_AR_BF16_NUMEL = 524288 * 8  # 8 MiB
_MAX_AG_BYTES = 2097152 * 16     # 32 MiB per rank
_MAX_ARGMAX_BATCH = 128

_lib_cache: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL | None:
    global _lib_cache
    if _lib_cache is not None:
        return _lib_cache
    so_path = os.environ.get("VLLM_HY41_P2P_SO", str(_SO_PATH))
    if not os.path.exists(so_path):
        return None
    lib = ctypes.CDLL(so_path)
    lib.hy41_p2p_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.hy41_p2p_create.restype = ctypes.c_void_p
    lib.hy41_p2p_attach.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.hy41_p2p_attach.restype = ctypes.c_int
    lib.hy41_fused_ar_rmsnorm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hy41_fused_ar_rmsnorm.restype = ctypes.c_int
    lib.hy41_fast_ar.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hy41_fast_ar.restype = ctypes.c_int
    lib.hy41_fast_allgather.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hy41_fast_allgather.restype = ctypes.c_int
    lib.hy41_fast_argmax.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hy41_fast_argmax.restype = ctypes.c_int
    lib.hy41_fused_add_p2p_argmax.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.hy41_fused_add_p2p_argmax.restype = ctypes.c_int
    lib.hy41_p2p_destroy.argtypes = [ctypes.c_void_p]
    lib.hy41_p2p_destroy.restype = None
    _lib_cache = lib
    return lib


class Hy41P2PCommunicator:
    """TP=2 SM120 P2P IPC communicator for fused AR+RMSNorm, fast AR, fast AllGather, and fused argmax."""

    def __init__(self, cpu_group: ProcessGroup, device: int | str | torch.device) -> None:
        self.disabled = True
        self._handle: int | None = None
        self._lib: ctypes.CDLL | None = None
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(cpu_group)
        self.rank = dist.get_rank(cpu_group)

        if os.environ.get("VLLM_HY41_P2P_ENABLE", "1") != "1":
            return
        if self.world_size != 2 or not current_platform.is_cuda():
            return
        if not current_platform.is_device_capability_family(120):
            return
        lib = _load_lib()
        if lib is None:
            logger.warning_once("hy41_p2p_sm120.so not found; skipping Hy41 P2P IPC.")
            return

        if not all(in_the_same_node_as(cpu_group, source_rank=0)):
            return

        my_dev = 0 if self.device.index is None else int(self.device.index)
        devs = [0, 0]
        dist.all_gather_object(devs, my_dev, group=cpu_group)
        peer_dev = devs[1 - self.rank]
        can_p2p = gpu_p2p_access_check(my_dev, peer_dev)
        if not _all_ranks_true(cpu_group, can_p2p):
            return

        rbuf_h = (ctypes.c_uint8 * 64)()
        flag_h = (ctypes.c_uint8 * 64)()
        handle = lib.hy41_p2p_create(self.rank, my_dev, peer_dev, rbuf_h, flag_h)
        if not _all_ranks_true(cpu_group, bool(handle)):
            if handle:
                lib.hy41_p2p_destroy(handle)
            return

        all_meta: list[Any] = [None, None]
        dist.all_gather_object(all_meta, (bytes(rbuf_h), bytes(flag_h)), group=cpu_group)
        peer_rbuf, peer_flag = all_meta[1 - self.rank]
        rc = lib.hy41_p2p_attach(handle, peer_rbuf, peer_flag)
        if not _all_ranks_true(cpu_group, rc == 0):
            lib.hy41_p2p_destroy(handle)
            return

        dist.barrier(group=cpu_group)
        self._lib = lib
        self._handle = handle
        self.enable_norm = os.environ.get("VLLM_HY41_P2P_NORM", "1") == "1"
        self.enable_ar = os.environ.get("VLLM_HY41_P2P_AR", "1") == "1"
        self.enable_ag = os.environ.get("VLLM_HY41_P2P_AG", "1") == "1"
        self.enable_argmax = os.environ.get("VLLM_HY41_P2P_ARGMAX", "1") == "1"
        self.disabled = False
        logger.info_once(
            "Initialized Hy41 SM120 P2P IPC communicator v3 (TP=2, dev %d <-> %d): "
            "fused AR+RMSNorm (H=%d, M<=%d), fast AR (<=8MiB), fast AG (<=32MiB/r), fused add+argmax.",
            my_dev,
            peer_dev,
            _NORM_HIDDEN,
            _MAX_FUSED_NORM_ROWS,
        )

    def supports_fused_norm(
        self,
        hidden_states: torch.Tensor,
        gamma: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> bool:
        if (
            self.disabled
            or not self.enable_norm
            or not hidden_states.is_cuda
            or not hidden_states.is_contiguous()
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != _NORM_HIDDEN
            or not (1 <= hidden_states.shape[0] <= _MAX_FUSED_NORM_ROWS)
            or (hidden_states.data_ptr() & 15) != 0
        ):
            return False
        if gamma is not None and (
            not gamma.is_cuda
            or not gamma.is_contiguous()
            or gamma.dtype != torch.bfloat16
            or gamma.numel() != _NORM_HIDDEN
            or (gamma.data_ptr() & 15) != 0
        ):
            return False
        if residual is not None and (
            not residual.is_cuda
            or not residual.is_contiguous()
            or residual.dtype != torch.bfloat16
            or residual.shape != hidden_states.shape
            or (residual.data_ptr() & 15) != 0
        ):
            return False
        return True

    def fused_ar_rmsnorm(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        gamma: torch.Tensor,
        eps: float,
        write_residual: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._lib is not None and self._handle is not None
        m = int(hidden_states.shape[0])
        norm_out = torch.empty_like(hidden_states)
        res_ptr = residual.data_ptr() if residual is not None else 0
        res_out_ptr = hidden_states.data_ptr() if write_residual else 0
        stream = torch.cuda.current_stream(hidden_states.device).cuda_stream
        rc = self._lib.hy41_fused_ar_rmsnorm(
            self._handle,
            hidden_states.data_ptr(),
            res_ptr,
            gamma.data_ptr(),
            norm_out.data_ptr(),
            res_out_ptr,
            float(eps),
            m,
            0,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"hy41_fused_ar_rmsnorm failed with rc={rc}")
        return norm_out, hidden_states

    def supports_fast_ar(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and self.enable_ar
            and inp.is_cuda
            and inp.is_contiguous()
            and inp.dtype == torch.bfloat16
            and 0 < inp.numel() <= _MAX_AR_BF16_NUMEL
            and (inp.numel() & 7) == 0
            and (inp.data_ptr() & 15) == 0
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        assert self._lib is not None and self._handle is not None
        out = torch.empty_like(inp)
        stream = torch.cuda.current_stream(inp.device).cuda_stream
        rc = self._lib.hy41_fast_ar(
            self._handle,
            inp.data_ptr(),
            out.data_ptr(),
            int(inp.numel()),
            0,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"hy41_fast_ar failed with rc={rc}")
        return out

    def supports_fast_allgather(self, inp: torch.Tensor, dim: int) -> bool:
        if (
            self.disabled
            or not self.enable_ag
            or not inp.is_cuda
            or not inp.is_contiguous()
            or inp.numel() == 0
            or (inp.data_ptr() & 15) != 0
        ):
            return False
        ndim = inp.ndim
        if dim < 0:
            dim += ndim
        if dim != 0 and dim != ndim - 1:
            return False
        nbytes = inp.numel() * inp.element_size()
        if nbytes > _MAX_AG_BYTES or (nbytes & 15) != 0:
            return False
        if dim == ndim - 1 and ndim > 1:
            row_bytes = inp.shape[-1] * inp.element_size()
            if (row_bytes & 15) != 0:
                return False
        return True

    def all_gather(self, inp: torch.Tensor, dim: int) -> torch.Tensor:
        assert self._lib is not None and self._handle is not None
        ndim = inp.ndim
        if dim < 0:
            dim += ndim
        nbytes = inp.numel() * inp.element_size()
        total_u4 = nbytes >> 4
        out_shape = list(inp.shape)
        out_shape[dim] *= 2
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        last_dim = 1 if (dim == ndim - 1 and ndim > 1) else 0
        row_u4 = (inp.shape[-1] * inp.element_size()) >> 4 if last_dim else 0
        stream = torch.cuda.current_stream(inp.device).cuda_stream
        rc = self._lib.hy41_fast_allgather(
            self._handle,
            inp.data_ptr(),
            out.data_ptr(),
            total_u4,
            row_u4,
            last_dim,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"hy41_fast_allgather failed with rc={rc}")
        return out

    def supports_argmax(self, batch: int) -> bool:
        return not self.disabled and self.enable_argmax and 1 <= batch <= _MAX_ARGMAX_BATCH

    def fast_argmax(
        self, local_vals_fp32: torch.Tensor, global_idxs_i64: torch.Tensor
    ) -> torch.Tensor:
        assert self._lib is not None and self._handle is not None
        vals = local_vals_fp32.contiguous()
        idxs = global_idxs_i64.contiguous()
        out = torch.empty_like(idxs)
        stream = torch.cuda.current_stream(vals.device).cuda_stream
        rc = self._lib.hy41_fast_argmax(
            self._handle,
            vals.data_ptr(),
            idxs.data_ptr(),
            out.data_ptr(),
            int(vals.numel()),
            0,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"hy41_fast_argmax failed with rc={rc}")
        return out

    def supports_fused_add_argmax(
        self, base: torch.Tensor, delta: torch.Tensor | None = None
    ) -> bool:
        if (
            self.disabled
            or not self.enable_argmax
            or not base.is_cuda
            or not base.is_contiguous()
            or base.dtype != torch.bfloat16
            or base.ndim != 2
            or not (1 <= base.shape[0] <= _MAX_ARGMAX_BATCH)
            or base.shape[1] <= 0
            or (base.shape[1] & 7) != 0
            or (base.data_ptr() & 15) != 0
        ):
            return False
        if delta is not None and (
            not delta.is_cuda
            or not delta.is_contiguous()
            or delta.dtype != torch.bfloat16
            or delta.shape != base.shape
            or (delta.data_ptr() & 15) != 0
        ):
            return False
        return True

    def fused_add_argmax(
        self,
        base: torch.Tensor,
        delta: torch.Tensor | None,
        vocab_start: int,
    ) -> torch.Tensor:
        assert self._lib is not None and self._handle is not None
        batch = int(base.shape[0])
        v_local = int(base.shape[1])
        out = torch.empty((batch,), dtype=torch.int64, device=base.device)
        delta_ptr = delta.data_ptr() if delta is not None else 0
        stream = torch.cuda.current_stream(base.device).cuda_stream
        rc = self._lib.hy41_fused_add_p2p_argmax(
            self._handle,
            base.data_ptr(),
            delta_ptr,
            out.data_ptr(),
            batch,
            v_local,
            int(vocab_start),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"hy41_fused_add_p2p_argmax failed with rc={rc}")
        return out

    def destroy(self) -> None:
        if self._lib is not None and self._handle is not None:
            self._lib.hy41_p2p_destroy(self._handle)
            self._handle = None
            self.disabled = True
