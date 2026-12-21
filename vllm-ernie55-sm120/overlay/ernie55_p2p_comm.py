# SPDX-License-Identifier: Apache-2.0
"""SM120 TP=2 PCIe Gen5 P2P All-Reduce (64-CTA 1-Kernel Register-Cached + PDL) & All-Gather."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import importlib.util
import os
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)

_EXT: Any = None
_SO_CANDIDATES = (
    "/opt/ernie55-sm120/overlay_v2/ernie55_p2p_ar_sm120.so",
)

_FUSED_LIB: Any = None
_FUSED_SO_CANDIDATES = (
    "/opt/ernie55-sm120/overlay_v10/ernie55_fused_ar_v3_sm120.so",
    "/opt/ernie55-sm120/overlay_v5/ernie55_fused_ar_sm120.so",
)

_K_NSLOTS = 4
_K_FLAG_STRIDE = 32
_AG_SLOT_BYTES = 524288 * 16  # 8 MiB / rank / slot (must match ernie55_p2p_ar_sm120.cu)
_FUSED_MAX_U4 = 262144        # 4 MiB / slot -> 16 MiB total VRAM for 4 slots (covers ALL decode AR!)


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    for p in _SO_CANDIDATES:
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("ernie55_p2p_ar_sm120", p)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            return _EXT
    raise FileNotFoundError(f"ernie55_p2p_ar_sm120.so not found in {_SO_CANDIDATES}")


def _load_fused_lib():
    global _FUSED_LIB
    if _FUSED_LIB is not None:
        return _FUSED_LIB
    for path in _FUSED_SO_CANDIDATES:
        if os.path.isfile(path):
            lib = ctypes.CDLL(path)
            lib.fused_ar_create.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.fused_ar_create.restype = ctypes.c_void_p
            lib.fused_ar_attach.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.fused_ar_attach.restype = ctypes.c_int
            lib.fused_ar_run.argtypes = [
                ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ]
            lib.fused_ar_run.restype = None
            lib.fused_ar_destroy.argtypes = [ctypes.c_void_p]
            lib.fused_p2p_exchange_run.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
            ]
            lib.fused_ar_destroy.restype = None
            _FUSED_LIB = lib
            return _FUSED_LIB
    raise FileNotFoundError(f"ernie55_fused_ar_sm120.so not found in {_FUSED_SO_CANDIDATES}")


class Ernie55P2PComm:
    """TP=2 single-node PCIe Gen5 direct P2P All-Reduce (unified 64-CTA 1-kernel) + All-Gather."""

    backend_name = "ERNIE55_SM120_P2P"

    def __init__(self, group: ProcessGroup, device: int | str | torch.device) -> None:
        self.disabled = True
        self.group = group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.use_pdl = os.environ.get("ERNIE55_SM120_P2P_PDL", "1") != "0"
        self.enable_ag = os.environ.get("ERNIE55_SM120_P2P_AG", "1") != "0"
        self.max_ar_bytes = _FUSED_MAX_U4 * 16

        if self.world_size != 2 or not torch.cuda.is_available():
            return

        dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
        dev_indices: list[int] = [0, 0]
        dist.all_gather_object(dev_indices, int(dev_idx), group=group)
        peer_dev = dev_indices[1 - self.rank]
        if dev_idx == peer_dev or not torch.cuda.can_device_access_peer(dev_idx, peer_dev):
            logger.warning_once("Ernie55P2PComm: PCIe P2P unavailable between %d and %d", dev_idx, peer_dev)
            return

        self.fused_lib = _load_fused_lib()
        with torch.cuda.device(dev_idx):
            rh = (ctypes.c_uint8 * 64)()
            fh = (ctypes.c_uint8 * 64)()
            fhdl = self.fused_lib.fused_ar_create(self.rank, dev_idx, peer_dev, _FUSED_MAX_U4, rh, fh)
            if not fhdl:
                logger.warning_once("Ernie55P2PComm: fused_ar_create failed")
                return
            all_fh: list[Any] = [None, None]
            dist.all_gather_object(all_fh, (bytes(rh), bytes(fh)), group=group)
            pr, pf = all_fh[1 - self.rank]
            rc = self.fused_lib.fused_ar_attach(
                fhdl,
                (ctypes.c_uint8 * 64).from_buffer_copy(pr),
                (ctypes.c_uint8 * 64).from_buffer_copy(pf),
            )
            if rc != 0:
                self.fused_lib.fused_ar_destroy(fhdl)
                logger.warning_once("Ernie55P2PComm: fused_ar_attach failed")
                return
            self.fused_handle = fhdl

            self.ag_ready = False
            if self.enable_ag:
                try:
                    ext = _load_ext()
                    self.ext = ext
                    ext.enable_peer_access(peer_dev)
                    self.ag_data_ptr = int(ext.raw_malloc(_K_NSLOTS * 2 * _AG_SLOT_BYTES))
                    self.ag_flags_ptr = int(ext.raw_malloc(_K_NSLOTS * 2 * _K_FLAG_STRIDE * 4))
                    self.ag_ctrl = torch.zeros(8, dtype=torch.int32, device=self.device)
                    self.ag_timeout = torch.zeros(1, dtype=torch.int32, device=self.device)
                    my_ag_handles = (
                        ext.raw_ipc_handle(self.ag_data_ptr),
                        ext.raw_ipc_handle(self.ag_flags_ptr),
                    )
                    all_ag_handles: list[Any] = [None, None]
                    dist.all_gather_object(all_ag_handles, my_ag_handles, group=group)
                    peer_ag = all_ag_handles[1 - self.rank]
                    self.ag_peers_data = [int(ext.raw_open_ipc(peer_ag[0]))]
                    self.ag_peers_flags = [int(ext.raw_open_ipc(peer_ag[1]))]
                    self.ag_ready = True
                except Exception as exc:
                    logger.warning_once("Ernie55P2PComm: AG init skipped: %s", exc)

        self.disabled = False
        logger.info_once(
            "Ernie55P2PComm ACTIVE (rank=%d dev=%d<->%d, Tiered 16/64/128-CTA 1-Kernel AR+Exch<=4 MiB [21 MiB], AG<=%d MiB, PDL=%s)",
            self.rank, dev_idx, peer_dev, _AG_SLOT_BYTES // (1024 * 1024), self.use_pdl,
        )

    @property
    def all_reduce_capacity_bytes(self) -> int:
        return self.max_ar_bytes

    @contextmanager
    def capture(self, *args, **kwargs):
        yield

    def failure(self):
        return None

    def close(self) -> None:
        self.disabled = True
        h = getattr(self, "fused_handle", None)
        if h is not None:
            self.fused_handle = None
            self.fused_lib.fused_ar_destroy(h)

    def should_custom_ar(self, input_: torch.Tensor) -> bool:
        if self.disabled or not input_.is_cuda or input_.dtype != torch.bfloat16:
            return False
        nbytes = input_.nbytes
        return 0 < nbytes <= self.max_ar_bytes and (nbytes % 16) == 0

    def custom_all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        orig_shape = input_.shape
        xc = input_ if input_.is_contiguous() else input_.contiguous()
        out = torch.empty_like(xc)
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)
        self.fused_lib.fused_ar_run(
            self.fused_handle,
            int(xc.data_ptr()),
            int(out.data_ptr()),
            xc.nbytes // 16,
            1 if self.use_pdl else 0,
            stream_ptr,
        )
        return out.view(orig_shape)

    def should_p2p_exchange(self, send_buf: torch.Tensor) -> bool:
        if self.disabled or not send_buf.is_cuda:
            return False
        nbytes = send_buf.nbytes
        return 0 < nbytes <= self.max_ar_bytes and (nbytes % 16) == 0

    def p2p_exchange(self, send_buf: torch.Tensor) -> torch.Tensor:
        orig_shape = send_buf.shape
        sc = send_buf if send_buf.is_contiguous() else send_buf.contiguous()
        recv_buf = torch.empty_like(sc)
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)
        self.fused_lib.fused_p2p_exchange_run(
            self.fused_handle,
            int(sc.data_ptr()),
            int(recv_buf.data_ptr()),
            sc.nbytes // 16,
            1 if self.use_pdl else 0,
            stream_ptr,
        )
        return recv_buf.view(orig_shape)

    def should_all_gather(self, input_: torch.Tensor, dim: int) -> bool:
        if self.disabled or not self.ag_ready or not input_.is_cuda:
            return False
        if input_.numel() == 0 or input_.nbytes > _AG_SLOT_BYTES:
            return False
        if input_.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn, torch.uint8, torch.int32):
            return False
        if dim < 0:
            dim += input_.ndim
        if dim == 0:
            return (input_.nbytes % 16) == 0
        if dim == input_.ndim - 1:
            row_bytes = int(input_.shape[-1]) * input_.element_size()
            return (row_bytes % 16) == 0
        return False

    def all_gather(self, input_: torch.Tensor, dim: int) -> torch.Tensor:
        if dim < 0:
            dim += input_.ndim
        x = input_.contiguous()
        if dim == 0:
            n_bf16 = x.nbytes // 2
            x_bf16 = x.reshape(-1).view(torch.uint8).view(torch.bfloat16).view(1, n_bf16)
            out_bf16 = torch.empty((1, 2 * n_bf16), dtype=torch.bfloat16, device=x.device)
            self.ext.allgather_bf16(
                x_bf16, self.rank, self.ag_peers_data, self.ag_peers_flags,
                self.ag_data_ptr, self.ag_flags_ptr, self.ag_ctrl, out_bf16, self.ag_timeout, 8, 0,
            )
            out_shape = (x.shape[0] * 2,) + tuple(x.shape[1:])
            return out_bf16.reshape(-1).view(torch.uint8).view(x.dtype).view(out_shape)
        row_bf16 = (int(x.shape[-1]) * x.element_size()) // 2
        M = int(x.numel() // x.shape[-1])
        x_bf16 = x.reshape(-1).view(torch.uint8).view(torch.bfloat16).view(M, row_bf16)
        out_bf16 = torch.empty((M, 2 * row_bf16), dtype=torch.bfloat16, device=x.device)
        self.ext.allgather_bf16(
            x_bf16, self.rank, self.ag_peers_data, self.ag_peers_flags,
            self.ag_data_ptr, self.ag_flags_ptr, self.ag_ctrl, out_bf16, self.ag_timeout, 8, 0,
        )
        out_shape = tuple(x.shape[:-1]) + (int(x.shape[-1]) * 2,)
        return out_bf16.reshape(-1).view(torch.uint8).view(x.dtype).view(out_shape)
