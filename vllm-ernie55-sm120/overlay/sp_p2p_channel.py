"""0-SM PCIe Gen5 Hardware DMA Async Channel for ERNIE-5.5 TP2 SP Prefill Overlap.

Drop-in replacement for SpAsyncRoceChannel on single-node 2x RTX PRO 6000 (SM120)
systems with PCIe Gen5 P2P. Uses dedicated high-priority CUDA DMA stream
(cudaMemcpyAsync over CUDA IPC) so all 188 SMs remain 100% dedicated to compute
during overlapped FP8/BF16 gathers, VHA SendRecv, and MoE/dense reduce-scatter.
"""

from __future__ import annotations

import ctypes
import os
from typing import Any

import torch
import torch.distributed as dist

_SO_PATHS = (
    "/opt/ernie55-sm120/overlay_v4/ernie55_sp_p2p_sm120.so",
)

_LIB = None


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    for path in _SO_PATHS:
        if os.path.exists(path):
            lib = ctypes.CDLL(path)
            lib.sp_p2p_create.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.sp_p2p_create.restype = ctypes.c_void_p

            lib.sp_p2p_attach_peer.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.sp_p2p_attach_peer.restype = ctypes.c_int

            lib.sp_p2p_begin_op.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            lib.sp_p2p_begin_op.restype = None

            lib.sp_p2p_ring_doorbell.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_size_t,
                ctypes.c_uint64,
            ]
            lib.sp_p2p_ring_doorbell.restype = None

            lib.sp_p2p_wait_op.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            lib.sp_p2p_wait_op.restype = None

            lib.sp_p2p_get_err_count.argtypes = [ctypes.c_void_p]
            lib.sp_p2p_get_err_count.restype = ctypes.c_uint64

            lib.sp_p2p_destroy.argtypes = [ctypes.c_void_p]
            lib.sp_p2p_destroy.restype = None

            _LIB = lib
            return _LIB
    raise FileNotFoundError(f"ernie55_sp_p2p_sm120.so not found in {_SO_PATHS}")


class SpAsyncP2PChannel:
    """Drop-in replacement for SpAsyncRoceChannel backed by PCIe Gen5 P2P DMA."""

    def __init__(
        self,
        cpu_group: Any,
        rank: int,
        world_size: int,
        device: int,
        slot_bytes: int,
    ) -> None:
        if world_size != 2:
            raise ValueError(f"SpAsyncP2PChannel requires TP=2, got {world_size}")
        self.lib = _load_lib()
        self.rank: int = int(rank)
        self.world_size: int = int(world_size)
        self.peer: int = 1 - self.rank
        self.slot_bytes: int = int(slot_bytes)
        self.stripe_count: int = 1
        self.device = torch.device("cuda", device)

        # Gather peer CUDA device index first
        dev_list = [None, None]
        dist.all_gather_object(dev_list, int(device), group=cpu_group)
        my_dev = int(dev_list[self.rank])
        peer_dev = int(dev_list[self.peer])
        if my_dev == peer_dev:
            raise RuntimeError(f"SpAsyncP2PChannel: same device {my_dev} for both ranks")

        recv_h = (ctypes.c_uint8 * 64)()
        flags_h = (ctypes.c_uint8 * 64)()
        send_base_c = ctypes.c_uint64(0)
        recv_base_c = ctypes.c_uint64(0)

        handle = self.lib.sp_p2p_create(
            self.rank,
            my_dev,
            peer_dev,
            self.slot_bytes,
            recv_h,
            flags_h,
            ctypes.byref(send_base_c),
            ctypes.byref(recv_base_c),
        )
        if not handle:
            raise RuntimeError("sp_p2p_create returned null")
        self._handle = handle
        self.send_base: int = int(send_base_c.value)
        self.recv_base: int = int(recv_base_c.value)

        # Exchange IPC handles over cpu_group
        local_payload = (bytes(recv_h), bytes(flags_h))
        all_payloads = [None, None]
        dist.all_gather_object(all_payloads, local_payload, group=cpu_group)
        peer_recv_bytes, peer_flags_bytes = all_payloads[self.peer]
        peer_recv_h = (ctypes.c_uint8 * 64).from_buffer_copy(peer_recv_bytes)
        peer_flags_h = (ctypes.c_uint8 * 64).from_buffer_copy(peer_flags_bytes)

        rc = self.lib.sp_p2p_attach_peer(self._handle, peer_recv_h, peer_flags_h)
        if rc != 0:
            self.lib.sp_p2p_destroy(self._handle)
            self._handle = None
            raise RuntimeError("sp_p2p_attach_peer failed")
        dist.barrier(group=cpu_group)

        # State fields matching SpAsyncRoceChannel 1:1
        self.err_out = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.seq: int = 0
        self.inflight_seq: int | None = None
        self.stashed_shared_rs: Any = None
        self.stashed_shared_dbo: Any = None
        self.ready_shared_reduced: Any = None
        self.ready_shared_pair: Any = None
        self.pending_mhc_add_pair: Any = None
        self.ready_routed_sys_add: Any = None
        self.ready_fp8_dbo_gather: Any = None
        self.skip_shared_experts_once: bool = False

    def send_slot_addr(self, seq: int) -> int:
        return self.send_base + (seq & 1) * self.slot_bytes

    def recv_slot_addr(self, seq: int) -> int:
        return self.recv_base + (seq & 1) * self.slot_bytes

    def begin_op(self, nbytes: int) -> tuple[int, int, int]:
        if self.inflight_seq is not None:
            raise RuntimeError(
                f"SpAsyncP2PChannel already has seq={self.inflight_seq} in flight"
            )
        if nbytes <= 0 or nbytes % 16 != 0 or nbytes > self.slot_bytes:
            raise ValueError(
                f"Invalid SpAsyncP2PChannel payload {nbytes} (slot_bytes={self.slot_bytes})"
            )
        self.seq += 1
        seq = self.seq
        self.inflight_seq = seq
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)
        self.lib.sp_p2p_begin_op(self._handle, seq, stream_ptr)
        return seq, self.send_slot_addr(seq), self.recv_slot_addr(seq)

    def ring_doorbell(self, seq: int, nbytes: int) -> None:
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)
        self.lib.sp_p2p_ring_doorbell(self._handle, seq, nbytes, stream_ptr)

    def wait_op(self, seq: int) -> None:
        if self.inflight_seq != seq:
            raise RuntimeError(
                f"SpAsyncP2PChannel wait mismatch: expected {self.inflight_seq}, got {seq}"
            )
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)
        self.lib.sp_p2p_wait_op(self._handle, seq, stream_ptr)
        self.inflight_seq = None

    def abort_if_inflight(self) -> None:
        self.skip_shared_experts_once = False
        self.ready_shared_reduced = None
        self.ready_shared_pair = None
        self.pending_mhc_add_pair = None
        self.ready_routed_sys_add = None
        self.ready_fp8_dbo_gather = None
        if self.stashed_shared_dbo is not None:
            hd = self.stashed_shared_dbo
            self.stashed_shared_dbo = None
            if self.inflight_seq == hd.seq:
                self.wait_op(hd.seq)
        elif self.stashed_shared_rs is not None:
            h = self.stashed_shared_rs
            self.stashed_shared_rs = None
            if self.inflight_seq == h.seq:
                self.wait_op(h.seq)
        elif self.inflight_seq is not None:
            self.wait_op(self.inflight_seq)

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None:
            self._handle = None
            self.lib.sp_p2p_destroy(h)
