# SPDX-License-Identifier: Apache-2.0
"""RoCEnante adapter for flashinfer.experimental.b12x.comm.roce on multi-node DGX Spark TP.

Enabled with ``VLLM_ENABLE_ROCE_ALLREDUCE=1`` for multi-node tensor-parallel groups.
Uses the bundled FlashInfer b12x one-shot RDMA AllReduce / AllGather runtime, which runs
directly over ConnectX-7 RoCEv2 into unified pinned memory (13.4 us at 11 KB vs 47.0 us
NCCL on 4x DGX Spark, 100% bit-exact).
"""
from __future__ import annotations

import os
import re
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger

logger = init_logger(__name__)

REQUIRED_B12X_ROCE_API_VERSION = 1


def _parse_byte_size(raw: str | None, default: int) -> int:
    if not raw:
        return default
    s = raw.strip().upper()
    m = re.fullmatch(r"(\d+)\s*(B|KB|K|MB|M|GB|G)?", s)
    if not m:
        raise ValueError(f"invalid byte size: {raw!r}")
    val = int(m.group(1))
    unit = m.group(2) or "B"
    mult = {"B": 1, "K": 1024, "KB": 1024, "M": 1024**2, "MB": 1024**2, "G": 1024**3, "GB": 1024**3}[unit]
    return val * mult


def _import_roce():
    try:
        from flashinfer.experimental.b12x.comm import roce
        from flashinfer.experimental.b12x.comm.roce import _allgather_cute
        from flashinfer.experimental.b12x.comm.roce._oneshot_cute import get_launcher
        from flashinfer.experimental.b12x.comm.roce._preparation import _PreparedRoce
        return roce, _allgather_cute, get_launcher, _PreparedRoce
    except ImportError:
        from b12x.comm import roce
        from b12x.comm.roce import _allgather_cute
        from b12x.comm.roce._oneshot_cute import get_launcher
        from b12x.comm.roce._preparation import _PreparedRoce
        return roce, _allgather_cute, get_launcher, _PreparedRoce


class B12xRoceAllReduce:
    """Route eligible tensor-parallel all-reduces and all-gathers to RoCEnante."""

    backend_name = "B12X_ROCENANTE"

    def __init__(
        self,
        group: ProcessGroup,
        device_group: ProcessGroup | None,
        device: torch.device,
    ) -> None:
        self.disabled = True
        self.group = group
        self.device_group = device_group
        self.device = device
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self._runtime = None
        self._prepared = None
        self._announced = False
        self._announced_gather = False

        if device_group is None:
            logger.warning("RoCEnante requires a CUDA process group.")
            return
        if all(in_the_same_node_as(group, source_rank=0)):
            logger.info("RoCEnante skipped: group is single-node.")
            return

        reason, limits = self._local_capability()
        verdict = self._exchange_vote(reason, limits)
        if verdict is not None:
            logger.warning("RoCEnante disabled on every rank: %s", verdict)
            return
        assert limits is not None
        max_size, max_gather = limits
        self._max_size = max_size
        self._max_gather = max_gather

        roce, _allgather_cute, get_launcher, _PreparedRoce = _import_roce()
        try:
            self._runtime = roce.AllReduce.from_exchange_group(
                exchange_group=group,
                device=device,
                max_size=max_size,
                max_gather_bytes=max_gather,
            )
            dtypes = (torch.bfloat16, torch.float16, torch.float32)
            self._runtime._prepare_resources(dtypes, padded_gather=False)
            self._prepared = _PreparedRoce(
                runtime=self._runtime,
                reduce_launchers={
                    dt: get_launcher(*self._runtime._launcher_key(dt))
                    for dt in dtypes
                },
                gather_launcher=_allgather_cute.get_launcher(
                    *self._runtime._gather_launcher_key()
                ),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("RoCEnante initialization failed: %s", exc)
            self.close()
            return

        self.disabled = False
        if self.rank == 0:
            logger.info(
                "Using RoCEnante (b12x one-shot RoCE collectives): world=%d, hcas=%s, "
                "rails=%d, all-reduce max=%d bytes, all-gather shard max=%d bytes.",
                self.world_size,
                ",".join(self._runtime.hca_names),
                self._runtime.rail_count,
                max_size,
                max_gather,
            )

    def _local_capability(self) -> tuple[str | None, tuple[int, int] | None]:
        try:
            roce, _, _, _ = _import_roce()
        except ImportError as exc:
            return f"b12x.comm.roce is not importable: {exc}", None
        api = getattr(roce, "API_VERSION", None)
        if api != REQUIRED_B12X_ROCE_API_VERSION:
            return f"b12x.comm.roce API version {api}, adapter needs {REQUIRED_B12X_ROCE_API_VERSION}", None
        if not roce.is_supported(self.device):
            return "needs an integrated GPU with an active RDMA device", None
        try:
            max_ar = _parse_byte_size(os.environ.get("VLLM_ROCE_ALLREDUCE_MAX_SIZE"), 2 * 1024 * 1024)
            max_ag = _parse_byte_size(os.environ.get("VLLM_ROCE_ALLGATHER_MAX_SIZE"), 1024 * 1024)
        except Exception as exc:  # noqa: BLE001
            return f"invalid RoCEnante size limit: {exc}", None
        return None, (max_ar, max_ag)

    def _exchange_vote(
        self, reason: str | None, limits: tuple[int, int] | None
    ) -> str | None:
        votes: list[tuple[str | None, tuple[int, int] | None]] = [(None, None)] * self.world_size
        dist.all_gather_object(votes, (reason, limits), group=self.group)
        failures = [f"rank {i}: {r}" for i, (r, _) in enumerate(votes) if r]
        if failures:
            return "; ".join(failures)
        ref = votes[0][1]
        differing = [f"rank {i}: {lim}" for i, (_, lim) in enumerate(votes) if lim != ref]
        if differing:
            return f"size limits differ across ranks (rank 0: {ref}; " + "; ".join(differing) + ")"
        return None

    def check_health(self) -> None:
        if not self.disabled and self._runtime is not None:
            self._runtime.check_health()

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and self._runtime is not None
            and self._prepared is not None
            and inp.dtype in self._prepared.reduce_launchers
            and self._runtime.should_allreduce(inp)
        )

    def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        if not self.should_custom_ar(inp):
            return None
        if not self._announced:
            self._announced = True
            log = logger.info if self.rank == 0 else logger.debug
            log(
                "RoCEnante all-reduce is live: first routed all-reduce is %d bytes (%s); max=%d bytes.",
                inp.numel() * inp.element_size(),
                str(inp.dtype).replace("torch.", ""),
                self._max_size,
            )
        stream = torch.cuda.current_stream(self.device)
        return self._runtime._run_prepared_all_reduce(
            inp, prepared=self._prepared, stream=stream
        )

    def should_all_gather(self, inp: torch.Tensor, dim: int) -> bool:
        return (
            not self.disabled
            and self._runtime is not None
            and self._prepared is not None
            and self._max_gather > 0
            and self._runtime.should_all_gather(inp, dim)
        )

    def all_gather(self, inp: torch.Tensor, dim: int) -> torch.Tensor:
        if not self._announced_gather:
            self._announced_gather = True
            log = logger.info if self.rank == 0 else logger.debug
            log(
                "RoCEnante all-gather is live: first routed shard is %s %s along dim %d (max=%d bytes).",
                tuple(inp.shape),
                str(inp.dtype).replace("torch.", ""),
                dim,
                self._max_gather,
            )
        stream = torch.cuda.current_stream(self.device)
        return self._runtime._run_prepared_all_gather(
            inp, prepared=self._prepared, dim=dim, stream=stream
        )

    def supports_fused_add_rms_norm(self) -> bool:
        return False

    @contextmanager
    def capture(self, stream: torch.cuda.Stream | None = None):
        if self.disabled or self._runtime is None:
            yield
            return
        with self._runtime.capture(stream=stream):
            yield

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        self._prepared = None
        self.disabled = True
