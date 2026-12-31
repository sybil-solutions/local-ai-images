#!/usr/bin/env python3
"""Build-time self-check for spark-ds41f-spark (runs without a GPU)."""
import base64
import csv
import ctypes
import hashlib
import importlib.metadata as metadata
import importlib.util
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import nvidia.nccl
import torch
from packaging.utils import canonicalize_name


def main() -> None:
    wheel_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/tilelang-wheels")

    # 1. Verify patched NCCL 2.32.3
    nccl = str(Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")
    code = 23203
    compiled = torch.cuda.nccl.version()
    assert tuple(compiled[:3]) == (2, 32, 3), compiled
    version = ctypes.c_int()
    assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(version)) == 0
    assert version.value == code, version.value
    built = Path("/opt/spark-ds41f/nccl/libnccl.so.2.sha256").read_text().strip()
    assert hashlib.sha256(Path(nccl).read_bytes()).hexdigest() == built, "NCCL digest mismatch"

    # 2. Verify precompiled vLLM native extensions
    for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
        path = Path(f"/opt/spark-ds41f/candidate/vllm/vllm/{name}.abi3.so")
        assert path.read_bytes()[:4] == b"\x7fELF", f"missing ELF: {path}"

    # 3. Verify spark_ds41 + io_uring native prebuilds + tuned c86 modules
    assert metadata.version("spark-ds41") == "0.1.0"
    from spark_ds41.direct_io import _native as direct_native
    from spark_ds41.engram_rows import _native as engram_native
    from spark_ds41.expert_slots import _native as expert_slots_native

    for label, mod in (
        ("direct_io", direct_native),
        ("engram_rows", engram_native),
        ("expert_slots", expert_slots_native),
    ):
        builder = getattr(mod, "prebuild", mod._build)
        native_path = builder()
        linked = subprocess.check_output(["ldd", str(native_path)], text=True)
        assert "liburing.so" in linked, f"{label} built without liburing"

    from spark_ds41.model import dspark
    from spark_ds41.sampling import tilelang_hybrid_copy
    from spark_ds41.scheduler.runaway_guard import RunawayGuard
    from spark_ds41.spec_decode import adaptive_verification
    from spark_ds41.tilelang import mhc

    assert hasattr(adaptive_verification, "_UNCLAMP_DEAD_ROWS_TAU")
    assert hasattr(adaptive_verification, "_MARGINAL_TAU")
    assert hasattr(mhc, "_ASYNC_SINKHORN_MAX_ROWS")
    assert hasattr(dspark.DeepSeekV41DSparkModel, "_install_tail_l2_prefetch")
    assert hasattr(tilelang_hybrid_copy, "build_dsml_rules_from_tokenizer")
    assert RunawayGuard is not None

    # 4. Verify TileLang wheel RECORD checksums
    expected_tl = "0.1.16+snapshot.b3c346747ec63de0886d906edb2b761e77de68b9"
    assert importlib.util.find_spec("tile_kernels") is None, "tile_kernels must be absent"
    assert metadata.version("tilelang") == expected_tl, metadata.version("tilelang")
    [tl_dist] = [
        d for d in metadata.distributions()
        if canonicalize_name(d.metadata["Name"] or "") == "tilelang"
    ]
    [wheel] = list(wheel_dir.glob("tilelang-*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        record = next(n for n in archive.namelist() if n.endswith(".dist-info/RECORD"))
        for path, digest, _ in csv.reader(io.TextIOWrapper(archive.open(record), "utf-8")):
            if not digest or ".dist-info/" in path or ".data/" in path:
                continue
            algo, wanted = digest.split("=", 1)
            actual = (
                base64.urlsafe_b64encode(hashlib.new(algo, Path(tl_dist.locate_file(path)).read_bytes()).digest())
                .rstrip(b"=")
                .decode()
            )
            assert actual == wanted, f"tilelang file mismatch: {path}"

    # 5. Verify sparknet 0.6.0 and AOT-compile its RoCE proxy
    assert metadata.version("dgx-spark-networking") == "0.6.0"
    from sparknet.oneshot._proxy import load as load_sparknet_proxy

    print("sparknet proxy ABI:", load_sparknet_proxy().roce_abi_version())
    print("ALL BUILD CHECKS PASSED")


if __name__ == "__main__":
    main()
