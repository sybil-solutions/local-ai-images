#!/usr/bin/env python3
"""Build helpers and offline verification for vllm-ernie55-spark (SM121 / ARM64)."""
import ctypes
import hashlib
import importlib.metadata as metadata
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path


def build_flashinfer():
    from flashinfer.jit.mla import gen_sparse_mla_sm120_module

    spec = gen_sparse_mla_sm120_module()
    spec.build(verbose=False)
    assert spec.jit_library_path.is_file(), f"missing {spec.jit_library_path}"
    assert spec.aot_path.parent.is_dir(), f"missing {spec.aot_path.parent}"
    shutil.copy2(spec.jit_library_path, spec.aot_path)
    print("Installed patched FlashInfer SM120 sparse MLA:", spec.aot_path)


def verify_runtime():
    assert metadata.version("nvidia-cutlass-dsl") == "4.7.1"
    assert metadata.version("tilelang") == os.environ["TILELANG_VERSION"]
    assert metadata.version("tile_kernels") == os.environ["TILE_KERNELS_VERSION"]
    assert metadata.version("dgx-spark-networking") == os.environ["SPARKNET_VERSION"]

    for tool in ("nvcc", "ptxas"):
        out = subprocess.check_output([f"/usr/local/cuda/bin/{tool}", "--version"], text=True)
        assert "release 13.5, V13.5.37" in out, out
    cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so.13")
    rt_ver = ctypes.c_int()
    assert cudart.cudaRuntimeGetVersion(ctypes.byref(rt_ver)) == 0 and rt_ver.value == 13050

    nccl = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
    ver = ctypes.c_int()
    assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(ver)) == 0
    assert ver.value == int(os.environ["NCCL_VERSION_CODE"]), ver.value
    built_sha = Path("/opt/spark-ernie55/nccl/libnccl.so.2.sha256").read_text().strip()
    assert hashlib.sha256(Path(nccl).read_bytes()).hexdigest() == built_sha

    for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
        assert Path(f"/opt/spark-ernie55/vllm/vllm/{name}.abi3.so").read_bytes()[:4] == b"\x7fELF"
    fi_so = Path("/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so")
    fi_sha = Path("/opt/spark-ernie55/flashinfer/sparse_mla_sm120.so.sha256").read_text().strip()
    assert hashlib.sha256(fi_so.read_bytes()).hexdigest() == fi_sha

    fr_so = "/opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/ernie55_fast_routing_sm120.so"
    assert Path(fr_so).read_bytes()[:4] == b"\x7fELF"
    ctypes.CDLL(fr_so)

    from vllm.model_executor.model_loader.direct_io import _native as direct_native

    native_path = getattr(direct_native, "prebuild", direct_native._build)()
    assert "liburing.so" in subprocess.check_output(["ldd", str(native_path)], text=True)

    from sparknet.oneshot._proxy import load as load_sparknet

    print("sparknet RoCE proxy ABI:", load_sparknet().roce_abi_version())

    assert importlib.util.find_spec("b12x") is None, "b12x must not be installed"
    import vllm.models.ernie5_5  # noqa: F401
    from vllm.models.ernie5_5.nvidia.model import Ernie5_5ForCausalLM  # noqa: F401

    print("vllm-ernie55-spark standalone build checks PASSED!")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"build_flashinfer": build_flashinfer, "verify": verify_runtime}[cmd]()
