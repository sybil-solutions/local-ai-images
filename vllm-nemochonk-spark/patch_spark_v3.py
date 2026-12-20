#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""DGX Spark v3 speed-climb patches layered cleanly on top of nemochonk-gb10:moet-sm121:

1. `cuda_communicator.py` + `parallel_state.py`:
   - Wire `B12xRoceAllReduce` (RoCEnante one-shot dual-rail RDMA AllReduce + AllGather)
     gated by `VLLM_ENABLE_ROCE_ALLREDUCE=1` (100% bit-exact lossless).
2. `mxfp4_routed_experts.py` + `online/lm_head.py`:
   - Add `all_fp8` and `all_nvfp4` modes to `VLLM_MISTRAL_TRUNK_ONLINE_QUANT`
     (quantizes all 7 trunk leaves + `eagle_linear` + target `ParallelLMHead`).
   - Allow `_quantize_copy` to reuse an already-online-quantized `ParallelLMHead`
     without duplicating weights or raising ValueError.
3. `models/mistral/mistral_large5/nvidia/moe.py`:
   - Add CUDA-graph-safe Hot-Set Mass-Weighted OEA-Cap + decode top-k reduction +
     MTP draft OEA-Cap, all disabled by default (100% lossless when unset):
     * `VLLM_NEMOCHONK_OEA_CAP` (int, or 36-int CSV, or schedule `m1:u1,m2:u2,...`)
     * `VLLM_NEMOCHONK_OEA_MODE` (`drop` | `reroute`, default `reroute`)
     * `VLLM_NEMOCHONK_OEA_CONVEX` (float depth curvature, default `0.0`, e.g. `0.25`)
     * `VLLM_NEMOCHONK_OEA_PIN_TOP1` (int 0/1/2, default `1` = prioritize each token's top-N in hot set)
     * `VLLM_NEMOCHONK_TOPK` (int 0 or 1..10, decode-only active experts/tok)
     * `VLLM_NEMOCHONK_DRAFT_OEA_CAP` (int 0 or 1..512, caps MTP draft layer MoE union)
     * `VLLM_NEMOCHONK_OEA_MAX_M` (int, default `384`; M > max_m prefill stays 100% exact)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER_ROCE = "[spark-v3] b12x rocenante"
MARKER_ALLQ = "[spark-v3] all_nvfp4 and lm_head"
MARKER_OEA = "[spark-v3] cuda-graph-safe oea-cap"


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 anchor match, found {n}")
    return src.replace(old, new, 1)


def patch_cuda_communicator(src: str) -> str:
    if MARKER_ROCE in src:
        return src

    old_init = (
        "        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None\n"
        "        self.aiter_ar_comm: AiterCustomAllreduce | None = None\n"
    )
    new_init = (
        "        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None\n"
        "        self.aiter_ar_comm: AiterCustomAllreduce | None = None\n"
        f"        self.b12x_ar_comm = None  # {MARKER_ROCE}\n"
        "        import os as _os_roce\n"
        "        if (\n"
        "            unique_name.split(':')[0] == 'tp'\n"
        "            and self.world_size > 1\n"
        "            and _os_roce.environ.get('VLLM_ENABLE_ROCE_ALLREDUCE', '0') == '1'\n"
        "        ):\n"
        "            from .b12x_roce_all_reduce import B12xRoceAllReduce\n"
        "            self.b12x_ar_comm = B12xRoceAllReduce(\n"
        "                group=self.cpu_group,\n"
        "                device_group=self.device_group,\n"
        "                device=self.device,\n"
        "            )\n"
    )
    src = _replace_once(src, old_init, new_init, "cuda_communicator.py:init")

    old_log = (
        '        all_potential_ar_backends = [\n'
        '            "FLASHINFER_PCIE_IPC",\n'
    )
    new_log = (
        f'        all_potential_ar_backends = [  # {MARKER_ROCE}\n'
        '            "B12X_ROCENANTE",\n'
        '            "FLASHINFER_PCIE_IPC",\n'
    )
    src = _replace_once(src, old_log, new_log, "cuda_communicator.py:log_list")

    old_log_en = (
        "        enabled_ar_backends: list[str] = []\n"
        "        if (\n"
        "            self.fi_pcie_ipc_ar_comm is not None\n"
    )
    new_log_en = (
        "        enabled_ar_backends: list[str] = []\n"
        f"        if self.b12x_ar_comm is not None and not self.b12x_ar_comm.disabled:  # {MARKER_ROCE}\n"
        "            enabled_ar_backends.append(self.b12x_ar_comm.backend_name)\n"
        "        if (\n"
        "            self.fi_pcie_ipc_ar_comm is not None\n"
    )
    src = _replace_once(src, old_log_en, new_log_en, "cuda_communicator.py:log_enabled")

    old_ar = (
        "    def all_reduce(self, input_):\n"
        "        fi_ar_comm = self.fi_ar_comm\n"
    )
    new_ar = (
        "    def all_reduce(self, input_):\n"
        f"        b12x_ar_comm = getattr(self, 'b12x_ar_comm', None)  # {MARKER_ROCE}\n"
        "        if (\n"
        "            b12x_ar_comm is not None\n"
        "            and not b12x_ar_comm.disabled\n"
        "            and b12x_ar_comm.should_custom_ar(input_)\n"
        "        ):\n"
        "            out = b12x_ar_comm.custom_all_reduce(input_)\n"
        "            assert out is not None\n"
        "            return out\n"
        "        fi_ar_comm = self.fi_ar_comm\n"
    )
    src = _replace_once(src, old_ar, new_ar, "cuda_communicator.py:all_reduce")

    old_ag = (
        "        if dim < 0:\n"
        "            dim += input_.dim()\n"
        "        if dim == 0 and should_nccl_symm_mem_ag_rs():\n"
    )
    new_ag = (
        "        if dim < 0:\n"
        "            dim += input_.dim()\n"
        f"        b12x_ar_comm = getattr(self, 'b12x_ar_comm', None)  # {MARKER_ROCE}\n"
        "        if (\n"
        "            b12x_ar_comm is not None\n"
        "            and not b12x_ar_comm.disabled\n"
        "            and b12x_ar_comm.should_all_gather(input_, dim)\n"
        "        ):\n"
        "            return b12x_ar_comm.all_gather(input_, dim)\n"
        "        if dim == 0 and should_nccl_symm_mem_ag_rs():\n"
    )
    return _replace_once(src, old_ag, new_ag, "cuda_communicator.py:all_gather")


def patch_parallel_state(src: str) -> str:
    if MARKER_ROCE in src:
        return src

    old_ctx = (
        "        maybe_ca_context = nullcontext()\n"
        "        maybe_fi_pcie_ipc_context: AbstractContextManager[Any] = nullcontext()\n"
        "        maybe_aiter_ar_context = nullcontext()\n"
    )
    new_ctx = (
        "        maybe_ca_context = nullcontext()\n"
        f"        maybe_b12x_context = nullcontext()  # {MARKER_ROCE}\n"
        "        maybe_fi_pcie_ipc_context: AbstractContextManager[Any] = nullcontext()\n"
        "        maybe_aiter_ar_context = nullcontext()\n"
    )
    src = _replace_once(src, old_ctx, new_ctx, "parallel_state.py:ctx_init")

    old_hook = (
        "            if isinstance(self.device_communicator, CudaCommunicator):\n"
        "                fi_pcie_ipc_ar_comm = self.device_communicator.fi_pcie_ipc_ar_comm\n"
        "                if fi_pcie_ipc_ar_comm is not None:\n"
        "                    maybe_fi_pcie_ipc_context = fi_pcie_ipc_ar_comm.capture()\n"
    )
    new_hook = (
        "            if isinstance(self.device_communicator, CudaCommunicator):\n"
        f"                b12x_ar_comm = getattr(self.device_communicator, 'b12x_ar_comm', None)  # {MARKER_ROCE}\n"
        "                if b12x_ar_comm is not None and not b12x_ar_comm.disabled:\n"
        "                    maybe_b12x_context = b12x_ar_comm.capture(stream=stream)\n"
        "                fi_pcie_ipc_ar_comm = self.device_communicator.fi_pcie_ipc_ar_comm\n"
        "                if fi_pcie_ipc_ar_comm is not None:\n"
        "                    maybe_fi_pcie_ipc_context = fi_pcie_ipc_ar_comm.capture()\n"
    )
    src = _replace_once(src, old_hook, new_hook, "parallel_state.py:ctx_hook")

    old_with = (
        "        with (\n"
        "            torch.cuda.stream(stream),\n"
        "            maybe_ca_context,\n"
        "            maybe_fi_pcie_ipc_context,\n"
        "            maybe_aiter_ar_context,\n"
        "        ):\n"
    )
    new_with = (
        "        with (\n"
        "            torch.cuda.stream(stream),\n"
        "            maybe_ca_context,\n"
        f"            maybe_b12x_context,  # {MARKER_ROCE}\n"
        "            maybe_fi_pcie_ipc_context,\n"
        "            maybe_aiter_ar_context,\n"
        "        ):\n"
    )
    return _replace_once(src, old_with, new_with, "parallel_state.py:ctx_with")


def patch_online_lm_head(src: str) -> str:
    if MARKER_ALLQ in src:
        return src
    old = (
        "def _quantize_copy(lm_head: ParallelLMHead, quantization: str) -> ParallelLMHead:\n"
        "    if (\n"
        "        not isinstance(\n"
        "            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)\n"
        "        )\n"
    )
    new = (
        "def _quantize_copy(lm_head: ParallelLMHead, quantization: str) -> ParallelLMHead:\n"
        f"    if isinstance(lm_head.quant_method, OnlineLinearBase):  # {MARKER_ALLQ}\n"
        "        return lm_head\n"
        "    if (\n"
        "        not isinstance(\n"
        "            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)\n"
        "        )\n"
    )
    return _replace_once(src, old, new, "online/lm_head.py:_quantize_copy")


def patch_mxfp4_all_quant(src: str) -> str:
    if MARKER_ALLQ in src:
        return src
    old = (
        'def _spark_trunk_online_quant_method(layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:\n'
        '    import os\n'
        '    mode = os.environ.get("VLLM_MISTRAL_TRUNK_ONLINE_QUANT", "off").strip().lower()\n'
        '    if mode in ("", "0", "off", "none", "false"):\n'
        '        return None\n'
        '    if not isinstance(layer, LinearBase) or isinstance(layer, ParallelLMHead):\n'
        '        return None\n'
        '    if ".layers." not in prefix or "vision" in prefix or "indexer" in prefix:\n'
        '        return None\n'
        '    leaf = prefix.rsplit(".", 1)[-1]\n'
        '    if mode in ("gdp_fp8", "gdp_nvfp4"):\n'
        '        if leaf != "wqkv_gate":\n'
        '            return None\n'
        '    elif mode in ("trunk_fp8", "trunk_nvfp4"):\n'
        '        if leaf not in _TRUNK_QUANT_LEAVES:\n'
        '            return None\n'
        '    else:\n'
        '        return None\n'
        '    if mode.endswith("_nvfp4"):\n'
        '        from vllm.model_executor.layers.quantization.online.nvfp4 import Nvfp4WeightOnlyOnlineLinearMethod\n'
        '        return Nvfp4WeightOnlyOnlineLinearMethod()\n'
        '    if mode.endswith("_fp8"):\n'
        '        from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod\n'
        '        return Fp8PtpcOnlineLinearMethod()\n'
        '    return None\n'
    )
    new = (
        f'def _spark_trunk_online_quant_method(layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:  # {MARKER_ALLQ}\n'
        '    import os\n'
        '    mode = os.environ.get("VLLM_MISTRAL_TRUNK_ONLINE_QUANT", "off").strip().lower()\n'
        '    if mode in ("", "0", "off", "none", "false"):\n'
        '        return None\n'
        '    if "vision" in prefix or "indexer" in prefix:\n'
        '        return None\n'
        '    if isinstance(layer, ParallelLMHead):\n'
        '        if mode in ("all_fp8", "all_nvfp4"):\n'
        '            from vllm.model_executor.layers.quantization.online.lm_head import lm_head_quant_method\n'
        '            return lm_head_quant_method("nvfp4" if mode.endswith("_nvfp4") else "fp8")\n'
        '        return None\n'
        '    if not isinstance(layer, LinearBase):\n'
        '        return None\n'
        '    leaf = prefix.rsplit(".", 1)[-1]\n'
        '    if mode in ("gdp_fp8", "gdp_nvfp4"):\n'
        '        if ".layers." not in prefix or leaf != "wqkv_gate":\n'
        '            return None\n'
        '    elif mode in ("trunk_fp8", "trunk_nvfp4"):\n'
        '        if ".layers." not in prefix or leaf not in _TRUNK_QUANT_LEAVES:\n'
        '            return None\n'
        '    elif mode in ("all_fp8", "all_nvfp4"):\n'
        '        if leaf == "eagle_linear":\n'
        '            pass\n'
        '        elif ".layers." not in prefix or leaf not in _TRUNK_QUANT_LEAVES:\n'
        '            return None\n'
        '    else:\n'
        '        return None\n'
        '    if mode.endswith("_nvfp4"):\n'
        '        from vllm.model_executor.layers.quantization.online.nvfp4 import Nvfp4WeightOnlyOnlineLinearMethod\n'
        '        return Nvfp4WeightOnlyOnlineLinearMethod()\n'
        '    if mode.endswith("_fp8"):\n'
        '        from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod\n'
        '        return Fp8PtpcOnlineLinearMethod()\n'
        '    return None\n'
    )
    return _replace_once(src, old, new, "mxfp4_routed_experts.py:all_quant")


OEA_HELPERS = f'''
# {MARKER_OEA}
import re as _oea_re

def _oea_parse_layer_cfg(prefix: str, num_hidden_layers: int) -> dict:
    import os
    m = _oea_re.search(r"\\.layers\\.(\\d+)\\.", prefix)
    layer_idx = int(m.group(1)) if m else -1
    is_draft = (layer_idx >= num_hidden_layers) if (layer_idx >= 0 and num_hidden_layers > 0) else ("mtp" in prefix.lower())
    max_m = int(os.environ.get("VLLM_NEMOCHONK_OEA_MAX_M", "384"))
    mode = os.environ.get("VLLM_NEMOCHONK_OEA_MODE", "reroute").strip().lower()
    pin_top1 = int(os.environ.get("VLLM_NEMOCHONK_OEA_PIN_TOP1", "1"))
    decode_topk = int(os.environ.get("VLLM_NEMOCHONK_TOPK", "0"))
    convex = float(os.environ.get("VLLM_NEMOCHONK_OEA_CONVEX", "0.0"))
    draft_cap = int(os.environ.get("VLLM_NEMOCHONK_DRAFT_OEA_CAP", "0"))

    # Normalized depth in [0, 1] across target layers for convex OEA-Cap scaling:
    # scale(d) = 1 + convex * ((2d - 1)^2 - 1/3) -> wider at early/late layers, tighter in middle.
    if not is_draft and layer_idx >= 0 and num_hidden_layers > 1 and convex != 0.0:
        d = max(0.0, min(1.0, layer_idx / float(num_hidden_layers - 1)))
        depth_scale = 1.0 + convex * ((2.0 * d - 1.0) ** 2 - (1.0 / 3.0))
    else:
        depth_scale = 1.0

    raw_cap = os.environ.get("VLLM_NEMOCHONK_OEA_CAP", "").strip()
    schedule: list[tuple[int, int]] = []
    uniform_cap = 0
    if is_draft:
        uniform_cap = draft_cap
    elif raw_cap and raw_cap not in ("0", "off", "none", "false"):
        if ":" in raw_cap:
            for item in raw_cap.split(","):
                item = item.strip()
                if not item:
                    continue
                ms, us = item.split(":", 1)
                schedule.append((int(ms), int(us)))
            schedule.sort(key=lambda kv: kv[0])
        elif "," in raw_cap:
            vals = [int(x.strip()) for x in raw_cap.split(",") if x.strip()]
            if vals:
                idx = max(0, min(len(vals) - 1, layer_idx)) if layer_idx >= 0 else 0
                uniform_cap = vals[idx]
        else:
            uniform_cap = int(raw_cap)

    return {{
        "layer_idx": layer_idx,
        "is_draft": is_draft,
        "max_m": max_m,
        "mode": mode,
        "pin_top1": pin_top1,
        "decode_topk": decode_topk,
        "depth_scale": depth_scale,
        "uniform_cap": uniform_cap,
        "schedule": tuple(schedule),
        "enabled": (uniform_cap > 0) or bool(schedule) or (not is_draft and decode_topk > 0),
    }}


def _oea_resolve_cap(cfg: dict, num_tokens: int, num_experts: int) -> int:
    base_u = cfg["uniform_cap"]
    sched = cfg["schedule"]
    if sched:
        base_u = 0
        for m_lim, u_val in sched:
            if num_tokens <= m_lim:
                base_u = u_val
                break
        else:
            base_u = sched[-1][1]
    if base_u <= 0:
        return 0
    u = int(round(base_u * cfg["depth_scale"]))
    return max(1, min(num_experts, u))


def _oea_apply_routing(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    topk: int,
    routed_scale: float,
    router_biases: torch.Tensor | None,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None,
    oea_cfg: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, E = gating_output.shape
    if M == 0 or M > oea_cfg["max_m"]:
        return topk_weights, topk_ids

    k_eff = topk
    if not oea_cfg["is_draft"] and 0 < oea_cfg["decode_topk"] < topk:
        k_eff = oea_cfg["decode_topk"]

    u = _oea_resolve_cap(oea_cfg, M, E)

    # Case 1: pure decode top-k reduction without batch hot-set cap
    if u <= 0 or u >= E:
        if k_eff >= topk:
            return topk_weights, topk_ids
        keep_mask = torch.arange(topk, device=topk_ids.device).unsqueeze(0) < k_eff
        valid = (topk_ids >= 0) & keep_mask
        out_ids = torch.where(valid, topk_ids, torch.full_like(topk_ids, -1))
        raw_w = torch.where(valid, topk_weights, torch.zeros_like(topk_weights))
        denom = raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        out_w = torch.where(valid, raw_w / denom * routed_scale, torch.zeros_like(raw_w))
        return out_w, out_ids

    # Case 2: Hot-Set Mass-Weighted OEA-Cap (100% GPU, fixed static shapes, CUDA-graph safe)
    safe_ids = topk_ids.clamp(min=0).long()
    safe_w = torch.where(topk_ids >= 0, topk_weights, torch.zeros_like(topk_weights))
    mass = torch.zeros(E, device=topk_weights.device, dtype=torch.float32)
    mass.scatter_add_(0, safe_ids.reshape(-1), safe_w.reshape(-1))

    pin_n = min(oea_cfg["pin_top1"], topk)
    if pin_n > 0:
        p_ids = topk_ids[:, :pin_n]
        p_bonus = torch.where(
            p_ids >= 0,
            torch.full_like(p_ids, 1000.0, dtype=torch.float32),
            torch.zeros_like(p_ids, dtype=torch.float32),
        )
        mass.scatter_add_(0, p_ids.clamp(min=0).long().reshape(-1), p_bonus.reshape(-1))

    hot_ids = torch.topk(mass, k=u, dim=0).indices
    is_hot = torch.zeros(E, device=topk_weights.device, dtype=torch.bool)
    is_hot.scatter_(0, hot_ids, True)

    if oea_cfg["mode"] == "drop":
        keep = (topk_ids >= 0) & is_hot[safe_ids]
        if k_eff < topk:
            keep = keep & (torch.arange(topk, device=topk_ids.device).unsqueeze(0) < k_eff)
        row_any = keep.any(dim=-1, keepdim=True)
        valid_row = topk_ids[:, :1] >= 0
        first_col = torch.arange(topk, device=topk_ids.device).unsqueeze(0) == 0
        keep = keep | (first_col & valid_row & ~row_any)
        out_ids = torch.where(keep, topk_ids, torch.full_like(topk_ids, -1))
        raw_w = torch.where(keep, topk_weights, torch.zeros_like(topk_weights))
        denom = raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        out_w = torch.where(keep, raw_w / denom * routed_scale, torch.zeros_like(raw_w))
        return out_w, out_ids

    # Default "reroute": pick each token's best k_eff experts strictly inside the U-expert hot set H.
    logits_f = gating_output.float()
    scores = torch.sigmoid(logits_f)
    if router_biases is not None:
        bias_f = router_biases.float()
        keys = logits_f + bias_f if bias_space == "logit" else scores + bias_f
    else:
        keys = scores
    keys_hot = keys.masked_fill(~is_hot.unsqueeze(0), -1e9)
    sel_k = min(k_eff, u)
    new_ids = torch.topk(keys_hot, k=sel_k, dim=-1).indices.to(torch.int32)
    new_w = scores.gather(1, new_ids.long())
    new_w = new_w / new_w.sum(dim=-1, keepdim=True).clamp(min=1e-6) * routed_scale
    if sel_k < topk:
        pad_n = topk - sel_k
        new_ids = torch.cat(
            [new_ids, torch.full((M, pad_n), -1, dtype=torch.int32, device=new_ids.device)],
            dim=-1,
        )
        new_w = torch.cat(
            [new_w, torch.zeros((M, pad_n), dtype=torch.float32, device=new_w.device)],
            dim=-1,
        )
    if is_padding is not None:
        new_ids = new_ids.masked_fill(is_padding[:, None], -1)
        new_w = new_w.masked_fill(is_padding[:, None], 0.0)
    return new_w, new_ids
'''


def patch_moe_oea(src: str) -> str:
    if MARKER_OEA in src:
        return src

    old_sig = (
        "def sigmoid_bias_routing(\n"
        "    hidden_states: torch.Tensor,\n"
        "    gating_output: torch.Tensor,\n"
        "    topk: int,\n"
        "    renormalize: bool,\n"
        "    *,\n"
        "    router_biases: torch.Tensor | None,\n"
        "    routed_scale: float,\n"
        "    bias_space: RouterBiasSpace,\n"
        "    is_padding: torch.Tensor | None = None,\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:\n"
        '    """Custom routing function for `FusedMoEFactory` matching ML5 training."""\n'
        "    del hidden_states\n"
        '    assert renormalize, "ML5 sigmoid routing always renormalizes top-k weights"\n'
        "    if is_padding is None:\n"
        "        is_padding = get_moe_padding_mask(gating_output.shape[0])\n"
        "    if router_biases is not None and gating_output.is_cuda:\n"
        "        return sigmoid_bias_topk(\n"
        "            gating_output,\n"
        "            router_biases,\n"
        "            topk,\n"
        "            routed_scale,\n"
        "            bias_space,\n"
        "            is_padding=is_padding,\n"
        "        )\n"
    )
    new_sig = (
        OEA_HELPERS
        + "\n\ndef sigmoid_bias_routing(\n"
        "    hidden_states: torch.Tensor,\n"
        "    gating_output: torch.Tensor,\n"
        "    topk: int,\n"
        "    renormalize: bool,\n"
        "    *,\n"
        "    router_biases: torch.Tensor | None,\n"
        "    routed_scale: float,\n"
        "    bias_space: RouterBiasSpace,\n"
        "    is_padding: torch.Tensor | None = None,\n"
        "    oea_cfg: dict | None = None,\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:\n"
        '    """Custom routing function for `FusedMoEFactory` matching ML5 training."""\n'
        "    del hidden_states\n"
        '    assert renormalize, "ML5 sigmoid routing always renormalizes top-k weights"\n'
        "    if is_padding is None:\n"
        "        is_padding = get_moe_padding_mask(gating_output.shape[0])\n"
        "    if router_biases is not None and gating_output.is_cuda:\n"
        "        topk_weights, topk_ids = sigmoid_bias_topk(\n"
        "            gating_output,\n"
        "            router_biases,\n"
        "            topk,\n"
        "            routed_scale,\n"
        "            bias_space,\n"
        "            is_padding=is_padding,\n"
        "        )\n"
        "        if oea_cfg is not None and oea_cfg['enabled']:\n"
        "            return _oea_apply_routing(\n"
        "                gating_output, topk_weights, topk_ids, topk,\n"
        "                routed_scale, router_biases, bias_space, is_padding, oea_cfg,\n"
        "            )\n"
        "        return topk_weights, topk_ids\n"
    )
    src = _replace_once(src, old_sig, new_sig, "moe.py:sigmoid_bias_routing")

    old_bind = (
        '        if scoring_func == "sigmoid":\n'
        "            score_bias = None\n"
        "            routing_function = partial(\n"
        "                sigmoid_bias_routing,\n"
        "                router_biases=self.router_biases,\n"
        "                routed_scale=routed_scale,\n"
        "                bias_space=bias_space,\n"
        "            )\n"
    )
    new_bind = (
        '        if scoring_func == "sigmoid":\n'
        "            score_bias = None\n"
        f"            _oea_cfg = _oea_parse_layer_cfg(prefix, getattr(config, 'num_hidden_layers', 52))  # {MARKER_OEA}\n"
        "            routing_function = partial(\n"
        "                sigmoid_bias_routing,\n"
        "                router_biases=self.router_biases,\n"
        "                routed_scale=routed_scale,\n"
        "                bias_space=bias_space,\n"
        "                oea_cfg=_oea_cfg,\n"
        "            )\n"
    )
    return _replace_once(src, old_bind, new_bind, "moe.py:bind_oea_cfg")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="Installed vllm package directory")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    targets = [
        (args.root / "distributed/device_communicators/cuda_communicator.py", patch_cuda_communicator),
        (args.root / "distributed/parallel_state.py", patch_parallel_state),
        (args.root / "model_executor/layers/quantization/online/lm_head.py", patch_online_lm_head),
        (args.root / "models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py", patch_mxfp4_all_quant),
        (args.root / "models/mistral/mistral_large5/nvidia/moe.py", patch_moe_oea),
    ]
    for path, fn in targets:
        src = path.read_text(encoding="utf-8")
        out = fn(src)
        compile(out, str(path), "exec")
        if not args.check:
            path.write_text(out, encoding="utf-8")
            print(f"patched: {path}")
        else:
            print(f"check OK: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
