#!/usr/bin/env python3
"""Anchored, idempotent super-image patcher layering SM120 PRs + balanced PrunedQuantizedLMHead
onto ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5 (preserving 100% of vLLM-Moet AOT extensions)."""
from __future__ import annotations

import argparse
from pathlib import Path

MARKER = "[sm120-super]"


def replace_once(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"PATCH FAIL [{label}]: expected 1 occurrence, found {n}")
    return src.replace(old, new, 1)


def patch_linear_init(src: str) -> str:
    if MARKER in src:
        return src
    old = (
        "_POSSIBLE_MXFP8_KERNELS: dict[PlatformEnum, list[type[Mxfp8LinearKernel]]] = {\n"
        "    PlatformEnum.CUDA: [\n"
        "        FlashInferCutedslMxfp8LinearKernel,\n"
        "        FlashInferCutlassMxfp8LinearKernel,\n"
        "        MarlinMxfp8LinearKernel,\n"
        "        B12xMxfp8LinearKernel,\n"
    )
    new = (
        f"_POSSIBLE_MXFP8_KERNELS: dict[PlatformEnum, list[type[Mxfp8LinearKernel]]] = {{  # {MARKER} PR#19\n"
        "    PlatformEnum.CUDA: [\n"
        "        B12xMxfp8LinearKernel,\n"
        "        FlashInferCutedslMxfp8LinearKernel,\n"
        "        FlashInferCutlassMxfp8LinearKernel,\n"
        "        MarlinMxfp8LinearKernel,\n"
    )
    return replace_once(src, old, new, "kernels/linear/__init__.py:b12x_priority")


def patch_speculative_config(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        '    "dspark_draft_topk",\n    "draft_lm_head_quantization",\n',
        f'    "dspark_draft_topk",\n    "draft_lm_head_quantization",\n    "draft_vocab_file",  # {MARKER} PR#33\n',
        "speculative.py:keys",
    )
    src = replace_once(
        src,
        '    use_local_argmax_reduction: bool = False\n',
        f'    draft_vocab_file: str | None = None  # {MARKER} PR#33\n'
        '    use_local_argmax_reduction: bool = False\n',
        "speculative.py:field",
    )
    src = replace_once(
        src,
        '            "draft_lm_head_quantization",\n'
        '            "use_local_argmax_reduction",\n',
        '            "draft_lm_head_quantization",\n'
        f'            "draft_vocab_file",  # {MARKER} PR#33\n'
        '            "use_local_argmax_reduction",\n',
        "speculative.py:compile_factors",
    )
    return src


def patch_eagle_config(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        '    supported_options = DraftModelSpeculatorConfig.supported_options | {\n'
        '        "draft_lm_head_quantization"\n'
        '    }\n',
        f'    supported_options = DraftModelSpeculatorConfig.supported_options | {{  # {MARKER}\n'
        '        "draft_lm_head_quantization",\n'
        '        "draft_vocab_file",\n'
        '    }\n',
        "eagle/config.py:supported_options",
    )
    return src


def patch_gemma4_config(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        '    supported_options = MTPSpeculatorConfig.supported_options - {\n'
        '        "draft_lm_head_quantization"\n'
        '    }\n',
        f'    supported_options = MTPSpeculatorConfig.supported_options - {{  # {MARKER}\n'
        '        "draft_lm_head_quantization",\n'
        '        "draft_vocab_file",\n'
        '    }\n',
        "gemma4/config.py:supported_options",
    )
    return src


PRUNED_LM_HEAD_CODE = '''
class PrunedLMHead(Module):  # [sm120-super] balanced TP + optional NVFP4/FP8 pruned drafter head
    """Subset of rows of `token_ids` from a vocab-parallel lm_head, optionally quantized
    (nvfp4/fp8) and balanced 50/50 across TP ranks when local argmax reduction is enabled.
    """

    is_pruned_lm_head: ClassVar[bool] = True

    def __init__(
        self,
        lm_head: ParallelLMHead,
        token_ids: torch.Tensor,
        quantization: Literal["fp8", "nvfp4"] | None = None,
        balanced_tp: bool = True,
    ) -> None:
        super().__init__()
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            tensor_model_parallel_all_reduce,
        )

        si = lm_head.shard_indices
        tp_size = lm_head.tp_size
        device = lm_head.weight.device
        dtype = lm_head.weight.dtype
        ids = token_ids.to(device=device, dtype=torch.long)

        self.tp_size = tp_size
        self.shard_indices = si
        self.num_shard_rows = lm_head.weight.shape[0]
        self.balanced_tp = bool(balanced_tp and tp_size > 1)

        if self.balanced_tp:
            tp_rank = get_tensor_model_parallel_rank()
            k = lm_head.weight.shape[1]
            # One-time startup gather of pruned rows to split 50/50 across ranks (eliminates Tekken BPE skew).
            full_rows = torch.zeros((ids.numel(), k), dtype=dtype, device=device)
            owned = (ids >= si.org_vocab_start_index) & (ids < si.org_vocab_end_index)
            if owned.any():
                full_rows[owned] = lm_head.weight.data[
                    ids[owned] - si.org_vocab_start_index
                ]
            full_rows = tensor_model_parallel_all_reduce(full_rows)
            my_global_ids = ids[tp_rank::tp_size].contiguous()
            my_weight = full_rows[tp_rank::tp_size].contiguous()
            del full_rows
            self.register_buffer("global_ids", my_global_ids, persistent=False)
            self.register_buffer("local_ids", torch.empty(0, dtype=torch.long, device=device), persistent=False)
        else:
            local_mask = (ids >= si.org_vocab_start_index) & (ids < si.org_vocab_end_index)
            my_global_ids = ids[local_mask].contiguous()
            my_local_ids = (my_global_ids - si.org_vocab_start_index).contiguous()
            my_weight = lm_head.weight.data[my_local_ids].contiguous()
            self.register_buffer("global_ids", my_global_ids, persistent=False)
            self.register_buffer("local_ids", my_local_ids, persistent=False)

        self.valid_rows = int(my_weight.shape[0])
        k = int(my_weight.shape[1])

        if quantization is not None:
            align = 128
            padded_n = max(align, ((self.valid_rows + align - 1) // align) * align)
            if padded_n > self.valid_rows:
                padded_w = torch.zeros((padded_n, k), dtype=dtype, device=device)
                if self.valid_rows > 0:
                    padded_w[: self.valid_rows].copy_(my_weight)
                my_weight = padded_w
            with set_default_torch_dtype(dtype):
                rows = ParallelLMHead(
                    padded_n,
                    k,
                    params_dtype=dtype,
                    org_num_embeddings=padded_n,
                    padding_size=align,
                    prefix=lm_head.prefix,
                    disable_tp=True,
                    quant_method=_LM_HEAD_METHODS[quantization](),
                )
            rows.weight = Parameter(my_weight, requires_grad=False)
            rows.quant_method.process_weights_after_loading(rows)
            for param in rows.parameters(recurse=False):
                if hasattr(param, "weight_loader"):
                    del param.weight_loader
            get_layerwise_info(rows).reset()
            self.rows: Module = rows
            self.quant_method = rows.quant_method
        else:
            rows = Module()
            rows.quant_method = UnquantizedEmbeddingMethod()
            rows.weight = Parameter(my_weight, requires_grad=False)
            self.rows = rows
            self.quant_method = rows.quant_method

    def scatter_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.balanced_tp:
            raise ValueError(
                "Balanced-TP PrunedLMHead requires use_local_argmax_reduction=True."
            )
        if logits.shape[-1] > self.valid_rows:
            logits = logits[..., : self.valid_rows]
        out = logits.new_full((*logits.shape[:-1], self.num_shard_rows), -torch.inf)
        return out.index_copy_(-1, self.local_ids, logits)


def _prune_copy(
    lm_head: ParallelLMHead,
    token_ids: torch.Tensor,
    quantization: Literal["fp8", "nvfp4"] | None = None,
    balanced_tp: bool = True,
) -> PrunedLMHead:
    if (
        not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        )
        or getattr(lm_head, "bias", None) is not None
    ):
        raise ValueError(
            "draft_vocab_file needs an unquantized source target lm_head without bias."
        )
    if token_ids.numel() == 0 or not 0 <= token_ids.min() <= token_ids.max() < (
        lm_head.org_vocab_size
    ):
        raise ValueError(
            f"draft_vocab_file needs token ids in [0, {lm_head.org_vocab_size})."
        )
    return PrunedLMHead(
        lm_head, token_ids, quantization=quantization, balanced_tp=balanced_tp
    )


def pruned_lm_head_copy(
    lm_head: ParallelLMHead,
    token_ids: torch.Tensor,
    quantization: Literal["fp8", "nvfp4"] | None = None,
    balanced_tp: bool = True,
) -> PrunedLMHead:
    head = _prune_copy(
        lm_head, token_ids, quantization=quantization, balanced_tp=balanced_tp
    )
    get_layerwise_info(head).reset()
    _SOURCES[head] = (
        lm_head,
        partial(
            _prune_copy,
            token_ids=token_ids,
            quantization=quantization,
            balanced_tp=balanced_tp,
        ),
    )
    logger.info(
        "Pruned drafter lm_head to %d tokens (%d valid rows on this rank, quant=%s, balanced_tp=%s).",
        token_ids.numel(),
        head.valid_rows,
        quantization or "bf16",
        head.balanced_tp,
    )
    return head
'''


def patch_lm_head(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "from abc import abstractmethod\n",
        "from abc import abstractmethod\n"
        "from collections.abc import Callable\n"
        "from functools import partial\n",
        "lm_head.py:imports",
    )
    src = replace_once(
        src,
        "_SOURCES: WeakKeyDictionary[Module, tuple[ParallelLMHead, str]] = WeakKeyDictionary()\n",
        f"_SOURCES: WeakKeyDictionary[Module, tuple[ParallelLMHead, Callable[[ParallelLMHead], Module]]] = WeakKeyDictionary()  # {MARKER}\n",
        "lm_head.py:sources_type",
    )
    src = replace_once(
        src,
        "    _SOURCES[head] = (lm_head, quantization)\n",
        "    _SOURCES[head] = (lm_head, partial(_quantize_copy, quantization=quantization))\n",
        "lm_head.py:sources_entry",
    )
    src = replace_once(
        src,
        "@torch.no_grad()\n"
        "def refresh_quantized_lm_heads(model: Module) -> None:\n"
        '    """Re-derive the quantized lm_head copies in `model` from their source heads.\n'
        "\n"
        "    Copies in place, so CUDA graphs keep pointing at valid tensors.\n"
        '    """\n'
        "    for module in model.modules():\n"
        "        if module not in _SOURCES:\n"
        "            continue\n"
        "        fresh = _quantize_copy(*_SOURCES[module])\n"
        "        for name, tensor in chain(\n"
        "            fresh.named_parameters(recurse=False), fresh.named_buffers(recurse=False)\n"
        "        ):\n"
        "            getattr(module, name).copy_(tensor)\n",
        PRUNED_LM_HEAD_CODE
        + "\n\n@torch.no_grad()\n"
        "def refresh_quantized_lm_heads(model: Module) -> None:\n"
        '    """Re-derive the derived lm_head copies in `model` from their source heads."""\n'
        "    for module in model.modules():\n"
        "        if module not in _SOURCES:\n"
        "            continue\n"
        "        source, derive = _SOURCES[module]\n"
        "        fresh = derive(source)\n"
        "        tensors = dict(chain(module.named_parameters(), module.named_buffers()))\n"
        "        for name, tensor in chain(fresh.named_parameters(), fresh.named_buffers()):\n"
        "            tensors[name].copy_(tensor)\n",
        "lm_head.py:pruned_and_refresh",
    )
    return src


def patch_eagle_utils(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "from typing import Literal\n",
        f"import json  # {MARKER}\nfrom typing import Literal\n",
        "eagle/utils.py:import_json",
    )
    src = replace_once(
        src,
        "from vllm.model_executor.layers.quantization.online.lm_head import (\n"
        "    quantized_lm_head_copy,\n"
        ")\n",
        "from vllm.model_executor.layers.quantization.online.lm_head import (\n"
        "    pruned_lm_head_copy,\n"
        "    quantized_lm_head_copy,\n"
        ")\n",
        "eagle/utils.py:import_pruned",
    )
    src = replace_once(
        src,
        "def share_target_lm_head(\n"
        "    draft_model: nn.Module,\n"
        "    target_lm_head: nn.Module | None,\n"
        '    quantization: Literal["fp8", "nvfp4"] | None,\n'
        "    can_share: bool = True,\n"
        ") -> nn.Module | None:\n",
        "def share_target_lm_head(\n"
        "    draft_model: nn.Module,\n"
        "    target_lm_head: nn.Module | None,\n"
        '    quantization: Literal["fp8", "nvfp4"] | None,\n'
        "    can_share: bool = True,\n"
        "    draft_vocab: torch.Tensor | None = None,\n"
        "    use_local_argmax_reduction: bool = False,\n"
        ") -> nn.Module | None:\n",
        "eagle/utils.py:sig",
    )
    src = replace_once(
        src,
        "        if quantization is not None:\n"
        "            raise ValueError(\n"
        '                "draft_lm_head_quantization needs a drafter that shares the "\n'
        '                "target lm_head."\n'
        "            )\n",
        "        if quantization is not None or draft_vocab is not None:\n"
        "            raise ValueError(\n"
        '                "draft_lm_head_quantization and draft_vocab_file need a drafter "\n'
        '                "that shares the target lm_head."\n'
        "            )\n",
        "eagle/utils.py:err",
    )
    src = replace_once(
        src,
        "    head = target_lm_head\n"
        "    if quantization is not None:\n"
        "        head = quantized_lm_head_copy(target_lm_head, quantization)\n",
        "    head = target_lm_head\n"
        "    if draft_vocab is not None:\n"
        "        head = pruned_lm_head_copy(\n"
        "            target_lm_head,\n"
        "            draft_vocab,\n"
        "            quantization=quantization,\n"
        "            balanced_tp=use_local_argmax_reduction,\n"
        "        )\n"
        "    elif quantization is not None:\n"
        "        head = quantized_lm_head_copy(target_lm_head, quantization)\n",
        "eagle/utils.py:install",
    )
    src = replace_once(
        src,
        "def get_target_lm_head(",
        "def load_draft_vocab(path: str | None) -> torch.Tensor | None:\n"
        '    """The sorted unique token ids in `path`: a JSON list or {"token_ids": [...]}."""\n'
        "    if path is None:\n"
        "        return None\n"
        "    with open(path) as f:\n"
        "        ids = json.load(f)\n"
        "    if isinstance(ids, dict):\n"
        '        ids = ids["token_ids"]\n'
        "    return torch.tensor(sorted(set(ids)), dtype=torch.long)\n\n\n"
        "def get_target_lm_head(",
        "eagle/utils.py:load_draft_vocab",
    )
    src = replace_once(
        src,
        "    draft_head = share_target_lm_head(\n"
        "        eagle_model,\n"
        "        get_target_lm_head(target_model, target_language_model),\n"
        "        speculative_config.draft_lm_head_quantization,\n"
        "    )\n",
        "    draft_head = share_target_lm_head(\n"
        "        eagle_model,\n"
        "        get_target_lm_head(target_model, target_language_model),\n"
        "        speculative_config.draft_lm_head_quantization,\n"
        "        draft_vocab=load_draft_vocab(speculative_config.draft_vocab_file),\n"
        "        use_local_argmax_reduction=bool(speculative_config.use_local_argmax_reduction),\n"
        "    )\n",
        "eagle/utils.py:call_share",
    )
    return src


def patch_logits_processor(src: str) -> str:
    if MARKER in src:
        return src
    # 1. Support scatter_logits fallback in _apply_head (keeping vLLM-Moet ZPLANE hook intact!)
    old_apply = (
        '        """Project hidden states through the lm_head, honoring head_dtype."""\n'
    )
    new_apply = (
        '        """Project hidden states through the lm_head, honoring head_dtype."""\n'
        f'        if (scatter_logits := getattr(lm_head, "scatter_logits", None)) is not None:  # {MARKER}\n'
        '            if embedding_bias is not None:\n'
        '                raise ValueError("A pruned lm_head does not support embedding_bias.")\n'
        '            rows = self._apply_head(lm_head.rows, hidden_states, None)\n'
        '            return scatter_logits(rows)\n'
    )
    src = replace_once(src, old_apply, new_apply, "logits_processor.py:_apply_head")

    # 2. Zero-scatter fast path inside get_top_tokens for PrunedLMHead + no-FP32-cast for quantized heads
    old_top = (
        "        tp_size = lm_head.tp_size\n\n"
        "        logits = self._apply_head(lm_head, hidden_states, embedding_bias)\n"
        "        # In place, so that no second logits-sized tensor is live.\n"
        "        if self.soft_cap is not None:\n"
        "            logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)\n"
        "        if self.scale != 1.0:\n"
        "            logits *= self.scale\n\n"
        "        self._mask_outside_vocab(logits, lm_head)\n\n"
        "        local_max_vals, local_max_indices = logits.max(dim=-1)\n\n"
        "        # Convert shard-local indices to global vocab indices.\n"
        "        vocab_start = lm_head.shard_indices.org_vocab_start_index\n"
        "        global_indices = local_max_indices + vocab_start\n"
    )
    new_top = (
        f"        tp_size = lm_head.tp_size  # {MARKER}\n\n"
        '        if getattr(lm_head, "is_pruned_lm_head", False):\n'
        "            if (\n"
        "                self.soft_cap is None\n"
        "                and self.scale == 1.0\n"
        "                and not isinstance(\n"
        "                    lm_head.rows.quant_method,\n"
        "                    (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),\n"
        "                )\n"
        "            ):\n"
        "                rows = lm_head.rows.quant_method.apply(\n"
        "                    lm_head.rows, hidden_states, bias=None\n"
        "                )\n"
        "            else:\n"
        "                rows = self._apply_head(lm_head.rows, hidden_states, None)\n"
        "            if rows.shape[-1] > lm_head.valid_rows:\n"
        "                rows = rows[..., : lm_head.valid_rows]\n"
        "            if self.soft_cap is not None:\n"
        "                rows.div_(self.soft_cap).tanh_().mul_(self.soft_cap)\n"
        "            if self.scale != 1.0:\n"
        "                rows *= self.scale\n"
        "            local_max_vals, local_pos = rows.max(dim=-1)\n"
        "            global_indices = lm_head.global_ids[local_pos]\n"
        "        else:\n"
        "            if (\n"
        "                self.soft_cap is None\n"
        "                and self.scale == 1.0\n"
        "                and not isinstance(\n"
        "                    lm_head.quant_method,\n"
        "                    (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),\n"
        "                )\n"
        "            ):\n"
        "                logits = lm_head.quant_method.apply(\n"
        "                    lm_head, hidden_states, bias=embedding_bias\n"
        "                )\n"
        "            else:\n"
        "                logits = self._apply_head(lm_head, hidden_states, embedding_bias)\n"
        "            if self.soft_cap is not None:\n"
        "                logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)\n"
        "            if self.scale != 1.0:\n"
        "                logits *= self.scale\n\n"
        "            self._mask_outside_vocab(logits, lm_head)\n\n"
        "            local_max_vals, local_max_indices = logits.max(dim=-1)\n\n"
        "            # Convert shard-local indices to global vocab indices.\n"
        "            vocab_start = lm_head.shard_indices.org_vocab_start_index\n"
        "            global_indices = local_max_indices + vocab_start\n"
    )
    src = replace_once(src, old_top, new_top, "logits_processor.py:get_top_tokens")
    old_lh_max = (
        "    max_m = zp.zplane_lmhead_max_m()\n"
        "    m = hidden_states.numel() // hidden_states.shape[-1]\n"
        "    if m < 1 or m > max_m:\n"
    )
    new_lh_max = (
        "    import os as _os  # [sm120-super] v5 HMMA lm_head\n"
        "    _use_m16 = _os.environ.get('VLLM_MOET_ZPLANE_M16K32', '0').strip() == '1'\n"
        "    if _use_m16:\n"
        "        _raw_lm = _os.environ.get('VLLM_MOET_ZPLANE_LMHEAD_MAX_M', '').strip()\n"
        "        max_m = max(1, min(16, int(_raw_lm))) if _raw_lm else 16\n"
        "    else:\n"
        "        max_m = zp.zplane_lmhead_max_m()\n"
        "    m = hidden_states.numel() // hidden_states.shape[-1]\n"
        "    if m < 1 or m > max_m:\n"
    )
    src = replace_once(src, old_lh_max, new_lh_max, "logits_processor.py:zplane_m16k32_maxm")
    old_lh_pack = (
        "            packed = zp.ZPlaneBF16Weight.from_tensor(\n"
        "                weight.data,\n"
        "                keep_raw=True,\n"
        "                compress=True,\n"
        "                require_grant=True,\n"
        "            )\n"
    )
    new_lh_pack = (
        "            if _use_m16 and (weight.shape[0] % 16) == 0 and (weight.shape[1] % 32) == 0:\n"
        "                packed = zp.ZPlaneM16K32Weight.from_tensor(\n"
        "                    weight.data,\n"
        "                    compress=True,\n"
        "                    require_grant=True,\n"
        "                )\n"
        "            else:\n"
        "                packed = zp.ZPlaneBF16Weight.from_tensor(\n"
        "                    weight.data,\n"
        "                    keep_raw=True,\n"
        "                    compress=True,\n"
        "                    require_grant=True,\n"
        "                )\n"
    )
    src = replace_once(src, old_lh_pack, new_lh_pack, "logits_processor.py:zplane_m16k32_head")
    old_lh_call = (
        "    out_dtype = torch.float32 if lp.head_dtype == torch.float32 else hidden_states.dtype\n"
        "    return packed.linear(hidden_states, bias=embedding_bias, out_dtype=out_dtype, max_m=max_m)\n"
    )
    new_lh_call = (
        "    out_dtype = torch.float32 if lp.head_dtype == torch.float32 else hidden_states.dtype\n"
        "    if isinstance(packed, zp.ZPlaneM16K32Weight):\n"
        "        x2d = hidden_states.reshape(-1, hidden_states.shape[-1])\n"
        "        if not x2d.is_contiguous():\n"
        "            x2d = x2d.contiguous()\n"
        "        out = packed.linear(x2d, out_dtype=out_dtype, pdl=True)\n"
        "        if embedding_bias is not None:\n"
        "            out = out + embedding_bias\n"
        "        return out.reshape(*hidden_states.shape[:-1], out.shape[-1])\n"
        "    return packed.linear(hidden_states, bias=embedding_bias, out_dtype=out_dtype, max_m=max_m)\n"
    )
    src = replace_once(src, old_lh_call, new_lh_call, "logits_processor.py:zplane_m16k32_call")
    return src


def patch_routed_moe_overlap(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "from vllm.model_executor.layers.fused_moe import MoERunner\n",
        f"from vllm.model_executor.layers.fused_moe import MoERunner  # {MARKER}\n"
        "from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (\n"
        "    HummingIndexedExperts,\n"
        ")\n"
        "from vllm.model_executor.layers.fused_moe.modular_kernel import (\n"
        "    _DEDICATED_MOE_WORKSPACE,\n"
        ")\n",
        "routed_moe_overlap.py:imports",
    )
    src = replace_once(
        src,
        "_SUPPORTED_EXPERTS = (FlashInferCuteDSLMxfp4Experts,)\n",
        "_SUPPORTED_EXPERTS = (FlashInferCuteDSLMxfp4Experts, HummingIndexedExperts)\n",
        "routed_moe_overlap.py:supported",
    )
    src = replace_once(
        src,
        "        if os.getenv('VLLM_MOET_ROUTED_MOE_OVERLAP', '0') == '1':\n"
        "            return _OverlapPolicy(side_all_reduce_max_tokens=0, green_min_tokens=999999, clc_min_tokens=999999)\n",
        "        if os.getenv('VLLM_MOET_ROUTED_MOE_OVERLAP', '0') == '1':\n"
        "            _side_ar = int(os.getenv('VLLM_MOET_ROUTED_MOE_OVERLAP_SIDE_AR_MAX', '0'))\n"
        "            _gmin = int(os.getenv('VLLM_MOET_GREEN_MIN_TOKENS', '999999'))\n"
        "            _gsm_raw = os.getenv('VLLM_MOET_GREEN_SM_COUNT', '').strip()\n"
        "            _gsm = int(_gsm_raw) if _gsm_raw else None\n"
        "            return _OverlapPolicy(side_all_reduce_max_tokens=_side_ar, green_min_tokens=_gmin, clc_min_tokens=999999, green_sm_count=_gsm)\n",
        "routed_moe_overlap.py:sm120_side_ar",
    )
    src = replace_once(
        src,
        "    if not path.is_file():\n"
        "        logger.warning_once(\n",
        "    if not path.is_file():\n"
        "        if experts_cls is HummingIndexedExperts:\n"
        "            _side_ar = int(os.getenv('VLLM_MISTRAL_ROUTED_MOE_OVERLAP_SIDE_AR_MAX', '64'))\n"
        "            return _OverlapPolicy(side_all_reduce_max_tokens=_side_ar, green_min_tokens=1_000_000, clc_min_tokens=1_000_000, green_sm_count=None)\n"
        "        logger.warning_once(\n",
        "routed_moe_overlap.py:humming_policy",
    )
    src = replace_once(
        src,
        "            with override_clc(self.policy.forces_clc(routed_input.shape[0])):\n"
        "                self.pending = self.runner(routed_input, router_logits)\n",
        "            ws_tok = _DEDICATED_MOE_WORKSPACE.set(True)\n"
        "            try:\n"
        "                with override_clc(self.policy.forces_clc(routed_input.shape[0])):\n"
        "                    self.pending = self.runner(routed_input, router_logits)\n"
        "            finally:\n"
        "                _DEDICATED_MOE_WORKSPACE.reset(ws_tok)\n",
        "routed_moe_overlap.py:workspace_isolation",
    )
    # [sm120-super] v11 TP=1 immediate side epilogue (hides routed norm + routed_expert_up_proj behind Shared MLP: -177 us/step!)
    src = replace_once(
        src,
        "        if (\n"
        "            not compilation_config.cudagraph_mode.has_full_cudagraphs()\n"
        "            or get_tensor_model_parallel_world_size() == 1\n"
        "        ):\n"
        "            # The side epilogue runs in FULL graphs only, to overlap the routed\n"
        "            # all-reduce: none at TP1.\n"
        "            policy = dataclasses.replace(policy, side_all_reduce_max_tokens=0)\n",
        "        if not compilation_config.cudagraph_mode.has_full_cudagraphs():\n"
        "            # The side epilogue runs in FULL graphs only (on TP=1 it overlaps\n"
        "            # routed norm + routed_expert_up_proj behind Shared MLP!).\n"
        "            policy = dataclasses.replace(policy, side_all_reduce_max_tokens=0)\n",
        "routed_moe_overlap.py:tp1_keep_side_epilogue",
    )
    src = replace_once(
        src,
        "            if side_epilogue:\n"
        "                # Waits for the mixer's all-reduce: `late_fork` stage 2.\n"
        "                self.deferred_side_epilogue = True\n"
        "            else:\n"
        "                self.join_event.record(self.fork_stream)\n",
        "            if side_epilogue:\n"
        "                if get_tensor_model_parallel_world_size() == 1:\n"
        "                    # No TP all-reduce at TP=1: run routed norm + up_proj immediately on side stream!\n"
        "                    self.pending = self.epilogue(self.pending, True)\n"
        "                    self.pending_final = True\n"
        "                    self.join_event.record(self.fork_stream)\n"
        "                else:\n"
        "                    # Waits for the mixer's all-reduce: `late_fork` stage 2.\n"
        "                    self.deferred_side_epilogue = True\n"
        "            else:\n"
        "                self.join_event.record(self.fork_stream)\n",
        "routed_moe_overlap.py:tp1_immediate_side_epilogue",
    )
    return src


def patch_mxfp4_routed_experts(src: str) -> str:
    if MARKER in src:
        return src
    online_cls = f'''
class MistralOnlineMxfp8LinearMethod(UnquantizedLinearMethod):  # {MARKER}
    """Opt-in online MXFP8 quantization for BF16 GDP projections (labelled lossy trade)."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.kernels.linear import init_mxfp8_linear_kernel
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )

        weight_fp8, weight_scale = mxfp8_e4m3_quantize(layer.weight.data.contiguous())
        layer.input_scale = None
        replace_parameter(layer, "weight", weight_fp8.data)
        layer.register_parameter(
            "weight_scale",
            torch.nn.Parameter(weight_scale.data, requires_grad=False),
        )
        self.kernel = init_mxfp8_linear_kernel(weight_shape=weight_fp8.shape)
        self.kernel.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.kernel.apply_weights(layer, x, bias)


'''
    src = replace_once(
        src,
        "class MistralModelOptMxfp4Mxfp8RoutedExpertsConfig(ModelOptMxFp8Config):\n",
        online_cls + "class MistralModelOptMxfp4Mxfp8RoutedExpertsConfig(ModelOptMxFp8Config):\n",
        "mxfp4_routed_experts.py:online_cls",
    )
    src = replace_once(
        src,
        "            return MistralMxfp4Mxfp8BF16MoEMethod(\n"
        "                moe=layer.moe_config, packed=self.packed_routed_experts\n"
        "            )\n"
        "        return super().get_quant_method(layer, prefix)\n",
        "            return MistralMxfp4Mxfp8BF16MoEMethod(\n"
        "                moe=layer.moe_config, packed=self.packed_routed_experts\n"
        "            )\n"
        "        import os as _os_gdp\n"
        '        if (\n'
        '            _os_gdp.getenv("VLLM_MISTRAL_GDP_ONLINE_MXFP8", "0") == "1"\n'
        '            and isinstance(layer, LinearBase)\n'
        '            and prefix.endswith(".self_attn.wqkv_gate")\n'
        '            and self.is_layer_excluded(prefix)\n'
        '        ):\n'
        '            return MistralOnlineMxfp8LinearMethod()\n'
        "        return super().get_quant_method(layer, prefix)\n",
        "mxfp4_routed_experts.py:gdp_online_hook",
    )
    src = replace_once(
        src,
        "            use_ef=0,\n",
        '            use_ef=int(os.environ.get("VLLM_MOET_NEMOCHONK_MOE_USE_EF", "0")),\n',
        "mxfp4_routed_experts.py:use_ef_env",
    )
    return src


def patch_gdp(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "from vllm.models.mistral.mistral_large5.nvidia.gdp_log_decay import (\n"
        "    bounded_log_decay,\n"
        ")\n",
        f"from vllm.models.mistral.mistral_large5.nvidia.gdp_log_decay import (  # {MARKER}\n"
        "    bounded_log_decay,\n"
        "    gdp_gates,\n"
        ")\n",
        "gdp.py:import_gdp_gates",
    )
    src = replace_once(
        src,
        "                current_platform.is_device_capability((9, 0))\n"
        "                or current_platform.is_device_capability_family(100)\n",
        "                current_platform.is_device_capability((9, 0))\n"
        "                or current_platform.is_device_capability_family(100)\n"
        "                or current_platform.is_device_capability_family(120)\n",
        "gdp.py:sm120_ll_bf16",
    )
    src = replace_once(
        src,
        "        g = compute_log_decay(self.A_log, decay, self.dt_bias, self.decay_lower_bound)\n"
        "        # In float32 as in training: in bf16, any beta above ~0.998 rounds to 1.\n"
        "        return g, beta_logits.float().sigmoid()\n",
        "        # In float32 as in training: in bf16, any beta above ~0.998 rounds to 1.\n"
        "        return gdp_gates(\n"
        "            self.A_log, decay, self.dt_bias, beta_logits, self.decay_lower_bound\n"
        "        )\n",
        "gdp.py:use_gdp_gates",
    )
    src = replace_once(
        src,
        "                core_output[spec_rows] = self._forward_spec(\n"
        "                    metadata, mixed_qkv[spec_rows], decay[spec_rows], beta[spec_rows]\n"
        "                )\n",
        "                if not has_non_spec:\n"
        "                    self._forward_spec(\n"
        "                        metadata,\n"
        "                        mixed_qkv[spec_rows],\n"
        "                        decay[spec_rows],\n"
        "                        beta[spec_rows],\n"
        "                        output=core_output[spec_rows],\n"
        "                    )\n"
        "                else:\n"
        "                    core_output[spec_rows] = self._forward_spec(\n"
        "                        metadata, mixed_qkv[spec_rows], decay[spec_rows], beta[spec_rows]\n"
        "                    )\n",
        "gdp.py:zero_copy_spec_out",
    )
    src = replace_once(
        src,
        "    def _forward_spec(\n"
        "        self,\n"
        "        metadata: GDNAttentionMetadata,\n"
        "        mixed_qkv: torch.Tensor,\n"
        "        decay: torch.Tensor,\n"
        "        beta: torch.Tensor,\n"
        "    ) -> torch.Tensor:\n",
        "    def _forward_spec(\n"
        "        self,\n"
        "        metadata: GDNAttentionMetadata,\n"
        "        mixed_qkv: torch.Tensor,\n"
        "        decay: torch.Tensor,\n"
        "        beta: torch.Tensor,\n"
        "        output: torch.Tensor | None = None,\n"
        "    ) -> torch.Tensor:\n",
        "gdp.py:forward_spec_sig",
    )
    src = replace_once(
        src,
        "        output = mixed_qkv.new_empty(\n"
        "            mixed_qkv.shape[0], self.local_v_heads, self.head_v_dim\n"
        "        )\n"
        "        self._decode(\n"
        "            mixed_qkv,\n"
        "            decay,\n"
        "            self._beta_logits(beta),\n"
        "            state_indices,\n"
        "            query_start_loc,\n"
        "            num_accepted_tokens,\n"
        "            output,\n"
        "        )\n",
        "        if output is None:\n"
        "            output = mixed_qkv.new_empty(\n"
        "                mixed_qkv.shape[0], self.local_v_heads, self.head_v_dim\n"
        "            )\n"
        "        window_slots = (\n"
        "            group_window_slots(metadata, state_indices, num_accepted_tokens)\n"
        "            if state_indices.shape[1] in self.cake_windows\n"
        "            and mixed_qkv.shape[0] == state_indices.numel()\n"
        "            else None\n"
        "        )\n"
        "        self._decode(\n"
        "            mixed_qkv,\n"
        "            decay,\n"
        "            self._beta_logits(beta),\n"
        "            state_indices,\n"
        "            query_start_loc,\n"
        "            num_accepted_tokens,\n"
        "            output,\n"
        "            window_slots=window_slots,\n"
        "        )\n",
        "gdp.py:cache_window_slots",
    )
    src = replace_once(
        src,
        "def cake_window_slots(\n"
        "    state_indices: torch.Tensor, num_accepted_tokens: torch.Tensor\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:\n"
        "    \"\"\"Cake's snapshot slots and read slots of [windows, width] `state_indices`.\"\"\"\n"
        "    snapshot_slots = state_indices.to(torch.int32).masked_fill(\n"
        "        state_indices == NULL_BLOCK_ID, -1\n"
        "    )\n"
        "    last_accepted = num_accepted_tokens.long()[:, None] - 1\n"
        "    return snapshot_slots, snapshot_slots.gather(1, last_accepted)[:, 0]\n",
        "_SM120_FAST_OPS_GDP = None\n"
        "def _get_sm120_fast_ops_gdp():\n"
        "    global _SM120_FAST_OPS_GDP\n"
        "    if _SM120_FAST_OPS_GDP is None:\n"
        "        import sys as _sys\n"
        "        if \"/opt/vllm-moet/sm120_fast_ops\" not in _sys.path:\n"
        "            _sys.path.insert(0, \"/opt/vllm-moet/sm120_fast_ops\")\n"
        "        try:\n"
        "            import sm120_fast_ops as _m\n"
        "            _SM120_FAST_OPS_GDP = _m\n"
        "        except Exception:\n"
        "            _SM120_FAST_OPS_GDP = False\n"
        "    return _SM120_FAST_OPS_GDP if _SM120_FAST_OPS_GDP is not False else None\n\n"
        "def cake_window_slots(\n"
        "    state_indices: torch.Tensor, num_accepted_tokens: torch.Tensor\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:\n"
        "    \"\"\"Cake's snapshot slots and read slots of [windows, width] `state_indices`.\"\"\"\n"
        "    _fops = _get_sm120_fast_ops_gdp()\n"
        "    if (\n"
        "        _fops is not None\n"
        "        and state_indices.is_cuda\n"
        "        and num_accepted_tokens.is_cuda\n"
        "        and state_indices.dtype in (torch.int32, torch.int64)\n"
        "        and num_accepted_tokens.dtype in (torch.int32, torch.int64)\n"
        "    ):\n"
        "        return _fops.cake_window_slots(state_indices, num_accepted_tokens, int(NULL_BLOCK_ID), True)\n"
        "    snapshot_slots = state_indices.to(torch.int32).masked_fill(\n"
        "        state_indices == NULL_BLOCK_ID, -1\n"
        "    )\n"
        "    last_accepted = num_accepted_tokens.long()[:, None] - 1\n"
        "    return snapshot_slots, snapshot_slots.gather(1, last_accepted)[:, 0]\n",
        "gdp.py:fast_cake_window_slots",
    )
    src = replace_once(
        src,
        "            max_query_len=state_indices.shape[1],\n"
        "            validate_data=False,\n"
        "        )\n",
        "            max_query_len=state_indices.shape[1],\n"
        "            validate_data=False,\n"
        "            enable_pdl=(num_windows <= 4),  # v16: C=1 conv1d PDL\n"
        "        )\n",
        "gdp.py:conv1d_spec_pdl",
    )
    src = replace_once(
        src,
        "                conv_state_indices=state_indices[:num_tokens],\n"
        "                validate_data=True,\n"
        "            )\n",
        "                conv_state_indices=state_indices[:num_tokens],\n"
        "                validate_data=True,\n"
        "                enable_pdl=(num_tokens <= 4),  # v16: C=1 draft conv1d PDL\n"
        "            )\n",
        "gdp.py:conv1d_dec_pdl",
    )
    return src



def patch_layernorm(src: str) -> str:
    if MARKER in src:
        return src
    old = (
        "    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:\n"
        "        return self.forward_native(x)\n"
    )
    new = (
        f"    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:  # {MARKER}\n"
        "        if (\n"
        "            x.is_cuda\n"
        "            and x.dtype in (torch.bfloat16, torch.float16)\n"
        "            and self.weight is not None\n"
        "            and self.bias is not None\n"
        "            and len(self.normalized_shape) == 1\n"
        "            and x.shape[-1] == self.normalized_shape[0]\n"
        "            and self.weight.dtype == x.dtype\n"
        "            and self.bias.dtype == x.dtype\n"
        "        ):\n"
        "            orig_shape = x.shape\n"
        "            if x.dtype == torch.bfloat16 and orig_shape[-1] == 3072:\n"
        "                import sys as _sys\n"
        "                if '/opt/vllm-moet/sm120_fast_ops' not in _sys.path:\n"
        "                    _sys.path.insert(0, '/opt/vllm-moet/sm120_fast_ops')\n"
        "                import sm120_fast_ops as _fops\n"
        "                x2d = x if x.ndim == 2 else x.reshape(-1, 3072)\n"
        "                if x2d.stride(1) == 1:\n"
        "                    return _fops.layernorm_bf16_3072(x2d, self.weight, self.bias, float(self.eps), True).reshape(orig_shape)\n"
        "            from vllm.third_party.flash_linear_attention.ops.layernorm_guard import layernorm_fn\n"
        "            y = layernorm_fn(x.reshape(-1, orig_shape[-1]), self.weight, self.bias, eps=self.eps)\n"
        "            return y.reshape(orig_shape)\n"
        "        return self.forward_native(x)\n"
    )
    # Only replace inside class LayerNorm (appears once with exact signature)
    src = replace_once(src, old, new, "layernorm.py:forward_cuda_triton")
    old_fla = (
        "def _fla_rms_norm_gated(\n"
        "    x: torch.Tensor,\n"
        "    z: torch.Tensor | None,\n"
        "    weight: torch.Tensor,\n"
        "    eps: float,\n"
        "    group_size: int | None,\n"
        "    norm_before_gate: bool,\n"
        "    activation: str,\n"
        ") -> torch.Tensor:\n"
        "    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (\n"
        "        rmsnorm_fn,\n"
        "    )\n"
        "\n"
        "    return rmsnorm_fn(\n"
        "        x,\n"
        "        weight,\n"
        "        None,\n"
        "        z=z,\n"
        "        eps=eps,\n"
        "        group_size=group_size,\n"
        "        norm_before_gate=norm_before_gate,\n"
        "        activation=activation,\n"
        "    )\n"
    )
    new_fla = (
        "def _fla_rms_norm_gated(\n"
        "    x: torch.Tensor,\n"
        "    z: torch.Tensor | None,\n"
        "    weight: torch.Tensor,\n"
        "    eps: float,\n"
        "    group_size: int | None,\n"
        "    norm_before_gate: bool,\n"
        "    activation: str,\n"
        ") -> torch.Tensor:\n"
        "    if (\n"
        "        x.is_cuda\n"
        "        and x.dtype == torch.bfloat16\n"
        "        and group_size == 64\n"
        "        and activation in ('silu', 'swish')\n"
        "        and weight.is_cuda\n"
        "        and weight.dtype in (torch.bfloat16, torch.float32)\n"
        "        and (x.shape[-1] % 64) == 0\n"
        "    ):\n"
        "        _x2 = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])\n"
        "        _z2 = None if z is None else (z if z.ndim == 2 else z.reshape(-1, z.shape[-1]))\n"
        "        if _x2.stride(1) == 1 and (_z2 is None or (_z2.is_cuda and _z2.dtype == torch.bfloat16 and _z2.stride(1) == 1 and _z2.shape == _x2.shape)):\n"
        "            import sys as _sys\n"
        "            if '/opt/vllm-moet/sm120_fast_ops' not in _sys.path:\n"
        "                _sys.path.insert(0, '/opt/vllm-moet/sm120_fast_ops')\n"
        "            import sm120_fast_ops as _fops\n"
        "            return _fops.rms_norm_gated_bf16_g64(_x2, _z2, weight, float(eps), bool(norm_before_gate), True).reshape(x.shape)\n"
        "    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (\n"
        "        _layer_norm_fn_impl,\n"
        "        rmsnorm_fn,\n"
        "    )\n"
        f"    if x.is_cuda and x.ndim == 2 and (z is None or (z.is_cuda and z.ndim == 2 and z.stride(-1) == 1)):  # {MARKER} v4 zero-copy strided z\n"
        "        with torch.cuda.device(x.device):\n"
        "            return _layer_norm_fn_impl(\n"
        "                x,\n"
        "                weight,\n"
        "                None,\n"
        "                z=z,\n"
        "                eps=eps,\n"
        "                group_size=group_size,\n"
        "                norm_before_gate=norm_before_gate,\n"
        "                is_rms_norm=True,\n"
        "                activation=activation,\n"
        "            )\n"
        "    return rmsnorm_fn(\n"
        "        x,\n"
        "        weight,\n"
        "        None,\n"
        "        z=z,\n"
        "        eps=eps,\n"
        "        group_size=group_size,\n"
        "        norm_before_gate=norm_before_gate,\n"
        "        activation=activation,\n"
        "    )\n"
    )
    return replace_once(src, old_fla, new_fla, "layernorm.py:fla_rms_norm_gated_zerocopy")



def patch_layernorm_guard(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "    if z is not None:\n"
        "        assert z.shape == x_shape_og\n"
        "        z = z.reshape(-1, z.shape[-1])\n",
        f"    if z is not None:  # {MARKER} zero-copy 2D strided z\n"
        "        assert z.shape == x_shape_og\n"
        "        if z.ndim != 2:\n"
        "            z = z.reshape(-1, z.shape[-1])\n",
        "layernorm_guard.py:strided_z",
    )
    src = replace_once(
        src,
        "    def forward(self, x, z=None):\n"
        '        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))"""\n'
        "        return rmsnorm_fn(\n"
        "            x,\n"
        "            self.weight,\n"
        "            self.bias,\n"
        "            z=z,\n"
        "            eps=self.eps,\n"
        "            group_size=self.group_size,\n"
        "            norm_before_gate=self.norm_before_gate,\n"
        "            activation=self.activation,\n"
        "        )\n",
        "    def forward(self, x, z=None):\n"
        '        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))"""\n'
        f"        if x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16 and self.bias is None and self.group_size == 64 and self.activation in ('silu', 'swish') and self.weight.dtype in (torch.bfloat16, torch.float32) and x.stride(1) == 1 and (x.shape[1] % 64) == 0 and (z is None or (z.is_cuda and z.ndim == 2 and z.dtype == torch.bfloat16 and z.stride(1) == 1 and z.shape == x.shape)):  # {MARKER} v12 fast_ops\n"
        "            import sys as _sys\n"
        "            if '/opt/vllm-moet/sm120_fast_ops' not in _sys.path:\n"
        "                _sys.path.insert(0, '/opt/vllm-moet/sm120_fast_ops')\n"
        "            import sm120_fast_ops as _fops\n"
        "            return _fops.rms_norm_gated_bf16_g64(x, z, self.weight, float(self.eps), bool(self.norm_before_gate), True)\n"
        f"        if x.is_cuda and x.ndim == 2 and (z is None or (z.is_cuda and z.ndim == 2 and z.stride(-1) == 1)):  # {MARKER}\n"
        "            with torch.cuda.device(x.device):\n"
        "                return _layer_norm_fn_impl(\n"
        "                    x,\n"
        "                    self.weight,\n"
        "                    self.bias,\n"
        "                    z=z,\n"
        "                    eps=self.eps,\n"
        "                    group_size=self.group_size,\n"
        "                    norm_before_gate=self.norm_before_gate,\n"
        "                    is_rms_norm=True,\n"
        "                    activation=self.activation,\n"
        "                )\n"
        "        return rmsnorm_fn(\n"
        "            x,\n"
        "            self.weight,\n"
        "            self.bias,\n"
        "            z=z,\n"
        "            eps=self.eps,\n"
        "            group_size=self.group_size,\n"
        "            norm_before_gate=self.norm_before_gate,\n"
        "            activation=self.activation,\n"
        "        )\n",
        "layernorm_guard.py:skip_input_guard_z_copy",
    )
    return src




def patch_b12x_tuning(src: str) -> str:
    if MARKER in src:
        return src
    old_auto = (
        "def _automatic_a16(query, device):\n"
        "    return (\n"
        "        device is not None\n"
        "        and device.compute_capability in ((12, 0), (12, 1))\n"
        "        and query.in_features == query.padded_in_features\n"
        "        and query.in_features % 32 == 0\n"
        "        and query.out_features % 8 == 0\n"
        "        and query.source_contiguous\n"
        "        and query.source_aligned\n"
        "        and query.num_tokens <= 8\n"
        "    )\n"
    )
    new_auto = (
        f"_SM120_MXFP8_A16_PLANS = {{  # {MARKER} v4 cold-L2 GPU-0 measured 188-SM plans\n"
        "    (3072,   768): (64,  64, 1),\n"
        "    (3072,  1536): (64,  64, 2),\n"
        "    (2048,  3072): (64,  64, 4),\n"
        "    (3072,  2048): (64,  64, 2),\n"
        "    (4096,  3072): (64,  64, 2),\n"
        "    (3072,  4096): (64,  64, 2),\n"
        "    (2304,  3072): (64,  64, 4),\n"
        "    (4608,  3072): (64,  64, 2),\n"
        "    (6144,  3072): (64,  64, 1),\n"
        "    (3072,  6144): (128, 64, 4),\n"
        "    (12288, 3072): (128, 64, 1),\n"
        "    (3072, 12288): (64,  64, 4),\n"
        "    (9216,  3072): (64,  64, 2),\n"
        "    (18432, 3072): (64,  64, 1),\n"
        "    (512,   3072): (64,  64, 8),\n"
        "    (2560,  3072): (64,  64, 4),\n"
        "    (3072,  3072): (64,  64, 2),\n"
        "}\n\n\n"
        "def _automatic_a16(query, device):\n"
        "    _max_m = 16 if (query.recipe == 'mxfp8' and device is not None and device.sm_count >= 128) else 8\n"
        "    if query.recipe == 'mxfp8' and (query.out_features, query.in_features) in ((3072, 768), (512, 3072)) and device is not None and device.sm_count >= 128:\n"
        "        _max_m = 48\n"
        "    return (\n"
        "        device is not None\n"
        "        and device.compute_capability in ((12, 0), (12, 1))\n"
        "        and query.in_features == query.padded_in_features\n"
        "        and query.in_features % 32 == 0\n"
        "        and query.out_features % 8 == 0\n"
        "        and query.source_contiguous\n"
        "        and query.source_aligned\n"
        "        and query.num_tokens <= _max_m\n"
        "    )\n"
    )
    src = replace_once(src, old_auto, new_auto, "b12x/_tuning.py:automatic_a16")

    old_cfg = (
        "def _a16_default_config(query, device):\n"
        "    if query.recipe == \"mxfp8\" or device is None:\n"
        "        if _automatic_a16(query, device):\n"
        "            return BlockscaledConfig(mode=\"a16\", tile_n=128, tile_k=64, split_k=4)\n"
        "        return BlockscaledConfig(mode=\"a16\", tile_n=64, tile_k=64, split_k=1)\n"
    )
    new_cfg = (
        "def _a16_default_config(query, device):\n"
        "    if query.recipe == \"mxfp8\" or device is None:\n"
        "        if _automatic_a16(query, device):\n"
        "            _p = _SM120_MXFP8_A16_PLANS.get((query.out_features, query.in_features)) if (device is not None and device.sm_count >= 128) else None\n"
        "            if _p is not None:\n"
        "                return BlockscaledConfig(mode=\"a16\", tile_m=16, tile_n=_p[0], tile_k=_p[1], split_k=_p[2])\n"
        "            return BlockscaledConfig(mode=\"a16\", tile_n=128, tile_k=64, split_k=4)\n"
        "        return BlockscaledConfig(mode=\"a16\", tile_n=64, tile_k=64, split_k=1)\n"
    )
    return replace_once(src, old_cfg, new_cfg, "b12x/_tuning.py:a16_default_config")




def patch_linear_zplane_m16k32(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "        or weight.shape[1] % 512 != 0\n",
        "        or (weight.shape[1] % (32 if (__import__(\"os\").environ.get(\"VLLM_MOET_ZPLANE_M16K32\", \"0\").strip() == \"1\") else 512) != 0)\n",
        "linear.py:relax_k32_for_m16k32",
    )
    old_pack = (
        "        packed = zp.ZPlaneBF16Weight.from_tensor(\n"
        "            weight.data,\n"
        "            keep_raw=True,\n"
        "            compress=True,\n"
        "            require_grant=True,\n"
        "        )\n"
        "        if packed.active:\n"
        "            layer._moet_zplane_weight = packed\n"
        "            layer._moet_zplane_max_m = zp.zplane_bf16_max_m()\n"
    )
    new_pack = (
        f"        import os as _os  # {MARKER} v5 HMMA ZPlane\n"
        "        _use_m16 = _os.environ.get('VLLM_MOET_ZPLANE_M16K32', '0').strip() == '1'\n"
        "        if _use_m16 and (weight.shape[0] % 16) == 0 and (weight.shape[1] % 32) == 0:\n"
        "            packed = zp.ZPlaneM16K32Weight.from_tensor(\n"
        "                weight.data,\n"
        "                compress=True,\n"
        "                require_grant=True,\n"
        "            )\n"
        "            if packed.active:\n"
        "                layer._moet_zplane_weight = packed\n"
        "                layer._moet_zplane_is_m16k32 = True\n"
        "                _raw_m = _os.environ.get('VLLM_MOET_ZPLANE_MAX_M', '').strip()\n"
        "                layer._moet_zplane_max_m = max(1, min(16, int(_raw_m))) if _raw_m else 8\n"
        "        else:\n"
        "            packed = zp.ZPlaneBF16Weight.from_tensor(\n"
        "                weight.data,\n"
        "                keep_raw=True,\n"
        "                compress=True,\n"
        "                require_grant=True,\n"
        "            )\n"
        "            if packed.active:\n"
        "                layer._moet_zplane_weight = packed\n"
        "                layer._moet_zplane_is_m16k32 = False\n"
        "                layer._moet_zplane_max_m = zp.zplane_bf16_max_m()\n"
    )
    src = replace_once(src, old_pack, new_pack, "linear.py:zplane_m16k32_pack")

    old_apply = (
        "    return packed.linear(x, bias=bias, out_dtype=torch.bfloat16, max_m=max_m)\n"
    )
    new_apply = (
        "    if getattr(layer, '_moet_zplane_is_m16k32', False):\n"
        "        x2d = x.reshape(-1, x.shape[-1])\n"
        "        if not x2d.is_contiguous():\n"
        "            x2d = x2d.contiguous()\n"
        "        out = packed.linear(x2d, out_dtype=torch.bfloat16, pdl=True)\n"
        "        if bias is not None:\n"
        "            out = out + bias\n"
        "        return out.reshape(*x.shape[:-1], out.shape[-1])\n"
        "    return packed.linear(x, bias=bias, out_dtype=torch.bfloat16, max_m=max_m)\n"
    )
    return replace_once(src, old_apply, new_apply, "linear.py:zplane_m16k32_apply")





def patch_fused_humming_moe(src: str) -> str:
    if MARKER in src:
        return src
    helper = (
        f"_SM120_FAST_OPS = None  # {MARKER} v6 custom sm_120a Humming MoE glue\n"
        "def _get_sm120_fast_ops():\n"
        "    global _SM120_FAST_OPS\n"
        "    if _SM120_FAST_OPS is None:\n"
        "        import sys as _sys\n"
        "        if '/opt/vllm-moet/sm120_fast_ops' not in _sys.path:\n"
        "            _sys.path.insert(0, '/opt/vllm-moet/sm120_fast_ops')\n"
        "        try:\n"
        "            import sm120_fast_ops as _m\n"
        "            _SM120_FAST_OPS = _m\n"
        "        except Exception:\n"
        "            _SM120_FAST_OPS = False\n"
        "    return _SM120_FAST_OPS if _SM120_FAST_OPS is not False else None\n\n"
    )
    anchor_imp = "logger = init_logger(__name__)\n"
    src = replace_once(src, anchor_imp, anchor_imp + "\n" + helper, "fused_humming_moe.py:helper")

    old_align = (
        "        else:\n"
        "            alignment = moe_align_block_size(\n"
        "                topk_ids=topk_ids,\n"
        "                block_size=moe_block_size,\n"
        "                num_experts=self.global_num_experts,\n"
        "                expert_map=expert_map,\n"
        "                ignore_invalid_experts=True,\n"
        "                return_scatter_idx=use_scatter,\n"
        "            )\n"
        "            sorted_ids, expert_ids, num_tokens_padded = alignment[:3]\n"
        "            scatter_idx = alignment[3] if len(alignment) == 4 else None\n"
    )
    new_align = (
        "        else:\n"
        "            _fops = _get_sm120_fast_ops()\n"
        "            if (\n"
        "                _fops is not None\n"
        "                and expert_map is None\n"
        "                and not use_scatter\n"
        "                and topk_ids.is_cuda\n"
        "                and topk_ids.dtype == torch.int32\n"
        "                and topk_ids.is_contiguous()\n"
        "                and topk_ids.numel() <= 512\n"
        "                and self.global_num_experts <= 512\n"
        "            ):\n"
        "                sorted_ids, expert_ids, num_tokens_padded = _fops.fast_align_block_size(\n"
        "                    topk_ids, moe_block_size, self.global_num_experts, True\n"
        "                )\n"
        "                scatter_idx = None\n"
        "            else:\n"
        "                alignment = moe_align_block_size(\n"
        "                    topk_ids=topk_ids,\n"
        "                    block_size=moe_block_size,\n"
        "                    num_experts=self.global_num_experts,\n"
        "                    expert_map=expert_map,\n"
        "                    ignore_invalid_experts=True,\n"
        "                    return_scatter_idx=use_scatter,\n"
        "                )\n"
        "                sorted_ids, expert_ids, num_tokens_padded = alignment[:3]\n"
        "                scatter_idx = alignment[3] if len(alignment) == 4 else None\n"
    )
    src = replace_once(src, old_align, new_align, "fused_humming_moe.py:fast_align")

    old_mul = (
        "        moe_fused_mul_sum(\n"
        '            inputs=buffers["down_output"].view(*topk_ids.shape, -1),\n'
        "            topk_weights=topk_weights,\n"
        "            topk_ids=topk_ids,\n"
        "            expert_map=expert_map,\n"
        "            outputs=output,\n"
        "            num_valid_tokens=valid_tokens,\n"
        "        )\n"
    )
    new_mul = (
        "        _fops = _get_sm120_fast_ops()\n"
        '        _mul_in = buffers["down_output"].view(*topk_ids.shape, -1)\n'
        "        if (\n"
        "            _fops is not None\n"
        "            and expert_map is None\n"
        "            and valid_tokens is None\n"
        "            and _mul_in.is_cuda\n"
        "            and _mul_in.dtype == torch.bfloat16\n"
        "            and _mul_in.is_contiguous()\n"
        "            and topk_weights.dtype == torch.float32\n"
        "            and topk_weights.is_contiguous()\n"
        "            and topk_ids.dtype == torch.int32\n"
        "            and topk_ids.is_contiguous()\n"
        "            and output.dtype == torch.bfloat16\n"
        "            and output.is_contiguous()\n"
        "            and (_mul_in.size(-1) % 8) == 0\n"
        "            and (_mul_in.size(-1) // 8) <= 256\n"
        "        ):\n"
        "            _fops.humming_mul_sum(_mul_in, topk_weights, topk_ids, output, True)\n"
        "        else:\n"
        "            moe_fused_mul_sum(\n"
        "                inputs=_mul_in,\n"
        "                topk_weights=topk_weights,\n"
        "                topk_ids=topk_ids,\n"
        "                expert_map=expert_map,\n"
        "                outputs=output,\n"
        "                num_valid_tokens=valid_tokens,\n"
        "            )\n"
    )
    return replace_once(src, old_mul, new_mul, "fused_humming_moe.py:fast_mul_sum")


def patch_zplane_m16k32_config(src: str) -> str:
    if MARKER in src:
        return src
    old = (
        "def _pick_m16k32_config(n: int, k: int, m: int) -> tuple[int, int, int]:\n"
        "    kt2 = k >> 5\n"
    )
    new = (
        f"def _pick_m16k32_config(n: int, k: int, m: int) -> tuple[int, int, int]:  # {MARKER} v6 K=3072 SM120 sweep\n"
        "    kt2 = k >> 5\n"
        "    if k == 3072:\n"
        "        if n == 9216:\n"
        "            return (1, 8, 1) if m <= 8 else (1, 8, 2)\n"
        "        if n == 18432:\n"
        "            return (1, 4, 2)\n"
        "        if n == 131072:\n"
        "            return (1, 4, 2) if m <= 8 else (1, 4, 1)\n"
        "        if n == 262144:\n"
        "            return (1, 8, 1) if m <= 4 else ((1, 8, 2) if m <= 8 else (1, 4, 2))\n"
        "        if n == 768:\n"
        "            return (12, 8, 1)\n"
        "    if k == 1536 and n == 3072:\n"
        "        return (6, 8, 2) if m <= 4 else (4, 4, 1)\n"
        "    if k == 768 and n == 3072:\n"
        "        return (1, 8, 1) if (m <= 4 or m > 8) else (1, 8, 2)\n"
    )
    return replace_once(src, old, new, "zplane_bf16_sm120.py:pick_m16k32_config")



def patch_moe_w4a8_loader(src: str) -> str:
    if MARKER in src:
        return src
    old_ext = (
        "def _ext():\n"
        "    global _EXT\n"
        "    if _EXT is None:\n"
        "        from torch.utils.cpp_extension import load\n"
    )
    new_ext = (
        f"def _ext():  # {MARKER} v7 direct AOT loader (PDL + SMEM unique_list + pf_meta_fused)\n"
        "    global _EXT\n"
        "    if _EXT is None:\n"
        "        _aot = \"/opt/vllm-moet/sm120_fast_ops/vllm_moet_nemochonk_moe_w4a8_sm120.so\"\n"
        "        if os.path.isfile(_aot):\n"
        "            import importlib.util as _ilu\n"
        "            _spec = _ilu.spec_from_file_location(\"vllm_moet_nemochonk_moe_w4a8_sm120\", _aot)\n"
        "            _mod = _ilu.module_from_spec(_spec)\n"
        "            _spec.loader.exec_module(_mod)\n"
        "            _EXT = _mod\n"
        "            return _EXT\n"
        "        from torch.utils.cpp_extension import load\n"
    )
    src = replace_once(src, old_ext, new_ext, "nemochonk_moe_w4a8_sm120.py:aot_loader")
    old_pf = "    if M <= decode_max_m and num_pairs <= 640 and num_experts <= 512:\n"
    new_pf = (
        "    if pf_depth < 0:\n"
        "        pf_depth = 0 if M <= 8 else 4\n"
        "    if M <= decode_max_m and num_pairs <= 640 and num_experts <= 512:\n"
    )
    return replace_once(src, old_pf, new_pf, "nemochonk_moe_w4a8_sm120.py:auto_pf_depth")


def patch_p2p_ar_wide_loader(src: str) -> str:
    if MARKER in src:
        return src
    old_ext = (
        "def _ext():\n"
        "    global _EXT\n"
        "    if _EXT is None:\n"
        "        from torch.utils.cpp_extension import load\n"
    )
    new_ext = (
        f"def _ext():  # {MARKER} v9 direct AOT loader (local-copy-before-wait + PDL allgather)\n"
        "    global _EXT\n"
        "    if _EXT is None:\n"
        "        _aot = \"/opt/vllm-moet/sm120_fast_ops/vllm_moet_nemochonk_p2p_ar_wide_sm120.so\"\n"
        "        if os.path.isfile(_aot):\n"
        "            import importlib.util as _ilu\n"
        "            _spec = _ilu.spec_from_file_location(\"vllm_moet_nemochonk_p2p_ar_wide_sm120\", _aot)\n"
        "            _mod = _ilu.module_from_spec(_spec)\n"
        "            _spec.loader.exec_module(_mod)\n"
        "            _EXT = _mod\n"
        "            return _EXT\n"
        "        from torch.utils.cpp_extension import load\n"
    )
    src = replace_once(src, old_ext, new_ext, "p2p_ar_wide_sm120.py:aot_loader")
    src = replace_once(
        src,
        "        slot_bytes = (2 * 1024 * 1024) if ws == 2 else (1 * 1024 * 1024)\n",
        "        slot_bytes = (36 * 1024 * 1024) if ws == 2 else (1 * 1024 * 1024)  # v18: M<=64 FP32 TP=2 P2P AG\n",
        "p2p_ar_wide_sm120.py:ag_slot_16mb",
    )
    src = replace_once(
        src,
        "        and 1 <= x.shape[0] <= 8\n"
        "        and (x.shape[1] % 8) == 0\n",
        "        and 1 <= x.shape[0] <= 64  # v16: M<=64 TP=2 P2P AG (guarded by slot_bytes)\n"
        "        and (x.shape[1] % 8) == 0\n",
        "p2p_ar_wide_sm120.py:ag_max_m64",
    )
    src = replace_once(
        src,
        "        and 1 <= x.shape[0] <= 8\n"
        "        and 1 <= x.shape[1] <= 4\n",
        "        and 1 <= x.shape[0] <= 64  # v18: TP=2 M<=64 small_f32 P2P AG\n"
        "        and 1 <= x.shape[1] <= 4\n",
        "p2p_ar_wide_sm120.py:small_f32_m64",
    )
    return src


def patch_gdp_sm120_loader(src: str) -> str:
    if MARKER in src:
        return src
    old_ext = (
        "def _ext():\n"
        "    global _EXT\n"
        "    if _EXT is None:\n"
        "        from torch.utils.cpp_extension import load\n"
    )
    new_ext = (
        f"def _ext():  # {MARKER} v9 direct AOT loader (PDL gdp_decode_fp32)\n"
        "    global _EXT\n"
        "    if _EXT is None:\n"
        "        import os as _os\n"
        "        _aot = \"/opt/vllm-moet/sm120_fast_ops/vllm_moet_nemochonk_gdp_sm120.so\"\n"
        "        if _os.path.isfile(_aot):\n"
        "            import importlib.util as _ilu\n"
        "            _spec = _ilu.spec_from_file_location(\"vllm_moet_nemochonk_gdp_sm120\", _aot)\n"
        "            _mod = _ilu.module_from_spec(_spec)\n"
        "            _spec.loader.exec_module(_mod)\n"
        "            _EXT = _mod\n"
        "            return _EXT\n"
        "        from torch.utils.cpp_extension import load\n"
    )
    return replace_once(src, old_ext, new_ext, "nemochonk_gdp_sm120.py:aot_loader")


def patch_jit_warmup_fast_bind(src: str) -> str:
    if MARKER in src:
        return src
    old_kl = (
        "def kernel_launcher(call_fn: Callable[..., Any]) -> Callable[..., Any]:\n"
        "    \"\"\"Delegate a declarative launch specification to its backend owner.\"\"\"\n"
        "    signature = inspect.signature(call_fn)\n"
        "\n"
        "    @wraps(call_fn)\n"
        "    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:\n"
        "        launch_spec = call_fn(self, *args, **kwargs)\n"
        "        if not self.bind_launch_inputs:\n"
        "            return self.launch(launch_spec, {})\n"
        "\n"
        "        bound = signature.bind(self, *args, **kwargs)\n"
        "        bound.apply_defaults()\n"
        "        inputs = {\n"
        "            name: value for name, value in bound.arguments.items() if name != \"self\"\n"
        "        }\n"
        "        return self.launch(launch_spec, inputs)\n"
        "\n"
        "    return wrapper\n"
    )
    new_kl = (
        f"def kernel_launcher(call_fn: Callable[..., Any]) -> Callable[..., Any]:  # {MARKER} v9 fast arg bind\n"
        "    \"\"\"Delegate a declarative launch specification to its backend owner.\"\"\"\n"
        "    signature = inspect.signature(call_fn)\n"
        "    _params = list(signature.parameters.values())[1:]\n"
        "    _simple = all(p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.KEYWORD_ONLY) for p in _params)\n"
        "    _pnames = tuple(p.name for p in _params)\n"
        "    _pdefs = tuple((p.name, p.default) for p in _params if p.default is not inspect.Parameter.empty)\n"
        "\n"
        "    @wraps(call_fn)\n"
        "    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:\n"
        "        launch_spec = call_fn(self, *args, **kwargs)\n"
        "        if not self.bind_launch_inputs:\n"
        "            return self.launch(launch_spec, {})\n"
        "\n"
        "        if _simple:\n"
        "            inputs = dict(zip(_pnames, args))\n"
        "            if kwargs:\n"
        "                inputs.update(kwargs)\n"
        "            for _dn, _dv in _pdefs:\n"
        "                if _dn not in inputs:\n"
        "                    inputs[_dn] = _dv\n"
        "            return self.launch(launch_spec, inputs)\n"
        "        bound = signature.bind(self, *args, **kwargs)\n"
        "        bound.apply_defaults()\n"
        "        inputs = {\n"
        "            name: value for name, value in bound.arguments.items() if name != \"self\"\n"
        "        }\n"
        "        return self.launch(launch_spec, inputs)\n"
        "\n"
        "    return wrapper\n"
    )
    return replace_once(src, old_kl, new_kl, "jit_warmup.py:fast_bind")


def patch_gdn_attn_skip_empty_fill(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "            spec_indices = self.spec_state_indices_tensor[:batch_size]\n"
        "            spec_indices[m.num_spec_decodes :].fill_(NULL_BLOCK_ID)\n",
        f"            spec_indices = self.spec_state_indices_tensor[:batch_size]  # {MARKER} v9 skip empty fill\n"
        "            if m.num_spec_decodes < batch_size:\n"
        "                spec_indices[m.num_spec_decodes :].fill_(NULL_BLOCK_ID)\n",
        "gdn_attn.py:skip_empty_spec_fill",
    )
    src = replace_once(
        src,
        "            non_spec_indices = self.non_spec_state_indices_tensor[:batch_size]\n"
        "            non_spec_indices[m.num_decodes :].fill_(NULL_BLOCK_ID)\n",
        "            non_spec_indices = self.non_spec_state_indices_tensor[:batch_size]\n"
        "            if m.num_decodes < batch_size:\n"
        "                non_spec_indices[m.num_decodes :].fill_(NULL_BLOCK_ID)\n",
        "gdn_attn.py:skip_empty_nonspec_fill",
    )
    return src


def patch_moe_pdl(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "    BITONIC: tl.constexpr,\n"
        "    HAS_PADDING: tl.constexpr,\n"
        ") -> None:\n"
        "    row = tl.program_id(0).to(tl.int64)\n"
        "    row_ptr = logits_ptr + row * logits_stride\n"
        "    cols = tl.arange(0, BLOCK_E)\n"
        "    col_mask = cols < NUM_EXPERTS\n"
        "    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0)\n"
        "    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0)\n",
        f"    BITONIC: tl.constexpr,  # {MARKER} v13 PDL\n"
        "    HAS_PADDING: tl.constexpr,\n"
        "    launch_pdl: tl.constexpr = False,\n"
        ") -> None:\n"
        "    row = tl.program_id(0).to(tl.int64)\n"
        "    row_ptr = logits_ptr + row * logits_stride\n"
        "    cols = tl.arange(0, BLOCK_E)\n"
        "    col_mask = cols < NUM_EXPERTS\n"
        "    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_wait()\n"
        "    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0)\n",
        "moe.py:topk_pdl_wait",
    )
    src = replace_once(
        src,
        "    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)\n"
        "    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)\n",
        "    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)\n"
        "    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n",
        "moe.py:topk_pdl_launch_dep",
    )
    src = replace_once(
        src,
        "            HAS_PADDING=is_padding is not None,\n"
        "            num_warps=num_warps,\n",
        "            HAS_PADDING=is_padding is not None,\n"
        "            launch_pdl=(num_tokens <= 16),\n"
        "            num_warps=num_warps,\n",
        "moe.py:topk_pdl_call",
    )
    return src


def patch_indexer_pdl(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "    TOPK_TOKENS: tl.constexpr,\n"
        "    TOPK_CLEAR_BLOCK_SIZE: tl.constexpr,\n"
        ") -> None:\n"
        "    token = tl.program_id(0).to(tl.int64)\n"
        "    head = tl.program_id(1).to(tl.int64)\n",
        f"    TOPK_TOKENS: tl.constexpr,  # {MARKER} v13 PDL\n"
        "    TOPK_CLEAR_BLOCK_SIZE: tl.constexpr,\n"
        "    launch_pdl: tl.constexpr = False,\n"
        ") -> None:\n"
        "    token = tl.program_id(0).to(tl.int64)\n"
        "    head = tl.program_id(1).to(tl.int64)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_wait()\n",
        "indexer.py:q_quant_pdl_wait",
    )
    src = replace_once(
        src,
        "        for start in tl.static_range(0, TOPK_TOKENS, TOPK_CLEAR_BLOCK_SIZE):\n"
        "            t_offs = start + tl.arange(0, TOPK_CLEAR_BLOCK_SIZE)\n"
        "            tl.store(topk_row + t_offs, neg_one, mask=t_offs < TOPK_TOKENS)\n",
        "        for start in tl.static_range(0, TOPK_TOKENS, TOPK_CLEAR_BLOCK_SIZE):\n"
        "            t_offs = start + tl.arange(0, TOPK_CLEAR_BLOCK_SIZE)\n"
        "            tl.store(topk_row + t_offs, neg_one, mask=t_offs < TOPK_TOKENS)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n",
        "indexer.py:q_quant_pdl_dep",
    )
    src = replace_once(
        src,
        "        TOPK_CLEAR_BLOCK_SIZE=256,\n"
        "        num_warps=1,\n",
        "        TOPK_CLEAR_BLOCK_SIZE=256,\n"
        "        launch_pdl=(num_tokens <= 16),\n"
        "        num_warps=1,\n",
        "indexer.py:q_quant_pdl_call",
    )
    src = replace_once(
        src,
        "    FP8_MAX: tl.constexpr,\n"
        "    USE_FNUZ: tl.constexpr,\n"
        ") -> None:\n"
        "    tok_idx = tl.program_id(0).to(tl.int64)\n"
        "    slot_idx = tl.load(\n"
        "        slot_mapping_ptr + tok_idx, mask=tok_idx < num_cache_tokens, other=-1\n"
        "    )\n"
        "    if slot_idx < 0:\n"
        "        return\n"
        "\n"
        "    index_k_block = tl.arange(0, INDEX_K_BLOCK_SIZE)\n"
        "    index_k_mask = index_k_block < INDEX_K_DIM\n"
        "    index_k = tl.load(\n"
        "        index_k_ptr + tok_idx * index_k_stride + index_k_block,\n"
        "        mask=index_k_mask,\n"
        "        other=0.0,\n"
        "    ).to(tl.float32)\n"
        "    index_k_w = tl.load(layer_norm_w_ptr + index_k_block, mask=index_k_mask).to(\n"
        "        tl.float32\n"
        "    )\n"
        "    index_k_b = tl.load(layer_norm_b_ptr + index_k_block, mask=index_k_mask).to(\n"
        "        tl.float32\n"
        "    )\n",
        "    FP8_MAX: tl.constexpr,\n"
        "    USE_FNUZ: tl.constexpr,\n"
        "    launch_pdl: tl.constexpr = False,\n"
        ") -> None:\n"
        "    tok_idx = tl.program_id(0).to(tl.int64)\n"
        "    index_k_block = tl.arange(0, INDEX_K_BLOCK_SIZE)\n"
        "    index_k_mask = index_k_block < INDEX_K_DIM\n"
        "    index_k_w = tl.load(layer_norm_w_ptr + index_k_block, mask=index_k_mask).to(\n"
        "        tl.float32\n"
        "    )\n"
        "    index_k_b = tl.load(layer_norm_b_ptr + index_k_block, mask=index_k_mask).to(\n"
        "        tl.float32\n"
        "    )\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_wait()\n"
        "    slot_idx = tl.load(\n"
        "        slot_mapping_ptr + tok_idx, mask=tok_idx < num_cache_tokens, other=-1\n"
        "    )\n"
        "    if slot_idx < 0:\n"
        "        if launch_pdl:\n"
        "            tl.extra.cuda.gdc_launch_dependents()\n"
        "        return\n"
        "\n"
        "    index_k = tl.load(\n"
        "        index_k_ptr + tok_idx * index_k_stride + index_k_block,\n"
        "        mask=index_k_mask,\n"
        "        other=0.0,\n"
        "    ).to(tl.float32)\n",
        "indexer.py:k_norm_pdl_wait",
    )
    src = replace_once(
        src,
        "        FP8_MAX,\n"
        "        USE_FNUZ,\n"
        "    )\n",
        "        FP8_MAX,\n"
        "        USE_FNUZ,\n"
        "    )\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n",
        "indexer.py:k_norm_pdl_dep",
    )
    src = replace_once(
        src,
        "        USE_FNUZ=current_platform.is_fp8_fnuz(),\n"
        "        num_warps=1,\n",
        "        USE_FNUZ=current_platform.is_fp8_fnuz(),\n"
        "        launch_pdl=(num_tokens <= 16),\n"
        "        num_warps=1,\n",
        "indexer.py:k_norm_pdl_call",
    )
    return src


def patch_sparse_mqa_cache_pdl(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "    HEAD_SIZE: tl.constexpr,\n"
        "    GROUP: tl.constexpr,\n"
        "    ROW_BYTES: tl.constexpr,\n"
        ") -> None:\n"
        "    token = tl.program_id(0).to(tl.int64)\n"
        "    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)\n"
        "    if slot < 0:\n"
        "        return\n",
        f"    HEAD_SIZE: tl.constexpr,  # {MARKER} v13 PDL\n"
        "    GROUP: tl.constexpr,\n"
        "    ROW_BYTES: tl.constexpr,\n"
        "    launch_pdl: tl.constexpr = False,\n"
        ") -> None:\n"
        "    token = tl.program_id(0).to(tl.int64)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_wait()\n"
        "    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)\n"
        "    if slot < 0:\n"
        "        if launch_pdl:\n"
        "            tl.extra.cuda.gdc_launch_dependents()\n"
        "        return\n",
        "sparse_mqa_fp8_cache.py:pdl_wait",
    )
    src = replace_once(
        src,
        "            tl.store(scales + part * (HEAD_SIZE // GROUP) + group, scale)\n",
        "            tl.store(scales + part * (HEAD_SIZE // GROUP) + group, scale)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n",
        "sparse_mqa_fp8_cache.py:pdl_dep",
    )
    src = replace_once(
        src,
        "        ROW_BYTES=FP8_ROW_BYTES,\n"
        "        num_warps=1,\n",
        "        ROW_BYTES=FP8_ROW_BYTES,\n"
        "        launch_pdl=(num_tokens <= 16),\n"
        "        num_warps=1,\n",
        "sparse_mqa_fp8_cache.py:pdl_call",
    )
    return src


def patch_sparse_mqa_triton_pdl(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "    GROUP_SIZE: tl.constexpr,\n"
        "    HAS_TOPK_LENGTH: tl.constexpr,\n"
        "    LOGE2_VAL: tl.constexpr,\n"
        ") -> None:\n"
        "    cur_q = tl.program_id(0).to(tl.int64)\n"
        "    cur_head_group = tl.program_id(1)\n"
        "    split_id = tl.program_id(2)\n",
        f"    GROUP_SIZE: tl.constexpr,  # {MARKER} v13 PDL\n"
        "    HAS_TOPK_LENGTH: tl.constexpr,\n"
        "    LOGE2_VAL: tl.constexpr,\n"
        "    launch_pdl: tl.constexpr = False,\n"
        ") -> None:\n"
        "    cur_q = tl.program_id(0).to(tl.int64)\n"
        "    cur_head_group = tl.program_id(1)\n"
        "    split_id = tl.program_id(2)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_wait()\n",
        "sparse_mqa_triton.py:split_pdl_wait",
    )
    src = replace_once(
        src,
        "    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)\n"
        "    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)\n"
        "\n"
        "\n"
        "@triton.jit(do_not_specialize=[\"h_q\"])\n"
        "def _sparse_mqa_merge_kernel(",
        "    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)\n"
        "    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n"
        "\n"
        "\n"
        "@triton.jit(do_not_specialize=[\"h_q\"])\n"
        "def _sparse_mqa_merge_kernel(",
        "sparse_mqa_triton.py:split_pdl_dep",
    )
    src = replace_once(
        src,
        "    NUM_KV_SPLITS: tl.constexpr,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    BLOCK_DV_TILE: tl.constexpr,\n"
        ") -> None:\n"
        "    cur_q = tl.program_id(0).to(tl.int64)\n",
        "    NUM_KV_SPLITS: tl.constexpr,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    BLOCK_DV_TILE: tl.constexpr,\n"
        "    launch_pdl: tl.constexpr = False,\n"
        ") -> None:\n"
        "    cur_q = tl.program_id(0).to(tl.int64)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_wait()\n",
        "sparse_mqa_triton.py:merge_pdl_wait",
    )
    src = replace_once(
        src,
        "        lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head\n"
        "        tl.store(lse_ptr + lse_off, lse, mask=mask_h)\n"
        "        tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)\n",
        "        lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head\n"
        "        tl.store(lse_ptr + lse_off, lse, mask=mask_h)\n"
        "        tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n",
        "sparse_mqa_triton.py:merge_pdl_dep",
    )
    src = replace_once(
        src,
        "            GROUP_SIZE=_GROUP_SIZE,\n"
        "            HAS_TOPK_LENGTH=has_topk_length,\n"
        "            LOGE2_VAL=LOGE2,\n"
        "            num_warps=num_warps,\n",
        "            GROUP_SIZE=_GROUP_SIZE,\n"
        "            HAS_TOPK_LENGTH=has_topk_length,\n"
        "            LOGE2_VAL=LOGE2,\n"
        "            launch_pdl=(s_q <= 16),\n"
        "            num_warps=num_warps,\n",
        "sparse_mqa_triton.py:split_pdl_call",
    )
    src = replace_once(
        src,
        "        BLOCK_DV_TILE=_MERGE_BLOCK_DV,\n"
        "        num_warps=4,\n",
        "        BLOCK_DV_TILE=_MERGE_BLOCK_DV,\n"
        "        launch_pdl=(s_q <= 16),\n"
        "        num_warps=4,\n",
        "sparse_mqa_triton.py:merge_pdl_call",
    )
    return src



def patch_b12x_splitk_reduce(src: str) -> str:
    if MARKER in src:
        return src
    old_call = """                if slices > 1:
                    self.programs["reduce"](
                        make_ptr(
                            cutlass.Float32,
                            target.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        make_ptr(
                            cutlass.BFloat16,
                            out.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        m,
                        current_cuda_stream(),
                    )"""
    new_call = f"""                if slices in (2, 4, 8) and (q.out_features & 3) == 0 and out.dtype == torch.bfloat16 and out.is_contiguous():  # {MARKER} v16 vec4/vec8 PDL reduce
                    import sys as _sys
                    if "/opt/vllm-moet/sm120_fast_ops" not in _sys.path:
                        _sys.path.insert(0, "/opt/vllm-moet/sm120_fast_ops")
                    import sm120_fast_ops as _fops
                    _fops.splitk_reduce_f32_to_bf16(target, out, m, q.out_features, slices, m <= 16)
                elif slices > 1:
                    self.programs["reduce"](
                        make_ptr(
                            cutlass.Float32,
                            target.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        make_ptr(
                            cutlass.BFloat16,
                            out.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        m,
                        current_cuda_stream(),
                    )"""
    src = replace_once(src, old_call, new_call, "b12x:_preparation.py:vec48_pdl_reduce")
    src = replace_once(
        src,
        "                dense._DenseGemmPolicy(True, True, False, slices, False, False),\n",
        "                dense._DenseGemmPolicy(True, True, False, slices, False, False, query.num_tokens <= 16),  # v16: M<=16 A16 PDL\n",
        "b12x:_preparation.py:a16_pdl_policy",
    )
    return src



def patch_b12x_dense_gemm_pdl(src: str) -> str:
    if MARKER in src:
        return src
    src = replace_once(
        src,
        "class _DenseGemmPolicy:\n"
        "    single_work_tile_per_cta: bool\n"
        "    direct_one_m_tile_scheduler: bool\n"
        "    use_m1_non_tma: bool\n"
        "    split_k_slices: int\n"
        "    split_k_atomic_bf16: bool\n"
        "    large_m_unroll: bool\n",
        "class _DenseGemmPolicy:\n"
        "    single_work_tile_per_cta: bool\n"
        "    direct_one_m_tile_scheduler: bool\n"
        "    use_m1_non_tma: bool\n"
        "    split_k_slices: int\n"
        "    split_k_atomic_bf16: bool\n"
        "    large_m_unroll: bool\n"
        "    use_pdl: bool = False\n",
        "dense_gemm.py:policy_use_pdl",
    )
    src = replace_once(
        src,
        "        large_m_unroll: bool = False,\n",
        "        large_m_unroll: bool = False,\n"
        "        use_pdl: bool = False,\n",
        "dense_gemm.py:init_arg_use_pdl",
    )
    src = replace_once(
        src,
        "        self.large_m_unroll = large_m_unroll\n",
        "        self.large_m_unroll = large_m_unroll\n"
        "        self.use_pdl = use_pdl\n",
        "dense_gemm.py:init_attr_use_pdl",
    )
    assert src.count("            large_m_unroll=policy.large_m_unroll,\n") == 6, f"expected 6, got {src.count('            large_m_unroll=policy.large_m_unroll,\n')}"
    src = src.replace(
        "            large_m_unroll=policy.large_m_unroll,\n",
        "            large_m_unroll=policy.large_m_unroll,\n"
        "            use_pdl=policy.use_pdl,\n",
    )
    src = replace_once(
        src,
        "        ).launch(\n"
        "            grid=grid,\n"
        "            block=[self.threads_per_cta, 1, 1],\n"
        "            cluster=[1, 1, 1],\n"
        "            stream=stream,\n"
        "        )\n",
        f"        ).launch(  # {MARKER} v16 M<=16 A16 PDL\n"
        "            grid=grid,\n"
        "            block=[self.threads_per_cta, 1, 1],\n"
        "            cluster=[1, 1, 1],\n"
        "            stream=stream,\n"
        "            use_pdl=cutlass.const_expr(self.use_pdl),\n"
        "        )\n",
        "dense_gemm.py:a16_launch_pdl",
    )
    # v20 TMA-B Weight Prefetch PDL:
    # Issue tma_atom_b (static weights B) BEFORE griddepcontrol_wait(), then wait for predecessor before loading A!
    src = replace_once(
        src,
        "                        if cutlass.const_expr(self.fused_quant_a and self.b_tile_major):\n"
        "                            # Start the large weight transfer before synchronous\n"
        "                            # A quantization. SFB stays below as a post-fence\n"
        "                            # doorbell because TMA producer_commit is a no-op.\n"
        "                            cute.copy(\n"
        "                                tma_atom_b,\n"
        "                                tBgB_k,\n"
        "                                tBsB_pipe,\n"
        "                                tma_bar_ptr=mainloop_pipeline.producer_get_barrier(\n"
        "                                    mainloop_producer_state\n"
        "                                ),\n"
        "                                cache_policy=Int64(0x12F0000000000000),\n"
        "                            )\n",
        "                        if cutlass.const_expr((self.fused_quant_a and self.b_tile_major) or (self.use_pdl and self.a16 and not self.a16_block)):\n"
        "                            # v20: Start cold weight B TMA transfer BEFORE griddepcontrol_wait() / A load!\n"
        "                            cute.copy(\n"
        "                                tma_atom_b,\n"
        "                                tBgB_k,\n"
        "                                tBsB_pipe,\n"
        "                                tma_bar_ptr=mainloop_pipeline.producer_get_barrier(\n"
        "                                    mainloop_producer_state\n"
        "                                ),\n"
        "                                cache_policy=Int64(0x12F0000000000000),\n"
        "                            )\n"
        "                        if cutlass.const_expr(self.use_pdl):\n"
        "                            if k_tile_global == k_tile_start:\n"
        "                                cute.arch.griddepcontrol_wait()\n",
        "dense_gemm.py:v20_tma_b_prefetch_pdl",
    )
    src = replace_once(
        src,
        "                        if cutlass.const_expr(\n"
        "                            not (self.fused_quant_a and self.b_tile_major)\n"
        "                        ):\n",
        "                        if cutlass.const_expr(\n"
        "                            not (self.fused_quant_a and self.b_tile_major)\n"
        "                            and not (self.use_pdl and self.a16 and not self.a16_block)\n"
        "                        ):\n",
        "dense_gemm.py:v20_skip_dup_tma_b",
    )
    src = replace_once(
        src,
        "                    if has_multi_epi_store and cutlass.const_expr(\n"
        "                        self.split_k_slices == 1\n"
        "                    ):\n"
        "                        tma_store_pipeline.producer_tail()\n"
        "\n"
        "        elif warp_idx == self.tma_load_warp_id:\n",
        "                    if has_multi_epi_store and cutlass.const_expr(\n"
        "                        self.split_k_slices == 1\n"
        "                    ):\n"
        "                        tma_store_pipeline.producer_tail()\n"
        "            if cutlass.const_expr(self.use_pdl):\n"
        "                cute.arch.griddepcontrol_launch_dependents()\n"
        "\n"
        "        elif warp_idx == self.tma_load_warp_id:\n",
        "dense_gemm.py:a16_gdc_launch_dep",
    )
    src = replace_once(
        src,
        '        compile_spec=KernelCompileSpec.from_key(\n'
        '            "gemm.dense_fused_quant_a", 4, compile_key\n'
        '        ),\n',
        '        compile_spec=KernelCompileSpec.from_key(\n'
        '            "gemm.dense_fused_quant_a", 7, compile_key\n'
        '        ),\n',
        "dense_gemm.py:bump_fused_quant_a_ver",
    )
    src = replace_once(
        src,
        '        compile_spec=KernelCompileSpec.from_key("gemm.dense", 4, compile_key),\n',
        '        compile_spec=KernelCompileSpec.from_key("gemm.dense", 7, compile_key),\n',
        "dense_gemm.py:bump_dense_ver",
    )
    return src


def patch_parallel_state_p2p_ag(src: str) -> str:
    if MARKER in src:
        return src
    old = (
        "    if not (x.is_cuda and x.ndim == 2 and (dim == -1 or dim == 1) and 1 <= x.shape[0] <= 8):\n"
        "        return None\n"
        "    import os, sys\n"
        "    if os.environ.get(\"VLLM_MOET_P2P_AR\", \"0\") != \"1\" or os.environ.get(\"VLLM_MOET_P2P_AR_WIDE\", \"0\") != \"1\":\n"
        "        return None\n"
        "    for d in (\"/opt/vllm-moet/nemochonk_sm120/p2p_ar_wide\", \"/workspace/vllm-moet/tools/nemochonk_sm120/p2p_ar_wide\"):\n"
        "        if os.path.isdir(d) and d not in sys.path:\n"
        "            sys.path.insert(0, d)\n"
        "    try:\n"
        "        import p2p_ar_wide_sm120 as _wm\n"
        "        max_ag_bytes = (2 * 1024 * 1024) if group.world_size == 2 else (1024 * 1024)\n"
        "        if x.dtype == torch.float32 and x.shape[1] <= 4:\n"
        "            return _wm.try_allgather_small_f32(x, dim)\n"
    )
    new = (
        f"    _max_m = 64 if group.world_size == 2 else 8  # {MARKER} v17: TP=2 M<=64 16MiB P2P AG (kills 1.46ms NCCL Ring!)\n"
        "    if not (x.is_cuda and x.ndim == 2 and (dim == -1 or dim == 1) and 1 <= x.shape[0] <= _max_m):\n"
        "        return None\n"
        "    import os, sys\n"
        "    if os.environ.get(\"VLLM_MOET_P2P_AR\", \"0\") != \"1\" or os.environ.get(\"VLLM_MOET_P2P_AR_WIDE\", \"0\") != \"1\":\n"
        "        return None\n"
        "    for d in (\"/opt/vllm-moet/nemochonk_sm120/p2p_ar_wide\", \"/workspace/vllm-moet/tools/nemochonk_sm120/p2p_ar_wide\"):\n"
        "        if os.path.isdir(d) and d not in sys.path:\n"
        "            sys.path.insert(0, d)\n"
        "    try:\n"
        "        import p2p_ar_wide_sm120 as _wm\n"
        "        max_ag_bytes = (36 * 1024 * 1024) if group.world_size == 2 else (1024 * 1024)\n"
        "        if x.dtype == torch.float32 and x.shape[1] <= 4 and (x.shape[0] <= 64 if group.world_size == 2 else x.shape[0] <= 8):\n"
        "            return _wm.try_allgather_small_f32(x, dim)\n"
    )
    return replace_once(src, old, new, "parallel_state.py:tp2_p2p_ag_16mb")



def patch_wide_residual_pdl(src: str) -> str:
    if MARKER in src:
        return src
    return replace_once(
        src,
        "        launch_pdl=current_platform.is_arch_support_pdl(),\n",
        f"        launch_pdl=current_platform.is_arch_support_pdl(),  # {MARKER} v20: restored PDL\n",
        "wide_residual.py:pdl_m16",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    targets = [
        (args.root / "model_executor/kernels/linear/__init__.py", patch_linear_init),
        (args.root / "config/speculative.py", patch_speculative_config),
        (args.root / "v1/worker/gpu/spec_decode/eagle/config.py", patch_eagle_config),
        (args.root / "v1/worker/gpu/spec_decode/gemma4/config.py", patch_gemma4_config),
        (args.root / "model_executor/layers/quantization/online/lm_head.py", patch_lm_head),
        (args.root / "v1/worker/gpu/spec_decode/eagle/utils.py", patch_eagle_utils),
        (args.root / "model_executor/layers/logits_processor.py", patch_logits_processor),
        (args.root / "models/mistral/mistral_large5/nvidia/routed_moe_overlap.py", patch_routed_moe_overlap),
        (args.root / "models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py", patch_mxfp4_routed_experts),
        (args.root / "models/mistral/mistral_large5/nvidia/gdp.py", patch_gdp),
        (args.root / "model_executor/layers/layernorm.py", patch_layernorm),
        (args.root / "third_party/flash_linear_attention/ops/layernorm_guard.py", patch_layernorm_guard),
        (args.root.parent / "flashinfer/experimental/b12x/gemm/blockscaled/_tuning.py", patch_b12x_tuning),
        (args.root / "model_executor/layers/linear.py", patch_linear_zplane_m16k32),
        (args.root / "model_executor/layers/fused_moe/experts/fused_humming_moe.py", patch_fused_humming_moe),
        (Path("/opt/vllm-moet/sm120_zplane/zplane_bf16_sm120.py"), patch_zplane_m16k32_config),
        (Path("/opt/vllm-moet/nemochonk_sm120/moe_w4a8/nemochonk_moe_w4a8_sm120.py"), patch_moe_w4a8_loader),
        (Path("/opt/vllm-moet/nemochonk_sm120/p2p_ar_wide/p2p_ar_wide_sm120.py"), patch_p2p_ar_wide_loader),
        (Path("/opt/vllm-moet/nemochonk_sm120/gdp/nemochonk_gdp_sm120.py"), patch_gdp_sm120_loader),
        (args.root / "model_executor/warmup/jit_warmup.py", patch_jit_warmup_fast_bind),
        (args.root / "v1/attention/backends/gdn_attn.py", patch_gdn_attn_skip_empty_fill),
        (args.root / "models/mistral/mistral_large5/nvidia/moe.py", patch_moe_pdl),
        (args.root / "models/mistral/mistral_large5/nvidia/indexer.py", patch_indexer_pdl),
        (args.root / "models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py", patch_sparse_mqa_cache_pdl),
        (args.root / "models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py", patch_sparse_mqa_triton_pdl),
        (args.root.parent / "flashinfer/experimental/b12x/gemm/blockscaled/_preparation.py", patch_b12x_splitk_reduce),
        (args.root.parent / "flashinfer/experimental/b12x/_lib/dense_gemm.py", patch_b12x_dense_gemm_pdl),
        (args.root / "distributed/parallel_state.py", patch_parallel_state_p2p_ag),
        (args.root / "models/mistral/mistral_large5/nvidia/wide_residual.py", patch_wide_residual_pdl),
    ]
    for path, fn in targets:
        src = path.read_text()
        if args.check:
            assert MARKER in src, f"MISSING MARKER in {path}"
            print(f"[CHECK OK] {path}")
        else:
            new_src = fn(src)
            path.write_text(new_src)
            print(f"[PATCHED]  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
