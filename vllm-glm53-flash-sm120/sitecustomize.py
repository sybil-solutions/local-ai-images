"""Production runtime hooks for GLM-5.3-Flash on 2x RTX PRO 6000 Blackwell (SM120).

All hooks are controlled by environment variables:
1. LMCACHE_MIN_CHECKPOINT_TOKENS (int, default 0):
   Bypass external LMCache ZMQ lookup/store for short prompts (< threshold).
2. SERO_KDA_GATE_OVERLAP_FULL_CG (0/1) & SERO_KDA_FULL_SIDE_OVERLAP (0/1):
   Allow KDA side-stream overlap inside monolithic FULL CUDA graphs and move
   in_proj_bfa + f_b_proj onto the side stream alongside g_a_proj + g_b_proj
   (100% bitwise identical).
3. SERO_CSF_PREFETCH_W4A4_MIN_TOKENS (int, default 0):
   Optional side-stream all-expert CSF scale prefetch (keep 0 under 300W cap).
4. SERO_MHC_OPT_SM120 (0/1):
   Enable b12x mHC decode split-K (source_splits=8, tile_n=3, bf16x2=True)
   selectively for 48 <= tokens < 256 on hidden=4096 (proven -23.6% at M=96,
   -8% at M=64, zero regression at M<=32; 100% numerically lossless).
5. SERO_MTP_NVFP4_DRAFT_HEAD (0/1):
   Build an independent NVFP4 W4A16 draft-only LM head for MTP from the
   MXFP8 target LM head during load (target verifier LM head remains 100%
   untouched MXFP8; cuts 3x MTP LM head calls from ~208 us to ~115-123 us).
6. SERO_MTP_VOCAB_PARALLEL_DRAFT (0/1):
   Wire vLLM's built-in vocab_parallel.VPDraftCache into MTPSpeculator so
   draft sampling runs per vocab shard + tiny [rows, 6] reduce instead of
   3x full-vocab [rows, 154880] NCCL AllGathers (exact same Gumbel draws and
   standard rejection verification; halves draft_logits VRAM).
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys

_LMCACHE_MIN_TOKENS = int(os.environ.get("LMCACHE_MIN_CHECKPOINT_TOKENS", "0") or "0")
_KDA_GATE_FULL_CG = os.environ.get("SERO_KDA_GATE_OVERLAP_FULL_CG", "0") == "1"
_KDA_FULL_SIDE = os.environ.get("SERO_KDA_FULL_SIDE_OVERLAP", "0") == "1"
_CSF_PREFETCH_MIN_M = int(os.environ.get("SERO_CSF_PREFETCH_W4A4_MIN_TOKENS", "0") or "0")
_MHC_OPT_SM120 = os.environ.get("SERO_MHC_OPT_SM120", "0") == "1"
_MTP_NVFP4_DRAFT_HEAD = os.environ.get("SERO_MTP_NVFP4_DRAFT_HEAD", "0") == "1"
_MTP_VP_DRAFT = os.environ.get("SERO_MTP_VOCAB_PARALLEL_DRAFT", "0") == "1"
_KDA_COMMIT_ASYNC = os.environ.get("SERO_KDA_COMMIT_ASYNC", "0") == "1"
_KDA_COMMIT_MAX_REQS = int(os.environ.get("SERO_KDA_COMMIT_ASYNC_MAX_REQS", "8") or "8")
_ALLOW_ALIGNED_RECOVERSSM = os.environ.get("SERO_ALLOW_ALIGNED_RECOVERSSM", "0") == "1"
_BYPASS_BOUNDARY_RESERVE = os.environ.get("SERO_LMCACHE_BYPASS_BOUNDARY_RESERVE", "0") == "1"


def _log(msg: str) -> None:
    print(f"[sero-hook] {msg}", file=sys.stderr, flush=True)


def _in_breakable_capture() -> bool:
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        return BreakableCUDAGraphCapture.current() is not None
    except Exception:
        return False


def _patch_lmcache(mod) -> None:
    cls = getattr(mod, "CheckpointSchedulerBridge", None)
    if cls is None or getattr(cls, "_sero_min_tokens_patched", False):
        return
    orig_handles = cls.handles

    def _handles(self, request) -> bool:
        if getattr(request, "num_tokens", 0) < _LMCACHE_MIN_TOKENS:
            return False
        return orig_handles(self, request)

    cls.handles = _handles
    cls._sero_min_tokens_patched = True
    _log(f"Patched CheckpointSchedulerBridge.handles (LMCACHE_MIN_CHECKPOINT_TOKENS={_LMCACHE_MIN_TOKENS})")


def _patch_kda(mod) -> None:
    if getattr(mod, "_sero_kda_patched", False):
        return
    import torch
    from einops import rearrange
    from vllm.v1.worker.workspace import current_workspace_manager, use_preallocated_workspace

    orig_allowed = getattr(mod, "_gate_overlap_allowed", None)
    if orig_allowed is not None:

        def _gate_overlap_allowed() -> bool:
            if not getattr(mod, "_GATE_SIDE_STREAM", True):
                return False
            return not _in_breakable_capture()

        mod._gate_overlap_allowed = _gate_overlap_allowed

    if _KDA_FULL_SIDE:
        cls = getattr(mod, "Glm5NextLinearAttention", None)
        if cls is not None:
            orig_proj_ws = cls._projection_workspaces
            orig_fwd_ovl = cls._forward_gate_overlap
            gate_stream_fn = mod._gate_stream

            def _projection_workspaces(self, num_tokens: int):
                if not getattr(self, "split_input_projection", False):
                    return orig_proj_ws(self, num_tokens)

                def size(projection) -> int:
                    report = getattr(
                        getattr(projection, "quant_method", None),
                        "get_workspace_size",
                        None,
                    )
                    return 0 if report is None else report(projection, num_tokens)

                side_bytes = max(
                    size(self.g_a_proj),
                    size(self.g_b_proj),
                    size(self.in_proj_bfa),
                    size(self.f_b_proj),
                )
                main_bytes = size(self.in_proj_qkv)
                if not (side_bytes or main_bytes):
                    return None, None
                return current_workspace_manager().get_simultaneous(
                    ((side_bytes,), torch.uint8), ((main_bytes,), torch.uint8)
                )

            def _forward_gate_overlap(self, hidden_states, gate_workspace, main_workspace):
                if not getattr(self, "split_input_projection", False):
                    return orig_fwd_ovl(self, hidden_states, gate_workspace, main_workspace)
                main = torch.cuda.current_stream(hidden_states.device)
                side = gate_stream_fn(hidden_states.device)
                side.wait_stream(main)
                hidden_states.record_stream(side)
                with torch.cuda.stream(side), use_preallocated_workspace(gate_workspace):
                    g_a_states = self.g_a_proj(hidden_states)[0]
                    g_a_states.record_stream(side)
                    g_proj_states = self.g_b_proj(g_a_states)[0]
                    projected_bfa = self.in_proj_bfa(hidden_states)[0]
                    projected_bfa.record_stream(side)
                    beta, f_a = projected_bfa.split(
                        [self.local_num_heads, self.head_dim], dim=-1
                    )
                    f_a.record_stream(side)
                    g1 = self.f_b_proj(f_a)[0]
                with use_preallocated_workspace(main_workspace):
                    mixed_qkv = self.in_proj_qkv(hidden_states)[0]
                main.wait_stream(side)
                for t in (g_proj_states, beta, g1):
                    t.record_stream(main)
                beta = beta.unsqueeze(0)
                g1 = rearrange(g1, "n (h d) -> 1 n h d", d=self.head_dim)
                g2 = rearrange(g_proj_states, "... (h d) -> ... h d", d=self.head_dim)
                core_attn_out = self._core_attn_buffer(g1)
                self._forward(
                    mixed_qkv=mixed_qkv,
                    g1=g1,
                    g2=g2,
                    beta=beta,
                    core_attn_out=core_attn_out,
                )
                del mixed_qkv, g1, g2, beta, g_proj_states, f_a, projected_bfa, g_a_states
                core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
                return self.o_proj(core_attn_out)[0]

            cls._projection_workspaces = _projection_workspaces
            cls._forward_gate_overlap = _forward_gate_overlap
            _log("Patched Glm5NextLinearAttention for FULL side-stream overlap (g_a+g_b+in_proj_bfa+f_b || in_proj_qkv)")

    mod._sero_kda_patched = True
    _log(f"Patched KDA _gate_overlap_allowed (full_cg={_KDA_GATE_FULL_CG}, full_side={_KDA_FULL_SIDE})")


def _patch_nvfp4_csf(mod) -> None:
    if getattr(mod, "_sero_csf_patched", False):
        return
    cls = getattr(mod, "Nvfp4CsfMoEMethod", None)
    if cls is None:
        return
    import torch

    orig_process = cls.process_weights_after_loading
    forward_token = mod._forward_token
    is_capturing = mod._is_current_stream_capturing

    def _process_weights_after_loading(self, layer):
        orig_process(self, layer)
        if not self.use_a16:
            self.moe_done = torch.cuda.Event()
            self.scales_ready = torch.cuda.Event()
            self.owner.scale_layers[self.layer_index] = self

    def _prefetches_all_experts(self, x: torch.Tensor, topk_ids: torch.Tensor) -> bool:
        num_tokens = int(x.shape[0])
        if num_tokens < _CSF_PREFETCH_MIN_M:
            return False
        if self.backend._a4_prefill_enabled:
            return self.backend.uses_expanded_nvfp4_scales(num_tokens, topk_ids.dtype)
        return True

    def _apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input, workspace=None):
        moe_kernel = self.moe_kernel
        assert moe_kernel is not None

        def run():
            return moe_kernel.apply(
                hidden_states=x, w1=layer.w13_weight, w2=layer.w2_weight,
                topk_weights=topk_weights, topk_ids=topk_ids, activation=layer.activation,
                global_num_experts=layer.global_num_experts, expert_map=layer.expert_map,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                shared_experts=shared_experts, shared_experts_input=shared_experts_input,
                workspace=workspace,
            )

        owner = self.owner
        if self.layer_index not in owner.scale_layers or _in_breakable_capture():
            return run()
        capturing = is_capturing()
        token = forward_token()
        pending, owner.scale_prefetch = owner.scale_prefetch, None
        stream = torch.cuda.current_stream()
        matched = token is not None and pending is not None and (pending[:2] == (self.layer_index, token))
        if pending is not None and (matched or not capturing):
            stream.wait_event(pending[2])
        self.backend.scales_expanded = matched
        try:
            result = run()
        finally:
            self.backend.scales_expanded = False
        following = owner.scale_layers.get(self.layer_index + 1)
        if token is not None and following is not None and following._prefetches_all_experts(x, topk_ids):
            from b12x.moe import fused_moe
            self.moe_done.record(stream)
            side = owner.scale_stream
            side.wait_event(self.moe_done)
            with torch.cuda.stream(side):
                fused_moe.expand_scales(following.prepared)
                following.scales_ready.record(side)
            owner.scale_prefetch = (following.layer_index, token, following.scales_ready)
        return result

    cls.process_weights_after_loading = _process_weights_after_loading
    cls._prefetches_all_experts = _prefetches_all_experts
    cls.apply = _apply
    mod._sero_csf_patched = True
    _log(f"Patched Nvfp4CsfMoEMethod (min_m={_CSF_PREFETCH_MIN_M})")


def _patch_mhc_prep(mod) -> None:
    if getattr(mod, "_sero_mhc_patched", False):
        return
    orig_lower = getattr(mod, "_lower_native", None)
    if orig_lower is None:
        return
    from dataclasses import replace

    def _lower_native(query, config, device):
        res = orig_lower(query, config, device)
        tokens = int(query.max_tokens)
        hidden = int(query.hidden_size)
        # Selectively apply source_splits=8, tile_n=3, bf16x2=True on SM120 for M in [48, 255]
        # (proven -23.6% at M=96, -8% at M=64, keeping M<=32 at default 6.25/10.3/14.4 us).
        if (
            res.route == "decode"
            and hidden == 4096
            and 48 <= tokens < 256
            and res.source_splits == 0
            and query.bf16x2_eligible
        ):
            res = replace(res, source_splits=8, decode_tile_n=3, decode_bf16x2=True)
        return res

    mod._lower_native = _lower_native
    mod._sero_mhc_patched = True
    _log("Patched b12x.norm.mhc._preparation._lower_native (SM120 selective splits=8 for 48<=M<256)")


def _patch_b12x_mxfp8_lm_head(mod) -> None:
    if getattr(mod, "_sero_mxfp8_lmhead_patched", False):
        return
    cls = getattr(mod, "B12xMxfp8LinearKernel", None)
    if cls is None:
        return
    import torch
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import dequant_mxfp8_to_bf16

    orig_process = cls.process_weights_after_loading

    def _process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Capture NVFP4 W4A16 draft-only copy of lm_head BEFORE b12x frees raw MXFP8 tensors.
        if (
            getattr(layer, "shard_indices", None) is not None
            and getattr(layer, "weight", None) is not None
            and getattr(layer, "weight_scale", None) is not None
            and layer.weight.ndim == 2
            and layer.weight.dtype == torch.float8_e4m3fn
            and layer.weight_scale.ndim == 2
            and layer.weight.is_cuda
            and getattr(layer, "_sero_nvfp4_draft_head", None) is None
        ):
            try:
                from vllm.models.glm5next.nvidia.mtp_draft_head import QuantizedDraftHead

                rows, cols = layer.weight.shape
                tmp_bf16 = torch.empty((rows, cols), dtype=torch.bfloat16, device=layer.weight.device)
                chunk = 8192
                w_data = layer.weight.data
                s_data = layer.weight_scale.data
                for start in range(0, rows, chunk):
                    end = min(rows, start + chunk)
                    tmp_bf16[start:end].copy_(dequant_mxfp8_to_bf16(w_data[start:end], s_data[start:end]))

                class _ProxyHead:
                    pass

                proxy = _ProxyHead()
                proxy.weight = tmp_bf16
                proxy.tp_size = getattr(layer, "tp_size", 1)
                proxy.shard_indices = layer.shard_indices
                qhead = QuantizedDraftHead(proxy, "nvfp4")
                del proxy, tmp_bf16
                torch.cuda.empty_cache()
                layer._sero_nvfp4_draft_head = qhead
                _log(
                    f"Built NVFP4 W4A16 MTP draft head from MXFP8 lm_head "
                    f"shape=({rows},{cols}), storage={qhead.storage_bytes / (1024*1024):.1f} MiB"
                )
            except Exception as exc:
                _log(f"WARNING: failed to build NVFP4 MTP draft head: {exc!r}")
        orig_process(self, layer)

    cls.process_weights_after_loading = _process_weights_after_loading
    mod._sero_mxfp8_lmhead_patched = True
    _log("Patched B12xMxfp8LinearKernel for NVFP4 W4A16 MTP draft head capture")


def _patch_glm5next_mtp(mod) -> None:
    if getattr(mod, "_sero_mtp_patched", False):
        return
    pred_cls = getattr(mod, "Glm5NextMultiTokenPredictor", None)
    mtp_cls = getattr(mod, "Glm5NextMTP", None)
    if pred_cls is not None and _MTP_NVFP4_DRAFT_HEAD:
        orig_prep = pred_cls.prepare_draft_lm_head

        def _prepare_draft_lm_head(self, source_head) -> None:
            qhead = getattr(source_head, "_sero_nvfp4_draft_head", None)
            if qhead is not None:
                self.quantized_draft_head = qhead
                _log("Attached NVFP4 W4A16 QuantizedDraftHead to Glm5NextMultiTokenPredictor (target lm_head untouched)")
                return
            orig_prep(self, source_head)

        pred_cls.prepare_draft_lm_head = _prepare_draft_lm_head

    if pred_cls is not None and mtp_cls is not None and _MTP_VP_DRAFT:
        def _pred_compute_local_logits(self, hidden_states, spec_step_idx: int = 0):
            current_step_idx = spec_step_idx % self.num_mtp_layers
            mtp_layer = self._mtp_layers[current_step_idx]
            head = self.quantized_draft_head or mtp_layer.shared_head.head
            return self.logits_processor(head, hidden_states, skip_gather=True)

        def _mtp_compute_local_logits(self, hidden_states, spec_step_idx: int = 0):
            return self.model.compute_local_logits(hidden_states, spec_step_idx)

        pred_cls.compute_local_logits = _pred_compute_local_logits
        mtp_cls.compute_local_logits = _mtp_compute_local_logits
        _log("Added compute_local_logits(skip_gather=True) to Glm5NextMTP")

    mod._sero_mtp_patched = True


def _patch_mtp_speculator(mod) -> None:
    if getattr(mod, "_sero_mtp_spec_patched", False):
        return
    cls = getattr(mod, "MTPSpeculator", None)
    if cls is None:
        return
    import torch

    orig_load = cls.load_draft_model
    orig_sample = cls.sample_draft

    def _load_draft_model(self, target_model, target_attn_layer_names):
        model = orig_load(self, target_model, target_attn_layer_names)
        self._vocab_parallel = None
        if self.draft_logits is None:
            return model
        try:
            from vllm.distributed import get_tensor_model_parallel_world_size
            from vllm.v1.worker.gpu.spec_decode.vocab_parallel import VPDraftCache

            inner = getattr(model, "model", None)
            head = getattr(inner, "quantized_draft_head", None)
            if head is None and inner is not None and hasattr(inner, "_mtp_layers"):
                head = inner._mtp_layers[0].shared_head.head
            if head is None:
                head = getattr(model, "lm_head", None)
            si = getattr(head, "shard_indices", None)
            tp = get_tensor_model_parallel_world_size()
            if (
                tp > 1
                and si is not None
                and hasattr(model, "compute_local_logits")
                and getattr(model, "draft_id_to_target_id", None) is None
                and self.draft_watermarker is None
                and self.speculative_config.rejection_sample_method == "standard"
                and si.num_org_vocab_padding == 0
                and si.num_added_elements == 0
                and si.num_org_elements * tp == self.vocab_size
            ):
                dtype, fill = self.draft_logits_spec(self.vllm_config)
                self.draft_logits = torch.full(
                    (self.max_num_reqs, self.num_speculative_steps, si.num_org_elements),
                    fill,
                    dtype=dtype,
                    device=self.device,
                )
                self._vocab_parallel = VPDraftCache(
                    self.draft_logits, si.org_vocab_start_index, self.vocab_size, None
                )
                _log(
                    f"Enabled MTP vocab-parallel drafting: shard "
                    f"[{si.org_vocab_start_index}, {si.org_vocab_end_index}) of {self.vocab_size}, "
                    f"eliminating 3x MTP AllGathers/step"
                )
            else:
                _log(
                    f"MTP vocab-parallel drafting skipped "
                    f"(tp={tp}, si={si is not None}, has_local={hasattr(model, 'compute_local_logits')}, "
                    f"rej={self.speculative_config.rejection_sample_method})"
                )
        except Exception as exc:
            _log(f"WARNING: failed to setup MTP vocab-parallel drafting: {exc!r}")
        return model

    def _sample_draft(
        self,
        hidden_states,
        sample_src_positions,
        idx_mapping,
        temperature,
        seeds,
        draft_step,
        draft_logits,
    ):
        vp = getattr(self, "_vocab_parallel", None)
        if vp is None or draft_logits is None or draft_logits is not vp.logits:
            return orig_sample(
                self,
                hidden_states,
                sample_src_positions,
                idx_mapping,
                temperature,
                seeds,
                draft_step,
                draft_logits,
            )
        from vllm.v1.worker.gpu.spec_decode import vocab_parallel as vp_sampling

        local = self.model.compute_local_logits(hidden_states)
        col = draft_step if draft_step.dim() > 0 else draft_step.expand(local.shape[0])
        tokens, _, _ = vp_sampling.draft_sample(
            local,
            idx_mapping,
            temperature,
            seeds,
            sample_src_positions,
            col,
            vp,
            use_fp64=self.use_fp64_gumbel,
        )
        return tokens

    cls.load_draft_model = _load_draft_model
    cls.sample_draft = _sample_draft
    mod._sero_mtp_spec_patched = True
    _log("Patched MTPSpeculator for vocab-parallel draft sampling (VPDraftCache)")




_ACTIVE_RECOVERSSM_STATES = []


def _sync_all_recoverssm() -> None:
    for st in _ACTIVE_RECOVERSSM_STATES:
        fn = getattr(st, "_sero_sync_commit", None)
        if fn is not None:
            fn()


def _patch_recoverssm(mod) -> None:
    if getattr(mod, "_sero_recoverssm_patched", False):
        return
    cls = getattr(mod, "RecoverSSMState", None)
    if cls is None:
        return
    import torch

    orig_init = cls.__init__
    orig_reset = cls.reset
    orig_record = cls.record_step
    orig_commit = cls.commit_step

    def _init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sero_stream = None
        self._sero_start_ev = None
        self._sero_done_ev = None
        self._sero_pending = False
        self._sero_inflight = None
        _ACTIVE_RECOVERSSM_STATES.append(self)

    def _sync(self):
        if self._sero_pending:
            torch.cuda.current_stream().wait_event(self._sero_done_ev)
            self._sero_pending = False
            self._sero_inflight = None

    def _reset(self):
        self._sero_sync_commit()
        return orig_reset(self)

    def _record_step(self, *args, **kwargs):
        self._sero_sync_commit()
        return orig_record(self, *args, **kwargs)

    def _commit_step(self, num_sampled, idx_mapping, *, state_indices, num_accepted_tokens):
        step = self._step
        if isinstance(num_sampled, int) or step is None or torch.cuda.is_current_stream_capturing() or int(num_sampled.shape[0]) > _KDA_COMMIT_MAX_REQS:
            self._sero_sync_commit()
            return orig_commit(
                self, num_sampled, idx_mapping,
                state_indices=state_indices, num_accepted_tokens=num_accepted_tokens,
            )
        main = torch.cuda.current_stream(num_sampled.device)
        if self._sero_stream is None:
            self._sero_stream = torch.cuda.Stream(device=num_sampled.device)
            self._sero_start_ev = torch.cuda.Event()
            self._sero_done_ev = torch.cuda.Event()
        if self._sero_pending:
            main.wait_event(self._sero_done_ev)
            self._sero_pending = False
            self._sero_inflight = None
        self._sero_start_ev.record(main)
        side = self._sero_stream
        side.wait_event(self._sero_start_ev)
        # Keep input tensors alive until side stream finishes
        inflight = [step, num_sampled, idx_mapping, num_accepted_tokens]
        if state_indices is not None:
            inflight.append(state_indices)
        for t in (num_sampled, idx_mapping, state_indices, num_accepted_tokens):
            if isinstance(t, torch.Tensor):
                t.record_stream(side)
        with torch.cuda.stream(side):
            orig_commit(
                self, num_sampled, idx_mapping,
                state_indices=state_indices, num_accepted_tokens=num_accepted_tokens,
            )
            self._sero_done_ev.record(side)
        self._sero_inflight = inflight
        self._sero_pending = True

    cls.__init__ = _init
    cls._sero_sync_commit = _sync
    cls.reset = _reset
    cls.record_step = _record_step
    cls.commit_step = _commit_step
    mod._sero_recoverssm_patched = True
    _log("Patched RecoverSSMState.commit_step for async side-stream overlap behind MTP propose")


def _patch_spec_propose_sync(mod) -> None:
    if getattr(mod, "_sero_propose_sync_patched", False):
        return
    cls = getattr(mod, "AutoRegressiveSpeculator", None)
    if cls is None:
        return
    orig_propose = cls.propose

    def _propose(self, *args, **kwargs):
        try:
            return orig_propose(self, *args, **kwargs)
        finally:
            _sync_all_recoverssm()

    cls.propose = _propose
    mod._sero_propose_sync_patched = True
    _log("Patched AutoRegressiveSpeculator.propose to join async RecoverSSM commit stream on exit")



def _patch_vllm_config(mod) -> None:
    if not _ALLOW_ALIGNED_RECOVERSSM or getattr(mod, "_sero_aligned_recoverssm_patched", False):
        return
    orig_unavail = getattr(mod, "_glm_kda_recovery_unavailable", None)
    VllmConfig = getattr(mod, "VllmConfig", None)
    if orig_unavail is None or VllmConfig is None:
        return

    def _is_aligned_native_offload(cfg) -> bool:
        ktc = getattr(cfg, "kv_transfer_config", None)
        cc = getattr(cfg, "cache_config", None)
        if ktc is None or cc is None:
            return False
        return (
            getattr(ktc, "kv_connector", None) in ("OffloadingConnector", "SimpleCPUOffloadConnector")
            and getattr(cc, "mamba_cache_mode", None) == "align"
            and getattr(cc, "recurrent_checkpoint_policy", None) == "aligned"
        )

    def _glm_kda_recovery_unavailable_patched(config):
        res = orig_unavail(config)
        if res == "requires an atomic request-boundary external-cache connector" and _is_aligned_native_offload(config):
            return None
        return res

    mod._glm_kda_recovery_unavailable = _glm_kda_recovery_unavailable_patched

    mv = VllmConfig.__pydantic_decorators__.model_validators.get("validate_mamba_cached_kernel")
    if mv is not None:
        orig_val = mv.func

        def _val_patched(self):
            try:
                return orig_val(self)
            except ValueError as e:
                if "incompatible with KV connectors" in str(e) and _is_aligned_native_offload(self):
                    return self
                raise

        mv.func = _val_patched
        VllmConfig.validate_mamba_cached_kernel = _val_patched
        from pydantic.dataclasses import rebuild_dataclass
        rebuild_dataclass(VllmConfig, force=True)
    mod._sero_aligned_recoverssm_patched = True
    _log("Patched VllmConfig to allow GLM RecoverSSM with aligned native OffloadingConnector (boundary_capture)")



def _patch_boundary_checkpoint(mod) -> None:
    if not _BYPASS_BOUNDARY_RESERVE or _LMCACHE_MIN_TOKENS <= 0:
        return
    cls = getattr(mod, "BoundaryCheckpointCache", None)
    if cls is None or getattr(cls, "_sero_min_tokens_patched", False):
        return
    orig_supports = cls.supports_request

    @staticmethod
    def _supports_request(request) -> bool:
        n_toks = getattr(request, "num_prompt_tokens", None)
        if n_toks is None:
            n_toks = getattr(request, "num_tokens", 0)
        if n_toks < _LMCACHE_MIN_TOKENS:
            return False
        return orig_supports(request)

    cls.supports_request = _supports_request
    cls._sero_min_tokens_patched = True
    _log(
        f"Patched BoundaryCheckpointCache.supports_request: bypass 18-block reserve & "
        f"capture kernels for prompts < {_LMCACHE_MIN_TOKENS} tokens (full LMCache for >= {_LMCACHE_MIN_TOKENS})"
    )




_PATCHES = {}
if _LMCACHE_MIN_TOKENS > 0:
    _PATCHES["lmcache.integration.vllm.checkpoint_scheduler"] = _patch_lmcache
if _KDA_GATE_FULL_CG or _KDA_FULL_SIDE:
    _PATCHES["vllm.models.glm5next.nvidia.kda"] = _patch_kda
if _CSF_PREFETCH_MIN_M > 0:
    _PATCHES["vllm.model_executor.layers.quantization.nvfp4_csf"] = _patch_nvfp4_csf
if _MHC_OPT_SM120:
    _PATCHES["flashinfer.experimental.b12x.norm.mhc._preparation"] = _patch_mhc_prep
    _PATCHES["b12x.norm.mhc._preparation"] = _patch_mhc_prep
if _MTP_NVFP4_DRAFT_HEAD:
    _PATCHES["vllm.model_executor.kernels.linear.mxfp8.b12x"] = _patch_b12x_mxfp8_lm_head
if _MTP_NVFP4_DRAFT_HEAD or _MTP_VP_DRAFT:
    _PATCHES["vllm.models.glm5next.nvidia.mtp"] = _patch_glm5next_mtp
if _MTP_VP_DRAFT:
    _PATCHES["vllm.v1.worker.gpu.spec_decode.mtp.speculator"] = _patch_mtp_speculator
if _KDA_COMMIT_ASYNC:
    _PATCHES["vllm.v1.worker.gpu.model_states.recoverssm"] = _patch_recoverssm
    _PATCHES["vllm.v1.worker.gpu.spec_decode.autoregressive.speculator"] = _patch_spec_propose_sync
if _ALLOW_ALIGNED_RECOVERSSM:
    _PATCHES["vllm.config.vllm"] = _patch_vllm_config
if _BYPASS_BOUNDARY_RESERVE and _LMCACHE_MIN_TOKENS > 0:
    _PATCHES["vllm.v1.core.boundary_checkpoint"] = _patch_boundary_checkpoint


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader, patch_fn):
        self._orig = orig_loader
        self._patch_fn = patch_fn

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        self._patch_fn(module)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._in_find = set()

    def find_spec(self, fullname, path, target=None):
        patch_fn = _PATCHES.get(fullname)
        if patch_fn is None or fullname in self._in_find:
            return None
        self._in_find.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
            if spec is not None and spec.loader is not None:
                spec.loader = _PostImportLoader(spec.loader, patch_fn)
            return spec
        finally:
            self._in_find.discard(fullname)


if _PATCHES:
    for mod_name, fn in list(_PATCHES.items()):
        if mod_name in sys.modules:
            fn(sys.modules[mod_name])
    sys.meta_path.insert(0, _PostImportFinder())
