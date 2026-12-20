# vllm-kimi-k31-b300

Pinned Blackwell Ultra (SM103a) vLLM image for serving `moonshotai/Kimi-K3.1-Pro` at full 1M context (`1,048,576`) on 8× NVIDIA HGX B300 SXM6 (`DP2×TP4+DCP4+EP8`, `NVLinkOneSided` MXFP8×MXFP4 SiTU MegaMoE, per-layer `MXFP8` `self_attn.o_proj` NVLink `multimem` `GEMM-RS`, static `Cov-EPLB`, and ModelOpt `MXFP8` DSpark `k=7` adaptive speculative decoding).

## Base & Patches

- Base: `vllm/vllm-openai@sha256:d10d253b820ba8ff78da6e3f5a0f79c21f32ca4b68dc6b21b81aa56504e1cd3c` (upstream Dec-19 nightly `9192bb291`)
- Unified pure-text patch (`kimi-k31-b300.patch.gz`):
  - `DeepGEMM#50`, `DeepGEMM#68` (vendored SM100 MQA logits / MegaMoE scheduler)
  - `vllm#75865`, `vllm#75886`, `vllm#70698` (`expandable_segments:True`, DP prefill hold, KV accounting)
  - `FlashInfer#10057`, `vllm#72872` (SM103 `NVLinkOneSided` MXFP8×MXFP4 SiTU MegaMoE)
  - `FlashInfer#10574`, `#10563`, `#10571` (20 MiB L2-fit FC1 ring, idle-warp pull, runtime token bound, cached direct combine + PDL)
  - `vllm#71997` (bounded adaptive-verification warmup reserve)
  - `vllm#75456`, `#75956`, `#75430` (hybrid Mamba preemption offload + CPU drain fixes)
  - `gemm_rs_ar.py`: `VLLM_GEMM_RS_MIN_M` env knob (default `64`)
- `/opt/kimi-b300/prepare_dspark_mxfp8.py`: deterministic CPU quantizer turning stock `Inferact/Kimi-K3.1-Pro-DSpark` into `ModelOpt MXFP8` (enabling vLLM's fused single-GEMM `_context_kv_proj` across all 5 draft layers).
