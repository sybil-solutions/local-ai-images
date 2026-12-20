# ghcr.io/sybil-solutions/vllm-kimi-k31-b300: Kimi-K3.1-Pro (1M context) on 8x NVIDIA HGX B300 SXM6 (sm_103a).
#
# Pure-Python/CuTe-DSL patch stack on top of pinned upstream vLLM nightly 2026-12-19 (9192bb291):
#   - DeepGEMM#50 + DeepGEMM#68 (vendored sm100_mqa_logits / mega_moe headers)
#   - vllm#75865 + vllm#75886 + vllm#70698 (expandable_segments + DP2 prefill hold + KV fixes)
#   - FlashInfer#10057 + vllm#72872 (SM103 NVLinkOneSided MXFP8xMXFP4 SiTU MegaMoE)
#   - FlashInfer#10574 + #10563 + #10571 (20 MiB L2-fit FC1 ring, idle-warp pull, runtime token bound, cached direct combine + PDL)
#   - vllm#71997 (bounded adaptive-verification reserve -> reclaims GPU KV HBM)
#   - vllm#75456 + #75956 + #75430 (hybrid Mamba preemption offload + CPU drain fixes)
#   - gemm_rs_ar.py configurable VLLM_GEMM_RS_MIN_M (default 64, keeps SM103 NVLink multimem GEMM-RS active at C=32)
#   - /opt/kimi-b300/prepare_dspark_mxfp8.py: deterministic CPU ModelOpt MXFP8 quantizer for Inferact/Kimi-K3.1-Pro-DSpark
#
# No GPU required to build.

FROM vllm/vllm-openai@sha256:d10d253b820ba8ff78da6e3f5a0f79c21f32ca4b68dc6b21b81aa56504e1cd3c

COPY kimi-k31-b300.patch.gz /tmp/kimi-k31-b300.patch.gz
COPY prepare_dspark_mxfp8.py entrypoint.sh /opt/kimi-b300/

RUN set -eu \
    && SITE=/usr/local/lib/python3.14/dist-packages \
    && chmod +x /opt/kimi-b300/entrypoint.sh /opt/kimi-b300/prepare_dspark_mxfp8.py \
    && cd "$SITE" \
    && gzip -dc /tmp/kimi-k31-b300.patch.gz | patch -p1 --forward --batch --no-backup-if-mismatch \
    && rm -f /tmp/kimi-k31-b300.patch.gz \
    && ! find "$SITE/vllm" "$SITE/flashinfer" -name '*.rej' | grep -q . \
    && for d in \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/communication \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/communication/nvlink_domain \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/helpers \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src/blackwell \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src/blackwell/inference \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src/blackwell/inference/mega \
      flashinfer/moe_ep/kernels/flashinfer/mxfp8_mxfp4_nvlink_one_sided/engine/kernel_src/schedulers; do \
      touch "$SITE/$d/__init__.py"; \
    done \
    && python3 -m compileall -q -f \
      "$SITE/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py" \
      "$SITE/vllm/v1/worker/gpu/warmup.py" \
      "$SITE/vllm/distributed/kv_transfer/kv_connector/v1/offloading" \
      "$SITE/vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py" \
      "$SITE/vllm/v1/kv_offload/cpu/manager.py" \
      "$SITE/vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py" \
      "$SITE/vllm/model_executor/layers/fused_moe/flashinfer_moe_ep.py" \
      "$SITE/flashinfer/moe_ep" \
    && python3 -c "import vllm.v1.worker.gpu.spec_decode.adaptive_verification, vllm.v1.worker.gpu.warmup, vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler, vllm.v1.kv_offload.cpu.manager, vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar, flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend.block_scaled as bs; assert hasattr(bs.BlockScaledSymmBuffer, 'can_write_output_directly'); print('vllm-kimi-k31-b300 CPU import check PASS')"

ENTRYPOINT ["/opt/kimi-b300/entrypoint.sh"]
