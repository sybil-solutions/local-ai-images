# ghcr.io/sybil-solutions/vllm-nemochonk-spark: Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview
# (MistralLarge5ForConditionalGeneration) optimized for 4x NVIDIA DGX Spark (GB10, SM121, linux/arm64, TP=4).
#
# Built on vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2 (linux/arm64, CUDA 13.2, Python 3.14),
# overlaid with mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3 + fork requirements
# (mistral_common>=2.0.0rc1, humming-kernels==0.1.20, flashinfer-python==0.7.6.post1, ijson) +
# nemochonk-sm12x-tp2-opt.patch (18 pure-Python files, 100% lossless by default):
#   - SM12x/SM121 paths (Humming MXFP4 routed experts, Triton sparse MQA, CuteDSL router & GDP decay GEMMs)
#   - PR #15 fused Householder Triton GDP decode kernel (v_dim=64, k_dim=128, num_householder=3) + fused gdp_gates
#   - PR #18 quantized draft LM head support (nvfp4/fp8) with FP32 target lm_head preserved
#   - MistralLarge5MTP.get_top_tokens() + use_local_argmax_reduction (eliminates draft vocab AllGather over RoCEv2)
#   - RoutedMoEOverlap enabled for HummingIndexedExperts via _DEDICATED_MOE_WORKSPACE
#     (opt-in via VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1, side_all_reduce_max_tokens=64)
#   - Cached StreamingParserEngine drop-terminal regex + local-file runai_utils fallback
#   - Opt-in labelled lossy toggle VLLM_MISTRAL_GDP_ONLINE_MXFP8=1 (default 0 = 100% lossless)
#
# Pure Python + Triton overlay on official linux/arm64 vLLM nightly; no GPU needed to build.

FROM vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2@sha256:c5386f49ce892849d0e8eaa1012017c65476279c924b1aa81bc1b2faf9e8a58a

ADD --checksum=sha256:0dec3ad4ea08560fcd8283fc4952249267978dc712033d2f99f2f1d0f07729ea \
    https://github.com/mistral/Mistral5-NemoChonk-Preview/archive/16916ca8d880553d3fa46e40715654c1b6d2f2c3.tar.gz \
    /tmp/nemochonk.tgz
COPY nemochonk-sm12x-tp2-opt.patch /opt/nemochonk/

RUN set -eu; \
    D=/usr/local/lib/python3.14/dist-packages; \
    test -d "$D/vllm"; \
    mkdir -p /tmp/nc; \
    tar -xzf /tmp/nemochonk.tgz -C /tmp/nc --strip-components=1; \
    pip install --no-cache-dir --break-system-packages --pre \
        "mistral_common[image]>=2.0.0rc1" \
        "ijson" \
        "humming-kernels[cu13]==0.1.20" \
        "flashinfer-python==0.7.6.post1"; \
    python3 -c "import torch; assert torch.__version__.startswith('2.14.0'), torch.__version__"; \
    cp -a /tmp/nc/vllm/. "$D/vllm/"; \
    rm -rf /tmp/nc /tmp/nemochonk.tgz; \
    cd "$D" && patch -p1 --forward --batch --no-backup-if-mismatch < /opt/nemochonk/nemochonk-sm12x-tp2-opt.patch; \
    ! find "$D/vllm" -name '*.rej' | grep -q .; \
    grep -q '_DEDICATED_MOE_WORKSPACE' "$D/vllm/model_executor/layers/fused_moe/modular_kernel.py"; \
    grep -q 'def get_top_tokens' "$D/vllm/models/mistral/mistral_large5/nvidia/mtp.py"; \
    grep -q 'fused_recurrent_gdp_decode' "$D/vllm/models/mistral/mistral_large5/nvidia/gdp_decode_triton.py"; \
    grep -q 'VLLM_MISTRAL_GDP_ONLINE_MXFP8' "$D/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py"

WORKDIR /workspace
