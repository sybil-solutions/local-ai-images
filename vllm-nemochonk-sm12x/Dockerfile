# ghcr.io/sybil-solutions/vllm-nemochonk-sm12x: Mistral NemoChonk-Nano-95B-A7B-Preview
# (MistralLarge5ForConditionalGeneration) optimized for SM120 / RTX PRO 6000 Blackwell (TP=2, 1M ctx, MTP2, Vision).
#
# Built on vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2 (linux/amd64, CUDA 13.2, Python 3.14),
# overlaid with mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3 plus
# nemochonk-sm12x-tp2-opt.patch (18 pure-Python files, 100% lossless by default):
#   - Upstream PRs #7 (SM12x paths), #18 (nvfp4/fp8 draft LM head), #19 (B12x MXFP8 linears),
#     #21/#23/#24/#25/#26 (SM120 BF16 CuTeDSL skinny GEMM, fused GDP gates, fast streaming parser),
#     local-file fallback for runai list_safetensors.
#   - PR #15 fused Householder Triton GDP decode with SM120 BV=4/8, num_warps=2 tuning.
#   - Measured SM120 TP2 skinny GEMM plans (wqkv_gate 9216x3072 and small projections, M=1..16).
#   - MistralLarge5MTP.get_top_tokens() + use_local_argmax_reduction (skips draft vocab AllGather & FP32 cast).
#   - RoutedMoEOverlap enabled for HummingIndexedExperts with ContextVar-isolated side-stream workspace
#     (_DEDICATED_MOE_WORKSPACE) + side_all_reduce_max_tokens=64.
#   - Optional labelled lossy toggle VLLM_MISTRAL_GDP_ONLINE_MXFP8=1 (default 0 = 100% lossless).
#
# Pure Python overlay; no GPU needed to build.

FROM vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2@sha256:8a376df9b113c25d051026706c235a1f1ed68a25336945b176cb1b8bf1e039fc

ADD --checksum=sha256:0dec3ad4ea08560fcd8283fc4952249267978dc712033d2f99f2f1d0f07729ea \
    https://github.com/mistral/Mistral5-NemoChonk-Preview/archive/16916ca8d880553d3fa46e40715654c1b6d2f2c3.tar.gz \
    /tmp/nemochonk.tgz
COPY nemochonk-sm12x-tp2-opt.patch /opt/nemochonk/

RUN set -euo pipefail; \
    D=$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parents[1])'); \
    test -d "$D/vllm"; \
    mkdir -p /tmp/nc; \
    tar -xzf /tmp/nemochonk.tgz -C /tmp/nc --strip-components=1; \
    cp -a /tmp/nc/vllm/. "$D/vllm/"; \
    rm -rf /tmp/nc /tmp/nemochonk.tgz; \
    cd "$D" && patch -p1 --forward --batch --no-backup-if-mismatch < /opt/nemochonk/nemochonk-sm12x-tp2-opt.patch; \
    ! find "$D/vllm" -name '*.rej' | grep -q .; \
    grep -q '_DEDICATED_MOE_WORKSPACE' "$D/vllm/model_executor/layers/fused_moe/modular_kernel.py"; \
    grep -q 'def get_top_tokens' "$D/vllm/models/mistral/mistral_large5/nvidia/mtp.py"; \
    grep -q 'fused_recurrent_gdp_decode' "$D/vllm/models/mistral/mistral_large5/nvidia/gdp_decode_triton.py"; \
    grep -q 'VLLM_MISTRAL_GDP_ONLINE_MXFP8' "$D/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py"

WORKDIR /workspace
