# ghcr.io/sybil-solutions/vllm-nemochonk-spark: Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview
# (MistralLarge5ForConditionalGeneration) native sm_121a stack for 4x NVIDIA DGX Spark (GB10, linux/arm64, TP=4).
#
# Built on vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2 (linux/arm64, CUDA 13.2, Python 3.14),
# overlaid with mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3 + fork requirements
# plus AOT-compiled sm_121a CUDA extensions from kacper-daftcode/vLLM-Moet@7d795734 and DGX Spark v3 enhancements:
#   - Sm120Mxfp4W4A8Experts (native sm_121a mma.sync kind::mxf8f6f4 W4A8 MXFP4xMXFP8 routed MoE,
#     decode == prefill bit-exact, zero dead route_out pad zeroing, VLLM_MOET_DEC_RESERVE_CTAS for
#     deadlock-free RoutedMoEOverlap on 48-SM GB10)
#   - Single-CTA 512-thread CUDA OEA-Cap drop / decode-topk kernel (`oea_drop_inplace`, ~6.8 us/layer,
#     CUDA-graph safe, opt-in via VLLM_NEMOCHONK_OEA_CAP / VLLM_NEMOCHONK_TOPK, disabled by default)
#   - RoCEnante (`B12xRoceAllReduce`, opt-in via VLLM_ENABLE_ROCE_ALLREDUCE=1, 100% bit-exact dual-rail
#     one-shot RDMA AllReduce/AllGather over ConnectX-7 RoCEv2, 2.74x-3.52x lower decode AR latency)
#   - nemochonk_gdp_sm120 (native sm_121a fused rank-3 Householder FP32 GDP decode, fast BF16
#     w_decay_beta/wk_weights_proj GEMV, BF16/FP32 moe.gate GEMV + cublasGemmEx router prefill)
#   - VLLM_MOET_SPARSE_MQA_DRAFT_META=1 (unbroken single-graph autoregressive MTP drafting)
#   - VLLM_MOET_ROUTED_MOE_OVERLAP=1 (side-stream overlap of Sm120Mxfp4W4A8Experts)
#   - draft_lm_head_quantization=nvfp4 (HummingNvFp4LinearKernel on SM121) + use_local_argmax_reduction
#   - Opt-in labelled lossy toggles (default off = 100% lossless BF16 trunk):
#     VLLM_MISTRAL_TRUNK_ONLINE_QUANT=off|gdp_fp8|gdp_nvfp4|trunk_fp8|trunk_nvfp4|all_fp8|all_nvfp4
#     VLLM_MISTRAL_INDEXER_ONLINE_QUANT=off|fp8|nvfp4
#
# No GPU needed to build (every extension compiles AOT for sm_121a on ubuntu-24.04-arm).

FROM vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2@sha256:c5386f49ce892849d0e8eaa1012017c65476279c924b1aa81bc1b2faf9e8a58a

ADD --checksum=sha256:0dec3ad4ea08560fcd8283fc4952249267978dc712033d2f99f2f1d0f07729ea \
    https://github.com/mistral/Mistral5-NemoChonk-Preview/archive/16916ca8d880553d3fa46e40715654c1b6d2f2c3.tar.gz \
    /tmp/nemochonk.tgz
ADD --checksum=sha256:068fd91ab612730ce1442c10bf91387ac162a33747fac4a51815a252d274a7e7 \
    https://github.com/kacper-daftcode/vLLM-Moet/archive/7d7957341786aad773e4ac10dedab7b73f4d07ea.tar.gz \
    /tmp/moet.tgz

COPY patch_spark_extras.py patch_moet_sm121_v4.py patch_spark_v3.py patch_spark_v4.py b12x_roce_all_reduce.py /opt/vllm-moet/nemochonk_sm120/

ENV TORCH_EXTENSIONS_DIR=/opt/vllm-moet/torch_extensions

RUN set -eu; \
    D=/usr/local/lib/python3.14/dist-packages; \
    test -d "$D/vllm"; \
    mkdir -p /tmp/nc /tmp/moet /opt/vllm-moet/nemochonk_sm120; \
    tar -xzf /tmp/nemochonk.tgz -C /tmp/nc --strip-components=1; \
    tar -xzf /tmp/moet.tgz -C /tmp/moet --strip-components=1; \
    pip install --no-cache-dir --break-system-packages --pre \
        "mistral_common[image]>=2.0.0rc1" \
        "ijson" \
        "humming-kernels[cu13]==0.1.20" \
        "flashinfer-python==0.7.6.post1"; \
    python3 -c "import torch; assert torch.__version__.startswith('2.14.0'), torch.__version__"; \
    cp -a /tmp/nc/vllm/. "$D/vllm/"; \
    cp -a /tmp/moet/tools/nemochonk_sm120/moe_w4a8 /opt/vllm-moet/nemochonk_sm120/moe_w4a8; \
    cp -a /tmp/moet/tools/nemochonk_sm120/gdp /opt/vllm-moet/nemochonk_sm120/gdp; \
    cp -a /tmp/moet/tools/nemochonk_sm120/patch_vllm_nemochonk_sm120.py /opt/vllm-moet/nemochonk_sm120/patch_vllm_nemochonk_sm120.py; \
    rm -rf /tmp/nc /tmp/nemochonk.tgz /tmp/moet /tmp/moet.tgz; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_moet_sm121_v4.py --moet-dir /opt/vllm-moet/nemochonk_sm120; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_moet_sm121_v4.py --moet-dir /opt/vllm-moet/nemochonk_sm120 --check; \
    sed -i 's/arch=compute_120a,code=sm_120a/arch=compute_121a,code=sm_121a/g' \
        /opt/vllm-moet/nemochonk_sm120/moe_w4a8/nemochonk_moe_w4a8_sm120.py \
        /opt/vllm-moet/nemochonk_sm120/gdp/nemochonk_gdp_sm120.py; \
    python3 -c 'import sys; sys.path.insert(0, "/opt/vllm-moet/nemochonk_sm120/moe_w4a8"); import nemochonk_moe_w4a8_sm120 as m; e = m._ext(); assert hasattr(e, "moe_fused_decode") and hasattr(e, "moe_prefill") and hasattr(e, "oea_drop_inplace"); print("moe_w4a8 sm_121a + oea_drop OK")'; \
    python3 -c 'import sys; sys.path.insert(0, "/opt/vllm-moet/nemochonk_sm120/gdp"); import nemochonk_gdp_sm120 as m; e = m._ext(); assert hasattr(e, "gdp_decode_fp32") and hasattr(e, "bf16_gate_gemv_f32out"); print("gdp sm_121a OK")'; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_vllm_nemochonk_sm120.py --root "$D/vllm"; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_vllm_nemochonk_sm120.py --root "$D/vllm" --check; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_spark_extras.py --root "$D/vllm"; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_spark_extras.py --root "$D/vllm" --check; \
    cp /opt/vllm-moet/nemochonk_sm120/b12x_roce_all_reduce.py "$D/vllm/distributed/device_communicators/b12x_roce_all_reduce.py"; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_spark_v3.py --root "$D/vllm"; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_spark_v3.py --root "$D/vllm" --check; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_spark_v4.py --root "$D/vllm"; \
    python3 /opt/vllm-moet/nemochonk_sm120/patch_spark_v4.py --root "$D/vllm" --check

LABEL org.opencontainers.image.title="vLLM NemoChonk Spark SM121" \
      org.opencontainers.image.description="Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview native sm_121a stack + RoCEnante + CUDA OEA-Cap on 4x NVIDIA DGX Spark" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images" \
      com.vllm-moet.source="https://github.com/kacper-daftcode/vLLM-Moet/tree/7d7957341786aad773e4ac10dedab7b73f4d07ea"

WORKDIR /workspace
