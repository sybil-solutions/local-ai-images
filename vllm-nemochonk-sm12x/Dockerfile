# ghcr.io/sybil-solutions/vllm-nemochonk-sm12x: Mistral NemoChonk-Nano-95B-A7B-Preview
# (MistralLarge5ForConditionalGeneration) SM120 Super v20 optimized image for 1-2x RTX PRO 6000 Blackwell
# (1,048,576 context, MTP k=2 with balanced-TP NVFP4 pruned draft head, Pixtral vision, reasoning, tools).
#
# Built on ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5 (pinned by @sha256 digest),
# adding 29 anchored SM120 patches, 6 Python overlay modules, balanced-TP 131K draft vocab
# (/opt/vllm-moet/draft_vocabs/general_ascii_top131072.json), and 4 AOT sm_120a CUDA extensions:
#   - sm120_fast_ops.so: PDL fused humming_moe_mul_sum, fast_align_block_size, cake_window_slots,
#     rms_norm_gated_bf16_g64 (+ packed8), layernorm_bf16_3072, vec4/vec8 splitk_reduce_f32_to_bf16
#   - vllm_moet_nemochonk_moe_w4a8_sm120.so: unrolled SM120 MXFP4xMXFP8 MoE decode tail
#   - vllm_moet_nemochonk_p2p_ar_wide_sm120.so: 36 MiB TP=2 P2P AllGather (zero NCCL in decode M<=64,
#     8x512 pdl_LATE for M<=16, 4x256 for M>16) + tunable push_tp2 CTAs
#   - vllm_moet_nemochonk_gdp_sm120.so: PDL B<=4 GDP decode + small-n weight preload
#   - B12x MXFP8 dense GEMMs: 188-SM cold-L2 plans, M<=16 A16 PDL + Blackwell TMA-B weight prefetch
#     before griddepcontrol_wait() with EVICT_FIRST L2 policy
#   - 100% lossless by default (VLLM_MISTRAL_GDP_ONLINE_MXFP8=0); optional opt-in lossy toggle available.
#
# No GPU needed to build (every CUDA extension compiles AOT for sm_120a).

FROM ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5@sha256:64624ac964c9327359fdd1829958d769460c920188c0d3784be88d5b43d8847f

COPY overlay/ /tmp/sm120_super_overlay/
COPY patch_sm120_super.py /opt/vllm-moet/patch_sm120_super.py
COPY draft_vocabs/general_ascii_top131072.json /opt/vllm-moet/draft_vocabs/general_ascii_top131072.json
COPY sm120_fast_ops.cu /opt/vllm-moet/sm120_fast_ops/sm120_fast_ops.cu
COPY nemochonk_moe_w4a8_sm120.cu /opt/vllm-moet/nemochonk_sm120/moe_w4a8/nemochonk_moe_w4a8_sm120.cu
COPY p2p_ar_wide_sm120.cu /opt/vllm-moet/nemochonk_sm120/p2p_ar_wide/p2p_ar_wide_sm120.cu
COPY nemochonk_gdp_sm120.cu /opt/vllm-moet/nemochonk_sm120/gdp/nemochonk_gdp_sm120.cu

RUN set -eu; \
    TORCH_DIR=$(python3 -c "import os, torch; print(os.path.dirname(torch.__file__))"); \
    TORCH_INC="$TORCH_DIR/include"; \
    TORCH_API="$TORCH_DIR/include/torch/csrc/api/include"; \
    TORCH_LIB="$TORCH_DIR/lib"; \
    PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))"); \
    COMMON_FLAGS="-O3 -std=c++20 --expt-relaxed-constexpr -gencode=arch=compute_120a,code=sm_120a -lineinfo \
        -DTORCH_API_INCLUDE_EXTENSION_H \
        -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
        -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
        -isystem $TORCH_INC -isystem $TORCH_API -isystem /usr/local/cuda/include -isystem $PY_INC \
        -Xcompiler -fPIC -shared \
        -L$TORCH_LIB -Xlinker -rpath,$TORCH_LIB -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch -ltorch_python \
        -L/usr/local/cuda/lib64 -lcudart"; \
    mkdir -p /opt/vllm-moet/sm120_fast_ops; \
    nvcc -DTORCH_EXTENSION_NAME=sm120_fast_ops $COMMON_FLAGS \
        /opt/vllm-moet/sm120_fast_ops/sm120_fast_ops.cu \
        -o /opt/vllm-moet/sm120_fast_ops/sm120_fast_ops.so; \
    nvcc -DTORCH_EXTENSION_NAME=vllm_moet_nemochonk_moe_w4a8_sm120 $COMMON_FLAGS \
        /opt/vllm-moet/nemochonk_sm120/moe_w4a8/nemochonk_moe_w4a8_sm120.cu \
        -o /opt/vllm-moet/sm120_fast_ops/vllm_moet_nemochonk_moe_w4a8_sm120.so; \
    nvcc -DTORCH_EXTENSION_NAME=vllm_moet_nemochonk_p2p_ar_wide_sm120 $COMMON_FLAGS \
        /opt/vllm-moet/nemochonk_sm120/p2p_ar_wide/p2p_ar_wide_sm120.cu \
        -o /opt/vllm-moet/sm120_fast_ops/vllm_moet_nemochonk_p2p_ar_wide_sm120.so; \
    nvcc -DTORCH_EXTENSION_NAME=vllm_moet_nemochonk_gdp_sm120 $COMMON_FLAGS \
        /opt/vllm-moet/nemochonk_sm120/gdp/nemochonk_gdp_sm120.cu \
        -lcublas -o /opt/vllm-moet/sm120_fast_ops/vllm_moet_nemochonk_gdp_sm120.so; \
    VLLM_ROOT=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))"); \
    cp -rv /tmp/sm120_super_overlay/* "$VLLM_ROOT/"; \
    rm -rf /tmp/sm120_super_overlay; \
    python3 /opt/vllm-moet/patch_sm120_super.py --root "$VLLM_ROOT"; \
    python3 /opt/vllm-moet/patch_sm120_super.py --root "$VLLM_ROOT" --check; \
    python3 -m py_compile \
        "$VLLM_ROOT/parser/engine/streaming_parser_engine.py" \
        "$VLLM_ROOT/model_executor/kernels/linear/__init__.py" \
        "$VLLM_ROOT/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py" \
        "$VLLM_ROOT/model_executor/layers/fused_moe/router/gate_linear.py" \
        "$VLLM_ROOT/model_executor/layers/fused_moe/modular_kernel.py" \
        "$VLLM_ROOT/config/speculative.py" \
        "$VLLM_ROOT/v1/worker/gpu/spec_decode/eagle/config.py" \
        "$VLLM_ROOT/v1/worker/gpu/spec_decode/eagle/utils.py" \
        "$VLLM_ROOT/v1/worker/gpu/spec_decode/gemma4/config.py" \
        "$VLLM_ROOT/model_executor/layers/quantization/online/lm_head.py" \
        "$VLLM_ROOT/model_executor/layers/logits_processor.py" \
        "$VLLM_ROOT/models/mistral/mistral_large5/nvidia/routed_moe_overlap.py" \
        "$VLLM_ROOT/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py" \
        "$VLLM_ROOT/models/mistral/mistral_large5/nvidia/gdp.py" \
        "$VLLM_ROOT/models/mistral/mistral_large5/nvidia/gdp_log_decay.py" \
        "$VLLM_ROOT/model_executor/layers/layernorm.py" \
        "$VLLM_ROOT/model_executor/warmup/jit_warmup.py" \
        "$VLLM_ROOT/v1/attention/backends/gdn_attn.py" \
        "$VLLM_ROOT/distributed/parallel_state.py" \
        /opt/vllm-moet/nemochonk_sm120/moe_w4a8/nemochonk_moe_w4a8_sm120.py \
        /opt/vllm-moet/nemochonk_sm120/p2p_ar_wide/p2p_ar_wide_sm120.py \
        /opt/vllm-moet/nemochonk_sm120/gdp/nemochonk_gdp_sm120.py \
        /opt/vllm-moet/sm120_zplane/zplane_bf16_sm120.py; \
    python3 -c "import sys; sys.path.insert(0, '/opt/vllm-moet/sm120_fast_ops'); import sm120_fast_ops as f; print('FAST_OPS:', f.__file__)" \
    && python3 -c "import sys; sys.path.insert(0, '/opt/vllm-moet/nemochonk_sm120/moe_w4a8'); import nemochonk_moe_w4a8_sm120 as m; print('MOE_AOT:', m._ext().__file__)" \
    && python3 -c "import sys; sys.path.insert(0, '/opt/vllm-moet/nemochonk_sm120/p2p_ar_wide'); import p2p_ar_wide_sm120 as m; print('P2P_AOT:', m._ext().__file__)" \
    && python3 -c "import sys; sys.path.insert(0, '/opt/vllm-moet/nemochonk_sm120/gdp'); import nemochonk_gdp_sm120 as m; print('GDP_AOT:', m._ext().__file__)" \
    && python3 -c "import json; d = json.load(open('/opt/vllm-moet/draft_vocabs/general_ascii_top131072.json')); assert len(d['token_ids']) == 131072; print('DRAFT_VOCAB:', len(d['token_ids']))" \
    && python3 -c "import vllm.models.mistral.mistral_large5.nvidia.model as m; from vllm.model_executor.layers.quantization.online.lm_head import PrunedLMHead; print('SM120-SUPER-V20 VERIFIED:', m.MistralLarge5ForCausalLM.__name__, PrunedLMHead.__name__)"

LABEL org.opencontainers.image.title="vLLM NemoChonk-Nano SM120 Super v20" \
      org.opencontainers.image.description="Mistral NemoChonk-Nano-95B-A7B SM120 optimized vLLM image (1-2x RTX PRO 6000 Blackwell, 1M ctx, MTP2, Vision)" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images"

WORKDIR /workspace
