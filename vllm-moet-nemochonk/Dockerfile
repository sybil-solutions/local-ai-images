# ghcr.io/sybil-solutions/vllm-moet-nemochonk: Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview
# native sm_120 stack (kacper-daftcode/vLLM-Moet@7d795734, nemochonk-r8) for 4x RTX PRO 6000 Blackwell.
#
# Built on vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2 (linux/amd64, CUDA 13.2, Python 3.14),
# overlaid with mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3 + mistral_common>=2.0.0rc1,
# plus AOT-compiled sm_120a CUDA extensions (W4A8 MXFP4xMXFP8 routed MoE, fused rank-3 Householder GDP + gate GEMV,
# Wave-2 PDL PCIe P2P all-reduce + fused wide-residual, 0-SM CE-ALT all-reduce, VMM GDDR7 compression, Zero-Plane 12+4 BF16).
#
# No GPU needed to build (every extension compiles AOT for sm_120a).

FROM vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2@sha256:8a376df9b113c25d051026706c235a1f1ed68a25336945b176cb1b8bf1e039fc AS src
ADD --checksum=sha256:068fd91ab612730ce1442c10bf91387ac162a33747fac4a51815a252d274a7e7 \
    https://github.com/kacper-daftcode/vLLM-Moet/archive/7d7957341786aad773e4ac10dedab7b73f4d07ea.tar.gz \
    /tmp/moet.tgz
RUN mkdir -p /src && tar -xzf /tmp/moet.tgz -C /src --strip-components=1 && rm /tmp/moet.tgz

FROM vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2@sha256:8a376df9b113c25d051026706c235a1f1ed68a25336945b176cb1b8bf1e039fc

# 0. Upgrade mistral-common to >= 2.0.0rc1 (tekken v15) and overlay Mistral5-NemoChonk-Preview model files.
RUN pip install --no-cache-dir --break-system-packages --pre "mistral_common[image]>=2.0.0rc1" \
    && python3 -c "import mistral_common; print(\"mistral_common:\", mistral_common.__version__)"

ADD --checksum=sha256:0dec3ad4ea08560fcd8283fc4952249267978dc712033d2f99f2f1d0f07729ea \
    https://github.com/mistral/Mistral5-NemoChonk-Preview/archive/16916ca8d880553d3fa46e40715654c1b6d2f2c3.tar.gz \
    /tmp/mistral_fork.tgz
COPY --from=src /src/tools/nemochonk_sm120/apply_mistral_fork.py /opt/vllm-moet/nemochonk_sm120/apply_mistral_fork.py
RUN set -eu; \
    mkdir -p /tmp/mistral_fork; \
    tar -xzf /tmp/mistral_fork.tgz -C /tmp/mistral_fork; \
    VLLM_ROOT=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))"); \
    FORK_VLLM=$(echo /tmp/mistral_fork/*/vllm); \
    python3 /opt/vllm-moet/nemochonk_sm120/apply_mistral_fork.py --fork "$FORK_VLLM" --target "$VLLM_ROOT"; \
    rm -rf /tmp/mistral_fork /tmp/mistral_fork.tgz; \
    python3 -c "import vllm.models.mistral.mistral_large5.nvidia.model as m; print(\"ML5 loaded:\", m.MistralLarge5ForCausalLM.__name__)"

ENV TORCH_EXTENSIONS_DIR=/opt/vllm-moet/torch_extensions

# 1. Pre-compile shared SM120 VMM GDDR7 compression allocator & Zero-Plane 12+4 BF16 shared library.
COPY --from=src /src/tools/dsv41_sm120/moe_l2/ /opt/vllm-moet/dsv41_sm120/moe_l2/
RUN gcc -O2 -Wall -Wextra -shared -fPIC /opt/vllm-moet/dsv41_sm120/moe_l2/vmm_comp_alloc_sm120.c \
        -ldl -pthread -o /opt/vllm-moet/dsv41_sm120/moe_l2/libvmm_comp_alloc_sm120.so

COPY --from=src /src/tools/sm120_zplane/ /opt/vllm-moet/sm120_zplane/
RUN nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a -shared -Xcompiler -fPIC \
        /opt/vllm-moet/sm120_zplane/zplane_bf16_sm120.cu \
        -o /opt/vllm-moet/sm120_zplane/libzplane_bf16_sm120.so
ENV VLLM_MOET_ZPLANE_SO=/opt/vllm-moet/sm120_zplane/libzplane_bf16_sm120.so
ENV VLLM_MOET_VMM_COMPRESS_SO=/opt/vllm-moet/dsv41_sm120/moe_l2/libvmm_comp_alloc_sm120.so

# 2. Pre-compile Wave-2 PDL PCIe P2P all-reduce for Flash (H=5632, 1536) and Nano (H=3072, 768).
COPY --from=src /src/tools/dsv41_sm120/p2p_ar/ /opt/vllm-moet/dsv41_sm120/p2p_ar/
COPY --from=src /src/tools/nemochonk_sm120/p2p_ar_multi.py /opt/vllm-moet/nemochonk_sm120/p2p_ar_multi.py
RUN python3 -c "import sys; sys.path.insert(0, \"/opt/vllm-moet/nemochonk_sm120\"); import p2p_ar_multi as m; [m.build_for_width(w) for w in (5632, 3072, 1536, 768)]; print(\"p2p_ar_multi built\")" \
    && ls -lh /opt/vllm-moet/torch_extensions/vllm_moet_p2p_ar_sm120_h*/*.so

# 3. Pre-compile native SM120 W4A8 MXFP4xMXFP8 routed MoE V2 extension.
COPY --from=src /src/tools/nemochonk_sm120/moe_w4a8/ /opt/vllm-moet/nemochonk_sm120/moe_w4a8/
RUN python3 -c "import sys; sys.path.insert(0, \"/opt/vllm-moet/nemochonk_sm120/moe_w4a8\"); import nemochonk_moe_w4a8_sm120 as m; e = m._ext(); assert hasattr(e, \"moe_fused_decode\") and hasattr(e, \"moe_prefill\"); print(\"nemochonk_moe_w4a8_sm120 built\")" \
    && ls -lh /opt/vllm-moet/torch_extensions/vllm_moet_nemochonk_moe_w4a8_sm120/*.so

# 4. Pre-compile native SM120 Fused Rank-3 Householder GDP decode + small-N BF16/FP32 GEMV + cublasGemmEx BF16->FP32.
COPY --from=src /src/tools/nemochonk_sm120/gdp/ /opt/vllm-moet/nemochonk_sm120/gdp/
RUN python3 -c "import sys; sys.path.insert(0, \"/opt/vllm-moet/nemochonk_sm120/gdp\"); import nemochonk_gdp_sm120 as m; e = m._ext(); assert hasattr(e, \"gdp_decode_fp32\") and hasattr(e, \"bf16_small_n_gemv\") and hasattr(e, \"fp32_gate_gemv\") and hasattr(e, \"bf16_gate_gemv_f32out\") and hasattr(e, \"bf16_to_fp32_gemm\"); print(\"nemochonk_gdp_sm120 built\")" \
    && ls -lh /opt/vllm-moet/torch_extensions/vllm_moet_nemochonk_gdp_sm120/*.so

# 5. Pre-compile Fused P2P All-Reduce + Wide-Residual Write+Read+RMSNorm (TP4 & TP2, H=5632 & H=3072) extension.
COPY --from=src /src/tools/nemochonk_sm120/p2p_ar_wide/ /opt/vllm-moet/nemochonk_sm120/p2p_ar_wide/
RUN python3 -c "import sys; sys.path.insert(0, \"/opt/vllm-moet/nemochonk_sm120/p2p_ar_wide\"); import p2p_ar_wide_sm120 as m; e = m._ext(); assert hasattr(e, \"wait_reduce_wide_bf16\") and hasattr(e, \"push_tp2\") and hasattr(e, \"wait_reduce_tp2\") and hasattr(e, \"wait_reduce_wide_bf16_tp2\") and hasattr(e, \"allgather_small_f32\") and hasattr(e, \"allgather_bf16\"); print(\"p2p_ar_wide_sm120 built\")" \
    && ls -lh /opt/vllm-moet/torch_extensions/vllm_moet_nemochonk_p2p_ar_wide_sm120/*.so

# 6. Pre-compile Zero-SM Asymmetric Copy-Engine All-Reduce (CE-ALT) extension.
COPY --from=src /src/tools/nemochonk_sm120/ce_ar/ /opt/vllm-moet/nemochonk_sm120/ce_ar/
RUN python3 -c "import sys; sys.path.insert(0, \"/opt/vllm-moet/nemochonk_sm120/ce_ar\"); import ce_ar_sm120 as m; e = m._ext(); assert hasattr(e, \"wait_and_reduce3\") and hasattr(e, \"wait_and_add2\"); print(\"ce_ar_sm120 built\")" \
    && ls -lh /opt/vllm-moet/torch_extensions/vllm_moet_nemochonk_ce_ar_sm120/*.so

# 7. Apply anchored SM120 patchers (Zero-Plane 12+4 + NemoChonk SM120 Wave-3 stack).
COPY --from=src /src/tools/nemochonk_sm120/patch_vllm_nemochonk_sm120.py /opt/vllm-moet/nemochonk_sm120/patch_vllm_nemochonk_sm120.py
RUN VLLM_ROOT=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))") \
    && python3 /opt/vllm-moet/nemochonk_sm120/patch_vllm_nemochonk_sm120.py --root "$VLLM_ROOT" \
    && python3 /opt/vllm-moet/nemochonk_sm120/patch_vllm_nemochonk_sm120.py --root "$VLLM_ROOT" --check \
    && python3 /opt/vllm-moet/sm120_zplane/patch_vllm_zplane_bf16_sm120.py --root "$VLLM_ROOT" \
    && python3 /opt/vllm-moet/sm120_zplane/patch_vllm_zplane_bf16_sm120.py --root "$VLLM_ROOT" --check

LABEL org.opencontainers.image.title="vLLM-Moet NemoChonk-Flash SM120" \
      org.opencontainers.image.description="Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview on sm_120 (4x RTX PRO 6000)" \
      org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-images" \
      com.vllm-moet.source="https://github.com/kacper-daftcode/vLLM-Moet/tree/7d7957341786aad773e4ac10dedab7b73f4d07ea" \
      com.vllm-moet.nemochonk.moe-w4a8="2" \
      com.vllm-moet.nemochonk.gdp="2" \
      com.vllm-moet.nemochonk.p2p-ar="2" \
      com.vllm-moet.nemochonk.ce-ar="1" \
      com.vllm-moet.nemochonk.zplane-bf16="1"
