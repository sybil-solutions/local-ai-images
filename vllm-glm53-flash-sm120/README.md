# vllm-glm53-flash-sm120

Attested SM120 (`linux/amd64`, CUDA 13.4.1, B12X, PyTorch 2.14, vLLM + FlashInfer + CSF loader) container for `nvidia/GLM-5.3-Flash-FP4-Local` (320B total / 18B active hybrid KDA + MLA-DSA MoE, 1M context, built-in MTP, native Vision) on 2x NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120).

- **v1**: Pinned base `ghcr.io/local-inference-lab/vllm@sha256:745feb916ee816f5409fd58386114be4f22fbede7f9c0e0a7b8c4fe8dac0fb29` (`release-10152026`) with `/opt/venv/bin/vllm` entrypoint.
- **v2**: Adds opt-in SM120 runtime hooks in `/opt/venv/lib/python3.12/site-packages/sitecustomize.py` (all disabled by default unless toggled via env var):
  - `SERO_KDA_GATE_OVERLAP_FULL_CG=1` & `SERO_KDA_FULL_SIDE_OVERLAP=1`: side-stream KDA gate/projection overlap inside monolithic FULL CUDA graphs
  - `SERO_CSF_PREFETCH_W4A4_MIN_TOKENS=<M>`: optional side-stream W4A4 NVFP4-CSF scale prefetch
  - `SERO_MHC_OPT_SM120=1`: selective b12x mHC split-K (`48 <= tokens < 256`)
  - `SERO_MTP_NVFP4_DRAFT_HEAD=1` & `SERO_MTP_VOCAB_PARALLEL_DRAFT=1`: independent NVFP4 W4A16 draft-only LM head (target verifier LM head stays untouched MXFP8) + vocab-parallel draft sampling
  - `SERO_KDA_COMMIT_ASYNC=1` & `SERO_ALLOW_ALIGNED_RECOVERSSM=1`: aligned RecoverSSM checkpointing + async KDA commit overlap
  - `LMCACHE_MIN_CHECKPOINT_TOKENS=<N>` & `SERO_LMCACHE_BYPASS_BOUNDARY_RESERVE=1`: short-prompt LMCache & boundary reserve bypass for high-concurrency slots (`SEQS=64`, `1.07M` GPU KV tokens, `C64 1,341 agg / 1,646 dec tok/s`)
