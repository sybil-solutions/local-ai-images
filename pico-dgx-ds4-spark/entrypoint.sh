#!/usr/bin/env bash
set -euo pipefail

# pico-dgx-ds4-spark container entrypoint (4x NVIDIA DGX Spark, GB10 sm_121a, RoCEv2)
#
# Subcommands:
#   serve [extra dsgb10_rank args...]  Run rank r (PICO_RANK=0..3) with validated climb1214-e63
#                                      defaults; on rank 0 also launches dsfront unless
#                                      PICO_START_FRONT=0.
#   rank  [extra dsgb10_rank args...]  Run dsgb10_rank only (all 4 ranks).
#   front [extra dsfront args...]      Run dsfront OpenAI HTTP server only (rank 0).
#   <binary> [args...]                 Exec dsgb10_rank, dsfront, ring_test, dsw_convert,
#                                      dsw_verify, engram_pack, engram_e2e, python3, bash, sh.
#
# Key environment variables:
#   PICO_TRACK        lossless (default: 100% bit-exact, KL=0.00000 nats)
#                     kld80    (OEA_CAP=80,2,16 + BF16-RS, full-129K KL=0.0656 nats, off at C1)
#                     kld64    (S4-E63 OEA_E60 profile + SP4 + FP8 AG/head8, full-129K KL=0.0983 nats, off at C1)
#   PICO_RANK         0, 1, 2, or 3 (or omit to auto-detect from hostname via PICO_FLEET)
#   PICO_FLEET        Path to fleet.conf (default: /etc/pico/fleet.conf)
#   PICO_SOCKET       Unix socket between rank 0 and dsfront (default: /tmp/dsgb10-engine.sock)
#   PICO_LISTEN       dsfront bind addr (default: 127.0.0.1:18893; dsfront forbids 0.0.0.0)
#   PICO_TOKENIZER    Path to tokenizer.json (default: /models/DeepSeek-V4.1-Flash-1214/tokenizer.json)
#   PICO_MODEL_NAME   Served OpenAI model ID (default: deepseek-v4.1-flash-1214)
#   PICO_API_KEY_FILE Optional bearer token file for dsfront
#   PICO_START_FRONT  1 (default on rank 0 in 'serve' mode) or 0
#   PICO_SLOTS        Active session slots (default: 256; supports up to 1024)
#   PICO_BIG_SLOTS    Full-context slots (default: 1 of PICO_MAX_CTX, remainder 16K)

usage() {
  cat <<'EOF'
pico-dgx-ds4-spark (climb1214-e63) — DeepSeek-V4.1-Flash-1214 on 4x DGX Spark (GB10, sm_121a)

Usage:
  docker run --gpus all --network host --ipc host --cap-add IPC_LOCK \
    --ulimit memlock=-1:-1 --device /dev/infiniband:/dev/infiniband \
    -v /path/to/fleet.conf:/etc/pico/fleet.conf:ro \
    -v /path/to/dsgb10:/data/dsgb10 \
    -v /path/to/DeepSeek-V4.1-Flash-1214:/models/DeepSeek-V4.1-Flash-1214:ro \
    -e PICO_RANK=0 -e PICO_TRACK=kld64 \
    ghcr.io/sybil-solutions/pico-dgx-ds4-spark@sha256:<digest> serve

Modes:
  serve   Start dsgb10_rank (and dsfront on rank 0 unless PICO_START_FRONT=0)
  rank    Start dsgb10_rank only
  front   Start dsfront HTTP server only
  help    Show this message

Tracks (PICO_TRACK):
  lossless  100% bit-exact (OEA off, FP32 reduce-scatter, full-129K KL = 0.00000 nats)
  kld80     Hot-set mass-weighted OEA_CAP=80 + BF16-RS (KL = 0.0656 nats; exact at C1)
  kld64     S4-E63 40-layer convex OEA_E60 + SP4/FP8 AG (KL = 0.0983 nats; exact at C1)

Included binaries:
  dsgb10_rank, dsfront, ring_test, dsw_convert, dsw_verify, engram_pack, engram_e2e
EOF
}

export_common_env() {
  local track="${PICO_TRACK:-lossless}"

  # Validated climb1214 E01-E63 zero-KL common defaults (all overridable via container env)
  export DSGB10_BUDGET="${DSGB10_BUDGET:-1}"
  export DSGB10_END_EARLY="${DSGB10_END_EARLY:-1}"
  export DSGB10_FAST_RELEASE="${DSGB10_FAST_RELEASE:-1}"
  export DSGB10_BATCH_ACCEPT="${DSGB10_BATCH_ACCEPT:-1}"
  export DSGB10_CO_PREFILL="${DSGB10_CO_PREFILL:-1}"
  export DSGB10_CO_BATCH="${DSGB10_CO_BATCH:-1}"
  export DSGB10_CO_BATCH_TOK="${DSGB10_CO_BATCH_TOK:-1}"
  export DSGB10_CO_WAIT_MS="${DSGB10_CO_WAIT_MS:-5}"
  export DSGB10_CO_ATTN_FAST="${DSGB10_CO_ATTN_FAST:-1}"
  export DSGB10_COPF_PACK_SINGLE="${DSGB10_COPF_PACK_SINGLE:-1}"
  export DSGB10_COPF_BATCH_HEAD="${DSGB10_COPF_BATCH_HEAD:-1}"
  export DSGB10_COPF_HEAD8="${DSGB10_COPF_HEAD8:-1}"
  export DSGB10_COPF_OEA_U="${DSGB10_COPF_OEA_U:-0}"
  export DSGB10_COPF_SKIP_SPEC_MIN="${DSGB10_COPF_SKIP_SPEC_MIN:-256}"

  export DSGB10_FUSE_RS="${DSGB10_FUSE_RS:-1}"
  export DSGB10_FUSE_WOB_RS="${DSGB10_FUSE_WOB_RS:-1}"
  export DSGB10_FUSE_HC="${DSGB10_FUSE_HC:-2}"
  export DSGB10_FUSE_HC_NORM="${DSGB10_FUSE_HC_NORM:-0}"
  export DSGB10_HC_STREAM="${DSGB10_HC_STREAM:-1}"
  export DSGB10_HC_SPLIT_LIGHT="${DSGB10_HC_SPLIT_LIGHT:-1}"
  export DSGB10_HC_SPLIT_R="${DSGB10_HC_SPLIT_R:-8}"
  export DSGB10_HC_BULK_R="${DSGB10_HC_BULK_R:-0}"
  export DSGB10_L2_PERSIST="${DSGB10_L2_PERSIST:-0}"
  export DSGB10_L2_PERSIST_ROWS="${DSGB10_L2_PERSIST_ROWS:-0}"
  export DSGB10_L2PF_WIDE="${DSGB10_L2PF_WIDE:-0}"

  export DSGB10_BATCH_ECON="${DSGB10_BATCH_ECON:-1}"
  export DSGB10_BATCH_SFLOOR="${DSGB10_BATCH_SFLOOR:-0.05}"
  export DSGB10_BUCKET_ECON="${DSGB10_BUCKET_ECON:-1}"
  export DSGB10_BUCKET_EMA="${DSGB10_BUCKET_EMA:-1}"
  export DSGB10_BUCKET_PAD_FLOOR="${DSGB10_BUCKET_PAD_FLOOR:-0.05}"

  export DSGB10_DRAFT_WENTS="${DSGB10_DRAFT_WENTS:-192}"
  export DSGB10_DRAFT_S2="${DSGB10_DRAFT_S2:-7}"
  export DSGB10_DRAFT_HI_S="${DSGB10_DRAFT_HI_S:-3}"
  export DSGB10_DRAFT_HI="${DSGB10_DRAFT_HI:-6}"
  export DSGB10_DRAFT_MAX="${DSGB10_DRAFT_MAX:-7}"
  export DSGB10_DRAFT_MAXB="${DSGB10_DRAFT_MAXB:-7}"
  export DSGB10_DRAFT_DYN="${DSGB10_DRAFT_DYN:-5}"
  export DSGB10_DRAFT1="${DSGB10_DRAFT1:-6}"
  export DSGB10_DRAFT_CAP_W="${DSGB10_DRAFT_CAP_W:-640}"
  export DSGB10_DRAFT_MIN_ND="${DSGB10_DRAFT_MIN_ND:-1}"
  export DSGB10_DRAFT_SKIP_S="${DSGB10_DRAFT_SKIP_S:-256}"
  export DSGB10_ACCEPT_SKIP_ND0="${DSGB10_ACCEPT_SKIP_ND0:-1}"
  export DSGB10_DRAFT_WIDE_GEMM="${DSGB10_DRAFT_WIDE_GEMM:-2}"
  export DSGB10_DRAFT_FAST="${DSGB10_DRAFT_FAST:-1}"
  export DSGB10_DRAFT_TOP3="${DSGB10_DRAFT_TOP3:-1}"
  export DSGB10_DRAFT_OEA_CAP="${DSGB10_DRAFT_OEA_CAP:-24}"
  export DSGB10_DRAFT_OEA_HARD="${DSGB10_DRAFT_OEA_HARD:-1}"
  export DSGB10_DRAFT_HEAD8_FP8="${DSGB10_DRAFT_HEAD8_FP8:-1}"
  export DSGB10_DRAFT_AR_FP8="${DSGB10_DRAFT_AR_FP8:-1}"
  export DSGB10_DRAFT_PREP1="${DSGB10_DRAFT_PREP1:-1}"
  export DSGB10_DRAFT_ATTN1="${DSGB10_DRAFT_ATTN1:-1}"
  export DSGB10_DRAFT_ACC_GEMM="${DSGB10_DRAFT_ACC_GEMM:-1}"
  export DSGB10_DRAFT_STAGE="${DSGB10_DRAFT_STAGE:-1}"
  export DSGB10_MARKOV_GRP="${DSGB10_MARKOV_GRP:-0}"
  export DSGB10_MARKOV_SWIZZLE="${DSGB10_MARKOV_SWIZZLE:-1}"

  export DSGB10_CF_BATCH="${DSGB10_CF_BATCH:-1}"
  export DSGB10_CF_MLP="${DSGB10_CF_MLP:-/opt/pico/cfmlp_1214.bin}"
  export DSGB10_CF_ALPHA="${DSGB10_CF_ALPHA:-1.0}"
  export DSGB10_HEAD4_C1="${DSGB10_HEAD4_C1:-1}"
  export DSGB10_HEAD4_BATCH="${DSGB10_HEAD4_BATCH:-2}"
  export DSGB10_HEADG="${DSGB10_HEADG:-2}"
  export DSGB10_HEADG_128="${DSGB10_HEADG_128:-1}"
  export DSGB10_HEADG_256="${DSGB10_HEADG_256:-1}"

  export DSGB10_WIDE="${DSGB10_WIDE:-1024}"
  export DSGB10_WIDE_SP4="${DSGB10_WIDE_SP4:-192}"
  export DSGB10_WIDE_SH="${DSGB10_WIDE_SH:-1}"
  export DSGB10_WIDE_AR="${DSGB10_WIDE_AR:-2}"
  export DSGB10_AR_BULK="${DSGB10_AR_BULK:-8,12}"
  export DSGB10_AR_BULK_OPT="${DSGB10_AR_BULK_OPT:-1}"
  export DSGB10_AR_ROWS_CTA="${DSGB10_AR_ROWS_CTA:-48}"
  export DSGB10_AR_PIPE="${DSGB10_AR_PIPE:-2}"
  export DSGB10_AR_PIPE2_MIN="${DSGB10_AR_PIPE2_MIN:-256}"
  export DSGB10_FFN_STRIPE_AR="${DSGB10_FFN_STRIPE_AR:-0}"
  export DSGB10_A2A_SKIP_SELF="${DSGB10_A2A_SKIP_SELF:-1}"
  export DSGB10_RS_SKIP_SELF="${DSGB10_RS_SKIP_SELF:-1}"
  export DSGB10_AG_FAST="${DSGB10_AG_FAST:-1}"
  export DSGB10_AG_MULTI_CTA="${DSGB10_AG_MULTI_CTA:-48}"
  export DSGB10_AG_OVL_CTA="${DSGB10_AG_OVL_CTA:-48}"
  export DSGB10_AG_ATTN_CTA="${DSGB10_AG_ATTN_CTA:-4}"
  export DSGB10_AG_GL_CTA="${DSGB10_AG_GL_CTA:-16}"

  export DSGB10_FP8_M_INTERLEAVE="${DSGB10_FP8_M_INTERLEAVE:-1}"
  export DSGB10_FP8_TAIL64="${DSGB10_FP8_TAIL64:-1}"
  export DSGB10_FP8_M64="${DSGB10_FP8_M64:-23}"
  export DSGB10_SH_BM_MIN="${DSGB10_SH_BM_MIN:-256}"
  export DSGB10_WOA_TILE="${DSGB10_WOA_TILE:-0}"
  export DSGB10_WOB3_ADD="${DSGB10_WOB3_ADD:-6}"
  export DSGB10_GATE_T64="${DSGB10_GATE_T64:-2}"
  export DSGB10_RMSNORM_FAST="${DSGB10_RMSNORM_FAST:-1}"
  export DSGB10_QA_SMALL_TILE="${DSGB10_QA_SMALL_TILE:-1}"
  export DSGB10_IDX_WIDE="${DSGB10_IDX_WIDE:-1}"
  export DSGB10_ATTN_FAST="${DSGB10_ATTN_FAST:-6}"
  export DSGB10_ATTN_KV_STREAM="${DSGB10_ATTN_KV_STREAM:-0}"
  export DSGB10_ATTN_WIDE_SPLIT="${DSGB10_ATTN_WIDE_SPLIT:-1}"

  export DSGB10_MOE_WIDE16="${DSGB10_MOE_WIDE16:-0}"
  export DSGB10_MOE_FUSED_BKT="${DSGB10_MOE_FUSED_BKT:-1}"
  export DSGB10_MOE_BKT_FAST="${DSGB10_MOE_BKT_FAST:-1}"
  export DSGB10_MOE_DOWN_OPT="${DSGB10_MOE_DOWN_OPT:-1}"
  export DSGB10_MOE_DOWN_PIPE="${DSGB10_MOE_DOWN_PIPE:-2}"
  export DSGB10_MOE_SHORT_LONG="${DSGB10_MOE_SHORT_LONG:-1}"
  export DSGB10_MOE_UP_TIGHT="${DSGB10_MOE_UP_TIGHT:-1}"
  export DSGB10_MOE_CARVEOUT="${DSGB10_MOE_CARVEOUT:-1}"
  export DSGB10_MOE_BM="${DSGB10_MOE_BM:-64}"
  export DSGB10_MOE_BM_MAX32="${DSGB10_MOE_BM_MAX32:-512}"
  export DSGB10_MOE_DOWN_WEF="${DSGB10_MOE_DOWN_WEF:-2}"
  export DSGB10_MOE_UP_WEF="${DSGB10_MOE_UP_WEF:-2}"
  export DSGB10_MOE_UP_KU2="${DSGB10_MOE_UP_KU2:-0}"

  export DSGB10_SP4_WOB_A2A="${DSGB10_SP4_WOB_A2A:-1}"
  export DSGB10_SP4_FFN_GRPS="${DSGB10_SP4_FFN_GRPS:-2}"
  export DSGB10_SP4_WSH="${DSGB10_SP4_WSH:-2}"
  export DSGB10_SP4_AG_OVL="${DSGB10_SP4_AG_OVL:-1}"
  export DSGB10_SP4_RSB="${DSGB10_SP4_RSB:-16,24,48}"
  export DSGB10_SP4_FFN_TAIL_CB="${DSGB10_SP4_FFN_TAIL_CB:-12}"
  export DSGB10_SP4_AG_GL="${DSGB10_SP4_AG_GL:-0}"

  export DSGB10_PF_TUNE="${DSGB10_PF_TUNE:-hc,small,down=512,upf=1}"
  export DSGB10_PF_RSB="${DSGB10_PF_RSB:-32,8,24}"
  export DSGB10_PF_AG_OVL="${DSGB10_PF_AG_OVL:-1}"
  export DSGB10_PF_AG_ATTN_OVL="${DSGB10_PF_AG_ATTN_OVL:-0}"
  export DSGB10_PF_KV_OVL="${DSGB10_PF_KV_OVL:-0}"
  export DSGB10_PF_SH_OVL="${DSGB10_PF_SH_OVL:-0}"
  export DSGB10_PF_QNORM_FUSE="${DSGB10_PF_QNORM_FUSE:-0}"
  export DSGB10_PF_COMB_T512="${DSGB10_PF_COMB_T512:-1}"
  export DSGB10_PF_COMB_LAST_CTA="${DSGB10_PF_COMB_LAST_CTA:-48}"
  export DSGB10_PF_COMB_TAIL_CB="${DSGB10_PF_COMB_TAIL_CB:-0}"
  export DSGB10_PF_AG_GL="${DSGB10_PF_AG_GL:-0}"

  export DSGB10_MIXED_PREFILL="${DSGB10_MIXED_PREFILL:-1}"
  export DSGB10_MIXED_OVERLAP="${DSGB10_MIXED_OVERLAP:-1}"
  export DSGB10_MIXED_CHUNK="${DSGB10_MIXED_CHUNK:-8}"
  export DSGB10_MIXED_MIN_S="${DSGB10_MIXED_MIN_S:-12}"
  export DSGB10_MIXED_MAX_P="${DSGB10_MIXED_MAX_P:-127}"
  export DSGB10_MIXED_MIN_FREE="${DSGB10_MIXED_MIN_FREE:-0}"

  export DSGB10_PAUSE_EMIT_AHEAD="${DSGB10_PAUSE_EMIT_AHEAD:-1}"
  export DSGB10_PAUSE_KEEP_DRAFTS="${DSGB10_PAUSE_KEEP_DRAFTS:-1}"
  export DSGB10_PAUSE_HOLD_MS="${DSGB10_PAUSE_HOLD_MS:-400}"
  export DSGB10_PAUSE_HOLD_MIN_N="${DSGB10_PAUSE_HOLD_MIN_N:-256}"
  export DSGB10_PAUSE_STATS="${DSGB10_PAUSE_STATS:-1}"

  export DSGB10_CERT="${DSGB10_CERT:-1}"
  export DSGB10_RING_DIRECT="${DSGB10_RING_DIRECT:-2}"
  export DSGB10_RING_RSBAL="${DSGB10_RING_RSBAL:-1}"
  export DSGB10_L2PF="${DSGB10_L2PF:-d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60}"
  export DSGB10_GSAMPLE="${DSGB10_GSAMPLE:-1}"
  export DSGB10_GCOUPLE="${DSGB10_GCOUPLE:-0.8}"
  export DSGB10_GATE_SEP="${DSGB10_GATE_SEP:-1}"
  export DSGB10_COPY="${DSGB10_COPY:-0}"
  export DSGB10_COPY_SHARED="${DSGB10_COPY_SHARED:-0}"
  export DSGB10_WIDE_COST="${DSGB10_WIDE_COST:-19.0,3.13,57.3,1.50}"

  case "${track}" in
    lossless)
      export DSGB10_FUSE_RS_BF16="${DSGB10_FUSE_RS_BF16:-0}"
      export DSGB10_PF_RS_BF16="${DSGB10_PF_RS_BF16:-0}"
      export DSGB10_SP4_RS_BF16="${DSGB10_SP4_RS_BF16:-0}"
      export DSGB10_AR_AG_FP8="${DSGB10_AR_AG_FP8:-0}"
      export DSGB10_AG_QNORM_FP8="${DSGB10_AG_QNORM_FP8:-0}"
      export DSGB10_WIDE_HEAD8="${DSGB10_WIDE_HEAD8:-0}"
      export DSGB10_NORM_EXACT="${DSGB10_NORM_EXACT:-1}"
      export DSGB10_WIDE_EXACT="${DSGB10_WIDE_EXACT:-95}"
      export DSGB10_WIDE_EXACT_MT="${DSGB10_WIDE_EXACT_MT:-2}"
      export DSGB10_EXACT_SOLO="${DSGB10_EXACT_SOLO:-136}"
      export DSGB10_WIDE_CONCAVE="${DSGB10_WIDE_CONCAVE:-52.0,1.45,64,0.95,112,0.50}"
      ;;
    kld80)
      export DSGB10_OEA_CAP="${DSGB10_OEA_CAP:-80,2,16}"
      export DSGB10_OEA_CAP_FAST="${DSGB10_OEA_CAP_FAST:-1}"
      export DSGB10_OEA_CAP_MASS="${DSGB10_OEA_CAP_MASS:-1}"
      export DSGB10_OEA_PF_BOOST="${DSGB10_OEA_PF_BOOST:-2}"
      export DSGB10_MOE_CAP_GRID="${DSGB10_MOE_CAP_GRID:-1}"
      export DSGB10_COPF_OEA_CAP="${DSGB10_COPF_OEA_CAP:-1}"
      export DSGB10_FUSE_RS_BF16="${DSGB10_FUSE_RS_BF16:-1}"
      export DSGB10_PF_RS_BF16="${DSGB10_PF_RS_BF16:-1}"
      export DSGB10_SP4_RS_BF16="${DSGB10_SP4_RS_BF16:-1}"
      export DSGB10_AR_AG_FP8="${DSGB10_AR_AG_FP8:-1}"
      export DSGB10_AG_QNORM_FP8="${DSGB10_AG_QNORM_FP8:-1}"
      export DSGB10_WIDE_HEAD8="${DSGB10_WIDE_HEAD8:-2}"
      export DSGB10_WIDE_HEAD8_MIN="${DSGB10_WIDE_HEAD8_MIN:-64}"
      export DSGB10_NORM_EXACT="${DSGB10_NORM_EXACT:-0}"
      export DSGB10_WIDE_EXACT="${DSGB10_WIDE_EXACT:-0}"
      export DSGB10_EXACT_SOLO="${DSGB10_EXACT_SOLO:-0}"
      export DSGB10_WIDE_CONCAVE="${DSGB10_WIDE_CONCAVE:-52.0,0.50,64,0.32,112,0.20}"
      ;;
    kld64)
      export DSGB10_OEA_CAP="${DSGB10_OEA_CAP:-64,2,16}"
      export DSGB10_OEA_CAP_FAST="${DSGB10_OEA_CAP_FAST:-1}"
      export DSGB10_OEA_CAP_MASS="${DSGB10_OEA_CAP_MASS:-1}"
      export DSGB10_OEA_PF_BOOST="${DSGB10_OEA_PF_BOOST:-2}"
      export DSGB10_OEA_CAP_PROFILE="${DSGB10_OEA_CAP_PROFILE:-80,80,56,56,56,56,53,53,53,53,53,56,56,56,56,56,61,61,61,61,61,61,61,61,61,57,57,57,57,57,60,60,60,60,60,78,78,78,92,92}"
      export DSGB10_MOE_CAP_GRID="${DSGB10_MOE_CAP_GRID:-1}"
      export DSGB10_COPF_OEA_CAP="${DSGB10_COPF_OEA_CAP:-1}"
      export DSGB10_FUSE_RS_BF16="${DSGB10_FUSE_RS_BF16:-1}"
      export DSGB10_PF_RS_BF16="${DSGB10_PF_RS_BF16:-1}"
      export DSGB10_SP4_RS_BF16="${DSGB10_SP4_RS_BF16:-1}"
      export DSGB10_AR_AG_FP8="${DSGB10_AR_AG_FP8:-1}"
      export DSGB10_AG_QNORM_FP8="${DSGB10_AG_QNORM_FP8:-1}"
      export DSGB10_WIDE_HEAD8="${DSGB10_WIDE_HEAD8:-2}"
      export DSGB10_WIDE_HEAD8_MIN="${DSGB10_WIDE_HEAD8_MIN:-64}"
      export DSGB10_NORM_EXACT="${DSGB10_NORM_EXACT:-0}"
      export DSGB10_WIDE_EXACT="${DSGB10_WIDE_EXACT:-0}"
      export DSGB10_EXACT_SOLO="${DSGB10_EXACT_SOLO:-0}"
      export DSGB10_WIDE_CONCAVE="${DSGB10_WIDE_CONCAVE:-52.0,0.50,64,0.29,128,0.135}"
      ;;
    *)
      echo "error: unknown PICO_TRACK='${track}' (expected lossless, kld80, or kld64)" >&2
      exit 2
      ;;
  esac
}

build_rank_cmd() {
  local fleet="${PICO_FLEET:-/etc/pico/fleet.conf}"
  local sock="${PICO_SOCKET:-/tmp/dsgb10-engine.sock}"
  RANK_CMD=(
    /opt/pico/bin/dsgb10_rank
    --fleet "${fleet}"
    --mode serve
    --socket "${sock}"
    --max-ctx "${PICO_MAX_CTX:-1048576}"
    --slots "${PICO_SLOTS:-256}"
    --big-slots "${PICO_BIG_SLOTS:-1}"
    --prefill-rows "${PICO_PREFILL_ROWS:-8192}"
    --session-gib "${PICO_SESSION_GIB:-8}"
    --session-margin-gib "${PICO_SESSION_MARGIN_GIB:-6}"
    --disk-gib "${PICO_DISK_GIB:-24}"
    --draft-head4
    --draft-markov8
  )
  if [ -n "${PICO_RANK:-}" ]; then
    RANK_CMD+=(--rank "${PICO_RANK}")
  fi
}

build_front_cmd() {
  local sock="${PICO_SOCKET:-/tmp/dsgb10-engine.sock}"
  local listen="${PICO_LISTEN:-127.0.0.1:18893}"
  local tok="${PICO_TOKENIZER:-/models/DeepSeek-V4.1-Flash-1214/tokenizer.json}"
  local name="${PICO_MODEL_NAME:-deepseek-v4.1-flash-1214}"
  FRONT_CMD=(
    /opt/pico/bin/dsfront serve
    --listen "${listen}"
    --engine-socket "${sock}"
    --tokenizer "${tok}"
    --model-name "${name}"
    --encoding "${PICO_ENCODING:-1017}"
    --prediction
  )
  if [ "${PICO_THINKING:-1}" = "1" ]; then
    FRONT_CMD+=(--thinking)
  else
    FRONT_CMD+=(--no-thinking)
  fi
  if [ -n "${PICO_API_KEY_FILE:-}" ]; then
    FRONT_CMD+=(--api-key-file "${PICO_API_KEY_FILE}")
  fi
}

cmd="${1:-help}"
case "${cmd}" in
  help|-h|--help)
    usage
    exit 0
    ;;
  rank)
    shift
    export_common_env
    build_rank_cmd
    exec "${RANK_CMD[@]}" "$@"
    ;;
  front)
    shift
    build_front_cmd
    exec "${FRONT_CMD[@]}" "$@"
    ;;
  serve)
    shift
    export_common_env
    build_rank_cmd
    start_front="${PICO_START_FRONT:-}"
    if [ -z "${start_front}" ]; then
      if [ "${PICO_RANK:-0}" = "0" ]; then
        start_front=1
      else
        start_front=0
      fi
    fi
    if [ "${start_front}" = "1" ]; then
      build_front_cmd
      "${RANK_CMD[@]}" "$@" &
      rank_pid=$!
      "${FRONT_CMD[@]}" &
      front_pid=$!
      trap 'kill -TERM "${rank_pid}" "${front_pid}" 2>/dev/null || true' TERM INT
      wait -n "${rank_pid}" "${front_pid}"
      rc=$?
      kill -TERM "${rank_pid}" "${front_pid}" 2>/dev/null || true
      wait || true
      exit "${rc}"
    else
      exec "${RANK_CMD[@]}" "$@"
    fi
    ;;
  dsgb10_rank|dsfront|ring_test|dsw_convert|dsw_verify|engram_pack|engram_e2e|python3|bash|sh)
    exec "$@"
    ;;
  *)
    echo "error: unknown subcommand '${cmd}' (run with 'help' for usage)" >&2
    exit 2
    ;;
esac
