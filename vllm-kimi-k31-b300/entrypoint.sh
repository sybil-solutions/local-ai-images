#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  prepare-dspark-mxfp8)
    shift
    exec python3 /opt/kimi-b300/prepare_dspark_mxfp8.py prepare "$@"
    ;;
  verify-dspark-mxfp8)
    shift
    exec python3 /opt/kimi-b300/prepare_dspark_mxfp8.py verify "$@"
    ;;
  vllm)
    shift
    exec vllm "$@"
    ;;
  *)
    exec vllm serve "$@"
    ;;
esac
