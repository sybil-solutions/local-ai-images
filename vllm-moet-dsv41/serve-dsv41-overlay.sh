#!/bin/sh
# Zero-copy safetensors shard overlay wrapper for vllm serve.
# When a launch mounts the base checkpoint at /models-base (ro) and a drop-in
# shard overlay (e.g. trained DSpark MTP shards) at /models-dspark (ro), build
# a symlinked view in /models that overrides only the overlay's .safetensors
# shards, then exec `vllm serve "$@"`.
set -eu

if [ -d /models-base ] && [ -d /models-dspark ]; then
    mkdir -p /models
    for f in /models-base/*; do
        [ -e "$f" ] || continue
        ln -sfn "$f" "/models/$(basename "$f")"
    done
    overlay_count=0
    for f in /models-dspark/*.safetensors; do
        [ -e "$f" ] || continue
        ln -sfn "$f" "/models/$(basename "$f")"
        overlay_count=$((overlay_count + 1))
    done
    if [ "$overlay_count" -eq 0 ]; then
        echo "serve-dsv41-overlay.sh: no .safetensors files found in /models-dspark" >&2
        exit 1
    fi
fi

exec vllm serve "$@"
