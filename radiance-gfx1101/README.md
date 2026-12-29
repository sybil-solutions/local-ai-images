# Radiance on RX 7800 XT

This build replaces Radiance 2.14.0's RDNA3 library with a gfx1101 build.
During IQ-R mixture-of-experts decode, each wave uses two ballots to find the
expert owning a sorted row. The first row of each run within a 16-row tile
does the work. This removes a block barrier and leaves prefill unchanged.

The default profile serves one text sequence of up to 131,072 tokens
(input and output combined). It uses an i4r KV cache, tiered experts and
an adaptive DFlash2 window of up to seven proposals. Reasoning defaults
to off. Throughput varies with draft acceptance, context and disk access.

## Build and check

Use Linux with a working AMD GPU driver and Docker. The tested setup has
16 GB VRAM, 32 GiB system RAM and NVMe storage. From the repository root,
select the render node corresponding to the card's PCI address.

```sh
docker build -t local-radiance-gfx1101:pr ./radiance-gfx1101
ls -l /dev/dri/by-path
render=/dev/dri/renderD129  # replace with your RX 7800 XT's node
docker run --rm --network none --device=/dev/kfd --device="$render" \
  --entrypoint r3d_selftest local-radiance-gfx1101:pr \
  /opt/radiance/share/radiance/kernels/libr3d.so --case moe_iqr
```

The numerical check includes Qwen4 gate/up and down projections with
256 and 252 experts respectively. On hosts with restricted device access,
pass the numeric device group IDs to Docker with `--group-add`.

## Serve Qwen4-35B-A3B IQ3R

Review the [model card](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4)
before downloading. The weights are separate from the image. Use a fresh
directory on fast storage with at least 41 GB free.

```sh
mkdir -p models
curl -fL -o models/qwen4.rad https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4/resolve/55a158458c48806f745b01dc5112ec418991bf88/qwen4-35b-a3b-iq3r-v4-df2-1215.rad
echo '0be3650d8392a75be74faf43388d913a2fe76331567e2d2672c9436bfacfd852  models/qwen4.rad' | sha256sum -c -

docker run --rm --device=/dev/kfd --device="$render" \
  --ulimit memlock=-1:-1 --cap-drop=ALL --security-opt=no-new-privileges \
  -p 127.0.0.1:18096:8096 -v "$PWD/models/qwen4.rad:/models/qwen4.rad:ro" \
  local-radiance-gfx1101:pr
```

In a second terminal, wait for the model to be resident before sending chat.

```sh
curl -fsS http://127.0.0.1:18096/health
curl -fsS http://127.0.0.1:18096/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 17 + 25?"}],"temperature":0}'
```
