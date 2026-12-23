#!/usr/bin/env bash
# One-time setup on the 4090: join the tailnet as minifin-gpu and check Docker GPU access.
# Usage: TS_AUTHKEY=tskey-auth-... make gpu-setup
set -euo pipefail
: "${TS_AUTHKEY:?set TS_AUTHKEY to the tag:gpu auth key}"

if ! command -v tailscale >/dev/null; then
  curl -fsSL https://tailscale.com/install.sh | sh
fi
sudo tailscale up --authkey="$TS_AUTHKEY" --hostname=minifin-gpu --advertise-tags=tag:gpu --ssh
echo "tailscale ip: $(tailscale ip -4)"

docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
echo "OK: docker sees the GPU. Next: put GPU_API_KEY in .env, then make gpu-serve"
