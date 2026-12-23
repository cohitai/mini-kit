#!/usr/bin/env bash
# Ship the code to the VM and (re)start the stack. Run from the repo root on Ehrlich or the Mac,
# over Tailscale SSH (the VM has no public SSH).
#   deploy/azure/push.sh            (KV= and SITE= override the defaults below)
set -euo pipefail
HOST=${HOST:-vm-veneres}
KV=${KV:-kv-veneres-xx00}
SITE=${SITE:-demo.itaicohenai.com, veneres-xx00.germanywestcentral.cloudapp.azure.com}
# Only what the image and compose need (allow-list): a stray big folder can't stall the upload.
# Excluded paths on the VM (models/, data/) are left alone by --delete.
uv run python scripts/eval_summaries.py   # admin page: eval history + deployed commit
echo "push: code -> $HOST"
rsync -az --delete --exclude '__pycache__' \
  --include '/Dockerfile' --include '/.dockerignore' --include '/pyproject.toml' \
  --include '/uv.lock' --include '/README.md' \
  --include '/app/***' --include '/kb/***' --include '/scripts/***' --include '/db/***' \
  --include '/deploy/***' --exclude '*' \
  ./ "azureuser@$HOST:/opt/veneres/repo/"
[ ! -f models/confidence.json ] || rsync -az models/confidence.json "azureuser@$HOST:/opt/veneres/repo/models/"
echo "push: models and demo files"
# The damage segmenter (DAMAGE_MODEL, ~110 MB) and the demo's receipt and photos.
dm=$(grep -E '^DAMAGE_MODEL=' .env 2>/dev/null | cut -d= -f2- || true)  # no line: the default
dm=${dm:-models/segmenter-copypaste+sd-lora}
[ ! -d "$dm" ] || rsync -az "$dm" "azureuser@$HOST:/opt/veneres/repo/models/"
[ ! -d data/demo ] || rsync -az data/demo "azureuser@$HOST:/opt/veneres/repo/data/"
echo "push: secrets from $KV, then rebuild on the VM (5-10 min)"
ssh "azureuser@$HOST" "/opt/veneres/repo/deploy/azure/up.sh $KV '$SITE'"
# And from outside, through Caddy and the domain, as a visitor would.
url="https://${SITE%%,*}"
for _ in $(seq 12); do curl -sf -m 8 "$url/health" >/dev/null && break; sleep 5; done
curl -sf -m 8 "$url/health" >/dev/null || { echo "push: $url/health does not answer" >&2; exit 1; }
echo "live: https://${SITE%%,*}"
