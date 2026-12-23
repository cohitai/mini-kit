#!/usr/bin/env bash
# Back up the small, irreplaceable model files from Ehrlich: to the Mac, then to a private Azure
# blob container (cool tier, ~1 GB, cents per month). Run from the Mac, signed in with `az login`.
#   SUFFIX=<same as create.sh> deploy/azure/backup-models.sh
# Backed up: the agent LoRA adapters (train_log.json included), the production segmenter and its
# seeds, the damage LoRAs, the confidence model. NOT backed up: the merged -fp8 models (~10 GB
# each; scripts/merge_lora.py rebuilds them from the adapters) and the HF base model (re-download).
# The container is private (no anonymous access); access is by your Azure login (RBAC), no keys.
set -euo pipefail
HOST=${HOST:-ehrlich}
SRC=${SRC:-mini-fin/models}
DEST=${DEST:-$HOME/minikit-models}
RG=${RG:-rg-veneres}
LOC=${LOC:-germanywestcentral}
SUFFIX=${SUFFIX:?set SUFFIX, the short word used in create.sh}
ST=stveneres$SUFFIX   # storage account: 3-24 lowercase letters and digits
KEEP=(agent-lora agent-lora-v2 agent-lora-v3 agent-lora-v4 agent-lora-v5 agent-lora-v6
      agent-lora-v6-seed1 agent-lora-v6-seed2 agent-lora-v7-seed0 agent-lora-v7-seed1 agent-lora-v7-seed2 agent-lora-v8-seed0 agent-lora-v8-seed1 agent-lora-v8-seed2
      segmenter-copypaste+sd-lora segmenter-copypaste+sd-lora-s1 segmenter-copypaste+sd-lora-s2
      damage-lora damage-lora-v2 confidence.json)

echo "1/3 Ehrlich -> $DEST"
mkdir -p "$DEST"
for m in "${KEEP[@]}"; do
  rsync -a --exclude checkpoints/ "$HOST:$SRC/$m" "$DEST/" 2>/dev/null || echo "  skip $m (not on $HOST)"
done
du -sh "$DEST"

echo "2/3 storage account $ST (created once)"
if ! az storage account show -n "$ST" -g "$RG" -o none 2>/dev/null; then
  az storage account create -n "$ST" -g "$RG" -l "$LOC" --sku Standard_LRS --kind StorageV2 \
    --access-tier Cool --allow-blob-public-access false --min-tls-version TLS1_2 -o none
  me=$(az ad signed-in-user show --query id -o tsv)
  az role assignment create --assignee "$me" --role "Storage Blob Data Contributor" \
    --scope "$(az storage account show -n "$ST" -g "$RG" --query id -o tsv)" -o none
  echo "  created; role assignment can take a minute to apply"
  sleep 60
fi
az storage container create --account-name "$ST" -n models --auth-mode login -o none

echo "3/3 upload"
az storage blob upload-batch --account-name "$ST" -d models -s "$DEST" --auth-mode login \
  --overwrite -o none
az storage blob list --account-name "$ST" -c models --auth-mode login \
  --query "length(@)" -o tsv | xargs echo "  blobs in container:"
