#!/usr/bin/env bash
# Download the Olist dataset from Kaggle into data/olist (needs ~/.kaggle/kaggle.json).
set -euo pipefail
dest=data/olist
if [ -f "$dest/olist_orders_dataset.csv" ]; then
  echo "olist: already in $dest"
  exit 0
fi
mkdir -p "$dest"
uv run --extra data kaggle datasets download -d olistbr/brazilian-ecommerce -p "$dest" --unzip
ls -1 "$dest"
