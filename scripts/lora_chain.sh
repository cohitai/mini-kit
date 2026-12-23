#!/usr/bin/env bash
# Train -> merge + FP8 -> serve -> eval, unattended; pings the phone via ntfy when done or failed.
# Usage (inside tmux, from the repo root, vLLM stopped): bash scripts/lora_chain.sh v3
set -o pipefail
V=${1:?usage: scripts/lora_chain.sh <version, e.g. v3>}
mkdir -p logs
LOG=logs/lora-$V.log
TOPIC=$(ssh -o BatchMode=yes -o ConnectTimeout=5 pi cat /etc/ntfy-topic 2>/dev/null)
ping() { [ -n "$TOPIC" ] && curl -s -m 10 "$@" "https://ntfy.sh/$TOPIC" >/dev/null; }

run() {
  docker compose stop vllm
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run --extra train python scripts/train_agent_lora.py --out "models/agent-lora-$V" &&
  uv run --extra train --extra quant python scripts/merge_lora.py \
    --adapter "models/agent-lora-$V" --out "models/agent-lora-$V-fp8" &&
  VLM_MODEL="/models/agent-lora-$V-fp8" docker compose up -d vllm &&
  echo "waiting for vLLM to load..." && sleep 240 && make smoke &&
  make eval EVAL_FLAGS=-q && make snapshot-eval
}

if run 2>&1 | tee "$LOG"; then
  ping -d "LoRA $V: trained, served, evaluated (see $LOG)"
else
  ping -H "Priority: high" -d "LoRA $V chain FAILED, see $LOG"
  exit 1
fi
