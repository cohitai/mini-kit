#!/usr/bin/env bash
# Damage LoRA, unattended: smoke test -> train -> 20 images/object -> QC + side-by-side -> commit
# the results -> ntfy ping. Usage (inside tmux, repo root, vLLM stopped):
#   bash scripts/damage_lora_chain.sh [extra train_damage_lora.py flags, e.g. --steps 2000]
set -o pipefail
mkdir -p logs
LOG=logs/damage-lora.log
TOPIC=$(ssh -o BatchMode=yes -o ConnectTimeout=5 pi cat /etc/ntfy-topic 2>/dev/null)
ping() { [ -n "$TOPIC" ] && curl -s -m 10 "$@" "https://ntfy.sh/$TOPIC" >/dev/null; }
PY="uv run --extra cv --extra synth python"

run() {
  echo "== smoke test (8 photos, 20 steps)" &&
  $PY scripts/train_damage_lora.py --limit 8 --variants 1 --steps 20 --out /tmp/damage-lora-smoke &&
  echo "== train" &&
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/train_damage_lora.py "$@" &&
  echo "== generate" && rm -rf data/damage/synth/sd-lora &&
  $PY scripts/synth_damage.py --method sd-lora --per-object 20 &&
  echo "== QC" &&
  uv run --extra cv python scripts/synth_qc.py --method sd-lora &&
  uv run --extra cv python scripts/synth_pairs.py --method sd-lora --n 16 &&
  git add evals/results/damage-lora-* evals/results/synth-sd-lora-* evals/results/synth-pairs-sd-lora-* &&
  git commit -qm "Damage LoRA: trained, sd-lora test (20/object) + QC" &&
  git pull --rebase --autostash -q && git push -q
}

if run "$@" 2>&1 | grep --line-buffered -v "^warning" | tee "$LOG"; then
  KEPT=$(grep -o '"kept_share": [0-9.]*' "$LOG" | tail -1)
  ping -d "Damage LoRA done, sd-lora QC $KEPT (pushed; see $LOG)"
else
  ping -H "Priority: high" -d "Damage LoRA chain FAILED, see $LOG"
  exit 1
fi
