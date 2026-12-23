#!/usr/bin/env bash
# Day 7, unattended: waits for running synthetic-data jobs, then for each training mix
# (copy-paste; copy-paste + SDXL LoRA) trains the segmenter and evaluates it on the REAL VisA
# test split; commits the results and pings ntfy. Usage (tmux, repo root):
#   bash scripts/segmenter_chain.sh
set -o pipefail
mkdir -p logs
LOG=logs/segmenter.log
TOPIC=$(ssh -o BatchMode=yes -o ConnectTimeout=5 pi cat /etc/ntfy-topic 2>/dev/null)
ping() { [ -n "$TOPIC" ] && curl -s -m 10 "$@" "https://ntfy.sh/$TOPIC" >/dev/null; }
PY="uv run --extra cv python"

run() {
  while pgrep -f "scripts/synth_(damage|qc).py" >/dev/null; do
    echo "waiting for synthetic-data jobs..."; sleep 60
  done
  echo "== smoke test" &&
  $PY scripts/train_segmenter.py --train copypaste --name smoke --limit 32 --epochs 1 &&
  rm -rf models/segmenter-smoke evals/results/segmenter-smoke-* &&
  for mix in copypaste copypaste,sd-lora; do
    name=${mix/,/+}
    echo "== train $name" &&
    $PY scripts/train_segmenter.py --train "$mix" &&
    echo "== eval $name on real photos" &&
    $PY scripts/damage_eval.py --method segmenter --model "models/segmenter-$name" | tail -40 ||
    return 1
  done &&
  git add evals/results/segmenter-* evals/results/damage-segmenter-* &&
  git commit -qm "Segmenter (Day 7): trained on copy-paste and on copy-paste + SDXL LoRA, real-photo eval" &&
  git pull --rebase --autostash -q && git push -q
}

if run 2>&1 | grep --line-buffered -v "^warning" | tee "$LOG"; then
  AUC=$(grep -o '"image_auroc": [0-9.]*' "$LOG" | tr '\n' ' ')
  ping -d "Segmenter chain done: $AUC (pushed; see $LOG)"
else
  ping -H "Priority: high" -d "Segmenter chain FAILED, see $LOG"
  exit 1
fi
