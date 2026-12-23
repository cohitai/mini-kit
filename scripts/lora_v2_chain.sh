#!/usr/bin/env bash
# Day 7, unattended: LoRA v2 end to end, pings ntfy when done or failed.
#   1. VisA damage crops captioned by the teacher (73 % on the MVTec check vs 42 % local)
#   2. vLLM stopped (the GPU is needed), smoke test, LoRA v2 on VisA + MVTec with typed prompts
#   3. 100 images per object with LoRA v2, QC, side-by-side sheet
#   4. segmenter on copy-paste + LoRA v2, eval on the REAL test split, table
# Usage (tmux, repo root): bash scripts/lora_v2_chain.sh
set -o pipefail
mkdir -p logs
LOG=logs/lora-v2.log
TOPIC=$(ssh -o BatchMode=yes -o ConnectTimeout=5 pi cat /etc/ntfy-topic 2>/dev/null)
ping() { [ -n "$TOPIC" ] && curl -s -m 10 "$@" "https://ntfy.sh/$TOPIC" >/dev/null; }
PY="uv run --extra cv python"
SY="uv run --extra cv --extra synth python"

run() {
  echo "== 1. captions (teacher)" &&
  $PY scripts/caption_damage.py --teacher &&
  echo "== 2. LoRA v2" && docker compose stop vllm &&
  $SY scripts/train_damage_lora.py --sources visa,mvtec --typed --limit 16 --variants 1 \
    --steps 20 --val-every 10 --out /tmp/damage-lora-v2-smoke &&
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $SY scripts/train_damage_lora.py \
    --sources visa,mvtec --typed --steps 3000 --out models/damage-lora-v2 &&
  echo "== 3. generate with LoRA v2" && rm -rf data/damage/synth/sd-lora-v2 &&
  $SY scripts/synth_damage.py --method sd-lora --lora models/damage-lora-v2 \
    --name sd-lora-v2 --per-object 100 2>&1 | tail -2 &&
  $PY scripts/synth_qc.py --method sd-lora-v2 | tail -22 &&
  $PY scripts/synth_pairs.py --method sd-lora-v2 --n 16 &&
  echo "== 4. segmenter on copy-paste + LoRA v2" &&
  $PY scripts/train_segmenter.py --train copypaste,sd-lora-v2 --name copypaste+sd-lora-v2 &&
  $PY scripts/damage_eval.py --method segmenter --model models/segmenter-copypaste+sd-lora-v2 \
    >/dev/null &&
  python3 scripts/segmenter_table.py | tee evals/results/segmenter-table-latest.md &&
  git add evals/results/captions-* evals/results/damage-lora-* evals/results/synth-sd-lora-v2-* \
    evals/results/synth-pairs-sd-lora-v2-* evals/results/segmenter-* \
    evals/results/damage-segmenter-copypaste+sd-lora-v2-* &&
  git commit -qm "LoRA v2 (VisA + MVTec, typed prompts): train, generate, QC, segmenter, real-photo eval" &&
  git pull --rebase --autostash -q && git push -q
}

if run 2>&1 | grep --line-buffered -v "^warning" | tee "$LOG"; then
  ping -d "LoRA v2 chain done: $(grep '^| copypaste+sd-lora-v2 |' "$LOG" | tail -1 | cut -c1-200)"
else
  ping -H "Priority: high" -d "LoRA v2 chain FAILED, see $LOG"
  exit 1
fi
