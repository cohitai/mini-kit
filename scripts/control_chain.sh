#!/usr/bin/env bash
# Day 7, unattended: is the LoRA's gain real? (1) equal-size control: copy-paste + a second
# copy-paste set capped to the LoRA set's size, vs. copy-paste + LoRA; (2) two more seeds for
# both existing mixes. Each model is evaluated on the REAL test split; results committed;
# ntfy ping with the summary table. Usage (tmux, repo root): bash scripts/control_chain.sh
set -o pipefail
mkdir -p logs
LOG=logs/control.log
TOPIC=$(ssh -o BatchMode=yes -o ConnectTimeout=5 pi cat /etc/ntfy-topic 2>/dev/null)
ping() { [ -n "$TOPIC" ] && curl -s -m 10 "$@" "https://ntfy.sh/$TOPIC" >/dev/null; }
PY="uv run --extra cv python"

train_eval() {  # $1 = training sets, $2 = model name, rest = extra train flags
  local sets=$1 name=$2; shift 2
  echo "== train $name ($sets $*)" &&
  $PY scripts/train_segmenter.py --train "$sets" --name "$name" "$@" &&
  echo "== eval $name" &&
  $PY scripts/damage_eval.py --method segmenter --model "models/segmenter-$name" >/dev/null
}

run() {
  echo "== second copy-paste set (seed 1)" &&
  rm -rf data/damage/synth/copypaste-b &&
  uv run --extra cv --extra synth python scripts/synth_damage.py --method copypaste --seed 1 \
    --name copypaste-b --per-object 200 2>&1 | tail -1 &&
  $PY scripts/synth_qc.py --method copypaste-b | tail -3 &&
  K=$(python3 -c "import json;print(sum(json.loads(l).get('keep',False) for l in open('data/damage/synth/sd-lora/manifest_qc.jsonl')))") &&
  echo "LoRA set: $K kept images; capping copypaste-b to the same" &&
  train_eval copypaste,copypaste-b control-equal-size --cap "copypaste-b=$K" &&
  for s in 1 2; do
    train_eval copypaste "copypaste-s$s" --seed "$s" &&
    train_eval copypaste,sd-lora "copypaste+sd-lora-s$s" --seed "$s" || return 1
  done &&
  echo "== summary (real test split)" &&
  python3 scripts/segmenter_table.py | tee evals/results/segmenter-table-latest.md &&
  git add evals/results/damage-segmenter-* evals/results/segmenter-* evals/results/synth-copypaste-b-* &&
  git commit -qm "Segmenter: equal-size control + 2 more seeds per mix, real-photo eval" &&
  git pull --rebase --autostash -q && git push -q
}

if run 2>&1 | grep --line-buffered -v "^warning" | tee "$LOG"; then
  ping -d "Control chain done: $(tail -8 "$LOG" | tr '\n' ' ' | cut -c1-900)"
else
  ping -H "Priority: high" -d "Control chain FAILED, see $LOG"
  exit 1
fi
