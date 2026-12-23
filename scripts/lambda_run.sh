#!/usr/bin/env bash
# Rent one Lambda Cloud GPU, run a command in a copy of this repo there, copy results back,
# and ALWAYS terminate the instance (on success, failure, Ctrl-C or the time limit).
#
#   bash scripts/lambda_run.sh models/agent-lora-q36 -- \
#     env LORA_BASE=Qwen/Qwen3.6-35B-A3B uv run --extra train python scripts/train_agent_lora.py --out models/agent-lora-q36
#
# First argument: the path (relative to the repo) to copy back. After "--": the command to run.
# Needs in .env: LAMBDA_API_KEY, LAMBDA_SSH_KEY_NAME (a key added in the Lambda console whose
# private half is in ~/.ssh), optional LAMBDA_TYPE (default gpu_1x_h100_sxm5), LAMBDA_REGION,
# LAMBDA_MAX_HOURS (default 6), HF_TOKEN. Pings the phone via ntfy like lora_chain.sh.
# Run it inside tmux: if the shell dies, the EXIT trap cannot terminate the instance.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
BACK=${1:?usage: lambda_run.sh <path to copy back> -- <command>}; shift
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "no command given"; exit 2; }
: "${LAMBDA_API_KEY:?set LAMBDA_API_KEY in .env}" "${LAMBDA_SSH_KEY_NAME:?set LAMBDA_SSH_KEY_NAME in .env}"
TYPE=${LAMBDA_TYPE:-gpu_1x_h100_sxm5}
MAX_H=${LAMBDA_MAX_HOURS:-6}
API=https://cloud.lambdalabs.com/api/v1
api() { curl -sf -u "$LAMBDA_API_KEY:" -H "Content-Type: application/json" "$@"; }
TOPIC=$(ssh -o BatchMode=yes -o ConnectTimeout=5 pi cat /etc/ntfy-topic 2>/dev/null || true)
ping() { [ -n "$TOPIC" ] && curl -s -m 10 "$@" "https://ntfy.sh/$TOPIC" >/dev/null || true; }

REGION=${LAMBDA_REGION:-$(api "$API/instance-types" |
  jq -r --arg t "$TYPE" '.data[$t].regions_with_capacity_available[0].name // empty')}
[ -n "$REGION" ] || { echo "no capacity for $TYPE right now (try another LAMBDA_TYPE)"; exit 1; }

ID=$(api -X POST "$API/instance-operations/launch" -d "$(jq -n --arg r "$REGION" --arg t "$TYPE" \
  --arg k "$LAMBDA_SSH_KEY_NAME" '{region_name:$r, instance_type_name:$t, ssh_key_names:[$k], name:"minifin"}')" |
  jq -r '.data.instance_ids[0]')
echo "launched $ID ($TYPE in $REGION); it is billed until terminated"
terminate() {
  echo "terminating $ID"
  api -X POST "$API/instance-operations/terminate" -d "{\"instance_ids\":[\"$ID\"]}" >/dev/null &&
    echo "terminated" || { echo "TERMINATE FAILED: stop $ID in the Lambda console NOW"; ping -H "Priority: urgent" -d "Lambda $ID could not be terminated, stop it in the console"; }
}
trap terminate EXIT

for _ in $(seq 60); do
  read -r STATUS IP < <(api "$API/instances/$ID" | jq -r '.data | "\(.status) \(.ip // "")"')
  [ "$STATUS" = active ] && [ -n "$IP" ] && break
  sleep 15
done
[ "$STATUS" = active ] || { echo "instance not active after 15 min ($STATUS)"; exit 1; }
SSH=(ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "ubuntu@$IP")
until "${SSH[@]}" true 2>/dev/null; do sleep 10; done
echo "up at $IP; copying the repo and training data"

git ls-files -z | rsync -a --from0 --files-from=- ./ "ubuntu@$IP:mini-fin/"
rsync -a --relative data/train data/snapshots/labels.jsonl data/snapshots/train "ubuntu@$IP:mini-fin/"
printf 'HF_TOKEN=%s\n' "${HF_TOKEN:-}" | "${SSH[@]}" 'cat > mini-fin/.env'

ok=0
"${SSH[@]}" "cd mini-fin && curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null && \
  export PATH=\$HOME/.local/bin:\$PATH && timeout ${MAX_H}h $(printf '%q ' "$@")" || ok=$?
rsync -a "ubuntu@$IP:mini-fin/$BACK" "$(dirname "$BACK")/" || echo "nothing to copy back at $BACK"

if [ "$ok" -eq 0 ]; then ping -d "Lambda run done, $BACK copied back; instance terminating"
else ping -H "Priority: high" -d "Lambda run FAILED (exit $ok); instance terminating"; fi
exit "$ok"
