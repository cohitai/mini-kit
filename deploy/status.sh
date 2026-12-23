#!/usr/bin/env bash
# One look at everything public: the personal site, the live demos, the Pi fallback, the VM.
#   deploy/status.sh          pages and health checks (free)
#   deploy/status.sh --chat   also sends one real chat message to each live demo (uses the LLM)
set -uo pipefail
TS=$(tailscale status --json 2>/dev/null)
me=$(jq -r '.Self.DNSName' <<<"$TS" 2>/dev/null | sed 's/\.$//')
pi=$(jq -r '[.Peer[] | select(.HostName | test("rasp|pi"; "i"))][0].DNSName // empty' <<<"$TS" 2>/dev/null | sed 's/\.$//')
AZURE=${AZURE:-https://demo.itaicohenai.com}
HOME_URL=${HOME_URL:-https://$me}
PI_URL=${PI_URL:-${pi:+https://$pi}}
G=$'\e[32m'; R=$'\e[31m'; D=$'\e[2m'; N=$'\e[0m'

check() {  # name url [expected text]
  local out code t
  out=$(curl -s -m 10 -o /tmp/status.body -w "%{http_code} %{time_total}" -L "$2") || out="000 -"
  code=${out%% *}; t=${out##* }
  if [[ $code == 2* ]] && { [ -z "${3:-}" ] || grep -q "$3" /tmp/status.body; }; then
    printf "  ${G}up  ${N} %-22s %s ${D}(%s, %ss)${N}\n" "$1" "$2" "$code" "$t"; return 0
  fi
  printf "  ${R}down${N} %-22s %s ${D}(%s)${N}\n" "$1" "$2" "$code"; return 1
}

echo "Personal site"
check "www" https://www.itaicohenai.com "Itai Cohen"
check "apex (forwarding)" https://itaicohenai.com "Itai Cohen"

echo "Live demo"
live=()
for u in "$AZURE" "$HOME_URL"; do
  name=$([ "$u" = "$AZURE" ] && echo "Azure" || echo "Ehrlich")
  if check "$name /health" "$u/health" '"ok"'; then
    live+=("$u")
    check "$name product page" "$u/" "Mini-kit" >/dev/null || echo "       ${R}product page missing${N}"
    check "$name /demo" "$u/demo" "Loja Aurora" >/dev/null || echo "       ${R}/demo missing${N}"
  fi
done
[ ${#live[@]} -eq 0 ] && echo "  ${R}no live demo answers${N}"

echo "Fallback"
if [ -n "$PI_URL" ]; then check "Pi page" "$PI_URL/" "Mini-kit"; else echo "  ${D}Pi address unknown (set PI_URL)${N}"; fi

echo "Azure VM"
printf "  %s\n" "$(az vm get-instance-view -g rg-veneres -n vm-veneres \
  --query "instanceView.statuses[1].displayStatus" -o tsv 2>/dev/null || echo "unknown (az login?)")"

if [ "${1:-}" = "--chat" ]; then
  echo "Chat (one real message per live demo)"
  for u in "${live[@]}"; do
    cid=$(curl -s -m 10 "$u/demo/persona" | jq -r .customer_id)
    ans=$(curl -s -m 90 -H "Content-Type: application/json" "$u/chat" \
      -d "{\"customer_id\":\"$cid\",\"message\":\"What is your return policy?\"}" | jq -r '.answer // .detail' | head -c 120)
    printf "  %s → %s…\n" "$u" "$ans"
  done
fi
