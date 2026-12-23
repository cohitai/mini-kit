#!/usr/bin/env bash
# Public demo from Ehrlich: the API container on 127.0.0.1:8100, published by Tailscale Funnel at
# https://<ehrlich>.<tailnet>.ts.net. Only that one port is exposed; the API uses the read-only
# and sandbox database roles, as on Azure. Run from the repo root.
#   deploy/home/serve.sh up      start the API and the funnel (needs `make up` running)
#   deploy/home/serve.sh down    stop both
#   deploy/home/serve.sh status
set -euo pipefail
c="docker compose -f deploy/home/compose.yml"
case "${1:-status}" in
  up)
    uv run python scripts/eval_summaries.py   # admin page: eval history + commit
    $c up -d --build
    for _ in $(seq 30); do curl -sf http://127.0.0.1:8100/health >/dev/null && break; sleep 2; done
    curl -sf http://127.0.0.1:8100/health >/dev/null || { echo "API did not come up: $c logs api" >&2; exit 1; }
    sudo tailscale funnel --bg 8100
    echo "public: https://$(tailscale status --json | jq -r .Self.DNSName | sed 's/\.$//')"
    ;;
  down)
    sudo tailscale funnel --https=443 off || true
    $c down
    ;;
  status)
    $c ps
    tailscale funnel status
    ;;
  *) echo "usage: $0 up|down|status" >&2; exit 2 ;;
esac
