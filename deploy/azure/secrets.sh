#!/usr/bin/env bash
# Puts the production secrets into Key Vault. Generates the database passwords; asks for the
# OpenRouter key (use a separate key with a credit limit) and a one-off Tailscale auth key.
#   deploy/azure/secrets.sh kv-veneres-<suffix>
set -euo pipefail
KV=${1:?vault name}
gen() { openssl rand -hex 24; }
put() { az keyvault secret set --vault-name "$KV" -n "$1" --value "$2" -o none && echo "set $1"; }
put PG-PASSWORD "$(gen)"
put PG-READONLY-PASSWORD "$(gen)"
put PG-SANDBOX-PASSWORD "$(gen)"
put GATE-SECRET "$(gen)"   # signs order-gate sessions (app/gate.py)
put ADMIN-TOKEN "$(gen)"   # opens /admin (app/admin.py)
master="sk-$(gen)"
put LITELLM-MASTER-KEY "$master"
put LLM-API-KEY "$master"   # the API talks to LiteLLM with it
read -rsp "OpenRouter API key (prod key with a credit limit): " k; echo
put OPENROUTER-API-KEY "$k"
