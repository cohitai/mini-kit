#!/usr/bin/env bash
# Copy the local database (orders, help-center embeddings, sandbox schema) to the VM, then
# recreate the roles and grants there. Run on Ehrlich from the repo root with `make up` running.
set -euo pipefail
HOST=${HOST:-vm-veneres}
remote="cd /opt/veneres/repo && docker compose --env-file /opt/veneres/.env -f deploy/azure/compose.yml"
docker compose exec -T postgres pg_dump -U minifin -Fc --no-owner --no-privileges minifin \
  | ssh "azureuser@$HOST" "$remote exec -T postgres pg_restore -U minifin -d minifin --no-owner --clean --if-exists || true"
ssh "azureuser@$HOST" "$remote exec -T api python scripts/grant_roles.py"
