#!/usr/bin/env bash
# On the VM (push.sh runs it): secrets from Key Vault, rebuild, and keep the old version if the
# new one does not pass its health check.   deploy/azure/up.sh <vault> "<site addresses>"
set -euo pipefail
KV=$1; SITE=$2
cd /opt/veneres/repo
sudo deploy/azure/fetch-env.sh "$KV" "$SITE"
sudo chown azureuser /opt/veneres/.env
c="docker compose --env-file /opt/veneres/.env -f deploy/azure/compose.yml"
had_previous=no
if docker image inspect veneres-api:latest >/dev/null 2>&1; then
  docker tag veneres-api:latest veneres-api:previous && had_previous=yes
fi
if $c up -d --build --wait --wait-timeout 300; then
  # Compose does not see a changed env_file: LiteLLM would keep its old routes (e.g. no GPU).
  $c up -d --force-recreate --wait --wait-timeout 120 litellm
  echo "new version healthy"
  exit 0
fi
echo "NEW VERSION FAILED its health check; last lines of its log:" >&2
$c logs --tail 25 api >&2 || true
if [[ $had_previous == yes ]]; then
  echo "rolling back to the previous image" >&2
  docker tag veneres-api:previous veneres-api:latest
  $c up -d --no-build --force-recreate --wait --wait-timeout 180 api
  echo "rolled back: the previous version is serving" >&2
fi
exit 1
