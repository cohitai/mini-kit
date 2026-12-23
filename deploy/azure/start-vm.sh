#!/bin/sh
# Starts the demo VM, from the Pi's crontab; deploy/pi/starter.sh installs it (10:00 Mon-Fri).
# Reads ~/veneres/starter.json ({tenant, appId, password}) and ~/veneres/vm-id; needs curl + jq.
# The login can start this one VM and nothing else (role veneres-vm-starter).
set -eu
dir=$(dirname "$0")
c="$dir/starter.json"
vm=$(cat "$dir/vm-id")
token=$(curl -sf -X POST "https://login.microsoftonline.com/$(jq -r .tenant "$c")/oauth2/v2.0/token" \
  --data-urlencode "client_id=$(jq -r .appId "$c")" \
  --data-urlencode "client_secret=$(jq -r .password "$c")" \
  --data-urlencode "scope=https://management.azure.com/.default" \
  --data-urlencode "grant_type=client_credentials" | jq -r .access_token)
curl -sf -X POST -H "Authorization: Bearer $token" -H "Content-Length: 0" \
  "https://management.azure.com$vm/start?api-version=2024-07-01" -o /dev/null
echo "$(date -Is) start requested"
