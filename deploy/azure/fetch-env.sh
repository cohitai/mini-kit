#!/bin/sh
# Writes /opt/veneres/.env = deploy/azure/env.prod + every secret in the Key Vault.
# Runs on the VM; the VM's managed identity reads the vault (no keys on disk except the result).
# Usage: sudo deploy/azure/fetch-env.sh <vault-name> <site-address>
set -eu
VAULT=$1; SITE=$2
OUT=/opt/veneres/.env
here=$(dirname "$0")
token=$(curl -sf -H Metadata:true \
  "http://169.254.169.254/metadata/identity/oauth2/token?api-version=2018-02-01&resource=https%3A%2F%2Fvault.azure.net" \
  | jq -r .access_token)
api="https://$VAULT.vault.azure.net"
tmp=$(mktemp)
cat "$here/env.prod" > "$tmp"
echo "SITE_ADDRESS=$SITE" >> "$tmp"
curl -sf -H "Authorization: Bearer $token" "$api/secrets?api-version=7.4" | jq -r '.value[].id' |
while read -r id; do
  name=$(basename "$id")
  val=$(curl -sf -H "Authorization: Bearer $token" "$id?api-version=7.4" | jq -r .value)
  echo "$(echo "$name" | tr 'a-z-' 'A-Z_')=$val" >> "$tmp"
done
install -m 600 "$tmp" "$OUT"; rm -f "$tmp"
echo "wrote $OUT ($(grep -c = "$OUT") settings)"
