#!/usr/bin/env bash
# One-time: resource group, Key Vault, VM (managed identity, ports 80/443 only, no public SSH).
# Run where `az login` works (Mac or Ehrlich). Re-running is safe: az create calls are idempotent
# or fail on "already exists" for the VM only.
#   SUFFIX=<short-unique> deploy/azure/create.sh
set -euo pipefail
LOC=${LOC:-germanywestcentral}
RG=${RG:-rg-veneres}
SUFFIX=${SUFFIX:?set SUFFIX, a short unique word, e.g. your initials + 2 digits}
KV=kv-veneres-$SUFFIX
VM=vm-veneres
DNS=veneres-$SUFFIX
SIZE=${SIZE:-Standard_B2ms}   # 8 GB for the first image build; schedule.sh then shrinks to B2s
here=$(cd "$(dirname "$0")" && pwd)

az group create -n "$RG" -l "$LOC" -o none
az keyvault create -n "$KV" -g "$RG" -l "$LOC" --enable-rbac-authorization true -o none
me=$(az ad signed-in-user show --query id -o tsv)
kv_id=$(az keyvault show -n "$KV" --query id -o tsv)
az role assignment create --assignee "$me" --role "Key Vault Secrets Officer" --scope "$kv_id" -o none

az vm create -g "$RG" -n "$VM" --image Ubuntu2404 --size "$SIZE" \
  --admin-username azureuser --generate-ssh-keys \
  --assign-identity --public-ip-sku Standard --public-ip-address-dns-name "$DNS" \
  --nsg-rule NONE --os-disk-size-gb 64 \
  --custom-data "$here/cloud-init.yaml" -o none
nsg=$(az network nsg list -g "$RG" --query "[0].name" -o tsv)
az network nsg rule create -g "$RG" --nsg-name "$nsg" -n web --priority 100 \
  --destination-port-ranges 80 443 --protocol Tcp --access Allow -o none
vm_id=$(az vm show -g "$RG" -n "$VM" --query identity.principalId -o tsv)
az role assignment create --assignee-object-id "$vm_id" --assignee-principal-type ServicePrincipal \
  --role "Key Vault Secrets User" --scope "$kv_id" -o none

fqdn=$(az network public-ip list -g "$RG" --query "[0].dnsSettings.fqdn" -o tsv)
echo "vault: $KV"
echo "site:  https://$fqdn"
echo "next:  deploy/azure/secrets.sh $KV, then join Tailscale (see deploy/azure/README.md)"
