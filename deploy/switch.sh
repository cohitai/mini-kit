#!/usr/bin/env bash
# Move the public demo between the Azure VM and Ehrlich. The personal site (www.itaicohenai.com)
# already tries both addresses, so nothing else changes. Run on Ehrlich from the repo root.
#   deploy/switch.sh home     Ehrlich serves (Tailscale Funnel), Azure VM deallocated ($0)
#   deploy/switch.sh azure    Azure VM serves (demo.itaicohenai.com), Ehrlich stops serving
#   deploy/switch.sh off      both off; the personal site says the demo is offline
#   deploy/switch.sh status   which one answers
set -euo pipefail
RG=${RG:-rg-veneres}; VM=${VM:-vm-veneres}
AZURE=${AZURE:-https://demo.itaicohenai.com}
HOME_URL=${HOME_URL:-https://$(tailscale status --json | jq -r .Self.DNSName | sed 's/\.$//')}

disk() {  # Standard_LRS (HDD, ~$3/month) while off, Premium_LRS (~$10/month) while serving
  local d; d=$(az vm show -g "$RG" -n "$VM" --query storageProfile.osDisk.name -o tsv)
  az disk update -g "$RG" -n "$d" --sku "$1" -o none && echo "disk: $1"
}
up() { curl -sf -m 8 "$1/health" >/dev/null && echo "up  $1" || echo "off $1"; }
wait_up() {
  for _ in $(seq 60); do curl -sf -m 5 "$1/health" >/dev/null && { echo "up: $1"; return 0; }; sleep 5; done
  echo "$1 did not come up in 5 minutes" >&2; return 1
}

case "${1:-status}" in
  home)
    echo "starting Ehrlich's server..."
    deploy/home/serve.sh up
    wait_up "$HOME_URL"
    echo "deallocating the Azure VM (1-3 min, no output)..."
    az vm deallocate -g "$RG" -n "$VM" -o none
    disk Standard_LRS
    echo "now serving from Ehrlich: $HOME_URL"
    ;;
  azure)
    echo "disk to Premium, then starting the Azure VM (2-4 min)..."
    disk Premium_LRS   # the VM is deallocated here; the disk type can only change then
    az vm start -g "$RG" -n "$VM" -o none
    wait_up "$AZURE"   # containers restart on their own with the VM
    echo "stopping Ehrlich's server (messages about nothing to remove are fine)..."
    deploy/home/serve.sh down
    echo "now serving from Azure: $AZURE"
    ;;
  off)
    echo "stopping Ehrlich's server (messages about nothing to remove are fine)..."
    deploy/home/serve.sh down
    echo "deallocating the Azure VM (1-3 min, no output)..."
    az vm deallocate -g "$RG" -n "$VM" -o none
    disk Standard_LRS
    echo "demo offline (Azure VM deallocated, Ehrlich not serving)"
    ;;
  status)
    up "$AZURE"; up "$HOME_URL"
    echo "VM: $(az vm get-instance-view -g "$RG" -n "$VM" --query "instanceView.statuses[1].displayStatus" -o tsv 2>/dev/null || echo unknown)"
    ;;
  *) echo "usage: $0 home|azure|off|status" >&2; exit 2 ;;
esac
