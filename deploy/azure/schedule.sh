#!/usr/bin/env bash
# Shrink the VM to B2s and give it office hours: Azure auto-shutdown at STOP (UTC, HHMM),
# a 2 GB swap file for the 4 GB VM, and a start-only service principal for the Pi's cron
# (deploy/pi/starter.sh). Run once where `az login` works.
set -euo pipefail
RG=${RG:-rg-veneres}; VM=${VM:-vm-veneres}
SIZE=${SIZE:-Standard_B2s}
STOP=${STOP:-2300}   # Lisbon = UTC in winter; in summer 2300 UTC is midnight in Lisbon
STARTER=${STARTER:-yes}   # STARTER=no: the Pi doesn't start the VM (deploy/pi/starter.sh later)

echo "== resize to $SIZE (the VM restarts; containers come back on their own)"
az vm deallocate -g "$RG" -n "$VM" -o none
az vm resize -g "$RG" -n "$VM" --size "$SIZE" -o none
az vm start -g "$RG" -n "$VM" -o none

echo "== swap"
az vm run-command invoke -g "$RG" -n "$VM" --command-id RunShellScript --scripts \
  "test -f /swapfile || (fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile && echo '/swapfile none swap sw 0 0' >> /etc/fstab); free -h" \
  --query "value[0].message" -o tsv

echo "== auto-shutdown at $STOP UTC"
az vm auto-shutdown -g "$RG" -n "$VM" --time "$STOP" -o none

echo "== the VM is running now: deploy/switch.sh off"
if [[ "$STARTER" == yes ]]; then deploy/pi/starter.sh; fi
