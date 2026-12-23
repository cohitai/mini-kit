#!/usr/bin/env bash
# Azure spend for the Mini-kit subscription: this month and last month, by service and by
# resource group, plus the budgets set on it. Read-only (Cost Management query API).
#   deploy/azure/costs.sh            (needs `az login`; run where az is signed in, e.g. Ehrlich)
set -euo pipefail
SUB=$(az account show --query id -o tsv)
NAME=$(az account show --query name -o tsv)
URL="https://management.azure.com/subscriptions/$SUB/providers/Microsoft.CostManagement/query?api-version=2023-03-01"

TABLE=$(cat <<'PY'
import json, sys
d = json.load(sys.stdin)["properties"]
rows = sorted(d["rows"], key=lambda r: -r[0])
total = sum(r[0] for r in rows)
cur = rows[0][2] if rows and len(rows[0]) > 2 else ""
for r in rows:
    if r[0] >= 0.005:
        print(f"   {r[1] or '(none)':38} {r[0]:9.2f} {cur}")
print(f"   {'TOTAL':38} {total:9.2f} {cur}")
PY
)

query() {  # $1 timeframe (MonthToDate, or Custom:<from>:<to>), $2 dimension
  local tf=$1 period=""
  if [[ $tf == Custom:* ]]; then
    IFS=: read -r _ from to <<<"$tf"; tf=Custom
    period=",\"timePeriod\":{\"from\":\"${from}T00:00:00Z\",\"to\":\"${to}T23:59:59Z\"}"
  fi
  az rest --method post --url "$URL" --body "{\"type\":\"ActualCost\",\"timeframe\":\"$tf\"$period,
    \"dataset\":{\"granularity\":\"None\",\"aggregation\":{\"c\":{\"name\":\"Cost\",\"function\":\"Sum\"}},
    \"grouping\":[{\"type\":\"Dimension\",\"name\":\"$2\"}]}}" -o json \
  | python3 -c "$TABLE"
}

echo "Azure subscription: $NAME"
# The query API has no "last month" timeframe: ask for it as a custom period.
last_from=$(date -d "$(date +%Y-%m-01) -1 month" +%F 2>/dev/null || date -v1d -v-1m +%F)
last_to=$(date -d "$(date +%Y-%m-01) -1 day" +%F 2>/dev/null || date -v1d -v-1d +%F)
for tf in MonthToDate "Custom:$last_from:$last_to"; do
  label=${tf/Custom:/}; label=${label/:/ to }
  echo; echo "== $label, by service"; query "$tf" ServiceName
  echo "== $label, by resource group"; query "$tf" ResourceGroupName
done
echo; echo "== budgets"
az consumption budget list --query "[].{name:name, amount:amount, spent:currentSpend.amount, period:timeGrain}" -o table 2>/dev/null \
  || echo "   (none, or no permission to read budgets)"
echo; echo "Credits or free-trial balance are not in this API: see portal.azure.com > Cost Management > Credits."
