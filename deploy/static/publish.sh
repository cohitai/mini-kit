#!/usr/bin/env bash
# The always-on personal page (deploy/site/) on Azure Static Web Apps, free tier. Its project
# card links to whichever demo answers: the Azure VM or Ehrlich's Tailscale Funnel address.
#   DEMO_ORIGINS="https://demo.itaicohenai.com https://ehrlich.<tailnet>.ts.net" \
#   DEMO_FALLBACK="https://<pi>.<tailnet>.ts.net" deploy/static/publish.sh
set -euo pipefail
RG=${RG:-rg-veneres}; APP=${APP:-itaicohenai-site}; LOC=${LOC:-eastus2}   # Static Web Apps regions: westus2, centralus, eastus2, westeurope, eastasia; pages are served worldwide either way
az staticwebapp show -n "$APP" -g "$RG" -o none 2>/dev/null \
  || az staticwebapp create -n "$APP" -g "$RG" -l "$LOC" --sku Free -o none
DEMO_ORIGINS=${DEMO_ORIGINS:-https://demo.itaicohenai.com}
DEMO_FALLBACK=${DEMO_FALLBACK:-}   # the Pi's page (deploy/pi/publish.sh prints it)
out=$(mktemp -d)
mkdir -p "$out/writing" && cp deploy/site/writing/*.html deploy/site/writing/*.png "$out/writing/"   # articles (deploy/site/build_articles.py)
sed "s#<meta name=\"demo-origins\" content=\"[^\"]*\">#<meta name=\"demo-origins\" content=\"$DEMO_ORIGINS\">#" \
  deploy/site/index.html \
  | sed "s#<meta name=\"demo-fallback\" content=\"[^\"]*\">#<meta name=\"demo-fallback\" content=\"$DEMO_FALLBACK\">#" \
  > "$out/index.html"
mkdir -p "$out/mini-kit"   # the pitch page, itaicohenai.com/mini-kit/, same demo links
sed "s#<meta name=\"demo-origins\" content=\"[^\"]*\">#<meta name=\"demo-origins\" content=\"$DEMO_ORIGINS\">#" \
  deploy/site/mini-kit/index.html \
  | sed "s#<meta name=\"demo-fallback\" content=\"[^\"]*\">#<meta name=\"demo-fallback\" content=\"$DEMO_FALLBACK\">#" \
  > "$out/mini-kit/index.html"
grep -q "content=\"$DEMO_ORIGINS\"" "$out/index.html"
# Visitor analytics: Cloudflare Web Analytics (free, cookieless, no banner). The token is public
# (it ends up in the page); without it the pages ship with no analytics at all.
CF_ANALYTICS_TOKEN=${CF_ANALYTICS_TOKEN-ba4ff173eb574659913265a82861da15}   # www.itaicohenai.com; CF_ANALYTICS_TOKEN= turns it off
if [[ -n "$CF_ANALYTICS_TOKEN" ]]; then
  beacon="<script type=\"module\" src=\"https://static.cloudflareinsights.com/beacon.min.js\" data-cf-beacon='{\"token\": \"$CF_ANALYTICS_TOKEN\"}'></script>"
  for f in "$out/index.html" "$out/mini-kit/index.html" "$out"/writing/*.html; do
    BEACON="$beacon" python3 -c 'import os,sys; p=sys.argv[1]; s=open(p).read(); open(p,"w").write(s.replace("<!--analytics-->", os.environ["BEACON"]))' "$f"
  done
  grep -q cloudflareinsights "$out/index.html"
fi
token=$(az staticwebapp secrets list -n "$APP" -g "$RG" --query properties.apiKey -o tsv)
npx -y @azure/static-web-apps-cli deploy "$out" --deployment-token "$token" --env production
echo "site: https://$(az staticwebapp show -n "$APP" -g "$RG" --query defaultHostname -o tsv)"
