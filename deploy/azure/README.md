# Azure deploy (live demo)

One VM in Germany West Central runs Caddy (HTTPS) → FastAPI → LiteLLM, and Postgres.
LiteLLM sends every question to the home 4090 over Tailscale (`GPU_API_BASE` in `env.prod`);
with `NO_CLOUD_FALLBACK=1` (live since 21 Dec) there is no paid cloud model behind it. Secrets live only in Key Vault; the VM reads them with its
managed identity (`fetch-env.sh`). No public SSH: admin access is Tailscale SSH.

1. `SUFFIX=xx00 deploy/azure/create.sh` → prints the vault name and the site address.
2. `deploy/azure/secrets.sh kv-veneres-xx00` → database passwords (generated), LiteLLM key,
   OpenRouter key (make a separate key with a credit limit).
3. Join the VM to the tailnet with a one-off, pre-approved auth key tagged `tag:cloud`
   (Tailscale admin → Settings → Keys):
   `az vm run-command invoke -g rg-veneres -n vm-veneres --command-id RunShellScript
    --scripts "tailscale up --auth-key=tskey-... --hostname=vm-veneres --ssh"`
4. `KV=kv-veneres-xx00 SITE=veneres-xx00.germanywestcentral.cloudapp.azure.com deploy/azure/push.sh`
5. On Ehrlich: `deploy/azure/db-push.sh` (copies orders + help center, recreates roles).
6. Custom domain: add a CNAME `veneres` → the cloudapp name, then rerun step 4 with
   `SITE="veneres.itaicohenai.com, veneres-xx00.germanywestcentral.cloudapp.azure.com"`.

Office hours (about $20-25/month): `deploy/azure/schedule.sh` shrinks the VM to B2s, adds swap,
sets Azure auto-shutdown at 23:00 UTC. `deploy/pi/starter.sh` (run on Ehrlich) gives the Pi a
login that can only read and start this VM and a cron line that starts it at 10:00 Monday to Friday
(`START_CRON` to change).
Manual start any time: `az vm start -g rg-veneres -n vm-veneres`.

Abuse limits: `RATE_*` in `env.prod` (per visitor per minute and per day, site-wide per day),
plus the credit limit on the OpenRouter key.
