# Serving the demo from Ehrlich ($0)

The same API image as on Azure, on Ehrlich, published by Tailscale Funnel. Use it to halt the
Azure VM (`az vm deallocate -g rg-veneres -n vm-veneres`); the personal site links to whichever
demo answers.

1. `make up` (Postgres + LiteLLM; vLLM too if the GPU is free, else LiteLLM uses OpenRouter).
2. `deploy/home/serve.sh up` → prints `https://<ehrlich>.<tailnet>.ts.net`. The first time,
   Tailscale asks you to allow Funnel for this machine (a link in the terminal).
3. Once: `DEMO_ORIGINS="https://demo.itaicohenai.com https://<that address>" deploy/static/publish.sh`
   so itaicohenai.com tries both.

Switch either way in one command: `deploy/switch.sh home` / `deploy/switch.sh azure` / `deploy/switch.sh status`.
Stop: `deploy/home/serve.sh down`. What is exposed: only port 8100 (the API, with the public
rate limits), over HTTPS; nothing else on Ehrlich is reachable from the internet.
Limits: the demo is down while Ehrlich is off, and slower while training holds the GPU.
The address is the `ts.net` name (Funnel cannot serve demo.itaicohenai.com's certificate).

## Fallback page on the Pi
`DEMO_ORIGINS="https://demo.itaicohenai.com https://<ehrlich>.<tailnet>.ts.net" deploy/pi/publish.sh`
puts the static Mini-kit page on the Pi (always on) behind Tailscale Funnel and prints its address.
Then publish the personal site with `DEMO_FALLBACK=<that address>` as well, and the chain is:
Azure → Ehrlich → the Pi's page → the offline note on www.itaicohenai.com.
The Pi needs `jq` (`sudo apt install jq`) and Funnel allowed for it (Tailscale asks once).
