# Deployment (history: the AWS design)

> **Current deployment: Azure** — see [`deploy/azure/README.md`](azure/README.md) and the
> Deployment section of the main README. AWS (EC2 + Bedrock failover) was dropped on 30 Nov and
> never went live; this page keeps its design for reference. The shape carried over: a cloud VM
> with Caddy, FastAPI, LiteLLM and Postgres, the 4090 behind Tailscale. What changed: Azure
> instead of AWS, Key Vault instead of SSM, and no cloud fallback on the public demo.

```
                    internet
                       │ 443
            ┌──────────▼───────────────────────── AWS eu-west-1 ──────────────┐
            │  EC2 t4g.large (Graviton)            ECR   S3 artifacts   SSM    │
            │  ┌────────┐  ┌───────────┐  ┌──────────────┐                    │
            │  │ Caddy  ├──► FastAPI   ├──► LiteLLM      ├──► Bedrock         │
            │  │ TLS    │  │ agent+RAG │  │ model gateway│    (fallback)      │
            │  └────────┘  └─────┬─────┘  └──────┬───────┘                    │
            │               Postgres+pgvector     │ primary                    │
            └─────────────────────────────────────┼────────────────────────────┘
                                                  │  Tailscale (WireGuard, NAT-traversal,
                                                  │  ACL: tag:aws → tag:gpu:8001 only)
            ┌─────────────────────────────────────▼──────── home, Porto ────────┐
            │  RTX 4090: vLLM (Qwen3-VL + LoRAs), training, damage CV, evals    │
            │  bound to the Tailscale IP only · API key required                 │
            └────────────────────────────────────────────────────────────────────┘
```

**Why this shape**
- The GPU you own does the expensive work; AWS runs only a ~$50/month CPU box.
- Tailscale: no port forwarding at home (works behind ISP CGNAT), WireGuard encryption,
  identity-based ACLs, and policy tests that fail if someone widens access by mistake.
- LiteLLM gives the app one model name (`minifin`). If the 4090 is off or unhealthy, requests
  fail over to Bedrock within seconds; the demo never goes down. Running the eval against
  both backends is itself a result worth showing (own fine-tuned 8B vs. hosted API model).
- CI deploys through GitHub OIDC (no stored AWS keys) and SSM (no SSH), and a new image only
  replaces the running one if it clears the eval gate on the live system.

Cost (eu-west-1, check current prices): t4g.large ≈ $50/month on-demand + EIP + small S3/ECR;
Bedrock fallback only bills when used. Stop the instance between job searches.
Budget alarm at `monthly_budget_usd` (default $60).

## Phase 1 from a Mac (no GPU yet)
Everything on AWS can go live before the 4090 is set up: leave `/minifin/gpu_api_base` unset and
`deploy.sh` runs LiteLLM in fallback-only mode (`litellm.cloud-only.yaml`). When the 4090 joins
the tailnet, set `gpu_api_base` + `gpu_api_key` and redeploy; the app doesn't change.
Do steps 1, 3 (skip the gpu_* lines), 4, 5, 6 below; step 2 waits for the 4090.

## One-time setup

**1. Tailscale** (free personal plan)
- Create the tailnet; paste `deploy/tailscale/policy.hujson` into Access controls.
- Generate two tagged, reusable auth keys: one for `tag:aws`, one for `tag:gpu`.

**2. The 4090**
```bash
TS_AUTHKEY=tskey-auth-... make gpu-setup     # joins tailnet as minifin-gpu, checks docker GPU access
openssl rand -hex 32                          # → GPU_API_KEY in .env (and in SSM below)
make gpu-serve                                # vLLM on <tailscale-ip>:8001 only
```

**3. AWS secrets** (SecureString in SSM, never in git or Terraform state)
```bash
p() { aws ssm put-parameter --region eu-west-1 --type SecureString --overwrite --name "/minifin/$1" --value "$2"; }
p tailscale_authkey   tskey-auth-...                       # the tag:aws key
p pg_password         "$(openssl rand -hex 24)"
p pg_readonly_password "$(openssl rand -hex 24)"
p litellm_master_key  "sk-$(openssl rand -hex 24)"
p gpu_api_base        http://<4090-tailscale-ip>:8001/v1
p gpu_api_key         <same GPU_API_KEY as on the 4090>
p fallback_model      bedrock/<vision+tool model id>       # check model access in the Bedrock console
# or, without Bedrock access: p fallback_model openrouter/qwen/qwen3-vl-8b-instruct
#                             p openrouter_api_key sk-or-...   (or anthropic/<id> + anthropic_api_key)
# optional: p site_address demo.yourdomain.com   (default: <ip>.sslip.io)
# optional: p min_resolution 0.6                 (eval gate threshold)
```
Enable access to the fallback model in the Bedrock console (Model access) for eu-west-1
(skip this when the fallback is on OpenRouter or Anthropic).

**4. Infrastructure**
```bash
cd deploy/terraform
cat > terraform.tfvars <<EOF
github_repo = "<you>/mini-fin"
alert_email = "<you>@..."
EOF
terraform init && terraform apply
```
Outputs: `site_url`, `instance_id`, `artifacts_bucket`, `gh_deploy_role_arn`.

**5. GitHub repo secrets**: `AWS_DEPLOY_ROLE_ARN`, `INSTANCE_ID`, `ARTIFACTS_BUCKET`.

**6. Data + first deploy**
```bash
aws s3 sync data/olist s3://<artifacts_bucket>/data/olist --profile minifin   # from the 4090
```
Then GitHub → Actions → deploy → Run workflow with **bootstrap** ticked.
After that, every push to `main` that passes CI deploys automatically (eval-gated).

## Day-to-day
- Train on the 4090 → `make push-artifacts` → LoRAs land in S3; serve them from vLLM with
  `--enable-lora --lora-modules ...` and point LiteLLM's model at the adapter name.
- Debug: `tailscale ssh root@minifin-aws`, then `cd /opt/minifin && docker compose logs -f`.
- Failover drill (good to show live): `docker compose stop vllm` on the 4090, send a chat,
  watch LiteLLM route to Bedrock; start it again, traffic returns after `cooldown_time`.

## Troubleshooting
- vLLM answers `!!!!` or crashes with "CUDA error: an illegal memory access" (Nov 2026, RTX 4090,
  driver 595): plain PyTorch matmuls on the GPU were correct, and the dmesg showed Xid 32 from Xorg
  and Xid 31 from vLLM. Running the box without a desktop fixed it:
  `sudo systemctl isolate multi-user.target` (back: `graphical.target`; permanent:
  `systemctl set-default multi-user.target`). `vllm/vllm-openai:latest` (0.34) still returned `!!!`,
  so the image is pinned to 0.11.0 via `VLLM_IMAGE`. Check with `make smoke` after any change.
- vLLM 0.11 will not serve a LoRA adapter on Qwen3-VL: `AssertionError` in
  `lora_shrink_op` (`token_lora_mapping.size(0) == M`) at engine start, also with
  `--enforce-eager`. Merge instead: `make merge-lora` (LoRA folded into BF16, exported as FP8),
  then `make serve-merged`.
- BF16 weights (~17.5 GB) leave too little KV cache at `VLLM_GPU_MEM=0.90` for 16k context; use the
  FP8 build or lower `VLLM_MAX_MODEL_LEN`.
- LiteLLM container can't reach the 100.x address: Docker bridge traffic is normally routed
  through the host's `tailscale0`; if not, give `litellm` `network_mode: host` and point the
  API at `http://host.docker.internal:4000/v1` (add `extra_hosts: ["host.docker.internal:host-gateway"]`).
- Containers can't get instance-role credentials: IMDS hop limit must be 2 (set in Terraform).
- Terraform was written but not `terraform validate`d in the scaffolding environment;
  run `make tf-plan` first and fix any provider-version nits.
