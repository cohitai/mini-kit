# AGENTS.md — instructions for coding agents (Claude Code, Codex CLI, OpenCode)

Symlink this as `CLAUDE.md` too: `ln -s AGENTS.md CLAUDE.md`.

## What this project is
Mini-kit (formerly Mini-Fin, then Ms. Veneres; code, repo and database keep the name `mini-fin` /
`minifin`): an AI customer-support agent for an e-commerce shop, modelled on the
problems Fin (Intercom) solves. It answers customer questions by combining:

1. **RAG** over a help center (`kb/articles/*.md`) — policies, shipping, returns.
2. **SQL tools** over a real order database (Olist, ~100k orders, Postgres).
3. **Snapshot analysis** — the customer uploads an image.
   - Screenshots/receipts: a VLM extracts structured JSON, which is then
     **verified against the DB** before the agent may act on it.
   - Product photos: damage is localised (detector + SAM mask → type, area, severity).
     The tuned detector is trained on damage implanted into clean product photos with a
     LoRA-tuned SDXL-inpainting model (`scripts/synth_damage.py`) and evaluated on REAL photos only.
4. **Escalation** — a confidence model decides answer vs. hand-off to a human.

The point of the project is the *measurement*: every component has an eval,
and every change is justified by numbers in `evals/results/`.

## Architecture
```
client (web UI) ──> FastAPI (app/main.py)
                      │
                      ├── agent loop (app/agent/loop.py)  ── OpenAI-compatible API ──> vLLM (Qwen3-VL-8B)
                      │      tools:
                      │      ├── search_help_center  (app/tools/rag.py)   ── pgvector + reranker
                      │      ├── get_order / list_customer_orders (app/tools/sql.py) ── Postgres (read-only role)
                      │      ├── snapshot: extract.py → verify.py (screenshots)
                      │      │             damage.py (product photos, GPU)
                      │      └── escalate_to_human
                      └── tracing ──> Langfuse
```

## Deployment
Hybrid: an Azure VM (Caddy → FastAPI → LiteLLM, Postgres) + the home 4090 serving vLLM over
Tailscale. The public demo has no cloud model behind it (`NO_CLOUD_FALLBACK=1`); development can
fall back to OpenRouter. See `deploy/azure/README.md`. AWS was dropped: `deploy/terraform` and
`deploy/README.md` keep that design as history. Never put secrets in git or Terraform; they go in
Azure Key Vault.

## Hard rules
- **The LLM never writes SQL.** Tools are parameterised functions over a
  read-only DB role. No `execute(f"...")` with model output, ever.
- **Never trust extracted image data.** Anything read from an image (order id,
  amount) goes through `app/snapshot/verify.py` before the agent sees it as fact.
- **Every answer must be grounded**: either cites KB article ids or tool results.
  Ungrounded answers count as failures in the eval.
- Config only via env vars (`app/config.py`); no hard-coded hosts/keys.
- Python 3.11+, type hints, `ruff` clean. Keep modules small.

## Workflow
- Never train on `data/damage_real/` or the eval split of screenshots (split by order_id).
- Before committing: `make lint && make test && make eval-quick`.
- When changing retrieval, prompts, routing or models: run `make eval` and commit
  the new `evals/results/<timestamp>.json`. Mention the metric deltas in the commit message.
- New behaviour → add eval cases in `evals/cases/*.jsonl` first.

## Commands
- `make up` — start Postgres, vLLM, Langfuse (docker compose)
- `make data` — download Olist + load into Postgres (needs Kaggle API token)
- `make views` — (re)create the views in `db/views.sql` (the order tools read `order_summary`)
- `make index` — embed KB articles into pgvector
- `make api` — run FastAPI on :8000
- `make cases` — fill eval templates (`evals/templates/`) with real ids → `evals/cases/`
- `make snapshots` / `make snapshot-eval` — synthetic screenshots + extraction eval
- `make synth-damage` — implant synthetic damage into product photos (GPU, `--extra cv --extra synth`)
- `make eval` / `make eval-quick`

## Things to verify on first setup (model names move fast)
- Exact HF repo for the VLM (default `Qwen/Qwen3-VL-8B-Instruct`; prefer an FP8/AWQ
  variant to fit 24 GB with a usable KV cache).
- vLLM flags for tool calling with that model (`--enable-auto-tool-choice`,
  `--tool-call-parser`) — check the vLLM docs for the current parser name.
