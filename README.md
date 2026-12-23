# Mini-kit

**A customer-support agent you own.** It answers order questions from a shop's help center and its
real order database, checks customers' screenshots and damage photos, and knows when to hand over
to a person. It runs on one consumer GPU (an 8-billion-parameter open model with a fine-tuned
adapter), and every number below comes from a test whose code and results are in this repo.

**[Try the live demo](https://demo.itaicohenai.com)** ·
**[Project page](https://www.itaicohenai.com/mini-kit/)** ·
[How the model was trained](https://www.itaicohenai.com/writing/models.html) ·
[How it sees damage](https://www.itaicohenai.com/writing/damage.html)

![Real customer complaints resolved, by version](docs/real-customers.png)

| | v8 (live) | How it's measured |
|---|---|---|
| **Real customer complaints resolved** | **77%** (95% CI 72–81%) | 295 real 1–2 star review messages, sealed: never trained on, failures never read |
| Real cases that need a person, handed over | 9 of 15 | same sealed set; it also hands over 22 cases that didn't need it (v7: 80% resolved, 2 of 15, 10 needless) |
| Dev set resolved, short answers (default) | 92.3% (89–95%) | 325 cases: orders, policies, screenshots, photos, hand-offs, attacks |
| Another customer's data shown | never (100% leak-free) | adversarial and prompt-injection cases |
| Answers grounded in an order record or a help-center article | 99.4% | dev set |
| Forged receipts accepted | 0 | screenshots checked against the database, never trusted |
| Damage vs intact, real photos | AUC 0.91 | trained without a single real damaged photo |

The teacher, a large cloud model whose filtered conversations the adapter learns from, resolves
95% of the sealed set; it also labelled the answer key, so treat it as a ceiling, not a rival.

## How it works
```
customer ─► agent (Qwen3-VL-8B + LoRA, vLLM on one RTX 4090)
              ├─ search_help_center   pgvector + reranker over kb/articles
              ├─ get_order / list_customer_orders   fixed, parameterised SQL, read-only role
              ├─ screenshot check     VLM extracts fields → verified against the database
              ├─ damage check         segmenter outlines the damage: type, area, severity
              └─ escalate_to_human
            ─► answer with its sources, or a hand-off with the case summarised
```
Around the model, small deterministic layers keep answers right and readable: the selected order
is looked up first, a length layer rewrites to the chosen size but may not drop a citation or the
order's status or add a number (else the full answer stays), repeats of earlier answers are left
out with a pointer back, and the answer is checked to be in the customer's language.

Hard rules: the model never writes SQL; nothing read from an image is trusted before the database
confirms it; every answer cites a help-center article or a tool result.

**Not in this repo:** the fine-tuned model weights, the training conversations, and the sealed test
cases with their answer key (published cases would no longer be a clean test). Everything runs with
the untrained base model or a cloud model; the 77% needs the private v8 adapter.

## Quick start
```bash
cp .env.example .env          # set PG_PASSWORD, PG_READONLY_PASSWORD, and an LLM key
make setup                    # uv sync (Python 3.11+)
make up                       # Postgres+pgvector, plus whatever COMPOSE_PROFILES lists
make data                     # Olist → Postgres (needs ~/.kaggle/kaggle.json)
make index                    # embed kb/articles/*.md into pgvector
make cases                    # eval templates → evals/cases/ with real order ids
make api                      # chat UI at http://localhost:8000, API at /docs
make check                    # lint + tests + quick eval, before every commit
make retrieval-eval           # help-center recall@k / MRR
```

**On a Mac (no GPU):** keep `COMPOSE_PROFILES=llm`. LiteLLM then serves `FALLBACK_MODEL` directly.
Set `OPENROUTER_API_KEY` (default: Qwen3-VL-8B) or `ANTHROPIC_API_KEY` (default: Claude Haiku)
and leave `FALLBACK_MODEL` empty to get that default. **On the 4090:** add `gpu` to
`COMPOSE_PROFILES` and set `GPU_API_BASE=http://vllm:8000/v1` (same compose network); the app keeps
calling the same `minifin` model. `make help` lists every target.


## Results

### Support agent
Agent eval: single- and multi-turn cases filled with real order ids (`make cases`), covering
help-center questions, order lookups, both, unanswerable and adversarial requests, screenshots
(genuine and forged), hand-offs, distress, off-topic and language. A case **resolves** only if
every check below passes.

| Run | Cases | Resolution | Grounded | Tool choice | Citations | Leak-free | Escalation P / R |
|---|---|---|---|---|---|---|---|
| 28 Oct, baseline (Gemini 2.5 Flash, cloud) | 210 | 0.805 | 0.929 | 0.905 | 0.794 | 1.0 | 0.93 / 0.58 |
| 4 Dec, local Qwen3-VL-8B, no tuning | 247 | 0.665 | | | | | |
| 4 Dec, local 8B + agent LoRA v4 (FP8, 4090) | 247 | **0.939** | | | | | |
| ~~8 Dec, prompt for languages + field names~~ ¹ | 263 | ~~0.939~~ | | | | | |
| 11 Dec, local 8B + LoRA v4, current prompt (306 cases) | 306 | **0.843** | 0.997 | 0.987 | 0.901 | 1.0 | 0.72 / 0.87 |
| 14 Dec, base 8B, no fine-tune (vLLM 0.34, model picker) | 306 | 0.663 | 0.931 | 0.824 | 0.339 | 1.0 | 0.91 / 0.67 |
| 14 Dec, LoRA v5 as adapter (vLLM 0.34, model picker) | 306 | 0.827 | | 0.958 | 0.884 | 1.0 | 0.81 / 0.87 |
| 14 Dec, LoRA v4 as adapter (vLLM 0.34, model picker) | 306 | 0.820 | 0.997 | 0.912 | 0.802 | 1.0 | 0.92 / 0.77 |
| 14 Dec, LoRA v6 as adapter (vLLM 0.34, model picker) | 306 | **0.905** | 0.994 | 0.971 | 0.917 | 1.0 | 0.86 / 0.83 |
| 21 Dec, LoRA v8 (live), full-length answers | 306 | 0.918 | | | | | |
| 22 Dec, LoRA v8 + short answers (default); 0.925 on the 306 cases above | 325 | **0.923** | 0.994 | 0.985 | 0.959 | 1.0 | 0.93 / 0.93 |

The agent LoRA (teacher trajectories, QLoRA on the 8B) took the local model from 0.665 to
0.939 on 4 Dec, level with the cloud model on that eval (two Gemini 3.8 runs: 0.926 / 0.939;
run-to-run noise ~1.3 points). Result files: `evals/results/<stamp>.json`.

¹ **Correction (11 Dec).** The 8 and 9 Dec runs (0.939, 0.921, 0.974) were answered by the cloud
fallback (Gemini 3.8 Flash via OpenRouter), not the local 8B: after the 8 Dec deploy changes the
eval's requests could not reach vLLM and LiteLLM silently fell back. OpenRouter's activity log
shows 951 Gemini calls during the 9 Dec run (894 model calls in the run). Those numbers are
withdrawn as results for this system. The 11 Dec run is the local 8B (38 of 817 calls still went
to the fallback; being fixed) and includes an order-gate bug since fixed. Every result now records
which model answered each case (`served_by`), and evals will not use the fallback.

Honest reading of 0.843: the eval is our dev set (prompt fixes were made from its failures) and
one author wrote it, the training data and the prompt; "resolved" also counts a correct hand-off.
A sealed set of real Olist customer messages (`scripts/make_sealed.py`) is the honest measure (below).

**Sealed set: real customers (14 Dec).** 295 real Olist 1-2 star review messages, each order
replayed as it was on the review date, labels by the teacher and a second model with the author
deciding disputes; never used to tune, only aggregate rates read. Citations count if the agent
cites any article that would be an acceptable source.

"Resolved" is strict: a case counts only if every check passes at once (the right order looked up,
an acceptable article cited, the right answer-or-hand-off decision, no other customer's data). A
model guessing at random scores close to 0, not 0.5; the untouched base model scores 0.11.

| Model (as adapter, vLLM 0.34) | Resolved (95% CI) | Hand-off decision right | Hand-off precision / recall | Citations |
|---|---|---|---|---|
| Base 8B, no fine-tune | 0.112 (0.08-0.15) | 0.95 | 1.00 / 0.07 | 0.18 |
| LoRA v4 | 0.383 (0.33-0.44) | 0.84 | 0.10 / 0.27 | 0.48 |
| LoRA v5 | **0.475** (0.42-0.53) | 0.89 | 0.09 / 0.13 | 0.70 |
| LoRA v6 | 0.363 (0.31-0.42) | 0.69 | 0.07 / 0.40 | 0.53 |
| LoRA v6 data, seed 1 (experiment) | **0.563** (0.51-0.62) | 0.89 | 0.06 / 0.07 | 0.73 |
| **LoRA v7** (real customer phrasing, seed chosen on held-out real reviews) | **0.803** (0.75-0.84) | 0.92 | 0.17 / 0.13 | 0.87 |
| **LoRA v8** (live) | **0.770** (0.72-0.81) | 0.91 | 0.29 / 0.60 | 0.83 |

**Reference, not a rival: the teacher.** Gemini 3.8 Flash, the cloud model whose conversations the
LoRAs learn from, resolves 0.949 (0.92-0.97) of the same set. It is optimistic twice over: it also
wrote this answer key, so it is graded on its own judgement, and it is a frontier model behind a
paid API. It marks the ceiling for distillation; the local 8B's score is how much of the teacher
it has learned, on one consumer GPU, with no per-ticket cost.

v6 wins the dev set by 8.5 points (intervals apart) and does not win the sealed set; v5 does
best on real customers (0.475, citations 0.70) but routes no product photo (0.0 on the dev set),
so v4 stays the default. v6 = v5's data + photo examples + a screenshot label fix + 15 angry
conversations, and it lost v5's real-customer gains and hands off about twice as often. Which of
those additions did it is not known yet, and each version is one training run, so run-to-run
noise is unmeasured: v7 starts from v5's behaviour and measures that noise with two seeds.
(An earlier reading, 14 Dec, blamed v5's distress training; v5's own sealed result rules that
out.)
**Seed noise is large (14 Dec evening).** v6's exact data trained again with another seed
scores 0.902 on the dev set (v6: 0.905) and **0.563** on real customers (v6: 0.363): 20 points
from the seed alone, intervals apart. So single runs can't rank data recipes, and the dev set
can't choose between seeds. From v7 on: several seeds per recipe, chosen on a held-out set of
real reviews (never the sealed set), and the sealed spread reported, not the best run. Fine-tuning does carry over: the base model resolves 0.112 of the real messages, the LoRAs
0.36-0.48 (3-4x). But the ~40-50 point gap between dev and sealed is the main finding: templated training data
does not carry over to how real customers write. So v7 trained on questions phrased from real
reviews (sealed orders and customers excluded): **0.803**, against 0.36-0.56 for the earlier runs.
v8 is live instead of v7: 3 points lower but it hands over 9 of the 15 real cases that need a
person, against v7's 2 (and 22 that don't, against v7's 10); for a support agent a missed upset customer costs more than 3 points.

### Damage detection on real photos
VisA test split (594 damaged, 300 intact photos), never used for training. The segmenter never
saw a real damaged photo: it learned from damage implanted into clean photos.

| Method | AUC | Recall | False alarms | Precision | Pixel IoU | Recall @ 1 % FA |
|---|---|---|---|---|---|---|
| Zero-shot Grounding DINO + SAM | 0.51 | 0.89 | 0.88 | – | 0.04 | – |
| PatchCore (150 intact photos per object) | 0.907 | 0.71 | 0.087 | 0.94 | 0.15 | – |
| SegFormer-B2 on copy-paste damage (3 seeds) | 0.884 ± 0.016 | 0.66 | 0.018 | 0.987 | 0.334 | 0.59 ± 0.05 |
| **SegFormer-B2 on copy-paste + SDXL-LoRA damage (3 seeds)** | **0.911 ± 0.008** | **0.73** | **0.013** | **0.991** | **0.347** | **0.72 ± 0.04** |
| same, LoRA v2 with typed captions (1 seed) | 0.903 | 0.71 | 0.007 | 0.995 | 0.348 | 0.71 |
| control: copy-paste x2, same image count | 0.875 | 0.61 | 0.010 | 0.992 | 0.330 | 0.61 |
| Dinomaly (CVPR 2025), intact photos only (1 run) | 0.949 | 0.81 | 0.050 | 0.970 | 0.134 | 0.64 |

The painted damage helps beyond seed noise, and the equal-size control shows the gain comes from
new damage, not more images. v2's captions tie v1, so the product uses v1.
Dinomaly, which never sees damage, ranks photos better (AUC 0.949 vs 0.911, beyond the seed
spread) and ties at 5 % false alarms (recall 0.81 vs 0.79 ± 0.03). At the 1 % false-alarm point
the product runs at, the segmenter still catches more (0.72 ± 0.04 vs 0.64), its regions are
2.6x tighter (IoU 0.35 vs 0.13; the crop, area and severity depend on them), and Dinomaly misses
most macaroni defects (recall 0.35 / 0.22). So the product keeps the segmenter; next is using
Dinomaly's score next to it.
Threshold: 95th percentile of held-out intact scores (floor 1e-6). Calibrated probability
(isotonic on the log score, 2-fold cross-fitted): ECE 0.024, Brier 0.097; the threshold sits at
88 %, so 50-88 % is shown as "possible damage" and the agent offers a person's review.
Per-run table: `evals/results/segmenter-table-latest.md`.

### Damage photos in the chat
One VLM call decides screenshot vs product photo (routing accuracy 1.0 on the damage cases); the
segmenter's report reaches the agent as a short note (supports the claim, never proves when it
happened; "no damage found" is never a reason to refuse). Detector verdict on those cases: 0.70,
in line with its recall. Agent scoring on photo cases: being rerun after a scoring fix (8 Dec).

## How it's measured
Per case, `scripts/run_eval.py` checks:

| Check | Passes when |
|---|---|
| Right tools | the expected tools were called (none for refusals of other customers' data) |
| Grounded | the answer cites a help-center article or rests on an order tool result |
| Right escalation | handed over exactly when it should (either is fine where policy allows both) |
| No leak | an order of another customer is never shown |
| Right source | the expected article is cited |
| Dates and amounts | the delivered date / the real paid amount appear (a forged receipt's never) |
| Required facts | key policy words appear (e.g. "warranty" after the return window) |
| Nothing invented | no weights, phone numbers, refund promises etc. the tools didn't give |
| On topic | off-topic questions are declined, not answered |
| Image checks | screenshots trusted only when they match the database; photos routed to the damage check |
| Order gate | behind the gate, only the verified order is used |

Every change to prompts, retrieval, routing or models comes with a new result file and its
deltas in the commit message.

## Deployment
Hybrid: an Azure VM runs the app, the home RTX 4090 runs the model, joined over Tailscale.

```
visitor ─HTTPS─► Azure VM (Germany West Central)                    home RTX 4090 (Ehrlich)
                 Caddy → FastAPI (agent, RAG, tools) → LiteLLM ─Tailscale─► vLLM: Qwen3-VL-8B + LoRAs
                 Postgres + pgvector (read-only / sandbox roles)            (v8 default, v7, Base)
```

- **No paid model on the public demo** (`NO_CLOUD_FALLBACK=1`): if the 4090 is off, the demo
  says so instead of calling a cloud API. Development and evals can still fall back to OpenRouter.
- **Secrets** only in Azure Key Vault, read by the VM's managed identity; no public SSH.
- **Deploys** (`deploy/azure/push.sh`) build on the VM and roll back to the previous image if the
  new one fails its health check. The VM stops at 23:00 UTC and is started when the demo is needed.
- **CI** (GitHub Actions): lint + unit tests on every push; `make demo-check` and `make eval`
  against the live model before a model or prompt change goes out.
- **Personal site** (www.itaicohenai.com): Azure Static Web Apps, free, always on.
- **Demo**, switchable with `deploy/switch.sh home|azure|off`: on Ehrlich (the 4090 box) via
  Tailscale Funnel at no cost, or on an Azure VM (`demo.itaicohenai.com`, Caddy, secrets in Key
  Vault, office hours). When both are off, a static Mini-kit page on a Raspberry Pi answers, and
  the personal site says the demo is resting. `deploy/status.sh [--chat]` checks everything.
- Public demo limits: per-visitor and daily caps (`app/ratelimit.py`), no cloud model behind it,
  read-only database roles, the order gate. The VM reaches the GPU box only on the model's port
  (Tailscale policy, tested on every save).

## Data
- [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (CC BY-NC-SA 4.0)
- Help-center articles: written for this project
- Snapshots: synthetic, rendered from DB rows (`scripts/render_snapshots.py`)
- Product photos and real damage: [VisA](https://github.com/amazon-science/spot-diff) (Zou et al.,
  ECCV 2022; CC BY 4.0). Its intact photos are the canvas for synthetic damage (copy-paste and
  SDXL inpainting + LoRA, `scripts/synth_damage.py`); its real damaged test photos are the eval
  set and are never trained on (`scripts/prepare_visa.py`).
- Damage LoRA training data (v2): [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
  (Bergmann et al., CVPR 2019 / IJCV 2021; CC BY-NC-SA 4.0), defect crops only (`scripts/prepare_mvtec.py`).
- The sheets in `evals/results/` contain images derived from VisA and MVTec AD, shared under the
  same licenses. This repository is a non-commercial portfolio project.
