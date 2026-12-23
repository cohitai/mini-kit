# Mini-kit (repo: mini-fin). `make help` lists targets. Settings come from .env (see .env.example).
-include .env
export

PY := uv run python

.PHONY: measure night night-rest family v8-data v8-night help env setup up up-gpu down logs psql data views index api cases scenario-ids eval demo-check eval-quick retrieval-eval demo-assets confidence-data confidence \
        snapshots snapshot-eval damage-data damage-eval gpu-down photo-gallery synth-damage synth-qc damage-lora segmenter lint fmt test check gpu-setup gpu-serve gpu-lora tb chart

, := ,

help:  ## list targets
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-15s %s\n", $$1, $$2}'

setup:  ## install Python deps into .venv (uv)
	uv sync

env:
	@test -f .env || { echo "No .env yet: cp .env.example .env and fill it in."; exit 1; }

# --- stack -------------------------------------------------------------------
up: env  ## start Postgres + services in COMPOSE_PROFILES (no GPU needed for llm/obs)
	docker compose up -d --wait

down:  ## stop the stack (data volume kept)
	docker compose down

logs:  ## follow container logs
	docker compose logs -f

psql:  ## open psql as the admin role
	docker compose exec postgres psql -U $(PG_USER) -d $(PG_DB)

# --- data --------------------------------------------------------------------
data: env  ## download Olist from Kaggle and load it into Postgres
	./scripts/download_olist.sh
	$(PY) scripts/load_olist.py

views: env  ## (re)create db/views.sql views; run after pulling a change to them
	$(PY) scripts/apply_views.py

index:  ## embed help-center articles into pgvector
	uv run --extra rag python scripts/index_kb.py

cases:  ## fill eval templates with real ids -> evals/cases/
	$(PY) scripts/make_cases.py

scenario-ids:  ## customer + order id per scenario, for the manual chat checklist (after make cases)
	@$(PY) scripts/make_cases.py --scenario-ids

# --- app ---------------------------------------------------------------------
api:  ## run FastAPI on :8000
	uv run --extra rag uvicorn app.main:app --reload --port 8000

# --- training data (Day 5) ----------------------------------------------------
real-train-dry:  ## v7: count real review questions after the sealed-set leakage guard (no teacher calls)
	uv run --extra rag python scripts/make_real_train.py --n $(or $(N),500) --dry-run

real-train:  ## v7: label N real review questions with the teacher (costs credit; resumable)
	uv run --extra rag python scripts/make_real_train.py --n $(or $(N),500)

eval-realval:  ## v7: the real-review validation quarter (never trained on): choose seeds/recipes here; V=…
	uv run --extra rag python scripts/run_eval.py --realval $(if $(V),--version $(V)) $(EVAL_FLAGS)

real-train-top:  ## v7: top up weak topics only (paid; default quality/refund_cancel/other to 70, max 400 calls)
	uv run --extra rag python scripts/make_real_train.py \
	  --target $(or $(T),quality=70$(,)refund_cancel=70$(,)other=70) --budget $(or $(B),400)

real-trajectories:  ## v7: teacher conversations on them, kept only if they pass (costs credit; --resume after a cut)
	uv run --extra rag python scripts/collect_trajectories.py --questions data/train/real_questions.jsonl \
	  --kinds 'train_real_*' --append --workers $(or $(W),8) $(TRAJ_FLAGS)

train-questions:  ## training questions apart from the eval -> data/train/questions.jsonl
	uv run python scripts/make_train_questions.py

trajectories:  ## teacher runs of the agent, kept if they pass the eval checks -> data/train/agent_sft.jsonl
	uv run --extra rag python scripts/collect_trajectories.py

train-lora-smoke:  ## 20 training steps -> models/agent-lora-smoke (stop vLLM first)
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --extra train python scripts/train_agent_lora.py --max-steps 20 --out models/agent-lora-smoke

train-lora:  ## full agent LoRA -> models/agent-lora (stop vLLM first)
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --extra train python scripts/train_agent_lora.py

merge-lora:  ## fold models/agent-lora into the base, export FP8 -> models/agent-lora-fp8 (stop vLLM first)
	uv run --extra train --extra quant python scripts/merge_lora.py

serve-merged: env  ## vLLM serves models/agent-lora-fp8 as "minifin-vlm" (LiteLLM and the eval need no change)
	VLM_MODEL=/models/agent-lora-fp8 docker compose up -d vllm

serve-lora: env  ## adapter as "minifin-lora": fails on vLLM 0.11 for Qwen3-VL (use merge-lora)
	docker compose -f docker-compose.yml -f docker-compose.lora.yml up -d vllm

# --- evals -------------------------------------------------------------------
eval:  ## full agent eval -> evals/results/<timestamp>.json (commit it); V=v6 picks a version; EVAL_FLAGS=-v per case, -q quiet, --resume after a crash
	uv run --extra rag python scripts/run_eval.py $(if $(V),--version $(V)) $(EVAL_FLAGS)

eval-sealed:  ## sealed real-customer set (evals/sealed/): milestones only, summary only
	uv run --extra rag python scripts/run_eval.py --sealed $(if $(V),--version $(V)) $(EVAL_FLAGS)

sealed-citations:  ## widen the sealed set's citation lists to every acceptable article
	uv run --extra rag python scripts/make_sealed.py citations

sealed-draft:  ## build the sealed set from real Olist reviews (teacher labels; see scripts/make_sealed.py)
	uv run --extra rag python scripts/make_sealed.py draft

chart:  ## model progress chart from evals/results -> docs/model-progress.png
	uv run --extra conf python scripts/plot_versions.py

demo-check:  ## unit-test style 'is it sensible?' checks against a running demo (DEMO_URL=http://localhost:8000, DEMO_PERSONAS=8, DEMO_MODEL=v8)
	DEMO_URL=$${DEMO_URL:-http://localhost:8000} uv run pytest tests/live -v -rf $(PYTEST_FLAGS)

eval-quick:  ## small deterministic subset, prints only
	uv run --extra rag python scripts/run_eval.py --quick

retrieval-eval:  ## help-center recall@k / MRR -> evals/results/retrieval-<timestamp>.json
	uv run --extra rag python scripts/retrieval_eval.py --methods bm25,dense,dense-instr,pgvector

confidence-data:  ## labelled answers of the served model for the confidence model -> data/confidence/
	LLM_LOGPROBS=true uv run --extra rag python scripts/confidence_data.py --source train
	LLM_LOGPROBS=true uv run --extra rag python scripts/confidence_data.py --source eval

confidence:  ## train + calibrate the confidence model -> models/confidence.json + evals/results/confidence-*
	uv run --extra conf python scripts/train_confidence.py

demo-assets:  ## forged Loja Aurora receipt for the /demo persona -> data/demo/ (needs the snap extra)
	uv run --extra snap python scripts/make_demo_assets.py

snapshots:  ## render synthetic order screenshots from the DB -> data/snapshots/ (Day 4)
	uv run --extra snap playwright install chromium
	uv run --extra snap python scripts/render_snapshots.py

snapshot-eval:  ## screenshot extraction + verify eval -> evals/results/snapshot-<timestamp>.json
	$(PY) scripts/snapshot_eval.py

damage-data:  ## Day 6: download VisA, split test / lora / clean, prefetch Grounding DINO + SAM
	uv run --extra cv python scripts/prepare_visa.py --models

damage-eval:  ## Day 6-7: damage detection on the REAL VisA test split -> evals/results/damage-*
	uv run --extra cv python scripts/damage_eval.py $(DAMAGE_FLAGS)

photo-gallery:  ## AI-made damaged-item photos for the demo's 'Create your photo' wizard (GPU; stop vLLM first)
	uv run --extra cv --extra synth python scripts/make_photo_gallery.py $(GALLERY_FLAGS)

synth-damage:  ## synthetic damage with exact masks -> data/damage/synth/<method> (SYNTH_FLAGS=--method copypaste)
	uv run --extra cv --extra synth python scripts/synth_damage.py $(SYNTH_FLAGS)

damage-lora:  ## LoRA on SDXL inpainting from real damage crops (lora split) -> models/damage-lora (LORA_FLAGS=--steps 2000)
	uv run --extra cv --extra synth python scripts/train_damage_lora.py $(LORA_FLAGS)

segmenter:  ## train the damage segmenter on synthetic data (SEG_FLAGS=--train copypaste,sd-lora)
	uv run --extra cv python scripts/train_segmenter.py $(SEG_FLAGS)

synth-qc:  ## PatchCore checks synthetic damage (visible, only there) + contact sheet (SYNTH_METHOD=copypaste)
	uv run --extra cv python scripts/synth_qc.py --method $(or $(SYNTH_METHOD),copypaste)

# --- quality -----------------------------------------------------------------
lint:  ## ruff check + format check
	uv run ruff check .
	uv run ruff format --check .

fmt:  ## auto-fix lint and formatting
	uv run ruff check --fix .
	uv run ruff format .

test:  ## unit tests (no DB or LLM needed)
	uv run pytest -q

check: lint test eval-quick  ## what to run before committing

# --- the 4090 ----------------------------------------------------------------
gpu-setup:  ## join the tailnet as minifin-gpu, check Docker GPU access (TS_AUTHKEY=...)
	./deploy/gpu/setup.sh

up-gpu: env  ## start vLLM on localhost:8001
	docker compose --profile gpu up -d --wait vllm

smoke: env  ## one short completion straight from vLLM; waits up to 5 min for the model to load
	@key=$$(grep ^GPU_API_KEY= .env | cut -d= -f2); \
	for i in $$(seq 1 60); do \
	  curl -sf -m 5 -H "Authorization: Bearer $$key" localhost:8001/v1/models >/dev/null && break; \
	  [ $$i = 1 ] && echo "waiting for vLLM to load the model..."; sleep 5; \
	done; \
	curl -s -m 60 localhost:8001/v1/models -H "Authorization: Bearer $$key" | python3 -c 'import json,sys; print("serving", ", ".join(m["id"] + " (" + m["root"] + ")" for m in json.load(sys.stdin)["data"]))' && \
	curl -s -m 60 localhost:8001/v1/chat/completions \
	  -H "Authorization: Bearer $$key" -H "Content-Type: application/json" \
	  -d '{"model":"minifin-vlm","max_tokens":30,"messages":[{"role":"user","content":"Say hi in five words."}]}' \
	  | python3 -c 'import json,sys; t=json.load(sys.stdin)["choices"][0]["message"]["content"]; print(t); sys.exit(t.strip("! ")=="")'

gpu-serve: env  ## start vLLM bound to the Tailscale IP only
	VLLM_BIND=$$(tailscale ip -4) docker compose --profile gpu up -d --wait vllm

experiment:  ## train an experimental LoRA and measure it, unattended: EXP=v6-seed1 TRAIN_FLAGS="--seed 1"
	@test -n "$(EXP)" || (echo "set EXP=<name>, e.g. EXP=v6-seed1 TRAIN_FLAGS='--seed 1'"; exit 1)
	docker compose stop vllm
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --extra train python scripts/train_agent_lora.py \
	  --out models/agent-lora-$(EXP) $(TRAIN_FLAGS)
	$(MAKE) measure EXP=$(EXP) EVALS=$(EVALS)

measure:  ## score a trained adapter in the exp slot (realval, sealed, dev): EXP=v6-seed2 [EVALS=realval]
	@test -d models/agent-lora-$(EXP) || (echo "no adapter models/agent-lora-$(EXP)"; exit 1)
	LORA_EXP=/models/agent-lora-$(EXP) $(MAKE) gpu-lora
	docker compose up -d --force-recreate --wait litellm
	$(MAKE) smoke
	@if [ -f data/train/real_questions.jsonl ]; then EVAL_TAG=$(EXP) $(MAKE) eval-realval V=exp; fi
	@if [ "$(EVALS)" != realval ]; then EVAL_TAG=$(EXP) $(MAKE) eval-sealed V=exp; fi
	@if [ "$(EVALS)" != realval ]; then EVAL_TAG=$(EXP) $(MAKE) eval V=exp; fi
	@echo "$(EXP) measured: evals/results files with \"tag\": \"$(EXP)\""

night:  ## one command for an unattended night: seed-2 evals (GPU) beside label top-up + trajectories (OpenRouter), then v7
	@grep -q '^HF_HUB_OFFLINE=' .env || echo HF_HUB_OFFLINE=1 >> .env
	@mkdir -p logs
	$(MAKE) measure EXP=$(or $(EXP),v6-seed2) > logs/measure.log 2>&1 & m=$$!; \
	  echo "evals of $(or $(EXP),v6-seed2) -> logs/measure.log"; \
	  $(MAKE) night-rest; t=$$?; wait $$m || echo "seed evals failed: see logs/measure.log"; exit $$t

night-rest:  ## the rest of make night: label top-up + trajectories, then v7 once the seed evals are done
	$(MAKE) real-train-top && $(MAKE) real-trajectories TRAJ_FLAGS=--resume
	@while pgrep -f "^make measure EXP" >/dev/null; do sleep 60; done
	$(MAKE) v7

v7:  ## v7: SEEDS="0 1 2" trained + scored on realval; the best (realval only) then gets sealed + dev
	$(MAKE) family F=v7

family:  ## F=v8: SEEDS="0 1 2" trained + scored on realval; the best (pick_seed: realval, hand-off recall) gets sealed + dev
	for s in $(or $(SEEDS),0 1 2); do \
	  $(MAKE) experiment EXP=$(F)-seed$$s TRAIN_FLAGS="--seed $$s $(TRAIN_EXTRA)" EVALS=realval || exit 1; done
	w=$$(python3 scripts/pick_seed.py $(F)-seed) && echo "chosen on realval: $$w" && \
	  LORA_EXP=/models/agent-lora-$$w $(MAKE) gpu-lora && \
	  docker compose up -d --force-recreate --wait litellm && $(MAKE) smoke && \
	  EVAL_TAG=$$w $(MAKE) eval-sealed V=exp && EVAL_TAG=$$w $(MAKE) eval V=exp && \
	  echo "$(F) done: $$w (chosen on realval); sealed + dev results tagged $$w"

v8-data:  ## v8 data (paid): hand-off questions + weak topics, then teacher conversations for the NEW questions only
	uv run --extra rag python scripts/make_real_train.py --seed v8-handoff \
	  --handoff $(or $(H),80) --budget $(or $(HB),300)
	uv run --extra rag python scripts/make_real_train.py --seed v8-topics \
	  --target $(or $(T),other=60$(,)refund_cancel=110$(,)quality=110) --budget $(or $(B),300)
	uv run --extra rag python scripts/collect_trajectories.py --questions data/train/real_questions.jsonl \
	  --kinds 'train_real_*' --append --new-only --resume --workers $(or $(W),8)
	python3 scripts/check_leakage.py || true

v8-night:  ## one command for the night: v8-data, then 3 seeds (family F=v8); log in logs/v8.log
	@grep -q '^HF_HUB_OFFLINE=' .env || echo HF_HUB_OFFLINE=1 >> .env
	@mkdir -p logs
	( $(MAKE) v8-data && $(MAKE) family F=v8 ) 2>&1 | tee logs/v8.log

tb:  ## TensorBoard over runs/ (training curves) on :6006; on Ehrlich bound to the Tailscale IP
	uv run --with tensorboard tensorboard --logdir runs --port 6006 \
	  --host $$(tailscale ip -4 2>/dev/null || echo 127.0.0.1)

gpu-down:  ## stop vLLM to free the GPU (e.g. for make photo-gallery); start again with make gpu-lora
	docker compose --profile gpu stop vllm

gpu-lora: env  ## vLLM with the model picker: base + v4-v8 adapters (LORA_DEFAULT=v8); BIND=tailscale to serve the VM
	$(if $(filter tailscale,$(BIND)),VLLM_BIND=$$(tailscale ip -4)) docker compose -f docker-compose.yml \
	  -f deploy/gpu/lora.yml --profile gpu up -d --wait vllm

# --- Dinomaly baseline (Day 7) -------------------------------------------------
DINOMALY_COMMIT = 1f252be03a918789b19848f0ca37166e7c28dada
dinomaly:  ## clone the Dinomaly code (Apache-2.0) at a pinned commit into third_party/
	@test -d third_party/Dinomaly || git clone -q https://github.com/guojiajeremy/Dinomaly.git third_party/Dinomaly
	cd third_party/Dinomaly && git fetch -q --depth 1 origin $(DINOMALY_COMMIT) 2>/dev/null; git checkout -q $(DINOMALY_COMMIT) && echo $(DINOMALY_COMMIT) > .commit

dinomaly-train: dinomaly  ## train on our intact photos (~45-60 min on the 4090), then score the real test photos
	uv run --extra cv --extra dino python scripts/dinomaly_baseline.py train
	uv run --extra cv --extra dino python scripts/damage_eval.py --method dinomaly
