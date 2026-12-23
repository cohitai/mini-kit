"""All configuration comes from env vars (or .env). Nothing is hard-coded elsewhere."""

import re
from functools import lru_cache

from psycopg.conninfo import make_conninfo
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_db: str = "minifin"
    pg_user: str = "minifin"
    pg_password: str = ""
    pg_readonly_user: str = "minifin_ro"
    pg_readonly_password: str = ""
    # Scenario builder (Day 8): may only INSERT/DELETE in the sandbox schema (db/sandbox.sql).
    pg_sandbox_user: str = "minifin_sandbox"
    pg_sandbox_password: str = ""

    llm_base_url: str = "http://localhost:4000/v1"
    llm_api_key: str = "sk-local-dev"
    llm_model: str = "minifin"
    # Model picker (app/versions.py): the versions a /chat request may ask for, comma-separated,
    # e.g. "v4,v5,v6,base". Each is a LiteLLM route minifin-<version> and, on the 4090, a LoRA
    # adapter of the same name (make gpu-lora). Empty: no picker, every chat uses llm_model.
    model_versions: str = ""
    model_default: str = ""  # one of model_versions; empty: the first one
    # Teacher for the agent LoRA's training data (scripts/collect_trajectories.py): LiteLLM's
    # fallback route, i.e. the cloud model, never the 4090 model being trained.
    teacher_model: str = "minifin-fallback"
    # Cap on generated tokens per LLM call, so a misbehaving model fails fast instead of
    # generating until the gateway times out.
    llm_max_tokens: int = 1024

    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    # Prefix queries (not articles) with the bge retrieval instruction (app/tools/rag.py).
    # scripts/retrieval_eval.py measures recall with and without it.
    embed_query_instruction: bool = False
    rag_top_k: int = 5

    agent_max_steps: int = 6
    # After agent_max_steps tool steps, one more step with tools off so the model answers from
    # what it found; false = the old canned hand-off at the limit.
    agent_answer_at_limit: bool = True
    # Length layer: a second pass shortens final answers to about this many words, keeping every
    # citation and adding no numbers (else the full answer stays). 0 = off. Eval before default.
    answer_max_words: int = 40  # Short by default: no loss on the dev set (22 Dec)
    # Force a tool call on the first step (tool_choice="required"). Every answer must be grounded
    # in a tool result anyway; small models otherwise answer policy questions from the prompt.
    agent_first_tool_required: bool = True
    # "Today" for the order tools, as YYYY-MM-DD. Olist ends in 2018, so by default it is the
    # latest purchase date in the DB; otherwise every open order would look years late.
    as_of: str = ""
    # An onboarded shop (scripts/onboard.py): its slug. Empty = the Olist demo shop. The
    # read-only connection then reads schema shop_<slug> first (same view names, db/shop_views.sql).
    shop: str = ""
    enable_damage_cv: bool = False
    # The damage segmenter for product photos in /chat (app/snapshot/photo.py): v1, copy-paste +
    # SDXL-LoRA damage, the best verified model (AUC 0.911 on real VisA photos, 3 seeds).
    damage_model: str = "models/segmenter-copypaste+sd-lora"
    # Ask the LLM for token log-probabilities (vLLM supports it): the confidence model uses the
    # final answer's mean/min log-probability. Off by default, since not every provider accepts it.
    llm_logprobs: bool = False
    # Confidence model (scripts/train_confidence.py). CONFIDENCE_GATE > 0 hands over every answer
    # whose calibrated confidence is below it; 0 only reports the confidence.
    confidence_model: str = "models/confidence.json"
    confidence_gate: float = 0.0
    # Names shown in the demo storefront (/demo). The product name is a setting so a rename
    # is one line in .env; the shop is invented on purpose (no real brand).
    product_name: str = "Mini-kit"
    shop_name: str = "Loja Aurora"
    # Order gate (app/gate.py), like a parcel tracker: a chat about an order starts with the short
    # order code + postcode, checked by the server before the model runs. GATE_SECRET signs the
    # session token (Key Vault in production); the gate refuses to open without one.
    order_gate: bool = False
    gate_secret: str = ""
    gate_ttl_minutes: int = 120
    # Read-only admin page (/admin, app/admin.py). Empty: the page does not exist (404).
    admin_token: str = ""
    # Public demo caps (app/ratelimit.py) on /chat and /scenario. RATE_PER_MINUTE=0 turns them off.
    rate_per_minute: int = 0
    rate_per_day: int = 60
    rate_global_per_day: int = 2000

    def search_path(self) -> str | None:
        """`shop_<slug>, public` for an onboarded shop, None for the demo shop."""
        if not self.shop:
            return None
        if not re.fullmatch(r"[a-z][a-z0-9-]{1,30}", self.shop):
            raise ValueError(f"SHOP={self.shop!r}: lowercase letters, digits and dashes only")
        return f"shop_{self.shop.replace('-', '_')}, public"

    def dsn(self, readonly: bool = True, sandbox: bool = False) -> str:
        if sandbox:
            user, pw = self.pg_sandbox_user, self.pg_sandbox_password
        elif readonly:
            user, pw = self.pg_readonly_user, self.pg_readonly_password
        else:
            user, pw = self.pg_user, self.pg_password
        # make_conninfo quotes values, so an empty or spaced password cannot eat the next option
        return make_conninfo(
            host=self.pg_host, port=self.pg_port, dbname=self.pg_db, user=user, password=pw
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
