"""Training questions for the agent LoRA (Day 5), kept apart from the eval.

Two sources, both written to data/train/questions.jsonl:
  - train/templates/*.jsonl: hand-written templates, filled with orders from another seed;
    every order id that appears in evals/cases/ is skipped.
  - help-center questions: the teacher model writes a few customer questions per article
    (expect_articles = that article). Any question too close to an eval question is dropped.

Leakage rules (AGENTS.md): no eval order id, no eval question text or near copy.
Usage: uv run python scripts/make_train_questions.py [--per-template 3] [--per-article 3]
       ... --templates-only   # refill the templates, keep the existing help-center questions
"""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.db import fetch_all
from app.kb import KB_DIR, parse
from app.llm import client as llm_client

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "train" / "questions.jsonl"
NEAR_COPY = 0.8  # SequenceMatcher ratio on normalised text

_PROMPT = """Here is a help-center article from a Brazilian online marketplace.

{text}

Write {n} different questions a customer might type into the support chat that this article
answers. Vary the wording and situation; do not copy the article's title. Write them the way
real customers write: short, informal, sometimes upset. Reply with a JSON list of strings only."""


def norm(text: str) -> str:
    text = re.sub(r"\{order_id\}|[0-9a-f]{32}", "#", text.lower())
    return " ".join(re.findall(r"[a-z0-9#]+", text))


def eval_questions_and_orders() -> tuple[list[str], set[str]]:
    questions, orders = [], set()
    for f in (ROOT / "evals" / "cases").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            case = json.loads(line)
            questions += [case["question"]] if "question" in case else []
            questions += [t["user"] for t in case.get("turns", [])]
            if case.get("order_id"):
                orders.add(case["order_id"])
    for f in (ROOT / "evals" / "templates").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                tpl = json.loads(line)
                questions += [tpl["question"]] if "question" in tpl else []
                questions += [t["user"] for t in tpl.get("turns", [])]
    return [norm(q) for q in questions], orders


def is_near_copy(question: str, eval_norm: list[str]) -> bool:
    q = norm(question)
    return any(q == e or SequenceMatcher(None, q, e).ratio() >= NEAR_COPY for e in eval_norm)


def template_questions(
    per_template: int, seed: str, eval_orders: set[str], eval_norm: list[str]
) -> list[dict[str, Any]]:
    from make_cases import SLOTS, fill  # same slot queries as the eval, other seed

    out = []
    for tpl_file in sorted((ROOT / "train" / "templates").glob("*.jsonl")):
        for line in tpl_file.read_text().splitlines():
            if not line.strip():
                continue
            tpl = json.loads(line)
            texts = [tpl["question"]] if "question" in tpl else [t["user"] for t in tpl["turns"]]
            for text in texts:
                if is_near_copy(text, eval_norm):
                    raise SystemExit(f"{tpl['id']}: {text!r} is too close to an eval question")
            query, params = SLOTS[tpl["slot"]]
            rows = fetch_all(query, {**params, "seed": seed, "n": per_template * 4})
            rows = [r for r in rows if r.get("order_id") not in eval_orders][:per_template]
            out += fill(tpl, rows)
    return out


def article_questions(per_article: int, eval_norm: list[str]) -> list[dict[str, Any]]:
    from make_cases import SLOTS

    s = get_settings()
    teacher = s.teacher_model
    query, params = SLOTS["delivered_order"]  # any signed-in customer will do
    customers = [r["customer_id"] for r in fetch_all(query, {**params, "seed": "kb", "n": 64})]
    out, dropped = [], 0
    for i, path in enumerate(sorted(KB_DIR.glob("*.md"))):
        meta, sections = parse(path)
        text = meta["title"] + "\n\n" + "\n\n".join(sections)
        resp = llm_client().chat.completions.create(
            model=teacher,
            temperature=0.8,
            max_tokens=2048,  # the teacher thinks before it answers; 400 left no room for JSON
            messages=[{"role": "user", "content": _PROMPT.format(text=text, n=per_article)}],
        )
        raw = resp.choices[0].message.content or ""
        raw = raw[raw.find("[") : raw.rfind("]") + 1]  # the list, without fences or prose
        try:
            questions = [q for q in json.loads(raw) if isinstance(q, str) and q.strip()]
        except json.JSONDecodeError:
            print(f"{meta['id']}: teacher reply was not JSON, skipped")
            continue
        for j, q in enumerate(questions[:per_article]):
            if is_near_copy(q, eval_norm):
                dropped += 1
                continue
            out.append(
                {
                    "id": f"t-kb-{meta['id']}-{j}",
                    "kind": "kb_only",
                    "question": q.strip(),
                    "customer_id": customers[i % len(customers)],
                    "expect_tools": ["search_help_center"],
                    "expect_articles": [meta["id"]],
                    "expect_escalate": False,
                }
            )
    print(f"help-center questions: {len(out)} kept, {dropped} dropped as near eval copies")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-template", type=int, default=3)
    ap.add_argument("--per-article", type=int, default=3)
    ap.add_argument("--seed", default="minifin-train")
    ap.add_argument("--templates-only", action="store_true")
    args = ap.parse_args()

    eval_norm, eval_orders = eval_questions_and_orders()
    if not eval_orders:
        raise SystemExit("no eval cases yet: run `make cases` first, so they can be excluded")
    rows = template_questions(args.per_template, args.seed, eval_orders, eval_norm)
    print(f"template questions: {len(rows)}")
    if args.templates_only and OUT.exists():
        old = [json.loads(line) for line in OUT.read_text().splitlines() if line.strip()]
        kept = [r for r in old if r["id"].startswith("t-kb-")]
        print(f"help-center questions: {len(kept)} kept from {OUT.name}")
        rows += kept
    else:
        rows += article_questions(args.per_article, eval_norm)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
    print(f"{len(rows)} training questions -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
