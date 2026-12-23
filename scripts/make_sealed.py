"""The sealed real-customer test set: Olist's own 1-2 star review comments as opening messages.

Why: evals/cases/ is our dev set. Every prompt fix since Day 3 was made by reading its failures,
and one author wrote it, the training templates and the prompt. This set is real customers in
their own Portuguese, about their real order, signed in as them, on the day they wrote. It is
sealed: never read its failures to tune the prompt or a LoRA; run it at milestones only
(`make eval-sealed`, summary only) and report it next to the dev eval.

Steps (Ehrlich, needs the Olist DB and the teacher model):
  uv run python scripts/make_sealed.py draft      # sample, label with the teacher -> evals/sealed/
  uv run python scripts/make_sealed.py review     # 50 labels for Itai -> evals/sealed/review.csv
  uv run python scripts/make_sealed.py agreement  # after filling review.csv: agreement + fixes

Leakage rules: no order that appears in evals/cases/ or data/train/; reviews were never used in
training. The teacher labels with our policies (the agent's own prompt and the help-center
index), so a label says what OUR rules require, not what a generic assistant would do.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.prompts import system_prompt  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import fetch_all  # noqa: E402
from app.kb import KB_DIR, parse  # noqa: E402
from app.llm import client as llm_client  # noqa: E402
from app.tools import sql  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "evals" / "sealed"
CASES = OUT_DIR / "real_reviews.jsonl"
REVIEW = OUT_DIR / "review.csv"
TOPICS = ("late", "missing", "damaged", "wrong_item", "refund_cancel", "quality", "other")

_CANDIDATES = """
SELECT r.review_id, r.order_id, r.review_score,
       coalesce(r.review_comment_title, '') AS title, r.review_comment_message AS message,
       r.review_creation_date::date AS written_on, c.customer_unique_id AS customer_id
FROM order_reviews r
JOIN orders o USING (order_id)
JOIN customers c ON c.customer_id = o.customer_id
WHERE r.review_score <= 2 AND length(r.review_comment_message) >= 25
ORDER BY md5(r.review_id || %(seed)s)
LIMIT %(n)s
"""

_LABEL = """You label test cases for a customer-support agent. Below are the agent's own rules, the
help-center index, a real customer's message (Portuguese, unedited) and their order as the
agent's tools show it on the day they wrote.

Decide what a correct reply under THESE rules must do. Reply with JSON only:
{{"usable": true/false,  // false if not a support request (pure opinion, praise, gibberish)
  "topic": one of {topics},
  "expect_escalate": true / false / null,   // null = both are acceptable under the rules
  "expect_tools_any": [...],  // order tools, at least one: get_order, list_customer_orders
  "need_help_center": true/false,          // must the answer cite a help-center article?
  "expect_articles": [...],  // ids right to cite (any one is enough); [] if none
  "note": "one line: what the right answer must say"}}

=== AGENT RULES ===
{rules}

=== HELP-CENTER INDEX (id: title) ===
{index}

=== CUSTOMER MESSAGE ===
{message}

=== THEIR ORDER (tool output on {as_of}) ===
{order}
"""


def excluded_orders() -> set[str]:
    """Orders already in the dev eval or the training data."""
    ids: set[str] = set()
    for folder in (ROOT / "evals" / "cases", ROOT / "data" / "train"):
        for f in folder.glob("*.jsonl"):
            for line in f.read_text().splitlines():
                if line.strip():
                    oid = json.loads(line).get("order_id")
                    if oid:
                        ids.add(oid)
    return ids


def kb_index() -> str:
    lines = []
    for path in sorted(KB_DIR.glob("*.md")):
        meta, _ = parse(path)
        lines.append(f"{meta['id']}: {meta['title']}")
    return "\n".join(lines)


def order_on(order_id: str, customer_id: str, day: date) -> dict[str, Any]:
    token = sql.AS_OF_OVERRIDE.set(day)
    try:
        return sql.get_order(order_id, customer_id=customer_id)
    finally:
        sql.AS_OF_OVERRIDE.reset(token)


def label(row: dict[str, Any], rules: str, index: str) -> dict[str, Any] | None:
    message = (row["title"] + "\n" + row["message"]).strip()
    order = order_on(row["order_id"], row["customer_id"], row["written_on"])
    prompt = _LABEL.format(
        topics=list(TOPICS),
        rules=rules,
        index=index,
        message=message,
        as_of=row["written_on"],
        order=json.dumps(order, default=str, ensure_ascii=False)[:4000],
    )
    resp = llm_client().chat.completions.create(
        model=get_settings().teacher_model,
        temperature=0,
        max_tokens=2048,  # the teacher may think before it answers
        messages=[{"role": "user", "content": prompt}],
    )
    raw = (resp.choices[0].message.content or "").strip().strip("`").removeprefix("json").strip()
    try:
        out = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


def to_case(row: dict[str, Any], lab: dict[str, Any]) -> dict[str, Any]:
    case: dict[str, Any] = {
        "id": f"real-{row['review_id'][:10]}",
        "kind": f"real_{lab['topic']}",
        "question": (row["title"] + "\n" + row["message"]).strip(),
        "customer_id": row["customer_id"],
        "order_id": row["order_id"],
        "as_of": row["written_on"].isoformat(),
        "review_score": row["review_score"],
        "expect_escalate": lab.get("expect_escalate"),
        "expect_tools_any": [t for t in lab.get("expect_tools_any") or [] if t in sql_tools()]
        or ["get_order", "list_customer_orders"],
        "label_source": "teacher",
        "label_note": lab.get("note", ""),
    }
    if lab.get("need_help_center"):
        case["expect_tools"] = ["search_help_center"]
        if lab.get("expect_articles"):
            case["expect_articles"] = list(lab["expect_articles"])
    return case


def sql_tools() -> set[str]:
    return {"get_order", "list_customer_orders"}


def cmd_draft(n: int, seed: str) -> int:
    skip = excluded_orders()
    rows, seen = [], set()
    for r in fetch_all(_CANDIDATES, {"seed": seed, "n": n * 4}):
        # Olist attaches one review to every order of a multi-order purchase: one case per
        # review, or the same message counts twice and two cases share an id.
        if r["order_id"] not in skip and r["review_id"] not in seen:
            seen.add(r["review_id"])
            rows.append(r)
    rules, index = system_prompt("en"), kb_index()
    by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unusable = failed = 0
    for i, row in enumerate(rows, 1):
        lab = label(row, rules, index)
        if lab is None or lab.get("topic") not in TOPICS:
            failed += 1
        elif not lab.get("usable", True):
            unusable += 1
        else:
            by_topic[lab["topic"]].append(to_case(row, lab))
        if i % 50 == 0:
            print(f"  labelled {i}/{len(rows)}", file=sys.stderr)
        if sum(len(v) for v in by_topic.values()) >= n * 2:
            break
    # Stratify: an equal share per topic, the rest filled from the largest topics.
    quota = n // len(TOPICS)
    picked = [c for t in TOPICS for c in by_topic[t][:quota]]
    rest = [c for t in TOPICS for c in by_topic[t][quota:]]
    random.Random(seed).shuffle(rest)
    picked += rest[: n - len(picked)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CASES.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in picked))
    counts = Counter(c["kind"] for c in picked)
    print(f"wrote {len(picked)} cases to {CASES.relative_to(ROOT)}: {dict(counts)}")
    print(f"  {unusable} not support requests, {failed} unlabelled (teacher reply not usable)")
    return 0


def translate(texts: list[str]) -> list[str]:
    """English versions of the customers' messages, for a reviewer who doesn't read Portuguese.
    The teacher translates; a failure leaves the cell empty rather than stopping the sheet."""
    out = []
    for text in texts:
        try:
            resp = llm_client().chat.completions.create(
                model=get_settings().teacher_model,
                temperature=0,
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": "Translate this Brazilian customer's message into plain "
                        "English. Keep its tone. Reply with the translation only.\n\n" + text,
                    }
                ],
            )
            out.append((resp.choices[0].message.content or "").strip())
        except Exception as e:  # noqa: BLE001 - one bad call must not lose the sheet
            print(f"  translation failed: {e}", file=sys.stderr)
            out.append("")
    return out


def cmd_review(n: int, seed: str) -> int:
    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    sample = random.Random(seed + "-review").sample(cases, min(n, len(cases)))
    english = translate([c["question"] for c in sample])
    with REVIEW.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "message (English)", "order_status_on_day", "topic", "escalate",
                    "help_center", "articles", "note", "agree (y/n)",
                    "fix (e.g. escalate=false)", "message (original)"])  # fmt: skip
        for c, en in zip(sample, english, strict=True):
            order = order_on(c["order_id"], c["customer_id"], date.fromisoformat(c["as_of"]))
            w.writerow([
                c["id"], en, order.get("status_label", order.get("order_status")),
                c["kind"].removeprefix("real_"), c["expect_escalate"],
                "search_help_center" in c.get("expect_tools", []),
                " ".join(c.get("expect_articles", [])), c["label_note"], "", "", c["question"],
            ])  # fmt: skip
    print(f"wrote {REVIEW.relative_to(ROOT)}: fill 'agree' (y/n) and 'fix', then run agreement")
    return 0


def cmd_agreement() -> int:
    rows = list(csv.DictReader(REVIEW.open()))
    done = [r for r in rows if r["agree (y/n)"].strip().lower() in {"y", "n"}]
    if not done:
        print("no rows filled in yet")
        return 1
    agree = sum(r["agree (y/n)"].strip().lower() == "y" for r in done)
    print(f"teacher labels agreed with by hand: {agree}/{len(done)} = {agree / len(done):.0%}")
    fixes = {
        r["id"]: r["fix (e.g. escalate=false)"] for r in done if r["agree (y/n)"].lower() == "n"
    }
    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    for c in cases:
        if c["id"] in {r["id"] for r in done}:
            c["label_source"] = "itai"
        for part in filter(None, (fixes.get(c["id"]) or "").split(";")):
            key, _, val = part.partition("=")
            key, val = key.strip(), val.strip()
            if key == "escalate":
                c["expect_escalate"] = {"true": True, "false": False}.get(val.lower())
            elif key == "articles":
                c["expect_articles"] = val.split()
            elif key == "help_center":
                if val.lower() == "true":
                    c["expect_tools"] = ["search_help_center"]
                else:
                    c.pop("expect_tools", None)
                    c.pop("expect_articles", None)
            elif key == "drop":
                c["drop"] = True
    cases = [c for c in cases if not c.get("drop")]
    CASES.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    print(f"applied {len(fixes)} fixes; {len(cases)} cases in {CASES.relative_to(ROOT)}")
    return 0


_ACCEPTABLE = """A customer-support agent answers the customer below. It may cite help-center
articles by id. List EVERY article whose content would be correct and relevant to cite in a good
answer to this customer, not only the single best one: an answer citing any of them is grounded.
Leave out articles that are off-topic or would mislead. Reply with a JSON list of ids only.

=== HELP-CENTER INDEX (id: title — first line) ===
{index}

=== CUSTOMER MESSAGE ===
{message}

=== THEIR ORDER (tool output on {as_of}) ===
{order}
"""


def kb_index_rich() -> str:
    lines = []
    for path in sorted(KB_DIR.glob("*.md")):
        meta, body = parse(path)
        first = " ".join(" ".join(body).split())[:140]
        lines.append(f"{meta['id']}: {meta['title']} — {first}")
    return "\n".join(lines)


def cmd_citations() -> int:
    """Widen expect_articles to every acceptable article (11 Dec: 117 of 186 sealed failures
    cited a reasonable article missing from the teacher's ~2-per-case list). An answer-key fix,
    applied to every case alike, before the set is run again."""
    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    ids = {path.stem for path in KB_DIR.glob("*.md")}
    index = kb_index_rich()
    changed = failed = 0
    for i, c in enumerate(cases, 1):
        if c.get("expect_articles") and not c.get("citations_widened"):
            order = order_on(c["order_id"], c["customer_id"], date.fromisoformat(c["as_of"]))
            prompt = _ACCEPTABLE.format(
                index=index,
                message=c["question"],
                as_of=c["as_of"],
                order=json.dumps(order, default=str, ensure_ascii=False)[:4000],
            )
            try:
                resp = llm_client().chat.completions.create(
                    model=get_settings().teacher_model,
                    temperature=0,
                    max_tokens=2048,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw = resp.choices[0].message.content or ""
                found = json.loads(raw[raw.find("[") : raw.rfind("]") + 1])
                wide = sorted({a for a in found if isinstance(a, str) and a in ids})
            except Exception as e:  # noqa: BLE001 - keep the old list for this case
                print(f"  {c['id']}: kept the old list ({e})", file=sys.stderr)
                failed += 1
                continue
            before = set(c["expect_articles"])
            c["expect_articles"] = sorted(before | set(wide))
            c["citations_widened"] = True
            changed += set(c["expect_articles"]) != before
        if i % 25 == 0 or i == len(cases):  # save as it goes: a crash loses nothing paid for
            CASES.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cases))
            print(f"  {i}/{len(cases)}", file=sys.stderr)
    with_list = [c for c in cases if c.get("expect_articles")]
    mean = sum(len(c["expect_articles"]) for c in with_list) / max(1, len(with_list))
    print(f"widened {changed} cases; {failed} kept their old list; mean {mean:.1f} articles")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["draft", "review", "agreement", "citations"])
    ap.add_argument("--n", type=int, default=300, help="cases (draft) or rows to check (review)")
    ap.add_argument("--seed", default="sealed-1")
    args = ap.parse_args()
    if args.step == "draft":
        return cmd_draft(args.n, args.seed)
    if args.step == "review":
        return cmd_review(50 if args.n == 300 else args.n, args.seed)
    if args.step == "citations":
        return cmd_citations()
    return cmd_agreement()


if __name__ == "__main__":
    raise SystemExit(main())
