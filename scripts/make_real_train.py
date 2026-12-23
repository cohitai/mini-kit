"""v7 training questions from REAL customer messages: Olist review comments, never the sealed ones.

Why: v4-v6 learned from templates one author wrote; on real customers (the sealed set) they
resolve ~37% against 82-90% on the dev set. These questions are real phrasing, labelled by the
teacher exactly like the sealed set (scripts/make_sealed.py), so collect_trajectories.py can run
the teacher on them and keep only the runs that pass those labels.

Leakage guard (the sealed set must stay a clean test):
  - no sealed ORDER and no sealed CUSTOMER (a customer's other reviews read alike);
  - no order in the dev eval or the existing training data;
  - no message sharing >= 50% of its word 4-grams with any sealed message, no exact duplicates.
The counts of each exclusion are printed and stored next to the output.

Usage (Ehrlich, needs the Olist DB and the teacher; resumable, saves every 25):
  uv run --extra rag python scripts/make_real_train.py --n 500
  # top up weak topics only: label more, keep a new question only while its topic is short
  uv run --extra rag python scripts/make_real_train.py \\
      --target quality=70,refund_cancel=70,other=70 --budget 400
  uv run --extra rag python scripts/collect_trajectories.py \\
      --questions data/train/real_questions.jsonl --kinds 'train_real_*' --append
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_sealed as ms  # noqa: E402  (same labelling prompt, order replay and case format)
from run_eval import through_restarts  # noqa: E402  (a gateway restart mid-run waits, not ends)

from app.agent.prompts import system_prompt  # noqa: E402
from app.db import fetch_all  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "train" / "real_questions.jsonl"
STATS = OUT.with_suffix(".stats.json")
TRIED = OUT.with_suffix(".tried.json")  # every review sent to the teacher: never paid for twice

_CANDIDATES = """
SELECT r.review_id, r.order_id, r.review_score,
       coalesce(r.review_comment_title, '') AS title, r.review_comment_message AS message,
       r.review_creation_date::date AS written_on, c.customer_unique_id AS customer_id
FROM order_reviews r
JOIN orders o USING (order_id)
JOIN customers c ON c.customer_id = o.customer_id
WHERE r.review_score <= %(max_score)s AND length(r.review_comment_message) >= 25
  AND (%(pattern)s = '' OR (coalesce(r.review_comment_title, '') || ' ' || r.review_comment_message)
       ~* %(pattern)s)
ORDER BY md5(r.review_id || %(seed)s)
LIMIT %(n)s
"""


# v8: messages that likely need a person (legal threats, consumer agencies, fraud, double charges,
# asking for a human). The teacher still decides; this only aims the paid calls (Portuguese).
HANDOFF_PATTERN = (
    r"procon|advogad|justi[cç]a|process(ar|o)|reclame ?aqui|consumidor\.gov|golpe|fraude|"
    r"estelionat|pol[ií]cia|enganad|cobra(do|ram|n[cç]a) (duas|2|em dobro|indevid)|"
    r"estorno|chargeback|cart[aã]o|falar com|atendente|gerente|respons[aá]vel|"
    r"ningu[eé]m (me )?responde|humano|pessoa de verdade|danos? morais|indeniza"
)


def grams(text: str, k: int = 4) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def sealed() -> tuple[set[str], set[str], list[set[tuple[str, ...]]], set[str]]:
    """Orders, customers, 4-gram sets and normalised texts of the sealed cases."""
    orders, customers, gram_sets, texts = set(), set(), [], set()
    for line in ms.CASES.read_text().splitlines():
        if line.strip():
            c = json.loads(line)
            orders.add(c["order_id"])
            customers.add(c["customer_id"])
            gram_sets.append(grams(c["question"]))
            texts.add(" ".join(re.findall(r"\w+", c["question"].lower())))
    return orders, customers, gram_sets, texts


def overlap(g: set[tuple[str, ...]], gram_sets: list[set[tuple[str, ...]]]) -> float:
    if not g:
        return 0.0
    return max((len(g & s) / len(g) for s in gram_sets), default=0.0)


def retry_ids() -> set[str]:
    """Reviews whose teacher reply was unusable last time: worth one more call."""
    return set(json.loads(STATS.read_text()).get("unlabelled_ids", [])) if STATS.exists() else set()


def have(done: list[dict[str, Any]], topic: str) -> int:
    return sum(c["kind"] == f"train_real_{topic}" for c in done)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=500, help="labelled questions to keep (default 500)")
    ap.add_argument("--seed", default="v7-train", help="sampling seed (not the sealed set's)")
    ap.add_argument("--max-score", type=int, default=3, help="review stars, 1..max (default 3)")
    ap.add_argument("--dry-run", action="store_true", help="select and count, no teacher calls")
    ap.add_argument(
        "--target",
        default="",
        help="per-topic targets, e.g. quality=70,other=70: keep new questions only for these "
        "topics while they are below target (the teacher decides the topic, so it costs calls)",
    )
    ap.add_argument(
        "--budget", type=int, default=0, help="max teacher calls with --target/--handoff"
    )
    ap.add_argument(
        "--handoff",
        type=int,
        default=0,
        help="v8: label messages that look like they need a person; keep only those the teacher "
        "says to hand off, until this many are kept (with --budget)",
    )
    args = ap.parse_args()
    targets = {k: int(v) for k, v in (t.split("=") for t in args.target.split(",") if t)}
    bad = set(targets) - set(ms.TOPICS)
    if bad:
        raise SystemExit(f"unknown topics {sorted(bad)}; topics: {', '.join(ms.TOPICS)}")

    s_orders, s_customers, s_grams, s_texts = sealed()
    skip_orders = ms.excluded_orders() | s_orders
    done = (
        [json.loads(x) for x in OUT.read_text().splitlines() if x.strip()] if OUT.exists() else []
    )
    done_reviews = {c["review_id"] for c in done}
    why: Counter[str] = Counter()
    rows, seen_reviews, seen_texts = [], set(), set()
    pattern = HANDOFF_PATTERN if args.handoff else ""
    n_pool = 4000 if args.handoff else args.n * 6
    pool = fetch_all(
        _CANDIDATES,
        {"seed": args.seed, "n": n_pool, "max_score": args.max_score, "pattern": pattern},
    )
    for r in pool:
        text = (r["title"] + "\n" + r["message"]).strip()
        norm = " ".join(re.findall(r"\w+", text.lower()))
        if r["review_id"] in seen_reviews:
            why["same review twice (multi-order purchase)"] += 1
        elif r["customer_id"] in s_customers:
            why["sealed customer"] += 1
        elif r["order_id"] in skip_orders:
            why["sealed, dev-eval or training order"] += 1
        elif norm in s_texts or norm in seen_texts:
            why["duplicate message"] += 1
        elif overlap(grams(text), s_grams) >= 0.5:
            why[">=50% 4-gram overlap with a sealed message"] += 1
        else:
            rows.append(r)
            seen_texts.add(norm)
        seen_reviews.add(r["review_id"])
    print(f"pool {len(pool)}: {len(rows)} eligible; excluded {dict(why)}", file=sys.stderr)
    tried = set(json.loads(TRIED.read_text())) if TRIED.exists() else set()
    if not TRIED.exists() and STATS.exists():
        # Runs before the tried-list existed went through the eligible rows in order: the first
        # kept + not-support + unlabelled of them were all sent to the teacher once.
        st = json.loads(STATS.read_text())
        n_sent = st.get("kept", 0) + st.get("not_support_requests", 0) + st.get("unlabelled", 0)
        tried = {r["review_id"] for r in rows[:n_sent]}
    fresh = [r for r in rows if r["review_id"] not in done_reviews]
    # A review the teacher already labelled (kept or not) is never paid for again; one whose
    # reply was unusable is retried once more.
    fresh = [r for r in fresh if r["review_id"] not in tried or r["review_id"] in retry_ids()]
    if targets or args.handoff:
        todo = fresh[: args.budget or len(fresh)]
    else:
        todo = fresh[: max(0, args.n - len(done))]
    print(
        f"{len(done)} already labelled; {len(todo)} teacher label calls to make "
        f"(the trajectories afterwards: ~3-4 teacher calls per kept question)",
        file=sys.stderr,
    )
    if args.dry_run:
        return 0

    rules, index = system_prompt("en"), ms.kb_index()
    unusable = failed = off_target = 0
    handoffs_kept = 0
    unlabelled_ids: list[str] = []

    def save() -> None:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in done))
        STATS.write_text(
            json.dumps(
                {
                    "kept": len(done),
                    "excluded": dict(why),
                    "not_support_requests": unusable,
                    "unlabelled": failed,
                    "unlabelled_ids": unlabelled_ids,
                    "off_target": off_target,
                    "targets": targets,
                    "topics": Counter(c["kind"] for c in done),
                    "seed": args.seed,
                    "max_score": args.max_score,
                },
                indent=1,
            )
        )
        TRIED.write_text(json.dumps(sorted(tried)))

    for i, row in enumerate(todo, 1):
        if args.handoff and handoffs_kept >= args.handoff:
            print(f"hand-off target met: {handoffs_kept}", file=sys.stderr)
            break
        if targets and all(have(done, t) >= n for t, n in targets.items()):
            print("all topic targets met", file=sys.stderr)
            break
        lab = through_restarts(ms.label, row, rules, index)
        tried.add(row["review_id"])
        if lab is None or lab.get("topic") not in ms.TOPICS:
            failed += 1
            unlabelled_ids.append(row["review_id"])
        elif not lab.get("usable", True):
            unusable += 1
        elif args.handoff and lab.get("expect_escalate") is not True:
            off_target += 1  # v8 hand-off run: answerable messages are not what we pay for here
        elif targets and have(done, lab["topic"]) >= targets.get(lab["topic"], 0):
            off_target += 1  # a topic we already have enough of
        else:
            case = ms.to_case(row, lab)
            case["id"] = f"rt-{row['review_id'][:10]}"
            case["kind"] = f"train_real_{lab['topic']}"
            case["review_id"] = row["review_id"]
            done.append(case)
            handoffs_kept += bool(args.handoff)
        if i % 25 == 0:
            save()
            short = {t: have(done, t) for t in targets} if targets else ""
            if args.handoff:
                short = f"(hand-offs kept {handoffs_kept})"
            print(f"  {i}/{len(todo)} labelled, {len(done)} kept {short}", file=sys.stderr)
    save()
    print(
        f"wrote {len(done)} questions to {OUT.relative_to(ROOT)} "
        f"({unusable} not support requests, {failed} unlabelled, {off_target} off-target); "
        f"stats in {STATS.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
