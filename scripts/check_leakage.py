"""Is a validation or sealed score genuine? Checks for leaks between training data and eval sets.

Usage:  python3 scripts/check_leakage.py [--details]   (on Ehrlich: needs data/train/*.jsonl)

Checks, each printed as OK or a count of problems:
  1. No training conversation comes from a held-out (realval) question.
  2. Realval and training questions share no review, order or customer.
  3. No realval question is a near-copy of a training question (>= 50% shared 4-grams).
  4. No training question or conversation touches a sealed order or customer, or repeats a
     sealed message (ids only: the sealed answers are not read).
  5. Topic mix of realval vs training, so a skew is visible.
Reads ids and question text only; never a sealed label or expected answer.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import realval  # noqa: E402

QUESTIONS = ROOT / "data/train/real_questions.jsonl"
SFT = ROOT / "data/train/agent_sft.jsonl"
SEALED = ROOT / "evals/sealed/real_reviews.jsonl"
HEX32 = re.compile(r"\b[0-9a-f]{32}\b")


def rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def grams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def overlap(a: set, b: set) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def report(name: str, bad: list) -> int:
    print(
        f"{'OK  ' if not bad else 'FAIL'} {name}" + (f": {len(bad)}, e.g. {bad[:3]}" if bad else "")
    )
    return len(bad)


def main() -> int:
    qs = rows(QUESTIONS)
    val = [q for q in qs if realval.is_val(q["review_id"])]
    train = [q for q in qs if not realval.is_val(q["review_id"])]
    val_ids = {q["id"] for q in val}
    print(f"real questions: {len(qs)} = {len(train)} train + {len(val)} realval")
    fails = 0

    # 1. training conversations from held-out questions (ids are the question id, maybe + a suffix)
    sft = rows(SFT)
    real_ex = [e for e in sft if str(e.get("kind", "")).startswith("train_real_")]
    leaked = [
        e["id"]
        for e in real_ex
        if any(e["id"] == v or e["id"].startswith(v + "-") for v in val_ids)
    ]
    print(f"training conversations: {len(sft)} ({len(real_ex)} from real questions)")
    fails += report("1. no training conversation from a realval question", leaked)

    # 2. shared review / order / customer between train and realval
    for key in ("review_id", "order_id", "customer_id"):
        t = {q[key] for q in train}
        fails += report(
            f"2. realval shares no {key} with training", [q["id"] for q in val if q[key] in t]
        )

    # 3. near-copies
    tg = [(q["id"], grams(q["question"])) for q in train]
    near = []
    for q in val:
        g = grams(q["question"])
        best = max(((overlap(g, h), i) for i, h in tg), default=(0.0, ""))
        if best[0] >= 0.5:
            near.append(f"{q['id']}~{best[1]} ({best[0]:.0%})")
    fails += report("3. no realval question is a near-copy of a training question", near)

    # 4. sealed: ids and messages only
    sealed = rows(SEALED)
    s_orders = {c["order_id"] for c in sealed}
    s_customers = {c["customer_id"] for c in sealed}
    fails += report(
        "4a. no training question uses a sealed order",
        [q["id"] for q in train if q["order_id"] in s_orders],
    )
    fails += report(
        "4b. no training question comes from a sealed customer",
        [q["id"] for q in train if q["customer_id"] in s_customers],
    )
    in_sft = Counter()
    for e in sft:
        text = json.dumps(e["messages"])
        for h in set(HEX32.findall(text)):
            if h in s_orders or h in s_customers:
                in_sft[e["id"]] += 1
    fails += report(
        "4c. no training conversation mentions a sealed order or customer id", list(in_sft)
    )
    sg = [grams(c["question"]) for c in sealed]
    copies, details = [], []
    for q in qs:
        g = grams(q["question"])
        for h in sg:
            # A near-copy shares >= 3 word 4-grams and half of the question's own 4-grams. Plain
            # overlap flagged short generic sealed lines ("não recebi o produto": 1-3 4-grams)
            # found inside longer messages: common phrasing, not a copy (checked 20 Dec).
            if len(g & h) >= 3 and len(g & h) / len(g) >= 0.5:
                copies.append(q["id"])
                shared = " | ".join(" ".join(x) for x in list(g & h)[:2])
                where = "realval" if q["id"] in val_ids else "train"
                details.append(
                    f"   {q['id']} ({where}): {len(g & h)} shared of {len(g)} (its own) / "
                    f"{len(h)} (sealed) 4-grams: '{shared}'"
                )
                break
    fails += report("4d. no real training/realval question near-copies a sealed message", copies)
    if "--details" in sys.argv:
        print("\n".join(details))

    # 5. topic mix
    vt = Counter(q["kind"].removeprefix("train_real_") for q in val)
    tt = Counter(q["kind"].removeprefix("train_real_") for q in train)
    print("\n5. topic mix (realval share vs training share):")
    for k in sorted(set(vt) | set(tt)):
        print(f"   {k:14} {vt[k] / len(val):5.1%} vs {tt[k] / len(train):5.1%}")
    print(
        "\n"
        + (
            "all checks passed"
            if not fails
            else f"{fails} problems: look before trusting the scores"
        )
    )
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
