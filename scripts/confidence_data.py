"""Labelled answers for the confidence model (Day 5): signals of each answer + did it pass.

Runs the agent (the served local model, with LLM_LOGPROBS=true) over the training questions
and/or the eval cases, scores every answer with the eval's own checks, and writes one row per
answer (scenario turns separately): {id, kind, source, label, escalated, features}.
Train on `train`, test on `eval`: the classifier never sees an eval case.

  LLM_LOGPROBS=true uv run --extra rag python scripts/confidence_data.py --source train
  LLM_LOGPROBS=true uv run --extra rag python scripts/confidence_data.py --source eval
Output: data/confidence/<source>.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from run_eval import load_cases, run_case

from app.config import get_settings

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "confidence"
TRAIN_QUESTIONS = ROOT / "data" / "train" / "questions.jsonl"


def rows_for(case: dict[str, Any], out: dict[str, Any], source: str) -> list[dict[str, Any]]:
    answers = out.get("turns", [out])
    return [
        {
            "id": case["id"] if len(answers) == 1 else f"{case['id']}-t{n}",
            "kind": case.get("kind"),
            "source": source,
            "label": bool(a.get("resolved")),
            "escalated": bool(a.get("escalated")),
            "features": a["features"],
        }
        for n, a in enumerate(answers)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["train", "eval"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not get_settings().llm_logprobs:
        print("warning: LLM_LOGPROBS is off; log-probability features stay 0", file=sys.stderr)

    if args.source == "eval":
        cases = load_cases()
    else:
        lines = TRAIN_QUESTIONS.read_text().splitlines()
        cases = [json.loads(line) for line in lines if line.strip()]
    cases = cases[: args.limit] if args.limit else cases

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.source}.jsonl"
    t0, n_rows = time.time(), 0
    with path.open("w") as f:
        for i, case in enumerate(cases, 1):
            for row in rows_for(case, run_case(case), args.source):
                f.write(json.dumps(row) + "\n")
                n_rows += 1
            if i % 25 == 0 or i == len(cases):
                mins = (time.time() - t0) / 60
                print(f"[{i}/{len(cases)}] {n_rows} answers, {mins:.1f} min", file=sys.stderr)
    print(f"{n_rows} answers -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
