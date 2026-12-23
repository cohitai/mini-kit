"""Why cases fail, by check and topic: for the validation set (realval) and the dev set only.

Usage:  python3 scripts/failure_report.py evals/results/realval-<ts>.json [--examples 3]

Prints, per topic, how many cases fail each check (wrong tools, missing citation, wrong
hand-off decision, ungrounded), which tools were missing, and a few example questions with the
agent's tools and first answer line, so a fix can be aimed at the largest loss. A case can fail
several checks, so the counts overlap.

Refuses sealed result files: the sealed set is read as aggregates only (AGENTS.md), never case by
case, so it cannot be tuned on.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

CHECKS = ("tool_ok", "cite_ok", "escalate_ok", "grounded")
ROOT = Path(__file__).resolve().parent.parent


def questions() -> dict[str, str]:
    """Case id -> customer message: result files keep the answer, not the question."""
    srcs = [
        ROOT / "data/train/real_questions.jsonl",
        *sorted((ROOT / "evals/cases").glob("*.jsonl")),
    ]
    out: dict[str, str] = {}
    for src in (p for p in srcs if p.exists()):
        for line in src.read_text().splitlines():
            if line.strip():
                c = json.loads(line)
                q = c.get("question") or next(iter(c.get("turns") or []), {}).get("question", "")
                out[c.get("id", "")] = q or ""
    return out


def turns(case: dict) -> list[dict]:
    return case.get("turns") or [case]


def failed_checks(case: dict) -> list[str]:
    return [k for k in CHECKS if any(t.get(k) is False for t in turns(case))]


def report(cases: list[dict], examples: int, qs: dict[str, str]) -> str:
    out: list[str] = []
    n = len(cases)
    fails = [c for c in cases if not c.get("resolved")]
    out.append(f"{n} cases, {n - len(fails)} resolved ({(n - len(fails)) / n:.1%})")
    total = Counter(k for c in fails for k in failed_checks(c))
    out.append("failing checks (overlap): " + ", ".join(f"{k} {v}" for k, v in total.most_common()))
    esc = Counter()
    for c in cases:
        for t in turns(c):
            if t.get("escalate_ok") is False:
                esc[
                    "handed off, should answer"
                    if t.get("escalated")
                    else "answered, should hand off"
                ] += 1
    if esc:
        out.append("hand-off errors: " + ", ".join(f"{k} {v}" for k, v in esc.items()))
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_kind[c.get("kind") or "?"].append(c)
    for kind, cs in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
        bad = [c for c in cs if not c.get("resolved")]
        checks = Counter(k for c in bad for k in failed_checks(c))
        out.append(
            f"\n## {kind}: {len(cs) - len(bad)}/{len(cs)} resolved; "
            + ", ".join(f"{k} {v}" for k, v in checks.most_common())
        )
        used = Counter(tuple(c.get("tools_used", [])) for c in bad if "tool_ok" in failed_checks(c))
        if used:
            out.append(
                "  tools used when tool_ok failed: "
                + "; ".join(f"{list(t) or 'none'} x{v}" for t, v in used.most_common(4))
            )
        for c in bad[:examples]:
            q = (c.get("question") or qs.get(c.get("id", ""), "")).replace("\n", " ")[:140]
            a = (c.get("answer") or "").strip().split("\n")[0][:140]
            out.append(
                f"  - {c.get('id')} [{', '.join(failed_checks(c))}] tools={c.get('tools_used')}"
                f" esc={c.get('escalated')}/{c.get('expect_escalate')}\n    Q: {q}\n    A: {a}"
            )
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("result", type=Path)
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()
    if args.result.name.startswith("sealed-"):
        print(
            "refused: sealed results are read as aggregates only (make eval-sealed)",
            file=sys.stderr,
        )
        return 2
    data = json.loads(args.result.read_text())
    print(report(data["cases"], args.examples, questions()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
