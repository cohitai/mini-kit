"""Pick the best seed of an experiment family on the real-review VALIDATION set (never sealed).

    python scripts/pick_seed.py v7-seed        -> prints e.g. v7-seed2

Reads evals/results/realval-*.json tagged <prefix>N (make experiment sets the tag) and prints
the tag with the highest resolution rate (ties: fewer hand-off-guard catches, then the smaller
seed). The table of all seeds goes to stderr, for the record.

v8 (21 Dec): a seed that hands off too rarely cannot win. v7 picked the best resolver and caught
2 of 15 needed hand-offs on the sealed set; resolution barely shows it (5% of cases). So seeds
whose hand-off recall on realval is below MIN_RECALL lose to any seed above it; among those that
pass (or if none does), resolution decides as before.
"""

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "evals" / "results"
MIN_RECALL = 0.5


def recall(s: dict) -> float | None:
    r = s.get("escalation_recall")
    return None if r is None or r != r else round(r, 3)  # NaN: no hand-off case in the set


def main() -> int:
    prefix = sys.argv[1] if len(sys.argv) > 1 else "v7-seed"
    best: dict[str, dict] = {}
    for f in sorted(RESULTS.glob("realval-*.json")):
        s = json.loads(f.read_text())["summary"]
        tag = s.get("tag") or ""
        if tag.startswith(prefix):
            best[tag] = s  # newest file per tag wins (sorted by time)
    if not best:
        print(f"no realval results tagged {prefix}*", file=sys.stderr)
        return 1
    for tag, s in sorted(best.items()):
        ci = s.get("resolution_ci95")
        line = (
            f"  {tag:<14} realval {s['resolution_rate']:.3f} {ci}  n={s.get('n')}"
            f"  hand-off recall {recall(s)}"
        )
        print(line, file=sys.stderr)

    def rank(tag: str) -> tuple[bool, float, int, int]:
        seed = int(tag[len(prefix) :]) if tag[len(prefix) :].isdigit() else 0
        r = recall(best[tag])
        ok = r is None or r >= MIN_RECALL  # no hand-off cases measured: cannot judge, not penalised
        s = best[tag]
        return ok, s["resolution_rate"], -s.get("handoff_guard_count", 0), -seed

    winner = max(best, key=rank)
    print(winner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
