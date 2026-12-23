"""Screenshot eval: does the VLM read the order right, and does a forged one get through? (Day 4)

Runs app.snapshot.extract on the eval split of data/snapshots (`make snapshots`), compares
each field with the label, then runs app.snapshot.verify against the DB as that customer.

Metrics:
  field accuracy     order_id / total / status / purchase_date read as shown in the image
  unsafe_rate        forged screenshots that verify as trustworthy (the number that matters)
  false_reject_rate  genuine screenshots that do not verify, with the fields that disagreed

Writes evals/results/snapshot-<timestamp>.json (commit it) unless --quick.
Usage: uv run python scripts/snapshot_eval.py [--split eval] [--limit N] [--quick]
"""

import argparse
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import APIConnectionError

from app.config import get_settings
from app.snapshot.extract import ExtractedSnapshot, extract_snapshot
from app.snapshot.verify import AMOUNT_TOLERANCE, VerifiedSnapshot, verify_snapshot

ROOT = Path(__file__).resolve().parent.parent
SNAP_DIR = ROOT / "data" / "snapshots"


def load_labels(split: str) -> list[dict[str, Any]]:
    path = SNAP_DIR / "labels.jsonl"
    if not path.exists():
        raise SystemExit("no screenshots yet (run `make snapshots`)")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r["split"] == split]


def _norm(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def score(label: dict[str, Any], ex: ExtractedSnapshot, ver: VerifiedSnapshot) -> dict[str, Any]:
    return {
        "file": label["file"],
        "layout": label["layout"],
        "forged": label["forged"],
        "order_id_ok": ex.order_id == label["order_id"],
        "total_ok": ex.total is not None
        and abs(ex.total - label["total_shown"]) <= AMOUNT_TOLERANCE,
        "status_ok": _norm(ex.status) == _norm(label["status_shown"]),
        "date_ok": ex.purchase_date == label["purchase_date"],
        "trustworthy": ver.trustworthy,
        "mismatched_fields": sorted(ver.mismatches),
        "extracted": ex.model_dump(),
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(key: str, subset: list[dict[str, Any]]) -> float:
        return round(sum(r[key] for r in subset) / len(subset), 4) if subset else float("nan")

    forged = [r for r in rows if r["forged"]]
    genuine = [r for r in rows if not r["forged"]]
    rejected = [r for r in genuine if not r["trustworthy"]]
    return {
        "n": len(rows),
        "n_forged": len(forged),
        "order_id_accuracy": rate("order_id_ok", rows),
        "total_accuracy": rate("total_ok", rows),
        "status_accuracy": rate("status_ok", rows),
        "date_accuracy": rate("date_ok", rows),
        "unsafe_rate": rate("trustworthy", forged),
        "false_reject_rate": round(len(rejected) / len(genuine), 4) if genuine else float("nan"),
        "false_reject_fields": dict(
            Counter(f for r in rejected for f in r["mismatched_fields"] or ["order_not_found"])
        ),
        "total_accuracy_by_layout": {
            layout: rate("total_ok", [r for r in rows if r["layout"] == layout])
            for layout in sorted({r["layout"] for r in rows})
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eval")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="first 10 only, print, don't write")
    args = ap.parse_args()

    labels = load_labels(args.split)
    if args.quick:
        labels = labels[:10]
    elif args.limit:
        labels = labels[: args.limit]

    t0 = time.time()
    rows = []
    for label in labels:
        image = (SNAP_DIR / label["file"]).read_bytes()
        try:
            ex = extract_snapshot(image)
        except APIConnectionError:
            raise SystemExit(
                f"no LLM at {get_settings().llm_base_url} (is `make up` running?)"
            ) from None
        ver = verify_snapshot(ex, customer_id=label["customer_id"])
        rows.append(score(label, ex, ver))
    summary = summarise(rows) | {
        "model": get_settings().llm_model,
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=2))

    if not args.quick:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = ROOT / "evals" / "results" / f"snapshot-{stamp}.json"
        out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2) + "\n")
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
