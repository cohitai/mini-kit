"""Markdown table of every segmenter's real-photo eval (latest run per model), plus the mean
and spread over seeds for each training mix (models named <mix> and <mix>-s<seed>).

  python3 scripts/segmenter_table.py
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "evals" / "results"
KEYS = [
    "image_auroc", "recall", "false_alarm_rate", "precision", "pixel_iou", "hit_rate",
    "recall@1%fa", "recall@5%fa",
]  # fmt: skip


def recall_at(cases: list[dict], fa: float) -> float:
    """Recall when the threshold is set so that `fa` of the intact test photos are flagged."""
    intact = sorted((c["score"] for c in cases if not c["anomalous"]), reverse=True)
    k = int(fa * len(intact))
    t = intact[k] if k < len(intact) else -1.0
    damaged = [c["score"] > t for c in cases if c["anomalous"]]
    return sum(damaged) / max(1, len(damaged))


def latest() -> dict[str, dict]:
    out: dict[str, dict] = {}
    # sorted: stamps ascend, so the latest run of each model wins. Dinomaly is the baseline row.
    files = sorted(RESULTS.glob("damage-segmenter-*.json")) + sorted(
        RESULTS.glob("damage-dinomaly-*.json")
    )
    for f in files:
        model = re.sub(r"-\d{8}T\d{6}Z$", "", f.stem).removeprefix("damage-segmenter-")
        model = "dinomaly (baseline)" if model.startswith("damage-dinomaly") else model
        data = json.loads(f.read_text())
        s = data["summary"]
        s["recall@1%fa"] = recall_at(data["cases"], 0.01)
        s["recall@5%fa"] = recall_at(data["cases"], 0.05)
        out[model] = s
    return out


def main() -> None:
    runs = latest()
    print("| model | " + " | ".join(KEYS) + " |")
    print("|---" * (len(KEYS) + 1) + "|")
    for m, s in sorted(runs.items()):
        print(f"| {m} | " + " | ".join(f"{s[k]:.3f}" for k in KEYS) + " |")
    groups: dict[str, list[dict]] = {}
    for m, s in runs.items():
        groups.setdefault(re.sub(r"-s\d+$", "", m), []).append(s)
    print("\nmean ± sd over seeds:")
    for g, ss in sorted(groups.items()):
        if len(ss) < 2:
            continue
        cells = []
        for k in KEYS:
            v = [s[k] for s in ss]
            cells.append(f"{k} {statistics.mean(v):.3f}±{statistics.stdev(v):.3f}")
        print(f"- {g} (n={len(ss)}): " + ", ".join(cells))


if __name__ == "__main__":
    main()
