"""The README's headline chart: real customer complaints resolved, by version (sealed set, 295).

Reads every number from evals/results/sealed-*.json (never typed by hand) and writes
docs/real-customers.png: one bar per released version with its 95% interval, the share of the
15 cases that need a person handed over under each bar, and the teacher as a dashed reference
line (it also labelled the answer key, so it is a ceiling, not a rival).

    uv run --extra conf python scripts/plot_real_customers.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "results"
OUT = ROOT / "docs" / "real-customers.png"

# (label, sealed result file). v7/v8 ran through the experiment slot, so they're named by file.
VERSIONS = [
    ("Base 8B", "sealed-20261214T182821Z"),
    ("v4", "sealed-20261214T164952Z"),
    ("v5", "sealed-20261214T180309Z"),
    ("v6", "sealed-20261214T165324Z"),
    ("v7", "sealed-20261220T193424Z"),
    ("v8 (live)", "sealed-20261221T063827Z"),
]
TEACHER = "sealed-20261214T205032Z"
LIVE = "v8 (live)"

INK, INK2, GRID, BASE, BAR, HI, REF = (
    "#14181F", "#5A5F68", "#E6E4DD", "#B9BCC2", "#8A93A3", "#14181F", "#C0392B",
)  # fmt: skip


def load(stem: str) -> dict:
    d = json.loads((RESULTS / f"{stem}.json").read_text())
    return d.get("summary", d)


def main() -> None:
    rows = [(label, load(stem)) for label, stem in VERSIONS]
    teacher = load(TEACHER)["resolution_rate"]

    fig, ax = plt.subplots(figsize=(10.4, 5.4), dpi=160)
    fig.patch.set_facecolor("white")
    for i, (label, s) in enumerate(rows):
        v, (lo, hi) = s["resolution_rate"], s["resolution_ci95"]
        color = BASE if i == 0 else HI if label == LIVE else BAR
        ax.bar(i, v, width=0.62, color=color, edgecolor="white", linewidth=2)
        ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
        for y in (lo, hi):
            ax.plot([i - 0.07, i + 0.07], [y, y], color=INK, lw=1.2)
        ax.text(i, hi + 0.02, f"{v:.0%}", ha="center", va="bottom", color=INK,
                fontsize=13, fontweight="bold")  # fmt: skip
        caught = round(s["escalation_recall"] * 15)
        ax.text(i, -0.1, f"hands over {caught}/15", ha="center", va="top", color=INK2, fontsize=9)

    ax.axhline(teacher, color=REF, lw=1.4, ls=(0, (5, 4)))
    ax.text(-0.42, teacher + 0.015, f"Teacher, a large cloud model: {teacher:.0%} (it also wrote "
            "the answer key, so a ceiling)", color=INK2, fontsize=9)  # fmt: skip

    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=11.5, color=INK)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"], color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=0)

    fig.suptitle("Real customer complaints resolved, by version", x=0.07, ha="left",
                 fontsize=15, fontweight="bold", color=INK, y=0.97)  # fmt: skip
    sub = (
        "295 real 1–2 star review messages, sealed: never trained on, never studied. "
        "Same 8B model on one RTX 4090; 95% intervals."
    )
    fig.text(0.07, 0.885, sub, fontsize=10, color=INK2)
    fig.text(0.07, 0.015, "A case counts only if every check passes: right order, right policy "
             "cited, right answer-or-hand-off decision, no other customer's data. "
             "Source: evals/results.", fontsize=8.5, color=INK2)  # fmt: skip
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.17)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
