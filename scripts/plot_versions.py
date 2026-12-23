"""Model progress chart, like a model launch chart: resolution per agent version.

Reads every number from evals/results/*.json (never typed by hand) and writes
docs/model-progress.png. Two panels, because the dev set grew: the early set (230-247 cases,
30 Nov-4 Dec) and the current one (306 cases, local model only, with 95% intervals). A version
evaluated through the model picker (`make eval V=v6`) replaces its earlier number automatically.
A third panel shows the sealed set of real customer messages (make eval-sealed V=...), from the
widened answer key on (14 Dec): the dev set flatters, this one does not.

    uv run --extra conf python scripts/plot_versions.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "results"
OUT = ROOT / "docs" / "model-progress.png"

# Early dev set: one result file per bar (status 4 Dec).
EARLY = [
    ("Base 8B", "20261130T175639Z"),
    ("v1", "20261130T184204Z"),
    ("v2", "20261202T165921Z"),
    ("v3", "20261204T152246Z"),
    ("v4", "20261204T164438Z"),
    ("v4 + guard", "20261204T170229Z"),
]
EARLY_CLOUD = ["20261202T173856Z", "20261202T180011Z"]  # Gemini 3.8 Flash, same set
# Current dev set (306 cases, minifin-local = no cloud fallback), merged FP8 on vLLM 0.11.
CURRENT = [
    ("base", None),
    ("v4", "20261211T114506Z"),
    ("v5", "20261211T154134Z"),
    ("v6", None),
]

BLUE, GRAY, INK, INK2, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"


def load(stamp: str) -> dict:
    d = json.loads((RESULTS / f"{stamp}.json").read_text())
    return d.get("summary", d)


def picker_result(version: str) -> tuple[dict, str] | None:
    """The newest full dev run of a version through the model picker, if there is one."""
    for f in sorted(RESULTS.glob("2026*.json"), reverse=True):
        s = load(f.stem)
        if s.get("model") == f"minifin-{version}-local" and s.get("n") == 306:
            return s, f.stem
    return None


def sealed_result(version: str) -> dict | None:
    """The newest sealed run of a version through the model picker (widened answer key)."""
    for f in sorted(RESULTS.glob("sealed-2026*.json"), reverse=True):
        s = load(f.stem)
        if s.get("model") == f"minifin-{version}-local" and f.stem >= "sealed-20261214":
            return s
    return None


def sealed_result_model(model: str) -> dict | None:
    for f in sorted(RESULTS.glob("sealed-2026*.json"), reverse=True):
        s = load(f.stem)
        if s.get("model") == model and f.stem >= "sealed-20261214":
            return s
    return None


def bars(ax, labels, values, colors, cis=None, ns=None) -> None:
    x = range(len(labels))
    for i, v in enumerate(values):
        if v is None:  # not measured yet: an outline
            ax.bar(i, 1.0, width=0.62, fill=False, edgecolor=GRAY, linestyle=(0, (4, 3)), lw=1)
            ax.text(i, 0.5, "running", ha="center", va="center", color=INK2, fontsize=10)
            continue
        ax.bar(i, v, width=0.62, color=colors[i], edgecolor="white", linewidth=2)
        if cis and cis[i]:
            lo, hi = cis[i]
            ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
            ax.plot([i - 0.08, i + 0.08], [hi, hi], color=INK, lw=1.2)
            ax.plot([i - 0.08, i + 0.08], [lo, lo], color=INK, lw=1.2)
        # inside the bar's top (below the interval's whisker), so lines never cross a label
        y = (cis[i][0] if cis and cis[i] else v) - 0.025
        inside = y > 0.12  # a short bar has no room: the value goes above its whisker
        top = cis[i][1] if cis and cis[i] else v
        ax.text(
            i,
            y if inside else top + 0.02,
            f"{v:.1%}",
            ha="center",
            va="top" if inside else "bottom",
            color="white" if inside else INK,
            fontsize=11.5,
            fontweight="bold",
        )
        if ns and ns[i]:
            ax.text(i, 0.03, f"n={ns[i]}", ha="center", va="bottom", color="white", fontsize=8)
    ax.set_xticks(list(x), labels, fontsize=11, color=INK)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"], color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(length=0)


def main() -> None:
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(17, 5.6),
        gridspec_kw={"width_ratios": [6, 4.4, 4.4], "wspace": 0.12},
        dpi=150,
    )
    fig.patch.set_facecolor("white")

    early = [load(s) for _, s in EARLY]
    bars(
        a,
        [lab for lab, _ in EARLY],
        [s["resolution_rate"] for s in early],
        [GRAY] + [BLUE] * (len(EARLY) - 1),
        ns=[s.get("n") for s in early],
    )
    cloud = [load(s)["resolution_rate"] for s in EARLY_CLOUD]
    a.axhspan(min(cloud), max(cloud), color="#f47230", alpha=0.15, lw=0)
    a.axhline(max(cloud), color="#f47230", lw=1.5, ls="--")
    cloud_label = f"Gemini 3.8 Flash (cloud): {min(cloud):.1%}–{max(cloud):.1%}"
    a.text(-0.45, max(cloud) + 0.012, cloud_label, color=INK, fontsize=9.5)
    a.set_title("Early dev set (30 Nov – 4 Dec)", loc="left", fontsize=12, color=INK, pad=10)

    labels, values, cis, notes = [], [], [], []
    for version, stamp in CURRENT:
        found = picker_result(version)
        s = found[0] if found else (load(stamp) if stamp else None)
        labels.append(("Base" if version == "base" else version) + ("*" if found else ""))
        values.append(s["resolution_rate"] if s else None)
        cis.append(tuple(s["resolution_ci95"]) if s and s.get("resolution_ci95") else None)
        notes.append(bool(found))
    bars(b, labels, values, [GRAY if lab.startswith("Base") else BLUE for lab in labels], cis=cis)
    b.set_yticklabels([])
    b.set_title("Current dev set (306 cases, 95% CI)", loc="left", fontsize=12, color=INK, pad=10)

    sealed = [(v, sealed_result(v)) for v in ("base", "v4", "v5", "v6")]
    sealed = [(v, r) for v, r in sealed if r]
    if sealed:
        bars(
            c,
            [("Base" if v == "base" else v) + "*" for v, _ in sealed],
            [r["resolution_rate"] for _, r in sealed],
            [GRAY if v == "base" else "#00b894" for v, _ in sealed],
            cis=[tuple(r["resolution_ci95"]) for _, r in sealed],
        )
        c.set_yticklabels([])
        c.set_title("Real customers (sealed, 295)", loc="left", fontsize=12, color=INK, pad=10)
        cloud_sealed = sealed_result_model("minifin-fallback")
        if cloud_sealed:  # the teacher labelled this answer key, so its score is a ceiling
            r = cloud_sealed["resolution_rate"]
            c.axhline(r, color="#f47230", lw=1.5, ls="--")
            c.text(-0.45, r + 0.012, f"Gemini (labelled the key): {r:.1%}", color=INK, fontsize=9)
    else:
        c.axis("off")

    fig.suptitle(
        "Mini-kit agent: share of support cases resolved, by fine-tune version",
        x=0.06,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
        y=0.99,
    )
    foot = (
        "Local Qwen3-VL-8B + LoRA on one RTX 4090; every number from evals/results. A case "
        "counts only if every check passes. The three panels are different case sets: compare "
        "within a panel. Real customers: messages from 1-2 star reviews, never used to tune."
    )
    if any(notes):
        foot += (
            "\n* measured as served by the model picker (LoRA adapter, vLLM 0.34); "
            "others: merged FP8, vLLM 0.11."
        )
    fig.text(0.06, 0.005, foot, fontsize=8.5, color=INK2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.17)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
