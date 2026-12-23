"""Train and evaluate the confidence model (Day 5): logistic regression + isotonic calibration.

Trains on data/confidence/train.jsonl, tests on data/confidence/eval.jsonl (answers the agent
gave itself; hand-offs are already a decision and are left out). Reports ROC AUC, Brier score,
ECE before and after calibration, a reliability diagram, and the selective-answering curve:
hand over the least confident X% of answers -> accuracy of the rest. Picks the threshold that
reaches TARGET accuracy on the training answers and reports what it does on the eval answers.

  uv run --extra conf python scripts/train_confidence.py [--target 0.97]
Writes models/confidence.json (read by app/agent/confidence.py) and
evals/results/confidence-<timestamp>.{json,png}.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "confidence"
TEACHER = ROOT / "data" / "train" / "agent_sft.jsonl"


def teacher_passed() -> set[str]:
    """Training questions (and scenario turns) the cloud teacher passed. The ones it failed are
    often ambiguous or carry a debatable expected article: noisy labels for this model."""
    if not TEACHER.exists():
        return set()
    return {json.loads(line)["id"] for line in TEACHER.read_text().splitlines() if line.strip()}


def load(
    name: str, only: set[str] | None = None
) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    rows = [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text().splitlines() if line]
    rows = [r for r in rows if not r["escalated"] and (only is None or r["id"] in only)]
    names = sorted(rows[0]["features"])
    x = np.array([[r["features"][k] for k in names] for r in rows], dtype=float)
    y = np.array([r["label"] for r in rows], dtype=int)
    return names, x, y, [r["kind"] or "" for r in rows]


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: |accuracy - confidence| per bin, weighted by bin size."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(
        sum(
            abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
            for b in range(bins)
            if (idx == b).any()
        )
    )


def selective(p: np.ndarray, y: np.ndarray) -> list[dict[str, float]]:
    """Hand over the least confident share of answers; accuracy of the answers kept."""
    order = np.argsort(p)
    out = []
    for share in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        keep = order[int(round(share * len(p))) :]
        out.append(
            {
                "handed_over": share,
                "accuracy_of_rest": round(float(y[keep].mean()), 4),
                "errors_left": int((y[keep] == 0).sum()),
            }
        )
    return out


def main() -> None:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import cross_val_predict

    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.97, help="accuracy of the answers kept")
    ap.add_argument("--all-train", action="store_true", help="also questions the teacher failed")
    args = ap.parse_args()

    names, xtr, ytr, _ = load("train", None if args.all_train else teacher_passed() or None)
    names_ev, xev, yev, kinds_ev = load("eval")
    assert names == names_ev, "train and eval rows have different features"
    keep = xtr.std(axis=0) > 0  # constant features carry nothing
    names = [n for n, k in zip(names, keep, strict=True) if k]
    xtr, xev = xtr[:, keep], xev[:, keep]
    mu, sd = xtr.mean(axis=0), xtr.std(axis=0)
    ztr, zev = (xtr - mu) / sd, (xev - mu) / sd

    lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)
    # Out-of-fold scores on train fit the calibration curve, so it is not fitted on seen answers.
    oof = cross_val_predict(lr, ztr, ytr, cv=5, method="predict_proba")[:, 1]
    lr.fit(ztr, ytr)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, ytr)
    raw_ev = lr.predict_proba(zev)[:, 1]
    cal_ev, cal_tr = iso.predict(raw_ev), iso.predict(oof)

    # Threshold: lowest confidence that lifts the kept training answers to the target accuracy.
    threshold = 0.0
    for t in np.unique(cal_tr):
        kept = cal_tr >= t
        if kept.any() and ytr[kept].mean() >= args.target:
            threshold = float(t)
            break
    kept_ev = cal_ev >= threshold

    summary = {
        "n_train": len(ytr),
        "n_eval": len(yev),
        "error_rate_train": round(1 - ytr.mean(), 4),
        "error_rate_eval": round(1 - yev.mean(), 4),
        "roc_auc_eval": round(float(roc_auc_score(yev, raw_ev)), 4) if len(set(yev)) > 1 else None,
        "brier_eval_raw": round(float(brier_score_loss(yev, raw_ev)), 4),
        "brier_eval_calibrated": round(float(brier_score_loss(yev, cal_ev)), 4),
        "ece_eval_raw": round(ece(raw_ev, yev), 4),
        "ece_eval_calibrated": round(ece(cal_ev, yev), 4),
        "target_accuracy": args.target,
        "threshold": round(threshold, 4),
        "at_threshold_eval": {
            "handed_over": round(float(1 - kept_ev.mean()), 4),
            "accuracy_of_rest": round(float(yev[kept_ev].mean()), 4) if kept_ev.any() else None,
            "accuracy_without_gate": round(float(yev.mean()), 4),
        },
        "selective_eval": selective(cal_ev, yev),
        "weights": dict(
            sorted(zip(names, map(float, lr.coef_[0]), strict=True), key=lambda kv: -abs(kv[1]))
        ),
        "errors_by_kind_eval": {
            k: int(((yev == 0) & (np.array(kinds_ev) == k)).sum()) for k in sorted(set(kinds_ev))
        },
    }

    model = {
        "features": names,
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "coef": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]),
        "calibration": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
        "threshold": threshold,
        "trained": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "confidence.json").write_text(json.dumps(model, indent=2) + "\n")

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "evals" / "results" / f"confidence-{stamp}"
    out.with_suffix(".json").write_text(json.dumps({"summary": summary}, indent=2) + "\n")
    plot(raw_ev, cal_ev, yev, summary, out.with_suffix(".png"))
    print(json.dumps(summary, indent=2))
    print(f"wrote models/confidence.json, {out.relative_to(ROOT)}.json/.png")


def plot(raw: np.ndarray, cal: np.ndarray, y: np.ndarray, s: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    edges = np.linspace(0, 1, 11)
    for p, label, style in (
        (raw, f"raw (ECE {s['ece_eval_raw']:.3f})", "o--"),
        (cal, f"calibrated (ECE {s['ece_eval_calibrated']:.3f})", "s-"),
    ):
        idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        pts = [(p[idx == k].mean(), y[idx == k].mean()) for k in range(10) if (idx == k).sum() >= 3]
        if pts:
            a.plot(*zip(*pts, strict=True), style, label=label)
    a.plot([0, 1], [0, 1], color="grey", lw=0.8)
    a.set(
        xlabel="predicted confidence",
        ylabel="share of answers that passed",
        title=f"Reliability, eval answers (n={len(y)})",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    a.legend(loc="lower right", fontsize=8)
    sel = s["selective_eval"]
    b.plot([r["handed_over"] * 100 for r in sel], [r["accuracy_of_rest"] for r in sel], "o-")
    b.set(
        xlabel="% of answers handed over (least confident first)",
        ylabel="accuracy of the answers kept",
        title="Selective answering",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
