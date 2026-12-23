"""Turn the segmenter's image score into a calibrated probability of damage (Damage lab, /chat).

The raw score spans ~12 decades (intact ~1e-12, clear damage ~1), so it means nothing to a reader.
Isotonic regression on log10(score) over the VisA TEST photos maps it to P(damaged). Calibration
is monotonic: it changes no detection decision and no AUC/recall number, only what is displayed.
Its quality is measured honestly by 2-fold cross-fitting (each photo's probability comes from the
fold it was not fitted on): Brier score and ECE in the result file. The final curve is fitted on
all test photos, with intact photos weighted so the classes count equally, i.e. it assumes half
the photos customers send are damaged.
Output: the model's meta.json["calibration"] + evals/results/damage-calibration-*.json
Usage: uv run --extra cv --extra conf python scripts/calibrate_damage.py [--model models/...]
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import get_settings
from app.snapshot.segmenter import Segmenter

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "damage" / "visa_manifest.jsonl"
FLOOR = 1e-12


def fit(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(x, y, sample_weight=w)


def ece(p: np.ndarray, y: np.ndarray, w: np.ndarray, bins: int = 10) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = w.sum()
    return float(
        sum(
            w[idx == b].sum()
            / total
            * abs(
                np.average(p[idx == b], weights=w[idx == b])
                - np.average(y[idx == b], weights=w[idx == b])
            )
            for b in range(bins)
            if (idx == b).any()
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=get_settings().damage_model)
    args = ap.parse_args()
    seg = Segmenter.load(ROOT / args.model)
    rows = [json.loads(x) for x in MANIFEST.read_text().splitlines()]
    test = [r for r in rows if r["split"] == "test"]
    scores, labels, folds = [], [], []
    for i, r in enumerate(test):
        s, _ = seg.predict(Image.open(ROOT / r["image"]))
        scores.append(s)
        labels.append(1.0 if r["anomalous"] else 0.0)
        folds.append(int(hashlib.md5(r["image"].encode()).hexdigest(), 16) % 2)
        if i % 100 == 0:
            print(f"{i}/{len(test)}", flush=True)
    x = np.log10(np.maximum(np.array(scores), FLOOR))
    y, folds = np.array(labels), np.array(folds)
    n_pos, n_neg = y.sum(), (1 - y).sum()
    w = np.where(y == 1, 1.0, n_pos / n_neg)  # balance the classes: a 50 % prior

    oof = np.zeros_like(x)
    for f in (0, 1):
        oof[folds == f] = fit(x[folds != f], y[folds != f], w[folds != f]).predict(x[folds == f])
    final = fit(x, y, w)
    knots_x = [float(v) for v in final.X_thresholds_]
    knots_y = [round(float(v), 4) for v in final.y_thresholds_]
    at_thr = float(final.predict([np.log10(max(seg.threshold, FLOOR))])[0])

    model_dir = ROOT / args.model
    meta = json.loads((model_dir / "meta.json").read_text())
    meta["calibration"] = {
        "on": "log10(image score)",
        "x": knots_x,
        "y": knots_y,
        "prior": 0.5,
        "data": f"VisA test, {int(n_pos)} damaged + {int(n_neg)} intact, classes balanced",
    }
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    res = {
        "model": args.model,
        "n_damaged": int(n_pos),
        "n_intact": int(n_neg),
        "brier_cv": round(float(np.average((oof - y) ** 2, weights=w)), 4),
        "ece_cv": round(ece(oof, y, w), 4),
        "probability_at_threshold": round(at_thr, 4),
        "knots": len(knots_x),
    }
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = ROOT / "evals" / "results" / f"damage-calibration-{model_dir.name}-{stamp}.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
