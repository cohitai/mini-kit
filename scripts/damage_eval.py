"""Damage eval on REAL photos (Day 6-7): the VisA test split, never used for training.

Image level: does the detector flag damaged images and leave intact ones alone? ROC AUC of the
image score (highest box score), plus precision / recall / false-alarm rate at the threshold.
Pixel level, damaged images only: IoU and Dice of the predicted damage mask against the
hand-drawn one, and the hit rate (prediction overlaps the true damage at all).
Writes evals/results/damage-<timestamp>.json and a few overlay images next to it.

  uv run --extra cv python scripts/damage_eval.py [--normals 300] [--threshold 0.3]
  uv run --extra cv python scripts/damage_eval.py --method patchcore [--fit 150]

--method patchcore fits one PatchCore memory bank per object on intact "clean" images (no
damage labels) and sets its threshold at the 95th percentile of image scores on other intact
"clean" images, so about 5% false alarms are expected by design; the test labels never touch it.
"""

import argparse
import json
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from app.snapshot import damage

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "damage" / "visa_manifest.jsonl"
# PatchCore memory banks + thresholds per object, reused by scripts/synth_qc.py.
BANKS = ROOT / "models" / "patchcore"


def auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def overlay(img: Image.Image, pred: np.ndarray, true: np.ndarray | None, path: Path) -> None:
    a = np.asarray(img.convert("RGB")).astype(float)
    if true is not None:
        a[true] = 0.5 * a[true] + 0.5 * np.array([60, 200, 90])  # green: true damage
    a[pred] = 0.5 * a[pred] + 0.5 * np.array([230, 60, 60])  # red: predicted
    Image.fromarray(a.astype(np.uint8)).resize((512, int(512 * a.shape[0] / a.shape[1]))).save(path)


def zeroshot_predictor(args):
    def predict(img, _obj):
        d = damage.detect(img, box_threshold=args.threshold)
        return d.report.score, d.report.damaged, d.mask

    return predict


def patchcore_bank(rows, obj: str, fit: int = 150, calib: int = 40):
    """PatchCore for one object from "clean" images (cached in models/patchcore/)."""
    from app.snapshot.patchcore import PatchCore

    cache = BANKS / f"{obj}-fit{fit}.pt"
    if cache.exists():
        return PatchCore.load(cache)
    clean = [r for r in rows if r["object"] == obj and r["split"] == "clean"]
    random.Random(1).shuffle(clean)
    t0 = time.time()
    pc = PatchCore.fit([Image.open(ROOT / r["image"]) for r in clean[:fit]])
    scores = [pc.score(Image.open(ROOT / r["image"]))[0] for r in clean[fit : fit + calib]]
    pc.threshold = float(np.percentile(scores, 95))
    BANKS.mkdir(parents=True, exist_ok=True)
    pc.save(cache)
    print(
        f"{obj}: bank {len(pc.bank)} patches, threshold {pc.threshold:.3f}, "
        f"{time.time() - t0:.0f} s",
        file=sys.stderr,
    )
    return pc


def patchcore_predictor(rows, objects, args):
    """One memory bank per object from "clean" images; threshold from other "clean" images."""
    models = {obj: patchcore_bank(rows, obj, args.fit, args.calib) for obj in sorted(objects)}

    def predict(img, obj):
        pc = models[obj]
        score, amap = pc.score(img)
        return score, score > pc.threshold, amap > pc.threshold

    return predict


def segmenter_predictor(args):
    """SegFormer trained on synthetic damage only (scripts/train_segmenter.py)."""
    from app.snapshot.segmenter import Segmenter

    seg = Segmenter.load(ROOT / args.model)

    def predict(img, _obj):
        score, prob = seg.predict(img)
        return score, score > seg.threshold, prob > seg.pixel_threshold

    return predict


def dinomaly_predictor(args):
    """Dinomaly (CVPR 2025) trained on our intact split (scripts/dinomaly_baseline.py)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from dinomaly_baseline import Dinomaly

    model = Dinomaly()

    def predict(img, _obj):
        score, amap = model.predict(img)
        return score, score > model.threshold, amap > model.pixel_threshold

    return predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--normals", type=int, default=300, help="intact test images to include")
    ap.add_argument("--threshold", type=float, default=0.3, help="Grounding DINO box threshold")
    ap.add_argument("--limit", type=int, default=0, help="damaged images, for a quick check")
    ap.add_argument(
        "--method", choices=["zeroshot", "patchcore", "segmenter", "dinomaly"], default="zeroshot"
    )
    ap.add_argument("--model", default="models/segmenter-copypaste", help="segmenter: model dir")
    ap.add_argument("--fit", type=int, default=150, help="patchcore: intact images per object")
    ap.add_argument("--calib", type=int, default=40, help="patchcore: intact images for threshold")
    args = ap.parse_args()

    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    test = [r for r in rows if r["split"] == "test"]
    damaged = [r for r in test if r["anomalous"]]
    intact = [r for r in test if not r["anomalous"]]
    random.Random(0).shuffle(intact)
    damaged = damaged[: args.limit] if args.limit else damaged
    intact = intact[: args.normals if not args.limit else max(5, args.limit // 2)]
    cases = damaged + intact

    if args.method == "patchcore":
        predict = patchcore_predictor(rows, {r["object"] for r in cases}, args)
    elif args.method == "segmenter":
        predict = segmenter_predictor(args)
    elif args.method == "dinomaly":
        predict = dinomaly_predictor(args)
    else:
        predict = zeroshot_predictor(args)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tag = args.method if args.method != "segmenter" else Path(args.model).name
    out_dir = ROOT / "evals" / "results" / f"damage-{tag}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    per, t0 = [], time.time()
    for i, r in enumerate(cases, 1):
        img = Image.open(ROOT / r["image"])
        score, flagged, mask = predict(img, r["object"])
        row = {
            "object": r["object"],
            "anomalous": r["anomalous"],
            "score": score,
            "flagged": bool(flagged),
        }
        true = None
        if r["anomalous"] and r["mask"]:
            true = np.asarray(Image.open(ROOT / r["mask"]).convert("L")) > 0
            if true.shape != mask.shape:
                true = np.asarray(Image.fromarray(true).resize(mask.shape[::-1])) > 0
            inter, union = (mask & true).sum(), (mask | true).sum()
            row |= {
                "iou": float(inter / union) if union else 0.0,
                "dice": float(2 * inter / (mask.sum() + true.sum() or 1)),
                "hit": bool(inter > 0),
            }
        per.append(row)
        if i <= 12 or (i % 50 == 0 and r["anomalous"]):
            overlay(img, mask, true, out_dir / f"{i:03d}-{r['object']}.jpg")
        if i % 25 == 0 or i == len(cases):
            print(f"[{i}/{len(cases)}] {(time.time() - t0) / 60:.1f} min", file=sys.stderr)

    lab = [int(p["anomalous"]) for p in per]
    flag = [int(p["flagged"]) for p in per]
    tp = sum(f and y for f, y in zip(flag, lab, strict=True))
    fp = sum(f and not y for f, y in zip(flag, lab, strict=True))
    dmg = [p for p in per if "iou" in p]

    def mean(key: str, rows: list[dict]) -> float | None:
        vals = [float(p[key]) for p in rows if key in p]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {
        "model": {
            "zeroshot": f"zero-shot {damage.DETECTOR} + {damage.SEGMENTER}",
            "patchcore": f"PatchCore (WideResNet-50, {args.fit} intact images per object)",
            "segmenter": f"SegFormer trained on synthetic damage ({args.model})",
            "dinomaly": "Dinomaly (CVPR 2025, ViT-B DINOv2-reg, one model, intact photos only)",
        }[args.method],
        "method": args.method,
        "box_threshold": args.threshold if args.method == "zeroshot" else None,
        "n_damaged": sum(lab),
        "n_intact": len(lab) - sum(lab),
        "image_auroc": auroc([p["score"] for p in per], lab),
        "recall": round(tp / max(1, sum(lab)), 4),
        "false_alarm_rate": round(fp / max(1, len(lab) - sum(lab)), 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "pixel_iou": mean("iou", dmg),
        "pixel_dice": mean("dice", dmg),
        "hit_rate": mean("hit", dmg),
        "by_object": {
            o: {
                "recall": mean("flagged", [p for p in per if p["object"] == o and p["anomalous"]]),
                "false_alarms": mean(
                    "flagged", [p for p in per if p["object"] == o and not p["anomalous"]]
                ),
                "iou": mean("iou", [p for p in dmg if p["object"] == o]),
            }
            for o in sorted({p["object"] for p in per})
        },
        "seconds": round(time.time() - t0, 1),
    }
    path = out_dir.with_suffix(".json")
    path.write_text(json.dumps({"summary": summary, "cases": per}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {path.relative_to(ROOT)} and overlays in {out_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
