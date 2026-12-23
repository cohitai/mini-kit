"""Train the damage segmenter on synthetic damage only (Day 7).

Training data: QC-kept synthetic images (data/damage/synth/<method>/manifest_qc.jsonl, exact
masks) plus intact VisA "clean" images as negatives (empty masks), so the model also learns
when there is nothing to find. Real damaged photos are never used: the real test split is for
scripts/damage_eval.py --method segmenter only.

Model: SegFormer (MiT-B2, ImageNet-pretrained), one output channel, BCE + Dice, 768x512.
Calibration: the image threshold is the 95th percentile of image scores on intact "clean"
images held out from training (by path hash), like PatchCore's.

  uv run --extra cv python scripts/train_segmenter.py --train copypaste [--epochs 15] [--limit 64]
  uv run --extra cv python scripts/train_segmenter.py --train copypaste,sd-lora --name mix

Writes models/segmenter-<name>/ (weights + meta.json) and evals/results/segmenter-<name>-*.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import tblog
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.snapshot.segmenter import SIZE, image_score, to_tensor  # noqa: E402

SYNTH = ROOT / "data" / "damage" / "synth"
VISA = ROOT / "data" / "damage" / "visa_manifest.jsonl"
BACKBONE = "nvidia/mit-b2"
MIN_THRESHOLD = 1e-6


def bucket(path: str) -> int:
    return int(hashlib.sha256(path.encode()).hexdigest()[:8], 16) % 100


def load_rows(
    methods: list[str], negatives: float, seed: int, caps: dict[str, int] | None = None
) -> tuple[list, list, list]:
    """(train, val, calib): synthetic positives + intact negatives; val = 10 % by path hash;
    calib = intact clean images never trained on (threshold)."""
    pos = []
    for m in methods:
        f = SYNTH / m / "manifest_qc.jsonl"
        if not f.exists():
            raise SystemExit(f"{f.relative_to(ROOT)} missing: make synth-qc SYNTH_METHOD={m}")
        kept = [
            {"image": r["image"], "mask": r["mask"], "object": r["object"], "method": m}
            for r in map(json.loads, f.read_text().splitlines())
            if r.get("keep")
        ]
        if caps and m in caps and len(kept) > caps[m]:  # equal-size controls
            kept = random.Random(seed).sample(kept, caps[m])
        pos += kept
    visa = [json.loads(line) for line in VISA.read_text().splitlines() if line.strip()]
    clean = [r for r in visa if r["split"] == "clean"]
    calib = [r for r in clean if bucket(r["image"]) < 5]
    pool = [r for r in clean if bucket(r["image"]) >= 5]
    rng = random.Random(seed)
    rng.shuffle(pool)
    neg = [
        {"image": r["image"], "mask": None, "object": r["object"], "method": "intact"}
        for r in pool[: int(len(pos) * negatives)]
    ]
    rows = pos + neg
    val = [r for r in rows if bucket(r["image"] + "v") < 10]
    train = [r for r in rows if bucket(r["image"] + "v") >= 10]
    return train, val, calib


class DamageSet:
    """Image + mask at SIZE, with light augmentation for training."""

    def __init__(self, rows: list[dict], augment: bool):
        self.rows, self.augment = rows, augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        import torch

        r = self.rows[i]
        img = Image.open(ROOT / r["image"]).convert("RGB")
        if r["mask"]:
            mask = Image.open(ROOT / r["mask"]).convert("L").resize(img.size, Image.NEAREST)
        else:
            mask = Image.new("L", img.size, 0)
        if self.augment:
            rng = random.Random()
            W, H = img.size
            s = rng.uniform(0.7, 1.0)  # random crop of 70-100 % per side, same aspect
            w, h = int(W * s), int(H * s)
            x, y = rng.randint(0, W - w), rng.randint(0, H - h)
            img, mask = img.crop((x, y, x + w, y + h)), mask.crop((x, y, x + w, y + h))
            if rng.random() < 0.5:
                img, mask = (m.transpose(Image.FLIP_LEFT_RIGHT) for m in (img, mask))
            if rng.random() < 0.5:
                img, mask = (m.transpose(Image.FLIP_TOP_BOTTOM) for m in (img, mask))
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.15))
        m = np.asarray(mask.resize(SIZE, Image.NEAREST)) > 127
        return to_tensor(img), torch.from_numpy(m[None].astype(np.float32))


def bce_dice(logits, target):
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = logits.sigmoid()
    inter = (p * target).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1)
    return bce + dice.mean()


def forward(model, x):
    import torch.nn.functional as F

    logits = model(pixel_values=x).logits  # 1/4 resolution
    return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def evaluate(model, loader, device) -> dict:
    """Synthetic val: pixel Dice on damaged images, mean image score on intact ones."""
    import torch

    model.eval()
    dices, intact_scores = [], []
    with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            prob = forward(model, x).float().sigmoid()
            pred = prob > 0.5
            for p, t, pr in zip(pred, y > 0.5, prob, strict=True):
                if t.any():
                    dices.append(float(2 * (p & t).sum() / (p.sum() + t.sum())))
                else:
                    intact_scores.append(float(image_score(pr[None])[0, 0]))
    model.train()
    return {
        "val_dice": round(float(np.mean(dices)), 4) if dices else None,
        "val_intact_score": round(float(np.mean(intact_scores)), 4) if intact_scores else None,
    }


def calibrate(out: Path, calib: list[dict], device: str, meta: dict) -> None:
    """Image threshold = 95th percentile of scores on intact images never trained on. Not
    rounded: on intact photos the scores sit around 1e-12, so 4 decimals would make it 0."""
    import torch
    from transformers import SegformerForSemanticSegmentation

    model = SegformerForSemanticSegmentation.from_pretrained(out).to(device).eval()
    scores = []
    with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        for r in calib:
            x = to_tensor(Image.open(ROOT / r["image"]))[None].to(device)
            prob = forward(model, x).float().sigmoid()
            scores.append(float(image_score(prob)[0, 0]))
    # Floor: intact photos score ~1e-12, so the 95th percentile lands in the noise floor, where a
    # textured background (macaroni1's dotted mat) tips intact photos over. Above 1e-6 the model
    # is no longer guessing (6 Dec: false alarms 8 % -> 1.3 %, macaroni1 48 % -> 0 %).
    q95 = float(np.quantile(scores, 0.95)) if scores else 0.5
    meta["threshold"] = max(q95, MIN_THRESHOLD)
    meta["threshold_rule"] = f"max(p95 of intact scores, {MIN_THRESHOLD:g})"
    meta["calib_scores"] = (
        {q: float(np.quantile(scores, v)) for q, v in [("p50", 0.5), ("p95", 0.95), ("max", 1.0)]}
        if scores
        else {}
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"threshold {meta['threshold']:.3g} from {len(scores)} intact images", flush=True)


def main() -> None:
    import torch
    from torch.utils.data import DataLoader
    from transformers import SegformerForSemanticSegmentation

    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="copypaste", help="synthetic methods, comma-separated")
    ap.add_argument("--name", default="", help="model name (default: the methods joined)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--negatives", type=float, default=0.3, help="intact images per positive")
    ap.add_argument("--limit", type=int, default=0, help="training rows (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--cap", default="", help="at most N kept images from a set, e.g. copypaste-b=900"
    )
    ap.add_argument(
        "--calibrate-only", action="store_true", help="re-set the threshold of a trained model"
    )
    args = ap.parse_args()
    methods = args.train.split(",")
    name = args.name or "+".join(methods)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    caps = {k: int(v) for k, v in (c.split("=") for c in args.cap.split(",") if c)}
    train, val, calib = load_rows(methods, args.negatives, args.seed, caps)
    if args.limit:
        train, val, calib = train[: args.limit], val[: max(8, args.limit // 4)], calib[:16]
    print(f"train {len(train)}  val {len(val)}  calib {len(calib)} (intact)", flush=True)

    out = ROOT / "models" / f"segmenter-{name}"
    history, best, t0 = [], -1.0, time.time()
    if args.calibrate_only:
        meta = json.loads((out / "meta.json").read_text())
        calibrate(out, calib, device, meta)
        return
    model = SegformerForSemanticSegmentation.from_pretrained(
        BACKBONE, num_labels=1, ignore_mismatched_sizes=True
    ).to(device)
    head = [p for n, p in model.named_parameters() if "decode_head" in n]
    body = [p for n, p in model.named_parameters() if "decode_head" not in n]
    opt = torch.optim.AdamW(
        [{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 10}], weight_decay=1e-2
    )
    dl = DataLoader(
        DamageSet(train, augment=True), batch_size=args.batch, shuffle=True,
        num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0,
    )  # fmt: skip
    vl = DataLoader(DamageSet(val, augment=False), batch_size=args.batch, num_workers=args.workers)
    total = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))
    )

    tb = tblog.writer(Path(out).name, vars(args))
    for epoch in range(args.epochs):
        losses = []
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                loss = bce_dice(forward(model, x).float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        ev = evaluate(model, vl, device)
        history.append({"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 4), **ev})
        tb.scalar("train/loss", float(np.mean(losses)), epoch + 1)
        tb.scalars(ev, epoch + 1, prefix="val/")
        mins = (time.time() - t0) / 60
        print(f"epoch {epoch + 1}/{args.epochs} {history[-1]}  {mins:.1f} min", flush=True)
        if (ev["val_dice"] or 0) > best:
            best = ev["val_dice"] or 0
            model.save_pretrained(out)

    meta = {
        "backbone": BACKBONE,
        "train": methods,
        "size": SIZE,
        "pixel_threshold": 0.5,
        "n_train": len(train),
        "best_val_dice": best,
        "epochs": args.epochs,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    calibrate(out, calib, device, meta)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    res = ROOT / "evals" / "results" / f"segmenter-{name}-{stamp}.json"
    res.write_text(json.dumps({**meta, "history": history}, indent=2))
    print(f"wrote {out.relative_to(ROOT)} and {res.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
