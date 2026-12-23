"""Why does a segmenter flag intact photos of one object? Two contact sheets as evidence.

1. Intact TEST photos of the object, flagged by model A: photo | A's heat map | B's heat map
   (B = a reference model, e.g. one trained without the LoRA images), sorted by A's score.
2. Synthetic training images of the object from one set (e.g. sd-lora, QC-kept), mask outlined,
   to see what the model was taught "damage" looks like there.

  uv run --extra cv python scripts/false_alarms.py --object macaroni1 \\
      --model models/segmenter-copypaste+sd-lora \\
      --reference models/segmenter-copypaste --synth sd-lora

Writes evals/results/false-alarms-<object>-<stamp>-{test,synth}.jpg.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.snapshot.segmenter import Segmenter  # noqa: E402

TILE = 320


def heat(img: Image.Image, prob: np.ndarray) -> Image.Image:
    """Photo darkened, probability in red on top (log scale: scores here are tiny)."""
    a = np.asarray(img.convert("RGB"), np.float32) * 0.45
    p = np.clip((np.log10(np.maximum(prob, 1e-14)) + 14) / 14, 0, 1)  # 1e-14..1 -> 0..1
    a[..., 0] = np.maximum(a[..., 0], p * 255)
    return Image.fromarray(a.astype(np.uint8))


def label(tile: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(tile)
    d.rectangle((0, 0, tile.width, 16), fill="black")
    d.text((3, 2), text, fill="white")
    return tile


def fit(img: Image.Image) -> Image.Image:
    return img.resize((TILE, int(TILE * img.height / img.width)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="macaroni1")
    ap.add_argument("--model", default="models/segmenter-copypaste+sd-lora")
    ap.add_argument("--reference", default="models/segmenter-copypaste")
    ap.add_argument("--synth", default="sd-lora")
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = ROOT / "evals" / "results" / f"false-alarms-{args.object}-{stamp}"

    rows = [json.loads(x) for x in (ROOT / "data/damage/visa_manifest.jsonl").open()]
    intact = [r for r in rows if r["split"] == "test" and not r["anomalous"]]
    intact = [r for r in intact if r["object"] == args.object]
    a, b = Segmenter.load(ROOT / args.model), Segmenter.load(ROOT / args.reference)
    scored = []
    for r in intact:
        img = Image.open(ROOT / r["image"]).convert("RGB")
        sa, pa = a.predict(img)
        sb, pb = b.predict(img)
        scored.append((sa, sb, img, pa, pb, r["image"]))
    scored.sort(key=lambda t: -t[0])
    flagged = sum(s[0] > a.threshold for s in scored)
    print(f"{args.object}: {len(scored)} intact test photos, {flagged} flagged by {args.model}")

    tiles = []
    for sa, sb, img, pa, pb, _ in scored[: args.n]:
        row = [
            label(fit(img), "intact test photo"),
            label(fit(heat(img, pa)), f"A {sa:.1e} {'FLAG' if sa > a.threshold else 'ok'}"),
            label(fit(heat(img, pb)), f"B {sb:.1e} {'FLAG' if sb > b.threshold else 'ok'}"),
        ]
        tiles.append(row)
    h = tiles[0][0].height if tiles else TILE
    sheet = Image.new("RGB", (3 * TILE, max(1, len(tiles)) * h), "white")
    for i, row in enumerate(tiles):
        for j, t in enumerate(row):
            sheet.paste(t, (j * TILE, i * h))
    sheet.save(f"{out}-test.jpg", quality=85)

    synth = ROOT / "data/damage/synth" / args.synth / "manifest_qc.jsonl"
    kept = [json.loads(x) for x in synth.open()]
    kept = [r for r in kept if r["object"] == args.object and r.get("keep")]
    sample = random.Random(0).sample(kept, min(args.n * 2, len(kept)))
    cols = 4
    s_tiles = []
    for r in sample:
        img = Image.open(ROOT / r["image"]).convert("RGB")
        m = Image.open(ROOT / r["mask"]).convert("L").resize(img.size)
        edge = m.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 0 else 0)
        edge = edge.filter(ImageFilter.MaxFilter(5))
        img.paste((255, 0, 255), (0, 0), edge)
        s_tiles.append(fit(img))
    th = s_tiles[0].height if s_tiles else TILE
    rows_n = (len(s_tiles) + cols - 1) // cols
    sheet2 = Image.new("RGB", (cols * TILE, max(1, rows_n) * th), "white")
    for i, t in enumerate(s_tiles):
        sheet2.paste(t, ((i % cols) * TILE, (i // cols) * th))
    sheet2.save(f"{out}-synth.jpg", quality=85)
    print(f"{len(kept)} kept {args.synth} images of {args.object}")
    print(f"wrote {out.relative_to(ROOT)}-test.jpg and -synth.jpg")


if __name__ == "__main__":
    main()
