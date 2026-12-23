"""Side-by-side check of synthetic damage: the real damage it was copied from vs. the result.

Each row: source photo cropped around its real damage | synthetic photo cropped around the
pasted damage | the same with the mask outlined. Used to judge colour and blending by eye.

  uv run --extra cv python scripts/synth_pairs.py --method copypaste [--n 16] \
      [--objects cashew,candle]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
TILE = 256


def crop_around(img: Image.Image, mask: Image.Image, pad: float = 1.5) -> tuple[int, int, int, int]:
    box = mask.getbbox() or (0, 0, *img.size)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(box[2] - box[0], box[3] - box[1], 48) * pad
    x0, y0 = max(0, cx - side / 2), max(0, cy - side / 2)
    return round(x0), round(y0), round(min(img.width, x0 + side)), round(min(img.height, y0 + side))


def outline(img: Image.Image, mask: Image.Image) -> Image.Image:
    edge = mask.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 0 else 0)
    out = img.copy()
    out.paste((255, 0, 255), (0, 0), edge)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="copypaste")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--objects", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = ROOT / "data" / "damage" / "synth" / args.method
    rows = [json.loads(line) for line in (base / "manifest.jsonl").open()]
    visa = {
        r["image"]: r for r in map(json.loads, (ROOT / "data/damage/visa_manifest.jsonl").open())
    }
    if args.objects:
        keep = set(args.objects.split(","))
        rows = [r for r in rows if r["object"] in keep]
    rows = random.Random(args.seed).sample(rows, min(args.n, len(rows)))

    sheet = Image.new("RGB", (3 * TILE, len(rows) * (TILE + 18)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        y = i * (TILE + 18)
        syn = Image.open(ROOT / r["image"] if not Path(r["image"]).is_absolute() else r["image"])
        syn = syn.convert("RGB")
        smask = Image.open(ROOT / r["mask"] if not Path(r["mask"]).is_absolute() else r["mask"])
        smask = smask.convert("L").resize(syn.size)
        src = visa.get(r.get("source", ""))
        tiles = []
        if src and src.get("mask"):
            simg = Image.open(ROOT / src["image"]).convert("RGB").resize(syn.size)
            sm = Image.open(ROOT / src["mask"]).convert("L").resize(syn.size, Image.NEAREST)
            sm = sm.point(lambda v: 255 if v > 0 else 0)
            tiles.append(simg.crop(crop_around(simg, sm)))
        else:
            tiles.append(Image.new("RGB", (TILE, TILE), "grey"))
        box = crop_around(syn, smask)
        tiles += [syn.crop(box), outline(syn, smask).crop(box)]
        for j, t in enumerate(tiles):
            sheet.paste(t.resize((TILE, TILE)), (j * TILE, y + 18))
        draw.text((4, y + 2), f"{r['object']}  source | synthetic | mask", fill="black")

    out = (
        ROOT
        / "evals"
        / "results"
        / f"synth-pairs-{args.method}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.jpg"
    )
    sheet.save(out, quality=85)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
