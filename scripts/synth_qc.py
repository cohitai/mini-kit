"""Quality check of synthetic damage (Day 6): is the painted damage visible, and only there?

PatchCore (fitted on intact images of the same object, see damage_eval.py) acts as the
inspector: an image is kept if its anomaly map rises above the object's threshold inside the
mask (the damage is visible). Pixels outside the mask are unchanged by construction in every
method (they are pasted back from the intact original), so PatchCore flags outside the mask are
its own false alarms on the original: reported (qc_outside), not used to drop images. Writes
<method>/manifest_qc.jsonl (rows with qc fields and keep), a contact sheet of random samples
(green outline = mask; frame green = kept, red = dropped) and evals/results/synth-<method>-*.json.

  uv run --extra cv python scripts/synth_qc.py --method copypaste
"""

import argparse
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from damage_eval import MANIFEST, patchcore_bank
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
SYNTH = ROOT / "data" / "damage" / "synth"
OUTSIDE_MAX = 0.005  # share of the image flagged outside the (dilated) mask


def dilate(mask: Image.Image, radius: int) -> Image.Image:
    """Grow the mask by ~radius px. PIL's MaxFilter is O(k^2) per pixel, so dilate a 4x smaller
    copy (radius/4) and scale it back: about 50x faster at 1024 px, same result for a QC margin."""
    small = mask.resize((max(1, mask.width // 4), max(1, mask.height // 4)), Image.BILINEAR)
    k = 2 * max(1, radius // 4) + 1
    return small.filter(ImageFilter.MaxFilter(k)).resize(mask.size, Image.BILINEAR)


def sheet(rows: list[dict], path: Path, n: int = 48, tile: int = 256) -> None:
    pick = random.Random(0).sample(rows, min(n, len(rows)))
    cols = 8
    g = Image.new("RGB", (cols * tile, ((len(pick) + cols - 1) // cols) * tile), "white")
    for k, r in enumerate(pick):
        im = Image.open(ROOT / r["image"]).convert("RGB")
        m = Image.open(ROOT / r["mask"]).convert("L").resize(im.size)
        edge = np.asarray(m.filter(ImageFilter.FIND_EDGES)) > 0
        a = np.asarray(im).copy()
        a[edge] = (40, 220, 90)
        im = Image.fromarray(a)
        im.thumbnail((tile - 8, tile - 8))
        cell = Image.new("RGB", (tile, tile), (40, 160, 70) if r["keep"] else (200, 50, 50))
        cell.paste(im, ((tile - im.width) // 2, (tile - im.height) // 2))
        ImageDraw.Draw(cell).text((6, 4), r["object"], fill="white")
        g.paste(cell, ((k % cols) * tile, (k // cols) * tile))
    g.save(path, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="copypaste")
    args = ap.parse_args()
    base = SYNTH / args.method
    rows = [json.loads(line) for line in (base / "manifest.jsonl").read_text().splitlines()]
    visa = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]

    banks, out = {}, []
    for i, r in enumerate(rows, 1):
        pc = banks.get(r["object"]) or banks.setdefault(
            r["object"], patchcore_bank(visa, r["object"])
        )
        img = Image.open(ROOT / r["image"])
        mask_img = Image.open(ROOT / r["mask"]).convert("L").resize(img.size)
        mask = np.asarray(mask_img) > 127
        near = np.asarray(dilate(mask_img, 15)) > 127
        _, amap = pc.score(img)
        inside = float(amap[mask].max()) if mask.any() else 0.0
        outside = float(((amap > pc.threshold) & ~near).mean())
        keep = inside > pc.threshold
        out.append(
            r
            | {
                "qc_inside": round(inside / pc.threshold, 3),
                "qc_outside": round(outside, 5),
                "keep": bool(keep),
            }
        )
        if i % 200 == 0 or i == len(rows):
            print(f"[{i}/{len(rows)}] kept {sum(o['keep'] for o in out)}", file=sys.stderr)

    (base / "manifest_qc.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    by_obj = {}
    for o in out:
        by_obj.setdefault(o["object"], []).append(o["keep"])
    summary = {
        "method": args.method,
        "n": len(out),
        "kept": sum(o["keep"] for o in out),
        "kept_share": round(sum(o["keep"] for o in out) / max(1, len(out)), 4),
        "dropped_not_visible": sum(not o["keep"] for o in out),
        "inspector_false_alarm_outside": sum(o["qc_outside"] >= OUTSIDE_MAX for o in out),
        "kept_share_by_object": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_obj.items())},
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    res = ROOT / "evals" / "results" / f"synth-{args.method}-{stamp}"
    res.with_suffix(".json").write_text(json.dumps({"summary": summary}, indent=2) + "\n")
    sheet(out, res.with_suffix(".jpg"))
    print(json.dumps(summary, indent=2))
    print(f"wrote {base.relative_to(ROOT)}/manifest_qc.jsonl, {res.relative_to(ROOT)}.json/.jpg")


if __name__ == "__main__":
    main()
