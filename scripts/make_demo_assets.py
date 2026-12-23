"""Assets for the sales demo (/demo): a forged receipt for the demo persona, and two real photos.

The persona is the customer app/demo.py picks (real dataset orders). Her most recent order is
rendered as a Loja Aurora receipt with the total doubled: the "forged receipt" scene, which the
screenshot check must catch and answer with the real amount.
Photos (--photos): one damaged and one intact VisA TEST photo (never trained on) for the
"damaged item" scene. The damaged one is the clearest the segmenter finds among 60 candidates
(a confident hit with a visible area), so the demo shows the outline well; the intact one is the
calmest. Picked by the product's own model (DAMAGE_MODEL), nothing hand-edited.
Output: data/demo/receipt-forged.png + receipt-forged.json, photo-damaged.jpg, photo-intact.jpg
Lab (--lab): the Damage lab gallery (/lab). Per VisA object one damaged and one intact TEST photo,
picked by a seeded hash (not by how well the model does, so the misses show too), with the
model's report, heat map and outline, and the ground-truth outline. data/demo/lab/
Usage: uv run --extra snap python scripts/make_demo_assets.py
       uv run --extra cv python scripts/make_demo_assets.py --photos
       uv run --extra cv python scripts/make_demo_assets.py --lab
"""

import argparse
import json
from pathlib import Path
from typing import Any

from render_snapshots import VIEWPORT, render_html

from app import demo
from app.config import get_settings


def main() -> None:
    from playwright.sync_api import sync_playwright  # optional dependency (`snap` extra)

    customer = demo.persona_id()
    if customer is None:
        raise SystemExit("no customer fits the demo persona (is the DB loaded? `make data`)")
    order = demo.persona_orders(customer)[0]
    real = float(order["total"])
    shown = round(real * 2, 2)
    demo.DEMO_DIR.mkdir(parents=True, exist_ok=True)

    w, h = VIEWPORT["receipt"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": w, "height": h})
        page.set_content(render_html(order, shown, "receipt", brand=get_settings().shop_name))
        page.screenshot(path=str(demo.RECEIPT), full_page=True)
        browser.close()

    meta = {
        "customer_id": customer,
        "order_id": order["order_id"],
        "total_db": real,
        "total_shown": shown,
    }
    demo.RECEIPT_META.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"persona {customer}: forged receipt for {order['order_id']} "
        f"(R$ {real:.2f} shown as R$ {shown:.2f}) -> {demo.RECEIPT}"
    )


def photos(candidates: int = 60) -> None:
    from make_cases import visa_test_photos
    from PIL import Image

    from app.snapshot.segmenter import Segmenter

    root = Path(__file__).resolve().parent.parent
    seg = Segmenter.load(root / get_settings().damage_model)
    found = visa_test_photos()
    if not found["damaged"]:
        raise SystemExit("no VisA test photos (make damage-data)")
    best, calm = None, None
    for rel in found["damaged"][:: max(1, len(found["damaged"]) // candidates)][:candidates]:
        img = Image.open(root / rel).convert("RGB")
        score, prob = seg.predict(img)
        area = float((prob >= seg.pixel_threshold).mean())
        if score >= seg.threshold and 0.003 <= area <= 0.05 and (best is None or score > best[0]):
            best = (score, rel, img)
    for rel in found["intact"][:: max(1, len(found["intact"]) // candidates)][:candidates]:
        img = Image.open(root / rel).convert("RGB")
        score, _ = seg.predict(img)
        if calm is None or score < calm[0]:
            calm = (score, rel, img)
    demo.DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for name, pick in (("damaged", best), ("intact", calm)):
        if pick is None:
            print(f"no {name} photo met the bar")
            continue
        img = pick[2]
        img.thumbnail((1024, 1024))
        img.save(demo.PHOTOS[name], quality=88)
        print(f"{name}: {pick[1]} (score {pick[0]:.3g}) -> {demo.PHOTOS[name]}")


def _png(data_url: str | None, path: Path) -> str | None:
    import base64

    if not data_url:
        return None
    path.write_bytes(base64.b64decode(data_url.split(",", 1)[1]))
    return path.name


def _truth_outline(mask_path: Path, size: tuple[int, int]) -> Any:
    """Ground-truth mask -> a green outline on transparent, at the photo's display size."""
    import numpy as np
    from PIL import Image, ImageFilter

    m = Image.open(mask_path).convert("L").resize(size, Image.NEAREST)
    edge = np.asarray(m.filter(ImageFilter.MaxFilter(5))) > 0
    edge &= ~(np.asarray(m.filter(ImageFilter.MinFilter(3))) > 0)
    rgba = np.zeros((size[1], size[0], 4), np.uint8)
    rgba[edge] = (22, 163, 74, 255)
    return Image.fromarray(rgba)


def lab(seed: str = "lab-2026") -> None:
    import hashlib

    from PIL import Image

    from app.snapshot.photo import analyse, with_zoom
    from app.snapshot.segmenter import Segmenter

    root = Path(__file__).resolve().parent.parent
    model = get_settings().damage_model
    seg = Segmenter.load(root / model)
    rows = [
        json.loads(x) for x in (root / "data/damage/visa_manifest.jsonl").read_text().splitlines()
    ]
    test = [r for r in rows if r["split"] == "test"]
    out_dir = demo.DEMO_DIR / "lab"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for obj in sorted({r["object"] for r in test}):
        for damaged in (True, False):
            pool = [r for r in test if r["object"] == obj and r["anomalous"] == damaged]
            if not pool:
                continue
            r = min(pool, key=lambda x: hashlib.md5((x["image"] + seed).encode()).hexdigest())
            name = f"{obj}-{'damaged' if damaged else 'intact'}"
            img = Image.open(root / r["image"]).convert("RGB")
            img.thumbnail((768, 768))
            img.save(out_dir / f"{name}.jpg", quality=88)
            rep = with_zoom(analyse(img, seg, heatmap=True, model=Path(model).name), img)
            truth = None
            if damaged and r.get("mask"):
                _truth_outline(root / r["mask"], img.size).save(out_dir / f"{name}-truth.png")
                truth = f"{name}-truth.png"
            items.append(
                {
                    "name": name,
                    "object": obj,
                    "damaged": damaged,
                    "image": f"{name}.jpg",
                    "heat": _png(rep.heatmap_png, out_dir / f"{name}-heat.png"),
                    "outline": _png(rep.mask_png, out_dir / f"{name}-mask.png"),
                    "crop": _png(rep.crop_png, out_dir / f"{name}-crop.jpg"),
                    "truth": truth,
                    "correct": rep.detected == damaged,
                    "report": rep.model_dump(exclude={"heatmap_png", "mask_png", "crop_png"}),
                }
            )
            verdict = "ok" if rep.detected == damaged else "MISS"
            print(f"{name}: {'hit' if rep.detected else 'none'} ({verdict})")
    pairs = sorted((root / "evals/results").glob("synth-pairs-sd-lora-2*.jpg"))
    if pairs:
        Image.open(pairs[0]).convert("RGB").save(out_dir / "pairs.jpg", quality=85)
    meta = {
        "model": Path(model).name,
        "items": items,
        "correct": sum(i["correct"] for i in items),
        "pairs": "pairs.jpg" if pairs else None,
    }
    (out_dir / "lab.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{meta['correct']}/{len(items)} right -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", action="store_true", help="only the two demo photos")
    ap.add_argument("--lab", action="store_true", help="only the Damage lab gallery")
    a = ap.parse_args()
    if a.photos:
        photos()
    elif a.lab:
        lab()
    else:
        main()
