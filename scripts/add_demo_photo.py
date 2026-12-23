"""Add an example photo of a damaged item to the demo's photo library (data/demo/photos/).

"It arrived broken" on the demo page attaches the photo for the ordered item's category, so a lamp
order gets a lamp photo. Phone photos of really broken things are best (the damage detector is
evaluated on real photos); say where a photo came from with --source, the page shows it.
The photo is resized (longest side 1024) and saved without EXIF, so no location or phone data.

  uv run python scripts/add_demo_photo.py lamp.jpg furniture_decor --item "ceramic table lamp"
  uv run python scripts/add_demo_photo.py --list     # categories the demo's orders use most
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import demo  # noqa: E402

TOP = """
SELECT coalesce(t.product_category_name_english, p.product_category_name) AS category,
       count(*) AS n
FROM order_summary s JOIN all_order_items i USING (order_id)
LEFT JOIN all_products p USING (product_id)
LEFT JOIN category_translation t USING (product_category_name)
WHERE s.customer_unique_id = ANY(%(ids)s)
GROUP BY 1 ORDER BY 2 DESC
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", type=Path)
    ap.add_argument("category", nargs="?", help="English Olist category, e.g. furniture_decor")
    ap.add_argument("--item", default="", help="what it is, e.g. 'ceramic table lamp'")
    ap.add_argument("--source", default="phone photo", help="shown on the page")
    ap.add_argument("--list", action="store_true", help="categories of the demo customers' orders")
    a = ap.parse_args()
    have = demo.category_photos()
    if a.list:
        rows = demo.fetch_all(TOP, {"ids": list(demo.persona_ids())})
        for r in rows:
            c = r["category"] or "(no category)"  # a few Olist products have none
            mark = f"✓ {have[c]['item']}" if c in have else ""
            print(f"{r['n']:4d}  {c:<40} {mark}")
        return
    if not (a.image and a.category) or not demo.CATEGORY.match(a.category):
        ap.error("give an image and a category (lowercase letters, digits, _)")
    if not a.image.is_file():
        ap.error(f"no photo at {a.image}: copy your photo to Ehrlich first, then give its path")
    im = ImageOps.exif_transpose(Image.open(a.image)).convert("RGB")
    im.thumbnail((1024, 1024))
    demo.PHOTO_LIB.mkdir(parents=True, exist_ok=True)
    out = demo.PHOTO_LIB / f"{a.category}.jpg"
    im.save(out, quality=88)  # a fresh JPEG: no EXIF carried over
    meta_path = demo.PHOTO_LIB / "photos.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta[a.category] = {"item": a.item, "source": a.source}
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"{out} ({im.width}x{im.height}), {a.item or a.category}, {a.source}")


if __name__ == "__main__":
    main()
