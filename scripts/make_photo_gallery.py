"""The demo's "Create your photo" gallery: AI-made photos of damaged items, made once, offline.

Visitors pick an item, a kind of damage and how bad it is; the page shows a photo from this
gallery (no live generation, no free text). Every photo is labelled AI-generated on the page.
They are for trying the demo only: the damage detector is measured on real photos, never on these.

Uses the SDXL inpainting model the damage work already downloaded (diffusers/stable-diffusion-xl-
1.0-inpainting-0.1) as a text-to-image model (blank image, full mask). Needs the GPU: stop vLLM
first (make gpu-down), about 6 s per photo on a 4090, ~100 photos in ~10 minutes.

  uv run --extra cv --extra synth python scripts/make_photo_gallery.py [--per 2] [--steps 30]
Output: data/demo/gallery/<category>/<damage>-<severity>-<n>.jpg and gallery.json.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "demo" / "gallery"
SD_MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

# The categories the demo customers order most (add_demo_photo.py --list, 21 Dec), one everyday
# item each, and the kinds of damage that item can really have.
ITEMS = {
    "furniture_decor": ("ceramic table lamp", ["crack", "chip", "scratch"]),
    "bed_bath_table": ("white bath towel", ["tear", "stain"]),
    "housewares": ("ceramic coffee mug", ["crack", "chip"]),
    "health_beauty": ("glass perfume bottle", ["crack", "leak"]),
    "sports_leisure": ("steel water bottle", ["dent", "scratch"]),
    "watches_gifts": ("wrist watch", ["crack", "scratch"]),
    "computers_accessories": ("computer mouse", ["crack", "scratch"]),
    "office_furniture": ("office chair", ["tear", "broken"]),
}
DAMAGE = {  # damage -> (minor, major): said first and plainly, or SDXL paints an intact item
    "crack": (
        "cracked, a clear dark crack running across it",
        "shattered, cracked into pieces, broken shards lying next to it",
    ),
    "chip": (
        "chipped, a piece missing from the edge",
        "badly chipped, big pieces broken off, fragments on the table",
    ),
    "scratch": (
        "scratched, visible scratches on the surface",
        "covered in deep gouges and scratches, scuffed",
    ),
    "tear": ("torn, a ripped hole in the fabric", "ripped apart, a big torn hole, loose threads"),
    "stain": ("stained, a large dirty brown stain", "filthy, covered in dark stains and spots"),
    "leak": (
        "leaking, liquid dripping out, wet puddle",
        "cracked and leaking, a large spilled puddle",
    ),
    "dent": ("dented, a clear dent in the side", "badly crushed and bent out of shape"),
    "broken": (
        "broken, one part snapped off and lying beside it",
        "smashed, parts broken off and scattered",
    ),
}
PROMPT = (
    "a {damage} {item}, damaged goods, a customer's phone photo of a product that arrived broken, "
    "centered on a plain light table, daylight, sharp focus, realistic"
)
# Second pass: the damage painted again into the middle of the photo, where the item is, so it
# cannot come out intact (inpainting has to change that region). Bigger for "major".
DAMAGE_PASS = "close-up of {damage} on a {item}, damage clearly visible, realistic photo"
NEGATIVE = (
    "intact, new, undamaged, perfect condition, pristine, clean, cartoon, drawing, illustration, "
    "text, watermark, logo, blurry, people, hands"
)


def main() -> None:
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline
    from PIL import Image, ImageDraw, ImageFilter

    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=2, help="photos per item, damage and severity")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--only", default="", help="comma-separated categories")
    a = ap.parse_args()

    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        SD_MODEL, torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    blank, full = Image.new("RGB", (1024, 1024), (200, 200, 200)), Image.new("L", (1024, 1024), 255)

    gallery_path = OUT / "gallery.json"
    gallery = json.loads(gallery_path.read_text()) if gallery_path.is_file() else {}
    only = {c for c in a.only.split(",") if c}
    t0, n = time.time(), 0
    for cat, (item, damages) in ITEMS.items():
        if only and cat not in only:
            continue
        entry: dict = {"item": item, "photos": {}}
        for old in (OUT / cat).glob("*.jpg") if (OUT / cat).is_dir() else []:
            old.unlink()  # a re-made item replaces its old photos
        (OUT / cat).mkdir(parents=True, exist_ok=True)
        for dmg in damages:
            for sev, wording in zip(("minor", "major"), DAMAGE[dmg], strict=True):
                files = []
                for i in range(a.per):
                    seed = zlib.crc32(f"{cat}/{dmg}/{sev}/{i}".encode())  # same photo each run
                    gen = torch.Generator("cuda").manual_seed(seed)
                    img = pipe(
                        prompt=PROMPT.format(item=item, damage=wording),
                        negative_prompt=NEGATIVE,
                        image=blank,
                        mask_image=full,
                        width=1024,
                        height=1024,
                        strength=1.0,
                        num_inference_steps=a.steps,
                        guidance_scale=9.0,
                        generator=gen,
                    ).images[0]
                    r = 230 if sev == "minor" else 340  # the damage pass: an ellipse in the middle
                    mask = Image.new("L", (1024, 1024), 0)
                    ImageDraw.Draw(mask).ellipse(
                        (512 - r, 470 - r, 512 + r, 470 + r * 1.1), fill=255
                    )
                    img = pipe(
                        prompt=DAMAGE_PASS.format(item=item, damage=wording),
                        negative_prompt=NEGATIVE,
                        image=img,
                        mask_image=mask.filter(ImageFilter.GaussianBlur(24)),
                        width=1024,
                        height=1024,
                        strength=0.75 if sev == "minor" else 0.9,
                        num_inference_steps=a.steps,
                        guidance_scale=9.0,
                        generator=gen,
                    ).images[0]
                    name = f"{dmg}-{sev}-{i}.jpg"
                    img.resize((768, 768), Image.LANCZOS).save(OUT / cat / name, quality=88)
                    files.append(name)
                    n += 1
                entry["photos"].setdefault(dmg, {})[sev] = files
                print(f"{cat:<24} {dmg:<8} {sev:<5} {len(files)} ({time.time() - t0:.0f}s)")
        gallery[cat] = entry
        gallery_path.write_text(json.dumps(gallery, indent=2) + "\n")
    print(f"{n} photos in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
