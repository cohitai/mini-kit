"""Synthetic damage with pixel-exact masks (Day 6), for training the Day 7 segmenter.

Paints damage into intact "clean" VisA images of the same object; the mask is known because we
chose where the damage goes. Methods (compared in the Day 7 ablation):
  copypaste  real damage from the "lora" split (never the test split), cut along its hand-drawn
             mask, pasted at about the same place on another intact image of the same object
             (small jitter and scale), colour-matched to the surface around it, feathered edges.
             CPU only.
  sd         SDXL inpainting paints a damage prompt into the shape and place of a real damage
             mask from the "lora" split (so it lands on the object, at a plausible size), on
             another intact image of the same object; outside the mask the original pixels are
             kept, so the mask stays exact. GPU (~16 GB with vLLM stopped).
  sd-lora    the same with the LoRA from train_damage_lora.py (SDXL taught real damage).
Output: data/damage/synth/<method>/{images,masks}/*.png and manifest.jsonl.

  uv run --extra cv python scripts/synth_damage.py --method copypaste [--per-object 200]
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "damage" / "visa_manifest.jsonl"
OUT = ROOT / "data" / "damage" / "synth"
MAX_SIDE = 1024  # training images are downscaled to this


def load(path: str, size: tuple[int, int] | None = None, mode: str = "RGB") -> Image.Image:
    im = Image.open(ROOT / path).convert(mode)
    if size is None:
        s = MAX_SIDE / max(im.size)
        size = (round(im.width * s), round(im.height * s)) if s < 1 else im.size
    return im.resize(size, Image.BILINEAR)


def ring(mask: Image.Image, width: int) -> np.ndarray:
    """Pixels just around the damage: the intact surface it sits on."""
    grown = mask.filter(ImageFilter.MaxFilter(2 * width + 1))
    return (np.asarray(grown) > 127) & ~(np.asarray(mask) > 127)


MIN_ON_OBJECT = 0.8  # share of the damage mask that must cover the object, not the background


def on_object(img: Image.Image, mask: Image.Image, at: tuple[int, int]) -> float:
    """Share of mask pixels (placed at `at`) whose colour differs clearly from the background
    colour, estimated as the median of the image border."""
    a = np.asarray(img, dtype=np.int16)
    border = np.concatenate(
        [
            a[:8].reshape(-1, 3),
            a[-8:].reshape(-1, 3),
            a[:, :8].reshape(-1, 3),
            a[:, -8:].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    # Textured backgrounds (macaroni2's dotted green mat) vary a lot: the cut-off must sit above
    # what the border itself shows, not at a fixed colour distance.
    cut = max(60.0, float(np.quantile(np.abs(border - bg).sum(axis=1), 0.99)) + 20)
    x, y = at
    m = np.asarray(mask) > 127
    region = a[y : y + m.shape[0], x : x + m.shape[1]]
    fg = np.abs(region - bg).sum(axis=2) > cut
    return float(fg[m].mean()) if m.any() else 0.0


def copypaste(src: dict, dst: dict, rng: random.Random) -> tuple[Image.Image, Image.Image] | None:
    """Damage of src pasted onto dst. None if the damage is empty or falls off the image."""
    dimg = load(dst["image"])
    W, H = dimg.size
    simg = load(src["image"], (W, H))
    smask = load(src["mask"], (W, H), "L").point(lambda v: 255 if v > 0 else 0)
    box = smask.getbbox()
    if box is None:
        return None
    pad = 12
    x0, y0 = max(0, box[0] - pad), max(0, box[1] - pad)
    x1, y1 = min(W, box[2] + pad), min(H, box[3] + pad)
    patch, pmask = simg.crop((x0, y0, x1, y1)), smask.crop((x0, y0, x1, y1))

    scale = rng.uniform(0.8, 1.25)
    pw, ph = max(4, round(patch.width * scale)), max(4, round(patch.height * scale))
    patch, pmask = patch.resize((pw, ph), Image.BILINEAR), pmask.resize((pw, ph), Image.NEAREST)
    if rng.random() < 0.5:
        patch, pmask = (im.transpose(Image.FLIP_LEFT_RIGHT) for im in (patch, pmask))
    jit = 0.03 * max(W, H)
    px = round(x0 + rng.uniform(-jit, jit) - (pw - (x1 - x0)) / 2)
    py = round(y0 + rng.uniform(-jit, jit) - (ph - (y1 - y0)) / 2)
    if px < 0 or py < 0 or px + pw > W or py + ph > H:
        return None
    # The damage must land on the object: VisA objects lie on a plain background, and in some
    # (macaroni, capsules, pipe_fryum) they sit somewhere else in every photo.
    if on_object(dimg, pmask, (px, py)) < MIN_ON_OBJECT:
        return None

    # Colour match: shift the patch by the difference between the intact surfaces around the
    # damage in the source and at the target spot.
    r = ring(pmask, 6)
    if r.sum() > 20:
        src_surface = np.asarray(patch, dtype=np.float32)[r].mean(axis=0)
        dst_surface = np.asarray(dimg.crop((px, py, px + pw, py + ph)), dtype=np.float32)[r]
        shift = dst_surface.mean(axis=0) - src_surface
        patch = Image.fromarray(
            np.clip(np.asarray(patch, dtype=np.float32) + shift, 0, 255).astype(np.uint8)
        )

    # Feather the edge outwards only: a plain blur of a 1-2 px crack leaves it at ~30 % opacity,
    # so the mask would label a crack the image no longer shows.
    alpha = pmask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1))
    alpha = Image.fromarray(np.maximum(np.asarray(alpha), np.asarray(pmask)))
    out = dimg.copy()
    out.paste(patch, (px, py), alpha)
    full = Image.new("L", (W, H), 0)
    full.paste(pmask, (px, py))
    return out, full


SD_MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
NAMES = {
    "candle": "white wax tea candle",
    "capsules": "green gel capsule",
    "cashew": "cashew nut",
    "chewinggum": "white chewing gum",
    "fryum": "round fried snack",
    "macaroni1": "macaroni pasta",
    "macaroni2": "macaroni pasta",
    "pcb1": "circuit board",
    "pcb2": "circuit board",
    "pcb3": "circuit board",
    "pcb4": "circuit board",
    "pipe_fryum": "pipe-shaped fried snack",
}
DEFECTS = [
    "a crack",
    "a chipped piece missing",
    "a dark stain",
    "a deep scratch",
    "a burn mark",
    "a small hole",
    "a broken edge",
    "a dent",
]


def sd_pipeline():
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline

    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        SD_MODEL, torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


SD_SIDE = 1024  # SDXL's native resolution: the crop around the damage is painted at this size


def sd_paint(
    pipe,
    src: dict,
    dst: dict,
    rng: random.Random,
    steps: int,
    res: int = SD_SIDE,
    prompt: str | None = None,
    guidance: float = 7.5,
):
    """A damage prompt painted into src's real damage mask, on dst: (image, mask, prompt).

    Only a square crop around the mask is painted, scaled up to SDXL's native 1024 px: painting
    the whole photo leaves the damage a few dozen pixels wide, where SDXL just restores the
    intact surface."""
    import torch

    dimg = load(dst["image"])
    W, H = dimg.size
    mask = load(src["mask"], (W, H), "L").point(lambda v: 255 if v > 0 else 0)
    box = mask.getbbox()
    if box is None or on_object(dimg, mask, (0, 0)) < MIN_ON_OBJECT:
        return None
    mask = mask.filter(ImageFilter.MaxFilter(9))  # a little room around the real shape

    # Square crop: the damage plus as much context again (at least 256 px), inside the image.
    side = min(max(W, H), max(256, round(1.0 * max(box[2] - box[0], box[3] - box[1]) * 2)))
    side = min(side, W, H)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(min(max(0, cx - side / 2), W - side))
    y0 = int(min(max(0, cy - side / 2), H - side))
    crop = (x0, y0, x0 + side, y0 + side)
    img_c = dimg.crop(crop).resize((res, res), Image.LANCZOS)
    mask_c = mask.crop(crop).resize((res, res), Image.NEAREST)

    if prompt is None:
        prompt = (
            f"close-up photo of a {NAMES.get(src['object'], 'product')} with {rng.choice(DEFECTS)}"
        )
    out = pipe(
        prompt=prompt,
        negative_prompt="cartoon, drawing, text, watermark, blurry, intact, perfect, clean",
        image=img_c,
        mask_image=mask_c,
        width=res,
        height=res,
        strength=0.99,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=torch.Generator("cuda").manual_seed(rng.randrange(1 << 30)),
    ).images[0]
    out = out.resize((side, side), Image.LANCZOS)
    # Keep the original outside the mask: the VAE round-trip would otherwise shift every pixel.
    m = mask.crop(crop)
    alpha = Image.fromarray(
        np.maximum(np.asarray(m.filter(ImageFilter.GaussianBlur(2))), np.asarray(m))
    )
    result = dimg.copy()
    result.paste(out, (x0, y0), alpha)
    return result, mask, prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["copypaste", "sd", "sd-lora"], default="copypaste")
    ap.add_argument("--per-object", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=25, help="sd: denoising steps")
    ap.add_argument("--name", default="", help="output folder name (default: the method)")
    ap.add_argument("--lora", default="models/damage-lora", help="sd-lora: the LoRA folder")
    args = ap.parse_args()
    pipe, lora, captions = None, None, {}
    if args.method != "copypaste":
        pipe = sd_pipeline()
    if args.method == "sd-lora":
        lora_dir = ROOT / args.lora
        if not (lora_dir / "meta.json").exists():
            raise SystemExit("--method sd-lora: train it first (make damage-lora)")
        lora = json.loads((lora_dir / "meta.json").read_text())
        pipe.load_lora_weights(str(lora_dir))
        captions = {}
        if lora.get("typed"):  # v2: the donor's own defect type goes into the prompt
            cap = ROOT / "data" / "damage" / "visa_captions.jsonl"
            captions = {r["image"]: r["defect"] for r in map(json.loads, cap.open())}

    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    out = OUT / (args.name or args.method)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    made = []
    for obj in sorted({r["object"] for r in rows}):
        donors = [r for r in rows if r["object"] == obj and r["split"] == "lora" and r["mask"]]
        clean = [r for r in rows if r["object"] == obj and r["split"] == "clean"]
        n, tries = 0, 0
        while n < args.per_object and tries < args.per_object * 10 and donors and clean:
            tries += 1
            src, dst = rng.choice(donors), rng.choice(clean)
            if pipe is None:
                res, prompt = copypaste(src, dst, rng), None
            else:
                if lora:
                    pname = NAMES.get(obj, "product")
                    painted = sd_paint(
                        pipe, src, dst, rng, args.steps, res=lora["res"],
                        prompt=lora["prompt"].format(
                            name=pname, defect=captions.get(src["image"], "a defect")
                        ), guidance=5.0,
                    )  # fmt: skip
                else:
                    painted = sd_paint(pipe, src, dst, rng, args.steps)
                res, prompt = (painted[:2], painted[2]) if painted else (None, None)
            if res is None:
                continue
            img, mask = res
            name = f"{obj}_{n:04d}.png"
            img.save(out / "images" / name)
            mask.save(out / "masks" / name)
            made.append(
                {
                    "object": obj,
                    "image": str((out / "images" / name).relative_to(ROOT)),
                    "mask": str((out / "masks" / name).relative_to(ROOT)),
                    "source": src["image"],
                    "prompt": prompt,
                }
            )
            n += 1
        print(f"{obj}: {n} images ({tries} tries)", file=sys.stderr)
    (out / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in made))
    print(f"{len(made)} synthetic images -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
