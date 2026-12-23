"""LoRA on SDXL inpainting, taught what real damage looks like (Day 6).

Plain SDXL inpainting paints intact surface into a damage mask: its idea of a product is an
undamaged one (QC kept 25 %). This teaches it with the real VisA damage of the "lora" split
(never the test split): each training example is a crop around a real defect, the defect
masked out, and the model learns to paint it back. The loss counts mostly inside the mask.

Efficient on one 24 GB GPU:
  - VAE latents and text embeddings are computed once up front; training runs only the UNet.
  - LoRA (rank 16) on the UNet attention projections, bf16, gradient checkpointing.
  - 768 px crops (SDXL works at 1024; the damage needs far less).

  uv run --extra cv --extra synth python scripts/train_damage_lora.py [--steps 2000] [--limit 8]

Writes models/damage-lora/{pytorch_lora_weights.safetensors,meta.json} and
evals/results/damage-lora-<stamp>.json (loss curve). Used by synth_damage.py --method sd-lora.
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
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_mvtec import MANIFEST as MVTEC_MANIFEST  # noqa: E402
from prepare_mvtec import NAMES as MVTEC_NAMES  # noqa: E402
from synth_damage import MANIFEST, NAMES, ROOT, SD_MODEL, load  # noqa: E402

OUT = ROOT / "models" / "damage-lora"
PROMPT = "close-up photo of a {name} with damage, defect"  # v1: one prompt per object
TYPED_PROMPT = "close-up photo of a {name} with {defect}"  # v2: the defect type as well
CAPTIONS = ROOT / "data" / "damage" / "visa_captions.jsonl"  # scripts/caption_damage.py
ALL_NAMES = {**NAMES, **MVTEC_NAMES}


def prompt_for(obj: str, defect: str | None = None, typed: bool = False) -> str:
    name = ALL_NAMES.get(obj, "product")
    if typed:
        return TYPED_PROMPT.format(name=name, defect=defect or "a defect")
    return PROMPT.format(name=name)


def damage_crop(
    img: Image.Image, mask: Image.Image, rng: random.Random, res: int, jitter: float = 0.15
) -> tuple[Image.Image, Image.Image] | None:
    """Square crop around the damage (2x its size, >= 256 px), jittered and maybe flipped,
    scaled to res. The same framing synth_damage.sd_paint uses at generation time."""
    box = mask.getbbox()
    if box is None:
        return None
    W, H = img.size
    side = min(W, H, max(256, 2 * max(box[2] - box[0], box[3] - box[1])))
    cx = (box[0] + box[2]) / 2 + rng.uniform(-jitter, jitter) * side
    cy = (box[1] + box[3]) / 2 + rng.uniform(-jitter, jitter) * side
    x0 = int(min(max(0, cx - side / 2), W - side))
    y0 = int(min(max(0, cy - side / 2), H - side))
    crop = (x0, y0, x0 + side, y0 + side)
    ic = img.crop(crop).resize((res, res), Image.LANCZOS)
    mc = mask.crop(crop).resize((res, res), Image.NEAREST)
    if rng.random() < 0.5:
        ic, mc = ic.transpose(Image.FLIP_LEFT_RIGHT), mc.transpose(Image.FLIP_LEFT_RIGHT)
    return ic, mc


def training_rows(sources: list[str] | None = None, typed: bool = False) -> list[dict]:
    """Real damage to learn from: VisA's "lora" split and/or MVTec AD's defects. Each row gets
    its prompt; with `typed`, VisA rows take the VLM's caption, MVTec rows their folder's type."""
    sources = sources or ["visa"]
    captions = {}
    if typed and "visa" in sources:
        if not CAPTIONS.exists():
            raise SystemExit("typed prompts need scripts/caption_damage.py first")
        captions = {
            r["image"]: r["defect"] for r in map(json.loads, CAPTIONS.read_text().splitlines())
        }
    rows = []
    for src, path in [("visa", MANIFEST), ("mvtec", MVTEC_MANIFEST)]:
        if src not in sources:
            continue
        for r in map(json.loads, path.read_text().splitlines()):
            if r["split"] != "lora" or not r.get("mask"):
                continue
            defect = r.get("defect") or captions.get(r["image"])
            rows.append({**r, "prompt": prompt_for(r["object"], defect, typed)})
    assert rows and all(r["split"] != "test" for r in rows)
    return rows


def is_val(row: dict) -> bool:
    """5 % of the photos, by path hash: the validation loss is measured on them only."""
    return int(hashlib.sha256(row["image"].encode()).hexdigest()[:8], 16) % 20 == 0


def examples(rows: list[dict], variants: int, res: int, seed: int):
    """(prompt, crop image, crop mask) for each row and augmentation variant."""
    rng = random.Random(seed)
    for r in rows:
        img = load(r["image"])
        mask = load(r["mask"], img.size, "L").point(lambda v: 255 if v > 0 else 0)
        mask = mask.filter(ImageFilter.MaxFilter(9))  # as in sd_paint
        for _ in range(variants):
            c = damage_crop(img, mask, rng, res)
            if c is not None:
                yield r.get("prompt") or prompt_for(r["object"]), *c


def time_ids(unet, pooled_dim: int, res: int) -> list[float]:
    """SDXL's size conditioning: 6 ids (base) or 5 with an aesthetic score (refiner-style)."""
    n = (
        unet.add_embedding.linear_1.in_features - pooled_dim
    ) // unet.config.addition_time_embed_dim
    return [res, res, 0, 0, res, res] if n == 6 else [res, res, 0, 0, 6.0]


def precompute(pipe, rows, variants: int, res: int, seed: int, device: str) -> dict:
    """Latents of the damaged crop, of the crop with the damage masked out, the mask at latent
    size, and the text embeddings per prompt: everything the UNet needs, computed once.
    ("objects" holds each example's prompt, the key into emb/pooled.)"""
    import torch
    import torch.nn.functional as F

    vae = pipe.vae.to(device, torch.float32)
    sf = vae.config.scaling_factor
    objs, lat, masked_lat, mlat = [], [], [], []
    batch: list[tuple] = []

    def flush() -> None:
        im = torch.stack(
            [torch.from_numpy(np.asarray(b[1], np.float32) / 127.5 - 1) for b in batch]
        )
        im = im.permute(0, 3, 1, 2).to(device)
        m = torch.stack([torch.from_numpy(np.asarray(b[2], np.float32) / 255) for b in batch])
        m = m[:, None].to(device)
        with torch.no_grad():
            lat.append((vae.encode(im).latent_dist.sample() * sf).half().cpu())
            masked = im * (m < 0.5)
            masked_lat.append((vae.encode(masked).latent_dist.sample() * sf).half().cpu())
        mlat.append(F.interpolate(m, size=(res // 8, res // 8)).half().cpu())
        objs.extend(b[0] for b in batch)
        batch.clear()

    for ex in examples(rows, variants, res, seed):
        batch.append(ex)
        if len(batch) == 8:
            flush()
    if batch:
        flush()
    vae.to("cpu")

    emb, pooled = {}, {}
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    with torch.no_grad():
        for o in sorted(set(objs)):
            e, _, p, _ = pipe.encode_prompt(
                prompt=o, device=device, num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )  # fmt: skip
            emb[o], pooled[o] = e.half().cpu(), p.half().cpu()
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    torch.cuda.empty_cache() if device == "cuda" else None
    return {
        "objects": objs,
        "latents": torch.cat(lat),
        "masked_latents": torch.cat(masked_lat),
        "mask_latents": torch.cat(mlat),
        "emb": emb,
        "pooled": pooled,
    }


def add_lora(unet, rank: int):
    import torch
    from peft import LoraConfig

    unet.requires_grad_(False)
    unet.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=rank,
            init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.to(torch.float32)  # trainable weights in fp32, the frozen rest in bf16
    return params


def train_step(unet, scheduler, data: dict, idx, ids, device: str, dtype, t=None, noise=None):
    """One denoising step on a batch; loss weighted 1.0 inside the mask, 0.1 outside.
    `t` and `noise` fixed = the validation loss (same draw every time, so comparable)."""
    import torch

    lat = data["latents"][idx].to(device, dtype)
    noise = torch.randn_like(lat) if noise is None else noise.to(device, dtype)
    if t is None:
        t = torch.randint(0, scheduler.config.num_train_timesteps, (len(idx),), device=device)
    noisy = scheduler.add_noise(lat, noise, t)
    m = data["mask_latents"][idx].to(device, dtype)
    x = torch.cat([noisy, m, data["masked_latents"][idx].to(device, dtype)], dim=1)
    objs = [data["objects"][i] for i in idx]
    enc = torch.cat([data["emb"][o] for o in objs]).to(device, dtype)
    pooled = torch.cat([data["pooled"][o] for o in objs]).to(device, dtype)
    tids = torch.tensor([ids] * len(idx), device=device, dtype=dtype)
    with torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
        pred = unet(
            x, t, encoder_hidden_states=enc,
            added_cond_kwargs={"text_embeds": pooled, "time_ids": tids},
        ).sample  # fmt: skip
    if scheduler.config.prediction_type == "v_prediction":
        target = scheduler.get_velocity(lat, noise, t)
    else:
        target = noise
    w = 0.1 + 0.9 * m
    return (w * (pred.float() - target.float()) ** 2).sum() / (w.sum() * lat.shape[1])


VAL_T = (100, 300, 500, 700, 900)


def val_loss(unet, scheduler, val: dict, ids, device: str, dtype, batch: int = 8) -> float:
    """Mean loss on held-out photos at fixed noise levels and fixed noise: a smooth curve."""
    import torch

    n = len(val["objects"])
    g = torch.Generator().manual_seed(1234)
    noise = torch.randn((n, *val["latents"].shape[1:]), generator=g)
    unet.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for tv in VAL_T:
            for i in range(0, n, batch):
                idx = list(range(i, min(n, i + batch)))
                t = torch.full((len(idx),), tv, device=device, dtype=torch.long)
                loss = train_step(unet, scheduler, val, idx, ids, device, dtype, t, noise[idx])
                total += loss.item() * len(idx)
                count += len(idx)
    unet.train()
    return total / max(1, count)


def save(unet, out: Path, meta: dict) -> None:
    from diffusers import StableDiffusionXLInpaintPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    out.mkdir(parents=True, exist_ok=True)
    layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionXLInpaintPipeline.save_lora_weights(out, unet_lora_layers=layers)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    import torch
    from diffusers import DDPMScheduler, StableDiffusionXLInpaintPipeline

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--variants", type=int, default=4, help="augmented crops per damage photo")
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--sources", default="visa", help="visa,mvtec")
    ap.add_argument("--typed", action="store_true", help="defect type in the prompt (v2)")
    ap.add_argument("--val-every", type=int, default=250)
    args = ap.parse_args()
    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(args.seed)

    rows = training_rows(args.sources.split(","), args.typed)
    if args.limit:
        rows = rows[: args.limit]
    val_rows = [r for r in rows if is_val(r)]
    rows = [r for r in rows if not is_val(r)]
    t0 = time.time()
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        SD_MODEL, torch_dtype=torch.float16, variant="fp16"
    )
    data = precompute(pipe, rows, args.variants, args.res, args.seed, device)
    val = precompute(pipe, val_rows, 1, args.res, args.seed + 1, device) if val_rows else None
    n = len(data["objects"])
    print(
        f"{len(rows)} damage photos -> {n} crops cached, {len(val_rows)} held out for the "
        f"validation loss, {len(data['emb'])} prompts ({time.time() - t0:.0f}s)",
        flush=True,
    )

    unet = pipe.unet.to(device, dtype)
    unet.enable_gradient_checkpointing()
    params = add_lora(unet, args.rank)
    print(f"LoRA: {sum(p.numel() for p in params) / 1e6:.1f}M trainable parameters", flush=True)
    scheduler = DDPMScheduler.from_pretrained(SD_MODEL, subfolder="scheduler")
    ids = time_ids(unet, next(iter(data["pooled"].values())).shape[-1], args.res)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    warm = min(100, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))
        ),
    )

    unet.train()
    tb = tblog.writer(Path(args.out).name, vars(args))
    losses, vals, t1 = [], [], time.time()
    if val:
        vals.append((0, round(val_loss(unet, scheduler, val, ids, device, dtype), 5)))
        tb.scalar("val/loss", vals[-1][1], 0)
        print(f"val loss at step 0: {vals[-1][1]:.4f}", flush=True)
    order = torch.randperm(n).tolist()
    for step in range(args.steps):
        if len(order) < args.batch:
            order = torch.randperm(n).tolist()
        idx = [order.pop() for _ in range(args.batch)]
        loss = train_step(unet, scheduler, data, idx, ids, device, dtype)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if (step + 1) % 10 == 0:
            tb.scalar("train/loss", float(np.mean(losses[-10:])), step + 1)
            tb.scalar("train/lr", sched.get_last_lr()[0], step + 1)
        if (step + 1) % 50 == 0 or step + 1 == args.steps:
            rate = (time.time() - t1) / (step + 1)
            left = rate * (args.steps - step - 1) / 60
            print(
                f"[{step + 1}/{args.steps}] loss {np.mean(losses[-50:]):.4f}  "
                f"{rate:.2f}s/step  ~{left:.0f} min left",
                flush=True,
            )
        if val and ((step + 1) % args.val_every == 0 or step + 1 == args.steps):
            vals.append((step + 1, round(val_loss(unet, scheduler, val, ids, device, dtype), 5)))
            tb.scalar("val/loss", vals[-1][1], step + 1)
            print(f"val loss at step {step + 1}: {vals[-1][1]:.4f}", flush=True)

    meta = {
        "base": SD_MODEL,
        "prompt": TYPED_PROMPT if args.typed else PROMPT,
        "typed": args.typed,
        "sources": args.sources.split(","),
        "val_photos": len(val_rows),
        "res": args.res,
        "rank": args.rank,
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "photos": len(rows),
        "crops": n,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    save(unet, Path(args.out), meta)
    curve = [round(float(np.mean(losses[i : i + 50])), 5) for i in range(0, len(losses), 50)]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    res_path = ROOT / "evals" / "results" / f"damage-lora-{stamp}.json"
    res_path.write_text(
        json.dumps({**meta, "loss_per_50_steps": curve, "val_loss": vals}, indent=2)
    )
    print(f"wrote {args.out} and {res_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
