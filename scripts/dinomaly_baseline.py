"""Dinomaly baseline (CVPR 2025, Apache-2.0): one model for all objects, intact photos only.

The paper reports ~98.7 image AUROC on VisA with its own split. Here it trains on OUR split, the
same intact "clean" photos PatchCore and the segmenter's canvases come from, and is scored by
scripts/damage_eval.py on the same real test photos, so the numbers sit in one table.
The code is the authors' (third_party/Dinomaly, pinned by `make dinomaly`), run unchanged except:
images resized to 392 x 392 with no centre crop (so the anomaly map covers the whole photo and
lines up with the hand-drawn masks), and the threshold rule shared with the other methods:
image threshold = 95th percentile of scores on intact photos held out from training (40 per
object); pixel threshold = 99.5th percentile of their pixels.

  make dinomaly                                                  # clone the pinned code once
  uv run --extra cv python scripts/dinomaly_baseline.py train [--iters 10000]
  uv run --extra cv python scripts/damage_eval.py --method dinomaly
Output: models/dinomaly/model.pth + meta.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "third_party" / "Dinomaly"
MANIFEST = ROOT / "data" / "damage" / "visa_manifest.jsonl"
OUT = ROOT / "models" / "dinomaly"
SIZE = 392  # 28 x 14 patches
CALIB_PER_OBJECT = 40
ENCODER = "dinov2reg_vit_base_14"


def _repo() -> None:
    if not (REPO / "models" / "uad.py").is_file():
        raise SystemExit("Dinomaly code missing: run `make dinomaly`")
    sys.path.insert(0, str(REPO))


def build(device: str):
    """The authors' ViT-B model exactly as in dinomaly_visa_uni.py."""
    _repo()
    import torch.nn as nn
    from models import vit_encoder  # type: ignore[import-not-found]
    from models.uad import ViTill  # type: ignore[import-not-found]
    from models.vision_transformer import (  # type: ignore[import-not-found]
        Block as VitBlock,
    )
    from models.vision_transformer import LinearAttention2, bMlp  # type: ignore[import-not-found]

    encoder = vit_encoder.load(ENCODER)
    embed_dim, num_heads = 768, 12
    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.2)])
    decoder = nn.ModuleList(
        [
            VitBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=4.0,
                qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-8),
                attn_drop=0.0,
                attn=LinearAttention2,
            )
            for _ in range(8)
        ]
    )
    model = ViTill(
        encoder=encoder,
        bottleneck=bottleneck,
        decoder=decoder,
        target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
        mask_neighbor_size=0,
        fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
        fuse_layer_decoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
    ).to(device)
    return model, nn.ModuleList([bottleneck, decoder])


def to_tensor(img: Image.Image):
    import torch

    a = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255
    a = (a - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(a.transpose(2, 0, 1).astype(np.float32))


def anomaly_map(model, x, device: str):
    """(image score = mean of the top 1 % of pixels, map at SIZE x SIZE), as in the paper."""
    import torch

    _repo()
    from utils import cal_anomaly_maps, get_gaussian_kernel  # type: ignore[import-not-found]

    blur = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)
    with torch.no_grad():
        en, de = model(x.to(device))
        amap, _ = cal_anomaly_maps(en, de, SIZE)
        amap = blur(amap)
        flat = amap.flatten(1)
        k = max(1, int(flat.shape[1] * 0.01))
        score = torch.sort(flat, dim=1, descending=True)[0][:, :k].mean(dim=1)
    return score.cpu().numpy(), amap[:, 0].cpu().numpy()


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Train on intact 'clean' photos; hold out CALIB_PER_OBJECT per object for the thresholds."""
    clean = [r for r in rows if r["split"] == "clean" and not r["anomalous"]]
    random.Random(0).shuffle(clean)
    train, calib, per = [], [], {}
    for r in clean:
        n = per.get(r["object"], 0)
        (calib if n < CALIB_PER_OBJECT else train).append(r)
        per[r["object"]] = n + 1
    return train, calib


def train(iters: int, batch: int) -> None:
    import torch
    import torch.nn as nn
    from torch.nn.init import trunc_normal_
    from torch.utils.data import DataLoader, Dataset

    _repo()
    from optimizers import StableAdamW  # type: ignore[import-not-found]
    from utils import WarmCosineScheduler, global_cosine_hm_percent  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(x) for x in MANIFEST.read_text().splitlines() if x.strip()]
    tr, calib = split(rows)

    class Photos(Dataset):
        def __len__(self):
            return len(tr)

        def __getitem__(self, i):
            return to_tensor(Image.open(ROOT / tr[i]["image"]))

    model, trainable = build(device)
    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    opt = StableAdamW(
        [{"params": trainable.parameters()}],
        lr=2e-3,
        betas=(0.9, 0.999),
        weight_decay=1e-4,
        amsgrad=True,
        eps=1e-10,
    )
    sched = WarmCosineScheduler(
        opt, base_value=2e-3, final_value=2e-4, total_iters=iters, warmup_iters=100
    )
    loader = DataLoader(Photos(), batch_size=batch, shuffle=True, num_workers=6, drop_last=True)
    print(f"train {len(tr)} intact photos, calib {len(calib)}, {iters} iterations", flush=True)
    it, t0 = 0, time.time()
    while it < iters:
        model.train()
        for x in loader:
            en, de = model(x.to(device))
            p = min(0.9 * it / 1000, 0.9)
            loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
            opt.step()
            sched.step()
            it += 1
            if it % 250 == 0:
                eta = (time.time() - t0) / it * (iters - it) / 60
                print(f"[{it}/{iters}] loss {loss.item():.4f}  ~{eta:.0f} min left", flush=True)
            if it >= iters:
                break

    model.eval()
    scores, pixels = [], []
    for r in calib:
        s, amap = anomaly_map(model, to_tensor(Image.open(ROOT / r["image"]))[None], device)
        scores.append(float(s[0]))
        pixels.append(amap[0].ravel()[::7])  # a sample of pixels is enough for a percentile
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")},
        OUT / "model.pth",
    )
    meta = {
        "encoder": ENCODER,
        "size": SIZE,
        "iters": iters,
        "batch": batch,
        "train_images": len(tr),
        "calib_images": len(calib),
        "threshold": float(np.quantile(scores, 0.95)),
        "pixel_threshold": float(np.quantile(np.concatenate(pixels), 0.995)),
        "threshold_rule": "p95 of held-out intact image scores; pixels p99.5",
        "code": "github.com/guojiajeremy/Dinomaly @ " + (REPO / ".commit").read_text().strip()
        if (REPO / ".commit").is_file()
        else "github.com/guojiajeremy/Dinomaly",
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


class Dinomaly:
    """Trained model for damage_eval.py: predict(img) -> (score, full-size anomaly map)."""

    def __init__(self, path: Path = OUT):
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.meta = json.loads((path / "meta.json").read_text())
        self.model, _ = build(self.device)
        self.model.load_state_dict(
            torch.load(path / "model.pth", map_location=self.device), strict=False
        )
        self.model.eval()
        self.threshold = self.meta["threshold"]
        self.pixel_threshold = self.meta["pixel_threshold"]

    def predict(self, img: Image.Image) -> tuple[float, np.ndarray]:
        s, amap = anomaly_map(self.model, to_tensor(img)[None], self.device)
        full = Image.fromarray(amap[0].astype(np.float32)).resize(img.size, Image.BILINEAR)
        return float(s[0]), np.asarray(full)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--iters", type=int, default=10000, help="paper: 10,000")
    ap.add_argument("--batch", type=int, default=16, help="paper: 16")
    a = ap.parse_args()
    if not math.isfinite(a.iters) or a.iters < 1:
        raise SystemExit("--iters must be positive")
    train(a.iters, a.batch)


if __name__ == "__main__":
    main()
