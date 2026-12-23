"""Damage segmenter: SegFormer trained on synthetic damage (scripts/train_segmenter.py).

One model for all products. predict() returns a per-pixel damage probability at the input's
size; the image score is the highest (lightly smoothed) probability, compared with a threshold
calibrated on intact images that training never used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = (768, 512)  # (width, height): VisA photos are ~3:2
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(img: Image.Image, size: tuple[int, int] = SIZE):
    import torch

    a = np.asarray(img.convert("RGB").resize(size, Image.BILINEAR), np.float32) / 255
    return torch.from_numpy(((a - MEAN) / STD).transpose(2, 0, 1).copy())


def image_score(prob):
    """Highest probability after a 5x5 mean, so single noisy pixels don't decide."""
    import torch.nn.functional as F

    return F.avg_pool2d(prob, 5, stride=1, padding=2).amax(dim=(-2, -1))


@dataclass
class Segmenter:
    model: object
    threshold: float  # image-level, on image_score
    pixel_threshold: float
    device: str
    calibration: dict | None = None  # scripts/calibrate_damage.py: log10(score) -> P(damaged)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> Segmenter:
        import torch
        from transformers import SegformerForSemanticSegmentation

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        model = SegformerForSemanticSegmentation.from_pretrained(path).to(device).eval()
        return cls(
            model,
            meta["threshold"],
            meta.get("pixel_threshold", 0.5),
            device,
            meta.get("calibration"),
        )

    def probability(self, score: float) -> float | None:
        """P(damaged) for an image score, from the isotonic curve; None if not calibrated."""
        if not self.calibration:
            return None
        from app.agent.confidence import calibrate

        x = float(np.log10(max(score, 1e-12)))
        return round(calibrate(x, self.calibration["x"], self.calibration["y"]), 3)

    def predict(self, img: Image.Image) -> tuple[float, np.ndarray]:
        """(image score, probability map at the image's own size)."""
        import torch
        import torch.nn.functional as F

        x = to_tensor(img)[None].to(self.device)
        with torch.no_grad():
            logits = self.model(pixel_values=x).logits
            prob = torch.sigmoid(F.interpolate(logits, size=x.shape[-2:], mode="bilinear"))
            score = float(image_score(prob)[0, 0])
            full = F.interpolate(prob, size=img.size[::-1], mode="bilinear")[0, 0]
        return score, full.float().cpu().numpy()
