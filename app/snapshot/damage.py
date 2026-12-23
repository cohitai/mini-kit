"""Damage localisation on product photos (Day 6-7, GPU, `cv` extra).

Zero-shot baseline: Grounding DINO proposes boxes for damage phrases ("crack", "dent", ...), SAM
turns each box into a mask, and the report gives the damage regions, the damaged share of the
image and a severity. Off in the API unless ENABLE_DAMAGE_CV=true; the eval script
(scripts/damage_eval.py) calls detect() directly.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

from app.config import get_settings

DETECTOR = "IDEA-Research/grounding-dino-base"
SEGMENTER = "facebook/sam-vit-huge"
# Grounding DINO wants lower-case phrases ending in "." in one string.
PROMPT = "crack. scratch. dent. hole. chip. stain. tear. broken part. missing piece. deformation."
# A box that covers most of the image is the object itself, not damage on it.
MAX_BOX_FRAC = 0.6
# Damaged share of the image -> severity (rough; calibrated on the real test set later).
MINOR, MAJOR = 0.002, 0.02


class DamageRegion(BaseModel):
    label: str
    box: tuple[float, float, float, float]
    area_frac: float
    score: float


class DamageReport(BaseModel):
    damaged: bool
    severity: str  # "none" | "minor" | "major"
    regions: list[DamageRegion] = []
    area_frac: float = 0.0
    score: float = 0.0  # highest box score: the image-level damage score


@dataclass
class Detection:
    """A report plus the union mask (H x W bool numpy array) the eval needs."""

    report: DamageReport
    mask: Any = None
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)


@lru_cache
def _models() -> tuple[Any, Any, Any, Any, str]:
    import torch
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        SamModel,
        SamProcessor,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    det_p = AutoProcessor.from_pretrained(DETECTOR)
    det = AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR).to(dev).eval()
    sam_p = SamProcessor.from_pretrained(SEGMENTER)
    sam = SamModel.from_pretrained(SEGMENTER, dtype=dtype).to(dev).eval()
    return det_p, det, sam_p, sam, dev


def severity(area_frac: float) -> str:
    return "none" if area_frac < MINOR else "minor" if area_frac < MAJOR else "major"


def detect(
    image: Any, box_threshold: float = 0.3, text_threshold: float = 0.25, prompt: str = PROMPT
) -> Detection:
    """Damage on one PIL image. Boxes below box_threshold are dropped."""
    import numpy as np
    import torch

    det_p, det, sam_p, sam, dev = _models()
    image = image.convert("RGB")
    w, h = image.size
    with torch.inference_mode():
        inputs = det_p(images=image, text=prompt, return_tensors="pt").to(dev)
        out = det(**inputs)
        res = det_p.post_process_grounded_object_detection(
            out,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(h, w)],
        )[0]
    boxes, kept = [], []
    raw_boxes, scores = res["boxes"].tolist(), res["scores"].tolist()
    # transformers 5.x can return one empty label when no box survives; align by box count.
    labels = (list(res.get("text_labels") or []) + [""] * len(raw_boxes))[: len(raw_boxes)]
    for box, score, label in zip(raw_boxes, scores, labels, strict=True):
        x0, y0, x1, y1 = (max(0.0, box[0]), max(0.0, box[1]), min(w, box[2]), min(h, box[3]))
        if (x1 - x0) * (y1 - y0) > MAX_BOX_FRAC * w * h or x1 <= x0 or y1 <= y0:
            continue
        boxes.append((x0, y0, x1, y1))
        kept.append((label or "damage", float(score)))

    union = np.zeros((h, w), dtype=bool)
    regions = []
    if boxes:
        with torch.inference_mode():
            sin = sam_p(images=image, input_boxes=[[list(b) for b in boxes]], return_tensors="pt")
            sin = {
                k: (v.to(dev, sam.dtype) if v.is_floating_point() else v.to(dev))
                for k, v in sin.items()
            }
            sout = sam(**sin, multimask_output=False)
            masks = sam_p.image_processor.post_process_masks(
                sout.pred_masks.float().cpu(),
                sin["original_sizes"].cpu(),
                sin["reshaped_input_sizes"].cpu(),
            )[0]  # (n_boxes, 1, H, W)
        for (label, score), box, m in zip(kept, boxes, masks, strict=True):
            m = m[0].numpy().astype(bool)
            union |= m
            regions.append(
                DamageRegion(
                    label=label, box=box, area_frac=round(float(m.mean()), 5), score=round(score, 4)
                )
            )
    area = float(union.mean())
    report = DamageReport(
        damaged=bool(regions),
        severity=severity(area) if regions else "none",
        regions=regions,
        area_frac=round(area, 5),
        score=max((r.score for r in regions), default=0.0),
    )
    return Detection(report=report, mask=union, boxes=boxes)


def analyse_damage(image: bytes) -> DamageReport:
    if not get_settings().enable_damage_cv:
        raise RuntimeError("damage CV is disabled (set ENABLE_DAMAGE_CV=true on the GPU host)")
    from PIL import Image

    return detect(Image.open(io.BytesIO(image))).report
