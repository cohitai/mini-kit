"""Day 6 groundwork: download VisA and split it for the damage track; prefetch the models.

VisA (Amazon, CC BY 4.0, github.com/amazon-science/spot-diff): 12 objects, ~9,600 normal and
1,200 anomalous images with pixel masks. Our split, by a hash of the image path so it never
changes:
  - anomalies: half "test" (the real test set, never trained on), half "lora" (real damage
    crops for the SDXL-inpainting LoRA)
  - normals: 10% "test" (intact images, so false alarms count), the rest "clean" (photos to
    paint synthetic damage into)
Output: data/damage/raw/VisA/..., data/damage/visa_manifest.jsonl (one row per image).
--models also downloads the zero-shot baseline's weights (Grounding DINO, SAM) into the HF cache.

  uv run --extra cv python scripts/prepare_visa.py --models
"""

import argparse
import csv
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "damage" / "raw"
TAR = RAW / "VisA_20220922.tar"
URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
MANIFEST = ROOT / "data" / "damage" / "visa_manifest.jsonl"
MODELS = ("IDEA-Research/grounding-dino-base", "facebook/sam-vit-huge")


def download() -> None:
    if TAR.exists():
        print(f"have {TAR.relative_to(ROOT)}")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = TAR.with_suffix(".part")
    try:
        r = urllib.request.urlopen(URL)
    except OSError as e:
        raise SystemExit(
            f"download failed ({e}). Fallback: aws s3 cp --no-sign-request "
            f"s3://amazon-visual-anomaly/VisA_20220922.tar {TAR.relative_to(ROOT)}"
        ) from None
    with r, tmp.open("wb") as f:
        total, done = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", file=sys.stderr)
    print(file=sys.stderr)
    tmp.rename(TAR)


def extract() -> Path:
    root = RAW / "VisA"
    if not root.exists():
        print("extracting...")
        with tarfile.open(TAR) as t:
            t.extractall(root, filter="data")
    # The tar may or may not wrap everything in one more folder.
    hits = sorted(root.rglob("image_anno.csv"))
    if not hits:
        raise SystemExit(f"no image_anno.csv under {root}: unexpected archive layout")
    return hits[0].parent.parent


def _bucket(path: str) -> int:
    return int(hashlib.sha256(path.encode()).hexdigest()[:8], 16) % 100


def split_of(path: str, anomalous: bool) -> str:
    if anomalous:
        return "test" if _bucket(path) % 2 == 0 else "lora"
    return "test" if _bucket(path) < 10 else "clean"


def manifest(base: Path) -> None:
    rows = []
    for anno in sorted(base.glob("*/image_anno.csv")):
        obj = anno.parent.name
        with anno.open() as f:
            for r in csv.DictReader(f):
                image = (r.get("image") or "").strip()
                anomalous = (r.get("label") or "").strip().lower() not in ("normal", "0", "")
                mask = (r.get("mask") or "").strip() or None
                if not image or not (base / image).exists():
                    continue
                rows.append(
                    {
                        "object": obj,
                        "image": str((base / image).relative_to(ROOT)),
                        "mask": str((base / mask).relative_to(ROOT))
                        if mask and anomalous
                        else None,
                        "anomalous": anomalous,
                        "split": split_of(image, anomalous),
                    }
                )
    MANIFEST.write_text("".join(json.dumps(r) + "\n" for r in rows))
    by = {}
    for r in rows:
        by.setdefault(r["split"], 0)
        by[r["split"]] += 1
    objects = sorted({r["object"] for r in rows})
    print(f"{len(rows)} images, {len(objects)} objects {objects}: {by}")
    print(f"-> {MANIFEST.relative_to(ROOT)}")


def prefetch_models() -> None:
    from huggingface_hub import snapshot_download

    for repo in MODELS:
        print(f"downloading {repo} ...")
        snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print("models cached")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true", help="also prefetch Grounding DINO + SAM")
    args = ap.parse_args()
    download()
    manifest(extract())
    if args.models:
        prefetch_models()


if __name__ == "__main__":
    main()
