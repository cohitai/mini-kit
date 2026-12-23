"""MVTec AD as a second source of real damage: defect crops with types, for the damage library.

MVTec AD (Bergmann et al., CVPR 2019 / IJCV 2021; CC BY-NC-SA 4.0, attribution in the README):
15 product and texture types; every defect sits in a folder named after its type (crack,
scratch, hole, contamination...) with a pixel mask. Used only to TEACH generators (LoRA,
copy-paste sources); the real test set stays VisA's "test" split, so nothing leaks.

  uv run python scripts/prepare_mvtec.py  # needs data/damage/mvtec/mvtec_anomaly_detection.tar.xz

Writes data/damage/mvtec_manifest.jsonl, rows like the VisA manifest plus "defect":
  {"object", "image", "mask", "anomalous", "split": "lora" | "clean", "defect", "source": "mvtec"}
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "damage" / "mvtec"
TAR = BASE / "mvtec_anomaly_detection.tar.xz"
MANIFEST = ROOT / "data" / "damage" / "mvtec_manifest.jsonl"

# Folder names -> words a prompt can use. Unlisted names: underscores become spaces.
DEFECT_WORDS = {
    "broken_large": "a large break",
    "broken_small": "a small break",
    "broken_teeth": "broken teeth",
    "contamination": "contamination",
    "crack": "a crack",
    "cut": "a cut",
    "cut_inner_insulation": "a cut in the inner insulation",
    "cut_outer_insulation": "a cut in the outer insulation",
    "faulty_imprint": "a faulty imprint",
    "hole": "a hole",
    "poke": "a poke mark",
    "poke_insulation": "a poke in the insulation",
    "print": "a misprint",
    "scratch": "a scratch",
    "scratch_head": "a scratched head",
    "scratch_neck": "a scratched neck",
    "squeeze": "a squeezed spot",
    "thread": "a loose thread",
    "color": "a discoloured spot",
    "glue": "a glue stain",
    "glue_strip": "a glue strip",
    "oil": "an oil stain",
    "rough": "a rough patch",
    "fold": "a fold",
    "gray_stroke": "a grey stroke",
    "liquid": "a liquid stain",
    "manipulated_front": "a damaged front",
    "metal_contamination": "metal contamination",
    "split_wire": "a split wire",
    "fabric_border": "a frayed border",
    "fabric_interior": "a fabric defect",
    "bent": "a bend",
    "bent_lead": "a bent lead",
    "bent_wire": "a bent wire",
    "cable_swap": "swapped cables",
    "combined": "several defects",
    "damaged_case": "a damaged case",
    "defective": "a defect",
    "flip": "a flipped part",
    "misplaced": "a misplaced part",
    "missing_cable": "a missing cable",
    "missing_wire": "a missing wire",
    "pill_type": "the wrong pill type",
    "cut_lead": "a cut lead",
    "thread_side": "a damaged thread on the side",
    "thread_top": "a damaged thread at the tip",
    "split_teeth": "split teeth",
    "squeezed_teeth": "squeezed teeth",
    "broken": "a break",
}
# Defects that are about assembly, not damage a customer would photograph: skipped.
NOT_DAMAGE = {"cable_swap", "flip", "misplaced", "missing_cable", "missing_wire", "pill_type"}

NAMES = {
    "bottle": "glass bottle",
    "cable": "electrical cable",
    "capsule": "medicine capsule",
    "carpet": "carpet",
    "grid": "metal grid",
    "hazelnut": "hazelnut",
    "leather": "leather surface",
    "metal_nut": "metal nut",
    "pill": "white pill",
    "screw": "metal screw",
    "tile": "ceramic tile",
    "toothbrush": "toothbrush",
    "transistor": "transistor",
    "wood": "wooden surface",
    "zipper": "zipper",
}


def defect_words(folder: str) -> str:
    return DEFECT_WORDS.get(folder, "a " + folder.replace("_", " "))


def extract() -> Path:
    if not any(BASE.glob("*/ground_truth")):
        if not TAR.exists():
            raise SystemExit(f"download MVTec AD first: {TAR.relative_to(ROOT)}")
        print("extracting (a few minutes)...")
        with tarfile.open(TAR) as t:
            t.extractall(BASE, filter="data")
    hits = sorted(BASE.rglob("ground_truth"))
    if not hits:
        raise SystemExit(f"no */ground_truth under {BASE}: unexpected archive layout")
    return hits[0].parent.parent


def manifest(base: Path) -> list[dict]:
    rows = []
    for obj_dir in sorted(p for p in base.iterdir() if (p / "ground_truth").is_dir()):
        obj = obj_dir.name
        for img in sorted((obj_dir / "train" / "good").glob("*.png")):
            rows.append(
                {"object": obj, "image": str(img.relative_to(ROOT)), "mask": None,
                 "anomalous": False, "split": "clean", "defect": None, "source": "mvtec"}
            )  # fmt: skip
        for d in sorted(p for p in (obj_dir / "test").iterdir() if p.is_dir() and p.name != "good"):
            if d.name in NOT_DAMAGE:
                continue
            for img in sorted(d.glob("*.png")):
                mask = obj_dir / "ground_truth" / d.name / f"{img.stem}_mask.png"
                if not mask.exists():
                    continue
                rows.append(
                    {"object": obj, "image": str(img.relative_to(ROOT)),
                     "mask": str(mask.relative_to(ROOT)), "anomalous": True, "split": "lora",
                     "defect": defect_words(d.name), "source": "mvtec"}
                )  # fmt: skip
    return rows


def main() -> None:
    rows = manifest(extract())
    MANIFEST.write_text("".join(json.dumps(r) + "\n" for r in rows))
    lora = [r for r in rows if r["split"] == "lora"]
    by_defect: dict[str, int] = {}
    for r in lora:
        by_defect[r["defect"]] = by_defect.get(r["defect"], 0) + 1
    objects = sorted({r["object"] for r in rows})
    print(f"{len(lora)} defects, {len(rows) - len(lora)} intact, {len(objects)} objects")
    print("defect types:", dict(sorted(by_defect.items(), key=lambda kv: -kv[1])))
    print(f"-> {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
