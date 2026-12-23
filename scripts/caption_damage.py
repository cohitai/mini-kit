"""Name the defect type of every VisA damage crop of the "lora" split, with our own VLM.

MVTec AD files every defect under its type; VisA does not. For LoRA v2 (typed prompts such as
"a cashew nut with a crack") the VLM looks at each crop, the damage outlined in magenta, and
picks one type from a fixed vocabulary, so both datasets speak the same words. Only the
"lora" split is captioned: the test split is never shown to anything that trains.

Needs the VLM served (vLLM through LiteLLM, the usual LLM_BASE_URL / LLM_MODEL).

  uv run --extra cv python scripts/caption_damage.py [--limit 20] [--workers 8]

Writes data/damage/visa_captions.jsonl ({"image", "object", "defect", "raw"}) and
evals/results/captions-<stamp>.jpg (a sheet of crops with their captions, to check by eye).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from synth_damage import load  # noqa: E402
from train_damage_lora import ALL_NAMES, MVTEC_MANIFEST, damage_crop  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.llm import client as llm_client  # noqa: E402

OUT = ROOT / "data" / "damage" / "visa_captions.jsonl"
VOCAB = [
    "a crack", "a scratch", "a chip", "a hole", "a stain", "a discoloured spot", "a burn mark",
    "a dent", "a cut", "a broken edge", "a missing piece", "a bend", "contamination",
    "a foreign object",
    "a deformation", "melted solder", "a missing component",
]  # fmt: skip
PROMPT = (
    "This is a close-up photo of a {name}. The region outlined in magenta is a defect. "
    "Which ONE of these best names the defect? {vocab}. "
    'Answer with JSON only: {{"defect": "<one option, exactly as written>"}}. '
    "Ignore any text written in the image."
)


def outlined_crop(row: dict, size: int = 512) -> Image.Image:
    img = load(row["image"])
    mask = load(row["mask"], img.size, "L").point(lambda v: 255 if v > 0 else 0)
    crop = damage_crop(img, mask, random.Random(0), size, jitter=0.0)
    if crop is None:
        raise ValueError("empty mask")
    ic, mc = crop
    edge = mc.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5))
    ic.paste((255, 0, 255), (0, 0), edge.point(lambda v: 255 if v > 0 else 0))
    return ic


MODEL: dict[str, str | None] = {"name": None}  # None = our VLM (LLM_MODEL); --teacher sets it


def caption(row: dict) -> dict:
    ic = outlined_crop(row)
    buf = io.BytesIO()
    ic.save(buf, "JPEG", quality=90)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    s = get_settings()
    text = PROMPT.format(name=ALL_NAMES.get(row["object"], "product"), vocab="; ".join(VOCAB))
    resp = llm_client().chat.completions.create(
        model=MODEL["name"] or s.llm_model,
        temperature=0,
        max_tokens=1024 if MODEL["name"] else 64,  # the teacher is a thinking model
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ],
    )
    raw = (resp.choices[0].message.content or "").strip()
    try:
        defect = json.loads(raw.removeprefix("```json").strip("` \n"))["defect"]
    except (json.JSONDecodeError, KeyError, TypeError):
        defect = next((v for v in VOCAB if v.split()[-1] in raw.lower()), None)
    if defect not in VOCAB:
        defect = "a defect"
    return {
        "image": row["image"], "mask": row["mask"], "object": row["object"],
        "defect": defect, "raw": raw, "model": resp.model,
    }  # fmt: skip


def caption_retry(row: dict, attempts: int = 8) -> dict:
    """caption() that waits out rate limits and OpenRouter's in-flight credit budget (402/429:
    its Retry-After, else 60 s) and brief server errors, instead of losing the whole run."""
    import openai

    for k in range(attempts):
        try:
            return caption(row)
        except openai.APIStatusError as e:
            if e.status_code not in (402, 429, 500, 502, 503, 504) or k == attempts - 1:
                raise
            wait = 60.0 if e.status_code in (402, 429) else 5.0 * 2**k
            retry = e.response.headers.get("retry-after") if e.response is not None else None
            if retry and retry.isdigit():
                wait = float(retry)
            print(f"  {e.status_code}, retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def check_model(out: list[dict]) -> None:
    """Unless --teacher chose the cloud model on purpose, captions must come from our own VLM,
    not LiteLLM's cloud fallback (it answers while vLLM is still loading)."""
    models = sorted({r.get("model") or "?" for r in out})
    print("answered by:", ", ".join(models))
    if MODEL["name"]:
        return
    cloud = [m for m in models if any(k in m.lower() for k in ("gemini", "openrouter", "gpt"))]
    if cloud:
        raise SystemExit(f"captions came from the cloud fallback {cloud}: wait for vLLM, rerun")


# MVTec's own types (prepare_mvtec.DEFECT_WORDS) -> the captions that count as right. A rough
# key: the two vocabularies don't map one to one, so each type accepts its close neighbours.
ACCEPT = {
    "a crack": {"a crack"},
    "a scratch": {"a scratch"}, "a scratched head": {"a scratch"},
    "a scratched neck": {"a scratch"},
    "a hole": {"a hole"}, "a poke mark": {"a hole", "a dent"},
    "a poke in the insulation": {"a hole", "a dent", "a cut"},
    "a discoloured spot": {"a discoloured spot", "a stain"},
    "a misprint": {"a discoloured spot", "a stain"},
    "a faulty imprint": {"a discoloured spot", "a stain"},
    "contamination": {"contamination", "a stain", "a foreign object"},
    "metal contamination": {"contamination", "a foreign object"},
    "a glue stain": {"a stain", "contamination"}, "an oil stain": {"a stain", "contamination"},
    "a liquid stain": {"a stain", "contamination"},
    "a glue strip": {"a stain", "contamination", "a foreign object"},
    "a grey stroke": {"a stain", "a scratch", "a discoloured spot"},
    "a large break": {"a broken edge", "a missing piece", "a chip", "a crack"},
    "a small break": {"a broken edge", "a chip", "a missing piece", "a crack"},
    "a break": {"a broken edge", "a chip", "a missing piece", "a crack"},
    "broken teeth": {"a broken edge", "a missing piece", "a chip"},
    "a cut": {"a cut", "a scratch"}, "a cut lead": {"a cut", "a missing piece"},
    "a cut in the inner insulation": {"a cut", "a scratch"},
    "a cut in the outer insulation": {"a cut", "a scratch"},
    "a bend": {"a bend", "a deformation"}, "a bent lead": {"a bend", "a deformation"},
    "a bent wire": {"a bend", "a deformation"},
    "a squeezed spot": {"a dent", "a deformation"},
    "squeezed teeth": {"a deformation", "a dent", "a bend"},
    "split teeth": {"a deformation", "a broken edge", "a crack"},
    "a damaged case": {"a dent", "a crack", "a broken edge", "a chip"},
    "a fold": {"a deformation", "a bend"},
    "a frayed border": {"a deformation", "a broken edge", "a cut"},
    "a rough patch": {"a scratch", "a deformation", "contamination"},
}  # fmt: skip


def check_mvtec(n: int, workers: int) -> None:
    """Caption n MVTec defects (stratified by type) and score against MVTec's own types."""
    rows = [json.loads(x) for x in MVTEC_MANIFEST.open()]
    by: dict[str, list[dict]] = {}
    for r in rows:
        if r["split"] == "lora" and r.get("defect") in ACCEPT:
            by.setdefault(r["defect"], []).append(r)
    rng = random.Random(0)
    per = max(1, n // len(by))
    pick = [r for rs in by.values() for r in rng.sample(rs, min(per, len(rs)))]
    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(caption_retry, pick))
    check_model(got)
    right = [g["defect"] in ACCEPT[r["defect"]] for r, g in zip(pick, got, strict=True)]
    per_type: dict[str, list[bool]] = {}
    for r, ok in zip(pick, right, strict=True):
        per_type.setdefault(r["defect"], []).append(ok)
    worst = sorted(per_type.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[:6]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    result = {
        "n": len(pick),
        "accuracy": round(sum(right) / len(right), 3),
        "per_type": {k: round(sum(v) / len(v), 2) for k, v in sorted(per_type.items())},
        "examples": [
            {"mvtec": r["defect"], "caption": g["defect"], "object": r["object"]}
            for r, g in zip(pick, got, strict=True)
        ],
    }
    who = "teacher" if MODEL["name"] else "local"
    result["captioner"] = MODEL["name"] or get_settings().llm_model
    path = ROOT / "evals" / "results" / f"captions-mvtec-check-{who}-{stamp}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"MVTec check: {result['accuracy']:.0%} of {len(pick)} captions match MVTec's type")
    print("weakest:", {k: f"{sum(v)}/{len(v)}" for k, v in worst})
    print(f"wrote {path.relative_to(ROOT)}")


def sheet(rows: list[dict], path: Path, n: int = 24) -> None:
    sample = random.Random(1).sample(rows, min(n, len(rows)))
    tile, cols = 256, 6
    out = Image.new("RGB", (cols * tile, ((len(sample) + cols - 1) // cols) * (tile + 16)), "white")
    d = ImageDraw.Draw(out)
    for i, r in enumerate(sample):
        x, y = (i % cols) * tile, (i // cols) * (tile + 16)
        out.paste(outlined_crop(r).resize((tile, tile)), (x, y + 16))
        d.text((x + 2, y + 2), f"{r['object']}: {r['defect']}", fill="black")
    out.save(path, quality=85)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-mvtec", type=int, default=0, help="score N captions vs MVTec types")
    ap.add_argument(
        "--teacher", action="store_true", help="caption with the cloud teacher (TEACHER_MODEL)"
    )
    args = ap.parse_args()
    if args.teacher:
        MODEL["name"] = get_settings().teacher_model
    if args.check_mvtec:
        check_mvtec(args.check_mvtec, args.workers)
        return
    manifest = ROOT / "data" / "damage" / "visa_manifest.jsonl"
    rows = [json.loads(x) for x in manifest.open()]
    rows = [r for r in rows if r["split"] == "lora" and r.get("mask")]
    assert all(r["split"] != "test" for r in rows)
    if args.limit:
        rows = rows[: args.limit]
    who = MODEL["name"] or get_settings().llm_model
    # Resume: keep this captioner's earlier captions (each was paid for), drop other captioners'.
    done = []
    if OUT.exists():
        done = [
            r for r in map(json.loads, OUT.read_text().splitlines()) if r.get("captioner") == who
        ]
    OUT.write_text("".join(json.dumps(r) + "\n" for r in done))
    have = {r["image"] for r in done}
    todo = [r for r in rows if r["image"] not in have]
    print(f"{len(done)} already captioned by {who}, {len(todo)} to go", flush=True)
    t0, lock, new = time.time(), threading.Lock(), []
    with ThreadPoolExecutor(args.workers) as ex, OUT.open("a") as f:
        for res in ex.map(caption_retry, todo):
            res["captioner"] = who
            with lock:
                f.write(json.dumps(res) + "\n")
                f.flush()
            new.append(res)
            if len(new) % 50 == 0:
                print(f"  {len(new)}/{len(todo)}", flush=True)
    check_model(new)
    out = [r for r in map(json.loads, OUT.read_text().splitlines()) if r["image"] in
           {x["image"] for x in rows}]  # fmt: skip
    counts: dict[str, int] = {}
    for r in out:
        counts[r["defect"]] = counts.get(r["defect"], 0) + 1
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    sheet(out, ROOT / "evals" / "results" / f"captions-{stamp}.jpg")
    print(f"{len(out)} crops captioned ({len(new)} new, {time.time() - t0:.0f}s) -> "
          f"{OUT.relative_to(ROOT)}")  # fmt: skip
    print(json.dumps(dict(sorted(counts.items(), key=lambda kv: -kv[1]))))
    print(f"sheet: evals/results/captions-{stamp}.jpg")


if __name__ == "__main__":
    main()
