"""Agent LoRA (Day 5): teach the 8B model the tool-use and citation habits of the teacher.

Trains a QLoRA adapter on data/train/agent_sft.jsonl (`make trajectories`): Qwen3-VL-8B in
4-bit, LoRA on the language model only (the vision tower stays frozen, so screenshot reading
does not change). Loss only on the assistant turns: tool calls and final answers, never the
system prompt, the customer or the tool results (the model should learn how to act, not
memorise orders). Weak kinds are repeated (mixed, escalation, unanswerable).

Screenshot reading is learned in the same adapter (vLLM serves one merged model): every image
in the TRAIN split of data/snapshots (`make snapshots`) becomes an example "image + the
extraction prompt -> the exact JSON", loss on the JSON only. The eval split is never read.
--no-snapshots trains on the agent trajectories alone.

Stop vLLM first: both do not fit on the 4090 (`docker compose stop vllm`).
Output: models/<name>/ (PEFT adapter) + train_log.json.
Usage: uv run --extra train python scripts/train_agent_lora.py [--max-steps 20] [--out models/x]
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any

import tblog

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "train" / "agent_sft.jsonl"
SNAP_DIR = ROOT / "data" / "snapshots"
# BF16 weights (the FP8 build is for serving, not training). LORA_BASE swaps the base model,
# e.g. Qwen/Qwen3.6-35B-A3B for Day 10 on a rented GPU (scripts/lambda_run.sh).
BASE = os.environ.get("LORA_BASE", "Qwen/Qwen3-VL-8B-Instruct")
ASSISTANT = "<|im_start|>assistant\n"
END = "<|im_end|>"
# v3: scenarios x3 (multi-turn was the weak spot, 0.47); escalation 3 -> 2, since v2 handed
# frustrated follow-up questions to a human instead of answering them.
# v4: 27 unanswerable templates (v3: 14) give 72 kept examples instead of 21, so the weight
# stays at 2: x3 would make them ~30% of all rows and risk refusing answerable questions.
REPEAT = {"mixed": 3, "scenario": 3, "escalation": 2, "unanswerable": 2}
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def is_val(example_id: str, share: float = 0.1) -> bool:
    """Deterministic validation split by question id."""
    return int(hashlib.sha256(example_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def prepare_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The chat template wants a string content on every message, also next to tool calls."""
    return [{**m, "content": m.get("content") or ""} for m in messages]


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges of every assistant turn: after its header, up to and with <|im_end|>."""
    spans, pos = [], 0
    while (start := text.find(ASSISTANT, pos)) != -1:
        body = start + len(ASSISTANT)
        end = text.find(END, body)
        end = len(text) if end == -1 else end + len(END)
        spans.append((body, end))
        pos = end
    return spans


def mask_labels(
    input_ids: list[int], offsets: list[tuple[int, int]], spans: list[tuple[int, int]]
) -> list[int]:
    """Labels = input ids inside assistant spans, -100 (ignored) everywhere else."""

    def inside(a: int, b: int) -> bool:
        return b > a and any(s <= a and b <= e for s, e in spans)

    return [tok if inside(a, b) else -100 for tok, (a, b) in zip(input_ids, offsets, strict=True)]


def snapshot_items() -> tuple[list[dict], list[dict]]:
    """(train, val) screenshot examples from the TRAIN split only; val is 10% of it by order."""
    path = SNAP_DIR / "labels.jsonl"
    if not path.exists():
        return [], []
    labels = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    items = []
    for lab in labels:
        if lab["split"] != "train":  # AGENTS.md: never train on the screenshot eval split
            continue
        target = {
            "kind": "screenshot",  # the routing field the extraction prompt asks for (8 Dec on)
            "order_id": lab["order_id"],
            "total": lab["total_shown"],
            "status": lab["status_shown"],
            "purchase_date": lab["purchase_date"],
        }
        items.append(
            {
                "id": lab["order_id"],
                "image": str(SNAP_DIR / lab["file"]),
                "target": json.dumps(target),
            }
        )
    items += product_photo_items()
    return [i for i in items if not is_val(i["id"])], [i for i in items if is_val(i["id"])]


PHOTOS = 120  # product photos next to ~1,000 screenshots: enough to keep the routing skill


def product_photo_items() -> list[dict]:
    """Photos of physical items, answered as the extraction prompt asks (kind product_photo, no
    order fields). Without them, v5 learned screenshots only and stopped routing photos (11 Dec:
    photo routing 1.0 -> 0.0). Only VisA's train-side splits ("clean" intact, "lora" damaged);
    the "test" split is the damage eval and is never trained on."""
    manifest = ROOT / "data" / "damage" / "visa_manifest.jsonl"
    if not manifest.exists():
        return []
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows = sorted((r for r in rows if r["split"] in ("clean", "lora")), key=lambda r: r["image"])
    rows = [r for r in rows if (ROOT / r["image"]).exists()]
    pick = random.Random(11).sample(rows, min(PHOTOS, len(rows)))
    target = json.dumps(
        {"kind": "product_photo", "order_id": None, "total": None, "status": None,
         "purchase_date": None}
    )  # fmt: skip
    return [{"id": r["image"], "image": str(ROOT / r["image"]), "target": target} for r in pick]


def snapshot_features(processor: Any, item: dict, prompt_text: str) -> dict:
    """Tensors for one screenshot example; labels cover only the assistant's JSON."""
    from PIL import Image

    image = Image.open(item["image"]).convert("RGB")
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}
    full = processor.apply_chat_template(
        [user, {"role": "assistant", "content": item["target"]}], tokenize=False
    )
    prompt = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    enc = processor(text=[full], images=[image], return_tensors="pt")
    n_prompt = processor(text=[prompt], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_prompt] = -100
    return {**enc, "labels": labels}


class MixedCollator:
    """Batch size 1: a tokenised text row, or a screenshot processed on the fly."""

    def __init__(self, processor: Any, text_collator: Any, prompt_text: str) -> None:
        self.processor, self.text_collator, self.prompt = processor, text_collator, prompt_text

    def __call__(self, features: list[dict]) -> dict:
        if all("input_ids" in f for f in features):
            return self.text_collator(features)
        if len(features) != 1:
            raise ValueError("screenshot examples need batch size 1")
        return snapshot_features(self.processor, features[0], self.prompt)


def drop_sealed(examples: list[dict]) -> tuple[list[dict], int]:
    """No training example may mention a sealed order or customer (check_leakage.py check 4c:
    2 old synthetic examples did, 20 Dec). Ids only; the sealed answers are never read."""
    sealed = ROOT / "evals" / "sealed" / "real_reviews.jsonl"
    if not sealed.exists():
        return examples, 0
    ids: set[str] = set()
    for line in sealed.read_text().splitlines():
        if line.strip():
            c = json.loads(line)
            ids.update(x for x in (c.get("order_id"), c.get("customer_id")) if x)
    hexid = re.compile(r"\b[0-9a-f]{32}\b")
    keep = [e for e in examples if not (set(hexid.findall(json.dumps(e["messages"]))) & ids)]
    return keep, len(examples) - len(keep)


def build_rows(tokenizer: Any, template: Any, examples: list[dict], max_len: int) -> list[dict]:
    rows, too_long = [], 0
    for ex in examples:
        text = template(prepare_messages(ex["messages"]), tools=ex["tools"], tokenize=False)
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        if len(enc["input_ids"]) > max_len:
            too_long += 1
            continue
        labels = mask_labels(enc["input_ids"], enc["offset_mapping"], assistant_spans(text))
        if all(lab == -100 for lab in labels):
            continue
        rows.append({"input_ids": enc["input_ids"], "labels": labels})
    if too_long:
        print(f"skipped {too_long} examples longer than {max_len} tokens")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/agent-lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="e.g. 20 for a smoke run")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--no-snapshots", action="store_true", help="agent trajectories only")
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="training-run seed (LoRA init, data order); same data, other seed = run-to-run noise",
    )
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    from app.snapshot.extract import _PROMPT as EXTRACT_PROMPT

    if not DATA.exists():
        raise SystemExit("no training data yet: run `make trajectories`")
    examples = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
    examples, dropped = drop_sealed(examples)
    if dropped:
        print(f"dropped {dropped} examples that mention a sealed order or customer id")
    train = [e for e in examples if not is_val(e["id"])]
    val = [e for e in examples if is_val(e["id"])]
    train = [e for e in train for _ in range(REPEAT.get(e["kind"], 1))]
    random.Random(args.seed).shuffle(train)
    print(f"{len(examples)} examples -> {len(train)} training rows (with repeats), {len(val)} val")

    processor = AutoProcessor.from_pretrained(BASE)
    tok = processor.tokenizer
    train_rows = build_rows(tok, processor.apply_chat_template, train, args.max_len)
    val_rows = build_rows(tok, processor.apply_chat_template, val, args.max_len)
    n_loss = sum(sum(lab != -100 for lab in r["labels"]) for r in train_rows)
    print(f"tokenised: {len(train_rows)} train, {len(val_rows)} val; {n_loss} loss tokens")
    snap_train, snap_val = ([], []) if args.no_snapshots else snapshot_items()
    if snap_train:
        train_rows += snap_train
        val_rows += snap_val
        random.Random(args.seed + 1).shuffle(train_rows)
        print(f"screenshots (train split): {len(snap_train)} train, {len(snap_val)} val")

    from transformers import set_seed

    set_seed(42 + args.seed)  # before the LoRA layers are created: their init follows the seed
    model = AutoModelForImageTextToText.from_pretrained(
        BASE,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    out = ROOT / args.out
    accum = 8
    total = (
        args.max_steps if args.max_steps > 0 else math.ceil(len(train_rows) / accum * args.epochs)
    )
    tb = tblog.writer(out.name, vars(args) | {"base": BASE})

    class TbCallback(TrainerCallback):
        """Loss, eval loss, learning rate and grad norm as the Trainer logs them."""

        def on_log(self, _args, state, _control, logs=None, **_kw):
            for k, v in (logs or {}).items():
                tag = k.replace("eval_", "eval/") if k.startswith("eval_") else f"train/{k}"
                if isinstance(v, int | float):
                    tb.scalar(tag, float(v), state.global_step)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out / "checkpoints"),
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, round(0.05 * total)),  # an int: warmup_ratio is gone in v5
            bf16=True,
            optim="paged_adamw_8bit",
            logging_steps=5,
            eval_strategy="epoch" if args.max_steps < 0 else "no",
            save_strategy="no",
            seed=42 + args.seed,
            report_to=[],  # TensorBoard via tblog (TbCallback), one folder per run under runs/
            gradient_checkpointing=True,
            remove_unused_columns=False,  # screenshot rows carry an image path, not tensors
        ),
        train_dataset=train_rows,
        eval_dataset=val_rows or None,
        callbacks=[TbCallback()],
        data_collator=MixedCollator(
            processor,
            DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
            EXTRACT_PROMPT,
        ),
    )
    trainer.train()
    metrics = trainer.evaluate() if val_rows else {}
    model.save_pretrained(out)
    tok.save_pretrained(out)
    log = {"args": vars(args), "base": BASE, "eval": metrics, "history": trainer.state.log_history}
    (out / "train_log.json").write_text(json.dumps(log, indent=1, default=str))
    print(f"adapter -> {out.relative_to(ROOT)}  val loss: {metrics.get('eval_loss')}")


if __name__ == "__main__":
    main()
