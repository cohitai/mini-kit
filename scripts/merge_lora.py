"""Merge the agent LoRA into Qwen3-VL-8B and export FP8 for vLLM (Day 5).

vLLM 0.11 cannot serve LoRA adapters on Qwen3-VL (an AssertionError in its LoRA kernel at
startup, with and without CUDA graphs), so the adapter is folded into the BF16 weights and
the result is quantised to FP8 (dynamic, no calibration data), the same format as the stock
model vLLM already serves. vLLM then loads it as a plain model: no LoRA flags, no overhead.

The vision tower and lm_head stay in BF16, as in Qwen's own FP8 build.
Stop vLLM first; the merge runs on the CPU, the FP8 pass on the GPU.
Output: models/<name>-fp8/ (servable), the BF16 merge is deleted unless --keep-bf16.
Usage: uv run --extra train --extra quant python scripts/merge_lora.py \
         [--adapter models/agent-lora] [--out models/agent-lora-fp8]
"""

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# BF16 weights (the FP8 build is for serving, not training). LORA_BASE swaps the base model,
# e.g. Qwen/Qwen3.6-35B-A3B for Day 10 on a rented GPU (scripts/lambda_run.sh).
BASE = os.environ.get("LORA_BASE", "Qwen/Qwen3-VL-8B-Instruct")
IGNORE = ["re:.*lm_head", "re:.*visual.*"]
# Copied verbatim from the base repo: a processor saved by transformers 5 writes
# extra_special_tokens as a list, which the transformers inside vLLM 0.11 cannot read.
PROCESSOR_FILES = [
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "chat_template.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
]


def copy_processor_files(out: Path) -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    for name in PROCESSOR_FILES:
        try:
            shutil.copy(hf_hub_download(BASE, name), out / name)
        except EntryNotFoundError:
            pass


def merge(adapter: Path, out: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    base = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    AutoProcessor.from_pretrained(BASE).save_pretrained(out)  # needed to reload for the FP8 pass
    print(f"merged BF16 -> {out.relative_to(ROOT)}")


def to_fp8(src: Path, out: Path) -> None:
    import torch
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        src, dtype=torch.bfloat16, device_map="auto"
    )
    recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=IGNORE)
    oneshot(model=model, recipe=recipe)
    model.save_pretrained(out, save_compressed=True)
    copy_processor_files(out)
    print(f"FP8 -> {out.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="models/agent-lora")
    ap.add_argument("--out", default="models/agent-lora-fp8")
    ap.add_argument("--keep-bf16", action="store_true")
    args = ap.parse_args()

    adapter, out = ROOT / args.adapter, ROOT / args.out
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"no adapter in {args.adapter} (run `make train-lora`)")
    bf16 = out.with_name(out.name.removesuffix("-fp8") + "-bf16")
    merge(adapter, bf16)
    to_fp8(bf16, out)
    if not args.keep_bf16:
        shutil.rmtree(bf16)
    print(f"serve it: VLM_MODEL=/models/{out.name} docker compose up -d vllm")


if __name__ == "__main__":
    main()
