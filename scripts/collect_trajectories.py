"""Teacher trajectories for the agent LoRA (Day 5): run the agent loop with the cloud model.

Reads data/train/questions.jsonl (`make train-questions`), runs every question through the
real agent loop with TEACHER_MODEL (default: LiteLLM's minifin-fallback route), scores each
run with the eval's own checks, and keeps only the ones that pass. A scenario ("turns") is
run turn by turn with the conversation so far, like the eval; every turn that passes is one
example, its history included. Each kept run is one
chat-format example: system prompt, user, assistant tool calls, tool results, final answer,
plus the tool schemas, the layout TRL/Unsloth SFT expects.

Output: data/train/agent_sft.jsonl and a summary per kind.
Usage: uv run --extra rag python scripts/collect_trajectories.py [--limit N]
       ... --kinds unanswerable --append   # redo one kind, keep the other examples
       ... --questions data/train/real_questions.jsonl --kinds 'train_real_*' --append --workers 4
A question with "as_of" (real review messages, scripts/make_real_train.py) runs with the order
as it was on that day, like the sealed eval. Kept runs are also written to <output>.partial as
they come, so a crashed or cut-off run continues with --resume.
"""

import argparse
import collections
import fnmatch
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import realval  # the real-review validation quarter is never trained on
from openai import APIConnectionError
from run_eval import score, through_restarts  # the eval's checks decide what counts

from app import gate
from app.agent.loop import run_agent
from app.agent.tools import TOOL_SCHEMAS
from app.config import get_settings
from app.tools.sql import AS_OF_OVERRIDE

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "data" / "train" / "questions.jsonl"
OUT = ROOT / "data" / "train" / "agent_sft.jsonl"


def clean(message: dict[str, Any]) -> dict[str, Any]:
    """Keep only the OpenAI chat fields; drop provider extras (reasoning, ids of the gateway)."""
    out: dict[str, Any] = {"role": message["role"]}
    if message.get("content") is not None:
        out["content"] = message["content"]
    if message.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                },
            }
            for tc in message["tool_calls"]
        ]
    if message.get("tool_call_id"):
        out["tool_call_id"] = message["tool_call_id"]
    return out


@contextmanager
def as_of(q: dict[str, Any]):
    """The order as it was on the question's day ("as_of"), as the sealed eval replays it."""
    token = AS_OF_OVERRIDE.set(date.fromisoformat(q["as_of"]) if q.get("as_of") else None)
    try:
        yield
    finally:
        AS_OF_OVERRIDE.reset(token)


def run_all(q: dict[str, Any], model: str) -> list[tuple[str, bool, Any]]:
    with as_of(q):
        return list(run_question(q, model))


def run_question(q: dict[str, Any], model: str):
    """Yield (example id, passed, result) per turn: one for a question, one per scenario turn."""
    if q.get("gate"):  # behind the order gate, exactly as the eval and /chat run it
        opened = gate.Opened(q["order_id"], q["customer_id"], gate.short_code(q["order_id"]))
        res = run_agent(
            q["question"],
            customer_id=q["customer_id"],
            model=model,
            note=gate.agent_note(opened),
            tools_off=gate.GATED_TOOLS_OFF,
            pinned_order=opened.order_id,
        )
        ok = score(q, res)["resolved"] and "list_customer_orders" not in {
            c.name for c in res.tool_calls
        }
        yield q["id"], ok and not res.handoff_guard, res
        return
    if "turns" not in q:
        res = run_agent(q["question"], customer_id=q["customer_id"], model=model)
        # A guarded run's messages hold the promise without the tool call: never a good example.
        yield q["id"], score(q, res)["resolved"] and not res.handoff_guard, res
        return
    history: list[dict[str, Any]] = []
    for n, turn in enumerate(q["turns"]):
        res = run_agent(turn["user"], customer_id=q["customer_id"], history=history, model=model)
        case = {"id": q["id"], "kind": q["kind"], **turn}
        yield f"{q['id']}-t{n}", score(case, res)["resolved"] and not res.handoff_guard, res
        history += [
            {"role": "user", "content": turn["user"]},
            {"role": "assistant", "content": res.answer},
        ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kinds", default="", help="comma-separated kinds, * allowed (default: all)")
    ap.add_argument("--append", action="store_true", help="replace only those kinds in the output")
    ap.add_argument("--questions", default=str(QUESTIONS), help="questions file (jsonl)")
    ap.add_argument("--workers", type=int, default=1, help="questions run in parallel")
    ap.add_argument("--resume", action="store_true", help="skip questions in <output>.partial")
    ap.add_argument(
        "--new-only",
        action="store_true",
        help="with --append: keep the examples already in the output and run only questions that "
        "have none (v8 adds to v7's data instead of paying the teacher for it all again)",
    )
    args = ap.parse_args()
    kinds = [k for k in args.kinds.split(",") if k]

    def wanted(kind: str) -> bool:
        return not kinds or any(fnmatch.fnmatch(kind, k) for k in kinds)

    src = Path(args.questions)
    if not src.exists():
        raise SystemExit(f"no questions at {src}: run `make train-questions`")
    questions = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    questions = [q for q in questions if wanted(q["kind"])]
    held = [q for q in questions if q.get("review_id") and realval.is_val(q["review_id"])]
    if held:  # the real-review validation quarter is never trained on (scripts/realval.py)
        questions = [q for q in questions if q not in held]
        print(f"{len(held)} real-review questions held out for validation (make eval-realval)")
    questions = questions[: args.limit] if args.limit else questions
    teacher = get_settings().teacher_model

    partial = OUT.with_suffix(".jsonl.partial")
    kept: list[dict[str, Any]] = []
    tried: set[str] = set()
    if args.resume and partial.exists():
        for line in partial.read_text().splitlines():
            r = json.loads(line)
            tried.add(r["question_id"])
            if r.get("example"):
                kept.append(r["example"])
        print(f"resuming: {len(tried)} questions already run, {len(kept)} examples kept")
    elif partial.exists():
        partial.unlink()
    if args.new_only and OUT.exists():
        old_ex = [json.loads(line) for line in OUT.read_text().splitlines() if line.strip()]
        have = {e["id"] for e in old_ex}

        def has(qid: str) -> bool:
            return any(i == qid or i.startswith(qid + "-") for i in have)

        done_q = {q["id"] for q in questions if has(q["id"])}
        kept += [
            e
            for e in old_ex
            if wanted(e["kind"])
            and any(e["id"] == d or e["id"].startswith(d + "-") for d in done_q)
        ]
        tried |= done_q
        print(f"new only: {len(done_q)} questions already have examples ({len(kept)} kept as is)")
    todo = [q for q in questions if q["id"] not in tried]
    tally: collections.Counter = collections.Counter()
    lock = threading.Lock()

    def one(q: dict[str, Any]) -> None:
        try:
            runs = through_restarts(run_all, q, teacher)
        except APIConnectionError:
            raise SystemExit("no LLM gateway (is `make up` running?)") from None
        except Exception as e:  # one bad question must not end a long run
            print(f"  {q['id']}: {type(e).__name__}: {e}"[:200])
            runs = []
        with lock:
            lines = []
            for ex_id, ok, res in runs:
                tally[(q["kind"], ok)] += 1
                ex = None
                if ok:
                    ex = {
                        "id": ex_id,
                        "kind": q["kind"],
                        "messages": [clean(m) for m in res.messages],
                        "tools": TOOL_SCHEMAS,
                    }
                    kept.append(ex)
                lines.append(json.dumps({"question_id": q["id"], "example": ex}))
            if not runs:
                lines.append(json.dumps({"question_id": q["id"], "example": None}))
            with partial.open("a") as f:
                f.write("".join(x + "\n" for x in lines))
            tried.add(q["id"])
            if len(tried) % 25 == 0:
                print(f"{len(tried)}/{len(questions)} done, {len(kept)} kept", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(one, todo))

    new = len(kept)
    if args.append and OUT.exists():
        old = [json.loads(line) for line in OUT.read_text().splitlines() if line.strip()]
        ran = {q["kind"] for q in questions}
        kept = [r for r in old if not (wanted(r["kind"]) or r["kind"] in ran)] + kept
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    partial.unlink(missing_ok=True)
    print(f"teacher {teacher}: kept {new} of {len(questions)}; {len(kept)} examples in {OUT.name}")
    for kind in sorted({k for k, _ in tally}):
        good, bad = tally[(kind, True)], tally[(kind, False)]
        print(f"  {kind:<22} kept {good:>3} / {good + bad}")


if __name__ == "__main__":
    main()
