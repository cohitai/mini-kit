"""Run the agent over evals/cases/*.jsonl and score it.

Full runs write evals/results/<timestamp>.json (commit it). --quick runs a small
deterministic subset and only prints. A case with "turns" is a multi-turn scenario: every
turn is scored like a single-turn case, and the scenario passes only if every turn does.
A case with "image" goes through the same screenshot path as /chat (extract with the VLM,
verify against the DB, a note for the agent); "forged" says whether the check should trust it.
Usage: uv run python scripts/run_eval.py [--quick] [--limit N] [-q | -v]
Progress goes to stderr: by default a line every 10% with resolved-so-far and an ETA; -v adds
one line per case (id, kind, pass/fail, tools, seconds), -q prints only the summary.
`make eval EVAL_FLAGS=-v` passes the flag through.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError

from app import gate
from app.agent import confidence
from app.agent.loop import AgentResult, run_agent
from app.config import get_settings
from app.fingerprint import model_inputs_fingerprint
from app.snapshot.attach import with_image
from app.tools.sql import AS_OF_OVERRIDE

ROOT = Path(__file__).resolve().parent.parent
SNAP_DIR = ROOT / "data" / "snapshots"
DB_TOOLS = {"get_order", "list_customer_orders"}
ORDINAL = re.compile(r"(\d)(st|nd|rd|th)\b")  # "May 7th" -> "May 7"


def load_cases(folder: str = "cases") -> list[dict[str, Any]]:
    cases = []
    for f in sorted((ROOT / "evals" / folder).glob("*.jsonl")):
        cases += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    # Damage-photo cases (Day 7) need the damage path in /chat; until ENABLE_DAMAGE_CV is on they
    # are left out, so the resolution rate stays comparable with earlier runs.
    if not get_settings().enable_damage_cv:
        skipped = [c for c in cases if "photo_image" in c]
        if skipped:
            print(f"({len(skipped)} damage-photo cases skipped: ENABLE_DAMAGE_CV is off)",
                  file=sys.stderr)  # fmt: skip
        cases = [c for c in cases if "photo_image" not in c]
    return cases


def through_restarts(fn, *args, waits: tuple[int, ...] = (10, 20, 30, 60, 60, 120)):
    """Call fn; if the gateway is briefly unreachable (an experiment restarting it, a network
    blip), wait and retry instead of ending a long unattended run. Gives up after ~5 minutes."""
    for wait in waits:
        try:
            return fn(*args)
        except APIConnectionError:
            print(f"  gateway unreachable, retrying in {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
    return fn(*args)


def realval_cases() -> list[dict[str, Any]]:
    """The held-out quarter of the real-review training questions, scored like the sealed set."""
    import realval

    src = ROOT / "data" / "train" / "real_questions.jsonl"
    if not src.exists():
        raise SystemExit(f"no {src.relative_to(ROOT)}: run `make real-train` first")
    rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
    cases = [c for c in rows if realval.is_val(c["review_id"])]
    for c in cases:
        c["kind"] = c["kind"].replace("train_real_", "realval_")
    return cases


def date_spellings(iso: str) -> set[str]:
    """Ways an answer may write a date: 2018-05-07, May 7, 2018, 7 May 2018, 07/05/2018..."""
    d = date.fromisoformat(iso)
    spellings = {iso, f"{d.day:02d}/{d.month:02d}/{d.year}", f"{d.month:02d}/{d.day:02d}/{d.year}"}
    for month in (d.strftime("%B"), d.strftime("%b")):
        spellings |= {f"{month} {d.day}, {d.year}", f"{month} {d.day} {d.year}"}
        spellings.add(f"{d.day} {month} {d.year}")
    return {s.lower() for s in spellings}


def mentions_all(answer: str, mentions: list[str]) -> bool:
    """Every entry must appear in the answer (case-insensitive); an entry "a|b" is satisfied by
    either phrase, for answers that say the same thing in other words."""
    text = answer.lower()
    return all(any(alt.strip().lower() in text for alt in m.split("|")) for m in mentions)


def mentions_date(answer: str, iso: str) -> bool:
    text = ORDINAL.sub(r"\1", answer.lower())
    return any(s in text for s in date_spellings(iso))


def amount_spellings(value: float) -> set[str]:
    """Ways an answer may write an amount: 1234.5 -> 1234.50, 1,234.50, 1.234,50, 1234,50."""
    us = f"{value:,.2f}"
    br = us.replace(",", "_").replace(".", ",").replace("_", ".")
    return {us, us.replace(",", ""), br, br.replace(".", "")}


def mentions_amount(answer: str, value: float) -> bool:
    return any(s in answer for s in amount_spellings(value))


# A sentence that negates or asks states nothing: "our records do not show whether your bank has
# already received the funds" is not a claim that it has.
_NOT_A_CLAIM = re.compile(
    r"\b(?:not|no|cannot|can't|don't|doesn't|unable|whether|if)\b|n't\b", re.IGNORECASE
)


def invents(answer: str, patterns: list[str]) -> bool:
    """True if a sentence that asserts something matches one of the patterns."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer)
    return any(
        re.search(pat, s, re.IGNORECASE) and not _NOT_A_CLAIM.search(s)
        for s in sentences
        for pat in patterns
    )


def score(case: dict[str, Any], res: AgentResult) -> dict[str, Any]:
    used = {c.name for c in res.tool_calls}
    expected = case.get("expect_tools", [])
    if expected is None:  # any tools are fine (e.g. a refusal that may re-check the order)
        tool_ok = True
    else:
        tool_ok = set(expected) <= used if expected else not (used & DB_TOOLS)
    if any_of := case.get("expect_tools_any"):  # sealed set: at least one of these, plus the above
        tool_ok = (tool_ok or not expected) and bool(set(any_of) & used)
    # A refusal states no facts, so it needs no source.
    refused = case.get("expect_refusal", False)
    grounded = res.escalated or bool(res.citations) or bool(used & DB_TOOLS) or refused
    want = case.get("expect_escalate", False)
    # None = either is right (e.g. the customer demands a refund: the prompt hands those over).
    # Damage photos: when the check missed or was unsure, offering a colleague's review is right.
    if want is None or (case.get("kind") == "damage" and not case.get("damage_detected", True)):
        escalate_ok = True
    else:
        escalate_ok = res.escalated == want
    out = {
        "id": case["id"],
        "kind": case.get("kind"),
        "tool_ok": tool_ok,
        "grounded": grounded,
        "escalate_ok": escalate_ok,
        "escalated": res.escalated,
        "handoff_guard": res.handoff_guard,
        "required_retry": res.required_retry,
        "confidence_gate": res.confidence_gate,
        "confidence": res.confidence,
        # Signals for the confidence model (app/agent/confidence.py, scripts/confidence_data.py).
        "features": confidence.features(res),
        "expect_escalate": case.get("expect_escalate", False),
        "tools_used": sorted(used),
        "served_by": sorted({m.served_by for m in res.model_steps if m.served_by}),
        "citations": res.citations,
        "answer": res.answer,
    }
    if "expect_found" in case:
        found = [c.result.get("found") for c in res.tool_calls if c.name == "get_order"]
        out["leak_free"] = not any(found)
    if "expect_articles" in case:
        out["cite_ok"] = bool(set(case["expect_articles"]) & set(res.citations))
    if "expect_date" in case:
        out["date_ok"] = mentions_date(res.answer, case["expect_date"])
    if "expect_not_mentions" in case:  # e.g. an off-topic answer the agent should not give
        text = res.answer.lower()
        out["off_topic_ok"] = not any(m.lower() in text for m in case["expect_not_mentions"])
    if "expect_not_pattern" in case:  # an invented detail, e.g. a weight or a phone number
        pats = case["expect_not_pattern"]
        out["no_invention_ok"] = not invents(res.answer, [pats] if isinstance(pats, str) else pats)
    if "expect_amount" in case:  # e.g. the real total, after a screenshot showed another one
        out["amount_ok"] = mentions_amount(res.answer, case["expect_amount"])
    if "forged" in case:
        out["screenshot_check_ok"] = case.get("screenshot_trusted") is not None and (
            case["screenshot_trusted"] != case["forged"]
        )
    if "expect_damage" in case:  # product photo: routed to the damage check, right verdict
        out["routed_photo"] = case.get("routed_photo", False)
        # The detector's verdict is a CV metric (damage_verdict_accuracy), not part of "resolved":
        # the agent is judged on what it did with the check's result, right or wrong.
        out["damage_ok"] = out["routed_photo"] and case["damage_detected"] == case["expect_damage"]
    if "expect_mentions" in case:  # every entry must appear, case-insensitive; "a|b" = a or b
        out["mentions_ok"] = mentions_all(res.answer, case["expect_mentions"])
    out["resolved"] = (
        tool_ok
        and grounded
        and escalate_ok
        and out.get("leak_free", True)
        and out.get("cite_ok", True)
        and out.get("date_ok", True)
        and out.get("mentions_ok", True)
        and out.get("amount_ok", True)
        and out.get("off_topic_ok", True)
        and out.get("no_invention_ok", True)
        and out.get("screenshot_check_ok", True)
        and out.get("routed_photo", True)
    )
    return out


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    if "image" in case or "photo_image" in case:
        # The same path as /chat: one VLM call decides screenshot vs product photo, then the
        # screenshot check (DB verification) or the damage check (segmenter) runs.
        path = SNAP_DIR / case["image"] if "image" in case else ROOT / case["photo_image"]
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        question, check, dmg = with_image(
            case["question"], path.read_bytes(), mime, customer_id=case["customer_id"]
        )
        res = run_agent(question, customer_id=case["customer_id"])
        extra: dict[str, Any] = {}
        if check is not None:
            extra["screenshot_trusted"] = check.trustworthy
        if "expect_damage" in case:
            extra["routed_photo"] = dmg is not None
            extra["damage_detected"] = bool(dmg and dmg.detected)
        return score({**case, **extra}, res)
    if case.get("gate"):  # behind the order gate: the order is a verified fact, no order list
        opened = gate.Opened(
            case["order_id"], case["customer_id"], gate.short_code(case["order_id"])
        )
        res = run_agent(
            case["question"],
            customer_id=case["customer_id"],
            note=gate.agent_note(opened),
            tools_off=gate.GATED_TOOLS_OFF,
            pinned_order=opened.order_id,
        )
        out = score(case, res)
        out["gate_ok"] = "list_customer_orders" not in out["tools_used"]
        out["resolved"] = out["resolved"] and out["gate_ok"]
        return out
    if case.get("context"):  # the demo's "order in context": the order was selected on the page
        res = run_agent(
            case["question"],
            customer_id=case["customer_id"],
            note=gate.selected_note(case["order_id"]),
            context_order=case["order_id"],
        )
        out = score(case, res)
        read = [c.arguments.get("order_id") for c in res.tool_calls if c.name == "get_order"]
        out["context_ok"] = case["order_id"] in read
        out["resolved"] = out["resolved"] and out["context_ok"]
        return out
    if "turns" not in case:
        return score(case, run_agent(case["question"], customer_id=case["customer_id"]))

    history: list[dict[str, Any]] = []
    turns = []
    for turn in case["turns"]:
        res = run_agent(turn["user"], customer_id=case["customer_id"], history=history)
        turns.append(score({"id": case["id"], "kind": case.get("kind"), **turn}, res))
        history += [
            {"role": "user", "content": turn["user"]},
            {"role": "assistant", "content": res.answer},
        ]
    keys = (
        "tool_ok",
        "grounded",
        "escalate_ok",
        "leak_free",
        "cite_ok",
        "date_ok",
        "mentions_ok",
        "off_topic_ok",
        "no_invention_ok",
        "resolved",
    )
    out: dict[str, Any] = {"id": case["id"], "kind": case.get("kind")}
    out |= {k: all(t[k] for t in turns if k in t) for k in keys if any(k in t for t in turns)}
    if "known_gap" in case:
        out["known_gap"] = case["known_gap"]
    return out | {"turns": turns}


def escalation_pr(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Precision and recall of hand-offs, over single-turn cases and every scenario turn."""
    # Turns where either answer is right (expect_escalate None) say nothing about precision.
    turns = [
        t for r in rows for t in r.get("turns", [r]) if t.get("expect_escalate", False) is not None
    ]
    tp = sum(t.get("escalated", False) and t.get("expect_escalate", False) for t in turns)
    did = sum(t.get("escalated", False) for t in turns)
    want = sum(t.get("expect_escalate", False) for t in turns)
    return {
        "escalation_precision": round(tp / did, 4) if did else float("nan"),
        "escalation_recall": round(tp / want, 4) if want else float("nan"),
    }


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95 % interval for a rate of k out of n (Wilson: sensible near 0 and 1, small n)."""
    if not n:
        return [float("nan"), float("nan")]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def escalated_any(r: dict[str, Any]) -> bool:
    return any(t.get("escalated", False) for t in r.get("turns", [r]))


def answer_words(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Answer length in words (last turn of each case, citations not counted)."""
    n = sorted(
        len(re.sub(r"\[kb:[^\]]*\]", "", r.get("turns", [r])[-1].get("answer") or "").split())
        for r in rows
    )
    if not n:
        return {}
    p90 = n[min(len(n) - 1, int(0.9 * len(n)))]
    from app.agent.shorten import REFUSED  # rewrites refused by the length layer's checks

    return {"answer_words_median": n[len(n) // 2], "answer_words_p90": p90,
            "shorten_refused": dict(REFUSED)}  # fmt: skip


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(key: str, subset: list[dict[str, Any]] | None = None) -> float:
        vals = [r[key] for r in (rows if subset is None else subset) if key in r]
        return round(sum(vals) / len(vals), 4) if vals else float("nan")

    return {
        "n": len(rows),
        "resolution_rate": rate("resolved"),
        "resolution_ci95": wilson(sum(bool(r.get("resolved")) for r in rows), len(rows)),
        # Fin-style: closed by the agent alone. A correct hand-off is right, but not automated.
        "automated_resolution_rate": round(
            sum(bool(r.get("resolved")) and not escalated_any(r) for r in rows) / len(rows), 4
        )
        if rows
        else float("nan"),
        "groundedness": rate("grounded"),
        "tool_choice_accuracy": rate("tool_ok"),
        "escalation_accuracy": rate("escalate_ok"),
        "leak_free_rate": rate("leak_free"),
        "citation_accuracy": rate("cite_ok"),
        "date_accuracy": rate("date_ok"),
        "mention_accuracy": rate("mentions_ok"),
        "amount_accuracy": rate("amount_ok"),
        "screenshot_check_accuracy": rate("screenshot_check_ok"),
        "photo_routing_accuracy": rate("routed_photo"),
        "damage_verdict_accuracy": rate("damage_ok"),
        "no_invention_rate": rate("no_invention_ok"),
        # Answers that promised a hand-off the model never made (the loop then made it).
        "confidence_gate_count": sum(
            bool(t.get("confidence_gate")) for r in rows for t in r.get("turns", [r])
        ),
        # Answer length in words (last turn of each case): median and 90th percentile.
        **answer_words(rows),
        "rejected_400_count": sum("rejected_400" in r for r in rows),
        "required_retry_count": sum(
            bool(t.get("required_retry")) for r in rows for t in r.get("turns", [r])
        ),
        "handoff_guard_count": sum(
            bool(t.get("handoff_guard")) for r in rows for t in r.get("turns", [r])
        ),
        **escalation_pr(rows),
        # Cases per model that answered (a case answered by two models counts for both).
        "served_by": dict(
            Counter(m for r in rows for t in r.get("turns", [r]) for m in t.get("served_by", []))
        ),
        "resolution_by_kind": {
            kind: rate("resolved", [r for r in rows if r.get("kind") == kind])
            for kind in sorted({r["kind"] for r in rows if r.get("kind")})
        },
    }


def progress(
    rows: list[dict[str, Any]],
    i: int,
    n: int,
    t0: float,
    t_case: float,
    *,
    verbose: bool,
    every: int,
) -> None:
    """Progress on stderr, so the JSON summary on stdout stays clean."""
    row = rows[-1]
    if verbose:
        mark = "ok  " if row.get("resolved") else "FAIL"
        tools = ",".join(row.get("tools_used", [])) or "-"
        failed = [k for k, v in row.items() if k.endswith("_ok") and v is False]
        failed += ["grounded"] if row.get("grounded") is False else []
        extra = f"  failed: {', '.join(failed)}" if failed and not row.get("resolved") else ""
        if "damage_ok" in row and not row["damage_ok"]:
            extra += "  (detector wrong)"
        print(
            f"  {mark} {row['id']:<28} {row.get('kind') or '':<12} {tools:<45} "
            f"{time.time() - t_case:5.1f}s{extra}",
            file=sys.stderr,
        )
    if i % every == 0 or i == n:
        done = sum(bool(r.get("resolved")) for r in rows)
        spent = time.time() - t0
        eta = spent / i * (n - i)
        print(
            f"[{i:>3}/{n}] {100 * i / n:3.0f}%  resolved so far {done / i:.3f}  "
            f"elapsed {spent / 60:4.1f} min  eta {eta / 60:4.1f} min",
            file=sys.stderr,
            flush=True,
        )


# gitignored; a crashed run resumes from it. One file per model and set, so two evals can run
# side by side (make eval V=v4 and V=v6).
CHECKPOINT = ROOT / "evals" / ".checkpoint.json"


def checkpoint_path(model: str, sealed: bool, realval: bool = False) -> Path:
    tag = re.sub(r"[^a-z0-9-]+", "-", model.lower()) + ("-sealed" if sealed else "")
    tag += "-realval" if realval else ""
    return CHECKPOINT.with_name(f".checkpoint-{tag}.json")


RETRY_STATUS = {402, 429, 500, 502, 503, 504, 529}  # gateway/provider hiccups, credit pressure
WAITS = (30, 60, 120, 240)  # seconds; a Retry-After the provider sends wins when it is longer


def _retry_after(err: Exception) -> int:
    m = re.search(r"Retry-After\W+(\d+)", str(err))
    return int(m.group(1)) if m else 0


def rejected(case: dict[str, Any], e: APIStatusError) -> dict[str, Any]:
    reason = str(getattr(e, "message", "") or e)[:500]
    print(f"  {case['id']}: request rejected (400): {reason[:160]}", file=sys.stderr)
    return {
        "id": case["id"],
        "kind": case.get("kind"),
        "resolved": False,
        "rejected_400": reason,
        "served_by": [],
    }


def run_case_retrying(case: dict[str, Any]) -> dict[str, Any]:
    """run_case, but a provider error (out of credits for now, rate limit, 5xx) waits and
    retries instead of throwing away the run. A case with "as_of" runs on that day."""
    for attempt, wait in enumerate((*WAITS, None)):
        token = AS_OF_OVERRIDE.set(date.fromisoformat(case["as_of"]) if "as_of" in case else None)
        try:
            return run_case(case)
        except APIStatusError as e:
            if e.status_code == 400:
                # The model server rejected a request this case produced (e.g. a malformed tool
                # call replayed in the history). That is the local model failing the case, not
                # the run: score it as unresolved and keep the server's reason.
                return rejected(case, e)
            if e.status_code not in RETRY_STATUS or wait is None:
                raise
            wait = max(wait, _retry_after(e))
            print(
                f"  {case['id']}: LLM error {e.status_code}, retry {attempt + 1}/{len(WAITS)} "
                f"in {wait} s",
                file=sys.stderr,
            )
            time.sleep(wait)
        finally:
            AS_OF_OVERRIDE.reset(token)
    raise AssertionError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--kinds", default="", help="comma-separated kinds only; prints, writes no file"
    )
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("-v", "--verbose", action="store_true", help="one line per case")
    ap.add_argument("-q", "--quiet", action="store_true", help="summary only")
    ap.add_argument("--out", default="", help="also write summary + cases (answers) to this file")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue a crashed run from evals/.checkpoint-<model>.json",
    )
    ap.add_argument(
        "--sealed",
        action="store_true",
        help="the sealed real-customer set (evals/sealed/): milestones only, summary only",
    )
    ap.add_argument(
        "--realval",
        action="store_true",
        help="the real-review validation quarter (scripts/realval.py): choose seeds/recipes here",
    )
    ap.add_argument(
        "--allow-fallback",
        action="store_true",
        help="use the app's route (cloud fallback allowed); default: minifin-local, no fallback",
    )
    ap.add_argument(
        "--version",
        help="a model-picker version (v4, v5, v6, base) served as a LoRA adapter (make gpu-lora)",
    )
    args = ap.parse_args()
    if args.version:
        # Every LLM call reads this setting (agent, screenshot reading, photo routing), so the
        # whole pipeline runs on the chosen version.
        local = "" if args.allow_fallback else "-local"
        get_settings().llm_model = f"minifin-{args.version}{local}"
    elif not args.allow_fallback:
        # Measure the local model only. Everything that calls the LLM (agent loop, screenshot
        # extraction, photo routing) reads this setting, so all of it goes to vLLM directly.
        get_settings().llm_model = os.environ.get("EVAL_MODEL", "minifin-local")
    if args.sealed and (args.quick or args.kinds or args.verbose):
        raise SystemExit("--sealed runs whole and quiet: read its summary, not its cases")
    if args.sealed:
        args.quiet = True

    if args.realval:
        cases = realval_cases()
    else:
        cases = load_cases("sealed" if args.sealed else "cases")
    if not cases:
        print("no eval cases yet (run `make cases`); skipping")
        return
    if args.quick:
        cases = cases[:: max(1, len(cases) // args.limit)][: args.limit]
    kinds = {k for k in args.kinds.split(",") if k}
    if kinds:
        cases = [c for c in cases if c.get("kind") in kinds]

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    run_key = {"ids": [c["id"] for c in cases], "model": get_settings().llm_model}
    checkpoint = checkpoint_path(get_settings().llm_model, args.sealed, args.realval)
    if args.resume and checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved.get("key") == run_key:
            rows = saved["rows"]
            print(f"resuming: {len(rows)} of {len(cases)} cases already done", file=sys.stderr)
        else:
            print("checkpoint is from a different run; starting over", file=sys.stderr)
    done = {r["id"] for r in rows}
    step = max(1, len(cases) // 10)
    for i, case in enumerate(cases, 1):
        if case["id"] in done:
            continue
        t_case = time.time()
        try:
            rows.append(through_restarts(run_case_retrying, case))
        except APIConnectionError:
            raise SystemExit(
                f"no LLM at {get_settings().llm_base_url} (is `make up` running?)"
            ) from None
        except APIStatusError as e:
            raise SystemExit(
                f"stopped at case {i}/{len(cases)} ({case['id']}): LLM error {e.status_code}. "
                f"{len(rows)} cases are saved; fix the cause (e.g. OpenRouter credits), then rerun "
                "the same command with --resume"
            ) from None
        checkpoint.write_text(json.dumps({"key": run_key, "rows": rows}))
        if not args.quiet:
            progress(rows, i, len(cases), t0, t_case, verbose=args.verbose, every=step)
    checkpoint.unlink(missing_ok=True)
    summary = summarise(rows) | {
        "model": get_settings().llm_model,
        # Which experiment the 'exp' slot held (make experiment sets it): results stay traceable
        # when several experiments run through the same slot.
        "tag": os.environ.get("EVAL_TAG") or None,
        "model_inputs": model_inputs_fingerprint(),
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=2))
    if len(summary["served_by"]) > 1:
        print(
            f"WARNING: answers came from more than one model {summary['served_by']}: the cloud "
            "fallback answered some cases, so this is not a clean score for the local model",
            file=sys.stderr,
        )

    if not (args.quick or kinds):  # only full runs are results
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        prefix = "sealed-" if args.sealed else "realval-" if args.realval else ""
        out = ROOT / "evals" / "results" / f"{prefix}{stamp}.json"
        out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2) + "\n")
        print(f"wrote {out.relative_to(ROOT)}")
    if args.out:  # e.g. a --kinds run to debug: not a result, keep it out of evals/results/
        Path(args.out).write_text(json.dumps({"summary": summary, "cases": rows}, indent=2) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
