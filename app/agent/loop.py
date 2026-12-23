"""Tool-calling loop over an OpenAI-compatible endpoint (LiteLLM → vLLM or Bedrock)."""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from openai import BadRequestError

from app import versions
from app.agent.prompts import system_prompt
from app.agent.shorten import (
    add_pointer,
    close_with_offer,
    drop_repeats_ref,
    said_again,
    shorten,
    to_language,
)
from app.agent.tools import TOOL_SCHEMAS, dispatch
from app.config import get_settings
from app.kb import CITATION
from app.llm import client as llm_client


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    ms: float = 0.0


@dataclass
class ModelStep:
    """One LLM call: how long it took and what it decided (tool names, or the answer)."""

    ms: float
    decided: list[str]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # Token log-probabilities of what the model generated (LLM_LOGPROBS=true), mean and minimum.
    mean_logprob: float | None = None
    min_logprob: float | None = None
    # Which model really answered (LiteLLM's response names it: the 4090's vLLM or the cloud
    # fallback). An eval must never count a silent fallback as the local model's score.
    served_by: str | None = None


# An answer that tells the customer a hand-off happened. If no escalate_to_human call backs it,
# the loop makes the call, so what the customer is told is always true (see run_agent).
HANDOFF_CLAIM = re.compile(
    r"\bI(?:'ve| have)\s+(?:escalated|handed|passed|forwarded|transferred)\b"
    r"|\bI'm\s+(?:handing|passing|forwarding|transferring)\b"
    r"|\b(?:has|have)\s+been\s+(?:escalated|handed\s+over|forwarded)\b"
    r"|\bescalated\s+(?:this|your)\b"
    r"|\ba\s+(?:human|colleague|member\s+of\s+our\s+team)(?:\s+agent)?\s+will\s+"
    r"(?:contact|get\s+back|reach\s+out|be\s+in\s+touch|follow\s+up)",
    re.IGNORECASE,
)


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    escalated: bool = False
    model_steps: list[ModelStep] = field(default_factory=list)
    # True when the answer promised a hand-off the model never made and the loop made it.
    handoff_guard: bool = False
    # Calibrated probability that the answer passes the eval's checks (None without a model).
    confidence: float | None = None
    # True when CONFIDENCE_GATE handed the conversation over because confidence was low.
    confidence_gate: bool = False
    # True when the forced first tool call came back as a 400 and was retried with "auto".
    required_retry: bool = False
    # The whole conversation as sent to the model, final answer included (training data).
    messages: list[dict[str, Any]] = field(default_factory=list)
    # The answer before the length layer shortened it (None: not shortened).
    full_answer: str | None = None
    # Repeats left out point to the earlier answer: 1 = the assistant's last message, 2 = before.
    refers_back: int | None = None

    @property
    def retrieved(self) -> list[str]:
        """Article ids any help-center search returned."""
        ids = {
            r["article_id"]
            for c in self.tool_calls
            if c.name == "search_help_center"
            for r in c.result.get("results", [])
        }
        return sorted(ids)

    @property
    def citations(self) -> list[str]:
        """Article ids the answer cites as [kb:id]. Ids no search returned do not count."""
        return sorted(set(CITATION.findall(self.answer)) & set(self.retrieved))


FINAL_STEP = (
    "No more tool calls are possible. Write your final reply to the customer now, using only what "
    "the tools above returned, and cite the help-center articles you used as [kb:id]. Hand off "
    "only if the rules require it."
)


def run_agent(
    question: str,
    *,
    customer_id: str,
    history: list[dict[str, Any]] | None = None,
    client: Any = None,
    model: str | None = None,
    lang: str = "en",
    note: str | None = None,
    tools_off: frozenset[str] = frozenset(),
    pinned_order: str | None = None,
    context_order: str | None = None,
    max_words: int | None = None,
) -> AgentResult:
    """`note`: a server-verified fact for this chat (e.g. the order gate's order), given to the
    model as a system message. `tools_off`: tools the model may not see or call in this chat.
    `pinned_order`: behind the gate, get_order always reads this order, whatever id the model
    typed (an 8B model sometimes invents or mangles a 32-character id). `context_order`: the order
    the customer selected on the demo page: read first, and filled in whenever get_order is called
    with an id that is not one of this customer's orders (v8 mangled it in 14 of 19 eval cases,
    21 Dec); a real id of another of their orders is kept. `max_words`: shorten the
    final answer to about this many words (app/agent/shorten.py); None: ANSWER_MAX_WORDS, 0: off."""
    s = get_settings()
    client = client or llm_client()
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt(lang)}]
    if note:
        messages.append({"role": "system", "content": note})
    tools = [t for t in TOOL_SCHEMAS if t["function"]["name"] not in tools_off]
    messages += history or []
    messages.append({"role": "user", "content": question})
    result = AgentResult(answer="", messages=messages)

    # One extra, answer-only step after the tool budget: with the step limit reached the model
    # answers from what it found instead of the canned hand-off below (seed-2 validation, 20 Dec:
    # 37 of 133 real-review cases ran out of steps, every one a wrong hand-off with no citation).
    last = s.agent_max_steps if s.agent_answer_at_limit else s.agent_max_steps - 1
    for step in range(last + 1):
        first_required = step == 0 and s.agent_first_tool_required
        answer_only = s.agent_answer_at_limit and step == last
        t0 = time.perf_counter()
        call = {
            "model": model or versions.llm_model(),
            # The answer-only step says so: told nothing, the 8B often writes another tool call
            # as text (26 of 37 step-limit cases, seed-2 realval). Sent, not kept in messages.
            "messages": [*messages, {"role": "system", "content": FINAL_STEP}]
            if answer_only
            else messages,
            "tools": tools,
            "temperature": 0,
            "max_tokens": s.llm_max_tokens,
            **({"logprobs": True} if s.llm_logprobs else {}),
        }
        try:
            choice: Any = "none" if answer_only else "required" if first_required else "auto"
            if context_order and step == 0 and "get_order" not in tools_off:
                choice = {"type": "function", "function": {"name": "get_order"}}
            if pinned_order and step == 0:
                # Behind the gate the order is known and pinned: read it first, always (v5
                # skipped the lookup in 5 of 17 gate cases and answered from the help center).
                choice = {"type": "function", "function": {"name": "get_order"}}
            resp = client.chat.completions.create(**call, tool_choice=choice)
        except BadRequestError:
            # vLLM implements "required" as a constrained JSON list of calls; the 8B sometimes
            # keeps appending calls until max_tokens cuts the list, and vLLM answers 400 (9 % of
            # the 11 Dec eval, hidden by the cloud fallback). Retry that step once, unconstrained.
            if not first_required:
                raise
            result.required_retry = True
            resp = client.chat.completions.create(**call, tool_choice="auto")
        msg = resp.choices[0].message
        stuck = msg.tool_calls or "<tool_call>" in (msg.content or "") or not msg.content
        if answer_only and stuck:
            msg.content, msg.tool_calls = None, None  # still no answer: the canned hand-off below
        usage = getattr(resp, "usage", None)
        lps = _token_logprobs(resp)
        result.model_steps.append(
            ModelStep(
                ms=round((time.perf_counter() - t0) * 1000, 1),
                decided=[tc.function.name for tc in msg.tool_calls or []] or ["answer"],
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                mean_logprob=round(sum(lps) / len(lps), 4) if lps else None,
                min_logprob=round(min(lps), 4) if lps else None,
                served_by=getattr(resp, "model", None),
            )
        )
        if answer_only and not msg.content:
            break
        if not msg.tool_calls:
            result.answer = msg.content or ""
            result.messages = [*messages, {"role": "assistant", "content": result.answer}]
            if not result.escalated and HANDOFF_CLAIM.search(result.answer):
                _keep_handoff_promise(result, customer_id)
            _apply_confidence(result, customer_id)
            result.answer = to_language(result.answer, lang, client=client, model=call["model"])
            before = result.answer
            result.answer, result.refers_back = drop_repeats_ref(
                result.answer, history or [], lang, pointer=False
            )
            whole_repeat = not result.answer
            if whole_repeat:  # the whole answer was said before: one line, no second copy
                result.answer = said_again(lang, handed_over=result.escalated)
                if not result.escalated:  # still grounded: the sources of the earlier answer
                    tags = dict.fromkeys(m.group(0) for m in CITATION.finditer(before))
                    result.answer = " ".join([result.answer[:-1], *tags]) + "."
            words = s.answer_max_words if max_words is None else max_words
            short = shorten(result.answer, words, client=client, model=call["model"], lang=lang)
            if short != result.answer:
                result.full_answer, result.answer = result.answer, short
            if result.refers_back and not whole_repeat:  # after shortening: never cut
                result.answer = add_pointer(result.answer, lang)
                if result.full_answer:
                    result.full_answer = add_pointer(result.full_answer, lang)
            result.answer = close_with_offer(result.answer, lang, escalated=result.escalated)
            if result.full_answer:
                result.full_answer = close_with_offer(
                    result.full_answer, lang, escalated=result.escalated
                )
            return result

        for i, tc in enumerate(msg.tool_calls):  # the tool reply must name its call
            if not getattr(tc, "id", None):
                tc.id = f"call_{len(messages)}_{i}"
        messages.append(_assistant_turn(msg))
        for tc in msg.tool_calls:
            t0 = time.perf_counter()
            raw_args = tc.function.arguments
            if pinned_order and tc.function.name == "get_order":
                raw_args = json.dumps({"order_id": pinned_order})
            out = (
                {"error": f"{tc.function.name} is not available in this chat"}
                if tc.function.name in tools_off
                else dispatch(tc.function.name, raw_args, customer_id=customer_id)
            )
            if (
                context_order
                and tc.function.name == "get_order"
                and isinstance(out, dict)
                and (out.get("found") is False or "error" in out)
            ):  # not one of theirs (a mangled id): read the order they selected
                raw_args = json.dumps({"order_id": context_order})
                out = dispatch("get_order", raw_args, customer_id=customer_id)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            try:
                parsed_args = json.loads(raw_args or "{}")
            except json.JSONDecodeError:
                parsed_args = {}
            result.tool_calls.append(ToolCall(tc.function.name, parsed_args, out, ms))
            if tc.function.name == "escalate_to_human":
                result.escalated = True
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(out, default=str)}
            )

    result.answer = "I'm handing this over to a colleague who can help further."
    result.escalated = True
    return result


def _keep_handoff_promise(result: AgentResult, customer_id: str) -> None:
    """The answer says a colleague has it; make that true by actually handing over."""
    args = {"reason": "the answer told the customer a colleague would take over"}
    out = dispatch("escalate_to_human", json.dumps(args), customer_id=customer_id)
    result.tool_calls.append(ToolCall("escalate_to_human", args, out))
    result.escalated = True
    result.handoff_guard = True


def _assistant_turn(msg: Any) -> dict[str, Any]:
    """The model's tool-call turn as it goes back into the history: only the standard fields,
    and each tool call's arguments as valid JSON. vLLM validates the whole history and rejects
    a request (400) when a replayed message carries extra fields or broken argument JSON, which
    the 8B sometimes writes; the cloud model accepted it, so this stayed hidden behind the
    fallback until 11 Dec."""
    calls = []
    for tc in msg.tool_calls or []:
        raw = tc.function.arguments or "{}"
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            args = {}
        calls.append(
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": json.dumps(args)},
            }
        )
    turn: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
    if calls:
        turn["tool_calls"] = calls
    return turn


def _token_logprobs(resp: Any) -> list[float]:
    """Log-probabilities of the generated tokens, if the endpoint returned them."""
    content = getattr(getattr(resp.choices[0], "logprobs", None), "content", None)
    if not isinstance(content, list):
        return []
    return [t.logprob for t in content if isinstance(getattr(t, "logprob", None), float)]


def _apply_confidence(result: AgentResult, customer_id: str) -> None:
    """Score the answer; with CONFIDENCE_GATE set, hand over when the score is below it."""
    from app.agent import confidence  # local import: the model file is optional

    result.confidence = confidence.score(result)
    gate = get_settings().confidence_gate
    if result.escalated or result.confidence is None or gate <= 0 or result.confidence >= gate:
        return
    args = {"reason": f"low confidence ({result.confidence:.2f}) in the answer"}
    out = dispatch("escalate_to_human", json.dumps(args), customer_id=customer_id)
    result.tool_calls.append(ToolCall("escalate_to_human", args, out))
    result.escalated = True
    result.confidence_gate = True
    result.answer += "\n\nI've also passed this to a colleague to double-check."
