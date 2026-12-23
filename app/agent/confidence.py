"""Confidence that an answer passes the eval's checks, from signals of how it was produced.

features() turns an AgentResult into numbers; score() applies the logistic model and the
calibration curve that scripts/train_confidence.py writes to CONFIDENCE_MODEL (plain JSON, no
scikit-learn at runtime). Without a model file, score() returns None.
"""

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import get_settings

ORDER_TOOLS = {"get_order", "list_customer_orders"}
# Phrases of an answer that cannot fully answer: not wrong in itself, but riskier.
HEDGE = re.compile(
    r"\b(?:cannot|can't|unable|not (?:able|available|recorded|listed|shown|visible)|"
    r"do(?:es)? not (?:show|include|have)|unclear|unfortunately)\b",
    re.IGNORECASE,
)


def features(res: Any) -> dict[str, float]:
    """Signals of how the answer came about. Every value is a float; missing ones are 0."""
    calls = res.tool_calls
    names = [c.name for c in calls]
    scores = sorted(
        (
            float(r.get("score", 0.0))
            for c in calls
            if c.name == "search_help_center"
            for r in c.result.get("results", [])
        ),
        reverse=True,
    )
    found = [c.result.get("found") for c in calls if c.name == "get_order"]
    final = res.model_steps[-1] if res.model_steps else None
    mean_lp = final.mean_logprob if final and final.mean_logprob is not None else None
    min_lp = final.min_logprob if final and final.min_logprob is not None else None
    searched = "search_help_center" in names
    return {
        "steps": float(len(res.model_steps)),
        "tool_calls": float(len(calls)),
        "searched": float(searched),
        "order_tool": float(bool(ORDER_TOOLS & set(names))),
        "order_found": float(any(f is True for f in found)),
        "order_not_found": float(any(f is False for f in found)),
        "top_score": scores[0] if scores else 0.0,
        "score_gap": scores[0] - scores[1] if len(scores) > 1 else 0.0,
        "citations": float(len(res.citations)),
        "searched_uncited": float(searched and not res.citations),
        "answer_len_log": math.log1p(len(res.answer)),
        "hedges": float(len(HEDGE.findall(res.answer))),
        "has_logprobs": float(mean_lp is not None),
        "mean_logprob": mean_lp or 0.0,
        "min_logprob": min_lp or 0.0,
        "handoff_guard": float(bool(getattr(res, "handoff_guard", False))),
    }


@lru_cache
def _model(path: str) -> dict[str, Any] | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.is_file() else None


def calibrate(raw: float, xs: list[float], ys: list[float]) -> float:
    """Piecewise-linear calibration curve (isotonic regression's thresholds)."""
    if not xs:
        return raw
    if raw <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if raw <= xs[i]:
            x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
            return y0 if x1 == x0 else y0 + (y1 - y0) * (raw - x0) / (x1 - x0)
    return ys[-1]


def score_features(f: dict[str, float], m: dict[str, Any]) -> float:
    z = m["intercept"] + sum(
        c * (f.get(name, 0.0) - mu) / sd
        for name, c, mu, sd in zip(m["features"], m["coef"], m["mean"], m["std"], strict=True)
    )
    raw = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    cal = m.get("calibration", {})
    return round(calibrate(raw, cal.get("x", []), cal.get("y", [])), 4)


def score(res: Any) -> float | None:
    m = _model(get_settings().confidence_model)
    return None if m is None else score_features(features(res), m)
