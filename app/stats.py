"""What the public demo did, per day, for the admin page: counts of events, nothing about who.

In memory, like the rate limiter: one API process, so counts start again after a restart (the
admin page shows since when). No IP addresses, messages or order ids are kept.
"""

import time
from collections import Counter
from datetime import UTC, datetime

EVENTS = (
    "chat",  # a /chat answer
    "chat_photo",  # ... that came with an image
    "handoff",  # ... that handed the conversation to a person
    "gate_open",  # order code + postcode accepted
    "gate_fail",  # ... refused
    "lab_check",  # a Damage lab check (/damage)
    "rate_limited",  # a request refused by the caps
)
KEEP_DAYS = 30

_counts: Counter[tuple[str, str]] = Counter()
STARTED = time.time()


def _day(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), UTC).strftime("%Y-%m-%d")


def record(event: str) -> None:
    if event not in EVENTS:
        raise ValueError(f"unknown event {event!r}")
    _counts[(_day(), event)] += 1
    days = sorted({d for d, _ in _counts})
    for old in days[:-KEEP_DAYS]:
        for e in EVENTS:
            _counts.pop((old, e), None)


def per_day() -> list[dict[str, int | str]]:
    """Newest day first: {"day": "2026-12-09", "chat": 12, ...}, every event present."""
    days = sorted({d for d, _ in _counts} | {_day()}, reverse=True)
    return [{"day": d, **{e: _counts[(d, e)] for e in EVENTS}} for d in days]


def totals() -> dict[str, int]:
    return {e: sum(n for (_, ev), n in _counts.items() if ev == e) for e in EVENTS}


def reset() -> None:
    _counts.clear()
