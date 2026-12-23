"""Hand-off to a human. Day 3 replaces the model's own call with a calibrated classifier."""

from typing import Any


def escalate_to_human(reason: str) -> dict[str, Any]:
    # No ticketing system yet: the hand-off is recorded in the response.
    return {"escalated": True, "reason": reason}
