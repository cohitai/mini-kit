"""A fingerprint of everything the model is told: the demo prompt (EN and PT), the order-gate
note and the tool definitions. run_eval stores it in each result's summary; CI
(scripts/check_eval_owed.py) fails when the current code's fingerprint has no eval result yet,
so a prompt change can't ship without its `make eval` (the 9 Dec gate note did: -13 points)."""

import hashlib
import json

from app import gate
from app.agent.prompts import system_prompt
from app.agent.tools import TOOL_SCHEMAS
from app.shop import DEMO

_SAMPLE = gate.Opened(order_id="0" * 32, customer_id="c", code="AUR-0000-0000")


def model_inputs_fingerprint() -> str:
    parts = [
        system_prompt("en", DEMO),
        system_prompt("pt", DEMO),
        gate.agent_note(_SAMPLE),
        json.dumps(TOOL_SCHEMAS, sort_keys=True),
    ]
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()[:16]
