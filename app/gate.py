"""The order gate, like a parcel tracker (DPD, CTT): no order code and postcode, no conversation.

The customer types the short order code printed on their confirmation (AUR-XXXX-XXXX, the first
eight letters/digits of the order id) and their postcode. The server checks both against the
database BEFORE any model runs, then issues a signed, short-lived token that binds the chat to
that customer and that one order. The agent gets the order as a verified fact and cannot list the
customer's other orders in this mode. A wrong code and a wrong postcode get the same answer, so the
gate never tells a guesser which half was right.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from app.config import get_settings
from app.db import fetch_all

PREFIX = "AUR"
_CODE = re.compile(r"^\s*(?:AUR)?[\s-]*([0-9A-Z]{4})[\s-]*([0-9A-Z]{4})\s*$", re.IGNORECASE)
_ACCESS = """
SELECT order_id, customer_unique_id, postcode_prefix
FROM order_access
WHERE short_key = %(key)s
"""
GATED_TOOLS_OFF = frozenset({"list_customer_orders"})


def short_code(order_id: str) -> str:
    """The code a customer types: AUR-1CD1-47D1 for order 1cd147d1c0fe..."""
    key = re.sub(r"[^0-9A-Za-z]", "", order_id)[:8].upper()
    return f"{PREFIX}-{key[:4]}-{key[4:]}"


def parse_code(code: str) -> str | None:
    m = _CODE.match(code or "")
    return (m.group(1) + m.group(2)).upper() if m else None


def postcode_ok(typed: str, prefix: str | None) -> bool:
    """Olist keeps the first five digits of a Brazilian CEP; the customer may type all eight.
    An onboarded shop keeps the whole postcode (db/shop_views.sql): letters and digits must
    match, ignoring spaces, dashes and case ("sw1a 1aa" = "SW1A1AA")."""
    if not prefix:
        return False
    if str(prefix).isdigit() and len(str(prefix)) <= 5:
        digits = re.sub(r"\D", "", typed or "")
        return len(digits) >= 5 and digits[:5] == str(prefix).zfill(5)
    return re.sub(r"[^0-9A-Za-z]", "", typed or "").upper() == str(prefix).upper()


@dataclass
class Opened:
    order_id: str
    customer_id: str
    code: str


def open_gate(code: str, postcode: str) -> Opened | None:
    """The verified order, or None. None for every failure, on purpose."""
    key = parse_code(code)
    if key is None:
        return None
    rows = fetch_all(_ACCESS, {"key": key})
    if len(rows) != 1:  # unknown, or two orders share the 8-character key: never guess
        return None
    row = rows[0]
    if not postcode_ok(postcode, row["postcode_prefix"]):
        return None
    return Opened(row["order_id"], row["customer_unique_id"], short_code(row["order_id"]))


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _sign(payload: str, secret: str) -> str:
    return _b64(hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest())


def issue_token(opened: Opened, now: float | None = None) -> str:
    s = get_settings()
    if not s.gate_secret:
        raise RuntimeError("GATE_SECRET is not set")
    exp = int((now or time.time()) + s.gate_ttl_minutes * 60)
    body = {"o": opened.order_id, "c": opened.customer_id, "e": exp}
    payload = _b64(json.dumps(body, separators=(",", ":")).encode())
    return f"{payload}.{_sign(payload, s.gate_secret)}"


def read_token(token: str, now: float | None = None) -> Opened | None:
    """The order a token was issued for, or None if it is forged, altered or expired."""
    s = get_settings()
    if not s.gate_secret or not token or token.count(".") != 1:
        return None
    payload, sig = token.split(".")
    if not hmac.compare_digest(sig, _sign(payload, s.gate_secret)):
        return None
    try:
        body: dict[str, Any] = json.loads(
            base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        )
    except (ValueError, json.JSONDecodeError):
        return None
    if body.get("e", 0) < (now or time.time()):
        return None
    return Opened(body["o"], body["c"], short_code(body["o"]))


def selected_note(order_id: str) -> str:
    """The demo page's "order in context": the customer clicked this order (checked to be theirs).
    The agent still reads it with get_order; other orders stay available."""
    return (
        f"[The customer selected order {order_id} on the page: their message is about that order "
        "unless they say otherwise. Call get_order to read it (the order is filled in for you), "
        "and do not ask which order they mean. If they ask about a different order, help with "
        "that one.]"
    )


def agent_note(opened: Opened) -> str:
    """What the agent is told: the order is verified, which one, and how to look it up."""
    return (
        f"[Order check passed: the customer entered order code {opened.code} and the matching "
        "postcode. This conversation is about that one order: call get_order to read it (the "
        f"order is filled in for you). When you write to the customer, call it order {opened.code}."
        " Other orders of this customer are not available in this chat: if they "
        "ask about another order, say they can check it by entering that order's code. Do not "
        "escalate for that.]"
    )
