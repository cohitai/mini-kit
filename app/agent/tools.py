"""Tool schemas the model sees, and the dispatcher that binds session context."""

import json
from collections.abc import Callable
from typing import Any

from app.tools import escalate, rag, sql

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_help_center",
            "description": "Search help-center articles about policies, shipping, returns, "
            "payments and reviews.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up one of the current customer's orders by order id: status, "
            "delivery and estimated dates, lateness, items, payments.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_customer_orders",
            "description": "List the current customer's most recent orders with their status "
            "and delivery dates.",
            "parameters": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 50}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Hand the conversation to a human agent. Call it when the customer asks for a "
                "human, demands a refund or compensation, or the tools cannot answer. Not for "
                "refusing a request: decline those yourself."
            ),
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]


def dispatch(name: str, raw_args: str, *, customer_id: str) -> dict[str, Any]:
    """Run a tool call. The model supplies only the arguments in the schema above."""
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return {"error": "arguments were not valid JSON"}

    handlers: dict[str, Callable[[], dict[str, Any]]] = {
        "search_help_center": lambda: rag.search_help_center(str(args["query"])),
        "get_order": lambda: sql.get_order(str(args["order_id"]), customer_id=customer_id),
        "list_customer_orders": lambda: sql.list_customer_orders(
            customer_id=customer_id, limit=int(args.get("limit", 10))
        ),
        "escalate_to_human": lambda: escalate.escalate_to_human(str(args.get("reason", ""))),
    }
    if name not in handlers:
        return {"error": f"unknown tool {name!r}"}
    try:
        return handlers[name]()
    except KeyError as e:
        return {"error": f"missing argument {e}"}
