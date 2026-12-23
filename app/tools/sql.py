"""Order lookups. Constant SQL, bound parameters, read-only role.

`customer_id` always comes from the authenticated session, never from the model,
so a customer can only ever see their own orders.
"""

from contextvars import ContextVar
from datetime import date
from functools import lru_cache
from typing import Any

from app.config import get_settings
from app.db import fetch_all
from app.shop import current as current_shop

# order_summary (db/views.sql) adds the customer-facing status, the delivery date and, for
# canceled orders, how far they got.
_ORDER = """
SELECT order_id, order_status, status_label, status_meaning, purchased_at, payment_approved_at,
       shipped_on, delivered_on, estimated_delivery, delivered_days_late, stage_reached,
       data_note, customer_city, customer_state
FROM order_summary
WHERE order_id = %(order_id)s AND customer_unique_id = %(customer_id)s
"""

_ITEMS = """
SELECT i.order_item_id, i.product_id, p.product_name, coalesce(t.product_category_name_english,
       p.product_category_name) AS category, i.price, i.freight_value, s.seller_state
FROM all_order_items i
LEFT JOIN all_products p USING (product_id)
LEFT JOIN category_translation t USING (product_category_name)
LEFT JOIN sellers s USING (seller_id)
WHERE i.order_id = %(order_id)s
ORDER BY i.order_item_id
"""

_PAYMENTS = """
SELECT payment_sequential, payment_type, payment_installments, payment_value
FROM all_order_payments WHERE order_id = %(order_id)s ORDER BY payment_sequential
"""

_CUSTOMER_ORDERS = """
SELECT order_id, order_status, status_label, purchased_at, shipped_on, delivered_on,
       estimated_delivery, stage_reached, data_note
FROM order_summary
WHERE customer_unique_id = %(customer_id)s
ORDER BY purchased_at DESC
LIMIT %(limit)s
"""

_FINISHED = {"delivered", "canceled", "unavailable"}
_LATEST_PURCHASE = "SELECT max(purchased_at)::date AS day FROM order_summary"


# The sealed real-customer eval replays each review on the day it was written, so the order
# looks as it did to that customer. Only scripts/run_eval.py sets this; the server never does.
AS_OF_OVERRIDE: ContextVar[date | None] = ContextVar("as_of_override", default=None)


def as_of() -> date:
    """The shop's "today": a per-case eval override, else AS_OF, else the latest order's day."""
    return AS_OF_OVERRIDE.get() or _configured_as_of()


@lru_cache
def _configured_as_of() -> date:
    if configured := get_settings().as_of:
        return date.fromisoformat(configured)
    return fetch_all(_LATEST_PURCHASE, {})[0]["day"]


_STAGES = {  # what the views say for these statuses (db/views.sql)
    "shipped": ("On its way", "The seller handed the order to the carrier."),
    "processing": ("Being prepared", "The seller is preparing the shipment."),
}


def _as_it_was(order: dict[str, Any], today: date) -> dict[str, Any]:
    """Replay only (AS_OF_OVERRIDE, the sealed eval): the order as the customer saw it that day.
    Olist stores the final status; a review written before delivery must see "on its way", not
    a delivery in its future. Canceled orders keep their status (no cancel date is recorded)."""
    if order.get("order_status") in ("canceled", "unavailable"):
        return order
    stage = None
    if order.get("delivered_on") and order["delivered_on"] > today:
        stage = "shipped"
    if order.get("shipped_on") and order["shipped_on"] > today:
        stage = "processing"
    if stage is None:
        return order
    label, meaning = _STAGES[stage]
    order |= {"order_status": stage, "status_label": label, "status_meaning": meaning}
    order |= {"delivered_on": None, "delivered_days_late": None, "data_note": None}
    if stage == "processing":
        order["shipped_on"] = None
    return order


def _with_dates(order: dict[str, Any], today: date) -> dict[str, Any]:
    """Add the date maths the agent should not do itself: days_late for orders still on their
    way, and for delivered ones whether the shop's return (and damage) window is still open."""
    if order["order_status"] not in _FINISHED and order["estimated_delivery"] is not None:
        order["days_late"] = max(0, (today - order["estimated_delivery"]).days)
    if order["order_status"] == "delivered" and order["delivered_on"] is not None:
        days = (today - order["delivered_on"]).days
        order["days_since_delivery"] = days
        shop = current_shop()
        order["return_window_open"] = days <= shop.return_window_days
        if shop.damage_report_days != shop.return_window_days:
            order["damage_report_open"] = days <= shop.damage_report_days
    return order


def get_order(order_id: str, *, customer_id: str) -> dict[str, Any]:
    rows = fetch_all(_ORDER, {"order_id": order_id, "customer_id": customer_id})
    if not rows:
        # Same answer for "doesn't exist" and "belongs to someone else": no leak.
        return {"found": False, "order_id": order_id}
    order = rows[0]
    if AS_OF_OVERRIDE.get():
        order = _as_it_was(order, as_of())
    order = _with_dates(order, as_of())
    order["as_of"] = as_of()
    # Only made-up orders (scenario builder) have product names; Olist rows keep their old shape.
    order["items"] = [
        {k: v for k, v in i.items() if k != "product_name" or v is not None}
        for i in fetch_all(_ITEMS, {"order_id": order_id})
    ]
    order["payments"] = fetch_all(_PAYMENTS, {"order_id": order_id})
    order["total_paid"] = round(sum(float(p["payment_value"]) for p in order["payments"]), 2)
    return {"found": True, **order}


def list_customer_orders(*, customer_id: str, limit: int = 10) -> dict[str, Any]:
    limit = max(1, min(int(limit), 50))
    rows = fetch_all(_CUSTOMER_ORDERS, {"customer_id": customer_id, "limit": limit})
    today = as_of()
    if AS_OF_OVERRIDE.get():
        rows = [_as_it_was(r, today) for r in rows]
    return {"as_of": today, "orders": [_with_dates(r, today) for r in rows]}
