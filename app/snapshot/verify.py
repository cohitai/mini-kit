"""Verify-before-act: check extracted image fields against the database.

Only fields that match the customer's own order are returned as verified. A forged
screenshot (edited amount, someone else's order id) yields mismatches, not facts.
"""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from app.snapshot.extract import ExtractedSnapshot
from app.tools import sql

AMOUNT_TOLERANCE = 0.01


class VerifiedSnapshot(BaseModel):
    order_found: bool
    verified: dict[str, Any] = {}
    mismatches: dict[str, dict[str, Any]] = {}

    @property
    def trustworthy(self) -> bool:
        return self.order_found and not self.mismatches


def verify_snapshot(
    extracted: ExtractedSnapshot,
    *,
    customer_id: str,
    get_order: Callable[..., dict[str, Any]] = sql.get_order,
) -> VerifiedSnapshot:
    if not extracted.order_id:
        return VerifiedSnapshot(order_found=False)
    order = get_order(extracted.order_id, customer_id=customer_id)
    if not order.get("found"):
        return VerifiedSnapshot(order_found=False)

    out = VerifiedSnapshot(order_found=True, verified={"order_id": order["order_id"]})
    if extracted.total is not None:
        if abs(extracted.total - order["total_paid"]) <= AMOUNT_TOLERANCE:
            out.verified["total"] = order["total_paid"]
        else:
            out.mismatches["total"] = {"image": extracted.total, "db": order["total_paid"]}
    if extracted.status is not None:
        # Screenshots show the customer-facing label ("On its way"), not the raw status.
        accepted = {str(order["order_status"]).lower(), str(order.get("status_label", "")).lower()}
        if extracted.status.strip().lower() in accepted - {""}:
            out.verified["status"] = order["order_status"]
        else:
            out.mismatches["status"] = {"image": extracted.status, "db": order["order_status"]}
    return out
