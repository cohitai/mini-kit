"""Helpers for the demo UIs only: sample customers, article lookup, the sales-demo persona."""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.db import fetch_all
from app.kb import CITATION, KB_DIR, parse

TEST_CUSTOMER = "861eff4711a542e4b93843c6dd7febb0"

# Customers with more than one order make the best demos ("which order do you mean?").
_SAMPLE_CUSTOMERS = """
SELECT c.customer_unique_id AS customer_id, count(*) AS orders,
       max(o.order_purchase_timestamp) AS last_order, min(c.customer_city) AS city
FROM orders o JOIN customers c USING (customer_id)
GROUP BY c.customer_unique_id
HAVING count(*) BETWEEN 2 AND 4
ORDER BY max(o.order_purchase_timestamp) DESC
LIMIT %(limit)s
"""


def sample_customers(limit: int = 8) -> list[dict[str, Any]]:
    return fetch_all(_SAMPLE_CUSTOMERS, {"limit": max(1, min(int(limit), 20))})


def article(article_id: str) -> dict[str, str] | None:
    """Title and body of one help-center article; None for unknown or malformed ids."""
    if not CITATION.fullmatch(f"[kb:{article_id}]"):
        return None
    path = KB_DIR / f"{article_id}.md"
    if not path.is_file():
        return None
    meta, sections = parse(path)
    return {"id": meta["id"], "title": meta["title"], "body": "\n\n## ".join(sections)}


# --- sales demo (/demo) ---------------------------------------------------------------------
DEMO_DIR = Path(__file__).resolve().parent.parent / "data" / "demo"
RECEIPT = DEMO_DIR / "receipt-forged.png"  # scripts/make_demo_assets.py
RECEIPT_META = DEMO_DIR / "receipt-forged.json"
# Real VisA test photos (never trained on) for the "damaged item" scene: scripts/make_demo_assets.py
PHOTOS = {"damaged": DEMO_DIR / "photo-damaged.jpg", "intact": DEMO_DIR / "photo-intact.jpg"}


def demo_photos() -> list[str]:
    return [k for k, p in PHOTOS.items() if p.is_file()]


# Example photos of a damaged item per shop category (data/demo/photos/<category>.jpg), so "it
# arrived broken" shows the kind of thing that was ordered (a lamp for a lamp), never a random
# training image. photos.json says where each came from ("phone photo", "AI-generated"...): the
# page shows it. A category without a photo gets no photo; the visitor can attach their own.
PHOTO_LIB = DEMO_DIR / "photos"
CATEGORY = re.compile(r"^[a-z0-9_]{2,60}$")


def category_photos() -> dict[str, dict[str, str]]:
    """category -> {"source": ..., "item": ...} for every example photo on disk."""
    meta: dict[str, dict[str, str]] = {}
    if (PHOTO_LIB / "photos.json").is_file():
        meta = json.loads((PHOTO_LIB / "photos.json").read_text())
    out = {}
    for p in sorted(PHOTO_LIB.glob("*.jpg")) if PHOTO_LIB.is_dir() else []:
        if CATEGORY.match(p.stem):
            info = meta.get(p.stem, {})
            out[p.stem] = {"source": info.get("source", "photo"), "item": info.get("item", "")}
    return out


# "Create your photo" (scripts/make_photo_gallery.py): AI-made photos of damaged items, made once;
# visitors pick item, damage and severity in a wizard. Labelled AI-generated on the page.
GALLERY = DEMO_DIR / "gallery"
GALLERY_FILE = re.compile(r"^[a-z]+-(minor|major)-\d+\.jpg$")


def gallery() -> dict[str, Any]:
    p = GALLERY / "gallery.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def gallery_photo(category: str, name: str) -> Path | None:
    if not (CATEGORY.match(category) and GALLERY_FILE.match(name)):
        return None
    p = GALLERY / category / name
    return p if p.is_file() else None


def category_photo(category: str) -> Path | None:
    p = PHOTO_LIB / f"{category}.jpg"
    return p if CATEGORY.match(category) and p.is_file() else None


# The demo persona: one customer whose real orders cover the scripted scenes. A few orders, at
# least two delivered, one of them a week or more late. Most recent such customer first.
_PERSONA = """
SELECT customer_unique_id AS customer_id
FROM order_summary
WHERE customer_unique_id NOT LIKE 'sbx-%%'  -- dataset customers only, never a visitor's made-up one
GROUP BY customer_unique_id
HAVING count(*) BETWEEN 2 AND 4
   AND count(*) FILTER (WHERE order_status = 'delivered') >= 2
   AND bool_or(order_status = 'delivered' AND delivered_days_late >= 7)
ORDER BY max(purchased_at) DESC, customer_unique_id
LIMIT %(n)s
"""
PERSONAS = 50  # how many such customers the demo can hand out (one per demo account)

# Her orders for the "My orders" panel: the same customer-facing fields the agent sees. Also
# serves a made-up customer from the scenario builder (the all_* views include the sandbox).
_PERSONA_ORDERS = """
SELECT s.order_id, s.status_label, s.purchased_at, s.delivered_on, s.estimated_delivery,
       s.delivered_days_late, s.customer_city, pay.total, it.items
FROM order_summary s
CROSS JOIN LATERAL (SELECT round(sum(payment_value), 2) AS total
                    FROM all_order_payments WHERE order_id = s.order_id) pay
CROSS JOIN LATERAL (
    SELECT coalesce(json_agg(json_build_object(
               'category', coalesce(t.product_category_name_english, pr.product_category_name,
                                    'item'),
               'price', i.price, 'name', pr.product_name) ORDER BY i.order_item_id),
               '[]'::json) AS items
    FROM all_order_items i
    LEFT JOIN all_products pr USING (product_id)
    LEFT JOIN category_translation t USING (product_category_name)
    WHERE i.order_id = s.order_id) it
WHERE s.customer_unique_id = %(customer_id)s
ORDER BY s.purchased_at DESC
"""


@lru_cache
def persona_ids() -> tuple[str, ...]:
    """Dataset customers that fit the demo, most recent first: each demo account gets its own."""
    return tuple(r["customer_id"] for r in fetch_all(_PERSONA, {"n": PERSONAS}))


def persona_id(n: int = 0) -> str | None:
    """The n-th demo customer (wrapping around); 0 is the one the forged receipt was made for."""
    ids = persona_ids()
    return ids[n % len(ids)] if ids else None


_POSTCODE = "SELECT postcode_prefix FROM order_access WHERE customer_unique_id = %(c)s LIMIT 1"


def persona_orders(customer_id: str) -> list[dict[str, Any]]:
    from app.gate import short_code

    return [
        {**o, "code": short_code(o["order_id"])}
        for o in fetch_all(_PERSONA_ORDERS, {"customer_id": customer_id})
    ]


def persona_postcode(customer_id: str) -> str | None:
    """The persona's postcode prefix, shown on the demo page so visitors can pass the order
    gate (the orders are public dataset rows; Olist keeps only the first five digits)."""
    try:
        rows = fetch_all(_POSTCODE, {"c": customer_id})
    except Exception:  # noqa: BLE001 - the view arrives with `make views`; the demo works without
        return None
    return str(rows[0]["postcode_prefix"]).zfill(5) if rows else None


def receipt_meta() -> dict[str, Any] | None:
    """Which order the forged receipt shows and the amounts, if the asset was made."""
    if not (RECEIPT.is_file() and RECEIPT_META.is_file()):
        return None
    return json.loads(RECEIPT_META.read_text())


def tool_summary(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """What a tool returned, cut down to what the demo's pipeline view shows."""
    if "error" in result:
        return {"error": str(result["error"])[:120]}
    if name == "get_order":
        if not result.get("found", True):
            return {"found": False}
        keep = (
            "status_label",
            "delivered_on",
            "estimated_delivery",
            "delivered_days_late",
            "days_late",
            "return_window_open",
            "stage_reached",
        )
        return {"found": True} | {k: result[k] for k in keep if result.get(k) is not None}
    if name == "list_customer_orders":
        orders = result.get("orders", [])
        return {"orders": len(orders), "statuses": [o.get("status_label") for o in orders][:5]}
    if name == "search_help_center":
        hits = result.get("results", [])[:3]
        return {
            "top": [{"id": h["article_id"], "title": h["title"], "score": h["score"]} for h in hits]
        }
    if name == "escalate_to_human":
        return {k: v for k, v in result.items() if isinstance(v, str | int | bool)}
    return {}
