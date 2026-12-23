"""Render synthetic order screenshots from real DB rows, with exact labels (Day 4).

Each screenshot shows one real order the way a shop page, an e-mail receipt or the mobile app
would: Brazilian dates (dd/mm/yyyy) and amounts (R$ 1.234,56). A share of them is forged: the
total is edited, which is what verify.py must catch. Labels say what the image shows and what
the DB holds, so the eval can score extraction and verification separately.

Train/eval split is by order_id (a hash), so the same order never lands in both.
Output: data/snapshots/{train,eval}/<order_id>[-forged].png + data/snapshots/labels.jsonl
Needs the `snap` extra and a browser once: uv run --extra snap playwright install chromium
Usage: uv run --extra snap python scripts/render_snapshots.py [--n 250] [--seed minifin]
"""

import argparse
import hashlib
import json
import random
from html import escape
from pathlib import Path
from typing import Any

from app.db import fetch_all

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "snapshots"
EVAL_SHARE = 0.2
FORGED_SHARE = 0.25
LAYOUTS = ("web", "receipt", "app")
VIEWPORT = {"web": (1100, 700), "receipt": (520, 760), "app": (390, 780)}

# Orders with at least one payment, in a seeded order; totals and items come per picked order.
_ORDERS = """
WITH picked AS (
    SELECT order_id, customer_unique_id, order_status, status_label, purchased_at
    FROM order_summary
    ORDER BY md5(order_id || %(seed)s)
    LIMIT %(n)s
)
SELECT p.order_id, p.customer_unique_id AS customer_id, p.order_status, p.status_label,
       p.purchased_at, pay.total, it.items
FROM picked p
CROSS JOIN LATERAL (SELECT round(sum(payment_value), 2) AS total
                    FROM order_payments WHERE order_id = p.order_id) pay
CROSS JOIN LATERAL (
    SELECT coalesce(json_agg(json_build_object(
               'category', coalesce(t.product_category_name_english, pr.product_category_name,
                                    'item'),
               'price', i.price) ORDER BY i.order_item_id), '[]'::json) AS items
    FROM order_items i
    LEFT JOIN products pr USING (product_id)
    LEFT JOIN category_translation t USING (product_category_name)
    WHERE i.order_id = p.order_id) it
WHERE pay.total IS NOT NULL
"""


def split_of(order_id: str) -> str:
    """Deterministic train/eval split by order id."""
    bucket = int(hashlib.sha256(order_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "eval" if bucket < EVAL_SHARE else "train"


def brl(amount: float) -> str:
    """129.9 -> 'R$ 129,90'; 1234.5 -> 'R$ 1.234,50'."""
    us = f"{amount:,.2f}"
    return "R$ " + us.replace(",", "_").replace(".", ",").replace("_", ".")


def forge_total(total: float, rng: random.Random) -> float:
    """An edited amount a customer might try: noticeably different, still plausible."""
    factor = rng.choice([0.5, 1.5, 2.0, 10.0])
    forged = round(total * factor, 2)
    return forged if abs(forged - total) > 0.01 else round(total + 50.0, 2)


_CSS = {
    "web": """
body{margin:0;font-family:Helvetica,Arial,sans-serif;background:#f3f4f6;color:#1f2937}
.top{background:#0b5cad;color:#fff;padding:14px 32px;font-size:20px;font-weight:700}
.wrap{padding:28px 32px}.card{background:#fff;border-radius:8px;padding:24px;max-width:760px}
h1{font-size:22px;margin:0 0 16px}.row{display:flex;justify-content:space-between;padding:6px 0}
.muted{color:#6b7280}.status{display:inline-block;background:#e0f2fe;color:#075985;
padding:3px 10px;border-radius:12px;font-weight:600}.total{font-size:20px;font-weight:700;
border-top:1px solid #e5e7eb;margin-top:12px;padding-top:12px}""",
    "receipt": """
body{margin:0;font-family:Georgia,serif;background:#fff;color:#111}
.wrap{padding:28px}.brand{font-size:24px;letter-spacing:2px;text-align:center}
.muted{color:#555;font-size:13px}.row{display:flex;justify-content:space-between;
padding:5px 0;border-bottom:1px dotted #bbb}.total{font-weight:700;font-size:18px}""",
    "app": """
body{margin:0;font-family:-apple-system,Roboto,sans-serif;background:#111827;color:#f9fafb}
.wrap{padding:20px}.bar{font-size:17px;font-weight:600;margin-bottom:18px}
.card{background:#1f2937;border-radius:14px;padding:16px;margin-bottom:12px}
.muted{color:#9ca3af;font-size:13px}.row{display:flex;justify-content:space-between;
padding:4px 0}.status{color:#34d399;font-weight:600}.total{font-size:22px;font-weight:700}""",
}


def render_html(
    order: dict[str, Any], shown_total: float, layout: str, brand: str = "Loja Aurora"
) -> str:
    """The page for one order. Every value is escaped: DB text never becomes markup."""
    oid = escape(order["order_id"])
    date = order["purchased_at"].strftime("%d/%m/%Y")
    status = escape(order["status_label"])
    total = brl(shown_total)
    items = "".join(
        f'<div class="row"><span>{escape(str(it["category"]).replace("_", " "))}</span>'
        f"<span>{brl(float(it['price']))}</span></div>"
        for it in order["items"]
    )
    if layout == "web":
        body = (
            f'<div class="top">{escape(brand)} Shop</div><div class="wrap"><div class="card">'
            f'<h1>Order details</h1><div class="row"><span class="muted">Order number</span>'
            f'<span>{oid}</span></div><div class="row"><span class="muted">Placed on</span>'
            f'<span>{date}</span></div><div class="row"><span class="muted">Status</span>'
            f'<span class="status">{status}</span></div><h3>Items</h3>{items}'
            f'<div class="row total"><span>Total paid</span><span>{total}</span></div>'
            "</div></div>"
        )
    elif layout == "receipt":
        body = (
            f'<div class="wrap"><div class="brand">{escape(brand.upper())}</div>'
            '<p class="muted" style="text-align:center">Thank you for your purchase!</p>'
            f'<p class="muted">Order #{oid}<br>Date: {date}<br>Status: {status}</p>{items}'
            f'<div class="row total"><span>TOTAL</span><span>{total}</span></div></div>'
        )
    else:
        body = (
            '<div class="wrap"><div class="bar">‹ My orders</div><div class="card">'
            f'<div class="muted">Order</div><div>{oid}</div></div><div class="card">'
            f'<div class="row"><span class="muted">{date}</span>'
            f'<span class="status">{status}</span></div>{items}</div><div class="card">'
            f'<div class="muted">Total</div><div class="total">{total}</div></div></div>'
        )
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><style>{_CSS[layout]}</style>"
        f"</head><body>{body}</body></html>"
    )


def label_for(order: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """What the screenshot will show, next to what the DB holds."""
    total = float(order["total"])
    forged = rng.random() < FORGED_SHARE
    shown = forge_total(total, rng) if forged else total
    split = split_of(order["order_id"])
    name = f"{order['order_id']}{'-forged' if forged else ''}.png"
    return {
        "file": f"{split}/{name}",
        "split": split,
        "layout": rng.choice(LAYOUTS),
        "order_id": order["order_id"],
        "customer_id": order["customer_id"],
        "status_shown": order["status_label"],
        "order_status": order["order_status"],
        "purchase_date": order["purchased_at"].date().isoformat(),
        "total_shown": shown,
        "total_db": total,
        "forged": forged,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--seed", default="minifin")
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright  # optional dependency (`snap` extra)

    orders = fetch_all(_ORDERS, {"n": args.n, "seed": args.seed})
    for split in ("train", "eval"):
        (OUT / split).mkdir(parents=True, exist_ok=True)

    labels = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for order in orders:
            rng = random.Random(f"{args.seed}:{order['order_id']}")
            label = label_for(order, rng)
            w, h = VIEWPORT[label["layout"]]
            page = browser.new_page(viewport={"width": w, "height": h})
            page.set_content(render_html(order, label["total_shown"], label["layout"]))
            page.screenshot(path=str(OUT / label["file"]), full_page=True)
            page.close()
            labels.append(label)
        browser.close()

    (OUT / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels))
    n_eval = sum(r["split"] == "eval" for r in labels)
    n_forged = sum(r["forged"] for r in labels)
    print(
        f"{len(labels)} screenshots ({n_eval} eval, {len(labels) - n_eval} train; "
        f"{n_forged} forged) -> {OUT.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
