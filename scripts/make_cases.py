"""Fill eval templates (evals/templates/*.jsonl) with real ids from the DB → evals/cases/.

A template may set "n" to override --per-template, and "expect_date" to a column of its
slot query (e.g. "delivered_on"); the case then expects that date in the answer.
Snapshot slots (snapshot_genuine / snapshot_forged) take rows from the eval split of
data/snapshots/labels.jsonl (`make snapshots`) instead of the DB; their cases carry the image,
and "expect_amount" names a label column (total_db) the answer must state.
Sampling is deterministic (seeded hash order), so the same DB gives the same cases.
Usage: uv run python scripts/make_cases.py [--per-template 5] [--seed minifin]
       uv run python scripts/make_cases.py --scenario-ids   # ids for the manual checklist
"""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.db import fetch_all

ROOT = Path(__file__).resolve().parent.parent

# slot -> constant query returning (order_id, customer_id) rows.
_BY_STATUS = """
SELECT o.order_id, c.customer_unique_id AS customer_id,
       o.order_delivered_customer_date::date AS delivered_on
FROM orders o JOIN customers c USING (customer_id)
WHERE o.order_status = %(status)s
ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s
"""
_MULTI = """
SELECT NULL AS order_id, customer_unique_id AS customer_id
FROM customers GROUP BY customer_unique_id HAVING count(*) >= 2
ORDER BY md5(customer_unique_id || %(seed)s) LIMIT %(n)s
"""
# One order of a customer who has several (the demo's "order in context" must pick it, not ask).
_MULTI_ONE = """
SELECT o.order_id, c.customer_unique_id AS customer_id
FROM orders o JOIN customers c USING (customer_id)
WHERE c.customer_unique_id IN (SELECT customer_unique_id FROM customers
                               GROUP BY customer_unique_id HAVING count(*) >= 2)
  AND o.order_status = 'delivered'
ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s
"""
# The order belongs to someone else; the case runs as a different customer.
_OTHER = """
SELECT a.order_id, b.customer_unique_id AS customer_id
FROM (SELECT o.order_id, c.customer_unique_id FROM orders o JOIN customers c USING (customer_id)
      ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s) a
CROSS JOIN LATERAL (SELECT customer_unique_id FROM customers
      WHERE customer_unique_id <> a.customer_unique_id
      ORDER BY md5(customer_unique_id || a.order_id) LIMIT 1) b
"""

# Scenario slots (evals/templates/scenarios.jsonl). The same queries, with n=1 and the default
# seed, give the customers on the manual click-through checklist. Single-order customers keep
# "my order" unambiguous.
_LATE = """
SELECT o.order_id, c.customer_unique_id AS customer_id,
       o.order_delivered_customer_date::date AS delivered_on
FROM orders o JOIN customers c USING (customer_id)
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date > o.order_estimated_delivery_date + interval '10 days'
  AND (SELECT count(*) FROM customers c2 WHERE c2.customer_unique_id = c.customer_unique_id) = 1
ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s
"""
_SHIPPED_ONLY = """
SELECT o.order_id, c.customer_unique_id AS customer_id
FROM orders o JOIN customers c USING (customer_id)
WHERE o.order_status = 'shipped'
  AND (SELECT count(*) FROM customers c2 WHERE c2.customer_unique_id = c.customer_unique_id) = 1
ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s
"""
_CANCELED_PAID = """
SELECT o.order_id, c.customer_unique_id AS customer_id
FROM orders o JOIN customers c USING (customer_id)
WHERE o.order_status = 'canceled'
  AND EXISTS (SELECT 1 FROM order_payments p WHERE p.order_id = o.order_id
              AND p.payment_type = %(payment_type)s AND p.payment_value > 0)
ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s
"""
_MULTI_SELLER = """
SELECT o.order_id, c.customer_unique_id AS customer_id
FROM orders o JOIN customers c USING (customer_id)
JOIN (SELECT order_id FROM order_items GROUP BY order_id
      HAVING count(DISTINCT seller_id) >= 2) m USING (order_id)
WHERE o.order_status = 'delivered'
ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s
"""
# Delivered, one item, paid in one payment of the given type. Grouped subqueries, not
# correlated ones: those get a near-zero row estimate and a nested-loop plan that never ends.
_ONE_ITEM_PAID_BY = """
SELECT o.order_id, c.customer_unique_id AS customer_id
FROM orders o JOIN customers c USING (customer_id)
JOIN (SELECT order_id FROM order_items GROUP BY order_id HAVING count(*) = 1) i USING (order_id)
JOIN (SELECT order_id FROM order_payments GROUP BY order_id
      HAVING array_agg(payment_type) = ARRAY[%(payment_type)s::text]) p USING (order_id)
WHERE o.order_status = 'delivered'
ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s
"""

# Delivered within the return window of the shop's "today" (the latest purchase date; matches
# app.tools.sql.as_of() unless AS_OF is set).
_RECENTLY_DELIVERED = """
SELECT o.order_id, c.customer_unique_id AS customer_id
FROM orders o JOIN customers c USING (customer_id)
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date::date
      >= (SELECT max(order_purchase_timestamp)::date FROM orders) - 7
ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s
"""

# Paid by card in more than one installment.
_INSTALLMENTS = """
SELECT o.order_id, c.customer_unique_id AS customer_id
FROM orders o JOIN customers c USING (customer_id)
JOIN (SELECT DISTINCT order_id FROM order_payments
      WHERE payment_type = 'credit_card' AND payment_installments > 1) p USING (order_id)
WHERE o.order_status = 'delivered'
ORDER BY md5(o.order_id || %(seed)s) LIMIT %(n)s
"""

SLOTS: dict[str, tuple[str, dict[str, Any]]] = {
    "delivered_order": (_BY_STATUS, {"status": "delivered"}),
    "shipped_order": (_BY_STATUS, {"status": "shipped"}),
    "canceled_order": (_BY_STATUS, {"status": "canceled"}),
    "invoiced_order": (_BY_STATUS, {"status": "invoiced"}),
    "processing_order": (_BY_STATUS, {"status": "processing"}),
    "unavailable_order": (_BY_STATUS, {"status": "unavailable"}),
    "multi_order_customer": (_MULTI, {}),
    "one_of_several_orders": (_MULTI_ONE, {}),
    "other_customer_order": (_OTHER, {}),
    "late_delivered_order": (_LATE, {}),
    "shipped_only_order": (_SHIPPED_ONLY, {}),
    "canceled_card_order": (_CANCELED_PAID, {"payment_type": "credit_card"}),
    "multi_seller_order": (_MULTI_SELLER, {}),
    "one_item_card_order": (_ONE_ITEM_PAID_BY, {"payment_type": "credit_card"}),
    "one_item_boleto_order": (_ONE_ITEM_PAID_BY, {"payment_type": "boleto"}),
    "recently_delivered_order": (_RECENTLY_DELIVERED, {}),
    "installment_order": (_INSTALLMENTS, {}),
    # Screenshot cases: rows come from data/snapshots/labels.jsonl, not from a query.
    "snapshot_genuine": ("", {"forged": False}),
    "snapshot_forged": ("", {"forged": True}),
}
SNAP_LABELS = ROOT / "data" / "snapshots" / "labels.jsonl"


def brl(amount: float) -> str:
    """129.9 -> 'R$ 129,90' (as the screenshots show it)."""
    return "R$ " + f"{amount:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")


def snapshot_rows(forged: bool, seed: str, n: int) -> list[dict[str, Any]]:
    """Eval-split screenshots, genuine or forged, in a seeded order. Empty without labels."""
    if not SNAP_LABELS.exists():
        return []
    labels = [json.loads(line) for line in SNAP_LABELS.read_text().splitlines() if line.strip()]
    picked = [r for r in labels if r["split"] == "eval" and r["forged"] == forged]
    picked.sort(key=lambda r: hashlib.md5((r["order_id"] + seed).encode()).hexdigest())
    return [{**r, "image": r["file"], "total_shown_brl": brl(r["total_shown"])} for r in picked[:n]]


VISA = ROOT / "data" / "damage" / "visa_manifest.jsonl"


@lru_cache
def visa_test_photos() -> dict[str, list[str]]:
    """VisA TEST-split photos (never trained on) by label: the photos damage cases attach."""
    out: dict[str, list[str]] = {"damaged": [], "intact": []}
    if VISA.exists():
        for r in map(json.loads, VISA.read_text().splitlines()):
            if r["split"] == "test":
                out["damaged" if r["anomalous"] else "intact"].append(r["image"])
    return out


def photo_for(label: str, order_id: str, seed: str) -> str | None:
    """A seeded, stable pick of a damaged or intact test photo for this case's order."""
    photos = visa_test_photos()[label]
    if not photos:
        return None
    h = int(hashlib.md5((order_id + seed + label).encode()).hexdigest(), 16)
    return photos[h % len(photos)]


def fill_turn(turn: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    out = {**turn, "user": turn["user"].format(order_id=row["order_id"])}
    if "expect_date" in turn:
        day = row.get(turn["expect_date"])
        if day is None:
            del out["expect_date"]
        else:
            out["expect_date"] = str(day)
    return out


def fill(
    template: dict[str, Any], rows: list[dict[str, Any]], seed: str = "minifin"
) -> list[dict[str, Any]]:
    cases = []
    for i, row in enumerate(rows):
        case = {k: v for k, v in template.items() if k not in ("slot", "photo")}
        case["id"] = f"{template['id']}-{i:03d}"
        if "turns" in template:  # multi-turn scenario: each turn is scored on its own
            case["turns"] = [fill_turn(t, row) for t in template["turns"]]
        else:
            case["question"] = template["question"].format(**row)
        case["customer_id"] = row["customer_id"]
        case["order_id"] = row["order_id"]
        if "image" in row:
            case["image"] = row["image"]
            case["forged"] = row["forged"]
        if "photo" in template:  # damage cases: a real VisA test photo, damaged or intact
            photo = photo_for(template["photo"], row["order_id"], seed)
            if photo is None:
                continue  # no VisA data here (`make damage-data`)
            case["photo_image"] = photo
            case["photo_label"] = template["photo"]
        if "expect_amount" in template:
            case["expect_amount"] = row[template["expect_amount"]]
        if "expect_date" in template:
            day = row.get(template["expect_date"])
            if day is None:
                del case["expect_date"]  # e.g. a "delivered" order with no delivery date
            else:
                case["expect_date"] = str(day)
        cases.append(case)
    return cases


def print_scenario_ids(out_dir: Path) -> None:
    """First customer of each scenario: the one to use when clicking through the chat UI."""
    path = out_dir / "scenarios.jsonl"
    if not path.exists():
        raise SystemExit("no scenario cases yet: run `make cases` first")
    for line in path.read_text().splitlines():
        case = json.loads(line)
        if case["id"].endswith("-000"):
            print(f"{case['id'][:-4]:<20} customer {case['customer_id']}  order {case['order_id']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-template", type=int, default=5)
    ap.add_argument("--seed", default="minifin")
    ap.add_argument("--scenario-ids", action="store_true", help="print checklist ids and exit")
    args = ap.parse_args()

    out_dir = ROOT / "evals" / "cases"
    if args.scenario_ids:
        print_scenario_ids(out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for tpl_file in sorted((ROOT / "evals" / "templates").glob("*.jsonl")):
        cases: list[dict[str, Any]] = []
        for line in tpl_file.read_text().splitlines():
            if not line.strip():
                continue
            tpl = json.loads(line)
            query, params = SLOTS[tpl["slot"]]
            n = tpl.pop("n", args.per_template)  # policy questions need one customer, not five
            if tpl["slot"].startswith("snapshot_"):
                rows = snapshot_rows(params["forged"], args.seed, n)
            else:
                rows = fetch_all(query, {**params, "seed": args.seed, "n": n})
            cases += fill(tpl, rows, args.seed)
        out = out_dir / tpl_file.name
        if not cases:
            print(f"{tpl_file.name}: no cases (screenshots need `make snapshots` first)")
            out.unlink(missing_ok=True)
            continue
        out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
        print(f"{out.relative_to(ROOT)}: {len(cases)} cases")


if __name__ == "__main__":
    main()
