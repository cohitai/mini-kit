"""Checks a shop's onboarding files (onboarding/README.md) before anything touches the database.

Pure Python, no database: `scripts/onboard.py check` runs it, and the admin upload page can use
it later. Errors stop a load; warnings are things a person should look at.
"""

import csv
import re
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from app.kb import CITATION, parse

STATUSES = ("placed", "paid", "preparing", "shipped", "delivered", "canceled")
ORDER_COLS = ("order_id", "customer_id", "status", "ordered_at", "postcode")
ORDER_OPTIONAL = (
    "paid_at", "shipped_at", "delivered_at", "estimated_delivery", "city", "region", "country"
)  # fmt: skip
ITEM_COLS = ("order_id", "line", "product_id", "product_name", "unit_price")
ITEM_OPTIONAL = ("category", "quantity", "shipping_cost")
PAYMENT_COLS = ("order_id", "method", "amount")
PAYMENT_OPTIONAL = ("installments",)
SHOP_KEYS = ("slug", "name", "country", "currency", "languages", "timezone")
POLICY_KEYS = ("return_window_days", "damage_report_days")
# Personal data the assistant never needs; a file carrying it is refused (onboarding/README.md).
PERSONAL = re.compile(
    r"^(first_?name|last_?name|full_?name|name|customer_name|e-?mail|email_address|phone|"
    r"telephone|mobile|address|street|address_line_?\d?|house_number|iban|card_number)$"
)
EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", re.I)
SLUG = re.compile(r"^[a-z][a-z0-9-]{1,30}$")
MAX_PER_KIND = 15  # show the first few of each kind of problem, then a count


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    _seen: Counter = field(default_factory=Counter)

    def add(self, level: str, kind: str, message: str) -> None:
        self._seen[(level, kind)] += 1
        n = self._seen[(level, kind)]
        target = self.errors if level == "error" else self.warnings
        if n <= MAX_PER_KIND:
            target.append(message)
        elif n == MAX_PER_KIND + 1:
            target.append(f"... more like this ({kind}); fix the ones above and run check again")

    @property
    def ok(self) -> bool:
        return not self.errors


def _dt(value: str) -> datetime | None:
    v = value.strip()
    if not v:
        return None
    return datetime.fromisoformat(v.replace("Z", "+00:00"))


def _money(value: str) -> Decimal:
    d = Decimal(value.strip())
    if d < 0:
        raise InvalidOperation
    return d


def read_csv(path: Path, required: tuple[str, ...], optional: tuple[str, ...], r: Report):
    """Rows as dicts (line numbers as in a spreadsheet), or None if the file can't be used."""
    if not path.exists():
        r.add("error", "missing file", f"{path.name}: file not found")
        return None
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        r.add("error", "encoding", f"{path.name}: not UTF-8; save it as 'CSV UTF-8'")
        return None
    reader = csv.DictReader(text.splitlines())
    cols = [c.strip().lower() for c in reader.fieldnames or []]
    for c in cols:
        if PERSONAL.match(c):
            r.add(
                "error",
                "personal data",
                f"{path.name}: column '{c}' looks like personal data. Mini-kit never needs "
                "names, e-mails, phone numbers or street addresses; remove the column.",
            )
    missing = [c for c in required if c not in cols]
    if missing:
        r.add("error", "columns", f"{path.name}: missing column(s): {', '.join(missing)}")
        return None
    unknown = [c for c in cols if c not in required + optional and not PERSONAL.match(c)]
    if unknown:
        r.add(
            "warning", "columns", f"{path.name}: column(s) not used, ignored: {', '.join(unknown)}"
        )
    rows = []
    for i, raw in enumerate(reader, start=2):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items()}
        for k, v in row.items():
            if EMAIL.search(v):
                r.add(
                    "error", "e-mail", f"{path.name} row {i}: an e-mail address in '{k}'; remove it"
                )
        row["_line"] = i
        rows.append(row)
    if not rows:
        r.add("error", "empty", f"{path.name}: no rows")
    return rows


def check_shop(path: Path, r: Report) -> dict[str, Any] | None:
    if not path.exists():
        r.add("error", "missing file", "shop.toml: file not found")
        return None
    try:
        shop = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        r.add("error", "toml", f"shop.toml: {e}")
        return None
    for k in SHOP_KEYS:
        if not shop.get(k):
            r.add("error", "shop", f"shop.toml: '{k}' is missing")
    policies = shop.get("policies", {})
    for k in POLICY_KEYS:
        if not isinstance(policies.get(k), int) or policies[k] < 0:
            r.add("error", "shop", f"shop.toml: [policies] {k} must be a whole number of days")
    if shop.get("slug") and not SLUG.match(str(shop["slug"])):
        r.add("error", "shop", "shop.toml: slug must be lowercase letters, digits and dashes")
    if shop.get("currency") and not re.fullmatch(r"[A-Z]{3}", str(shop["currency"])):
        r.add("error", "shop", "shop.toml: currency must be a 3-letter code like EUR or GBP")
    if shop.get("country") and not re.fullmatch(r"[A-Z]{2}", str(shop["country"])):
        r.add("error", "shop", "shop.toml: country must be a 2-letter code like PT or GB")
    return shop


def check_orders(rows: list[dict[str, str]], shop: dict[str, Any] | None, r: Report):
    orders: dict[str, dict[str, Any]] = {}
    keys: dict[str, str] = {}
    for row in rows:
        where = f"orders.csv row {row['_line']}"
        oid = row["order_id"]
        for c in ORDER_COLS:
            if not row.get(c):
                r.add("error", "empty", f"{where}: '{c}' is empty")
        if not oid:
            continue
        if oid in orders:
            r.add("error", "duplicate", f"{where}: order_id {oid} appears twice")
            continue
        key = re.sub(r"[^0-9A-Za-z]", "", oid)[:8].upper()
        if len(key) < 8:
            r.add(
                "warning",
                "short id",
                f"{where}: order_id {oid} has fewer than 8 letters/digits; the order gate "
                "(code + postcode) needs 8, so give such orders a longer id or prefix",
            )
        elif key in keys:
            r.add(
                "error",
                "gate code",
                f"{where}: orders {keys[key]} and {oid} share their first 8 letters/digits, "
                "so their order-gate codes would collide",
            )
        else:
            keys[key] = oid
        status = row["status"].lower()
        if status and status not in STATUSES:
            r.add(
                "error",
                "status",
                f"{where}: status '{row['status']}' unknown; use one of {', '.join(STATUSES)}",
            )
        dates: dict[str, Any] = {}
        for c in ("ordered_at", "paid_at", "shipped_at", "delivered_at", "estimated_delivery"):
            try:
                dates[c] = _dt(row.get(c, ""))
            except ValueError:
                r.add(
                    "error",
                    "date",
                    f"{where}: '{c}' = '{row[c]}' is not a date; use YYYY-MM-DD or "
                    "YYYY-MM-DD HH:MM",
                )
                dates[c] = None
        _order_sanity(where, status, dates, r)
        if shop and row.get("country") and row["country"].upper() != str(shop.get("country")):
            r.add("warning", "country", f"{where}: country {row['country']} differs from shop.toml")
        orders[oid] = {**row, "status": status, **dates}
    r.stats["orders"] = len(orders)
    r.stats["customers"] = len({o["customer_id"] for o in orders.values()})
    r.stats["by_status"] = dict(Counter(o["status"] for o in orders.values()))
    return orders


def _order_sanity(where: str, status: str, d: dict[str, Any], r: Report) -> None:
    def day(x: Any) -> date | None:
        return x.date() if isinstance(x, datetime) else x

    o, p, s, dv = (day(d[k]) for k in ("ordered_at", "paid_at", "shipped_at", "delivered_at"))
    for name, later in (("paid_at", p), ("shipped_at", s), ("delivered_at", dv)):
        if o and later and later < o:
            r.add("warning", "date order", f"{where}: {name} is before ordered_at")
    if s and dv and dv < s:
        r.add("warning", "date order", f"{where}: delivered_at is before shipped_at")
    if status == "delivered" and not dv:
        r.add("warning", "status/date", f"{where}: status delivered but no delivered_at")
    if status == "shipped" and not s:
        r.add("warning", "status/date", f"{where}: status shipped but no shipped_at")
    if status in ("placed", "paid", "preparing", "shipped") and dv:
        r.add("warning", "status/date", f"{where}: status {status} but delivered_at is set")


def check_items(rows: list[dict[str, str]], orders: dict[str, Any], r: Report):
    totals: dict[str, Decimal] = defaultdict(Decimal)
    seen: set[tuple[str, str]] = set()
    for row in rows:
        where = f"order_items.csv row {row['_line']}"
        for c in ITEM_COLS:
            if not row.get(c):
                r.add("error", "empty", f"{where}: '{c}' is empty")
        oid = row.get("order_id", "")
        if oid and oid not in orders:
            r.add("error", "unknown order", f"{where}: order {oid} is not in orders.csv")
        if (oid, row.get("line", "")) in seen:
            r.add("error", "duplicate", f"{where}: order {oid} line {row.get('line')} twice")
        seen.add((oid, row.get("line", "")))
        if row.get("line") and not row["line"].isdigit():
            r.add("error", "number", f"{where}: line must be a whole number")
        try:
            qty = int(row.get("quantity") or 1)
            if qty < 1:
                raise ValueError
        except ValueError:
            r.add("error", "number", f"{where}: quantity must be a whole number of at least 1")
            qty = 1
        try:
            price = _money(row.get("unit_price") or "0")
            ship = _money(row.get("shipping_cost") or "0")
            totals[oid] += price * qty + ship
        except InvalidOperation:
            r.add(
                "error",
                "number",
                f"{where}: unit_price / shipping_cost must be numbers like 24.90 (no currency "
                "sign, dot as decimal mark)",
            )
    for oid in orders:
        if oid not in totals:
            r.add("warning", "no items", f"order {oid} has no lines in order_items.csv")
    r.stats["item_lines"] = len(rows)
    return totals


def check_payments(
    rows: list[dict[str, str]], orders: dict[str, Any], totals: dict[str, Decimal], r: Report
) -> None:
    paid: dict[str, Decimal] = defaultdict(Decimal)
    for row in rows:
        where = f"payments.csv row {row['_line']}"
        for c in PAYMENT_COLS:
            if not row.get(c):
                r.add("error", "empty", f"{where}: '{c}' is empty")
        oid = row.get("order_id", "")
        if oid and oid not in orders:
            r.add("error", "unknown order", f"{where}: order {oid} is not in orders.csv")
        try:
            paid[oid] += _money(row.get("amount") or "0")
        except InvalidOperation:
            r.add("error", "number", f"{where}: amount must be a number like 48.30")
    for oid, amount in paid.items():
        if oid in totals and abs(amount - totals[oid]) > Decimal("0.01"):
            r.add(
                "warning",
                "totals",
                f"order {oid}: payments add up to {amount}, items + shipping to {totals[oid]}",
            )
    r.stats["payments"] = len(rows)


def check_help_center(folder: Path, r: Report) -> None:
    if not folder.is_dir():
        r.add("error", "missing file", "help-center/: folder not found")
        return
    ids: dict[str, str] = {}
    cited: dict[str, set[str]] = defaultdict(set)
    for path in sorted(folder.glob("*.md")):
        try:
            meta, sections = parse(path)
        except ValueError:
            r.add(
                "error", "article", f"help-center/{path.name}: needs front matter between --- lines"
            )
            continue
        for k in ("id", "title"):
            if not meta.get(k):
                r.add("error", "article", f"help-center/{path.name}: front matter needs '{k}'")
        aid = meta.get("id", "")
        if aid and not re.fullmatch(r"[a-z0-9-]+", aid):
            r.add("error", "article", f"help-center/{path.name}: id must be lowercase-with-dashes")
        if aid in ids:
            r.add("error", "article", f"help-center/{path.name}: id '{aid}' also in {ids[aid]}")
        ids[aid] = path.name
        for s in sections:
            for ref in CITATION.findall(s):
                cited[ref].add(path.name)
    if not ids:
        r.add("error", "empty", "help-center/: no .md articles")
    for ref, files in cited.items():
        if ref not in ids:
            r.add("warning", "citation", f"help-center: [kb:{ref}] in {', '.join(sorted(files))} "
                  "points to no article")  # fmt: skip
    r.stats["articles"] = len(ids)


def check_folder(folder: Path) -> tuple[Report, dict[str, Any]]:
    """Everything in one go. Returns the report and the parsed data (for `load`)."""
    r = Report()
    shop = check_shop(folder / "shop.toml", r)
    orows = read_csv(folder / "orders.csv", ORDER_COLS, ORDER_OPTIONAL, r)
    irows = read_csv(folder / "order_items.csv", ITEM_COLS, ITEM_OPTIONAL, r)
    prows = None
    if (folder / "payments.csv").exists():
        prows = read_csv(folder / "payments.csv", PAYMENT_COLS, PAYMENT_OPTIONAL, r)
    orders = check_orders(orows, shop, r) if orows is not None else {}
    totals = check_items(irows, orders, r) if irows is not None else {}
    if prows is not None:
        check_payments(prows, orders, totals, r)
    check_help_center(folder / "help-center", r)
    return r, {"shop": shop, "orders": orders, "items": irows or [], "payments": prows or []}
