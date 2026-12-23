"""Bring a shop's own data to Mini-kit (the guide: onboarding/README.md).

    uv run python scripts/onboard.py check  <folder>             # validate, nothing is written
    uv run python scripts/onboard.py load   <folder> [--replace] # into its own schema shop_<slug>
    uv run --extra rag python scripts/onboard.py index <folder>  # its help centre into pgvector

Then SHOP=<slug> in .env points the assistant at that shop. Loading needs a clean `check`;
the agent only ever reads the shop through the read-only role, with the same constant SQL.
"""

import argparse
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.onboarding import Report, check_folder  # noqa: E402

TABLES = """
CREATE TABLE orders (
    order_id text PRIMARY KEY,
    customer_id text NOT NULL,
    status text NOT NULL,
    ordered_at timestamp NOT NULL,
    paid_at timestamp,
    shipped_at timestamp,
    delivered_at timestamp,
    estimated_delivery date,
    postcode text NOT NULL,
    city text,
    region text,
    country text
);
CREATE TABLE order_items (
    order_id text NOT NULL REFERENCES orders,
    line int NOT NULL,
    product_id text NOT NULL,
    product_name text NOT NULL,
    category text,
    quantity int NOT NULL DEFAULT 1,
    unit_price numeric(12, 2) NOT NULL,
    shipping_cost numeric(12, 2),
    PRIMARY KEY (order_id, line)
);
CREATE TABLE payments (
    seq serial PRIMARY KEY,
    order_id text NOT NULL REFERENCES orders,
    method text NOT NULL,
    amount numeric(12, 2) NOT NULL,
    installments int
);
CREATE TABLE shop_config (key text PRIMARY KEY, value jsonb NOT NULL);
"""


def schema_name(slug: str) -> str:
    return "shop_" + slug.replace("-", "_")


def print_report(r: Report) -> None:
    for e in r.errors:
        print(f"  ERROR    {e}")
    for w in r.warnings:
        print(f"  warning  {w}")
    s = r.stats
    if s:
        print(
            f"\n  {s.get('orders', 0)} orders from {s.get('customers', 0)} customers "
            f"{s.get('by_status', {})}, {s.get('item_lines', 0)} item lines, "
            f"{s.get('payments', 0)} payments, {s.get('articles', 0)} help-centre articles"
        )
    verdict = (
        "OK, ready to load" if r.ok else f"{len(r.errors)} error(s): fix them, run check again"
    )
    print(f"\n  {verdict}" + (f" ({len(r.warnings)} warning(s) to look at)" if r.warnings else ""))


def cmd_check(folder: Path) -> int:
    r, _ = check_folder(folder)
    print_report(r)
    return 0 if r.ok else 1


def _naive(dt):
    return dt.replace(tzinfo=None) if dt is not None and dt.tzinfo else dt


def cmd_load(folder: Path, replace: bool) -> int:
    import json

    import psycopg
    from psycopg import sql

    from app.config import get_settings

    r, data = check_folder(folder)
    if not r.ok:
        print_report(r)
        print("\n  not loaded: `check` must pass first")
        return 1
    shop, s = data["shop"], get_settings()
    schema = schema_name(shop["slug"])
    with psycopg.connect(s.dsn(readonly=False)) as conn, conn.cursor() as cur:
        exists = cur.execute(
            "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s", (schema,)
        ).fetchone()
        if exists and not replace:
            print(f"  {schema} already exists; run again with --replace to overwrite it")
            return 1
        ident = sql.Identifier(schema)
        cur.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(ident))
        cur.execute(sql.SQL("CREATE SCHEMA {}").format(ident))
        cur.execute(sql.SQL("SET LOCAL search_path TO {}").format(ident))
        cur.execute(TABLES)
        with cur.copy(
            "COPY orders (order_id, customer_id, status, ordered_at, paid_at, shipped_at, "
            "delivered_at, estimated_delivery, postcode, city, region, country) FROM STDIN"
        ) as copy:
            for o in data["orders"].values():
                est = o["estimated_delivery"]
                copy.write_row((
                    o["order_id"], o["customer_id"], o["status"], _naive(o["ordered_at"]),
                    _naive(o["paid_at"]), _naive(o["shipped_at"]), _naive(o["delivered_at"]),
                    est.date() if est else None, o["postcode"], o.get("city") or None,
                    o.get("region") or None, (o.get("country") or "").upper() or None,
                ))  # fmt: skip
        with cur.copy(
            "COPY order_items (order_id, line, product_id, product_name, category, quantity, "
            "unit_price, shipping_cost) FROM STDIN"
        ) as copy:
            for i in data["items"]:
                copy.write_row((
                    i["order_id"], int(i["line"]), i["product_id"], i["product_name"],
                    i.get("category") or None, int(i.get("quantity") or 1), i["unit_price"],
                    i.get("shipping_cost") or None,
                ))  # fmt: skip
        with cur.copy("COPY payments (order_id, method, amount, installments) FROM STDIN") as copy:
            for p in data["payments"]:
                copy.write_row(
                    (p["order_id"], p["method"], p["amount"], p.get("installments") or None)
                )
        for key, value in shop.items():
            cur.execute(
                "INSERT INTO shop_config VALUES (%s, %s)", (key, json.dumps(value, default=str))
            )
        cur.execute((ROOT / "db" / "shop_views.sql").read_text())
        ro = sql.Identifier(s.pg_readonly_user)
        cur.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(ident, ro))
        cur.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA {} TO {}").format(ident, ro))
    print(f"  loaded into schema {schema}: {r.stats}")
    print(f"  next: onboard.py index {folder}, then SHOP={shop['slug']} in .env")
    return 0


def cmd_index(folder: Path) -> int:
    import psycopg
    from pgvector.psycopg import register_vector
    from psycopg import sql

    from app.config import get_settings
    from app.kb import load_chunks
    from app.tools.rag import embed

    shop = tomllib.loads((folder / "shop.toml").read_text())
    schema, s = schema_name(shop["slug"]), get_settings()
    chunks = load_chunks(folder / "help-center")
    vecs = embed([c.text for c in chunks])
    with psycopg.connect(s.dsn(readonly=False)) as conn, conn.cursor() as cur:
        register_vector(conn)
        ident = sql.Identifier(schema)
        cur.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(ident))
        cur.execute("DROP TABLE IF EXISTS kb_chunks")
        cur.execute(
            sql.SQL(
                "CREATE TABLE kb_chunks (article_id text, title text, chunk_idx int, "
                "content text, embedding vector({}), PRIMARY KEY (article_id, chunk_idx))"
            ).format(sql.Literal(s.embed_dim))
        )
        with cur.copy("COPY kb_chunks FROM STDIN") as copy:
            for c, vec in zip(chunks, vecs, strict=True):
                copy.write_row((c.article_id, c.title, c.idx, c.content, str(vec)))
        cur.execute(
            sql.SQL("GRANT SELECT ON kb_chunks TO {}").format(sql.Identifier(s.pg_readonly_user))
        )
    print(f"  indexed {len({c.article_id for c in chunks})} articles ({len(chunks)} sections) "
          f"into {schema}.kb_chunks")  # fmt: skip
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["check", "load", "index"])
    ap.add_argument("folder", type=Path, help="folder with shop.toml, the CSV files, help-center/")
    ap.add_argument("--replace", action="store_true", help="load: overwrite an existing shop")
    a = ap.parse_args()
    if not a.folder.is_dir():
        sys.exit(f"{a.folder}: not a folder")
    print(f"{a.command}: {a.folder}\n")
    if a.command == "check":
        sys.exit(cmd_check(a.folder))
    if a.command == "load":
        sys.exit(cmd_load(a.folder, a.replace))
    sys.exit(cmd_index(a.folder))


if __name__ == "__main__":
    main()
