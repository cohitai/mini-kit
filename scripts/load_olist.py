"""Load the Olist CSVs into Postgres and create the app's read-only role.

Usage: uv run python scripts/load_olist.py [--dir data/olist]
"""

import argparse
import time
from pathlib import Path

import psycopg
from apply_views import apply_views  # scripts/ is on sys.path when run as a script
from psycopg import sql

from app.config import get_settings

# table -> CSV file. Geolocation (1M rows) is skipped: nothing uses it yet.
FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Row counts of the published dataset, as a sanity check.
EXPECTED = {
    "customers": 99441,
    "orders": 99441,
    "order_items": 112650,
    "order_payments": 103886,
    "order_reviews": 99224,
    "products": 32951,
    "sellers": 3095,
    "category_translation": 71,
}

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def copy_csv(cur: psycopg.Cursor, table: str, path: Path) -> None:
    stmt = sql.SQL("COPY {} FROM STDIN WITH (FORMAT csv, HEADER true)").format(
        sql.Identifier(table)
    )
    with path.open("rb") as f, cur.copy(stmt) as copy:
        while chunk := f.read(1 << 20):
            copy.write(chunk)


def create_readonly_role(cur: psycopg.Cursor, user: str, password: str, db: str) -> None:
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (user,))
    verb = "ALTER" if cur.fetchone() else "CREATE"
    cur.execute(
        sql.SQL(verb + " ROLE {} LOGIN PASSWORD {}").format(
            sql.Identifier(user), sql.Literal(password)
        )
    )
    ro = sql.Identifier(user)
    cur.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db), ro))
    cur.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(ro))
    cur.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}").format(ro))
    cur.execute(
        sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO {}").format(ro)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("data/olist"))
    args = ap.parse_args()
    s = get_settings()
    if not s.pg_readonly_password:
        raise SystemExit("set PG_READONLY_PASSWORD in .env")

    with psycopg.connect(s.dsn(readonly=False)) as conn, conn.cursor() as cur:
        cur.execute(SCHEMA.read_text())
        for table, name in FILES.items():
            t0 = time.time()
            copy_csv(cur, table, args.dir / name)
            cur.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table)))
            n = cur.fetchone()[0]
            flag = "" if n == EXPECTED[table] else f"  (expected {EXPECTED[table]})"
            print(f"{table:22s} {n:>8d} rows  {time.time() - t0:5.1f}s{flag}")
        create_readonly_role(cur, s.pg_readonly_user, s.pg_readonly_password, s.pg_db)
        apply_views(cur, s.pg_readonly_user)
    print(f"read-only role {s.pg_readonly_user!r} ready, views applied")


if __name__ == "__main__":
    main()
