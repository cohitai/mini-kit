"""(Re)create the views in db/views.sql (after the sandbox tables of db/sandbox.sql) and set
the grants: the read-only role reads the views; the sandbox role may only write the sandbox.

`make data` runs this after loading; run it alone (`make views`) after pulling a change to
db/views.sql. Usage: uv run python scripts/apply_views.py
"""

from pathlib import Path

import psycopg
from psycopg import sql

from app.config import get_settings

DB = Path(__file__).resolve().parent.parent / "db"
VIEWS = DB / "views.sql"
SANDBOX = DB / "sandbox.sql"
READ_VIEWS = [
    "order_summary",
    "all_order_items",
    "all_order_payments",
    "all_products",
    "order_access",
]


def apply_views(cur: psycopg.Cursor, readonly_user: str) -> None:
    cur.execute(SANDBOX.read_text())
    cur.execute(VIEWS.read_text())
    for view in READ_VIEWS:
        cur.execute(
            sql.SQL("GRANT SELECT ON {} TO {}").format(
                sql.Identifier(view), sql.Identifier(readonly_user)
            )
        )


def sandbox_role(cur: psycopg.Cursor, user: str, password: str, db: str) -> None:
    """The scenario builder's role: connect, and write only in the sandbox schema."""
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (user,))
    verb = "ALTER" if cur.fetchone() else "CREATE"
    role = sql.Identifier(user)
    cur.execute(sql.SQL(verb + " ROLE {} LOGIN PASSWORD {}").format(role, sql.Literal(password)))
    cur.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db), role))
    cur.execute(sql.SQL("GRANT USAGE ON SCHEMA sandbox TO {}").format(role))
    cur.execute(
        sql.SQL("GRANT SELECT, INSERT, DELETE ON ALL TABLES IN SCHEMA sandbox TO {}").format(role)
    )


def main() -> None:
    s = get_settings()
    with psycopg.connect(s.dsn(readonly=False)) as conn, conn.cursor() as cur:
        apply_views(cur, s.pg_readonly_user)
        if s.pg_sandbox_password:
            sandbox_role(cur, s.pg_sandbox_user, s.pg_sandbox_password, s.pg_db)
    print(
        f"views from {VIEWS.name} applied"
        + ("" if s.pg_sandbox_password else " (no PG_SANDBOX_PASSWORD: scenario builder disabled)")
    )


if __name__ == "__main__":
    main()
