"""Recreate the app's database roles and grants after restoring a pg_dump (--no-owner, no roles).

Used by the Azure deploy: the read-only role for the order and help-center tools, the views,
and the sandbox write role for the scenario builder. Passwords come from .env as usual.
"""

import psycopg
from apply_views import apply_views, sandbox_role  # scripts/ is on sys.path as a script
from load_olist import create_readonly_role
from psycopg import sql

from app.config import get_settings


def main() -> None:
    s = get_settings()
    with psycopg.connect(s.dsn(readonly=False), autocommit=True) as conn, conn.cursor() as cur:
        create_readonly_role(cur, s.pg_readonly_user, s.pg_readonly_password, s.pg_db)
        apply_views(cur, s.pg_readonly_user)
        cur.execute("SELECT to_regclass('kb_chunks')")
        if cur.fetchone()[0]:
            ro = sql.Identifier(s.pg_readonly_user)
            cur.execute(sql.SQL("GRANT SELECT ON kb_chunks TO {}").format(ro))
        if s.pg_sandbox_password:
            sandbox_role(cur, s.pg_sandbox_user, s.pg_sandbox_password, s.pg_db)
    print("roles and grants in place")


if __name__ == "__main__":
    main()
