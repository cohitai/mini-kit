"""Read-only connection pool. The app never connects with a role that can write."""

import atexit
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings


@lru_cache
def _pool() -> ConnectionPool:
    s = get_settings()
    kwargs: dict[str, Any] = {"row_factory": dict_row, "autocommit": True}
    if path := s.search_path():  # an onboarded shop: its schema first, same view names
        kwargs["options"] = f"-c search_path={path.replace(' ', '')}"
    pool = ConnectionPool(
        s.dsn(readonly=True),
        min_size=1,
        max_size=5,
        kwargs=kwargs,
        open=True,
    )
    atexit.register(pool.close)
    return pool


@contextmanager
def cursor() -> Iterator[Any]:
    with _pool().connection() as conn, conn.cursor() as cur:
        yield cur


def fetch_all(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    """Run a constant, parameterised query. `query` must never contain model output."""
    with cursor() as cur:
        cur.execute(query, params)
        return list(cur.fetchall())
