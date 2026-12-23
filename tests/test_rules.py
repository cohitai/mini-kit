"""Guards for the hard rules in AGENTS.md."""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app

ROOT = Path(__file__).resolve().parent.parent


def test_no_formatted_sql_execution():
    pattern = re.compile(r"\.execute\(\s*f[\"']")
    offenders = [
        str(p.relative_to(ROOT))
        for d in ("app", "scripts")
        for p in (ROOT / d).rglob("*.py")
        if pattern.search(p.read_text())
    ]
    assert offenders == []


def test_app_connects_read_only_by_default():
    s = Settings(pg_user="admin", pg_readonly_user="ro", _env_file=None)
    assert "user=ro " in s.dsn()


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}
