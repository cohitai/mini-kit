import json

import pytest
from fastapi.testclient import TestClient

from app import admin, main, stats
from app.agent.loop import AgentResult
from app.config import get_settings

TOKEN = "t0ken-for-tests-0123456789"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    get_settings.cache_clear()
    monkeypatch.setattr(admin, "check_postgres", lambda s: {"ok": True, "ms": 1.0, "orders": 3})
    monkeypatch.setattr(admin, "check_llm", lambda s: {"ok": True, "ms": 1.0, "models": ["m"]})
    stats.reset()
    yield TestClient(main.app, base_url="https://testserver")
    get_settings.cache_clear()


def test_admin_does_not_exist_without_a_token(monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    get_settings.cache_clear()
    c = TestClient(main.app)
    assert c.get("/admin").status_code == 404
    assert c.get("/admin/data").status_code == 404
    assert c.get("/admin?token=anything", follow_redirects=False).status_code == 404
    get_settings.cache_clear()


def test_admin_needs_the_right_token(client):
    assert client.get("/admin").status_code == 404
    assert client.get("/admin/data").status_code == 404
    assert client.get("/admin?token=wrong", follow_redirects=False).status_code == 404
    bad = client.get("/admin/data", headers={"Authorization": "Bearer wrong"})
    assert bad.status_code == 404


def test_token_link_sets_a_cookie_and_leaves_the_address(client):
    r = client.get(f"/admin?token={TOKEN}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/admin"
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "Secure" in cookie and "SameSite=strict" in cookie
    page = client.get("/admin")
    assert page.status_code == 200 and "Mini-kit · admin" in page.text
    assert client.get("/admin/data").status_code == 200


def test_admin_data_masks_secrets_and_counts_events(client, monkeypatch):
    monkeypatch.setenv("GATE_SECRET", "abcdef0123456789xyz")
    get_settings.cache_clear()

    def fake_run_agent(message, *, customer_id, history, lang="en", **kw):
        return AgentResult(answer="ok", escalated=True)

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    TestClient(main.app).post("/chat", json={"message": "hi", "customer_id": "c1"})
    d = client.get("/admin/data", headers={"Authorization": f"Bearer {TOKEN}"}).json()
    text = json.dumps(d)
    assert "abcdef0123456789xyz" not in text and TOKEN not in text
    assert d["settings"]["gate_secret"] == "abc…xyz"
    assert d["settings"]["admin_token"].startswith("t0k…")
    today = d["demo"]["per_day"][0]
    assert today["chat"] == 1 and today["handoff"] == 1 and today["chat_photo"] == 0
    assert d["checks"]["postgres"]["ok"] and d["system"]["product"]


def test_mask():
    assert admin.mask("llm_api_key", "sk-local-dev-123") == "sk-…123"
    assert admin.mask("pg_password", "") == "(not set)"
    assert admin.mask("pg_password", "short") == "•••"
    assert admin.mask("pg_host", "localhost") == "localhost"


def test_eval_history_reads_agent_and_damage_results(tmp_path):
    agent = {"summary": {"n": 3, "resolution_rate": 0.9, "citation_accuracy": float("nan")}}
    (tmp_path / "20261209T154119Z.json").write_text(json.dumps(agent))
    (tmp_path / "20261208T165155Z.json").write_text(json.dumps(agent))
    dmg = {"summary": {"method": "dinomaly", "image_auroc": 0.949, "recall": 0.81}}
    (tmp_path / "damage-dinomaly-20261208T181155Z.json").write_text(json.dumps(dmg))
    (tmp_path / "retrieval-20261201T000000Z.json").write_text(json.dumps({"summary": {"mrr": 1}}))
    h = admin.eval_history(tmp_path)
    assert [r["file"] for r in h["agent"]] == ["20261209T154119Z.json", "20261208T165155Z.json"]
    assert h["agent"][0]["citation_accuracy"] is None  # NaN is not valid JSON
    assert h["damage"][0]["auroc"] == 0.949 and len(h["damage"]) == 1


def test_stats_rejects_unknown_events():
    with pytest.raises(ValueError):
        stats.record("nope")
