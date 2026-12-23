"""Model picker: a chat may choose a version; every LLM call in it uses that version."""

import pytest
from fastapi.testclient import TestClient

from app import main, versions
from app.agent.loop import AgentResult, ModelStep
from app.config import get_settings


@pytest.fixture
def picker(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "model_versions", "v4, v5,v6")
    monkeypatch.setattr(s, "model_default", "v4")
    monkeypatch.setattr(s, "order_gate", False)
    return s


def test_no_picker_means_the_usual_model(monkeypatch):
    monkeypatch.setattr(get_settings(), "model_versions", "")
    assert versions.route(None) is None
    assert versions.llm_model() == get_settings().llm_model
    with pytest.raises(ValueError):
        versions.route("v4")


def test_routes(picker):
    assert versions.available() == ["v4", "v5", "v6"]
    assert versions.route(None) == "minifin-v4"
    assert versions.route("v6") == "minifin-v6"
    with pytest.raises(ValueError, match="choose one of v4, v5, v6"):
        versions.route("v9")
    picker.model_default = "nope"
    assert versions.default() == "v4"  # a bad default falls back to the first version


def test_the_choice_lasts_for_the_request_only(picker):
    with versions.using("minifin-v5"):
        assert versions.llm_model() == "minifin-v5"
    assert versions.llm_model() == picker.llm_model


def test_models_endpoint_lists_versions_with_notes(picker):
    r = TestClient(main.app).get("/models").json()
    assert r["default"] == "v4"
    assert [m["id"] for m in r["models"]] == ["v4", "v5", "v6"]
    assert all(m["label"] for m in r["models"])


def test_chat_uses_the_chosen_version(picker, monkeypatch):
    seen = {}

    def fake_run_agent(message, **kw):
        seen["model"] = versions.llm_model()
        return AgentResult(
            answer="ok", model_steps=[ModelStep(ms=1, decided=["answer"], served_by="v6")]
        )

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    client = TestClient(main.app)
    r = client.post("/chat", json={"customer_id": "c", "message": "hi", "model": "v6"})
    assert r.status_code == 200
    assert seen["model"] == "minifin-v6"
    assert r.json()["model"] == "v6" and r.json()["served_by"] == ["v6"]
    r = client.post("/chat", json={"customer_id": "c", "message": "hi"})
    assert seen["model"] == "minifin-v4" and r.json()["model"] == "v4"
    r = client.post("/chat", json={"customer_id": "c", "message": "hi", "model": "gpt-9"})
    assert r.status_code == 400 and "choose one of" in r.json()["detail"]
