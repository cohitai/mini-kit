import json

import pytest
from fastapi.testclient import TestClient

from app import demo, main
from app.agent.loop import AgentResult, ToolCall

client = TestClient(main.app)


def test_landing_and_console_pages():
    r = client.get("/")
    assert r.status_code == 200
    assert "Mini-kit" in r.text and 'href="/demo"' in r.text
    assert client.head("/").status_code == 200
    r = client.get("/console")
    assert r.status_code == 200 and "Mini-kit" in r.text


def test_chat_returns_steps_and_citations(monkeypatch):
    def fake_run_agent(message, *, customer_id, history, lang="en", **kw):
        res = AgentResult(answer="30 days [kb:returns-window].")
        res.tool_calls = [
            ToolCall(
                "search_help_center",
                {"query": "return"},
                {"results": [{"article_id": "returns-window"}]},
            )
        ]
        return res

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    r = client.post("/chat", json={"customer_id": "me", "message": "returns?"})
    body = r.json()
    assert body["citations"] == ["returns-window"]
    assert body["steps"] == [{"name": "search_help_center", "arguments": {"query": "return"}}]
    assert body["tools_used"] == ["search_help_center"]


def test_kb_article_lookup():
    assert client.get("/kb/returns-window").json()["title"]
    assert client.get("/kb/nope").status_code == 404
    assert demo.article("../AGENTS") is None


def test_demo_customers_survives_db_down(monkeypatch):
    def boom():
        raise OSError("db down")

    monkeypatch.setattr(demo, "sample_customers", boom)
    body = client.get("/demo/customers").json()
    assert body == {"default": demo.TEST_CUSTOMER, "customers": []}


def test_chat_passes_language(monkeypatch):
    seen = {}

    def fake_run_agent(message, *, customer_id, history, lang="en", **kw):
        seen["lang"] = lang
        return AgentResult(answer="Olá.")

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    client.post("/chat", json={"customer_id": "me", "message": "oi", "lang": "pt"})
    assert seen["lang"] == "pt"
    assert (
        client.post("/chat", json={"customer_id": "me", "message": "x", "lang": "fr"}).status_code
        == 422
    )


def test_system_prompt_language_rule():
    from app.agent.prompts import system_prompt

    assert "Always reply in English" in system_prompt("en")
    assert "European Portuguese" in system_prompt("pt")
    assert "{language_rule}" not in system_prompt("pt")


def test_lab_page_and_safe_files(monkeypatch, tmp_path):
    assert "See what Mini-kit sees" in client.get("/lab").text
    monkeypatch.setattr(main, "LAB_DIR", tmp_path)
    assert client.get("/lab/samples").json()["items"] == []
    (tmp_path / "lab.json").write_text('{"items": [{"name": "a"}], "correct": 1, "pairs": null}')
    (tmp_path / "a.jpg").write_bytes(b"jpg")
    assert client.get("/lab/samples").json()["correct"] == 1
    assert client.get("/lab/files/a.jpg").content == b"jpg"
    assert client.get("/lab/files/..%2Flab.json").status_code == 404
    assert client.get("/lab/files/lab.json").status_code == 404


def test_damage_endpoint_off_and_bad_input(monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "enable_damage_cv", False)
    png = (  # a real 1x1 PNG
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAE"
        "AAH2FzhVAAAAAElFTkSuQmCC"
    )
    assert client.post("/damage", json={"image": png}).status_code == 503
    assert client.post("/damage", json={"image": "nope"}).status_code == 400


def test_demo_persona_opens_only_made_up_customers(monkeypatch):
    # A visitor may load a scenario-builder customer, never another dataset customer.
    r = client.get("/demo/persona", params={"customer_id": "0a1b2c3d4e5f60718293a4b5c6d7e8f9"})
    assert r.status_code == 422
    monkeypatch.setattr(demo, "persona_orders", lambda c: [])
    r = client.get("/demo/persona", params={"customer_id": "sbx-" + "b" * 32})
    assert r.status_code == 404 and "expired" in r.text


def test_each_demo_account_gets_its_own_dataset_customer(monkeypatch):
    monkeypatch.setattr(demo, "persona_ids", lambda: ("c0", "c1", "c2"))
    assert [demo.persona_id(n) for n in (0, 1, 2, 3)] == ["c0", "c1", "c2", "c0"]
    assert client.get("/demo/persona", params={"persona": demo.PERSONAS}).status_code == 422


def test_order_in_context_must_be_the_customers(monkeypatch):
    got = {}

    def fake_run_agent(message, *, customer_id, history, note=None, **kw):
        got["note"] = note
        return AgentResult(answer="ok")

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    monkeypatch.setattr(
        main, "get_order", lambda oid, customer_id: {"found": False} if oid == "x" * 32 else {}
    )
    body = {"customer_id": "c1", "message": "where is it?"}
    r = client.post("/chat", json={**body, "order_id": "x" * 32})
    assert r.status_code == 403 and got == {}
    r = client.post("/chat", json={**body, "order_id": "a" * 32})
    assert r.status_code == 200 and "a" * 32 in got["note"]
    r = client.post("/chat", json=body)
    assert r.status_code == 200 and got["note"] is None


def test_shorten_only_rewrites_signed_answers(monkeypatch):
    monkeypatch.setattr(main, "llm_client", lambda: None)
    monkeypatch.setattr(main, "shorten", lambda text, n, **kw: text[:10] if n else text)
    full = "Delivered on 20 March, 8 days late [kb:late-delivery]. More words here."
    body = {"text": full, "max_words": 5}
    assert client.post("/shorten", json={**body, "sig": "0" * 32}).status_code == 403
    r = client.post("/shorten", json={**body, "sig": main.sign(full)})
    assert r.status_code == 200 and r.json() == {"answer": full[:10], "shortened": True}
    r = client.post("/shorten", json={**body, "max_words": 0, "sig": main.sign(full)})
    assert r.json()["shortened"] is False


def test_example_photos_are_per_category(monkeypatch, tmp_path):
    from PIL import Image

    Image.new("RGB", (8, 8)).save(tmp_path / "furniture_decor.jpg")
    (tmp_path / "photos.json").write_text(
        '{"furniture_decor": {"item": "ceramic lamp", "source": "phone photo"}}'
    )
    monkeypatch.setattr(demo, "PHOTO_LIB", tmp_path)
    assert demo.category_photos() == {
        "furniture_decor": {"item": "ceramic lamp", "source": "phone photo"}
    }
    assert client.get("/demo/photo/category/furniture_decor.jpg").status_code == 200
    assert client.get("/demo/photo/category/toys.jpg").status_code == 404
    assert demo.category_photo("../secret") is None


def test_gallery_photos_only_by_safe_names(monkeypatch, tmp_path):
    from PIL import Image

    (tmp_path / "housewares").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "housewares" / "crack-minor-0.jpg")
    entry = {"item": "ceramic coffee mug", "photos": {"crack": {"minor": ["crack-minor-0.jpg"]}}}
    (tmp_path / "gallery.json").write_text(json.dumps({"housewares": entry}))
    monkeypatch.setattr(demo, "GALLERY", tmp_path)
    assert client.get("/demo/gallery").json()["housewares"]["item"] == "ceramic coffee mug"
    assert client.get("/demo/gallery/housewares/crack-minor-0.jpg").status_code == 200
    assert client.get("/demo/gallery/housewares/..%2Fgallery.json").status_code == 404
    assert demo.gallery_photo("housewares", "../gallery.json") is None


def test_demo_personas_are_dataset_customers_only():
    # A visitor's made-up customer (sandbox, sbx-...) must never be handed to other visitors.
    assert "NOT LIKE 'sbx-%%'" in demo._PERSONA


def test_admin_token_skips_the_rate_limit(monkeypatch):
    from fastapi import HTTPException
    from starlette.requests import Request

    from app import ratelimit
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "rate_per_minute", 1)
    monkeypatch.setattr(get_settings(), "admin_token", "s3cret")
    ratelimit.reset()

    def req(token=""):
        h = [(b"x-admin-token", token.encode())] if token else []
        return Request({"type": "http", "headers": h, "client": ("1.2.3.4", 1)})

    ratelimit.check(req())
    with pytest.raises(HTTPException):
        ratelimit.check(req())  # second message in a minute: capped
    for _ in range(5):
        ratelimit.check(req("s3cret"))  # the owner's checks: never capped
    with pytest.raises(HTTPException):
        ratelimit.check(req("wrong"))
    ratelimit.reset()
