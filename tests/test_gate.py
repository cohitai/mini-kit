import json

import pytest
from fastapi.testclient import TestClient

from app import gate, main
from app.agent.loop import AgentResult
from app.config import get_settings

ORDER = "1cd147d1c0fe18f3b742a353396c44a7"


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setattr(get_settings(), "gate_secret", "test-secret")
    monkeypatch.setattr(get_settings(), "order_gate", True)


def test_short_code_and_parsing():
    assert gate.short_code(ORDER) == "AUR-1CD1-47D1"
    for typed in ("AUR-1CD1-47D1", "aur 1cd1 47d1", "1CD147D1", " AUR1CD1-47d1 "):
        assert gate.parse_code(typed) == "1CD147D1"
    assert gate.parse_code("AUR-1CD1") is None
    assert gate.parse_code("'; DROP TABLE orders; --") is None


def test_postcode_prefix():
    assert gate.postcode_ok("22790-701", "22790")
    assert gate.postcode_ok("22790", "22790")
    assert gate.postcode_ok("01310", "1310")  # leading zero lost in the dataset
    assert not gate.postcode_ok("22791", "22790")
    assert not gate.postcode_ok("227", "22790")


def test_open_gate_same_answer_for_every_failure(monkeypatch):
    rows = [{"order_id": ORDER, "customer_unique_id": "cust", "postcode_prefix": "22790"}]
    monkeypatch.setattr(gate, "fetch_all", lambda q, p: rows if p["key"] == "1CD147D1" else [])
    assert gate.open_gate("AUR-1CD1-47D1", "22790-000").customer_id == "cust"
    assert gate.open_gate("AUR-1CD1-47D1", "11111") is None  # wrong postcode
    assert gate.open_gate("AUR-0000-0000", "22790") is None  # unknown code
    monkeypatch.setattr(gate, "fetch_all", lambda q, p: rows * 2)
    assert gate.open_gate("AUR-1CD1-47D1", "22790") is None  # ambiguous: never guess


def test_token_round_trip_tamper_and_expiry(secret):
    tok = gate.issue_token(gate.Opened(ORDER, "cust", "AUR-1CD1-47D1"), now=1000)
    assert gate.read_token(tok, now=1001).customer_id == "cust"
    payload, sig = tok.split(".")
    assert (
        gate.read_token(payload + "." + sig[:-1] + ("A" if sig[-1] != "A" else "B"), now=1001)
        is None
    )
    assert gate.read_token(tok, now=1000 + 121 * 60) is None
    get_settings().gate_secret = "other"
    assert gate.read_token(tok, now=1001) is None


def test_chat_behind_the_gate(secret, monkeypatch):
    client = TestClient(main.app)
    got = {}

    def fake_run_agent(
        message,
        *,
        customer_id,
        history,
        lang="en",
        note=None,
        tools_off=frozenset(),
        pinned_order=None,
        context_order=None,
        max_words=None,
    ):
        got.update(customer=customer_id, note=note, off=tools_off, pinned=pinned_order)
        return AgentResult(answer="ok")

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    # no token: refused, even with a customer id
    assert client.post("/chat", json={"customer_id": "cust", "message": "hi"}).status_code == 401
    assert client.post("/chat", json={"gate_token": "x.y", "message": "hi"}).status_code == 401
    tok = gate.issue_token(gate.Opened(ORDER, "cust", "AUR-1CD1-47D1"))
    r = client.post(
        "/chat", json={"gate_token": tok, "customer_id": "someone-else", "message": "hi"}
    )
    assert r.status_code == 200
    assert got["customer"] == "cust"  # from the token, never from the request
    assert "AUR-1CD1-47D1" in got["note"] and "list_customer_orders" in got["off"]
    assert got["pinned"] == ORDER  # get_order reads the verified order, whatever id is typed


def test_tools_off_are_hidden_and_refused(monkeypatch):
    from app.agent import loop

    calls = {}

    class Msg:
        def __init__(self, tool):
            self.content = None if tool else "done"
            self.tool_calls = (
                [
                    type(
                        "TC",
                        (),
                        {"id": "1", "function": type("F", (), {"name": tool, "arguments": "{}"})()},
                    )()
                ]
                if tool
                else None
            )

        def model_dump(self, **kw):
            return {"role": "assistant", "content": None}

    class Client:
        step = 0
        chat = completions = None

        def __init__(self):
            self.chat = self
            self.completions = self

        def create(self, **kw):
            calls.setdefault("tools", [t["function"]["name"] for t in kw["tools"]])
            Client.step += 1
            m = Msg("list_customer_orders" if Client.step == 1 else None)
            return type("R", (), {"choices": [type("C", (), {"message": m})()], "usage": None})()

    res = loop.run_agent(
        "hi",
        customer_id="c",
        client=Client(),
        tools_off=frozenset({"list_customer_orders"}),
        note="n",
    )
    assert "list_customer_orders" not in calls["tools"]
    assert res.tool_calls[0].result == {
        "error": "list_customer_orders is not available in this chat"
    }


def test_agent_note_names_the_order_by_its_code():
    opened = gate.Opened(
        order_id="04e289ce03d58b279959796d73dee219", customer_id="c", code="AUR-04E2-89CE"
    )
    note = gate.agent_note(opened)
    assert "AUR-04E2-89CE" in note
    assert "04e289ce03d58b279959796d73dee219" not in note  # filled in by the server instead


def test_pinned_order_replaces_the_id_the_model_types(monkeypatch):
    from app.agent import loop

    seen = {}

    def fake_dispatch(name, raw_args, *, customer_id):
        seen["args"] = raw_args
        return {"found": True}

    monkeypatch.setattr(loop, "dispatch", fake_dispatch)

    class Client:
        step = 0

        def __init__(self):
            self.chat = self.completions = self

        def create(self, **kw):
            Client.step += 1
            if Client.step == 1:
                fn = type("F", (), {"name": "get_order", "arguments": '{"order_id": "5555"}'})()
                tc = type("TC", (), {"id": "1", "function": fn})()
                m = type(
                    "M",
                    (),
                    {
                        "content": None,
                        "tool_calls": [tc],
                        "model_dump": lambda self, **k: {"role": "assistant"},
                    },
                )()
            else:
                m = type(
                    "M",
                    (),
                    {
                        "content": "done",
                        "tool_calls": None,
                        "model_dump": lambda self, **k: {"role": "assistant"},
                    },
                )()
            return type("R", (), {"choices": [type("C", (), {"message": m})()], "usage": None})()

    res = loop.run_agent("where is it", customer_id="c", client=Client(), pinned_order="real-id")
    assert json.loads(seen["args"]) == {"order_id": "real-id"}
    assert res.tool_calls[0].arguments == {"order_id": "real-id"}  # the trace shows what really ran


def test_fingerprint_changes_with_the_gate_note(monkeypatch):
    from app import fingerprint

    before = fingerprint.model_inputs_fingerprint()
    monkeypatch.setattr(gate, "agent_note", lambda o: "something else")
    assert fingerprint.model_inputs_fingerprint() != before


def test_assistant_turn_is_clean_for_vllm():
    from types import SimpleNamespace as NS

    from app.agent.loop import _assistant_turn

    bad = NS(id="c1", function=NS(name="get_order", arguments='{"order_id": "x"}}'))
    good = NS(id="c2", function=NS(name="search_help_center", arguments='{"query": "returns"}'))
    msg = NS(content=None, tool_calls=[bad, good], provider_specific_fields={"x": 1})
    turn = _assistant_turn(msg)
    assert set(turn) == {"role", "content", "tool_calls"}  # no extra fields
    assert turn["content"] == ""
    assert [json.loads(c["function"]["arguments"]) for c in turn["tool_calls"]] == [
        {},
        {"query": "returns"},
    ]


def test_forced_first_step_retries_unconstrained_after_a_400(monkeypatch):
    import httpx
    from openai import BadRequestError

    from app.agent import loop

    monkeypatch.setattr(loop.get_settings(), "agent_first_tool_required", True)
    seen = []

    class Client:
        def __init__(self):
            self.chat = self.completions = self

        def create(self, **kw):
            seen.append(kw["tool_choice"])
            if kw["tool_choice"] == "required":
                req = httpx.Request("POST", "http://x")
                raise BadRequestError(
                    "Invalid JSON: EOF", response=httpx.Response(400, request=req), body=None
                )
            m = type("M", (), {"content": "ok", "tool_calls": None})()
            return type("R", (), {"choices": [type("C", (), {"message": m})()], "usage": None})()

    res = loop.run_agent("hi", customer_id="c", client=Client())
    assert seen == ["required", "auto"] and res.required_retry and res.answer.startswith("ok")


def test_gated_chat_reads_the_order_first(monkeypatch):
    from app.agent import loop

    monkeypatch.setattr(loop, "dispatch", lambda name, raw, *, customer_id: {"found": True})
    choices = []

    class Client:
        def __init__(self):
            self.chat = self.completions = self

        def create(self, **kw):
            choices.append(kw["tool_choice"])
            m = type("M", (), {"content": "ok", "tool_calls": None})()
            return type("R", (), {"choices": [type("C", (), {"message": m})()], "usage": None})()

    loop.run_agent("when will it arrive?", customer_id="c", client=Client(), pinned_order="o1")
    assert choices[0] == {"type": "function", "function": {"name": "get_order"}}
