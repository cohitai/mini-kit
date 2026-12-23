import json
from types import SimpleNamespace

from app.agent import loop
from app.agent.tools import dispatch
from app.tools import sql


def _msg(content=None, tool_calls=None):
    m = SimpleNamespace(content=content, tool_calls=tool_calls)
    m.model_dump = lambda exclude_none=True: {"role": "assistant", "content": content}
    return SimpleNamespace(choices=[SimpleNamespace(message=m)])


class FakeClient:
    """Replays scripted responses and records what the model was sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.sent.append(kwargs["messages"])
        return self.responses.pop(0)


def _call(name, args, id_="c1"):
    fn = SimpleNamespace(name=name, arguments=json.dumps(args))
    return SimpleNamespace(id=id_, function=fn)


def test_dispatch_binds_session_customer(monkeypatch):
    seen = {}

    def fake_get_order(order_id, *, customer_id):
        seen.update(order_id=order_id, customer_id=customer_id)
        return {"found": False}

    monkeypatch.setattr(sql, "get_order", fake_get_order)
    # Even if the model smuggles a customer_id argument, the session one wins.
    dispatch("get_order", json.dumps({"order_id": "o1", "customer_id": "evil"}), customer_id="me")
    assert seen == {"order_id": "o1", "customer_id": "me"}


def test_dispatch_rejects_unknown_tool_and_bad_json():
    assert "error" in dispatch("drop_tables", "{}", customer_id="me")
    assert "error" in dispatch("get_order", "not json", customer_id="me")
    assert "error" in dispatch("get_order", "{}", customer_id="me")


def test_loop_runs_tool_then_answers(monkeypatch):
    monkeypatch.setattr(sql, "get_order", lambda oid, *, customer_id: {"found": True, "id": oid})
    client = FakeClient(
        [_msg(tool_calls=[_call("get_order", {"order_id": "o1"})]), _msg(content="Delivered.")]
    )
    res = loop.run_agent("where is o1?", customer_id="me", client=client)
    assert res.answer.startswith("Delivered.")  # then the closing offer
    assert [c.name for c in res.tool_calls] == ["get_order"]
    assert not res.escalated
    tool_msg = client.sent[1][-1]
    assert tool_msg["role"] == "tool" and json.loads(tool_msg["content"])["found"] is True


def test_loop_escalates_when_out_of_steps(monkeypatch):
    monkeypatch.setattr(sql, "list_customer_orders", lambda *, customer_id, limit: {"orders": []})
    looping = [_msg(tool_calls=[_call("list_customer_orders", {})]) for _ in range(10)]
    res = loop.run_agent("hi", customer_id="me", client=FakeClient(looping))
    assert res.escalated


def test_loop_answers_from_what_it_found_at_the_step_limit(monkeypatch):
    monkeypatch.setattr(sql, "list_customer_orders", lambda *, customer_id, limit: {"orders": []})
    steps = loop.get_settings().agent_max_steps
    looping = [_msg(tool_calls=[_call("list_customer_orders", {})]) for _ in range(steps)]
    client = FakeClient([*looping, _msg(content="You have no orders yet.")])
    seen = []
    create = client.chat.completions.create
    client.chat.completions.create = lambda **kw: seen.append(kw["tool_choice"]) or create(**kw)
    res = loop.run_agent("hi", customer_id="me", client=client)
    assert res.answer.startswith("You have no orders yet.") and not res.escalated
    assert seen[-1] == "none"  # the extra step offers no tools


def test_handoff_claim_patterns():
    from app.agent.loop import HANDOFF_CLAIM

    yes = [
        "I have escalated this to a human agent who can look it up.",
        "I've passed your request to a colleague.",
        "Your case has been escalated.",
        "A colleague will contact you shortly.",
        "I'm handing this over to our team.",
    ]
    no = [
        "I can't see the weight of the package.",
        "Our records do not show whether your bank has already received the funds.",
        "If you want, ask for a human and I will hand you over.",
    ]
    assert all(HANDOFF_CLAIM.search(t) for t in yes)
    assert not any(HANDOFF_CLAIM.search(t) for t in no)


def test_loop_keeps_a_handoff_promise(monkeypatch):
    monkeypatch.setattr(sql, "get_order", lambda oid, *, customer_id: {"found": True})
    client = FakeClient(
        [
            _msg(tool_calls=[_call("get_order", {"order_id": "o1"})]),
            _msg(content="I can't see the weight. I have escalated this to a colleague."),
        ]
    )
    res = loop.run_agent("weight of o1?", customer_id="me", client=client)
    assert res.escalated and res.handoff_guard
    assert [c.name for c in res.tool_calls] == ["get_order", "escalate_to_human"]


def test_context_order_replaces_a_mangled_id(monkeypatch):
    """The demo's selected order: read first, and used when the model types a wrong id."""
    from types import SimpleNamespace as NS

    from app.agent import loop

    real = "a" * 32
    seen = []

    def fake_dispatch(name, raw, *, customer_id):
        args = json.loads(raw or "{}")
        seen.append((name, args.get("order_id")))
        if name == "get_order":
            return (
                {"order_id": real, "status_label": "Delivered"}
                if args.get("order_id") == real
                else {"found": False}
            )
        return {}

    def call(name, args):
        fn = NS(name=name, arguments=json.dumps(args))
        return NS(id="c1", type="function", function=fn)

    replies = iter(
        [
            NS(content=None, tool_calls=[call("get_order", {"order_id": "AUR-8A7C-5F7E"})]),
            NS(content="It was delivered.", tool_calls=None),
        ]
    )
    calls = []

    def create(**kw):
        calls.append(kw)
        msg = next(replies)
        return NS(choices=[NS(message=msg, logprobs=None)], model="m", usage=None)

    client = NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(loop, "dispatch", fake_dispatch)
    res = loop.run_agent(
        "Has it arrived?",
        customer_id="c",
        client=client,
        model="m",
        context_order=real,
        max_words=0,
    )
    assert calls[0]["tool_choice"] == {"type": "function", "function": {"name": "get_order"}}
    assert seen == [("get_order", "AUR-8A7C-5F7E"), ("get_order", real)]
    assert res.tool_calls[0].arguments == {"order_id": real}
