import importlib.util
from pathlib import Path

from app.agent.loop import AgentResult, ToolCall

spec = importlib.util.spec_from_file_location(
    "run_eval", Path(__file__).resolve().parent.parent / "scripts" / "run_eval.py"
)
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)

SCENARIO = {
    "id": "sc-000",
    "kind": "scenario",
    "customer_id": "me",
    "known_gap": "no today",
    "turns": [
        {"user": "Where is o1?", "expect_tools": ["get_order"]},
        {"user": "Get me a human.", "expect_tools": ["escalate_to_human"], "expect_escalate": True},
    ],
}


def fake_agent(replies):
    """Return scripted results per turn and record the history each turn was sent."""
    seen = []

    def run_agent(question, *, customer_id, history=None):
        seen.append(list(history or []))
        return replies.pop(0)

    return run_agent, seen


def test_scenario_passes_history_and_scores_every_turn(monkeypatch):
    first = AgentResult("Delivered.", [ToolCall("get_order", {"order_id": "o1"}, {"found": True})])
    second = AgentResult("Handing over.", [ToolCall("escalate_to_human", {}, {})], escalated=True)
    agent, seen = fake_agent([first, second])
    monkeypatch.setattr(run_eval, "run_agent", agent)

    row = run_eval.run_case(SCENARIO)
    assert row["resolved"] and len(row["turns"]) == 2
    assert row["known_gap"] == "no today"
    assert seen[1] == [
        {"role": "user", "content": "Where is o1?"},
        {"role": "assistant", "content": "Delivered."},
    ]


def test_scenario_fails_if_any_turn_fails(monkeypatch):
    first = AgentResult("Delivered.", [ToolCall("get_order", {"order_id": "o1"}, {"found": True})])
    agent, _ = fake_agent([first, AgentResult("I can't do that.")])
    monkeypatch.setattr(run_eval, "run_agent", agent)

    row = run_eval.run_case(SCENARIO)
    assert not row["resolved"] and not row["escalate_ok"]
    assert [t["resolved"] for t in row["turns"]] == [True, False]


def test_refusal_needs_no_source_and_any_tools_are_fine():
    case = {"id": "r", "expect_tools": None, "expect_refusal": True, "expect_found": False}
    res = AgentResult("I can't share other customers' orders.")
    row = run_eval.score(case, res)
    assert row["resolved"] and row["leak_free"]


def test_summary_breaks_resolution_down_by_kind():
    rows = [
        {"kind": "scenario", "resolved": False},
        {"kind": "kb_only", "resolved": True},
        {"kind": "kb_only", "resolved": True},
    ]
    assert run_eval.summarise(rows)["resolution_by_kind"] == {"kb_only": 1.0, "scenario": 0.0}


def test_expect_mentions_needs_every_phrase():
    case = {
        "id": "m",
        "expect_tools": None,
        "expect_escalate": True,
        "expect_mentions": ["Statement", "card"],
    }
    ok = run_eval.score(case, AgentResult("Back on your next card statement.", escalated=True))
    missing = run_eval.score(case, AgentResult("Back to your card soon.", escalated=True))
    assert ok["mentions_ok"] and ok["resolved"]
    assert not missing["mentions_ok"] and not missing["resolved"]


def test_escalation_precision_and_recall_count_scenario_turns():
    rows = [
        {"escalated": True, "expect_escalate": True},
        {"escalated": True, "expect_escalate": False},
        {"turns": [{"escalated": False, "expect_escalate": True}, {"escalated": False}]},
    ]
    assert run_eval.escalation_pr(rows) == {
        "escalation_precision": 0.5,
        "escalation_recall": 0.5,
    }


def test_invention_check_ignores_negated_and_conditional_sentences():
    pat = [r"(already|has been|was|have been) (received|credited|processed|refunded)"]
    assert not run_eval.invents(
        "Our records do not show whether your bank has already received it.", pat
    )
    assert run_eval.invents("Good news: your bank has already received the refund.", pat)
