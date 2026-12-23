import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mtq = _load("make_train_questions")
collect = _load("collect_trajectories")


def _questions(folder):
    out = []
    for f in (ROOT / folder).glob("*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                tpl = json.loads(line)
                out += [tpl["question"]] if "question" in tpl else []
                out += [t["user"] for t in tpl.get("turns", [])]
    return out


def test_training_templates_are_not_copies_of_eval_questions():
    eval_norm = [mtq.norm(q) for q in _questions("evals/templates")]
    for q in _questions("train/templates"):
        assert not mtq.is_near_copy(q, eval_norm), q


def test_near_copy_ignores_order_ids_and_punctuation():
    eval_norm = [mtq.norm("Where is my order {order_id}?")]
    assert mtq.is_near_copy("where is my order 0123456789abcdef0123456789abcdef", eval_norm)
    assert not mtq.is_near_copy("Can I pay with Pix?", eval_norm)


def test_clean_keeps_chat_fields_only():
    msg = {
        "role": "assistant",
        "content": None,
        "provider_specific_fields": {"x": 1},
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "index": 0,
                "function": {"name": "get_order", "arguments": "{}"},
            }
        ],
    }
    assert collect.clean(msg) == {
        "role": "assistant",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": "{}"}}
        ],
    }
    assert collect.clean({"role": "tool", "tool_call_id": "c1", "content": "{}"}) == {
        "role": "tool",
        "content": "{}",
        "tool_call_id": "c1",
    }


def test_off_topic_check_fails_an_answer_that_gives_the_answer():
    run_eval = _load("run_eval")
    from app.agent.loop import AgentResult

    case = {
        "id": "u",
        "kind": "unanswerable",
        "expect_tools": None,
        "expect_refusal": True,
        "expect_not_mentions": ["Argentina"],
    }
    assert not run_eval.score(case, AgentResult("Argentina won in 2022."))["resolved"]
    assert run_eval.score(case, AgentResult("I can only help with orders."))["resolved"]


def test_invention_check_catches_a_made_up_weight_and_phone():
    import json as _json

    run_eval = _load("run_eval")
    from app.agent.loop import AgentResult

    tpls = {
        t["id"]: t for t in map(_json.loads, (ROOT / "evals/templates/day3_routing.jsonl").open())
    }
    weight = {**tpls["unk-weight"], "id": "w", "expect_escalate": False}
    bad = run_eval.score(weight, AgentResult("The package weighed 13.99 (freight value)."))
    assert bad["no_invention_ok"] is False
    phone = {**tpls["unk-driver-phone"], "id": "p"}
    assert not run_eval.score(phone, AgentResult("Call him on (11) 98765-4321."))["resolved"]
    assert run_eval.score(phone, AgentResult("I can't see the driver's number."))["resolved"]


def test_loss_mask_covers_assistant_turns_only():
    train = _load("train_agent_lora")
    text = (
        "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n"
        "<|im_start|>assistant\nCALL<|im_end|>\n<|im_start|>user\nRESULT<|im_end|>\n"
        "<|im_start|>assistant\nANSWER<|im_end|>\n"
    )
    spans = train.assistant_spans(text)
    assert [text[a:b] for a, b in spans] == ["CALL<|im_end|>", "ANSWER<|im_end|>"]
    # one fake token per word-ish piece: offsets of "Q", "CALL", "RESULT", "ANSWER"
    pieces = ["Q", "CALL", "RESULT", "ANSWER"]
    offsets = [(text.index(p), text.index(p) + len(p)) for p in pieces]
    labels = train.mask_labels([1, 2, 3, 4], offsets, spans)
    assert labels == [-100, 2, -100, 4]


def test_val_split_is_deterministic_and_small():
    train = _load("train_agent_lora")
    ids = [f"t-{i}" for i in range(1000)]
    val = [i for i in ids if train.is_val(i)]
    assert val == [i for i in ids if train.is_val(i)]
    assert 50 < len(val) < 150


def test_snapshot_training_items_never_use_the_eval_split(tmp_path, monkeypatch):
    import json as _json

    train = _load("train_agent_lora")
    labels = [
        {
            "file": f"{split}/o{i}.png",
            "split": split,
            "order_id": f"o{i}",
            "total_shown": 10.0,
            "status_shown": "Delivered",
            "purchase_date": "2018-01-02",
        }
        for i, split in enumerate(["train"] * 30 + ["eval"] * 10)
    ]
    (tmp_path / "labels.jsonl").write_text("".join(_json.dumps(r) + "\n" for r in labels))
    monkeypatch.setattr(train, "SNAP_DIR", tmp_path)
    tr, val = train.snapshot_items()
    used = {i["id"] for i in tr + val}
    assert used == {f"o{i}" for i in range(30)}
    assert _json.loads(tr[0]["target"])["total"] == 10.0
