import importlib.util
from datetime import date
from pathlib import Path

import pytest


def _load(name):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_cases = _load("make_cases")
run_eval = _load("run_eval")


def test_fill_substitutes_ids_and_drops_slot():
    tpl = {"id": "t", "slot": "delivered_order", "question": "Where is {order_id}?"}
    cases = make_cases.fill(tpl, [{"order_id": "o1", "customer_id": "c1"}])
    assert cases == [
        {"id": "t-000", "question": "Where is o1?", "customer_id": "c1", "order_id": "o1"}
    ]


def test_every_template_uses_a_known_slot():
    import json

    tpl_dir = Path(__file__).resolve().parent.parent / "evals" / "templates"
    for f in tpl_dir.glob("*.jsonl"):
        for line in f.read_text().splitlines():
            assert json.loads(line)["slot"] in make_cases.SLOTS


def test_fill_copies_expected_date_from_row():
    tpl = {"id": "t", "slot": "delivered_order", "question": "Q", "expect_date": "delivered_on"}
    row = {"order_id": "o1", "customer_id": "c1", "delivered_on": date(2018, 5, 7)}
    missing = {"order_id": "o2", "customer_id": "c2", "delivered_on": None}
    cases = make_cases.fill(tpl, [row, missing])
    assert cases[0]["expect_date"] == "2018-05-07"
    assert "expect_date" not in cases[1]


def test_answer_date_check_accepts_common_spellings():
    for answer in [
        "It was delivered on May 7, 2018.",
        "Delivered on 2018-05-07.",
        "It arrived on 7 May 2018",
        "It arrived on May 7th, 2018!",
        "Delivered May 7 2018",
    ]:
        assert run_eval.mentions_date(answer, "2018-05-07"), answer
    assert not run_eval.mentions_date("Delivered on May 25, 2018.", "2018-05-07")
    assert not run_eval.mentions_date("Estimated by 2018-05-17.", "2018-05-07")


def test_fill_formats_every_turn_of_a_scenario():
    tpl = {"id": "s", "slot": "delivered_order", "turns": [{"user": "Where is {order_id}?"}]}
    [case] = make_cases.fill(tpl, [{"order_id": "o1", "customer_id": "c1"}])
    assert case["turns"] == [{"user": "Where is o1?"}]
    assert "question" not in case


def test_fill_turn_resolves_expected_date_per_turn():
    tpl = {
        "id": "s",
        "slot": "late_delivered_order",
        "turns": [{"user": "How late?", "expect_date": "delivered_on"}, {"user": "Why?"}],
    }
    row = {"order_id": "o1", "customer_id": "c1", "delivered_on": date(2018, 5, 7)}
    [case] = make_cases.fill(tpl, [row])
    assert case["turns"][0]["expect_date"] == "2018-05-07"
    assert "expect_date" not in case["turns"][1]


def test_expected_articles_exist():
    import json

    root = Path(__file__).resolve().parent.parent
    known = {p.stem for p in (root / "kb" / "articles").glob("*.md")}
    for f in (root / "evals" / "templates").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            tpl = json.loads(line)
            for step in [tpl, *tpl.get("turns", [])]:
                assert set(step.get("expect_articles", [])) <= known, (f.name, tpl["id"])


def test_snapshot_rows_and_fill_carry_image_and_real_total(tmp_path, monkeypatch):
    import json

    labels = [
        {
            "file": "eval/o1-forged.png",
            "split": "eval",
            "order_id": "o1",
            "customer_id": "c1",
            "total_shown": 240.0,
            "total_db": 120.5,
            "forged": True,
        },
        {
            "file": "train/o2.png",
            "split": "train",
            "order_id": "o2",
            "customer_id": "c2",
            "total_shown": 10.0,
            "total_db": 10.0,
            "forged": True,
        },
    ]
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in labels))
    monkeypatch.setattr(make_cases, "SNAP_LABELS", path)
    rows = make_cases.snapshot_rows(True, "seed", 5)
    assert [r["order_id"] for r in rows] == ["o1"]  # eval split only
    tpl = {
        "id": "s",
        "slot": "snapshot_forged",
        "question": "I paid {total_shown_brl}.",
        "expect_amount": "total_db",
    }
    [case] = make_cases.fill(tpl, rows)
    assert case["question"] == "I paid R$ 240,00."
    assert case["image"] == "eval/o1-forged.png" and case["forged"] is True
    assert case["expect_amount"] == 120.5


def test_snapshot_rows_without_labels_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(make_cases, "SNAP_LABELS", tmp_path / "missing.jsonl")
    assert make_cases.snapshot_rows(False, "seed", 5) == []


def test_answer_amount_check_accepts_us_and_brazilian_spellings():
    for answer in ["You paid R$ 1.234,50.", "The total was 1,234.50.", "Total: 1234.50 BRL"]:
        assert run_eval.mentions_amount(answer, 1234.5), answer
    assert not run_eval.mentions_amount("You paid R$ 2.469,00.", 1234.5)


def test_damage_cases_get_a_test_photo(monkeypatch):
    monkeypatch.setattr(
        make_cases, "visa_test_photos", lambda: {"damaged": ["d1", "d2"], "intact": ["i1"]}
    )
    tpl = {"id": "dmg-x", "slot": "s", "photo": "damaged", "question": "Order {order_id}?"}
    rows = [{"order_id": "o1", "customer_id": "c1"}, {"order_id": "o2", "customer_id": "c2"}]
    cases = make_cases.fill(tpl, rows, "seed")
    assert all(c["photo_image"] in {"d1", "d2"} and c["photo_label"] == "damaged" for c in cases)
    assert "photo" not in cases[0] and "slot" not in cases[0]
    assert make_cases.fill(tpl, rows, "seed") == cases  # stable for the same seed


def test_every_template_pattern_is_a_list_of_valid_regexes():
    import json
    import re
    from pathlib import Path

    for f in sorted(Path("evals/templates").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            case = json.loads(line)
            for part in [case, *case.get("turns", [])]:
                pats = part.get("expect_not_pattern", [])
                assert isinstance(pats, list), (f.name, case["id"])
                for p in pats:
                    re.compile(p)


def test_mentions_accept_alternatives():
    mentions_all = run_eval.mentions_all
    a = "Your order is On its way. You can choose a replacement or a Full Refund."
    assert mentions_all(a, ["refund", "replacement"])
    assert mentions_all(a, ["delivered|on its way"])
    assert not mentions_all(a, ["warranty"])
    assert not mentions_all(a, ["refund", "warranty|guarantee"])


def test_eval_retries_provider_errors_then_gives_up(monkeypatch):
    import httpx
    from openai import APIStatusError

    def err(code, text="x"):
        req = httpx.Request("POST", "http://llm/chat/completions")
        return APIStatusError(text, response=httpx.Response(code, request=req), body=None)

    waits = []
    monkeypatch.setattr(run_eval.time, "sleep", waits.append)
    calls = iter([err(402, 'credits {"Retry-After":"120"}'), err(500), {"id": "c", "ok": 1}])

    def flaky(case):
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(run_eval, "run_case", flaky)
    assert run_eval.run_case_retrying({"id": "c"}) == {"id": "c", "ok": 1}
    assert waits == [120, 60]  # Retry-After wins when longer; then the second step

    # 400 = the model server rejected this case's request: no retry, an unresolved case with the
    # reason, and the run goes on
    monkeypatch.setattr(
        run_eval, "run_case", lambda case: (_ for _ in ()).throw(err(400, "bad tool call"))
    )
    row = run_eval.run_case_retrying({"id": "c", "kind": "k"})
    assert row["resolved"] is False and "bad tool call" in row["rejected_400"]
    monkeypatch.setattr(run_eval, "run_case", lambda case: (_ for _ in ()).throw(err(401)))
    with pytest.raises(APIStatusError):  # a wrong key is not the model's fault: stop the run
        run_eval.run_case_retrying({"id": "c"})
