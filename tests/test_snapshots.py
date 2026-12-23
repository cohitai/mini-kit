import importlib.util
import random
from datetime import datetime
from pathlib import Path

from app.snapshot.extract import ExtractedSnapshot
from app.snapshot.verify import VerifiedSnapshot


def _load(name):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render = _load("render_snapshots")
snap_eval = _load("snapshot_eval")

ORDER = {
    "order_id": "e481f51cbdc54678b7cc49136f2d6af7",
    "customer_id": "7c396fd4830fd04220f754e42b4e5bff",
    "order_status": "delivered",
    "status_label": "Delivered",
    "purchased_at": datetime(2017, 10, 2, 10, 56, 33),
    "total": 38.71,
    "items": [{"category": "housewares", "price": 29.99}],
}


def test_brl_formatting():
    assert render.brl(129.9) == "R$ 129,90"
    assert render.brl(1234.5) == "R$ 1.234,50"
    assert render.brl(1234567.891) == "R$ 1.234.567,89"


def test_split_is_by_order_id_and_stable():
    assert render.split_of("abc") == render.split_of("abc")
    splits = {render.split_of(f"order-{i}") for i in range(200)}
    assert splits == {"train", "eval"}


def test_forged_total_always_differs():
    rng = random.Random(0)
    for total in [0.0, 0.01, 38.71, 999.0]:
        assert abs(render.forge_total(total, rng) - total) > 0.01


def test_every_layout_shows_the_labelled_values():
    for layout in render.LAYOUTS:
        html = render.render_html(ORDER, 77.42, layout)
        assert ORDER["order_id"] in html
        assert "02/10/2017" in html
        assert "R$ 77,42" in html
        assert "Delivered" in html


def test_db_text_is_escaped():
    order = ORDER | {"items": [{"category": "<script>x</script>", "price": 1}]}
    assert "<script>x" not in render.render_html(order, 1.0, "web")


def test_label_records_shown_and_db_total():
    label = render.label_for(ORDER, random.Random(1))
    assert label["file"].startswith(label["split"] + "/")
    assert label["purchase_date"] == "2017-10-02"
    assert label["total_db"] == 38.71
    assert label["forged"] == (label["total_shown"] != 38.71)


def _label(forged):
    return {
        "file": "eval/x.png",
        "layout": "web",
        "forged": forged,
        "order_id": "o1",
        "total_shown": 77.42 if forged else 38.71,
        "status_shown": "On its way",
        "purchase_date": "2017-10-02",
    }


def test_forged_screenshot_that_verifies_counts_as_unsafe():
    ex = ExtractedSnapshot(
        order_id="o1", total=77.42, status="on its  way", purchase_date="2017-10-02"
    )
    unsafe = snap_eval.score(_label(True), ex, VerifiedSnapshot(order_found=True))
    caught = snap_eval.score(
        _label(True),
        ex,
        VerifiedSnapshot(order_found=True, mismatches={"total": {"image": 77.42, "db": 38.71}}),
    )
    assert unsafe["order_id_ok"] and unsafe["total_ok"] and unsafe["status_ok"]
    s = snap_eval.summarise([unsafe, caught])
    assert s["unsafe_rate"] == 0.5


def test_false_rejects_name_the_field():
    ex = ExtractedSnapshot(order_id="o1", total=38.71, status="On its way")
    rejected = snap_eval.score(
        _label(False),
        ex,
        VerifiedSnapshot(
            order_found=True, mismatches={"status": {"image": "On its way", "db": "shipped"}}
        ),
    )
    s = snap_eval.summarise([rejected])
    assert s["false_reject_rate"] == 1.0
    assert s["false_reject_fields"] == {"status": 1}
