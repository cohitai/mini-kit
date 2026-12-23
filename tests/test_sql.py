from datetime import date

import pytest

from app.tools import sql


@pytest.fixture
def fake_db(monkeypatch):
    """Answers the order queries from canned rows, keyed on the FROM clause."""
    rows = {}

    def fetch_all(query, params):
        for marker, result in rows.items():
            if marker in query:
                return result
        return []

    monkeypatch.setattr(sql, "fetch_all", fetch_all)
    monkeypatch.setattr(sql, "as_of", lambda: date(2018, 10, 17))
    return rows


def _summary(**overrides):
    row = {
        "order_id": "o1",
        "order_status": "shipped",
        "status_label": "On its way",
        "delivered_on": None,
        "estimated_delivery": date(2018, 10, 1),
        "stage_reached": None,
    }
    return row | overrides


def test_open_order_gets_days_late_against_as_of(fake_db):
    fake_db["FROM order_summary"] = [_summary()]
    order = sql.get_order("o1", customer_id="c1")
    assert order["found"] and order["as_of"] == date(2018, 10, 17)
    assert order["days_late"] == 16


def test_not_yet_due_order_is_zero_days_late(fake_db):
    fake_db["FROM order_summary"] = [_summary(estimated_delivery=date(2018, 11, 2))]
    assert sql.get_order("o1", customer_id="c1")["days_late"] == 0


def test_delivered_and_canceled_orders_get_no_days_late(fake_db):
    fake_db["FROM order_summary"] = [
        _summary(order_status="delivered", delivered_on=date(2018, 9, 30)),
        _summary(order_id="o2", order_status="canceled", stage_reached="payment never approved"),
    ]
    listed = sql.list_customer_orders(customer_id="c1")
    assert listed["as_of"] == date(2018, 10, 17)
    assert all("days_late" not in o for o in listed["orders"])


def test_delivered_order_without_delivery_date_is_not_late(fake_db):
    fake_db["FROM order_summary"] = [_summary(order_status="delivered", data_note="...")]
    assert "days_late" not in sql.get_order("o1", customer_id="c1")


def test_as_of_setting_overrides_the_dataset_date(monkeypatch):
    monkeypatch.setattr(sql, "get_settings", lambda: type("S", (), {"as_of": "2018-09-01"})())
    sql._configured_as_of.cache_clear()
    try:
        assert sql.as_of() == date(2018, 9, 1)
        token = sql.AS_OF_OVERRIDE.set(date(2017, 3, 4))  # the sealed eval: the review's day
        try:
            assert sql.as_of() == date(2017, 3, 4)
        finally:
            sql.AS_OF_OVERRIDE.reset(token)
        assert sql.as_of() == date(2018, 9, 1)
    finally:
        sql._configured_as_of.cache_clear()


def test_delivered_order_says_whether_the_return_window_is_open(fake_db):
    fake_db["FROM order_summary"] = [
        _summary(order_status="delivered", delivered_on=date(2018, 10, 10)),
        _summary(order_id="o2", order_status="delivered", delivered_on=date(2018, 5, 7)),
    ]
    recent, old = sql.list_customer_orders(customer_id="c1")["orders"]
    assert (recent["days_since_delivery"], recent["return_window_open"]) == (7, True)
    assert (old["days_since_delivery"], old["return_window_open"]) == (163, False)


def test_open_and_undated_orders_have_no_return_window(fake_db):
    fake_db["FROM order_summary"] = [
        _summary(),
        _summary(order_id="o2", order_status="delivered", data_note="..."),
    ]
    assert all(
        "return_window_open" not in o for o in sql.list_customer_orders(customer_id="c1")["orders"]
    )


def test_replay_shows_the_order_as_it_was_that_day():
    order = {
        "order_status": "delivered",
        "status_label": "Delivered",
        "status_meaning": "The carrier delivered the order.",
        "shipped_on": date(2018, 3, 1),
        "delivered_on": date(2018, 3, 20),
        "estimated_delivery": date(2018, 3, 6),
        "delivered_days_late": 14,
        "data_note": None,
    }
    before = sql._as_it_was(dict(order), date(2018, 3, 10))  # review written while waiting
    assert before["status_label"] == "On its way" and before["delivered_on"] is None
    out = sql._with_dates(before, date(2018, 3, 10))
    assert out["days_late"] == 4 and "return_window_open" not in out
    early = sql._as_it_was(dict(order), date(2018, 2, 25))  # not even shipped yet
    assert early["status_label"] == "Being prepared" and early["shipped_on"] is None
    after = sql._as_it_was(dict(order), date(2018, 3, 25))  # written after delivery
    assert after["status_label"] == "Delivered"
