from app.snapshot.extract import ExtractedSnapshot
from app.snapshot.verify import verify_snapshot

ORDER = {"found": True, "order_id": "o1", "order_status": "delivered", "total_paid": 129.90}


def _get_order(order_id, *, customer_id):
    return ORDER if (order_id, customer_id) == ("o1", "me") else {"found": False}


def test_matching_screenshot_is_verified():
    ex = ExtractedSnapshot(order_id="o1", total=129.90, status="Delivered")
    v = verify_snapshot(ex, customer_id="me", get_order=_get_order)
    assert v.trustworthy
    assert v.verified == {"order_id": "o1", "total": 129.90, "status": "delivered"}


def test_edited_amount_is_a_mismatch():
    ex = ExtractedSnapshot(order_id="o1", total=1299.00)
    v = verify_snapshot(ex, customer_id="me", get_order=_get_order)
    assert not v.trustworthy
    assert "total" not in v.verified
    assert v.mismatches["total"] == {"image": 1299.00, "db": 129.90}


def test_someone_elses_order_is_not_found():
    ex = ExtractedSnapshot(order_id="o1", total=129.90)
    v = verify_snapshot(ex, customer_id="other", get_order=_get_order)
    assert not v.order_found and not v.verified


def test_unreadable_screenshot():
    v = verify_snapshot(ExtractedSnapshot(), customer_id="me", get_order=_get_order)
    assert not v.order_found


def test_customer_facing_status_label_is_accepted():
    shipped = {
        "found": True,
        "order_id": "o2",
        "order_status": "shipped",
        "status_label": "On its way",
        "total_paid": 50.0,
    }
    v = verify_snapshot(
        ExtractedSnapshot(order_id="o2", status="on its way"),
        customer_id="me",
        get_order=lambda order_id, *, customer_id: shipped,
    )
    assert v.trustworthy and v.verified["status"] == "shipped"
