import shutil
from pathlib import Path

import pytest

from app import gate
from app.config import Settings
from app.onboarding import check_folder

TEMPLATES = Path(__file__).resolve().parent.parent / "onboarding" / "templates"


@pytest.fixture
def shop(tmp_path: Path) -> Path:
    folder = tmp_path / "shop"
    shutil.copytree(TEMPLATES, folder)
    return folder


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def test_templates_pass_cleanly():
    r, data = check_folder(TEMPLATES)
    assert r.ok and not r.warnings, (r.errors, r.warnings)
    assert r.stats["orders"] == 3 and r.stats["articles"] == 2
    assert data["shop"]["slug"] == "my-shop"


def test_personal_data_is_refused(shop: Path):
    edit(shop / "orders.csv", "postcode,city", "postcode,email,city")
    edit(shop / "orders.csv", "SW1A 1AA,London,England,GB\nMS-260002",
         "SW1A 1AA,jane@example.com,London,England,GB\nMS-260002")  # fmt: skip
    r, _ = check_folder(shop)
    assert not r.ok
    assert any("personal data" in e and "'email'" in e for e in r.errors)
    assert any("e-mail address" in e for e in r.errors)


def test_status_date_and_reference_errors(shop: Path):
    edit(shop / "orders.csv", "MS-260002,C-502,shipped", "MS-260002,C-502,shiped")
    edit(shop / "orders.csv", "2026-11-20 18:40", "20/11/2026")
    edit(shop / "order_items.csv", "MS-260002,1,SKU-301", "MS-999999,1,SKU-301")
    r, _ = check_folder(shop)
    text = "\n".join(r.errors)
    assert "status 'shiped' unknown" in text
    assert "'ordered_at' = '20/11/2026' is not a date" in text
    assert "order MS-999999 is not in orders.csv" in text


def test_warnings_for_totals_dates_and_citations(shop: Path):
    edit(shop / "payments.csv", "MS-260001,card,48.30", "MS-260001,card,50.00")
    edit(shop / "orders.csv", "2026-11-03,2026-11-05", "2026-11-06,2026-11-05")
    edit(shop / "help-center/refunds.md", "straight away.", "straight away. See [kb:nope].")
    r, _ = check_folder(shop)
    assert r.ok  # warnings don't stop a load
    text = "\n".join(r.warnings)
    assert "payments add up to 50.00, items + shipping to 48.30" in text
    assert "delivered_at is before shipped_at" in text
    assert "[kb:nope]" in text


def test_gate_code_collisions_and_short_ids(shop: Path):
    edit(shop / "orders.csv", "MS-260003,", "MS-2600011,")  # same first 8 as MS-260001
    edit(shop / "order_items.csv", "MS-260003,", "MS-2600011,")
    r, _ = check_folder(shop)
    assert any("order-gate codes would collide" in e for e in r.errors)


def test_shop_toml_is_checked(shop: Path):
    edit(shop / "shop.toml", 'currency = "GBP"', 'currency = "pounds"')
    edit(shop / "shop.toml", "return_window_days = 14", 'return_window_days = "two weeks"')
    r, _ = check_folder(shop)
    text = "\n".join(r.errors)
    assert "currency must be a 3-letter code" in text and "return_window_days" in text


def test_postcodes_of_onboarded_shops():
    assert gate.postcode_ok("sw1a 1aa", "SW1A1AA")
    assert gate.postcode_ok("4920-123", "4920123")
    assert not gate.postcode_ok("SW1A 1AB", "SW1A1AA")
    assert gate.postcode_ok("01310-100", "01310")  # Olist: first five digits of a CEP


def test_shop_setting_becomes_a_search_path():
    assert Settings(shop="").search_path() is None
    assert Settings(shop="my-shop").search_path() == "shop_my_shop, public"
    with pytest.raises(ValueError):
        Settings(shop="x; drop table orders").search_path()
