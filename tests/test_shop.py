import hashlib
from datetime import date

from app.agent.prompts import system_prompt
from app.shop import DEMO, from_config

UK = from_config(
    {
        "slug": "my-shop",
        "name": "My Shop",
        "country": "GB",
        "currency": "GBP",
        "languages": ["en"],
        "policies": {"return_window_days": 14, "damage_report_days": 30},
        "support": {"hours": "Mon-Fri 09:00-17:00"},
    }
)


def test_demo_prompt_unchanged():
    # The Olist demo's prompt must stay byte-identical: its eval results depend on it.
    # Change these hashes only together with a new `make eval`.
    want = {
        "en": "81e013c2a3fd6e446e7417987488004c50a0a465a8ab90f1f61a0b4cdbc20f1d",
        "pt": "c8714dc7cb58b55d426e357e99491bb673f0f783dfc5e1ae6980873fbd2a53c4",
    }
    for lang, digest in want.items():
        assert hashlib.sha256(system_prompt(lang, DEMO).encode()).hexdigest() == digest


def test_shop_prompt_uses_its_settings():
    p = system_prompt("en", UK)
    assert "My Shop, an online shop in GB" in p
    assert "Brazil" not in p
    assert "14-day window" in p and "7-day" not in p
    assert "30-day" in p and "damage_report_open" in p
    assert "GBP" in p
    assert "Mon-Fri 09:00-17:00" in p
    assert "{" not in p.replace("[kb:<id", "")  # no placeholder left


def test_damage_rule_only_when_windows_differ():
    same = from_config(
        {
            "name": "S",
            "country": "PT",
            "currency": "EUR",
            "policies": {"return_window_days": 14, "damage_report_days": 14},
        }
    )
    assert "damage_report_open" not in system_prompt("en", same)


def test_windows_in_order_dates(monkeypatch):
    from app.tools import sql

    monkeypatch.setattr(sql, "current_shop", lambda: UK)
    order = {
        "order_status": "delivered",
        "delivered_on": date(2026, 1, 1),
        "estimated_delivery": None,
    }
    out = sql._with_dates(dict(order), date(2026, 1, 20))  # 19 days after delivery
    assert out["return_window_open"] is False
    assert out["damage_report_open"] is True

    monkeypatch.setattr(sql, "current_shop", lambda: DEMO)
    out = sql._with_dates(dict(order), date(2026, 1, 5))
    assert out["return_window_open"] is True
    assert "damage_report_open" not in out  # the demo's tool output keeps its old shape


def test_wilson_interval_and_automated_rate():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from run_eval import summarise, wilson

    lo, hi = wilson(298, 306)
    assert 0.94 < lo < 0.955 and 0.985 < hi < 0.99
    rows = [
        {"id": "a", "resolved": True, "escalated": False},
        {
            "id": "b",
            "resolved": True,
            "escalated": True,
        },  # a right hand-off: resolved, not automated
        {"id": "c", "resolved": False, "escalated": False},
    ]
    s = summarise(rows)
    assert s["resolution_rate"] == round(2 / 3, 4)
    assert s["automated_resolution_rate"] == round(1 / 3, 4)
