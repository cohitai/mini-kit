"""The shop the agent works for: the Olist demo by default, or an onboarded shop (SHOP=<slug>).

An onboarded shop's settings come from its shop.toml, which `scripts/onboard.py load` stores in
`shop_<slug>.shop_config`. The read-only connection already has that schema first on its
search_path, so a plain `shop_config` resolves to the right shop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from app.config import get_settings


@dataclass(frozen=True)
class Shop:
    name: str
    intro: str  # completes "You are the customer-support assistant for ..."
    currency: str
    languages: tuple[str, ...]
    return_window_days: int
    damage_report_days: int
    support_hours: str = ""
    onboarded: bool = False


# The demo: Olist orders, the help center in kb/articles (7 days for returns and damage).
DEMO = Shop(
    name="Loja Aurora",
    intro="an online marketplace in Brazil",
    currency="BRL",
    languages=("en", "pt"),
    return_window_days=7,
    damage_report_days=7,
)

_CONFIG = "SELECT key, value FROM shop_config"


def from_config(cfg: dict[str, Any]) -> Shop:
    """Build a Shop from the shop_config rows (the keys and tables of shop.toml)."""
    policies = cfg.get("policies") or {}
    support = cfg.get("support") or {}
    name = str(cfg["name"])
    return Shop(
        name=name,
        intro=f"{name}, an online shop in {cfg['country']}",
        currency=str(cfg["currency"]),
        languages=tuple(cfg.get("languages") or ["en"]),
        return_window_days=int(policies["return_window_days"]),
        damage_report_days=int(policies["damage_report_days"]),
        support_hours=str(support.get("hours") or ""),
        onboarded=True,
    )


@lru_cache
def current() -> Shop:
    """The shop for this process. Read once: SHOP is fixed for the life of the server."""
    if not get_settings().shop:
        return DEMO
    from app.db import fetch_all

    rows = fetch_all(_CONFIG, {})
    cfg = {r["key"]: r["value"] if not isinstance(r["value"], str) else _json(r["value"])
           for r in rows}  # fmt: skip
    return from_config(cfg)


def _json(v: str) -> Any:
    try:
        return json.loads(v)
    except ValueError:
        return v
