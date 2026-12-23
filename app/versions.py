"""Model picker: which fine-tune answers a chat.

The 4090 serves one base model with several LoRA adapters (v4, v5, v6...), so switching version
costs nothing. A version `v6` is the LiteLLM route `minifin-v6` (with the cloud fallback) and
`minifin-v6-local` (without, for evals). Descriptions and published scores live in
`app/versions.json`, so the picker shows what each version is good and bad at.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from typing import Any

from app.config import get_settings

NOTES = Path(__file__).with_name("versions.json")
# The route chosen for the request being handled: every LLM call in it (agent, screenshot
# reading, photo routing) uses the same version, so a version is judged on all of its work.
_chosen: ContextVar[str | None] = ContextVar("model_route", default=None)


def llm_model() -> str:
    """The model every LLM call should use: the request's chosen version, else LLM_MODEL."""
    return _chosen.get() or get_settings().llm_model


@contextmanager
def using(route: str | None) -> Iterator[None]:
    token = _chosen.set(route)
    try:
        yield
    finally:
        _chosen.reset(token)


def available() -> list[str]:
    return [v.strip() for v in get_settings().model_versions.split(",") if v.strip()]


def default() -> str | None:
    versions = available()
    if not versions:
        return None
    d = get_settings().model_default
    return d if d in versions else versions[0]


def route(version: str | None) -> str | None:
    """The LiteLLM route for a requested version; None means the app's usual model. Raises
    ValueError for a version this server does not offer."""
    versions = available()
    if not versions:
        if version:
            raise ValueError("this server has no model picker")
        return None
    v = version or default()
    if v not in versions:
        raise ValueError(f"unknown model {version!r}; choose one of {', '.join(versions)}")
    return f"minifin-{v}"


@cache
def _notes() -> dict[str, Any]:
    return json.loads(NOTES.read_text()) if NOTES.exists() else {}


def listing() -> dict[str, Any]:
    notes = _notes()
    return {
        "default": default(),
        "models": [{"id": v, **notes.get(v, {"label": v})} for v in available()],
    }
