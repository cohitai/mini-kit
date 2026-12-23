"""Read-only admin page (/admin): is everything up, which version runs, how good is it, what
did visitors do. Off unless ADMIN_TOKEN is set; then the token is needed once per browser
(?token=... sets a cookie). Never shows a secret in full.
"""

import hmac
import json
import platform
import time
from pathlib import Path
from typing import Any

import httpx
import psycopg
from fastapi import APIRouter, Cookie, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse

from app import demo, stats
from app.config import Settings, get_settings

router = APIRouter(include_in_schema=False)
WEB_DIR = Path(__file__).resolve().parent / "web"
ROOT = Path(__file__).resolve().parent.parent
COOKIE = "minikit_admin"
SECRET_WORDS = ("password", "secret", "key", "token")


def _allowed(request: Request, cookie: str | None) -> None:
    want = get_settings().admin_token
    if not want:  # no token configured: the page does not exist
        raise HTTPException(404)
    auth = request.headers.get("authorization", "")
    given = cookie or (auth[7:] if auth.lower().startswith("bearer ") else "")
    if not hmac.compare_digest(given.encode(), want.encode()):
        raise HTTPException(404)  # same answer as "no such page"


@router.get("/admin")
def admin_page(
    request: Request, token: str | None = None, minikit_admin: str | None = Cookie(None)
) -> Any:
    if token is not None:  # first visit: keep it in a cookie and drop it from the address
        if not get_settings().admin_token or not hmac.compare_digest(
            token.encode(), get_settings().admin_token.encode()
        ):
            raise HTTPException(404)
        resp = RedirectResponse("/admin", status_code=303)
        resp.set_cookie(
            COOKIE, token, httponly=True, secure=True, samesite="strict", max_age=30 * 86400
        )
        return resp
    _allowed(request, minikit_admin)
    return FileResponse(WEB_DIR / "admin.html", headers={"Cache-Control": "no-store"})


@router.get("/admin/data")
def admin_data(request: Request, minikit_admin: str | None = Cookie(None)) -> dict[str, Any]:
    _allowed(request, minikit_admin)
    s = get_settings()
    return {
        "now": time.time(),
        "system": system(s),
        "checks": {"postgres": check_postgres(s), "llm": check_llm(s)},
        "settings": masked_settings(s),
        "quality": quality(s),
        "demo": {"since": stats.STARTED, "totals": stats.totals(), "per_day": stats.per_day()},
        "visitors": {"configured": False, "note": "Cloudflare API token not set up yet"},
    }


def mask(name: str, value: Any) -> Any:
    """Secrets as `sk-…a3f`: enough to tell two keys apart, never enough to use one."""
    if not any(w in name.lower() for w in SECRET_WORDS) or not isinstance(value, str):
        return value
    if not value:
        return "(not set)"
    return f"{value[:3]}…{value[-3:]}" if len(value) >= 12 else "•••"


def masked_settings(s: Settings) -> dict[str, Any]:
    return {k: mask(k, v) for k, v in s.model_dump().items()}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def system(s: Settings) -> dict[str, Any]:
    version = _read_json(demo.DEMO_DIR / "version.json") or {}
    return {
        "product": s.product_name,
        "commit": version.get("commit", "unknown"),
        "deployed_at": version.get("deployed_at"),
        "started_at": stats.STARTED,
        "python": platform.python_version(),
        "host": platform.node(),
        "features": {
            "damage_cv": s.enable_damage_cv,
            "order_gate": s.order_gate,
            "confidence_gate": s.confidence_gate,
            "llm_logprobs": s.llm_logprobs,
            "rate_limits": s.rate_per_minute > 0,
        },
    }


def check_postgres(s: Settings) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        with psycopg.connect(s.dsn(readonly=True), connect_timeout=3) as conn:
            orders = conn.execute("select count(*) from order_summary").fetchone()[0]
        return {"ok": True, "ms": _ms(t0), "orders": orders}
    except Exception as e:  # noqa: BLE001 - any failure is the answer here
        return {"ok": False, "ms": _ms(t0), "error": type(e).__name__}


def check_llm(s: Settings) -> dict[str, Any]:
    """LiteLLM's model list: which routes exist (minifin = 4090 with the cloud fallback)."""
    t0 = time.perf_counter()
    try:
        r = httpx.get(
            f"{s.llm_base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {s.llm_api_key}"},
            timeout=4,
        )
        r.raise_for_status()
        return {"ok": True, "ms": _ms(t0), "models": [m["id"] for m in r.json().get("data", [])]}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "ms": _ms(t0), "error": type(e).__name__}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


KEEP_SUMMARY = (
    "resolution_rate",
    "resolution_ci95",
    "automated_resolution_rate",
    "groundedness",
    "tool_choice_accuracy",
    "citation_accuracy",
    "escalation_precision",
    "escalation_recall",
    "damage_verdict_accuracy",
    "photo_routing_accuracy",
    "resolution_by_kind",
    "model",
)


def eval_history(results_dir: Path) -> dict[str, Any]:
    """Agent evals (evals/results/<timestamp>.json) and damage-detector runs, newest first."""
    agent, damage = [], []
    # Newest first by the timestamp every results file ends with (…20261209T154119Z.json).
    for p in sorted(results_dir.glob("*.json"), key=lambda p: p.stem[-16:], reverse=True):
        d = _read_json(p) or {}
        summ = d.get("summary") if isinstance(d.get("summary"), dict) else None
        if not summ:
            continue
        if (p.name[:8].isdigit() or p.name.startswith("sealed-")) and "resolution_rate" in summ:
            agent.append(
                {"file": p.name, "n": summ.get("n"), "sealed": p.name.startswith("sealed-")}
                | {k: _clean(summ.get(k)) for k in KEEP_SUMMARY if k in summ}
            )
        elif p.name.startswith("damage-") and "image_auroc" in summ:
            damage.append(
                {
                    "file": p.name,
                    "method": summ.get("method"),
                    "model": summ.get("model"),
                    "auroc": summ.get("image_auroc"),
                    "recall": summ.get("recall"),
                    "false_alarm_rate": summ.get("false_alarm_rate"),
                    "pixel_iou": summ.get("pixel_iou"),
                }
            )
    return {"agent": agent[:20], "damage": damage[:20]}


def _clean(v: Any) -> Any:
    """NaN (a metric with no cases) is not valid JSON."""
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    return v


def quality(s: Settings) -> dict[str, Any]:
    # Local runs read evals/results/ directly; servers get the digest push.sh writes
    # (scripts/eval_summaries.py), because evals/results/ is not shipped.
    results = ROOT / "evals" / "results"
    if results.is_dir():
        return eval_history(results) | {"source": "evals/results"}
    digest = _read_json(demo.DEMO_DIR / "evals.json")
    return (digest or {"agent": [], "damage": []}) | {"source": "evals.json"}
