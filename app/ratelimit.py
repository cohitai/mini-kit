"""Per-visitor and site-wide request caps for the public demo, so a bot cannot spend the LLM budget.

In memory: one API process (the Azure VM runs one uvicorn worker), counts reset on restart.
"""

import hmac
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app import stats
from app.config import get_settings

_hits: dict[str, deque[float]] = defaultdict(deque)
_global: deque[float] = deque()
DAY = 86_400.0


def _client(request: Request) -> str:
    # uvicorn --proxy-headers already puts the real address from Caddy's X-Forwarded-For here.
    return request.client.host if request.client else "unknown"


def _trim(q: deque[float], now: float) -> None:
    while q and now - q[0] > DAY:
        q.popleft()


def check(request: Request) -> None:
    """FastAPI dependency: raise 429 when the visitor or the whole site is over its cap."""
    s = get_settings()
    if s.rate_per_minute <= 0:
        return
    token = request.headers.get("x-admin-token", "")
    if s.admin_token and token and hmac.compare_digest(token.encode(), s.admin_token.encode()):
        return  # the owner's checks (make demo-check against the live site) are not visitors
    now = time.time()
    q = _hits[_client(request)]
    _trim(q, now)
    _trim(_global, now)
    last_minute = sum(1 for t in q if now - t < 60)
    if last_minute >= s.rate_per_minute or len(q) >= s.rate_per_day:
        stats.record("rate_limited")
        raise HTTPException(429, "Too many messages from you for now. Try again later.")
    if len(_global) >= s.rate_global_per_day:
        stats.record("rate_limited")
        raise HTTPException(429, "The demo has reached today's limit. Try again tomorrow.")
    q.append(now)
    _global.append(now)


def reset() -> None:
    _hits.clear()
    _global.clear()
