from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app import ratelimit
from app.config import get_settings


def _client(per_minute: int, per_day: int = 100, total: int = 100) -> TestClient:
    s = get_settings()
    s.rate_per_minute, s.rate_per_day, s.rate_global_per_day = per_minute, per_day, total
    ratelimit.reset()
    app = FastAPI()

    @app.post("/x", dependencies=[Depends(ratelimit.check)])
    def x() -> dict[str, bool]:
        return {"ok": True}

    return TestClient(app)


def test_off_by_default_zero():
    c = _client(0)
    assert all(c.post("/x").status_code == 200 for _ in range(50))


def test_per_minute_cap():
    c = _client(3)
    codes = [c.post("/x").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]


def test_global_cap():
    c = _client(100, total=2)
    assert [c.post("/x").status_code for _ in range(3)] == [200, 200, 429]
    get_settings().rate_per_minute = 0
