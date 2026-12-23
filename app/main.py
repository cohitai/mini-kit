"""HTTP API. Customer identity is a request field for now (demo auth)."""

import hashlib
import hmac
import json
import os
import re
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import admin, demo, gate, ratelimit, scenario, stats, versions
from app.agent.loop import AgentResult, run_agent
from app.agent.shorten import OFFER, close_with_offer, shorten
from app.config import get_settings
from app.llm import client as llm_client
from app.snapshot import attach
from app.snapshot.attach import ScreenshotCheck, decode_data_url
from app.snapshot.photo import DamageCheck, check_damage
from app.tools.sql import as_of, get_order

WEB_DIR = Path(__file__).resolve().parent / "web"

# No /docs or /openapi.json on the public demo (ENABLE_DOCS=true locally to get them back).
_docs = os.environ.get("ENABLE_DOCS", "").lower() in ("1", "true", "yes")
app = FastAPI(
    title="Mini-kit",
    docs_url="/docs" if _docs else None,
    redoc_url="/redoc" if _docs else None,
    openapi_url="/openapi.json" if _docs else None,
)
app.include_router(admin.router)


MAX_TURNS = 12  # history kept: the last 6 exchanges
MAX_CHARS = 4000  # per message, history included
# /shorten only rewrites answers this server gave: /chat signs each full answer (per process).
_SIGN_KEY = os.urandom(32)


def sign(text: str) -> str:
    return hmac.new(_SIGN_KEY, text.encode(), hashlib.sha256).hexdigest()[:32]


def clean_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The browser sends the conversation so far; it is untrusted. Only plain user and assistant
    text goes to the model: no system or tool messages, no tool calls, capped in count and size."""
    out = [
        {"role": m["role"], "content": m["content"][:MAX_CHARS]}
        for m in history
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
    ]
    return out[-MAX_TURNS:]


class ChatRequest(BaseModel):
    customer_id: str = ""  # Olist customer_unique_id (demo sign-in); ignored behind the gate
    gate_token: str | None = None  # from POST /gate; required when ORDER_GATE is on
    message: str = ""
    history: list[dict[str, Any]] = []
    image: str | None = None  # optional screenshot as a data URL (png, jpeg or webp)
    lang: Literal["en", "pt", "es", "de", "gl"] = "en"  # reply language (the demo's language menu)
    max_words: int | None = Field(None, ge=0, le=400)  # answer length layer; None: server default
    model: str | None = None  # a version from GET /models; None: the server's default
    # The order the customer selected on the page (must be theirs); told to the agent as context.
    order_id: str | None = Field(None, pattern=r"^[0-9a-zA-Z]{8,40}$")


class Step(BaseModel):
    name: str
    arguments: dict[str, Any]


class TraceEvent(BaseModel):
    """One stage of the pipeline, in order: image check, model calls, tool calls."""

    kind: str  # "image_check" | "model" | "tool"
    name: str
    ms: float
    detail: dict[str, Any] = {}


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    tools_used: list[str]
    steps: list[Step]
    escalated: bool
    # Set when an image was attached. `screenshot.note` is what the agent was told; keep it with
    # the user's turn in `history` so follow-ups know what was verified.
    screenshot: ScreenshotCheck | None = None
    # Set when the image was a product photo: the damage report, with an outline for the demo.
    damage: DamageCheck | None = None
    # The pipeline with timings, for the demo's "behind the scenes" view.
    trace: list[TraceEvent] = []
    # Calibrated probability that the answer is right (models/confidence.json); None without it.
    confidence: float | None = None
    # The answer before the length layer shortened it (None: not shortened), for "show more".
    full_answer: str | None = None
    # Signature of the full answer: lets the page ask /shorten for other lengths of it.
    full_sig: str = ""
    # The answer left out what an earlier answer said: 1 = the assistant's last message, 2 = ...
    refers_back: int | None = None
    # The version asked for (GET /models) and the model that actually answered: a LoRA name
    # like "v4", or the cloud fallback's name when the 4090 was down.
    model: str | None = None
    served_by: list[str] = []


@app.get("/models")
def models() -> dict[str, Any]:
    """The versions a chat may pick, with what each one is good and bad at."""
    return versions.listing()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


class GateRequest(BaseModel):
    code: str  # AUR-XXXX-XXXX
    postcode: str


@app.post("/gate", dependencies=[Depends(ratelimit.check)])
def open_order_gate(req: GateRequest) -> dict[str, Any]:
    """Code + postcode -> a signed token for /chat and the order's summary for the page. One
    answer for every failure, so a guesser learns nothing."""
    if not get_settings().gate_secret:
        raise HTTPException(503, "the order check is not set up on this server")
    opened = gate.open_gate(req.code, req.postcode)
    stats.record("gate_open" if opened else "gate_fail")
    if opened is None:
        raise HTTPException(404, "we couldn't find an order with that code and postcode")
    order = get_order(opened.order_id, customer_id=opened.customer_id)
    keep = (
        "status_label",
        "purchased_at",
        "shipped_on",
        "delivered_on",
        "estimated_delivery",
        "delivered_days_late",
        "days_late",
        "return_window_open",
        "items",
        "total_paid",
    )
    return {
        "token": gate.issue_token(opened),
        "code": opened.code,
        "order": {k: order.get(k) for k in keep if k in order},
    }


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(ratelimit.check)])
def chat(req: ChatRequest) -> ChatResponse:
    customer_id, note, tools_off = req.customer_id, None, frozenset()
    context_order: str | None = None
    opened = gate.read_token(req.gate_token) if req.gate_token else None
    if req.gate_token and opened is None:
        raise HTTPException(401, "your order session has expired; enter the order code again")
    if opened:
        customer_id, note, tools_off = (
            opened.customer_id,
            gate.agent_note(opened),
            gate.GATED_TOOLS_OFF,
        )
    elif get_settings().order_gate:
        raise HTTPException(401, "enter your order code and postcode first")
    elif not customer_id:
        raise HTTPException(400, "customer_id is missing")
    if req.order_id and not opened:
        # Only an order of this customer can be put in context (the same check the tools make).
        if not get_order(req.order_id, customer_id=customer_id).get("found", True):
            raise HTTPException(403, "that order is not one of yours")
        note, context_order = gate.selected_note(req.order_id), req.order_id
    try:
        route = versions.route(req.model)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    with versions.using(route):
        question, check, dmg, image_ms = req.message, None, None, 0.0
        if req.image:
            try:
                image, mime = decode_data_url(req.image)
            except ValueError as e:
                raise HTTPException(400, str(e)) from None
            t0 = time.perf_counter()
            question, check, dmg = attach.with_image(
                req.message, image, mime, customer_id=customer_id
            )
            image_ms = round((time.perf_counter() - t0) * 1000, 1)
        elif not req.message.strip():
            raise HTTPException(400, "message is empty")
        if len(req.message) > MAX_CHARS:
            raise HTTPException(400, f"message is longer than {MAX_CHARS} characters")
        result = run_agent(
            question,
            customer_id=customer_id,
            history=clean_history(req.history),
            lang=req.lang,
            note=note,
            tools_off=tools_off,
            pinned_order=opened.order_id if opened else None,
            context_order=context_order,
            max_words=req.max_words,
        )
    stats.record("chat")
    if req.image:
        stats.record("chat_photo")
    if result.escalated:
        stats.record("handoff")
    return ChatResponse(
        answer=result.answer,
        full_answer=result.full_answer,
        full_sig=sign(result.full_answer or result.answer),
        refers_back=result.refers_back,
        citations=result.citations,
        tools_used=[c.name for c in result.tool_calls],
        steps=[Step(name=c.name, arguments=c.arguments) for c in result.tool_calls],
        escalated=result.escalated,
        screenshot=check,
        damage=dmg,
        trace=_trace(result, check, image_ms, dmg),
        confidence=result.confidence,
        model=req.model or versions.default(),
        served_by=sorted({m.served_by for m in result.model_steps if m.served_by}),
    )


def _trace(
    result: AgentResult,
    check: ScreenshotCheck | None,
    image_ms: float,
    dmg: DamageCheck | None = None,
) -> list[TraceEvent]:
    """Model steps and tool calls interleaved as they ran: each model step is followed by the
    tools it decided to call."""
    events = []
    if check is not None:
        detail = {
            "trustworthy": check.trustworthy,
            "order_found": check.order_found,
            "mismatched": check.mismatched,
        }
        events.append(TraceEvent(kind="image_check", name="screenshot", ms=image_ms, detail=detail))
    if dmg is not None:
        detail = dmg.model_dump(
            include={
                "available",
                "detected",
                "score",
                "threshold",
                "area_frac",
                "severity",
                "box",
                "model",
            }
        )
        events.append(TraceEvent(kind="image_check", name="damage", ms=image_ms, detail=detail))
    calls = iter(result.tool_calls)
    for i, m in enumerate(result.model_steps, 1):
        detail = {
            "step": i,
            "decided": m.decided,
            "prompt_tokens": m.prompt_tokens,
            "completion_tokens": m.completion_tokens,
        }
        events.append(TraceEvent(kind="model", name="model", ms=m.ms, detail=detail))
        for _ in [] if m.decided == ["answer"] else m.decided:
            c = next(calls, None)
            if c is None:
                break
            detail = {"arguments": c.arguments, "result": demo.tool_summary(c.name, c.result)}
            events.append(TraceEvent(kind="tool", name=c.name, ms=c.ms, detail=detail))
    return events


# --- demo chat UI ------------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def landing() -> FileResponse:
    return FileResponse(WEB_DIR / "landing.html")


@app.api_route("/console", methods=["GET", "HEAD"], include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/demo/customers")
def demo_customers() -> dict[str, Any]:
    try:
        sample = demo.sample_customers()
    except Exception:  # DB down: the UI still works with the test id
        sample = []
    return {"default": demo.TEST_CUSTOMER, "customers": sample}


# --- sales demo: a fictional shop with a real dataset customer ---------------------------
@app.api_route("/demo", methods=["GET", "HEAD"], include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(WEB_DIR / "demo.html")


@app.get("/demo/persona")
def demo_persona(
    customer_id: Annotated[str | None, Query(pattern=scenario.CUSTOMER_ID)] = None,
    persona: Annotated[int, Query(ge=0, lt=demo.PERSONAS)] = 0,
) -> dict[str, Any]:
    """The demo customer: the dataset persona, or a made-up one from the scenario builder
    (`customer_id`, only sandbox ids: a visitor cannot open other dataset customers here).
    `persona` picks one of the demo's dataset customers, so each demo account has its own orders."""
    s = get_settings()
    customer = customer_id or demo.persona_id(persona)
    if customer is None:
        raise HTTPException(503, "no demo persona (is the database loaded?)")
    orders = demo.persona_orders(customer)
    if customer_id and not orders:
        raise HTTPException(404, "this made-up customer has expired")
    receipt = demo.receipt_meta()
    if receipt and not any(o["order_id"] == receipt.get("order_id") for o in orders):
        receipt = None  # the forged receipt belongs to the dataset persona's order
    return {
        "product": s.product_name,
        "shop": s.shop_name,
        "display_name": "Pedro",  # invented; the orders are real rows of the public Olist dataset
        "customer_id": customer,
        "as_of": as_of(),
        "orders": orders,
        "made_up": bool(customer_id),
        "receipt": receipt,
        "photos": demo.demo_photos(),
        "category_photos": demo.category_photos(),
        "postcode": demo.persona_postcode(customer),
        "order_gate": s.order_gate and bool(s.gate_secret),
    }


@app.get("/demo/receipt.png", include_in_schema=False)
def demo_receipt() -> FileResponse:
    if not demo.RECEIPT.is_file():
        raise HTTPException(404, "run scripts/make_demo_assets.py first")
    return FileResponse(demo.RECEIPT, media_type="image/png")


@app.get("/demo/gallery")
def demo_gallery() -> dict[str, Any]:
    """The 'Create your photo' wizard's choices: item, damage, severity -> AI-made photo files."""
    return demo.gallery()


@app.get("/demo/gallery/{category}/{name}", include_in_schema=False)
def demo_gallery_photo(category: str, name: str) -> FileResponse:
    path = demo.gallery_photo(category, name)
    if path is None:
        raise HTTPException(404, "no such photo")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/demo/photo/category/{category}.jpg", include_in_schema=False)
def demo_category_photo(category: str) -> FileResponse:
    path = demo.category_photo(category)
    if path is None:
        raise HTTPException(404, "no example photo for this category")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/demo/photo/{kind}.jpg", include_in_schema=False)
def demo_photo(kind: str) -> FileResponse:
    path = demo.PHOTOS.get(kind)
    if path is None or not path.is_file():
        raise HTTPException(404, "run scripts/make_demo_assets.py --photos first")
    return FileResponse(path, media_type="image/jpeg")


# --- Damage lab (/lab): the vision part on its own -----------------------------------------
LAB_DIR = demo.DEMO_DIR / "lab"  # scripts/make_demo_assets.py --lab
LAB_FILE = re.compile(r"^[a-z0-9_-]+\.(jpg|png)$")


class DamageRequest(BaseModel):
    image: str  # data URL (png, jpeg or webp), up to 5 MB


@app.api_route("/lab", methods=["GET", "HEAD"], include_in_schema=False)
def lab_page() -> FileResponse:
    return FileResponse(WEB_DIR / "lab.html")


@app.get("/lab/samples")
def lab_samples() -> dict[str, Any]:
    f = LAB_DIR / "lab.json"
    return json.loads(f.read_text()) if f.is_file() else {"items": [], "correct": 0, "pairs": None}


@app.get("/lab/files/{name}", include_in_schema=False)
def lab_file(name: str) -> FileResponse:
    if not LAB_FILE.match(name) or not (LAB_DIR / name).is_file():
        raise HTTPException(404, "no such file")
    return FileResponse(LAB_DIR / name)


class ShortenRequest(BaseModel):
    text: str = Field(max_length=MAX_CHARS)  # a full answer from /chat
    sig: str  # its full_sig
    max_words: int = Field(ge=0, le=400)  # 0: the full answer back
    lang: Literal["en", "pt", "es", "de", "gl"] = "en"
    model: str | None = None


@app.post("/shorten", dependencies=[Depends(ratelimit.check)])
def shorten_answer(req: ShortenRequest) -> dict[str, Any]:
    """Another length of an answer /chat gave (the demo's per-answer Short / Medium / Full). Only
    signed answers: this is not a general rewriting service. Same checks as the length layer."""
    if not hmac.compare_digest(sign(req.text), req.sig):
        raise HTTPException(403, "not an answer from this server")
    try:
        route = versions.route(req.model)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    with versions.using(route):
        out = shorten(
            req.text, req.max_words, client=llm_client(), model=versions.llm_model(), lang=req.lang
        )
    offer = OFFER.get(req.lang, OFFER["en"])
    if req.text.rstrip().endswith(offer) and not out.rstrip().endswith(offer):
        out = close_with_offer(out, req.lang)  # keep the closing offer the full answer had
    return {"answer": out, "shortened": out != req.text}


@app.post("/damage", response_model=DamageCheck, dependencies=[Depends(ratelimit.check)])
def damage(req: DamageRequest) -> DamageCheck:
    """The damage check on its own: the segmenter's report for one product photo, with a heat map.
    No language model is involved."""
    try:
        image, _ = decode_data_url(req.image)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    t0 = time.perf_counter()
    try:
        rep = check_damage(image, heatmap=True, zoom=True)
    except OSError:
        raise HTTPException(400, "that file is not a readable image") from None
    if not rep.available:
        raise HTTPException(503, "the damage check is not running on this server right now")
    stats.record("lab_check")
    return rep.model_copy(update={"ms": round((time.perf_counter() - t0) * 1000, 1)})


@app.get("/kb/{article_id}")
def kb_article(article_id: str) -> dict[str, str]:
    art = demo.article(article_id)
    if art is None:
        raise HTTPException(404, "unknown article")
    return art


@app.get("/scenario/options")
def scenario_options() -> dict[str, Any]:
    """What the scenario form offers: categories, payment types, statuses, the shop's today and
    presets (starting points, dated relative to today)."""
    today = as_of()
    return {
        "as_of": today,
        "enabled": bool(get_settings().pg_sandbox_password),
        "categories": sorted(scenario.categories()),
        "payment_types": list(scenario.PAYMENT_TYPES),
        "statuses": list(scenario.STATUSES),
        "presets": scenario.presets(today),
    }


@app.post("/scenario", dependencies=[Depends(ratelimit.check)])
def create_scenario(req: scenario.ScenarioIn) -> dict[str, Any]:
    """Store a made-up order. Chat about it with /chat and the returned customer_id; `order` is
    exactly what the agent's get_order tool will see (days late, return window, total...)."""
    try:
        copy, persona = None, demo.persona_id(req.persona)
        if req.start_from_demo and not req.customer_id and persona:
            copy = scenario.demo_copy(persona)
        ids = scenario.create(req, as_of(), copy)
    except scenario.ScenarioError as e:
        raise HTTPException(422, str(e)) from None
    order = get_order(ids["order_id"], customer_id=ids["customer_id"])
    return {**ids, "expires_in_hours": int(scenario.TTL.total_seconds() // 3600), "order": order}
