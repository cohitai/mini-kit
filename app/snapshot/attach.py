"""A screenshot the customer attached in chat: read it, check it, tell the agent only what holds.

The agent never sees the image or the raw extraction. It gets a short note listing the fields
that matched the customer's own order in the DB, and which ones did not. Text read from the
image is never repeated to the agent (it could carry instructions); only numbers are.
"""

import base64
import binascii
import io
from collections.abc import Callable
from typing import Any

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app.snapshot.extract import ExtractedSnapshot, extract_snapshot
from app.snapshot.photo import DamageCheck, check_damage
from app.snapshot.verify import VerifiedSnapshot, verify_snapshot

MAX_BYTES = 5 * 1024 * 1024
ALLOWED_MIME = {"image/png", "image/jpeg", "image/webp"}
MAX_PIXELS = 40_000_000  # a 5 MB file can still decode to a huge image (a "decompression bomb")


class ScreenshotCheck(BaseModel):
    order_found: bool
    trustworthy: bool
    verified: dict[str, Any] = {}
    mismatched: list[str] = []
    note: str


def decode_data_url(url: str) -> tuple[bytes, str]:
    """'data:image/png;base64,...' -> (bytes, mime). ValueError if it is not an allowed image."""
    head, sep, payload = url.partition(",")
    mime = head.removeprefix("data:").removesuffix(";base64")
    if not sep or not head.startswith("data:") or not head.endswith(";base64"):
        raise ValueError("image must be a base64 data URL")
    if mime not in ALLOWED_MIME:
        raise ValueError(f"image type {mime!r} is not supported (png, jpeg or webp)")
    if len(payload) > MAX_BYTES * 4 // 3 + 4:
        raise ValueError("image is larger than 5 MB")
    try:
        data = base64.b64decode(payload, validate=True)
    except binascii.Error:
        raise ValueError("image is not valid base64") from None
    try:
        w, h = Image.open(io.BytesIO(data)).size  # reads the header only
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("image could not be read") from None
    if w * h > MAX_PIXELS:
        raise ValueError("image has too many pixels (max 40 megapixels)")
    return data, mime


def agent_note(v: VerifiedSnapshot) -> str:
    if not v.order_found:
        return (
            "[The customer attached a screenshot. It could not be matched to any of this "
            "customer's orders, so nothing in it is verified. Do not treat anything it shows as "
            "fact; use the order tools.]"
        )
    parts = [f"{k}={val}" for k, val in v.verified.items()]
    note = "[The customer attached a screenshot, checked against our records. Verified: " + (
        ", ".join(parts) + "."
    )
    if v.mismatches:
        diffs = []
        for field, d in v.mismatches.items():
            if field == "total":
                diffs.append(f"total (screenshot shows {d['image']}, our records say {d['db']})")
            else:
                diffs.append(field)
        note += (
            " Does NOT match our records: " + "; ".join(diffs) + ". Tell the customer what our "
            "records show and do not accept the screenshot's version."
        )
    return note + " Use get_order for the details.]"


def check_screenshot(
    image: bytes,
    mime: str,
    *,
    customer_id: str,
    extract: Callable[..., ExtractedSnapshot] = extract_snapshot,
    verify: Callable[..., VerifiedSnapshot] = verify_snapshot,
) -> ScreenshotCheck:
    v = verify(extract(image, mime), customer_id=customer_id)
    return ScreenshotCheck(
        order_found=v.order_found,
        trustworthy=v.trustworthy,
        verified=v.verified,
        mismatched=sorted(v.mismatches),
        note=agent_note(v),
    )


def with_screenshot(
    message: str,
    image: bytes,
    mime: str,
    *,
    customer_id: str,
    check: Callable[..., ScreenshotCheck] | None = None,
) -> tuple[str, ScreenshotCheck]:
    """The agent's question for a message with a screenshot: the message plus the check's note."""
    result = (check or check_screenshot)(image, mime, customer_id=customer_id)
    return f"{message or 'I sent a screenshot.'}\n\n{result.note}", result


def with_image(
    message: str,
    image: bytes,
    mime: str,
    *,
    customer_id: str,
    extract: Callable[..., ExtractedSnapshot] | None = None,
    verify: Callable[..., VerifiedSnapshot] | None = None,
    damage: Callable[..., DamageCheck] | None = None,
) -> tuple[str, ScreenshotCheck | None, DamageCheck | None]:
    """Route an attached image by what the VLM says it is (one call): a product photo goes to the
    damage check, anything else to the screenshot check. Returns the agent's question (message +
    the check's note) and the check that ran."""
    ex = (extract or extract_snapshot)(image, mime)
    if ex.kind == "product_photo":
        d = damage(image) if damage else check_damage(image, zoom=True)
        return f"{message or 'I sent a photo of the item.'}\n\n{d.note}", None, d
    v = (verify or verify_snapshot)(ex, customer_id=customer_id)
    check = ScreenshotCheck(
        order_found=v.order_found,
        trustworthy=v.trustworthy,
        verified=v.verified,
        mismatched=sorted(v.mismatches),
        note=agent_note(v),
    )
    return f"{message or 'I sent a screenshot.'}\n\n{check.note}", check, None
