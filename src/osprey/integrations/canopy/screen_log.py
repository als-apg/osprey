"""Logging a screen: what the web terminal makes of a picture and a record for the logbook.

The viewer sends its host a picture and the screen record of one screen. The
host is the web terminal, which passes both to the logbook's draft routes over
HTTP. This module holds the parts of that hop that need no request: the checks
before anything is sent, the text a new draft starts with, and the wording of
an answer for the viewer. Whether a record is valid is the logbook's decision.

This module is stdlib-only at import time.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, tzinfo
from typing import Any, NoReturn
from urllib.parse import quote

__all__ = [
    "LOGBOOK_PANEL_ID",
    "MAX_RECORD_BYTES",
    "REASON_BAD_REQUEST",
    "REASON_INVALID_IMAGE",
    "REASON_INVALID_RECORD",
    "REASON_LOGBOOK_UNAVAILABLE",
    "ScreenLogRefused",
    "check_image",
    "check_record",
    "draft_fields",
    "navigate_message",
    "object_in",
    "refusal_in",
]

#: The panel whose server keeps the drafts, and which opens the draft.
LOGBOOK_PANEL_ID = "ariel"

#: The largest screen record, in bytes.
MAX_RECORD_BYTES = 1024 * 1024

REASON_BAD_REQUEST = "bad_request"
REASON_INVALID_IMAGE = "invalid_image"
REASON_INVALID_RECORD = "invalid_record"
REASON_LOGBOOK_UNAVAILABLE = "logbook_unavailable"

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ScreenLogRefused(Exception):
    """A request that is not answered with a draft.

    Attributes:
        status: The HTTP status to answer with.
        reason: The code a client acts on.
        detail: One sentence saying why, for the person at the screen.
    """

    def __init__(self, status: int, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.reason = reason
        self.detail = detail


def check_image(data: bytes) -> None:
    """Refuse a picture that is not a PNG."""
    if not data.startswith(_PNG_SIGNATURE):
        raise ScreenLogRefused(422, REASON_INVALID_IMAGE, "The picture of the screen is not a PNG.")


def check_record(data: bytes) -> None:
    """Refuse a record above the size limit."""
    if len(data) > MAX_RECORD_BYTES:
        raise ScreenLogRefused(413, REASON_INVALID_RECORD, "The screen record is too large.")


def draft_fields(record: bytes, zone: tzinfo) -> dict[str, str]:
    """The subject and details a new draft of the recorded screen starts with.

    Args:
        record: The screen record's JSON.
        zone: The facility's timezone, for the capture time.

    Raises:
        ScreenLogRefused: The record does not hold what the text is made of.
    """
    try:
        document = json.loads(record, parse_constant=_not_a_number)
        screen, target = document["screen"], document["target"]
        title = _line(screen["title"]) or _line(screen["id"])
        label = "none" if target is None else _line(target["label"])
        captured = datetime.fromisoformat(document["capturedAt"])
        if captured.tzinfo is None:
            captured = captured.replace(tzinfo=UTC)
        time = captured.astimezone(zone).strftime("%Y-%m-%d %H:%M:%S %Z")
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise ScreenLogRefused(
            422, REASON_INVALID_RECORD, "The screen record is not valid."
        ) from None
    return {
        "subject": title,
        "details": f"Screen: {title}\nControl target: {label}\nCaptured: {time}",
    }


def navigate_message(url_prefix: str, draft_id: str) -> dict[str, str]:
    """The message that makes the terminal's page open a draft in the logbook panel."""
    return {
        "type": "osprey:navigate",
        "panel": LOGBOOK_PANEL_ID,
        "url": f"{url_prefix}/panel/{LOGBOOK_PANEL_ID}/#create?draft={quote(draft_id, safe='')}",
    }


def object_in(body: bytes) -> dict[str, Any]:
    """The JSON object in a logbook answer; empty when there is none."""
    try:
        document = json.loads(body)
    except (ValueError, RecursionError):
        return {}
    return document if isinstance(document, dict) else {}


def refusal_in(status: int, body: bytes) -> ScreenLogRefused:
    """What a logbook answer other than a success tells the viewer.

    A refusal that states its reason in a sentence keeps status, code and
    sentence. Anything else is the logbook not answering as it should.
    """
    answer = object_in(body)
    detail, code = answer.get("detail"), answer.get("code")
    if 400 <= status < 500 and isinstance(detail, str) and detail:
        return ScreenLogRefused(
            status, code if isinstance(code, str) and code else REASON_BAD_REQUEST, detail
        )
    return ScreenLogRefused(
        502, REASON_LOGBOOK_UNAVAILABLE, "The logbook gave no usable answer. Check its drafts."
    )


def _line(value: Any) -> str:
    """*value* as one line of text that can be sent as UTF-8."""
    if not isinstance(value, str):
        raise TypeError("not a string")
    return " ".join(value.encode("utf-8", "replace").decode("utf-8").split())


def _not_a_number(text: str) -> NoReturn:
    raise ValueError(f"{text} is not a JSON number")
