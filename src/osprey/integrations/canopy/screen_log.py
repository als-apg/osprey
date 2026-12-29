"""Logging a view: what the web terminal makes of a picture and a record for the logbook.

The viewer sends its host a picture and the screen record of one screen, or of
one view of a plotting tool. The host is the web terminal, which passes both to
the logbook's draft routes over HTTP. This module holds the parts of that hop
that need no request: the checks before anything is sent, the text a new draft
starts with, and the wording of an answer for the viewer. Whether a record is
valid is the logbook's decision.

This module is stdlib-only at import time.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, tzinfo
from typing import Any, NoReturn
from urllib.parse import quote

from osprey.integrations.canopy.record_restore import is_tool, parse_source, record_targets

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

#: What the viewer calls its tools.
_TOOL_LABELS = {"correlation": "Correlation", "trace": "Data Browser", "waveform": "Waveform"}

#: The longest subject of a tool's view, in characters.
_MAX_SUBJECT = 100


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
    """The subject and details a new draft of the recorded view starts with.

    Args:
        record: The screen record's JSON, of a screen or of a tool.
        zone: The facility's timezone, for the times.

    Raises:
        ScreenLogRefused: The record does not hold what the text is made of.
    """
    try:
        document = json.loads(record, parse_constant=_not_a_number)
        return _tool_fields(document, zone) if is_tool(document) else _screen_fields(document, zone)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        raise ScreenLogRefused(
            422, REASON_INVALID_RECORD, "The screen record is not valid."
        ) from None


def _screen_fields(document: Mapping[str, Any], zone: tzinfo) -> dict[str, str]:
    screen = document["screen"]
    title = _line(screen["title"]) or _line(screen["id"])
    captured = _instant(document["capturedAt"])
    return {
        "subject": title,
        "details": (
            f"Screen: {title}\n"
            f"Control target: {_target_name(document['target'])}\n"
            f"Captured: {_period_text(captured, captured, zone)}"
        ),
    }


def _tool_fields(document: Mapping[str, Any], zone: tzinfo) -> dict[str, str]:
    """The text for a tool's view, one fact per line.

    The record's own target and live state count for the curves measured in the
    view. A curve or reference that came from an earlier record states its own.
    """
    curves = document["curves"]
    label = _TOOL_LABELS[document["tool"]["id"]]
    title = _line(document["tool"]["title"]) or label
    logged = _instant(document["capturedAt"])
    targets = record_targets(document) or [document["target"]]
    lines = [
        # A tab without a title of its own is called "Waveform" or "Waveform 2".
        f"Tool: {title}" if title.startswith(label) else f"Tool: {label} ({title})",
        f"Control target: {', '.join(dict.fromkeys(map(_target_name, targets)))}",
        f"Data: {_data_times(curves, zone)}",
        f"Logged: {_period_text(logged, logged, zone)}",
        *_signal_lines(document, zone, name_target=len(targets) > 1),
        *_reference_lines(curves, zone),
    ]
    if document["summary"]:
        lines.append(f"Settings: {'; '.join(map(_line, document['summary']))}")
    measured = not curves or any(curve["recorded"] is None for curve in curves)
    if measured and document["valueSource"] != "live":
        lines.append(f"Values not live: {_line(document['valueSource'])}")
    if document["truncated"] is not None:
        lines.append("Record cut to its size limit")
    if document["stripCharts"]:
        lines.append("Statistics strip charts: only in the picture")
    return {"subject": _tool_subject(label, curves), "details": "\n".join(lines)}


def _tool_subject(label: str, curves: Iterable[Mapping[str, Any]]) -> str:
    """The tool and its signals, each once: as many as fit, and how many more there are."""
    signals: dict[str, str] = {}
    # Measured curves first: they have the name the view shows.
    for curve in sorted(curves, key=lambda curve: curve["recorded"] is not None):
        if curve["role"] == "curve":
            signals.setdefault(curve["channel"] or curve["label"], _curve_name(curve))
    names = list(signals.values())
    if not names:
        return f"{label}: no signals"
    subject = f"{label}: {', '.join(names)}"
    shown = len(names)
    while len(subject) > _MAX_SUBJECT and shown > 1:
        shown -= 1
        subject = f"{label}: {', '.join(names[:shown])} and {len(names) - shown} more"
    return subject if len(subject) <= _MAX_SUBJECT else f"{subject[: _MAX_SUBJECT - 1]}…"


def _curve_name(curve: Mapping[str, Any]) -> str:
    """The name the view shows; a recorded curve's channel, as its label also holds a time."""
    if curve["recorded"] is not None and curve["channel"] is not None:
        return _line(curve["channel"])
    return _line(curve["label"]) or _line(curve["channel"] or curve["expression"])


def _signal_lines(document: Mapping[str, Any], zone: tzinfo, *, name_target: bool) -> Iterable[str]:
    """A line for each curve and frozen shot, and for each other channel that is disconnected.

    With *name_target* a measured curve names its target as a recorded one does.
    """
    channels = document["channels"]
    disconnected = {c["name"] for c in channels if c["connected"] is False} - {
        c["name"] for c in channels if c["connected"] is not False
    }
    for curve in document["curves"]:
        held = curve["role"] == "held"
        if not held and curve["role"] != "curve":
            continue
        name, channel, recorded = _curve_name(curve), curve["channel"], curve["recorded"]
        parts = [name]
        if channel is None:
            inputs = dict.fromkeys(map(_line, curve["inputs"].values()))
            parts = [f"{name} (formula of {', '.join(inputs)})" if inputs else f"{name} (formula)"]
        elif _line(channel) not in name:
            parts = [f"{name} ({_line(channel)})"]
        if curve["xChannel"] is not None:
            parts[0] += f" against {_line(curve['xChannel']['name'])}"
        if recorded is None:
            if name_target:
                parts.append(_on_target(document["target"]))
            if not held and channel in disconnected:
                parts.append("disconnected")
        if curve["time"] is None:
            parts.append("no data drawn")
        elif held or recorded is not None:
            parts.append(_time_text(curve["time"], zone))
        if recorded is not None:
            parts.extend(_origin(recorded))
        parts.extend(_counts(curve["counts"]))
        yield f"{'Frozen shot' if held else 'Signal'}: {', '.join(parts)}"
    for channel in channels:
        if channel["role"] != "curve" and channel["name"] in disconnected:
            yield f"{_line(channel['role']).capitalize()}: {_line(channel['name'])}, disconnected"


def _reference_lines(curves: Iterable[Mapping[str, Any]], zone: tzinfo) -> list[str]:
    """A line for each reference that came from a record, however many curves use it."""
    # A reference drawn as a line of its own is a curve with its own origin.
    stated = [curve if curve["role"] == "reference" else curve["reference"] for curve in curves]
    lines = [
        ", ".join([f"Reference: {_time_text(ref['time'], zone)}", *_origin(ref["recorded"])])
        for ref in stated
        if ref is not None and ref["recorded"] is not None
    ]
    return list(dict.fromkeys(lines))


def _origin(recorded: Mapping[str, Any]) -> list[str]:
    """Where recorded data came from: its target, its live state and its logbook entry."""
    state, source = _line(recorded["valueSource"]), _line(recorded["source"])
    parsed = parse_source(source)
    return [
        _on_target(recorded["target"]),
        "live values" if state == "live" else f"values not live ({state})",
        f"from record {source}"
        if parsed is None
        else f"from record {parsed[0]} of entry {parsed[1]}",
    ]


def _counts(counts: Mapping[str, Any]) -> list[str]:
    """The numbers of points of a curve in words, or nothing when they agree."""
    source, drawn, kept = counts["source"], counts["drawn"], counts["kept"]
    if drawn == 0 or len({source, drawn, kept} - {None}) == 1:
        return []
    if source is None:
        return [f"{drawn} points drawn", f"{kept} kept in the record"]
    return [f"{source} points at the source", f"{drawn} drawn", f"{kept} kept in the record"]


def _target_name(target: Mapping[str, Any] | None) -> str:
    """The control target's label, else its binding; "none" when the record names neither."""
    return "none" if target is None else _line(target["label"] or target["binding"] or "none")


def _on_target(target: Mapping[str, Any] | None) -> str:
    name = _target_name(target)
    return "without a control target" if name == "none" else f"on {name}"


def _data_times(curves: Iterable[Mapping[str, Any]], zone: tzinfo) -> str:
    """What the data of the view covers: periods that overlap as one, others side by side.

    Trails are older frames of a curve and a reference has its own time, so neither counts.
    """
    merged: list[tuple[datetime, datetime]] = []
    for start, end in sorted(
        _period(curve["time"])
        for curve in curves
        if curve["role"] in ("curve", "held") and curve["time"] is not None
    ):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return ", ".join(_period_text(*period, zone) for period in merged) or "none drawn"


def _time_text(time: Mapping[str, Any] | None, zone: tzinfo) -> str:
    return "no data" if time is None else _period_text(*_period(time), zone)


def _period(time: Mapping[str, Any]) -> tuple[datetime, datetime]:
    """The first and last second of a record's ``{at}`` or ``{from, to}``."""
    if "at" in time:
        return (at := _instant(time["at"])), at
    return _instant(time["from"]), _instant(time["to"])


def _instant(text: Any) -> datetime:
    """The second *text* names, in UTC."""
    instant = datetime.fromisoformat(text)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)
    return instant.astimezone(UTC).replace(microsecond=0)


def _period_text(start: datetime, end: datetime, zone: tzinfo) -> str:
    """The time in *zone*; the date and the zone are said once when both ends share them."""
    first, last = start.astimezone(zone), end.astimezone(zone)
    whole = "%Y-%m-%d %H:%M:%S %Z"
    if start == end:
        return first.strftime(whole)
    if (first.date(), first.tzname()) == (last.date(), last.tzname()):
        return f"{first:%Y-%m-%d %H:%M:%S} to {last:%H:%M:%S %Z}"
    return f"{first.strftime(whole)} to {last.strftime(whole)}"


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
