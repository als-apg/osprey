"""A logged screen or tool view in the web terminal: opening it again.

The logbook's reader asks the terminal whether a recorded view can be opened
again. The viewer asks it for the values a screen can put back, or for the
whole record of a tool. The terminal reads the record from the logbook over
HTTP. This module holds the parts of both that need no request: the source id,
the comparison of control targets, and the answers made from a record. The
record is one the logbook has checked against the record's schema.

An answer only lists values and URLs. What a screen can write of them, and every write,
is the viewer's part.

This module is stdlib-only at import time.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import quote, urlencode

__all__ = [
    "REFUSED_DRAFT_SCREEN",
    "REFUSED_NOT_FOUND",
    "REFUSED_NOT_LIVE",
    "REFUSED_OTHER_TARGET",
    "REFUSED_SETTINGS_VERSION",
    "REFUSED_TOOL_MISSING",
    "SCREEN_DRAFT",
    "SCREEN_LIBRARY",
    "SCREEN_MISSING",
    "is_draft",
    "is_screen_record",
    "is_tool",
    "parse_source",
    "record_targets",
    "refused",
    "restore_reply",
    "same_target",
    "status_reply",
    "tool_restore_reply",
    "tool_status_reply",
]

REFUSED_DRAFT_SCREEN = "draft_screen"
REFUSED_NOT_FOUND = "not_found"
REFUSED_NOT_LIVE = "not_live"
REFUSED_OTHER_TARGET = "other_target"
#: The viewer cannot open the recorded settings of the tool.
REFUSED_SETTINGS_VERSION = "settings_version"
#: The viewer does not have the tool, or the tool keeps no records.
REFUSED_TOOL_MISSING = "tool_missing"

#: What a recorded screen is now: an operator's draft, a screen of the
#: library, or neither.
SCREEN_DRAFT = "draft"
SCREEN_LIBRARY = "library"
SCREEN_MISSING = "missing"

_RECORD_FORMAT = "canopy-screen-record"

#: The category of a screen that is still a draft.
_DRAFTS_CATEGORY = "drafts"
#: The category of a screen of the library.
_LIBRARY_CATEGORY = "library"

#: The viewer's own query parameters: names with this prefix are never macros.
_VIEWER_PREFIX = "_canopy"
_VIEW_PARAM = f"{_VIEWER_PREFIX}View"
_RESTORE_PARAM = f"{_VIEWER_PREFIX}Restore"
_RECORD_PARAM = f"{_VIEWER_PREFIX}Record"
_SHOW_PARAM = f"{_VIEWER_PREFIX}Show"

#: The kinds of an array channel. A record holds an array's shape, not its values.
_ARRAY_KINDS = frozenset({"waveform", "image"})

_SOURCE = re.compile(r"([1-9][0-9]*)-(.+)", re.DOTALL)

#: A binding, ``<target>@<generation>``. A bare state name does not match.
_BINDING = re.compile(r"(.+)@[0-9]+", re.DOTALL)


def parse_source(source: str) -> tuple[int, str] | None:
    """The record's number and the entry id in *source*, or ``None`` when it names none.

    A source id is ``<n>-<entry id>``, split at the first hyphen.
    """
    match = _SOURCE.fullmatch(source)
    # A dot segment would leave the entries' path when it is put into a URL.
    if match is None or match[2] in {".", ".."}:
        return None
    return int(match[1]), match[2]


def is_screen_record(document: Mapping[str, Any]) -> bool:
    """Whether *document* states that it is a screen record, of a screen or of a tool."""
    return document.get("format") == _RECORD_FORMAT


def is_tool(record: Mapping[str, Any]) -> bool:
    """Whether *record* is of a tool's view. A record of a screen has no ``kind``."""
    return record.get("kind") == "tool"


def is_draft(record: Mapping[str, Any]) -> bool:
    """Whether the recorded screen is an operator's draft."""
    return bool(record["screen"]["category"] == _DRAFTS_CATEGORY)


def same_target(binding: str | None, served: str | None) -> bool:
    """Whether a recorded binding names the control target served now.

    Args:
        binding: The record's binding; its generation does not count.
        served: The target of the terminal's control context, or ``None``
            without one.
    """
    match = _BINDING.fullmatch(binding or "")
    return match is not None and match[1] == served


def record_targets(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The control targets the data in a tool record was taken on, each once.

    A curve measured in the view was taken on the record's own target, a
    recorded curve on the one it names. The targets are in the order of the
    curves. As in :func:`same_target` the generation does not count, and the
    first one stands for the others. A curve without a target gives one whose
    label and binding are ``None``: where it was taken is not known.
    """
    found: dict[tuple[Any, Any], dict[str, Any]] = {}
    for curve in record["curves"]:
        target = (record if curve["recorded"] is None else curve["recorded"])["target"]
        target = target or {"label": None, "binding": None}
        match = _BINDING.fullmatch(target["binding"] or "")
        # A bare state name is kept apart from the target of the same name.
        place = target["binding"] if match is None else (match[1],)
        found.setdefault((target["label"], place), target)
    return list(found.values())


def refused(source: str, reason: str, target: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The answer that *source* cannot be restored, with the record's target when known."""
    named = {} if target is None else {"target": target}
    return {"source": source, **named, "refused": reason}


def restore_reply(source: str, record: Mapping[str, Any], served: str | None) -> dict[str, Any]:
    """What the viewer is told of *record*: its values, or why it cannot be restored.

    Args:
        source: The source id the record was asked for with.
        record: A screen record that passed the record's schema.
        served: The target of the terminal's control context, or ``None``
            without one.
    """
    target, screen = record["target"], record["screen"]
    reason = _refusal(record, served)
    if reason is not None:
        return refused(source, reason, target)
    return {
        "source": source,
        "target": target,
        "screen": {"category": screen["category"], "id": screen["id"]},
        "macros": screen["macros"],
        "values": _setpoint_values(record["widgets"]),
        "truncated": record["truncated"] is not None,
    }


def _refusal(record: Mapping[str, Any], served: str | None) -> str | None:
    """Why the values of *record* cannot be restored on *served*, or ``None``."""
    if record["valueSource"] != "live":
        return REFUSED_NOT_LIVE
    if is_draft(record):
        return REFUSED_DRAFT_SCREEN
    if not _on_target(record, served):
        return REFUSED_OTHER_TARGET
    return None


def _on_target(record: Mapping[str, Any], served: str | None) -> bool:
    target = record["target"]
    return target is not None and same_target(target["binding"], served)


def status_reply(
    source: str,
    record: Mapping[str, Any],
    served: str | None,
    *,
    panel_url: str,
    screens: Iterable[Any] | None,
) -> dict[str, Any]:
    """What the logbook's reader is told of the screen in *record*.

    ``panel`` is whether the caller has the CANOPY panel. ``screen`` is one of
    the ``SCREEN_*`` states, or ``None`` when the library was not asked.
    ``changed`` is whether the library's revision is another one than the
    recorded, ``None`` when either is unknown. ``sameTarget`` is whether the
    record was taken on the control target served now. ``reopenUrl`` opens the
    screen as recorded and ``restoreUrl`` also offers its values; each is
    ``None`` when that cannot be done.

    Args:
        source: The source id the record was asked for with.
        record: A screen record that passed the record's schema.
        served: The target of the terminal's control context, or ``None``
            without one.
        panel_url: Where the caller's browser finds the CANOPY panel.
        screens: The entries of the viewer's screen manifest, or ``None`` for
            a caller without the panel.
    """
    recorded = record["screen"]
    state, changed = None, None
    if is_draft(record):
        state = SCREEN_DRAFT
    elif screens is not None:
        listed = _library_screen(recorded, screens)
        state = SCREEN_MISSING if listed is None else SCREEN_LIBRARY
        revs = (recorded["rev"], (listed or {}).get("rev"))
        if all(isinstance(rev, str) for rev in revs):
            changed = revs[0] != revs[1]
    reopen = restore = None
    if screens is not None and state == SCREEN_LIBRARY:
        reopen = _screen_url(panel_url, record)
        if _refusal(record, served) is None:
            restore = _screen_url(panel_url, record, restore=source)
    return {
        "source": source,
        "panel": screens is not None,
        "screen": state,
        "changed": changed,
        "sameTarget": _on_target(record, served),
        "reopenUrl": reopen,
        "restoreUrl": restore,
    }


def tool_restore_reply(
    source: str, record: Mapping[str, Any], served: str | None, config: Mapping[str, Any]
) -> dict[str, Any]:
    """What the viewer is told of a tool's *record*: the record, or why it cannot be opened.

    The record is handed over on any control target; ``targets`` and
    ``sameTarget`` say where its data was taken.

    Args:
        source: The source id the record was asked for with.
        record: A tool record that passed the record's schema.
        served: The target of the terminal's control context, or ``None``
            without one.
        config: The viewer's configuration.
    """
    targets = record_targets(record)
    reason = _tool_refusal(record, config)
    if reason is not None:
        return {"source": source, "targets": targets, "refused": reason}
    return {
        "source": source,
        "targets": targets,
        "sameTarget": _all_on_target(targets, served),
        "record": record,
    }


def tool_status_reply(
    source: str,
    record: Mapping[str, Any],
    served: str | None,
    *,
    panel_url: str,
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """What the logbook's reader is told of the tool view in *record*.

    ``panel`` is whether the caller has the CANOPY panel. ``sameTarget`` is
    whether all data in the record was taken on the control target served now.
    ``reopenUrl`` opens the tool with the recorded settings and live curves,
    ``showUrl`` with the recorded curves alone. Both are ``None`` without the
    panel, and when the viewer cannot open the record: ``reason`` then says why.

    Args:
        source: The source id the record was asked for with.
        record: A tool record that passed the record's schema.
        served: The target of the terminal's control context, or ``None``
            without one.
        panel_url: Where the caller's browser finds the CANOPY panel.
        config: The viewer's configuration, or ``None`` for a caller without
            the panel.
    """
    reason = None if config is None else _tool_refusal(record, config)
    opens = config is not None and reason is None
    tool = record["tool"]["id"]
    return {
        "source": source,
        "panel": config is not None,
        "kind": "tool",
        "sameTarget": _all_on_target(record_targets(record), served),
        "reason": reason,
        "reopenUrl": _tool_url(panel_url, tool, source, "live") if opens else None,
        "showUrl": _tool_url(panel_url, tool, source, "recorded") if opens else None,
    }


def _tool_refusal(record: Mapping[str, Any], config: Mapping[str, Any]) -> str | None:
    """Why the viewer with *config* cannot open a tool's *record*, or ``None``."""
    tool = record["tool"]
    entry = config.get(tool["id"])
    records = entry.get("records") if isinstance(entry, Mapping) else None
    versions = records.get("settingsVersions") if isinstance(records, Mapping) else None
    if not isinstance(versions, list) or not versions:
        return REFUSED_TOOL_MISSING
    return None if tool["settingsVersion"] in versions else REFUSED_SETTINGS_VERSION


def _all_on_target(targets: Iterable[Mapping[str, Any]], served: str | None) -> bool:
    return all(same_target(target["binding"], served) for target in targets)


def _tool_url(panel_url: str, tool: str, source: str, show: str) -> str:
    """The viewer's URL that opens *tool* from the record *source* names."""
    query = urlencode({_RECORD_PARAM: source, _SHOW_PARAM: show}, errors="replace", quote_via=quote)
    return f"{panel_url}/embed/@{quote(tool, safe='')}?{query}"


def _library_screen(
    recorded: Mapping[str, Any], screens: Iterable[Any]
) -> Mapping[str, Any] | None:
    """The manifest entry of a recorded library screen, or ``None`` without one."""
    if recorded["category"] != _LIBRARY_CATEGORY:
        return None
    for entry in screens:
        if (
            isinstance(entry, Mapping)
            and entry.get("category") == _LIBRARY_CATEGORY
            and entry.get("id") == recorded["id"]
        ):
            return entry
    return None


def _screen_url(panel_url: str, record: Mapping[str, Any], *, restore: str | None = None) -> str:
    """The viewer's URL of the recorded screen with its macros and view.

    With *restore*, a source id, the viewer also offers that record's values.
    """
    screen = record["screen"]
    # The viewer takes no macro of its own prefix, and one here would stand in
    # for the parameters below.
    query = {k: v for k, v in screen["macros"].items() if not k.startswith(_VIEWER_PREFIX)}
    query[_VIEW_PARAM] = json.dumps(record["view"], separators=(",", ":"))
    if restore is not None:
        query[_RESTORE_PARAM] = restore
    path = f"{quote(screen['category'], safe='')}/{quote(screen['id'], safe='/')}"
    return f"{panel_url}/embed/{path}?{urlencode(query, errors='replace', quote_via=quote)}"


def _setpoint_values(widgets: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The recorded value of every control system channel a widget sets, by name.

    An array channel is named with its ``kind`` alone, so that the viewer can say
    that it is not restored.
    """
    recorded: dict[str, list[Mapping[str, Any]]] = {}
    for widget in widgets:
        for channel in widget["channels"]:
            if channel["write"] == "setpoint" and not channel["local"]:
                recorded.setdefault(channel["name"], []).append(channel)
    return {
        name: value
        for name, entries in recorded.items()
        if (value := _channel_value(entries)) is not None
    }


def _channel_value(entries: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    """One channel's value over its setpoint entries, or ``None`` without a usable one.

    An array channel gives its ``kind`` and nothing else.
    ``bits`` is ``None`` when any entry sets the whole value. ``display`` is
    left out unless every entry shows the same text.
    """
    connected = [entry for entry in entries if entry["connected"] is True]
    if connected and all(entry["kind"] in _ARRAY_KINDS for entry in connected):
        return {"kind": connected[0]["kind"]}
    if not connected or not all(_usable(entry) for entry in connected):
        return None
    kind, raw = connected[0]["kind"], connected[0]["raw"]
    # Two widgets that recorded different values leave none to put back.
    if any((entry["kind"], entry["raw"]) != (kind, raw) for entry in connected):
        return None
    value: dict[str, Any] = {"kind": kind, "raw": raw}
    display = entries[0].get("display")
    if display is not None and all(entry.get("display") == display for entry in entries):
        value["display"] = display
    whole = any("bit" not in entry for entry in entries)
    value["bits"] = None if whole else sorted({entry["bit"] for entry in entries})
    return value


def _usable(entry: Mapping[str, Any]) -> bool:
    """Whether an entry holds a value of its kind that can be put back."""
    kind, raw = entry["kind"], entry.get("raw")
    if kind == "string":
        return isinstance(raw, str)
    if isinstance(raw, bool):
        return False
    if kind == "enum":
        return isinstance(raw, int)
    # A non-finite number is recorded as a string.
    return kind == "scalar" and isinstance(raw, int | float) and _is_finite(raw)


def _is_finite(number: int | float) -> bool:
    try:
        return math.isfinite(number)
    except OverflowError:
        return False
