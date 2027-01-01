"""Screen records among a logbook entry's attachments.

A screen record is a JSON document that says what one CANOPY screen, or one view of a
plotting tool, showed at one moment. ``screen-record.schema.json`` beside this module
defines it, a copy taken from CANOPY at the pinned commit; never edit it here.

An attachment is recognised by its content, not its name. Anything that is not a valid
record is an ordinary attachment, so the ``parse_*`` functions answer ``None`` and never
raise. An entry stores its records in one list file, ``screen-records.json``.

A record is kept as the text the viewer wrote. Parsing and re-encoding it in Python would
change its numbers (``5e-7`` becomes ``5e-07``) and with them its size.

Checking a record near the size limit takes about a second: call the ``parse_*``
functions from a thread in async code.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any, NoReturn

# jsonschema ships no type information and the environment has no stub distribution for it.
from jsonschema import Draft202012Validator  # type: ignore[import-untyped]

__all__ = [
    "LIST_FILENAME",
    "MAX_DIGEST_CHANNELS",
    "MAX_LIST_BYTES",
    "MAX_RECORDS",
    "MAX_RECORD_BYTES",
    "ScreenRecord",
    "digest",
    "parse_record",
    "parse_record_list",
    "records_in",
    "write_record_list",
]

#: The name of the list file in an entry's attachments.
LIST_FILENAME = "screen-records.json"

#: The largest record, in bytes of its compact UTF-8 JSON.
MAX_RECORD_BYTES = 1024 * 1024

#: The largest list file, measured the same way.
MAX_LIST_BYTES = 8 * 1024 * 1024

#: The most records one entry holds.
MAX_RECORDS = 8

#: The most channel names one digest lists.
MAX_DIGEST_CHANNELS = 2000

_RECORD_FORMAT = "canopy-screen-record"
_LIST_FORMAT = "canopy-screen-records"
_LIST_VERSION = 1

#: One JSON string, or a run of whitespace between tokens.
_STRING_OR_SPACE = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|[ \t\r\n]+')
_SURROGATE = re.compile("[\ud800-\udfff]")


@dataclass(frozen=True)
class ScreenRecord:
    """One valid screen record.

    Attributes:
        text: The record's compact JSON, as the viewer wrote it. Store and serve this.
        data: The parsed record.
    """

    text: str
    data: dict[str, Any]


def parse_record(data: bytes) -> ScreenRecord | None:
    """The screen record in an attachment's bytes, or ``None`` when it is not one."""
    try:
        text, document = _load(data)
        return _checked(text, document)
    except (ValueError, RecursionError):
        return None


def parse_record_list(data: bytes) -> list[ScreenRecord] | None:
    """The records of a list file in order, or ``None`` when *data* is not one.

    One invalid record rejects the file. More than :data:`MAX_RECORDS` records are
    returned as they are, so that the caller can refuse them with a reason.
    """
    try:
        text, document = _load(data)
        if (
            not isinstance(document, dict)
            or document.keys() != {"format", "version", "records"}
            or document["format"] != _LIST_FORMAT
            or type(document["version"]) is not int
            or document["version"] != _LIST_VERSION
            or not isinstance(document["records"], list)
            or not document["records"]
            or _size(text) > MAX_LIST_BYTES
        ):
            return None
        records = []
        for record_text, value in _list_items(text):
            record = _checked(record_text, value)
            if record is None:
                return None
            records.append(record)
        return records
    except (ValueError, RecursionError):
        return None


def records_in(data: bytes) -> list[ScreenRecord]:
    """The screen records an attachment brings: a single one, those of a list file, or none."""
    record = parse_record(data)
    return [record] if record is not None else parse_record_list(data) or []


def write_record_list(records: Sequence[ScreenRecord]) -> bytes:
    """The list file that holds *records*, each with its text unchanged.

    Raises:
        ValueError: There is no record, there are more than :data:`MAX_RECORDS`, or the
            file would be larger than :data:`MAX_LIST_BYTES`.
    """
    if not 1 <= len(records) <= MAX_RECORDS:
        raise ValueError(
            f"an entry holds 1 to {MAX_RECORDS} screen and tool records, not {len(records)}"
        )
    joined = ",".join(record.text for record in records)
    data = (
        f'{{"format":"{_LIST_FORMAT}","version":{_LIST_VERSION},"records":[{joined}]}}'
    ).encode()
    if len(data) > MAX_LIST_BYTES:
        raise ValueError(
            f"the screen and tool records take {len(data)} bytes together, "
            f"the limit is {MAX_LIST_BYTES}"
        )
    return data


def digest(record: ScreenRecord, *, n: int, attachment: str) -> dict[str, Any]:
    """What an entry's metadata says about one of its records.

    Args:
        record: The record.
        n: Its number in the entry, from 1.
        attachment: The id of the list file that holds it.

    Returns:
        The digest, which holds ``screen`` for a screen and ``kind``, ``tool``, ``mode``,
        ``summary``, ``stripCharts`` and ``curves`` for a tool. ``channels`` are the
        distinct names in order of first appearance, in whatever role a tool uses them and
        without a screen's local channels; ``channelsTruncated`` says that names past
        :data:`MAX_DIGEST_CHANNELS` were left out.
    """
    data = record.data
    shown: dict[str, Any]
    if data.get("kind") == "tool":
        channels = data["channels"]
        shown = {
            "kind": "tool",
            "tool": {key: data["tool"][key] for key in ("id", "title", "settingsVersion")},
            "mode": data["mode"],
            "summary": data["summary"],
            "stripCharts": data["stripCharts"],
            "curves": _curve_digests(data),
        }
    else:
        channels = [
            channel
            for widget in data["widgets"]
            for channel in widget["channels"]
            if not channel["local"]
        ]
        shown = {"screen": {key: data["screen"][key] for key in ("category", "id", "rev", "title")}}
    names = list(dict.fromkeys(channel["name"] for channel in channels))
    return {
        "n": n,
        "version": data["version"],
        "attachment": attachment,
        **shown,
        "target": data["target"],
        "origin": data["origin"],
        "valueSource": data["valueSource"],
        "capturedAt": data["capturedAt"],
        "truncated": data["truncated"] is not None,
        "channelsTruncated": len(names) > MAX_DIGEST_CHANNELS,
        "channels": names[:MAX_DIGEST_CHANNELS],
    }


def _curve_digests(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The curves of a tool record in order; a trail only counts in its parent's ``trails``.

    ``connected`` is ``None`` for a formula, and for a channel the record lists with more
    than one state. ``xChannel`` is the name of the channel a curve was taken against, or
    ``None``.
    """
    states: dict[str, set[bool | None]] = {}
    for channel in data["channels"]:
        states.setdefault(channel["name"], set()).add(channel["connected"])
    trails = Counter(curve["parent"] for curve in data["curves"] if curve["role"] == "trail")

    def connected(name: str | None) -> bool | None:
        found = states.get(name, set()) if name is not None else set()
        return next(iter(found)) if len(found) == 1 else None

    def x_channel(stated: dict[str, Any] | None) -> str | None:
        return None if stated is None else stated["name"]

    def reference(curve: dict[str, Any]) -> dict[str, Any] | None:
        stated = curve["reference"]
        keys = ("kind", "channel", "seconds", "time", "recorded")
        return None if stated is None else {key: stated[key] for key in keys}

    return [
        {
            "label": curve["label"],
            "channel": curve["channel"],
            "xChannel": x_channel(curve["xChannel"]),
            "role": curve["role"],
            "connected": connected(curve["channel"]),
            "time": curve["time"],
            "counts": curve["counts"],
            "reference": reference(curve),
            "recorded": curve["recorded"],
            "trails": trails[curve["id"]],
        }
        for curve in data["curves"]
        if curve["role"] != "trail"
    ]


@cache
def _validator() -> Any:
    schema = files("osprey.services.ariel_search").joinpath("screen-record.schema.json")
    return Draft202012Validator(json.loads(schema.read_text(encoding="utf-8")))


def _checked(text: str, document: Any) -> ScreenRecord | None:
    """The record, when *document* is one; *text* is its compact form."""
    if not isinstance(document, dict) or document.get("format") != _RECORD_FORMAT:
        return None
    # The size first: the schema check is the slow part.
    if _size(text) > MAX_RECORD_BYTES or not _validator().is_valid(document):
        return None
    return ScreenRecord(text=text, data=document)


def _refuse_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not JSON")


#: Python also reads a bare NaN or Infinity, which no other JSON reader accepts.
_DECODER = json.JSONDecoder(parse_constant=_refuse_constant)


def _load(data: bytes) -> tuple[str, Any]:
    """The compact text and the value of a JSON document; ``ValueError`` when it is none."""
    text = data.decode("utf-8")
    # Parsed before it is compacted: without its spaces, broken JSON could become valid.
    document = _DECODER.decode(text)
    return _STRING_OR_SPACE.sub(_compact_token, text), document


def _compact_token(match: re.Match[str]) -> str:
    token = match.group()
    if token[0] != '"':
        return ""
    if "\\u" not in token:
        return token
    # Unescape as the viewer's JSON.stringify writes it, which keeps a lone surrogate escaped.
    plain = json.dumps(json.loads(token), ensure_ascii=False)
    return _SURROGATE.sub(lambda lone: f"\\u{ord(lone.group()):04x}", plain)


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _list_items(text: str) -> list[tuple[str, Any]]:
    """The text and value of each record in a list file's compact text."""
    items: list[tuple[str, Any]] = []
    position = 0
    while text[position] != "}":
        key, position = _DECODER.raw_decode(text, position + 1)
        position += 1  # the colon
        if key != "records":
            _, position = _DECODER.raw_decode(text, position)
            continue
        items = []
        while text[position] != "]":
            start = position + 1
            value, position = _DECODER.raw_decode(text, start)
            items.append((text[start:position], value))
        position += 1
    return items
