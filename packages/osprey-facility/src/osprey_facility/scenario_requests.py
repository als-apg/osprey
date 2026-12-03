"""The requests a scenario narrates: what people asked for before it starts.

A facility scenario's ``requests`` block states requests and notices people
filed earlier, so a fresh deployment opens with some on the list. This module
owns that block's shape; :func:`parse_requests` turns the YAML list into frozen
:class:`ScenarioRequest` records and refuses a malformed block with a
:class:`ValueError` naming the offending path.

An item is ``{kind, title, text, sender, when, facts?, origin?, thread?,
outcome?}``. ``kind`` is one of :data:`REQUEST_KINDS`; ``sender`` and every
other person are named by login. ``facts`` maps a name to a scalar, ``origin``
names where the request was filed from. A ``thread`` item is ``{author, when,
text}``. ``outcome`` is ``{state, by, when?, reason?}``: ``state`` is one of
:data:`OUTCOME_STATES`, a ``declined`` outcome states its ``reason``, and a
``notice`` only ever has a ``withdrawn`` one. Every ``when`` is the logbook's
``{days_ago, time}``, resolved against the scenario anchor when seeded, and
none lies before the request's own.

Which logins exist and who may decide is the deployment's, not the facility's;
the framework checks that when it seeds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import time
from typing import Any

from osprey_connectors.relative_time import RelativeTimestamp

__all__ = [
    "OUTCOME_STATES",
    "REQUEST_KINDS",
    "RequestMessage",
    "RequestOutcome",
    "ScenarioRequest",
    "parse_requests",
]

#: The kinds a request may be; ``notice`` is posted, not decided.
REQUEST_KINDS = ("publish", "access", "machine_data", "environment", "problem", "agent", "notice")

#: The outcomes a scenario may give a request.
OUTCOME_STATES = ("accepted", "live", "declined", "withdrawn")

#: The one kind that is never accepted, made live or declined.
_NOTICE = "notice"

#: The outcomes a ``notice`` may have.
_NOTICE_STATES = ("withdrawn",)

_REQUEST_KEYS = ("kind", "title", "text", "sender", "when", "facts", "origin", "thread", "outcome")
_REQUEST_REQUIRED = ("kind", "title", "text", "sender", "when")
_MESSAGE_KEYS = ("author", "when", "text")
_OUTCOME_KEYS = ("state", "by", "when", "reason")
_WHEN_KEYS = ("days_ago", "time")


@dataclass(frozen=True)
class RequestMessage:
    """One message of a request's thread.

    Attributes:
        author: The login that wrote it.
        when: When it was written, relative to the scenario anchor.
        text: What it says.
    """

    author: str
    when: RelativeTimestamp
    text: str


@dataclass(frozen=True)
class RequestOutcome:
    """How a request ended, or where it stands.

    Attributes:
        state: One of :data:`OUTCOME_STATES`.
        by: The login that gave it.
        when: When it was given; ``None`` leaves the time to the seeder.
        reason: Why; always stated on ``declined``.
    """

    state: str
    by: str
    when: RelativeTimestamp | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ScenarioRequest:
    """One request or notice of a scenario's ``requests`` block.

    Attributes:
        kind: One of :data:`REQUEST_KINDS`.
        title: The request's title.
        text: What the sender wrote.
        sender: The login that filed it.
        when: When it was filed, relative to the scenario anchor.
        facts: What was sent with the request, name to scalar.
        origin: Where it was filed from; ``None`` when not stated.
        thread: The replies, in block order.
        outcome: Its outcome; ``None`` while it waits.
    """

    kind: str
    title: str
    text: str
    sender: str
    when: RelativeTimestamp
    facts: Mapping[str, Any] = field(default_factory=dict)
    origin: str | None = None
    thread: tuple[RequestMessage, ...] = ()
    outcome: RequestOutcome | None = None


def parse_requests(raw: Any, prefix: str = "requests") -> tuple[ScenarioRequest, ...]:
    """Parse a scenario's ``requests`` block into request records.

    Args:
        raw: The decoded YAML list (``None`` reads as no requests).
        prefix: Location prefix every error message starts with, so a caller
            can name the scenario the block came from.

    Returns:
        The requests, in block order.

    Raises:
        ValueError: The block is malformed; the message names the path of the
            offending value (``requests[0].outcome.reason: ...``).
    """
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{prefix}: must be a list of requests, got {raw!r}")
    return tuple(_parse_request(f"{prefix}[{index}]", item) for index, item in enumerate(raw))


def _parse_request(where: str, raw: Any) -> ScenarioRequest:
    _closed(where, raw, _REQUEST_KEYS, required=_REQUEST_REQUIRED)
    kind = raw["kind"]
    if kind not in REQUEST_KINDS:
        raise ValueError(f"{where}.kind: must be one of {list(REQUEST_KINDS)}, got {kind!r}")
    when = _when(f"{where}.when", raw["when"])
    thread_raw = raw.get("thread", [])
    if not isinstance(thread_raw, list):
        raise ValueError(f"{where}.thread: must be a list of messages, got {thread_raw!r}")
    thread = tuple(
        _parse_message(f"{where}.thread[{i}]", item, when) for i, item in enumerate(thread_raw)
    )
    outcome = None
    if raw.get("outcome") is not None:
        outcome = _parse_outcome(f"{where}.outcome", raw["outcome"], when)
        if kind == _NOTICE and outcome.state not in _NOTICE_STATES:
            raise ValueError(
                f"{where}.outcome.state: a notice is never {outcome.state}; "
                f"its only outcome is {list(_NOTICE_STATES)}"
            )
    origin = raw.get("origin")
    return ScenarioRequest(
        kind=kind,
        title=_text(f"{where}.title", raw["title"]),
        text=_text(f"{where}.text", raw["text"]),
        sender=_text(f"{where}.sender", raw["sender"]),
        when=when,
        facts=_facts(f"{where}.facts", raw.get("facts", {})),
        origin=None if origin is None else _text(f"{where}.origin", origin),
        thread=thread,
        outcome=outcome,
    )


def _parse_message(where: str, raw: Any, filed: RelativeTimestamp) -> RequestMessage:
    _closed(where, raw, _MESSAGE_KEYS, required=_MESSAGE_KEYS)
    return RequestMessage(
        author=_text(f"{where}.author", raw["author"]),
        when=_not_before(f"{where}.when", _when(f"{where}.when", raw["when"]), filed),
        text=_text(f"{where}.text", raw["text"]),
    )


def _parse_outcome(where: str, raw: Any, filed: RelativeTimestamp) -> RequestOutcome:
    _closed(where, raw, _OUTCOME_KEYS, required=("state", "by"))
    state = raw["state"]
    if state not in OUTCOME_STATES:
        raise ValueError(f"{where}.state: must be one of {list(OUTCOME_STATES)}, got {state!r}")
    reason = raw.get("reason")
    if state == "declined" and reason is None:
        raise ValueError(f"{where}.reason: a declined request states why")
    when = None
    if raw.get("when") is not None:
        when = _not_before(f"{where}.when", _when(f"{where}.when", raw["when"]), filed)
    return RequestOutcome(
        state=state,
        by=_text(f"{where}.by", raw["by"]),
        when=when,
        reason=None if reason is None else _text(f"{where}.reason", reason),
    )


def _closed(where: str, raw: Any, keys: Sequence[str], *, required: Sequence[str]) -> None:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: must be a mapping, got {raw!r}")
    unknown = sorted(set(raw) - set(keys))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"{where}: missing keys {missing}")


def _text(where: str, raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{where}: must be a non-empty string, got {raw!r}")
    return raw


def _facts(where: str, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: must be a mapping of name to value, got {raw!r}")
    for name, value in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{where}: a name must be a non-empty string, got {name!r}")
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"{where}.{name}: must be a string, number or boolean, got {value!r}")
    return dict(raw)


def _when(where: str, raw: Any) -> RelativeTimestamp:
    """The logbook's ``{days_ago, time}`` grammar."""
    _closed(where, raw, _WHEN_KEYS, required=_WHEN_KEYS)
    days_ago = raw["days_ago"]
    if isinstance(days_ago, bool) or not isinstance(days_ago, int) or days_ago < 0:
        raise ValueError(f"{where}.days_ago: must be a non-negative integer, got {days_ago!r}")
    raw_time = raw["time"]
    try:
        parsed = time.fromisoformat(raw_time) if isinstance(raw_time, str) else None
    except ValueError:
        parsed = None
    if parsed is None:
        raise ValueError(f"{where}.time: must be an 'HH:MM:SS' time of day, got {raw_time!r}")
    if parsed.tzinfo is not None:
        raise ValueError(
            f"{where}.time: is local time and must not carry a timezone offset, got {raw_time!r}"
        )
    return RelativeTimestamp(days_ago=days_ago, time=parsed)


def _not_before(where: str, when: RelativeTimestamp, filed: RelativeTimestamp) -> RelativeTimestamp:
    # More days ago is earlier; on the same day the earlier time of day is earlier.
    if (-when.days_ago, when.time) < (-filed.days_ago, filed.time):
        raise ValueError(f"{where}: lies before the request was filed")
    return when
