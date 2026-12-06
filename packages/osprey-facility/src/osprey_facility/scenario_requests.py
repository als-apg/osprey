"""The requests a scenario narrates: what people asked for before it starts.

A facility scenario's ``requests`` block states requests and notices people
filed earlier, so a fresh deployment opens with some on the list. This module
owns that block's shape; :func:`parse_requests` turns the YAML list into frozen
:class:`ScenarioRequest` records and refuses a malformed block with a
:class:`ValueError` naming the offending path.

An item is ``{kind, title, text, sender, when, facts?, origin?, subject?,
thread?, outcome?}``. ``kind`` is one of :data:`REQUEST_KINDS`; ``sender`` and
every other person are named by login. ``subject`` is one of
:data:`REQUEST_SUBJECTS` and says what the request is about, as a filed one
does: ``write_access``, on an ``access`` request only, asks for write access on
the sender's own login. Such a request states no ``title``: the framework
titles it by the login, as it titles one filed live. ``facts`` maps a name to a scalar, ``origin``
names where the request was filed from. A ``thread`` item is ``{author, when,
text}``. ``outcome`` is ``{state, when?, reason?, note?}``: how the thread
closed, ``state`` one of :data:`OUTCOME_STATES`. A ``declined`` outcome states
its ``reason`` and a ``closed`` one its ``note``; the others may carry a
``note``. A ``notice`` only ever has a ``withdrawn`` one. A request without an
outcome is open. Every ``when`` is the logbook's ``{days_ago, time}``, resolved
against the scenario anchor when seeded, and none lies before the request's
own.

An outcome names no person: it is the deployment's account of how the thread
closed, and the framework writes it as the deployment's host. Which logins
exist and who receives requests is the deployment's, not the facility's; the
framework checks that when it seeds.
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
    "REQUEST_SUBJECTS",
    "RequestMessage",
    "RequestOutcome",
    "ScenarioRequest",
    "parse_requests",
]

#: The kinds a request may be; ``notice`` is posted, not decided.
REQUEST_KINDS = ("publish", "access", "machine_data", "environment", "problem", "agent", "notice")

#: What a request may be about, stated as ``subject``: write access on the
#: sender's own login, on an ``access`` request.
REQUEST_SUBJECTS = ("write_access",)

#: The kind each subject belongs to.
_SUBJECT_KIND = {"write_access": "access"}

#: How a scenario may say a request closed: declined with a reason, closed
#: with a note, withdrawn, added to the library in the host review, or lifted
#: by a start.
OUTCOME_STATES = ("declined", "closed", "withdrawn", "library_added", "lifted")

#: The one kind that is never answered, only withdrawn.
_NOTICE = "notice"

#: The outcomes a ``notice`` may have.
_NOTICE_STATES = ("withdrawn",)

_REQUEST_KEYS = (
    "kind",
    "title",
    "text",
    "sender",
    "when",
    "facts",
    "origin",
    "subject",
    "thread",
    "outcome",
)
_REQUEST_REQUIRED = ("kind", "text", "sender", "when")
_MESSAGE_KEYS = ("author", "when", "text")
_OUTCOME_KEYS = ("state", "when", "reason", "note")

#: The text each outcome must state: its ``reason`` or its ``note``.
_OUTCOME_TEXT = {"declined": "reason", "closed": "note"}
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
    """How a request closed.

    Attributes:
        state: One of :data:`OUTCOME_STATES`.
        when: When it closed; ``None`` leaves the time to the seeder.
        reason: Why it was declined; stated on ``declined`` only.
        note: What the close says; stated on ``closed``, optional on the others.
    """

    state: str
    when: RelativeTimestamp | None = None
    reason: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class ScenarioRequest:
    """One request or notice of a scenario's ``requests`` block.

    Attributes:
        kind: One of :data:`REQUEST_KINDS`.
        title: The request's title; ``None`` for a request with a ``subject``,
            which the framework titles.
        text: What the sender wrote.
        sender: The login that filed it.
        when: When it was filed, relative to the scenario anchor.
        facts: What was sent with the request, name to scalar.
        origin: Where it was filed from; ``None`` when not stated.
        subject: What it is about, one of :data:`REQUEST_SUBJECTS`; ``None``
            when not stated.
        thread: The replies, in block order.
        outcome: How it closed; ``None`` while it is open.
    """

    kind: str
    title: str | None
    text: str
    sender: str
    when: RelativeTimestamp
    facts: Mapping[str, Any] = field(default_factory=dict)
    origin: str | None = None
    subject: str | None = None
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
    subject = _subject(where, raw, kind)
    return ScenarioRequest(
        kind=kind,
        title=None if subject is not None else _text(f"{where}.title", raw["title"]),
        text=_text(f"{where}.text", raw["text"]),
        sender=_text(f"{where}.sender", raw["sender"]),
        when=when,
        facts=_facts(f"{where}.facts", raw.get("facts", {})),
        origin=None if origin is None else _text(f"{where}.origin", origin),
        subject=subject,
        thread=thread,
        outcome=outcome,
    )


def _subject(where: str, raw: Mapping[str, Any], kind: str) -> str | None:
    """The item's ``subject``; a request without one states its ``title``."""
    subject = raw.get("subject")
    if subject is None:
        if "title" not in raw:
            raise ValueError(f"{where}: missing keys ['title']")
        return None
    if subject not in REQUEST_SUBJECTS:
        raise ValueError(
            f"{where}.subject: must be one of {list(REQUEST_SUBJECTS)}, got {subject!r}"
        )
    if kind != _SUBJECT_KIND[subject]:
        raise ValueError(
            f"{where}.subject: {subject} is the subject of an {_SUBJECT_KIND[subject]} "
            f"request, not of {kind}"
        )
    if "title" in raw:
        raise ValueError(f"{where}.title: a {subject} request is titled by its login; state none")
    return subject


def _parse_message(where: str, raw: Any, filed: RelativeTimestamp) -> RequestMessage:
    _closed(where, raw, _MESSAGE_KEYS, required=_MESSAGE_KEYS)
    return RequestMessage(
        author=_text(f"{where}.author", raw["author"]),
        when=_not_before(f"{where}.when", _when(f"{where}.when", raw["when"]), filed),
        text=_text(f"{where}.text", raw["text"]),
    )


def _parse_outcome(where: str, raw: Any, filed: RelativeTimestamp) -> RequestOutcome:
    _closed(where, raw, _OUTCOME_KEYS, required=("state",))
    state = raw["state"]
    if state not in OUTCOME_STATES:
        raise ValueError(f"{where}.state: must be one of {list(OUTCOME_STATES)}, got {state!r}")
    needed = _OUTCOME_TEXT.get(state)
    if needed is not None and raw.get(needed) is None:
        raise ValueError(f"{where}.{needed}: a {state} request states its {needed}")
    if state != "declined" and raw.get("reason") is not None:
        raise ValueError(f"{where}.reason: only a declined request states a reason; use note")
    if state == "declined" and raw.get("note") is not None:
        raise ValueError(f"{where}.note: a declined request states a reason, not a note")
    reason, note = raw.get("reason"), raw.get("note")
    when = None
    if raw.get("when") is not None:
        when = _not_before(f"{where}.when", _when(f"{where}.when", raw["when"]), filed)
    return RequestOutcome(
        state=state,
        when=when,
        reason=None if reason is None else _text(f"{where}.reason", reason),
        note=None if note is None else _text(f"{where}.note", note),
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
