"""The send sequence: read the caller's list, answer a duplicate, file, read back.

The terminal's routes and the agent's filing tool both send a request through
:func:`submit`, so the two cannot disagree about what a send is.

**Standing comes from the record (D5).** Whether the caller is a person and
whether they are a receiver is what the record's ``requests_list`` answers for
the caller's login, never the terminal's tier or environment. A caller the
record says is no person files nothing (:class:`NotAPerson`).

**A retry finds what landed (D8).** A send carries the browser's client token.
When the caller's list already holds a request of theirs with that token, the
earlier send landed after all and that request is the answer; nothing is filed
twice. The list a send starts from is read with a drain, so a request still in
the caller's spool (the case a retry after a failed read-back is) is in it.

**Duplicates are found on the read side (D10).** A waiting request of the same
sender, kind and subject key is answered instead of a second filing
(:func:`osprey.requests.state.duplicate_of`).

**A send is confirmed by reading it back (D8).** After the write the request is
read until it shows, waiting each time for ingest to commit the caller's spool.
When it does not show within :data:`READ_BACK_ATTEMPTS` reads,
:class:`NotConfirmed` is raised and the caller reports a failure, not a send.
:func:`read_back` is the same loop for the answers to a request (reply,
decision, live, withdrawal), with the condition the answer must meet.

**A record that cannot be asked** raises :class:`RecordUnavailable`; a route
answers 503 for it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from osprey.agent_record.client import ClientAnswer
from osprey.agent_record.contract import Drain
from osprey.requests import filing
from osprey.requests.errors import REASON_NOT_RECEIVER, RequestRefused
from osprey.requests.state import KIND_NOTICE, Message, Request, duplicate_of

__all__ = [
    "READ_BACK_ATTEMPTS",
    "READ_BACK_PAUSE_S",
    "Listing",
    "NotAPerson",
    "NotConfirmed",
    "RecordUnavailable",
    "Sent",
    "read_back",
    "read_listing",
    "read_request",
    "request_from_json",
    "submit",
]

#: How many times a write is read back before the send is reported as failed.
READ_BACK_ATTEMPTS = 5
#: Seconds between two read-backs. Each read already waits for ingest to commit
#: the caller's spool (a drain), so this only spaces out the retries.
READ_BACK_PAUSE_S = 0.5


class RequestReader(Protocol):
    """The two record reads the send sequence needs (a :class:`RecordClient`)."""

    def requests_list(self, *, wait: Any = None) -> ClientAnswer: ...

    def request_get(self, request_id: str, *, wait: Any = None) -> ClientAnswer: ...


class RecordUnavailable(Exception):
    """The record could not be asked; ``str()`` names why."""


class NotAPerson(Exception):
    """The record says no person is behind the caller's login."""


class NotConfirmed(Exception):
    """The write did not show in the record within the read-back bound.

    ``request_id`` is the id the write would have, so a caller can name it.
    """

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        super().__init__(f"request {request_id} did not show in the record")


@dataclass(frozen=True)
class Listing:
    """The caller's ``requests_list`` answer.

    ``data`` is the answer as the record gave it (what ``GET`` returns);
    ``requests`` the same requests folded back into :class:`Request`.
    """

    data: Mapping[str, Any] = field(hash=False)
    requests: tuple[Request, ...]
    caller_is_person: bool
    caller_is_receiver: bool

    def find(self, request_id: str) -> Request | None:
        """The listed request with *request_id*, or ``None``."""
        return next((r for r in self.requests if r.id == request_id), None)


@dataclass(frozen=True)
class Sent:
    """What a send answers: the request as the record holds it (JSON) and
    whether it is an earlier waiting request this send duplicates."""

    request: Mapping[str, Any] = field(hash=False)
    duplicate: bool = False


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _opt(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def request_from_json(data: Mapping[str, Any]) -> Request:
    """The :class:`Request` a record request read answered as JSON.

    Raises:
        ValueError: *data* is not a request (no id, kind or filing time).
    """
    request_id, kind = _opt(data.get("id")), _opt(data.get("kind"))
    filed_at = _time(data.get("filed_at"))
    if request_id is None or kind is None or filed_at is None:
        raise ValueError("not a request: it needs an id, a kind and a filing time")
    facts = data.get("facts")
    mirror = data.get("mirror")
    thread = tuple(
        Message(
            author=str(m.get("author") or ""),
            at=_time(m.get("at")) or filed_at,
            text=str(m.get("text") or ""),
            via=_opt(m.get("via")),
        )
        for m in data.get("thread") or ()
        if isinstance(m, Mapping)
    )
    return Request(
        id=request_id,
        kind=kind,
        title=str(data.get("title") or ""),
        text=str(data.get("text") or ""),
        sender=str(data.get("sender") or ""),
        filed_at=filed_at,
        origin=str(data.get("origin") or ""),
        facts=MappingProxyType(dict(facts)) if isinstance(facts, Mapping) else MappingProxyType({}),
        subject_key=_opt(data.get("subject_key")),
        client_token=_opt(data.get("client_token")),
        state=str(data.get("state") or ""),
        decided_by=_opt(data.get("decided_by")),
        decided_at=_time(data.get("decided_at")),
        reason=_opt(data.get("reason")),
        closed_at=_time(data.get("closed_at")),
        thread=thread,
        mirror=MappingProxyType(dict(mirror)) if isinstance(mirror, Mapping) else None,
        seeded=data.get("seeded") is True,
    )


def _answered(answer: ClientAnswer) -> Any:
    if not answer.available:
        raise RecordUnavailable(answer.unavailable or "the record did not answer")
    return answer.data


def read_listing(client: RequestReader, *, wait: Any = None) -> Listing:
    """The caller's list and standing.

    Raises:
        RecordUnavailable: the record could not be asked or answered no list.
    """
    data = _answered(client.requests_list(wait=wait))
    if not isinstance(data, Mapping):
        raise RecordUnavailable("the record answered no request list")
    requests: list[Request] = []
    for item in data.get("requests") or ():
        if isinstance(item, Mapping):
            try:
                requests.append(request_from_json(item))
            except ValueError:
                continue
    return Listing(
        data=data,
        requests=tuple(requests),
        caller_is_person=data.get("caller_is_person") is True,
        caller_is_receiver=data.get("caller_is_receiver") is True,
    )


def read_request(
    client: RequestReader, request_id: str, *, wait: Any = None
) -> Mapping[str, Any] | None:
    """One request as the caller may read it (JSON), ``None`` when they may not.

    Raises:
        RecordUnavailable: the record could not be asked.
    """
    data = _answered(client.request_get(request_id, wait=wait))
    return data if isinstance(data, Mapping) else None


def read_back(
    client: RequestReader,
    request_id: str,
    until: Callable[[Mapping[str, Any]], bool],
    *,
    attempts: int | None = None,
    pause_s: float | None = None,
) -> Mapping[str, Any]:
    """Read *request_id* until *until* holds for it; the request as it then reads.

    Each read waits for ingest to commit what the caller's spool holds. A read
    the record could not answer counts as one that did not show yet.

    Raises:
        NotConfirmed: *until* did not hold within the bound.
    """
    attempts = READ_BACK_ATTEMPTS if attempts is None else attempts
    pause_s = READ_BACK_PAUSE_S if pause_s is None else pause_s
    for attempt in range(attempts):
        if attempt:
            time.sleep(pause_s)
        try:
            data = read_request(client, request_id, wait=Drain())
        except RecordUnavailable:
            continue
        if data is not None and until(data):
            return data
    raise NotConfirmed(request_id)


# ---------------------------------------------------------------------------
# Sending
# ---------------------------------------------------------------------------


def _json_of(listing: Listing, request: Request) -> Mapping[str, Any]:
    for item in listing.data.get("requests") or ():
        if isinstance(item, Mapping) and item.get("id") == request.id:
            return item
    raise ValueError(f"request {request.id} is not in the list")  # pragma: no cover


def submit(
    client: RequestReader,
    *,
    spool_dir: Path,
    kind: str,
    title: str,
    text: str,
    origin: str,
    facts: Mapping[str, Any],
    subject_key: str | None = None,
    client_token: str | None = None,
    listing: Listing | None = None,
) -> Sent:
    """Send one request for the login whose spool is *spool_dir*.

    Args:
        client: The record client of the caller's login.
        spool_dir: The caller's spool; its name is the sender.
        listing: The caller's list when the caller has just read it with
            ``wait=Drain()``; read here, drained, otherwise. An undrained list
            can miss a request still in the spool and file it twice.

    Raises:
        RecordUnavailable: the record could not be asked.
        NotAPerson: the record says no person is behind the login.
        RequestRefused: a rule refused the filing (an unknown kind; a Notice
            from a caller who is no receiver).
        RequestNotWritten: the spool did not store the entry.
        NotConfirmed: the request did not show within the read-back bound.
    """
    if listing is None:
        listing = read_listing(client, wait=Drain())
    if not listing.caller_is_person:
        raise NotAPerson()
    sender = Path(spool_dir).name
    if client_token:
        landed = [
            r for r in listing.requests if r.sender == sender and r.client_token == client_token
        ]
        if landed:
            return Sent(_json_of(listing, landed[0]))
    earlier = duplicate_of(listing.requests, sender, kind, subject_key)
    if earlier is not None:
        return Sent(_json_of(listing, earlier), duplicate=True)
    if kind == KIND_NOTICE and not listing.caller_is_receiver:
        raise RequestRefused(REASON_NOT_RECEIVER, "a Notice is posted by a receiver")
    request_id = filing.file(
        kind,
        title,
        text,
        origin=origin,
        facts=facts,
        subject_key=subject_key,
        client_token=client_token,
        target=filing.Target(spool_dir=Path(spool_dir)),
    )
    return Sent(read_back(client, request_id, lambda _data: True))
