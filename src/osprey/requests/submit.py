"""The send sequence: read the caller's list, answer a duplicate, file, read back.

The terminal's routes and the agent's filing tool both send a request through
:func:`submit`, so the two cannot disagree about what a send is.

**Standing comes from the record .** Whether the caller is a person and
whether they are a receiver is what the record's ``requests_list`` answers for
the caller's login, never the terminal's tier or environment. A caller the
record says is no person files nothing (:class:`NotAPerson`).

**A retry finds what landed.** A send carries the browser's client token.
When the caller's list already holds a request of theirs with that token, the
earlier send landed after all and that request is the answer; nothing is filed
twice. The list a send starts from is read with a drain, so a request still in
the caller's spool (the case a retry after a failed read-back is) is in it.

**Duplicates are found on the read side.** An open request of the same
sender, kind and subject key is answered instead of a second filing
(:func:`osprey.requests.state.duplicate_of`).

**A send is confirmed by reading it back.** After the write the request is
read until it shows, waiting each time for ingest to commit the caller's spool.
When it does not show within :data:`READ_BACK_ATTEMPTS` reads,
:class:`NotConfirmed` is raised and the caller reports a failure, not a send.
:func:`read_back` is the same loop for the answers to a request (a reply, a
close, an issue), with the condition the answer must meet.

**An attached session.** :func:`submit` passes the transcript id the sender
attached to the filing. The record never answers that id: a read says only
``session_attached``, and :func:`request_from_json` carries it as
:data:`SESSION_WITHHELD`.

**A limit refusal at filing (D8).** A Machine data request filed from the form
or by the agent names a channel and a value but no refused write. The caller
classifies it with :func:`classify_limit` against the built limits it loaded,
so only a value those limits refuse in a way a change to them can lift makes
the request checkable at a start.

**Write access (D12).** An Access request with the subject key
:data:`~osprey.requests.state.SUBJECT_WRITE_ACCESS` asks for write access on the
sender's own login, and that subject alone is what a start checks. It is filed
with no facts whoever files it, so a request from a refused call, from the form
and from the agent are one and the same request. A login whose roster tier
already writes (:func:`roster_writes`) cannot file it: a start would close it at
once. On the host the roster map says so; a web terminal serves one login and
reads its own render's tier. A login whose tier a sign-in decides files it.

**The title of write access** is the server's: :func:`write_access_title`
names the sender's login, whatever title the caller sent.

**A record that cannot be asked** raises :class:`RecordUnavailable`; a route
answers 503 for it.
"""

from __future__ import annotations

import math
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
from osprey.requests.errors import REASON_ALREADY_WRITES, REASON_NOT_RECEIVER, RequestRefused
from osprey.requests.state import (
    KIND_ACCESS,
    KIND_NOTICE,
    SUBJECT_WRITE_ACCESS,
    Message,
    Request,
    duplicate_of,
)
from osprey_connectors.control_system import ChannelLimitsConfig

__all__ = [
    "READ_BACK_ATTEMPTS",
    "READ_BACK_PAUSE_S",
    "Listing",
    "NotAPerson",
    "NotConfirmed",
    "RecordUnavailable",
    "SESSION_WITHHELD",
    "Sent",
    "classify_limit",
    "read_back",
    "read_listing",
    "read_request",
    "request_from_json",
    "roster_writes",
    "submit",
    "write_access_title",
]

#: How many times a write is read back before the send is reported as failed.
READ_BACK_ATTEMPTS = 5
#: The :attr:`~osprey.requests.state.Request.session_id` of a request read from
#: the record with a session attached: the record never answers the id itself.
SESSION_WITHHELD = "withheld"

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
    whether it is an earlier open request this send duplicates."""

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


def _mapping(value: Any) -> Mapping[str, Any] | None:
    return MappingProxyType(dict(value)) if isinstance(value, Mapping) else None


def _issue(value: Any) -> Mapping[str, Any] | None:
    """The wire ``issue`` as the fold holds it: labels a tuple, ``at`` a time."""
    if not isinstance(value, Mapping):
        return None
    labels = value.get("labels")
    return MappingProxyType(
        {
            "key": str(value.get("key") or ""),
            "title": str(value.get("title") or ""),
            "body": str(value.get("body") or ""),
            "labels": tuple(x for x in labels if isinstance(x, str))
            if isinstance(labels, (list, tuple))
            else (),
            "by": str(value.get("by") or ""),
            "at": _time(value.get("at")),
        }
    )


def request_from_json(data: Mapping[str, Any]) -> Request:
    """The :class:`Request` a record request read answered as JSON.

    Every field of the wire contract comes back: the folded request turns into
    the same JSON again. ``checkable`` and ``unread`` are derived, and an
    attached session reads as :data:`SESSION_WITHHELD`.

    Raises:
        ValueError: *data* is not a request (no id, kind or filing time).
    """
    request_id, kind = _opt(data.get("id")), _opt(data.get("kind"))
    filed_at = _time(data.get("filed_at"))
    if request_id is None or kind is None or filed_at is None:
        raise ValueError("not a request: it needs an id, a kind and a filing time")
    facts = data.get("facts")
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
        cause=_opt(data.get("cause")),
        closed_by=_opt(data.get("closed_by")),
        closed_at=_time(data.get("closed_at")),
        close_text=_opt(data.get("close_text")),
        thread=thread,
        seeded=data.get("seeded") is True,
        change=_mapping(data.get("change")),
        session_id=SESSION_WITHHELD if data.get("session_attached") is True else None,
        stale=_opt(data.get("stale")),
        issue=_issue(data.get("issue")),
        posted=_mapping(data.get("posted")),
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

#: The roster tier words under which a login writes. A start closes a write
#: access request ``lifted`` on them (:mod:`osprey.requests.answered`), and a
#: login at one of them cannot file one.
WRITING_TIERS = frozenset({"asked", "allowed"})


def write_access_title(login: str) -> str:
    """The title of a write access request: the one thing it asks, by login."""
    return f"Write access for login {login}"


def roster_writes(config: Any, login: str) -> bool:
    """Whether *login*'s tier writes, read from the rendered *config*.

    Where the ``control_system`` section carries the roster map
    ``control_system.login_tiers`` (the host's service renders; the map a start
    checks), the login's entry there decides
    (:func:`~osprey_connectors.posture_store.owner_tier_term`). A web terminal's
    render carries no map: it serves one login, and its own write tier decides,
    the one the control-target chip shows
    (:func:`~osprey.interfaces.web_terminal.config_view.login_tier`). A login
    whose tier a sign-in decides never writes here, in either case: a start
    cannot check it. A render that cannot be read does not write. Never raises.
    """
    try:
        from osprey.interfaces.web_terminal.config_view import UNREADABLE, login_tier
        from osprey_connectors.posture_store import owner_tier_term

        if config is UNREADABLE or not isinstance(config, Mapping):
            return False
        section = config.get("control_system")
        if isinstance(section, Mapping) and "login_tiers" in section:
            return owner_tier_term(dict(section), login) in WRITING_TIERS
        if _sign_in_decides(config, login):
            return False
        return login_tier(section, login) in WRITING_TIERS
    except Exception:  # a tier that cannot be read does not write
        return False


def _sign_in_decides(config: Mapping[str, Any], login: str) -> bool:
    from osprey.deployment.web_terminals.roster import (
        as_dict,
        authored_people,
        sign_in_decides_tier,
    )

    web_terminals = as_dict(as_dict(config.get("modules")).get("web_terminals"))
    for raw in authored_people(web_terminals):
        name = (
            raw if isinstance(raw, str) else raw.get("name") if isinstance(raw, Mapping) else None
        )
        if name == login:
            return sign_in_decides_tier(raw, web_terminals)
    return False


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
    session_id: str | None = None,
    listing: Listing | None = None,
    config: Any = None,
) -> Sent:
    """Send one request for the login whose spool is *spool_dir*.

    Args:
        client: The record client of the caller's login.
        spool_dir: The caller's spool; its name is the sender.
        session_id: The transcript the sender attached, or ``None``.
        config: The rendered config this process reads; a write access
            request is refused when the sender's tier in it writes
            (:func:`roster_writes`), and its title is always
            :func:`write_access_title`.
        listing: The caller's list when the caller has just read it with
            ``wait=Drain()``; read here, drained, otherwise. An undrained list
            can miss a request still in the spool and file it twice.

    Raises:
        RecordUnavailable: the record could not be asked.
        NotAPerson: the record says no person is behind the login.
        RequestRefused: a rule refused the filing (an unknown kind; a Notice
            from a caller who is no receiver; write access for a login that
            already writes).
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
    if kind == KIND_ACCESS and subject_key == SUBJECT_WRITE_ACCESS:
        if roster_writes(config, sender):
            raise RequestRefused(REASON_ALREADY_WRITES, "This login already writes.")
        facts = {}
        title = write_access_title(sender)
    request_id = filing.file(
        kind,
        title,
        text,
        origin=origin,
        facts=facts,
        subject_key=subject_key,
        client_token=client_token,
        session_id=session_id,
        target=filing.Target(spool_dir=Path(spool_dir)),
    )
    return Sent(read_back(client, request_id, lambda _data: True))


# ---------------------------------------------------------------------------
# A limit refusal at filing
# ---------------------------------------------------------------------------


def classify_limit(
    limits: Mapping[str, ChannelLimitsConfig] | None, channel: str | None, value: Any
) -> str | None:
    """The liftable ``violation_type`` the built *limits* give writing *value* to *channel* (D8).

    The checks a change to the limits can lift, in the write limits' own
    order: ``UNLISTED_CHANNEL`` (no entry), ``READ_ONLY_CHANNEL``,
    ``MIN_EXCEEDED``, ``MAX_EXCEEDED``. ``None`` (not liftable) when there are
    no limits, no channel or no finite numeric value, or when the limits admit
    the value. The step check needs a live readback and is never run here, so
    a value only a step size would refuse is ``None`` too.

    Args:
        limits: The built limits by channel address, as
            :class:`~osprey_connectors.control_system.LimitsValidator` loads
            them; ``None`` when the deployment has no limits file.
    """
    if limits is None or not isinstance(channel, str) or not channel.strip():
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    entry = limits.get(channel)
    if entry is None:
        return "UNLISTED_CHANNEL"
    if not entry.writable:
        return "READ_ONLY_CHANNEL"
    if entry.min_value is not None and value < entry.min_value:
        return "MIN_EXCEEDED"
    if entry.max_value is not None and value > entry.max_value:
        return "MAX_EXCEEDED"
    return None
