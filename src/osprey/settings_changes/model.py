"""The records of a settings change request, and how their states join.

A person's request is one :class:`Request` of typed :class:`Line` records, each
a change to one target (a config key or a handle of
:mod:`osprey.settings_changes.handles`). The requester's record holds
requester-side states only (:class:`RequesterState`); an admin's verdict on a
line is a separate :class:`Decision`, written by another writer, holding
decision-side states only (:class:`DecisionState`). A line's state as everyone
reads it is :func:`effective_state`, derived from both and never stored twice.

A line's ``id`` is its target: edits to one target merge into one line, so a
line is unique within its request and is keyed ``(request_id, id)``
everywhere.

A decision is tied to the exact line it decided by :func:`line_hash`, the hash
of the canonical JSON of the line's requester-side content — its id, target,
old and new values, reason, who drafted it, the fact it was sent against and
the verdict it was sent with; never its state or marks, and never the rest of
the request. A decision whose hash no longer matches its line, or whose line is
withdrawn or not sent, is void: the line reads as the requester's state.

Records are frozen; JSON values inside them (old and new values, facts,
verdicts) are frozen too — mappings read-only, lists as tuples — and turn back
into plain JSON through the ``dump_*`` functions, which stamp
:data:`SCHEMA`. The ``load_*`` functions refuse any other schema or shape with
:class:`ChangeModelError`. Nothing here reads or writes a file.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final
from urllib.parse import urlsplit

from osprey.settings_changes.handles import FileKind, handle_of
from osprey.settings_registry import CHANGE_MARKS, Scope, SettingsRegistry, registry

__all__ = [
    "SCHEMA",
    "UNCHECKED",
    "ChangeModelError",
    "Decision",
    "DecisionState",
    "DraftedBy",
    "Line",
    "Request",
    "RequesterState",
    "dump_decisions",
    "dump_request",
    "effective_state",
    "file_kind_of",
    "line_hash",
    "load_decisions",
    "load_request",
    "pull_request_url",
    "scope_of",
]

#: The schema version of every dumped request and decisions document.
SCHEMA: Final = 1

#: The base fact of a decision accepted with no base to compare against: the
#: service treats it as moved.
UNCHECKED: Final = "unchecked"

_URL_SCHEMES = frozenset({"http", "https"})


class ChangeModelError(ValueError):
    """A record or document that is not a valid change request or decision."""


class RequesterState(StrEnum):
    """A line's state in the requester's own record."""

    #: Staged in the tray, not yet sent.
    DRAFT = "draft"
    #: Sent to the admin.
    SENT = "sent"
    #: Taken back by the requester after sending.
    WITHDRAWN = "withdrawn"


class DecisionState(StrEnum):
    """A line's state in the admin's decision record."""

    ACCEPTED = "accepted"
    DECLINED = "declined"
    #: A pull request is being opened for it.
    PREPARING = "preparing"
    #: A pull request is open for it, at the decision's ``url``.
    IN_PULL_REQUEST = "in_pull_request"


class DraftedBy(StrEnum):
    """Through whose credential a line was written."""

    #: Only the person, on the page.
    PERSON = "person"
    #: The assistant's credential wrote the line at least once.
    ASSISTANT = "assistant"


# ---------------------------------------------------------------------------
# JSON values


def _freeze(value: Any) -> Any:
    """``value`` as a read-only JSON value: mappings proxied, lists as tuples."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ChangeModelError(f"a JSON object key must be text, not {key!r}")
            out[key] = _freeze(item)
        return MappingProxyType(out)
    if isinstance(value, list | tuple):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ChangeModelError(f"{value!r} is not a JSON number")
    if value is None or isinstance(value, str | bool | int | float):
        return value
    raise ChangeModelError(f"{value!r} is not a JSON value")


def thaw(value: Any) -> Any:
    """A frozen JSON value as plain ``dict``/``list`` JSON."""
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [thaw(item) for item in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(
        thaw(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _set(obj: Any, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


def _enum(kind: type[StrEnum], value: Any, what: str) -> Any:
    try:
        return kind(value)
    except ValueError:
        raise ChangeModelError(
            f"{what} {value!r} is not one of {[m.value for m in kind]}"
        ) from None


def _text(value: Any, what: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value):
        raise ChangeModelError(f"{what} must be {'' if empty else 'non-empty '}text, not {value!r}")
    return value


def _optional_text(value: Any, what: str) -> str | None:
    return None if value is None else _text(value, what)


def _marks(value: Any) -> frozenset[str]:
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise ChangeModelError(f"marks must be a collection of marks, not {value!r}")
    marks = frozenset(value)
    unknown = marks - frozenset(CHANGE_MARKS)
    if unknown:
        raise ChangeModelError(f"unknown marks {sorted(map(str, unknown))}; known: {CHANGE_MARKS}")
    return marks


def _dump_marks(marks: frozenset[str]) -> list[str]:
    return [mark for mark in CHANGE_MARKS if mark in marks]


def pull_request_url(value: Any) -> str | None:
    """``value`` as a pull request's link; ``None`` stays ``None``.

    Raises:
        ChangeModelError: ``value`` is not an http or https address with a host.
    """
    if value is None:
        return None
    text = _text(value, "a pull request url")
    parts = urlsplit(text)
    if parts.scheme.lower() not in _URL_SCHEMES or not parts.netloc:
        raise ChangeModelError(f"a pull request url must be http or https, not {text!r}")
    return text


# ---------------------------------------------------------------------------
# Where a target lands


def scope_of(target: str, reg: SettingsRegistry | None = None) -> Scope | None:
    """The scope ladder rung of a config-key target; ``None`` for a handle.

    Raises:
        ChangeModelError: ``target`` is neither a handle nor a path the
            registry classifies.
    """
    if handle_of(target) is not None:
        return None
    scope = (reg or registry()).scope_of_path(target)
    if scope is None:
        raise ChangeModelError(f"{target!r} is not a change target")
    return scope


def file_kind_of(target: str, reg: SettingsRegistry | None = None) -> FileKind:
    """The file an accepted change to ``target`` lands in.

    A handle's file comes from the handle table. A config key lands in the
    requesting login's person file when its scope is per login, else in the
    deployment profile — a tier-scoped key included.

    Raises:
        ChangeModelError: ``target`` is neither a handle nor a path the
            registry classifies.
    """
    found = handle_of(target)
    if found is not None:
        return found[0].file
    return FileKind.PERSON if scope_of(target, reg) is Scope.LOGIN else FileKind.PROFILE


# ---------------------------------------------------------------------------
# Records


@dataclass(frozen=True, slots=True)
class Line:
    """One proposed change to one target, as the requester's record holds it.

    Attributes:
        id: The line's key within its request; always equal to ``handle``.
        handle: The target: a dotted config key or a handle spelling.
        old: The value the person saw (JSON; a limits entry is a mapping, or
            ``None`` when added).
        new: The value proposed (JSON; ``None`` for a removed limits entry).
        marks: The line's marks, a subset of ``CHANGE_MARKS``.
        reason: The person's reason; empty until written.
        drafted_by: :attr:`DraftedBy.ASSISTANT` once any write through the
            assistant's credential touched the line; it stays so (see
            :meth:`edited`).
        state: The requester-side state.
        scope: The config key's rung of the scope ladder; ``None`` for a handle.
        file_kind: The file an accepted change lands in.
        source_fact: The fact of the base value recorded at send (JSON), or
            ``None`` before.
        send_verdict: The verdict the line was sent with (JSON), or ``None``
            before.
    """

    id: str
    handle: str
    old: Any
    new: Any
    marks: frozenset[str]
    reason: str
    drafted_by: DraftedBy
    state: RequesterState
    scope: Scope | None
    file_kind: FileKind
    source_fact: Any = None
    send_verdict: Any = None

    def __post_init__(self) -> None:
        _text(self.handle, "a line's handle")
        if self.id != self.handle:
            raise ChangeModelError(
                f"a line's id must be its handle: {self.id!r} != {self.handle!r}"
            )
        _set(self, "old", _freeze(self.old))
        _set(self, "new", _freeze(self.new))
        _set(self, "marks", _marks(self.marks))
        _text(self.reason, "a line's reason", empty=True)
        _set(self, "drafted_by", _enum(DraftedBy, self.drafted_by, "drafted_by"))
        _set(self, "state", _enum(RequesterState, self.state, "a line's state"))
        if self.scope is not None:
            _set(self, "scope", _enum(Scope, self.scope, "a line's scope"))
        _set(self, "file_kind", _enum(FileKind, self.file_kind, "a line's file kind"))
        _set(self, "source_fact", _freeze(self.source_fact))
        _set(self, "send_verdict", _freeze(self.send_verdict))

    @classmethod
    def draft(
        cls,
        handle: str,
        old: Any,
        new: Any,
        *,
        marks: Iterable[str] = (),
        by: DraftedBy = DraftedBy.PERSON,
        reason: str = "",
        reg: SettingsRegistry | None = None,
    ) -> Line:
        """A new draft line on ``handle``, its scope and file derived from it."""
        return cls(
            id=handle,
            handle=handle,
            old=old,
            new=new,
            marks=frozenset(marks),
            reason=reason,
            drafted_by=by,
            state=RequesterState.DRAFT,
            scope=scope_of(handle, reg),
            file_kind=file_kind_of(handle, reg),
        )

    def edited(self, *, by: DraftedBy, **changes: Any) -> Line:
        """This line with ``changes`` applied by a writer of kind ``by``.

        ``drafted_by`` is sticky: an edit through the assistant's credential
        marks the line as drafted by the assistant, and no later edit by the
        person clears it. ``id`` and ``handle`` cannot change — another target
        is another line.
        """
        for name in ("id", "handle", "drafted_by"):
            if name in changes:
                raise ChangeModelError(f"an edit cannot change a line's {name}")
        drafted_by = (
            DraftedBy.ASSISTANT
            if DraftedBy.ASSISTANT in (self.drafted_by, by)
            else DraftedBy.PERSON
        )
        return dataclasses.replace(self, drafted_by=drafted_by, **changes)


def line_hash(line: Line) -> str:
    """The hash of ``line``'s requester-side content, as a decision records it.

    Covers the id, handle, old and new values, reason, drafted_by, source fact
    and send verdict — never the state or marks.
    """
    content = {
        "id": line.id,
        "handle": line.handle,
        "old": line.old,
        "new": line.new,
        "reason": line.reason,
        "drafted_by": line.drafted_by.value,
        "source_fact": line.source_fact,
        "send_verdict": line.send_verdict,
    }
    return "sha256:" + hashlib.sha256(_canonical(content).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Request:
    """One person's request: the lines of one tray.

    Attributes:
        id: The request's id, unique for its sender.
        sender: The login that made it.
        created: When it was made, ISO-8601.
        lines: Its lines, at most one per target.
    """

    id: str
    sender: str
    created: str
    lines: tuple[Line, ...] = ()

    def __post_init__(self) -> None:
        _text(self.id, "a request's id")
        _text(self.sender, "a request's sender")
        _text(self.created, "a request's created time")
        lines = tuple(self.lines)
        for line in lines:
            if not isinstance(line, Line):
                raise ChangeModelError(f"a request's lines must be Line records, not {line!r}")
        ids = [line.id for line in lines]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ChangeModelError(f"a request holds one line per target; repeated: {duplicates}")
        _set(self, "lines", lines)

    def line(self, line_id: str) -> Line | None:
        """The line keyed ``line_id``, or ``None``."""
        return next((line for line in self.lines if line.id == line_id), None)


@dataclass(frozen=True, slots=True)
class Decision:
    """The admin's verdict on one line of one request.

    Attributes:
        request_id: The request the line belongs to.
        line: The decided line's id.
        state: The decision-side state.
        by: The admin login that decided.
        line_hash: :func:`line_hash` of the line as decided.
        base_fact: The base fact the admin acknowledged at accept (a JSON
            object), :data:`UNCHECKED` when accepted with no base to compare
            against, or ``None`` when no base was involved (a decline).
        marks: The marks recomputed against that base.
        reason: The admin's reason (a decline's reason), possibly empty.
        url: The pull request's address; set exactly when in a pull request,
            and only ``http``/``https``.
        branch: The pull request's branch, set from ``preparing`` on.
        preparing_since: When preparing began, ISO-8601, set from
            ``preparing`` on.
    """

    request_id: str
    line: str
    state: DecisionState
    by: str
    line_hash: str
    base_fact: Any = None
    marks: frozenset[str] = frozenset()
    reason: str = ""
    url: str | None = None
    branch: str | None = None
    preparing_since: str | None = None

    def __post_init__(self) -> None:
        _text(self.request_id, "a decision's request id")
        _text(self.line, "a decision's line")
        _set(self, "state", _enum(DecisionState, self.state, "a decision's state"))
        _text(self.by, "a decision's admin")
        _text(self.line_hash, "a decision's line hash")
        if self.base_fact is not None and self.base_fact != UNCHECKED:
            if not isinstance(self.base_fact, Mapping):
                raise ChangeModelError(
                    f"a base fact must be an object, {UNCHECKED!r} or null, not {self.base_fact!r}"
                )
            _set(self, "base_fact", _freeze(self.base_fact))
        _set(self, "marks", _marks(self.marks))
        _text(self.reason, "a decision's reason", empty=True)
        _set(self, "url", pull_request_url(self.url))
        if (self.url is None) is (self.state is DecisionState.IN_PULL_REQUEST):
            raise ChangeModelError(
                "a decision has a pull request url exactly when in a pull request"
            )
        _optional_text(self.branch, "a decision's branch")
        _optional_text(self.preparing_since, "a decision's preparing time")
        if self.state is DecisionState.PREPARING and (
            self.branch is None or self.preparing_since is None
        ):
            raise ChangeModelError("a preparing decision records its branch and when it began")


def effective_state(line: Line, decision: Decision | None) -> RequesterState | DecisionState:
    """The state ``line`` reads as, joined with the decision on it, if any.

    The decision's state wins only for a sent line whose current content
    still hashes to the decision's ``line_hash``; otherwise the decision is
    void and the line reads as the requester's state.

    Raises:
        ChangeModelError: ``decision`` is for another line.
    """
    if decision is None:
        return line.state
    if decision.line != line.id:
        raise ChangeModelError(f"the decision on {decision.line!r} is not for line {line.id!r}")
    if line.state is not RequesterState.SENT or decision.line_hash != line_hash(line):
        return line.state
    return decision.state


# ---------------------------------------------------------------------------
# JSON documents


def _line_json(line: Line) -> dict[str, Any]:
    return {
        "id": line.id,
        "handle": line.handle,
        "old": thaw(line.old),
        "new": thaw(line.new),
        "marks": _dump_marks(line.marks),
        "reason": line.reason,
        "drafted_by": line.drafted_by.value,
        "state": line.state.value,
        "scope": None if line.scope is None else line.scope.value,
        "file_kind": line.file_kind.value,
        "source_fact": thaw(line.source_fact),
        "send_verdict": thaw(line.send_verdict),
    }


def _decision_json(decision: Decision) -> dict[str, Any]:
    return {
        "request_id": decision.request_id,
        "line": decision.line,
        "state": decision.state.value,
        "by": decision.by,
        "line_hash": decision.line_hash,
        "base_fact": thaw(decision.base_fact),
        "marks": _dump_marks(decision.marks),
        "reason": decision.reason,
        "url": decision.url,
        "branch": decision.branch,
        "preparing_since": decision.preparing_since,
    }


def _fields(obj: Any, cls: type, what: str) -> dict[str, Any]:
    if not isinstance(obj, Mapping):
        raise ChangeModelError(f"{what} must be an object, not {obj!r}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(obj) - names)
    if unknown:
        raise ChangeModelError(f"{what} has unknown fields {unknown}")
    required = {
        f.name
        for f in dataclasses.fields(cls)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    missing = sorted(required - set(obj))
    if missing:
        raise ChangeModelError(f"{what} is missing {missing}")
    return dict(obj)


def _document(obj: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ChangeModelError(f"a {what} document must be an object, not {obj!r}")
    if obj.get("schema") != SCHEMA:
        raise ChangeModelError(
            f"a {what} document of schema {obj.get('schema')!r}; this reads {SCHEMA}"
        )
    return obj


def _list(value: Any, what: str) -> list[Any]:
    if not isinstance(value, list | tuple):
        raise ChangeModelError(f"{what} must be a list, not {value!r}")
    return list(value)


def dump_request(request: Request) -> dict[str, Any]:
    """``request`` as a JSON document of :data:`SCHEMA`."""
    return {
        "schema": SCHEMA,
        "id": request.id,
        "sender": request.sender,
        "created": request.created,
        "lines": [_line_json(line) for line in request.lines],
    }


def load_request(obj: Any) -> Request:
    """The request a JSON document of :data:`SCHEMA` holds.

    Raises:
        ChangeModelError: the document is of another schema or shape.
    """
    doc = _document(obj, "request")
    unknown = sorted(set(doc) - {"schema", "id", "sender", "created", "lines"})
    if unknown:
        raise ChangeModelError(f"a request document has unknown fields {unknown}")
    lines = [
        Line(**_fields(item, Line, "a line"))
        for item in _list(doc.get("lines"), "a request's lines")
    ]
    return Request(
        id=_text(doc.get("id"), "a request's id"),
        sender=_text(doc.get("sender"), "a request's sender"),
        created=_text(doc.get("created"), "a request's created time"),
        lines=tuple(lines),
    )


def dump_decisions(request_id: str, decisions: Iterable[Decision]) -> dict[str, Any]:
    """The decisions on one request's lines as a JSON document of :data:`SCHEMA`.

    Raises:
        ChangeModelError: a decision is for another request, or two decide one
            line.
    """
    decisions = tuple(decisions)
    _check_decisions(request_id, decisions)
    return {
        "schema": SCHEMA,
        "request_id": request_id,
        "decisions": [_decision_json(decision) for decision in decisions],
    }


def load_decisions(obj: Any) -> tuple[str, tuple[Decision, ...]]:
    """The request id and decisions a JSON document of :data:`SCHEMA` holds.

    Raises:
        ChangeModelError: the document is of another schema or shape, a
            decision is for another request, or two decide one line.
    """
    doc = _document(obj, "decisions")
    unknown = sorted(set(doc) - {"schema", "request_id", "decisions"})
    if unknown:
        raise ChangeModelError(f"a decisions document has unknown fields {unknown}")
    request_id = _text(doc.get("request_id"), "a decisions document's request id")
    decisions = tuple(
        Decision(**_fields(item, Decision, "a decision"))
        for item in _list(doc.get("decisions"), "a document's decisions")
    )
    _check_decisions(request_id, decisions)
    return request_id, decisions


def _check_decisions(request_id: str, decisions: tuple[Decision, ...]) -> None:
    seen: set[str] = set()
    for decision in decisions:
        if decision.request_id != request_id:
            raise ChangeModelError(
                f"a decision on request {decision.request_id!r} filed under {request_id!r}"
            )
        if decision.line in seen:
            raise ChangeModelError(f"two decisions on line {decision.line!r}")
        seen.add(decision.line)
