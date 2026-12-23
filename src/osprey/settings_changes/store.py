"""The request store: change requests and decisions as files, split by writer.

One root directory per deployment, provisioned by the deploy and named to
every web terminal by :data:`STORE_ROOT_ENV`, holds two sides:

* ``changes/<login>/<request_id>.json`` — the login's own requests
  (:func:`~osprey.settings_changes.model.dump_request`). Only that login's
  terminal writes there; the sender of a request is the directory it is in.
* ``decisions/<login>/<request_id>.json`` — the admins' decisions on that
  login's requests (:func:`~osprey.settings_changes.model.dump_decisions`).
  Only admin terminals write there; the login's own terminal reads it.

A login's tray is its *draft*: the one request whose lines are all
:attr:`~osprey.settings_changes.model.RequesterState.DRAFT`. Staging a value
equal to the one the person saw removes the line; staging a target already in
the tray merges into its line. Sending turns the draft into a sent request,
and the next staged line opens a new draft.

A line's state as everyone reads it is
:func:`~osprey.settings_changes.model.effective_state` of the line and its
decision; nothing here stores it twice. Each side's writes are a
compare-and-set under that side's lock (one ``.lock`` file per side
directory). An operation that needs both sides — a withdraw, clearing finished
lines, an admin's own line sent and accepted at once — takes the requester
side's lock first and the decision side's second, and a decision-side
transition reads the requester side under the decision side's lock, so a
withdraw and an accept on one line are ordered: one of them is refused.

Every file is written whole or not at all (temporary file and rename).
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import fcntl
import json
import os
import re
import secrets
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from osprey.settings_changes.model import (
    ChangeModelError,
    Decision,
    DecisionState,
    DraftedBy,
    Line,
    Request,
    RequesterState,
    dump_decisions,
    dump_request,
    effective_state,
    line_hash,
    load_decisions,
    load_request,
)
from osprey_connectors.safety_file import atomic_replace

__all__ = [
    "ADMINS_ENV",
    "CHANGES_DIR",
    "DECISIONS_DIR",
    "LOCK_NAME",
    "STORE_ROOT_ENV",
    "TERMINAL_STATES",
    "Filed",
    "RequestStore",
    "Side",
    "StoreError",
    "StoreRefused",
    "admins_from",
    "store_root",
    "tray_available",
    "valid_name",
]

#: The variable naming the store root to a web terminal.
STORE_ROOT_ENV: Final = "OSPREY_SETTINGS_CHANGES_DIR"

#: The variable listing the deployment's admin logins to every web terminal.
ADMINS_ENV: Final = "OSPREY_SETTINGS_ADMINS"

#: The requester side's directory under the store root.
CHANGES_DIR: Final = "changes"

#: The decision side's directory under the store root.
DECISIONS_DIR: Final = "decisions"

#: The lock file of one side directory.
LOCK_NAME: Final = ".lock"

#: The effective states a line is finished in.
TERMINAL_STATES: Final = frozenset(
    {RequesterState.WITHDRAWN, DecisionState.DECLINED, DecisionState.IN_PULL_REQUEST}
)

_FILE_MODE: Final = 0o660
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SUFFIX: Final = ".json"

#: The decision-side moves, from the line's effective state to the next.
_DECISION_MOVES: Final = frozenset(
    {
        (RequesterState.SENT, DecisionState.ACCEPTED),
        (RequesterState.SENT, DecisionState.DECLINED),
        (DecisionState.ACCEPTED, DecisionState.PREPARING),
        (DecisionState.PREPARING, DecisionState.IN_PULL_REQUEST),
        (DecisionState.PREPARING, DecisionState.ACCEPTED),
        (DecisionState.PREPARING, RequesterState.SENT),
    }
)

#: The requester-side moves a transition makes; sending is :meth:`RequestStore.send`.
_REQUESTER_MOVES: Final = frozenset({(RequesterState.SENT, RequesterState.WITHDRAWN)})


class StoreRefused(ValueError):
    """An operation the store refuses: not this login's, or not in that state.

    Attributes:
        code: A short machine-readable reason (``not_yours``, ``not_admin``,
            ``not_found``, ``conflict``, ``decided``, ``empty``, ``bad_name``,
            ``bad_move``).
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class StoreError(RuntimeError):
    """A store file that cannot be read as what its place says it is."""


class Side(StrEnum):
    """The two writers of the store."""

    REQUESTER = "requester"
    DECISION = "decision"


@dataclass(frozen=True, slots=True)
class Filed:
    """One stored request with the decisions on its lines.

    Attributes:
        request: The requester's record.
        decisions: Line id → the decision on it, as filed (possibly void).
    """

    request: Request
    decisions: Mapping[str, Decision]

    def state(self, line_id: str) -> RequesterState | DecisionState:
        """The effective state of the line keyed ``line_id``."""
        line = self.request.line(line_id)
        if line is None:
            raise KeyError(line_id)
        return effective_state(line, self.decisions.get(line_id))

    def decision(self, line_id: str) -> Decision | None:
        """The decision on ``line_id`` when it holds (not void), else ``None``."""
        line = self.request.line(line_id)
        decision = self.decisions.get(line_id)
        if line is None or decision is None:
            return None
        return decision if effective_state(line, decision) == decision.state else None


def store_root(environ: Mapping[str, str]) -> str:
    """The store root :data:`STORE_ROOT_ENV` names; empty when it names none."""
    return (environ.get(STORE_ROOT_ENV) or "").strip()


def tray_available(environ: Mapping[str, str], terminal_user: str | None) -> bool:
    """Whether a tray exists here: a terminal login and a store root on disk."""
    if not (terminal_user or "").strip():
        return False
    root = store_root(environ)
    return bool(root) and Path(root).is_dir()


def admins_from(environ: Mapping[str, str]) -> frozenset[str]:
    """The admin logins :data:`ADMINS_ENV` lists (comma- or space-separated)."""
    raw = environ.get(ADMINS_ENV) or ""
    return frozenset(part for part in re.split(r"[\s,]+", raw) if part)


def valid_name(name: Any) -> bool:
    """Whether ``name`` may name a login directory or a request file."""
    return isinstance(name, str) and _NAME.fullmatch(name) is not None


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _new_request_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + secrets.token_hex(4)


def _checked(name: str, what: str) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise StoreRefused("bad_name", f"{what} {name!r} is not a valid store name")
    return name


def _encode(doc: Mapping[str, Any]) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


@contextlib.contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """Hold the exclusive lock of one side directory.

    A side directory this terminal sees read-only is still locked, through a
    read-only handle on its provisioned lock file. One with no lock file to
    open (a root that was never provisioned) is passed through unlocked; the
    join rule still holds there, because a decision on a line that is no
    longer sent, or no longer the line it was taken on, is void.
    """
    path = directory / LOCK_NAME
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, _FILE_MODE)
    except OSError as exc:
        if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM, errno.ENOENT):
            raise
        try:
            fd = os.open(path, os.O_RDONLY)
        except FileNotFoundError:
            yield
            return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


class RequestStore:
    """The store under ``root``, as seen by ``login`` (an admin when ``admin``).

    A login writes only its own ``changes/<login>/`` and reads only its own
    requests and decisions; an admin also reads every request and writes the
    decision side. Instances hold no state beyond these three: every call
    reads the files afresh, so two instances on one root (two terminals, or a
    restart) see the same store.
    """

    def __init__(self, root: str | os.PathLike[str], login: str, admin: bool = False) -> None:
        self.root = Path(root)
        self.login = _checked(login, "a login")
        self.admin = bool(admin)

    # -- paths and access ----------------------------------------------------

    def _changes(self, login: str) -> Path:
        return self.root / CHANGES_DIR / _checked(login, "a login")

    def _decisions(self, login: str) -> Path:
        return self.root / DECISIONS_DIR / _checked(login, "a login")

    def _own(self, login: str) -> str:
        if login != self.login:
            raise StoreRefused("not_yours", f"{self.login!r} cannot write {login!r}'s requests")
        return login

    def _readable(self, login: str) -> str:
        if login != self.login and not self.admin:
            raise StoreRefused("not_yours", f"{self.login!r} cannot read {login!r}'s requests")
        return login

    def _require_admin(self) -> None:
        if not self.admin:
            raise StoreRefused("not_admin", f"{self.login!r} is not an admin")

    # -- reading ---------------------------------------------------------------

    @staticmethod
    def _read(path: Path) -> Any:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            return json.loads(text)
        except ValueError as exc:
            raise StoreError(f"{path} is not JSON: {exc}") from exc

    def _load_request(self, login: str, request_id: str) -> Request | None:
        path = self._changes(login) / f"{_checked(request_id, 'a request id')}{_SUFFIX}"
        doc = self._read(path)
        if doc is None:
            return None
        try:
            request = load_request(doc)
        except ChangeModelError as exc:
            raise StoreError(f"{path} is not a change request: {exc}") from exc
        if request.sender != login or request.id != request_id:
            raise StoreError(f"{path} holds request {request.id!r} of {request.sender!r}")
        return request

    def _requests(self, login: str) -> list[Request]:
        directory = self._changes(login)
        if not directory.is_dir():
            return []
        found = []
        for path in sorted(directory.glob(f"*{_SUFFIX}")):
            if path.name.startswith(".") or not _NAME.fullmatch(path.stem):
                continue
            request = self._load_request(login, path.stem)
            if request is not None:
                found.append(request)
        return found

    def _load_decisions(self, login: str, request_id: str) -> dict[str, Decision]:
        path = self._decisions(login) / f"{_checked(request_id, 'a request id')}{_SUFFIX}"
        doc = self._read(path)
        if doc is None:
            return {}
        try:
            filed_id, decisions = load_decisions(doc)
        except ChangeModelError as exc:
            raise StoreError(f"{path} is not a decisions document: {exc}") from exc
        if filed_id != request_id:
            raise StoreError(f"{path} holds decisions on request {filed_id!r}")
        return {decision.line: decision for decision in decisions}

    @staticmethod
    def _is_draft(request: Request) -> bool:
        return bool(request.lines) and all(
            line.state is RequesterState.DRAFT for line in request.lines
        )

    def _draft_of(self, login: str) -> Request | None:
        drafts = [request for request in self._requests(login) if self._is_draft(request)]
        if len(drafts) > 1:
            raise StoreError(f"{login!r} has {len(drafts)} draft requests")
        return drafts[0] if drafts else None

    def _filed(self, login: str) -> list[Filed]:
        filed = [
            Filed(request, MappingProxyType(self._load_decisions(login, request.id)))
            for request in self._requests(login)
            if not self._is_draft(request) and request.lines
        ]
        filed.sort(key=lambda entry: (entry.request.created, entry.request.id))
        return filed

    def _sender_of(self, request_id: str) -> str:
        _checked(request_id, "a request id")
        base = self.root / CHANGES_DIR
        senders = (
            sorted(
                path.parent.name
                for path in base.glob(f"*/{request_id}{_SUFFIX}")
                if _NAME.fullmatch(path.parent.name)
            )
            if base.is_dir()
            else []
        )
        if len(senders) != 1:
            raise StoreRefused("not_found", f"no single request {request_id!r} in the store")
        return senders[0]

    # -- writing ---------------------------------------------------------------

    def _write_request(self, request: Request) -> None:
        directory = self._changes(request.sender)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{_checked(request.id, 'a request id')}{_SUFFIX}"
        if request.lines:
            atomic_replace(path, _encode(dump_request(request)), mode=_FILE_MODE)
        else:
            path.unlink(missing_ok=True)

    def _write_decisions(
        self, login: str, request_id: str, decisions: Mapping[str, Decision]
    ) -> None:
        directory = self._decisions(login)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{_checked(request_id, 'a request id')}{_SUFFIX}"
        if decisions:
            doc = dump_decisions(request_id, sorted(decisions.values(), key=lambda d: d.line))
            atomic_replace(path, _encode(doc), mode=_FILE_MODE)
        else:
            path.unlink(missing_ok=True)

    @contextlib.contextmanager
    def _both_locks(self, login: str) -> Iterator[None]:
        changes = self._changes(login)
        changes.mkdir(parents=True, exist_ok=True)
        decisions = self._decisions(login)
        # Made here when this terminal may, so an admin creating it a moment
        # later locks the same file; a read-only one is provisioned.
        with contextlib.suppress(OSError):
            decisions.mkdir(parents=True, exist_ok=True)
        with _locked(changes):
            if decisions.is_dir():
                with _locked(decisions):
                    yield
            else:
                yield

    # -- the tray --------------------------------------------------------------

    def draft(self, login: str) -> Request | None:
        """``login``'s draft request (its tray), or ``None`` when empty."""
        return self._draft_of(self._readable(login))

    def put_line(self, login: str, line: Line, *, by: DraftedBy) -> Line | None:
        """Stage ``line`` in ``login``'s tray, written through ``by``'s credential.

        A target already in the tray merges: the new value and marks replace
        the line's, its reason too unless ``line.reason`` is empty, and the
        value the person first saw stays its ``old``. A merge through the
        assistant's credential marks the line drafted by the assistant; a
        merge by the person keeps whatever the line had. A new line is drafted
        by ``by``. A value equal to that ``old`` removes the line.

        Returns:
            The staged line, or ``None`` when the value removed it.
        """
        login = self._own(login)
        if not isinstance(line, Line):
            raise TypeError(f"put_line takes a Line, not {line!r}")
        by = DraftedBy(by)
        with _locked(self._ensure_changes(login)):
            draft = self._draft_of(login) or Request(
                id=_new_request_id(), sender=login, created=_now()
            )
            existing = draft.line(line.id)
            old = existing.old if existing is not None else line.old
            others = tuple(other for other in draft.lines if other.id != line.id)
            if line.new == old:
                if existing is not None:
                    self._write_request(dataclasses.replace(draft, lines=others))
                return None
            if existing is not None:
                staged = existing.edited(
                    by=by, new=line.new, marks=line.marks, reason=line.reason or existing.reason
                )
            else:
                staged = dataclasses.replace(line, drafted_by=by, state=RequesterState.DRAFT)
            if existing is not None:
                lines = tuple(staged if other.id == line.id else other for other in draft.lines)
            else:
                lines = (*draft.lines, staged)
            self._write_request(dataclasses.replace(draft, lines=lines))
            return staged

    def _ensure_changes(self, login: str) -> Path:
        directory = self._changes(login)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def remove_line(self, login: str, line_id: str) -> bool:
        """Drop ``line_id`` from ``login``'s tray; whether it was there."""
        login = self._own(login)
        with _locked(self._ensure_changes(login)):
            draft = self._draft_of(login)
            if draft is None or draft.line(line_id) is None:
                return False
            lines = tuple(line for line in draft.lines if line.id != line_id)
            self._write_request(dataclasses.replace(draft, lines=lines))
            return True

    def send(self, login: str, *, facts: Mapping[str, tuple[Any, Any]] | None = None) -> Request:
        """Send ``login``'s tray: every draft line becomes sent.

        Args:
            facts: Line id → ``(source_fact, send_verdict)`` recorded on it.

        Raises:
            StoreRefused: ``empty`` when the tray holds nothing.
        """
        login = self._own(login)
        facts = facts or {}
        with _locked(self._ensure_changes(login)):
            draft = self._draft_of(login)
            if draft is None:
                raise StoreRefused("empty", f"{login!r} has nothing staged to send")
            lines = []
            for line in draft.lines:
                source_fact, verdict = facts.get(line.id, (line.source_fact, line.send_verdict))
                lines.append(
                    dataclasses.replace(
                        line,
                        state=RequesterState.SENT,
                        source_fact=source_fact,
                        send_verdict=verdict,
                    )
                )
            sent = dataclasses.replace(draft, lines=tuple(lines))
            self._write_request(sent)
            return sent

    def withdraw(self, login: str, request_id: str, line_id: str) -> Line:
        """Withdraw one sent line; refused once a decision on it holds."""
        line = self.transition(
            Side.REQUESTER,
            request_id,
            line_id,
            RequesterState.SENT,
            RequesterState.WITHDRAWN,
            login,
            sender=login,
        )
        assert isinstance(line, Line)
        return line

    def clear_finished(self, login: str) -> int:
        """Remove ``login``'s finished lines; how many were removed.

        A line is finished when its effective state is in
        :data:`TERMINAL_STATES`. Every other line keeps its content exactly,
        so a decision on it still holds. The decisions on removed lines stay on
        the decision side, which this login cannot write; with no line left to
        join, they are void and read by nothing.
        """
        login = self._own(login)
        removed = 0
        with self._both_locks(login):
            for entry in self._filed(login):
                keep = tuple(
                    line
                    for line in entry.request.lines
                    if entry.state(line.id) not in TERMINAL_STATES
                )
                if len(keep) == len(entry.request.lines):
                    continue
                removed += len(entry.request.lines) - len(keep)
                self._write_request(dataclasses.replace(entry.request, lines=keep))
        return removed

    # -- the views -------------------------------------------------------------

    def mine(self, login: str) -> tuple[Filed, ...]:
        """``login``'s sent requests with the decisions on them, oldest first."""
        return tuple(self._filed(self._readable(login)))

    def incoming(self) -> tuple[Filed, ...]:
        """Every login's sent requests, oldest first (admins only)."""
        self._require_admin()
        base = self.root / CHANGES_DIR
        if not base.is_dir():
            return ()
        filed = [
            entry
            for directory in sorted(base.iterdir())
            if directory.is_dir() and _NAME.fullmatch(directory.name)
            for entry in self._filed(directory.name)
        ]
        filed.sort(key=lambda entry: (entry.request.created, entry.request.id))
        return tuple(filed)

    # -- transitions -----------------------------------------------------------

    def transition(
        self,
        side: Side | str,
        id: str,
        line: str,
        from_state: RequesterState | DecisionState | str,
        to_state: RequesterState | DecisionState | str,
        by: str,
        *,
        sender: str | None = None,
        expected_hash: str | None = None,
        base_fact: Any = None,
        marks: Any = None,
        reason: str = "",
        url: str | None = None,
        branch: str | None = None,
        preparing_since: str | None = None,
    ) -> Line | Decision | None:
        """Move one line from ``from_state`` to ``to_state`` on one side.

        A compare-and-set under the named side's lock: the line's effective
        state is re-read there and must be ``from_state``, else
        :class:`StoreRefused` (``conflict``) and nothing is written.

        The requester side withdraws a sent line of this login's own request
        (``sent → withdrawn``), under both sides' locks, refused while a
        decision on it holds. The decision side (admins only) records
        ``sent → accepted | declined`` (a new decision by ``by`` on the line's
        current content, refused when ``expected_hash`` no longer matches it),
        ``accepted → preparing`` (with ``branch`` and ``preparing_since``),
        ``preparing → in_pull_request`` (with ``url``), ``preparing →
        accepted`` and ``preparing → sent`` (the decision is voided).

        Returns:
            The withdrawn line, the decision as written, or ``None`` when the
            move voided the decision.
        """
        side = Side(side)
        from_state = _state(from_state)
        to_state = _state(to_state)
        if side is Side.REQUESTER:
            if (from_state, to_state) not in _REQUESTER_MOVES:
                raise StoreRefused("bad_move", f"no requester move {from_state} → {to_state}")
            login = self._own(sender or self.login)
            with self._both_locks(login):
                # A decision that holds makes the line read as decided, which
                # `_current` refuses; a void one leaves it withdrawable.
                request, current = self._current(login, id, line, from_state)
                withdrawn = dataclasses.replace(current, state=RequesterState.WITHDRAWN)
                self._write_request(
                    dataclasses.replace(
                        request,
                        lines=tuple(
                            withdrawn if other.id == line else other for other in request.lines
                        ),
                    )
                )
                return withdrawn

        self._require_admin()
        if (from_state, to_state) not in _DECISION_MOVES:
            raise StoreRefused("bad_move", f"no decision move {from_state} → {to_state}")
        login = sender or self._sender_of(id)
        directory = self._decisions(login)
        directory.mkdir(parents=True, exist_ok=True)
        with _locked(directory):
            _request, current = self._current(login, id, line, from_state)
            decisions = self._load_decisions(login, id)
            filed = decisions.get(line)
            if to_state is RequesterState.SENT:
                del decisions[line]
                self._write_decisions(login, id, decisions)
                return None
            assert isinstance(to_state, DecisionState)
            try:
                if from_state is RequesterState.SENT:
                    if expected_hash is not None and expected_hash != line_hash(current):
                        raise StoreRefused("conflict", f"line {line!r} changed since it was read")
                    decision = Decision(
                        request_id=id,
                        line=line,
                        state=to_state,
                        by=by,
                        line_hash=line_hash(current),
                        base_fact=base_fact,
                        marks=marks if marks is not None else current.marks,
                        reason=reason,
                    )
                else:
                    assert filed is not None
                    keep_branch = to_state is not DecisionState.ACCEPTED
                    decision = dataclasses.replace(
                        filed,
                        state=to_state,
                        url=url if to_state is DecisionState.IN_PULL_REQUEST else None,
                        branch=(branch or filed.branch) if keep_branch else None,
                        preparing_since=(preparing_since or filed.preparing_since)
                        if keep_branch
                        else None,
                    )
            except ChangeModelError as exc:
                raise StoreRefused("bad_move", str(exc)) from exc
            decisions[line] = decision
            self._write_decisions(login, id, decisions)
            return decision

    def _current(
        self, login: str, request_id: str, line_id: str, from_state: Any
    ) -> tuple[Request, Line]:
        """The request and line, refused unless the line reads as ``from_state``."""
        request = self._load_request(login, request_id)
        current = request.line(line_id) if request is not None else None
        if request is None or current is None:
            raise StoreRefused("not_found", f"no line {line_id!r} in request {request_id!r}")
        state = effective_state(current, self._load_decisions(login, request_id).get(line_id))
        if state != from_state:
            code = "decided" if isinstance(state, DecisionState) else "conflict"
            raise StoreRefused(code, f"line {line_id!r} is {state}, not {from_state}")
        return request, current

    def send_and_accept(
        self,
        login: str,
        line: str,
        by: str,
        *,
        expected_hash: str | None = None,
        source_fact: Any = None,
        send_verdict: Any = None,
        base_fact: Any = None,
        marks: Any = None,
    ) -> tuple[Request, Decision]:
        """An admin's own draft line, sent and accepted in one step.

        Under both sides' locks: the line leaves the admin's tray as a request
        of its own (with its source fact and send verdict) and is accepted by
        ``by``, so later staging on its target never touches it. Refused when
        ``expected_hash`` no longer matches the draft line as it stands.
        """
        self._require_admin()
        login = self._own(login)
        self._ensure_changes(login)
        self._decisions(login).mkdir(parents=True, exist_ok=True)
        with self._both_locks(login):
            draft = self._draft_of(login)
            current = draft.line(line) if draft is not None else None
            if draft is None or current is None:
                raise StoreRefused("not_found", f"no line {line!r} in {login!r}'s tray")
            if expected_hash is not None and expected_hash != line_hash(current):
                raise StoreRefused("conflict", f"line {line!r} changed since it was read")
            sent_line = dataclasses.replace(
                current,
                state=RequesterState.SENT,
                source_fact=source_fact,
                send_verdict=send_verdict,
            )
            sent = Request(id=_new_request_id(), sender=login, created=_now(), lines=(sent_line,))
            decision = Decision(
                request_id=sent.id,
                line=line,
                state=DecisionState.ACCEPTED,
                by=by,
                line_hash=line_hash(sent_line),
                base_fact=base_fact,
                marks=marks if marks is not None else sent_line.marks,
            )
            # Each file is replaced atomically but the three are not one write,
            # so the draft goes first: an interruption then loses at most the
            # staged line, which can be staged again, and never leaves it both
            # in the tray and in a sent request.
            self._write_request(
                dataclasses.replace(
                    draft, lines=tuple(other for other in draft.lines if other.id != line)
                )
            )
            self._write_request(sent)
            self._write_decisions(login, sent.id, {line: decision})
            return sent, decision


def _state(value: Any) -> RequesterState | DecisionState:
    if isinstance(value, (RequesterState, DecisionState)):
        return value
    for kind in (RequesterState, DecisionState):
        try:
            return kind(value)
        except ValueError:
            continue
    raise StoreRefused("bad_move", f"{value!r} is not a line state")
