"""The limit change pass: a pull or merge request for each preparable Machine data request.

**Where it runs (D34).** Inside the record service, as its own task on a short
interval (:data:`CHANGES_INTERVAL_S`), beside the issue pass
(:mod:`osprey.requests.issues`). The pass reads the backend directly, folds the
``request`` entries and works on the repository ``requests.changes.repository``
names, through :class:`~osprey.requests.forge.ForgeClient` only. It never
writes to the repository's default branch.

**Off until both are set (D30).** A pass does nothing unless
``requests.changes`` names a repository and a token variable
(:attr:`~osprey.requests.config.ChangesSettings.on`) and that variable holds a
non-empty token (:func:`changes_on`).

**What is preparable (D31, D11).** An open, unseeded Machine data request
that a start can check (:func:`~osprey.requests.state.checkable` is
``"start"``: a channel, a numeric asked value and a liftable
``violation_type`` recorded at filing) and that has no prepared change yet. A
value the limits admitted at filing carries no liftable ``violation_type``, so
it gets no change. The limits file is read at the tip of the default branch
and :func:`~osprey.requests.limit_change.prepare_limit_change` decides: the
record exists with both bounds and the value lies outside them.
A limits file that is missing or cannot be read as a limits file is the
repository's fault, not the request's: it is recorded as a failure and
retried.
A second request for a channel whose change another open request holds is
skipped with ``held_by`` naming that request, and tried again once that
request no longer holds it. Every other skip stands.

**Closing (D11).** A prepared change follows its thread: once the thread is
closed, its pull or merge request is closed with one note naming the cause
(``declined: <reason>``, ``withdrawn by its sender``, ``closed: <note>``).
After ``lifted`` (a start found the built limits admit the asked value, the
path a merged change takes) the note is ``the built limits admit <v>``, and it
is posted only when the change is still open. A change already merged or
closed is recorded as such and nothing is posted.

**What a pass writes.** One ``change`` event per outcome, appended to the
backend directly under :data:`~osprey.agent_record.contract.RECORD_SERVICE_IDENTITY`
with a :func:`~osprey.agent_record.contract.record_service_key`:

* ``{prepared: url, field, old, new}`` after branch ``requests/r-<hash>``, one
  commit and the pull or merge request;
* ``{skipped: reason}`` once, for a request that is not preparable, with
  ``held_by: <request id>`` when another request holds the channel;
* ``{closed: closed | was_closed | was_merged}`` once, after the thread of a
  request with a prepared change closed;
* ``{error: reason}`` when an attempt failed, unless it repeats the last
  failure recorded on the request. The attempt is retried on the next pass.

This module and :mod:`osprey.requests.issues` are the writers the writer
inventory allows to append directly.

**Idempotence.** A pass that stopped between the forge and the record is
finished by the next one: the branch name is derived from the request id, the
forge client leaves a branch that already holds the edit alone and returns
the request already open from it. Nothing a pass meets, the backend included,
raises into the record service: :func:`run_pass` logs and returns.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Protocol

from osprey.agent_record.contract import (
    KIND_REQUEST,
    RECORD_SERVICE_IDENTITY,
    REQUEST_CHANGE,
    REQUEST_EVENT_FIELD,
    REQUEST_ID_FIELD,
    Entry,
    RecordBackend,
    record_service_key,
)
from osprey.requests.config import RequestsSettings, Tracker
from osprey.requests.forge import FileAtTip, ForgeClient, ForgeError
from osprey.requests.issues import request_entries
from osprey.requests.limit_change import LimitChange, prepare_limit_change
from osprey.requests.state import (
    CAUSE_CLOSED,
    CAUSE_DECLINED,
    CAUSE_LIFTED,
    CAUSE_WITHDRAWN,
    CHANGE_CLOSED,
    CHANGE_ERROR,
    CHANGE_HELD_BY,
    CHANGE_PREPARED,
    CHANGE_SKIPPED,
    CHECK_START,
    FACT_ASKED_VALUE,
    KIND_MACHINE_DATA,
    STATE_CLOSED,
    STATE_OPEN,
    Request,
    checkable,
    fold,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ATTEMPTED_VALUE_FACT",
    "CHANGES_INTERVAL_S",
    "Forge",
    "asked_value",
    "branch_for",
    "changes_on",
    "commit_message",
    "run",
    "run_pass",
]

#: Seconds between two passes.
CHANGES_INTERVAL_S = 60.0

#: The fact of a Machine data request holding the value the write asked for.
ATTEMPTED_VALUE_FACT = FACT_ASKED_VALUE

#: Hex digits of the request id's hash in a branch name.
_BRANCH_HASH_HEX = 12


class Forge(Protocol):
    """What a pass needs of a forge client (:class:`~osprey.requests.forge.ForgeClient`)."""

    def read_file(self, path: str) -> FileAtTip: ...

    def commit_file(self, branch: str, base: FileAtTip, text: str, message: str) -> bool: ...

    def open_change(self, branch: str, title: str, body: str) -> str: ...

    def close_change(self, url: str, note: str) -> str: ...

    def close(self) -> None: ...


#: Builds the forge client of one pass from the repository and the token.
ForgeFactory = Callable[[Tracker, str], Forge]


def _token(settings: RequestsSettings, env: Mapping[str, str]) -> str | None:
    changes = settings.changes
    if not changes.on or changes.token_env is None:
        return None
    return env.get(changes.token_env) or None


def changes_on(settings: RequestsSettings, env: Mapping[str, str]) -> bool:
    """Whether ``requests.changes`` is on and the variable ``token_env`` names is non-empty."""
    return _token(settings, env) is not None


def branch_for(request_id: str) -> str:
    """The branch a request's change goes on: ``requests/r-`` and a hash of its id."""
    digest = hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:_BRANCH_HASH_HEX]
    return f"requests/r-{digest}"


def run_pass(
    record: RecordBackend,
    settings: RequestsSettings,
    env: Mapping[str, str],
    *,
    now: datetime | None = None,
    forge_factory: ForgeFactory = ForgeClient,
) -> int:
    """Prepare, skip or close what each Machine data request still lacks; never raises.

    Args:
        record: The backend to read requests from and append ``change`` events to.
        settings: The deployment's ``requests:`` settings.
        env: The environment holding the token variable.
        now: The time the pass folds by and stamps its events with; the wall
            clock when ``None``.
        forge_factory: Builds the forge client; tests point it at a stub.

    Returns:
        The number of ``change`` events appended (0 when prepared changes are off).
    """
    token = _token(settings, env)
    repository, path = settings.changes.repository, settings.changes.limits_path
    if token is None or repository is None or path is None:
        return 0
    try:
        moment = now if now is not None else datetime.now(UTC)
        folded = fold(request_entries(record), now=moment).values()
        requests = sorted(
            (r for r in folded if r.kind == KIND_MACHINE_DATA), key=lambda r: (r.filed_at, r.id)
        )
        holders = {r.id for r in requests if _holds_channel(r)}
        to_close = [r for r in requests if _to_close(r)]
        to_prepare = [r for r in requests if _to_prepare(r, holders)]
        if not to_close and not to_prepare:
            return 0
        forge = forge_factory(repository, token)
        try:
            appended = sum(_close_one(record, forge, r, moment) for r in to_close)
            preparation = _Preparation(record, forge, path, requests, moment)
            appended += sum(preparation.prepare(r) for r in to_prepare)
            return appended
        finally:
            forge.close()
    except Exception:  # a pass never raises into the record service
        logger.exception("the limit change pass failed; it is retried on the next pass")
        return 0


async def run(
    record: RecordBackend,
    settings: RequestsSettings,
    env: Mapping[str, str],
    *,
    interval: float = CHANGES_INTERVAL_S,
    forge_factory: ForgeFactory = ForgeClient,
) -> None:
    """Run :func:`run_pass` now and then every *interval* seconds, until cancelled.

    Each pass runs in a worker thread; on cancel the task waits for a pass in
    flight, so the backend is never closed under it.
    """
    while True:
        future = asyncio.get_running_loop().run_in_executor(
            None,
            lambda: run_pass(record, settings, env, forge_factory=forge_factory),
        )
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            await asyncio.wait({future})
            raise
        await asyncio.sleep(interval)


# ---------------------------------------------------------------------------
# What a request still lacks
# ---------------------------------------------------------------------------


def _change(request: Request) -> Mapping[str, Any]:
    return request.change or {}


def _to_prepare(request: Request, holders: set[str]) -> bool:
    """Whether *request* waits for a change: none tried yet, or its holder let go.

    Only an open thread a start can check: a seeded or stale one, or one whose
    value the limits admitted at filing, never gets a change.
    """
    change = _change(request)
    if (
        request.state != STATE_OPEN
        or request.seeded
        or checkable(request) != CHECK_START
        or change.get(CHANGE_PREPARED)
    ):
        return False
    if not change.get(CHANGE_SKIPPED):
        return True
    held_by = change.get(CHANGE_HELD_BY)
    return held_by is not None and held_by not in holders


def _to_close(request: Request) -> bool:
    """Whether *request*'s thread is closed and its prepared change is not closed yet."""
    change = _change(request)
    return (
        request.state == STATE_CLOSED
        and bool(change.get(CHANGE_PREPARED))
        and not change.get(CHANGE_CLOSED)
    )


def _holds_channel(request: Request) -> bool:
    """Whether *request* is open and holds a prepared change that is not closed."""
    change = _change(request)
    return (
        request.state == STATE_OPEN
        and bool(change.get(CHANGE_PREPARED))
        and not change.get(CHANGE_CLOSED)
    )


def asked_value(request: Request) -> int | float | None:
    """The request's ``attempted_value`` as a number, or ``None`` when it is none."""
    value = request.facts.get(ATTEMPTED_VALUE_FACT)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        for parse in (int, float):
            try:
                number = parse(text)
            except ValueError:
                continue
            return number if math.isfinite(number) else None
    return None


# ---------------------------------------------------------------------------
# Preparing
# ---------------------------------------------------------------------------


class _Preparation:
    """One pass's preparations: the limits file read once, the channels taken."""

    def __init__(
        self,
        record: RecordBackend,
        forge: Forge,
        path: str,
        requests: list[Request],
        now: datetime,
    ) -> None:
        self._record, self._forge, self._path, self._now = record, forge, path, now
        self._base: FileAtTip | None = None
        self._base_error: Exception | None = None
        self._taken: dict[str, str] = {
            r.subject_key: r.id for r in requests if r.subject_key and _holds_channel(r)
        }

    def prepare(self, request: Request) -> int:
        """Prepare *request*'s change, or record why not; the number of events appended."""
        channel = request.subject_key
        if not channel:
            return self._skip(request, "the request names no channel")
        value = asked_value(request)
        if value is None:
            return self._skip(request, "the request carries no numeric asked value")
        holder = self._taken.get(channel)
        if holder is not None and holder != request.id:
            return self._skip(
                request,
                f"a change for {channel} is already prepared by request {holder}",
                held_by=holder,
            )
        try:
            base = self._limits()
            edit = prepare_limit_change(base.text, channel, value)
            if not isinstance(edit, LimitChange):
                if edit.file_unusable:  # the repository's fault: retried once it is fixed
                    return _failed(self._record, request, edit.reason, self._now)
                return self._skip(request, edit.reason)
            branch = branch_for(request.id)
            self._forge.commit_file(branch, base, edit.text, commit_message(channel, edit))
            url = self._forge.open_change(branch, _title(channel, edit), _body(request, edit))
        except Exception as exc:  # every failure is recorded and retried, never raised
            return _failed(self._record, request, _reason(exc), self._now)
        self._taken[channel] = request.id
        _append(
            self._record,
            request,
            self._now,
            {CHANGE_PREPARED: url, "field": edit.field, "old": edit.old, "new": edit.new},
        )
        return 1

    def _limits(self) -> FileAtTip:
        """The limits file at the default branch's tip, read once per pass."""
        if self._base_error is not None:
            raise self._base_error
        if self._base is None:
            try:
                self._base = self._forge.read_file(self._path)
            except Exception as exc:
                self._base_error = exc
                raise
        return self._base

    def _skip(self, request: Request, reason: str, held_by: str | None = None) -> int:
        logger.info("no limit change prepared for request %s: %s", request.id, reason)
        fields: dict[str, Any] = {CHANGE_SKIPPED: reason}
        if held_by is not None:
            fields[CHANGE_HELD_BY] = held_by
        _append(self._record, request, self._now, fields)
        return 1


# ---------------------------------------------------------------------------
# Closing
# ---------------------------------------------------------------------------


def _close_one(record: RecordBackend, forge: Forge, request: Request, now: datetime) -> int:
    """Close the change of a closed *request*; the number of events appended.

    The forge posts the note only on a change that is still open, so after
    ``lifted`` a merged change gets no note.
    """
    url = str(_change(request)[CHANGE_PREPARED])
    try:
        found = forge.close_change(url, _close_note(request))
    except Exception as exc:  # every failure is recorded and retried, never raised
        return _failed(record, request, _reason(exc), now)
    _append(record, request, now, {CHANGE_CLOSED: found})
    return 1


def _close_note(request: Request) -> str:
    """One note per cause the thread closed with, then the request it belongs to."""
    cause, text = request.cause, request.close_text
    if cause == CAUSE_LIFTED:
        line = f"the built limits admit {asked_value(request)}"
    elif cause == CAUSE_DECLINED:
        line = f"declined: {text}" if text else "declined"
    elif cause == CAUSE_WITHDRAWN:
        line = "withdrawn by its sender"
    elif cause == CAUSE_CLOSED:
        line = f"closed: {text}" if text else "closed"
    else:
        line = cause or "closed"
    return f"{line}\n\nRequest: {request.id}"


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _failed(record: RecordBackend, request: Request, error: str, now: datetime) -> int:
    """Record a failed attempt unless it repeats the last failure recorded on *request*."""
    logger.warning("the limit change for request %s failed: %s", request.id, error)
    if error == _change(request).get(CHANGE_ERROR):
        return 0
    _append(record, request, now, {CHANGE_ERROR: error})
    return 1


def _reason(exc: Exception) -> str:
    if isinstance(exc, ForgeError):
        return exc.reason
    return f"the limit change pass failed ({type(exc).__name__})"


def _append(record: RecordBackend, request: Request, now: datetime, fields: dict[str, Any]) -> None:
    body: dict[str, Any] = {
        REQUEST_EVENT_FIELD: REQUEST_CHANGE,
        REQUEST_ID_FIELD: request.id,
        **fields,
    }
    record.append(
        [
            Entry(
                key=record_service_key(uuid.uuid4().hex),
                kind=KIND_REQUEST,
                ts=now,
                identity=RECORD_SERVICE_IDENTITY,
                body=body,
            )
        ]
    )


# ---------------------------------------------------------------------------
# What is posted
# ---------------------------------------------------------------------------


def commit_message(channel: str, edit: LimitChange) -> str:
    return f"Set {edit.field} of {channel} to {edit.new} (was {edit.old})"


def _title(channel: str, edit: LimitChange) -> str:
    return f"Set {edit.field} of {channel} to {edit.new}"


def _body(request: Request, edit: LimitChange) -> str:
    lines = [
        f"- Channel: {request.subject_key}",
        f"- Field: {edit.field}",
        f"- Value: {edit.old} -> {edit.new}",
        f"- From: {request.sender}",
        f"- Request: {request.id}",
        "",
        request.title,
    ]
    if request.text:
        lines += ["", request.text]
    return "\n".join(lines)
