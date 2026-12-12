"""The live-switches service's routes, behind the deployment's gate.

The caller is the owner the gate stamped on the request
(``request.state[OWNER_STATE_KEY]``, from the credential-matched card), never a
header or a body field; the service is declared only in admin renders, so an
admitted owner is an admin. When the deployment names its admins, an owner
outside them is refused too. A move is written only to the owner's own
directory under the store root.

A switch turned off for some hours comes back on by itself: a loop timer is
scheduled at each such move (a later move cancels it), and at startup every
login directory is passed over once for ends that passed while the service was
down. Every move and every expiry files one audit line under the service's
identity, inline on the request's task, so the audit middleware files no
second one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any, Final

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from osprey.interfaces.common_middleware import (
    HTTP_MUTATION_POSTURE,
    HTTP_MUTATION_SURFACE,
    OWNER_STATE_KEY,
)
from osprey.interfaces.live_switches import SERVICE_NAME, STORE_ROOT_ENV, SWITCHES_ROUTE
from osprey.interfaces.live_switches.store import (
    EXPIRY_BY,
    Expired,
    Refused,
    apply_move,
    expire_due,
    parse_move,
    read_record,
)
from osprey.settings_changes.store import ADMINS_ENV, admins_from
from osprey.utils.owner_header import owner_from_header

__all__ = ["AUDIT_SUBJECT_EXPIRY", "AUDIT_SUBJECT_MOVE", "create_app"]

logger = logging.getLogger(__name__)

#: Audit subject for an attempt to move a live switch.
AUDIT_SUBJECT_MOVE: Final = "live_switch_set"

#: Audit subject for a switch that came back on by itself.
AUDIT_SUBJECT_EXPIRY: Final = "live_switch_expired"

#: What a deployment whose store is not mounted is told.
NOT_SET_UP: Final = "The live switches are not set up for this deployment."

_Key = tuple[str, str]


def _record(*, decision: str, reason: str, subject: str, detail: str) -> None:
    """File one audit line and claim the decision. Never raises."""
    try:
        from osprey.audit.dedup import record_and_mark
        from osprey.audit.envelope import POSTURE_SOURCE_APP

        record_and_mark(
            decision=decision,
            reason=reason,
            surface=HTTP_MUTATION_SURFACE,
            posture=HTTP_MUTATION_POSTURE,
            posture_source=POSTURE_SOURCE_APP,
            session=None,
            subject=subject,
            detail=detail,
        )
    except Exception:  # the audit trail degrades; the write does not
        logger.warning("Could not record a live-switch write for audit", exc_info=True)


class _Timers:
    """One pending expiry timer per (login, switch), each for one end time."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.pending: dict[_Key, asyncio.TimerHandle] = {}

    def cancel(self, login: str, name: str) -> None:
        handle = self.pending.pop((login, name), None)
        if handle is not None:
            handle.cancel()

    def schedule(self, login: str, name: str, until: float | None) -> None:
        """Replace this switch's pending timer with one for ``until`` (none for ``None``)."""
        self.cancel(login, name)
        if until is None:
            return
        loop = asyncio.get_running_loop()
        delay = max(0.0, until - time.time())
        self.pending[(login, name)] = loop.call_later(delay, self._fire, login, name, until)

    def cancel_all(self) -> None:
        for handle in self.pending.values():
            handle.cancel()
        self.pending.clear()

    def _fire(self, login: str, name: str, until: float) -> None:
        self.pending.pop((login, name), None)
        if time.time() < until:  # the loop's clock ran ahead of the wall clock
            self.schedule(login, name, until)
            return
        try:
            expired = expire_due(self.root / login, now=time.time(), name=name, until=until)
        except Exception:
            logger.warning("Could not expire live switch %r of %s", name, login, exc_info=True)
            return
        for item in expired:
            _record_expiry(login, item)

    def startup(self) -> None:
        """Expire every end that passed while the service was down; time the rest."""
        try:
            logins = sorted(entry for entry in self.root.iterdir() if entry.is_dir())
        except OSError:
            logger.warning("Could not list the live-switch store %s", self.root, exc_info=True)
            return
        now = time.time()
        for directory in logins:
            login = directory.name
            if owner_from_header(login) != login:
                continue
            try:
                expired = expire_due(directory, now=now)
            except Exception:
                logger.warning("Could not expire live switches of %s", login, exc_info=True)
                continue
            for item in expired:
                _record_expiry(login, item)
            for name, record in read_record(directory).by_name.items():
                if not record.on and record.until is not None:
                    self.schedule(login, name, record.until)


def _record_expiry(login: str, item: Expired) -> None:
    from osprey.audit.envelope import DECISION_ALLOWED

    _record(
        decision=DECISION_ALLOWED,
        reason="switch_expired",
        subject=AUDIT_SUBJECT_EXPIRY,
        detail=f"switch={item.name} state=on by={EXPIRY_BY} login={login} until={item.until}",
    )


def create_app(*, env: Mapping[str, str] | None = None, secure: bool = True) -> FastAPI:
    """Build the service.

    Args:
        env: The container's environment; the process's own when ``None``.
        secure: ``False`` leaves out the deployment's gate, for a run with no
            deployment around it (no owner is admitted then).
    """
    environment = os.environ if env is None else env
    stated = (environment.get(STORE_ROOT_ENV) or "").strip()
    root = Path(stated) if stated else None
    timers = _Timers(root) if root is not None else None

    def the_owner(request: Request) -> str:
        owner = owner_from_header(getattr(request.state, OWNER_STATE_KEY, None))
        if owner is None:
            raise HTTPException(
                status_code=403, detail="the terminal named no admin; nothing was changed"
            )
        admins = admins_from(environment)
        if environment.get(ADMINS_ENV, "").strip() and owner not in admins:
            raise HTTPException(status_code=403, detail="only an admin moves a live switch")
        return owner

    def the_root() -> Path:
        if root is None or not root.is_dir():
            raise HTTPException(status_code=503, detail=NOT_SET_UP)
        return root

    def own_dir(store: Path, owner: str) -> Path:
        directory = store / owner
        # The owner is a validated login (no separator, no dot names); this
        # keeps it so should that check ever loosen.
        if directory.resolve().parent != store.resolve():
            raise HTTPException(status_code=403, detail="only an admin moves a live switch")
        return directory

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if timers is not None and timers.root.is_dir():
            timers.startup()
        try:
            yield
        finally:
            if timers is not None:
                timers.cancel_all()

    app = FastAPI(title=SERVICE_NAME, lifespan=lifespan)
    app.state.live_switch_timers = timers

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "store_available": root is not None and root.is_dir()}

    @app.post(SWITCHES_ROUTE + "/{name}", response_model=None)
    async def move(name: str, request: Request) -> dict[str, Any] | JSONResponse:
        """Move one of the calling admin's own switches.

        Async and inline throughout, so the audit marker is set on the task
        the audit middleware awaits.
        """
        from osprey.audit.envelope import DECISION_ALLOWED, DECISION_REFUSED

        owner = the_owner(request)
        store = the_root()
        directory = own_dir(store, owner)
        try:
            body = await request.json()
        except ValueError:
            body = None
        gesture = f"switch={name} by={owner}"
        try:
            parsed = parse_move(body, name)
            gesture = f"switch={name} state={parsed.state} by={owner}"
            applied = apply_move(directory, parsed, by=owner, now=time.time())
        except Refused as exc:
            outcome = {404: "unknown_switch", 409: "unreadable"}.get(exc.status, "invalid_move")
            _record(
                decision=DECISION_REFUSED,
                reason=outcome,
                subject=AUDIT_SUBJECT_MOVE,
                detail=f"{gesture} outcome={outcome}",
            )
            return JSONResponse(status_code=exc.status, content={"detail": exc.detail})
        record = applied.record
        detail = (
            f"{gesture} outcome=switch_set changed={applied.changed}"
            f" until={record.until if record.until is not None else '-'}"
            f" reason={json.dumps(record.reason, ensure_ascii=False)}"
        )
        _record(
            decision=DECISION_ALLOWED,
            reason="switch_set",
            subject=AUDIT_SUBJECT_MOVE,
            detail=detail,
        )
        if timers is not None:
            timers.schedule(owner, parsed.name, record.until)
        if applied.changed:
            logger.warning("Live switch %r of %s turned %s", parsed.name, owner, record.state)
        return {"name": parsed.name, "changed": applied.changed, **record.to_json()}

    if secure:
        from osprey.interfaces._app_setup import configure_interface_app

        # The service serves no page, so the static mount has no directory.
        configure_interface_app(app, static_dir=Path(__file__).resolve().parent / "static")
    return app
