"""The routes the page and the agent's tools call.

Who asks comes from the web gate and whether the agent does from the terminal proxy's
mark, never from the request. A request carries no value either: what is saved or
compared is read here, in that request.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Annotated, TypeAlias

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from machine_state_app import (
    COMPARE_ROUTE,
    DELETE_ROUTE,
    REFERENCE_ROUTE,
    STATE_ROUTE,
    STATES_ROUTE,
    STATUS_ROUTE,
)
from osprey.apps.sdk import CALLER_HEADER, caller_from_header
from osprey_connectors.v2.record import parse_instant

from .compare import ListedChannel, Moment, compare
from .gate import login_on_real_machine
from .live import LiveReader, LiveReadError
from .past import PastReader, PastReadError
from .record import StoreUnavailableError
from .shapes import (
    Cell,
    ComparedSide,
    Comparison,
    DeleteRequest,
    ReferenceRequest,
    SavedChannel,
    SavedState,
    SaveRequest,
    Side,
    Source,
    Status,
    Summary,
    Text,
)
from .store import (
    StateRefusedError,
    StateStore,
    UnknownStateError,
    state_directory,
)

#: What each failure is answered with; its message is the ``detail``.
_ANSWERS: dict[type[Exception], int] = {
    UnknownStateError: 404,
    StateRefusedError: 409,
    # The service itself is well: the machine or the archiver did not answer, or this
    # deployment has no archive that past moments can be read from.
    LiveReadError: 424,
    PastReadError: 424,
    StoreUnavailableError: 503,
}
_NO_LIST = "This facility has no machine state list, so there is nothing to save or compare."

Login: TypeAlias = Annotated[str, Depends(login_on_real_machine)]


def _asked_by_agent(request: Request) -> bool:
    """Whether the agent makes this request; else the person at the page does.

    The terminal proxy replaces any mark a request arrives with by its own.

    Raises:
        HTTPException: 403, the request has no such mark.
    """
    caller = caller_from_header(request.headers.get(CALLER_HEADER))
    if caller is None:
        raise HTTPException(
            status_code=403,
            detail=(
                "The request does not say whether the person or the agent makes it, "
                "so it did not come through the web terminal."
            ),
        )
    return caller == "agent"


ByAgent: TypeAlias = Annotated[bool, Depends(_asked_by_agent)]


def add_routes(
    app: FastAPI, *, listed: Sequence[ListedChannel], live: LiveReader, past: PastReader
) -> None:
    """Serve the application's routes on *app*.

    Args:
        app: The backend.
        listed: The facility's list; empty when it has none.
        live: Reads the real machine now.
        past: Reads it at a past moment.
    """
    # Every route on it passes the gate first; the status alone is not on it.
    gated = APIRouter(dependencies=[Depends(login_on_real_machine)])
    addresses = [channel.entry.channel for channel in listed]

    async def read(at: datetime | None) -> tuple[datetime, Source, Mapping[str, Cell]]:
        """The whole list at *at*, or without it now: when the last channel was read.

        It fails when no channel of the list answered. A part of the list is therefore
        never read alone: equipment that is off would look like a machine that is.
        """
        if at is None:
            cells = await live.read(addresses)
            return datetime.now(UTC), "live", cells
        return at, "archive", await past.read(addresses, at)

    @app.get(STATUS_ROUTE)
    def status(request: Request) -> Status:
        """What this login can do here. It is answered to every login and shows no state to
        one that the other routes refuse."""
        reason: str | None = None
        reference: Summary | None = None
        try:
            login_on_real_machine(request)
            if not listed:
                reason = _NO_LIST
            reference = next((each for each in _store().summaries() if each.reference), None)
        except HTTPException as refusal:
            reason = refusal.detail
        except StoreUnavailableError as failure:
            reason = str(failure)
        systems = dict.fromkeys(channel.entry.system for channel in listed)
        return Status(
            available=reason is None,
            reason=reason,
            channel_count=len(listed),
            systems=tuple(system for system in systems if system is not None),
            archive=past.availability,
            reference=reference,
        )

    @gated.get(STATES_ROUTE)
    def states() -> tuple[Summary, ...]:
        """The saved states, newest first."""
        return _store().summaries()

    @gated.get(STATE_ROUTE)
    def state(id: str) -> SavedState:
        """One saved state with its values."""
        return _store().state(id)

    @gated.get(COMPARE_ROUTE)
    async def comparison(
        a: Side,
        b: Side,
        system: Annotated[list[Text] | None, Query()] = None,
    ) -> Comparison:
        """*a* and *b* compared, over the whole list or the systems named."""
        if a == b == "now":
            raise HTTPException(
                status_code=422, detail="Both sides are now; name a state or a time for one."
            )
        if not listed:
            raise HTTPException(status_code=409, detail=_NO_LIST)
        moments = {
            side: parse_instant(side.removeprefix("at:"))
            for side in (a, b)
            if side.startswith("at:")
        }
        for moment in moments.values():
            _refuse_future(moment)
        # First, so that what they refuse is not found out after a read of the machine.
        kept = {side: await asyncio.to_thread(_kept, side) for side in {a, b} if _is_kept(side)}

        async def side_of(side: str) -> Moment:
            if side in kept:
                return kept[side]
            at, source, cells = await read(moments.get(side))
            return Moment(ComparedSide(side=side, at=at, source=source), cells)

        first, second = await asyncio.gather(side_of(a), side_of(b))
        try:
            return compare(listed, first, second, systems=system)
        except ValidationError:  # also a ValueError, and a fault here, not in the request
            raise
        except ValueError as unknown:
            raise HTTPException(status_code=422, detail=str(unknown)) from unknown

    @gated.post(STATES_ROUTE)
    async def save(login: Login, by_agent: ByAgent, body: SaveRequest) -> Summary:
        """Save the whole list: as it is now, or as it was at the time asked for."""
        if not listed:
            raise HTTPException(status_code=409, detail=_NO_LIST)
        if body.at is not None:
            _refuse_future(body.at)
        at, source, cells = await read(body.at)
        if all(cell.absent for cell in cells.values()):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"None of the {len(cells)} channels has a value at {at.isoformat()}, "
                    "so nothing was saved."
                ),
            )
        return await asyncio.to_thread(
            lambda: _store().save(
                name=body.name,
                comment=body.comment,
                at=at,
                source=source,
                channels={
                    channel.entry.channel: SavedChannel(
                        entry=channel.entry, unit=channel.unit, cell=cells[channel.entry.channel]
                    )
                    for channel in listed
                },
                person=login,
                by_agent=by_agent,
            )
        )

    @gated.post(REFERENCE_ROUTE, status_code=204)
    def mark_reference(login: Login, by_agent: ByAgent, body: ReferenceRequest) -> None:
        """Mark a state as the reference, or take the mark from it."""
        store = _store()
        change = store.mark_reference if body.marked else store.unmark_reference
        change(body.id, person=login, by_agent=by_agent)

    @gated.post(DELETE_ROUTE, status_code=204)
    def delete(login: Login, by_agent: ByAgent, body: DeleteRequest) -> None:
        """Delete a state. Only the person does."""
        if by_agent:
            raise HTTPException(
                status_code=403,
                detail="The agent cannot delete a saved state; a person does in the Channels tab.",
            )
        _store().delete(body.id, person=login)

    app.include_router(gated)
    for failure, code in _ANSWERS.items():
        app.add_exception_handler(failure, _answer_with(code))
    app.add_exception_handler(RequestValidationError, _refuse_request)


def _store() -> StateStore:
    """The saved states. It reads the disk: call its methods off the event loop."""
    return StateStore(state_directory())


def _refuse_future(at: datetime) -> None:
    """Refuse a request for the moment *at* when it is still to come.

    Raises:
        HTTPException: 422, *at* is in the future.
    """
    if at > datetime.now(UTC):
        raise HTTPException(
            status_code=422, detail=f"{at.isoformat()} is in the future, so it has no values yet."
        )


def _is_kept(side: str) -> bool:
    return side == "reference" or side.startswith("state:")


def _kept(side: str) -> Moment:
    """The side ``reference`` or ``state:<id>``, from the saved states."""
    marked_by = marked_at = None
    if side == "reference":
        reference = _store().reference()
        if reference is None:
            raise StateRefusedError("no reference is marked; name a state or a time")
        state, marked_by, marked_at = reference
    else:
        state = _store().state(side.removeprefix("state:"))
    return Moment(
        ComparedSide(
            side=side,
            name=state.name,
            at=state.at,
            source=state.source,
            saved_by=state.saved_by,
            marked_by=marked_by,
            marked_at=marked_at,
        ),
        state,
    )


def _answer_with(code: int) -> Callable[[Request, Exception], Awaitable[Response]]:
    async def answer(_request: Request, failure: Exception) -> Response:
        return JSONResponse({"detail": str(failure)}, status_code=code)

    return answer


async def _refuse_request(_request: Request, failure: Exception) -> Response:
    """The first thing wrong with the request, as one sentence in place of FastAPI's list."""
    assert isinstance(failure, RequestValidationError)
    first = failure.errors()[0]
    if first["type"] == "json_invalid":
        detail = "The request is not JSON."
    else:
        # The location starts with "query" or "body", which the caller did not write.
        where = ".".join(map(str, first["loc"][1:])) or "body"
        detail = f"`{where}`: {first['msg'].removeprefix('Value error, ')}"
    return JSONResponse({"detail": detail}, status_code=422)
