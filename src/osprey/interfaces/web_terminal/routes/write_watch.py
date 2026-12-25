"""What waits on the V2 authorization server, and a stop of all writes.

* ``GET /api/terminal/write-watch`` answers ``{login, page, state, problem}``. ``state`` is the
  server's own (:class:`~osprey_connectors.v2.write_watch.WriteState`). It is ``null`` when the
  server does not answer, with the reason in ``problem``, and with none where no such server is
  configured.
* ``POST /api/terminal/write-watch/stop`` stops all writes, of everybody. A stop that may not
  have taken is a 502.

Neither is a panel-tier route, so the agent's token reaches neither. No route allows a write:
that takes a person on the authorization server's own page.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from osprey.interfaces.web_terminal.write_watch import WriteWatch
from osprey_connectors.identity import acting_identity
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.write_watch import WriteState

router = APIRouter()


@router.get("/api/terminal/write-watch")
async def get_write_watch(request: Request) -> dict[str, Any]:
    watch: WriteWatch = request.app.state.write_watch
    state = watch.state
    return {
        "login": acting_identity(),
        "page": watch.page,
        "state": state.model_dump(mode="json") if isinstance(state, WriteState) else None,
        "problem": state.reason if isinstance(state, Unavailable) else None,
    }


@router.post("/api/terminal/write-watch/stop")
async def stop_all_writes(request: Request) -> dict[str, bool]:
    watch: WriteWatch = request.app.state.write_watch
    problem = await watch.stop(acting_identity())
    if problem is not None:
        raise HTTPException(502, detail={"reason": "not_stopped", "phrase": problem.reason})
    return {"stopped": True}
