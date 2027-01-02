"""Sidecar relay for the Bluesky bridge's plan-queue endpoints.

This module defines ``router`` only; ``osprey.interfaces.bluesky_web.app``
mounts it alongside ``read_proxy`` and ``draft_relay``, so every route here
reads the shared ``httpx.AsyncClient`` and resolved bridge base URL from
``request.app.state`` at request time (set in the app's lifespan) -- the same
pattern as those two.

The relayed surface mirrors the bridge's queue contract one-for-one:

- ``GET /queue`` -> ``{status, items, running_item}``
- ``GET /queue/removals`` -> the queue work that has been withdrawn, newest first
- ``POST /queue/items`` -> enqueue the shared draft at a pinned revision
- ``POST /queue/items/{uid}/move`` -> reorder one queued item
- ``DELETE /queue/items/{uid}`` -> drop one queued item
- ``DELETE /queue/items`` -> drop every pending item
- ``POST /queue/start`` -> start draining the queue
- ``POST /queue/stop`` -> stop after the running item (``cancel: true`` withdraws)
- ``POST /queue/abort`` -> abort the plan already in motion
- ``GET /queue/events`` -> the queue's Server-Sent-Events stream
- ``DELETE /history`` -> drop every completed run from the manager's history
- ``DELETE /runs/{run_id}`` -> drop one finished run from the history view

**This sidecar holds no queue state and makes no queue policy.** It does not
know which routes arm hardware, does not pre-check capability, and does not
reshape a refusal. The bridge owns all of that; every response -- success or
refusal -- is relayed with its body AND status code untouched. Concretely,
the bridge's refusal envelope ``{"detail": {"code": ..., "detail": ...,
...extras}}`` arrives at the panel exactly as the bridge minted it, so a panel
classifies on ``detail.code`` (``launch_token_invalid``,
``launch_token_required``, ``stale_draft_revision``, ``draft_revision_already_launched``,
``session_plan_unvalidated``, ``browse_only_connector``, ``queue_request_rejected``,
...). Nothing here unwraps that envelope: the discriminator a panel branches on
is the bridge's, and a relay that reshaped it would be a second, drifting copy
of the contract.

It asks one thing of its own caller: a start must name the queue the panel
showed (``expected_plan_queue_uid``), and one that names none is refused 400
here. The bridge takes such a start as "start whatever is queued", which is a
meaning for its other clients and never for a person looking at a list.

Every route takes the read proxy's optional ``lane`` query parameter naming
which PLAN LANE the request is addressed to -- a two-lane deployment runs two
bridges answering these same paths about two different machines. It is
consumed here and never forwarded, defaults to lane 1, and a lane this
deployment does not render is answered with the read proxy's 404 rather than
relayed from the other lane: a write armed against the wrong machine is the
confusion the lane axis exists to remove, and this refusal is addressing, not
policy.

The launch token is the one thing this module adds to a request. It is
resolved in-process on every write via the shared
``osprey.bluesky_bridge_connection.resolve_launch_token`` -- the same resolver
the Bluesky MCP server uses, so the two agent-facing paths to a bridge never
drift on which token arms which one -- and it is resolved FOR THE LANE the
write is addressed to, so a second lane's write carries that lane's own token
and never lane 1's. It is never accepted from the incoming request
(the forwarded header set is built from scratch, so a browser-supplied
``X-Launch-Token`` is dropped, not proxied) and never echoed back.

The token rides EVERY queue write, not only the two the bridge currently gates
(``POST /queue/start``, and ``POST /queue/stop`` with ``cancel: true``).
Deciding per-route which writes need arming would put a copy of the bridge's
gating policy here, to rot the first time the bridge tightens a gate; sending
the credential on the whole write surface and letting the bridge decide keeps
exactly one copy of that policy. That includes ``POST /queue/abort``, which the
bridge never gates and simply ignores the header on: carving out an exception
for it would be the same per-route policy copy, pointed the other way. Reads
(``GET /queue``, ``GET /queue/events``) never carry it -- no read is ever
gated, so there is nothing to arm.

Because the token rides the abort too, RESOLVING it must not be able to fail
the request: ``resolve_launch_token`` reads the project config, and an
unreadable config would otherwise turn every queue write -- including the
emergency halt -- into a 500. A resolution failure omits the header instead,
which is exactly the documented no-token path, and the bridge answers for
itself.

An unarmed deployment is NOT short-circuited here, deliberately: this relay
never refuses a write on its own reading of the arming state. A missing local
token means the header is simply omitted and the bridge answers for itself,
because an unarmed enqueue onto an idle queue is a legitimate, bridge-permitted
flow (compose and queue now, arm and start later) -- refusing it locally would
break the intended browse-and-queue path AND put a second, drifting copy of the
bridge's gating policy here. When the bridge does refuse, its ``503``
``launch_token_required`` or ``403`` ``launch_token_invalid`` body reaches the
panel intact -- a far better signal
than a locally-synthesized one.

The owner is the second thing this module adds to a write, and like the token
it comes from in-process state rather than from the wire. The auth gate
(:class:`~osprey.interfaces.common_middleware.WebAuthMiddleware`) drops every
inbound ``X-Osprey-Owner`` and, when the credential it matched named an
account, records that account on the connection's scope state -- read here as
``request.state.osprey_owner``. Every queue write carries that name onward as
``X-Osprey-Owner`` so the bridge can file the queued plan under the human who
asked for it, and carries no such header at all when the state value is
unset: a cookie session, a ``?token=`` exchange and the deployment-wide secret
presented at this sidecar's own address all authorise without naming anybody,
and "nobody" has to reach the bridge as an absent header rather than as a
guess. A browser-supplied owner is dropped for the same reason a
browser-supplied token is -- the panel sits inside a session an agent can
drive, so an inbound value is a claim and never evidence -- and it is the
from-scratch header set that makes that structural rather than a rule someone
has to remember.

The minted value goes through ``osprey.utils.owner_header.owner_from_header``,
the same allowlist the bridge applies when it reads the header, and is omitted
when that reader refuses it. Nothing is attributable either way -- a name the
bridge would refuse arrives as no owner -- but forwarding one is not free:
httpx encodes a header value as ASCII, and the gate records an account outside
that range verbatim, so relaying it unchecked would raise mid-request and turn
every queue write, the emergency abort included, into a 500. Losing an
attribution is the whole cost of a name nobody can render; losing the abort is
not on the table.

A connection-level failure to reach the bridge (refused connection, DNS
failure, timeout, ...) becomes a 502 with the same fixed detail body the other
relays use -- never an uncaught 500. HTTP-level error responses from the
bridge itself (403, 409, 503, ...) are not exceptions to httpx at all; they
flow straight through.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from osprey.bluesky_bridge_connection import resolve_launch_token
from osprey.interfaces.bluesky_web._shared import UNREACHABLE_BODY, safe_json

# The queue's read routes reuse ``read_proxy``'s single GET passthrough rather
# than growing a second one: that helper IS the sidecar's GET relay semantics
# (verbatim body + status, query params forwarded, 502 on an unreachable
# bridge), and a private-but-same-package import keeps the two from drifting.
# The write routes live here instead of there because ``read_proxy`` is
# GET-only by documented invariant. The lane vocabulary is shared the same
# way: one query-param name, one resolver, one unknown-lane refusal body, so
# the write surface cannot drift from the read surface on how a lane is
# addressed or refused.
from osprey.interfaces.bluesky_web.read_proxy import (
    LANE_QUERY_PARAM,
    UNKNOWN_LANE_BODY,
    _forward_get,
    forwarded_query_params,
    resolve_lane_bridge_url,
)
from osprey.interfaces.common_middleware import OWNER_STATE_KEY
from osprey.utils.http_proxy import HOP_BY_HOP
from osprey.utils.owner_header import OWNER_HEADER, owner_from_header

router = APIRouter()

_LAUNCH_TOKEN_HEADER = "X-Launch-Token"  # noqa: S105 -- names a header, holds no secret

#: Where the auth gate records who an admitted connection belongs to. Imported
#: from the gate rather than retyped, and the contract is that constant's own
#: docstring: the key is set only when the credential it matched named an
#: account, and is absent -- never blank -- when it named nobody. Reached with
#: ``getattr`` and a default rather than plain attribute access, because
#: Starlette's ``state`` raises ``AttributeError`` for a key nothing set, and
#: "nothing set" is the ordinary owner-less case.
_OWNER_STATE_ATTR = OWNER_STATE_KEY

#: The body field a start names the displayed queue by.
_QUEUE_UID_FIELD = "expected_plan_queue_uid"

#: The 400 body for a start that names no queue.
MISSING_QUEUE_UID_BODY: dict[str, str] = {
    "detail": (
        f"{_QUEUE_UID_FIELD} is required: Start must name the queue the panel "
        "displayed (the plan_queue_uid of the last queue frame). Nothing was started."
    )
}

logger = logging.getLogger("osprey.interfaces.bluesky_web.queue_relay")


def _resolve_token_or_none(lane: str | None = None) -> str | None:
    """``resolve_launch_token`` that degrades to "no token" instead of raising.

    The resolver reads the project config on the miss path, so an unreadable or
    absent config raises. Letting that propagate would fail EVERY queue write
    on a config problem -- including ``POST /queue/abort``, the emergency halt,
    which needs no token at all. Omitting the header is the already-documented
    unarmed path: the bridge refuses what needs arming and permits what does
    not, which is the correct answer either way.

    Per lane, because the token is what ARMS a launch and each lane carries
    its own: the caller passes the lane the write is addressed to (already
    held against the sidecar's lane map, so an unknown lane never gets here)
    and the shared resolver answers with THAT lane's token -- env-first
    (``<PREFIX>_LAUNCH_TOKEN``, the compose-injected spelling), never another
    lane's.
    """
    try:
        return resolve_launch_token(lane)
    except Exception:
        logger.warning(
            "could not resolve the bridge launch token; relaying this queue write "
            "without one and letting the bridge answer",
            exc_info=True,
        )
        return None


# The abort is the one queue write whose bridge-side work is a COMPOSITION of
# manager calls, so the shared client's 15s read timeout is far too short for
# it. Worst case, from the bridge's own constants
# (``QueueBackend.__init__``: ``abort_pause_polls=20``,
# ``abort_poll_interval=0.5``) and the queueserver zmq client's per-call recv
# timeout (``bluesky_queueserver_api`` default, 2.0s):
#
#     sleep budget      20 + 20 polls x 0.5s                         = 20s
#     manager calls     1 initial status + 1 initial re_pause
#                       + 20 poll statuses + 19 re_pause re-issues
#                       + 1 queue_get + 1 queue_autostart
#                       + 1 re_abort + 20 settle statuses
#                       + 1 queue_autostart by the route  = 65 round trips
#                       65 x 2.0s                                    = 130s
#     ------------------------------------------------------------------
#     true bound                                                     ~150s
#
# That is the pathological "manager answers, but only just inside its own
# timeout, every time" case; a manager that actually stops answering raises on
# the first call and the abort fails fast. 180s sits ~20% above the bound, so a
# slow-but-answering manager can never make this relay report the bridge as
# unreachable (502) while the bridge is mid-abort -- a false "bridge is down"
# on the emergency path, which invites exactly the retry race an abort must not
# have. Keep this in step with ``queue_backend.QueueBackend.abort``'s docstring
# and with the same override in the MCP ``stop_run`` tool.
_ABORT_TIMEOUT = httpx.Timeout(180.0, connect=5.0)


async def _forward_write(
    request: Request,
    method: str,
    path: str,
    *,
    timeout: httpx.Timeout | None = None,
) -> JSONResponse:
    """Relay ``method path`` onto the bridge and return its body/status verbatim.

    ``path`` must already be a properly-escaped bridge-relative path (path
    segments taken from the incoming request are quoted by the caller). The
    incoming request's raw body is forwarded byte-for-byte, never
    re-serialized, and its query params are forwarded unchanged.

    The forwarded header set is built from scratch: exactly the body's
    content-type (only when there IS a body -- an empty body must reach the
    bridge as "no body", not as an empty JSON document), the in-process launch
    token when one resolves, and the owner the gate minted when it named one.
    Nothing from the incoming request's headers is proxied, which is what makes
    a browser-supplied ``X-Launch-Token`` or ``X-Osprey-Owner`` unusable rather
    than merely discouraged.

    ``timeout`` overrides the shared client's default for this one request, the
    way ``queue_events`` does for the SSE stream. Only the abort needs it; every
    other queue write is a single manager call and keeps the shared 15s.

    The optional :data:`~osprey.interfaces.bluesky_web.read_proxy.LANE_QUERY_PARAM`
    names which PLAN LANE's bridge the write is addressed to, exactly as it
    does on every read: consumed here (the bridge has no parameter by that
    name), resolved through the read proxy's own resolver, and answered with
    the read proxy's 404 for a lane this deployment does not render -- never
    relayed to another lane's bridge, because a write armed against the wrong
    machine is the failure the lane axis exists to prevent. The launch token
    is then THAT lane's token: URL and credential travel as one decision, so
    the request can never reach one lane's bridge carrying another lane's
    arming proof. This refusal is addressing, not policy -- which writes need
    arming, and whether this one is permitted, stays entirely the bridge's.
    """
    client: httpx.AsyncClient = request.app.state.client

    # `or None`: an empty `?lane=` names no lane at all, exactly as the read
    # proxy reads it -- see `_forward_get`.
    lane = request.query_params.get(LANE_QUERY_PARAM) or None
    bridge_url = resolve_lane_bridge_url(request, lane)
    if bridge_url is None:
        return JSONResponse(content=UNKNOWN_LANE_BODY, status_code=404)

    content = await request.body()
    headers: dict[str, str] = {}
    if content:
        headers["content-type"] = request.headers.get("content-type", "application/json")
    token = _resolve_token_or_none(lane)
    if token:
        headers[_LAUNCH_TOKEN_HEADER] = token
    # Minted from the credential the gate matched, never proxied: see the
    # module docstring for why the reader's allowlist guards the minting site
    # too, and why a refused name costs an attribution rather than the request.
    owner = owner_from_header(getattr(request.state, _OWNER_STATE_ATTR, None))
    if owner:
        headers[OWNER_HEADER] = owner

    # Passed through only when set: httpx reads an explicit ``timeout=None`` as
    # "no timeout at all", not as "use the client's default".
    overrides: dict[str, Any] = {} if timeout is None else {"timeout": timeout}

    try:
        response = await client.request(
            method,
            f"{bridge_url}{path}",
            params=forwarded_query_params(request),
            content=content or None,
            headers=headers,
            **overrides,
        )
    except httpx.RequestError:
        return JSONResponse(content=UNREACHABLE_BODY, status_code=502)

    return JSONResponse(content=safe_json(response), status_code=response.status_code)


@router.get("/queue")
async def get_queue(request: Request) -> JSONResponse:
    """Relay the queue snapshot: status summary, pending items, running item."""
    return await _forward_get(request, "/queue")


@router.get("/queue/removals")
async def get_queue_removals(request: Request) -> JSONResponse:
    """Relay the bridge's record of withdrawn queue work, newest first.

    A read like every other read here: no launch token, no owner header, body
    and status relayed verbatim. The names in the response were minted by the
    bridge from what the auth gate matched, so nothing about who sees this list
    is decided in this module — a viewer who may read the queue may read what
    has left it.
    """
    return await _forward_get(request, "/queue/removals")


@router.post("/queue/items")
async def add_queue_item(request: Request) -> JSONResponse:
    """Relay an enqueue of the shared draft at a pinned revision.

    The enqueued plan comes from the bridge's own draft snapshot at the
    revision this body pins; nothing here reads or reshapes it. A capability
    refusal (browse-only deployment), a stale revision, or an unvalidated
    session plan is the bridge's 409/503 body, relayed intact.
    """
    return await _forward_write(request, "POST", "/queue/items")


@router.post("/queue/items/{uid}/move")
async def move_queue_item(request: Request, uid: str) -> JSONResponse:
    """Relay a reorder of one queued item."""
    return await _forward_write(request, "POST", f"/queue/items/{quote(uid, safe='')}/move")


@router.delete("/queue/items")
async def clear_queue_items(request: Request) -> JSONResponse:
    """Drop every pending item. Ungated on the bridge: it arms nothing."""
    return await _forward_write(request, "DELETE", "/queue/items")


@router.delete("/queue/items/{uid}")
async def remove_queue_item(request: Request, uid: str) -> JSONResponse:
    """Relay a removal of one queued item."""
    return await _forward_write(request, "DELETE", f"/queue/items/{quote(uid, safe='')}")


@router.delete("/history")
async def clear_history(request: Request) -> JSONResponse:
    """Drop every completed run from the manager's history. Ungated on the bridge."""
    return await _forward_write(request, "DELETE", "/history")


@router.delete("/runs/{run_id}")
async def remove_run(request: Request, run_id: str) -> JSONResponse:
    """Relay a removal of one finished run from OSPREY's history view.

    The bridge's 404 (unknown run) and 409 (``run_not_finished``: still
    pending or running) bodies are relayed intact.
    """
    return await _forward_write(request, "DELETE", f"/runs/{quote(run_id, safe='')}")


def _names_a_queue(content: bytes) -> bool:
    """Whether a start's raw body carries a usable queue uid."""
    try:
        body = json.loads(content)
    except ValueError:
        return False
    uid = body.get(_QUEUE_UID_FIELD) if isinstance(body, dict) else None
    return isinstance(uid, str) and uid != ""


@router.post("/queue/start")
async def start_queue(request: Request) -> JSONResponse:
    """Relay a queue start -- the bridge's arming action.

    400 without calling the bridge when the body names no queue. The sidecar
    never reads a uid itself, so a start covers the list the operator read; the
    bridge answers 409 when the queue has moved since.

    The resolved launch token rides along; whether it is accepted, and what a
    rejection looks like, is entirely the bridge's answer (``503``
    ``launch_token_required`` unarmed, ``403`` ``launch_token_invalid`` on a
    mismatch), relayed here
    with its body intact.
    """
    if not _names_a_queue(await request.body()):
        return JSONResponse(content=MISSING_QUEUE_UID_BODY, status_code=400)
    return await _forward_write(request, "POST", "/queue/start")


@router.post("/queue/stop")
async def stop_queue(request: Request) -> JSONResponse:
    """Relay a queue stop, including the token-gated ``cancel: true`` withdrawal.

    The sidecar does not read ``cancel`` -- the bridge's asymmetry (a plain
    stop is ungated, withdrawing a pending stop is an arming action) is the
    bridge's to enforce.
    """
    return await _forward_write(request, "POST", "/queue/stop")


@router.post("/queue/abort")
async def abort_running_plan(request: Request) -> JSONResponse:
    """Relay the emergency abort of the plan already in motion.

    The bridge gates this on nothing at all, and neither does the sidecar: the
    resolved token rides along like every other queue write (see the module
    docstring for why there is no per-route exception here) and the bridge
    ignores it. Every outcome is the bridge's -- the 409 ``nothing_running``,
    the 503 ``abort_pause_timeout`` that says plainly nothing was aborted, and
    the success body -- relayed with body and status untouched.

    The one thing this route does NOT share with its siblings is the read
    timeout: the bridge composes an abort out of many manager calls, so this
    request carries ``_ABORT_TIMEOUT`` (see its derivation above) instead of the
    shared client's 15s. Under the shared default a slow-but-answering manager
    would trip a 502 "bridge unreachable" while the bridge was still aborting.
    """
    return await _forward_write(request, "POST", "/queue/abort", timeout=_ABORT_TIMEOUT)


@router.get("/queue/events")
async def queue_events(request: Request) -> Response:
    """Relay the bridge's ``/queue/events`` SSE stream to the browser.

    The browser never talks to the bridge directly -- this sidecar is the sole
    hop. Uses a per-request ``httpx.Timeout(None, connect=5.0)`` to disable the
    shared client's 15s default read timeout, since the stream idles between
    the bridge's ~15s heartbeat comment frames. Mirrors
    ``draft_relay.draft_events``; a buffering relay would defeat the stream.

    Takes the lane parameter exactly as the writes do: a queue stream labelled
    with the wrong machine is the same wrong-machine confusion as a write to
    it, so an unknown lane is the read proxy's 404, never the other lane's
    stream.
    """
    client: httpx.AsyncClient = request.app.state.client

    lane = request.query_params.get(LANE_QUERY_PARAM) or None
    bridge_url = resolve_lane_bridge_url(request, lane)
    if bridge_url is None:
        return JSONResponse(content=UNKNOWN_LANE_BODY, status_code=404)

    try:
        upstream = await client.send(
            client.build_request(
                "GET",
                f"{bridge_url}/queue/events",
                timeout=httpx.Timeout(None, connect=5.0),
            ),
            stream=True,
        )
    except httpx.RequestError:
        return JSONResponse(content=UNREACHABLE_BODY, status_code=502)

    async def _stream() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()

    resp_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP}

    return StreamingResponse(
        _stream(),
        status_code=upstream.status_code,
        headers=resp_headers,
        media_type="text/event-stream",
    )
