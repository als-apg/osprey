"""The Bluesky bridge's FastAPI app: the HTTP surface in front of the queue.

Two processes, one machine: this app runs in a separate container from
OSPREY's own venv, reachable only over HTTP plus the ``X-Launch-Token``
header.

The bridge does not run plans. Execution belongs to the queueserver worker
(``qserver_startup.py``), which owns the RunEngine and every device; this
process composes and validates plans, enqueues them through ``queue.py``,
projects the manager's own item state back out as run records (``runs.py``),
and serves the data the document plane buffers. That division is what keeps
this module import-clean of bluesky/ophyd/tiled (``_BRIDGE_ONLY_MODULES``) —
there is no in-process runner left to import them for.

The direct-execute routes that predate the queue (``POST /runs``,
``POST /runs/{id}/launch``, ``POST /draft/run``, ``POST /runs/{id}/stop``)
still answer, with a single machine-readable ``use_the_queue`` refusal naming
the route that replaced each of them — a removed route would 404 and tell a
caller nothing about where its capability went.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING, Any, Literal, NamedTuple
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import ValidationError

from . import analysis, document_plane, draft, figure_cache, live_rows, queue, runs
from .figure import (
    DEFAULT_MAX_POINTS,
    REASON_NO_RENDER,
    REASON_PARAMS_MISMATCH,
    REASON_PLAN_IDENTITY_UNAVAILABLE,
    REASON_RENDER_FAILED,
    REASON_RENDER_NOT_SUPPORTED_FOR_SESSION_PLANS,
    REASON_SOURCE_UNAVAILABLE,
    BarsMark,
    Figure,
    LinesMark,
    Point,
    RowWindow,
    Series,
    bind_units,
    decimate,
    default_figure,
    rows_from_columnar,
)
from .history_removals import removed_runs
from .live_rows import RunSnapshot
from .models import (
    PlanSessionWriteRequest,
    PlanValidateRequest,
)
from .plan_fields import (
    DEVICE_KINDS,
    MOVABLE_ROLE,
    READABLE_ROLE,
    TRIGGERED_ROLE,
    collect_channels,
    resolve_plan_args,
)
from .plan_metadata import extract_plan_name_from_source
from .plan_types import PlanSpec, Provenance
from .plan_validation import described_devices, hash_plan_body, validate_plan
from .queue_backend import (
    IDLE_MANAGER_STATE,
    PLAN_META_KEY,
    REASON_AMBIGUOUS_TABLE,
    REASON_EXPORT_FAILED,
    REASON_NOTHING_STORED,
    REASON_RUN_NOT_FINISHED,
    REASON_TILED_NOT_CONFIGURED,
    REASON_TILED_UNAVAILABLE,
    REASON_UNKNOWN_RUN,
    REASON_UNSUPPORTED_FORMAT,
    REASON_USE_THE_QUEUE,
    REFUSAL_REASONS,
    QueueBackend,
    QueueBackendError,
    run_id_of,
)
from .refusals import refusal
from .session_dir import resolve_session_plan_dir
from .session_upload import get_session_uploader, upload_after_validation
from .validation import _assert_limits_readable_if_writable
from .validation_record import validation_records

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger("osprey.services.bluesky_bridge.app")

# Root package names this module — and therefore the bridge's import path —
# must never pull in. The bluesky stack lives in the queueserver worker's
# process, not here; `test_app_import_clean.py` enforces the boundary by
# importing this app in a subprocess and checking `sys.modules`.
#
# `bluesky_tiled_plugins` is named on its own rather than left to the fact that
# it imports `tiled` transitively: the guard has to fail when *this* module
# grows an eager import of it, not only for as long as the plugin keeps a
# top-level `tiled` import of its own.
_BRIDGE_ONLY_MODULES = {"bluesky", "bluesky_tiled_plugins", "ophyd", "ophyd_async", "tiled"}

# The durable catalog the worker's `TiledWriter` persists runs into; read here
# only to serve `GET /runs/{id}/data` once a run's live buffer is gone. The
# worker names the same two variables for its writing half
# (`qserver_startup.py`) — the two halves are wired by the compose spec, which
# is the one place both are set.
_TILED_URI_ENV = "BLUESKY_TILED_URI"
_TILED_API_KEY_ENV = "BLUESKY_TILED_API_KEY"


def _use_the_queue(detail: str) -> HTTPException:
    """The machine-readable refusal a retired direct-execute route raises.

    One code for every retired route: the answer is always "this capability
    belongs to the queue", and the per-route sentence in ``detail`` says which
    route owns it. Made by `refusal`, like every queue refusal, so a caller
    branches on ``detail.code`` uniformly rather than special-casing these
    routes. 410 Gone, not 404: the route is still here and still answering —
    what is gone is the in-process execution behind it.
    """
    return refusal(REASON_USE_THE_QUEUE, detail)


# The bridge's single `QueueBackend` — one queueserver client handle for the
# whole process, built lazily on first use so no route ever constructs its own.
# `None` until then; on a browse-only deployment the backend it builds holds no
# manager at all (`QSERVER_ZMQ_CONTROL_ADDRESS` unset).
_queue_backend: QueueBackend | None = None


def get_queue_backend() -> QueueBackend:
    """The bridge's single `QueueBackend`, built from the compose env on first use.

    Every route that speaks to the queue server comes through here, so the
    process holds exactly one 0MQ handle. `QueueBackend` is built from the
    compose environment on the first call.
    """
    global _queue_backend
    if _queue_backend is None:
        _queue_backend = QueueBackend.from_env()
    return _queue_backend


def set_queue_backend(backend: QueueBackend | None) -> None:
    """Override the backend `get_queue_backend` returns.

    Passing `None` clears it, so the next `get_queue_backend()` rebuilds from
    the environment as it stands then.
    """
    global _queue_backend
    _queue_backend = backend


async def _open_environment_at_startup() -> None:
    """Bring the qserver worker environment up at startup, off the serve path.

    Environment ownership is the bridge's: on a deployment whose capability
    says it can execute, `ensure_environment`
    opens the worker (bounded retry — device connect can take tens of
    seconds, which is why this runs as a background task rather than blocking
    readiness); on a browse-only deployment it opens nothing, and a closed
    environment is the healthy steady state. Failures are logged, never
    fatal: the start route re-runs `ensure_environment_for_execute` on every
    armed start, so a slow or failed startup open self-heals there.

    Opening the environment builds the worker namespace from the startup
    module, which knows nothing about session plans — so every open is also
    the moment the validated session set has to go back in. `sync_namespace`
    (`session_upload.py`) re-uploads whatever is missing; it is idempotent,
    and a no-op when the environment stayed closed or nothing is validated
    (the normal shape of a fresh start, where the in-memory validation
    records are empty anyway).

    Whether the environment was closed is read before the open: that is how a
    manager that has just started is told from one that kept running, which
    `_apply_queue_autostart_posture` needs to know.
    """
    from .queue_backend import QueueBackendError

    try:
        backend = get_queue_backend()
        found_closed = await _finds_environment_closed(backend)
        opened = await backend.ensure_environment()
        await get_session_uploader().sync_namespace()
        await _apply_queue_autostart_posture(
            environment_open=opened, opened_here=opened and found_closed
        )
    except QueueBackendError as exc:
        logger.warning("worker environment did not open at startup: %s", exc)
    except Exception:
        logger.exception("startup environment open failed unexpectedly")


async def _finds_environment_closed(backend: QueueBackend) -> bool:
    """Whether the manager says it has no worker environment for this bridge to open.

    False when it does not say or does not answer, and for an external worker,
    whose environment this bridge never opens.
    """
    if backend.external_worker:
        return False
    try:
        status = await backend.status(reload=True)
    except QueueBackendError:
        return False
    return status.get("worker_environment_exists") is False


def queue_autostart_configured() -> bool:
    """Whether config.yml says this deployment's queue runs by default.

    ``bluesky.queue_autostart`` (default off). On, the bridge arms an empty
    queue when it opens the worker environment at startup, so a plan added to
    it runs without a separate Start; a halt (Stop, Abort) disarms it until the
    next Start, and a restart never starts a queue that has plans in it. Off,
    the queue comes up stopped and every drain begins with a Start. Only a
    literal ``True`` counts — an unreadable config is "off", the direction that
    starts nothing.
    """
    # The same resolution as every other config read in this process
    # (`qserver_startup.worker_writes_enabled`): the deployed ``CONFIG_FILE``
    # first, then ``config.yml`` in the working directory.
    from osprey_connectors.config import get_config_value

    try:
        section = get_config_value("bluesky", {})
    except Exception:  # config trouble must not become an armed queue
        return False
    return isinstance(section, dict) and section.get("queue_autostart") is True


async def _apply_queue_autostart_posture(*, environment_open: bool, opened_here: bool) -> None:
    """Apply the configured autostart posture without starting a queued plan.

    Off is always sent: a manager that outlived the bridge keeps its flag, and
    a deployment reconfigured from "runs by default" to "starts on request"
    must not carry the old posture forward.

    On is sent only to an idle manager with an empty queue whose worker
    environment this start opened. A manager that kept running knows about each
    Stop, Abort and failed plan, so its own flag stands. A manager process that
    has just started has lost its flag (it always comes up disarmed) but not
    the queue, and nobody has decided that the plans in it may run now. In
    every other case nothing is sent: an explicit "off" would end a drain that
    outlived the bridge.

    The arming lock keeps an add out between the read and the arming. An add to
    a stopped queue needs no launch token, because its plan waits for a Start.

    Arming is skipped when the environment did not open — autostart drains only
    with an open environment anyway, and an armed flag over a closed
    environment would read as "ready" on the panel while nothing could run.
    """
    backend = get_queue_backend()
    if not queue_autostart_configured():
        await backend.autostart(False)
        logger.info("queue autostart disabled (bluesky.queue_autostart)")
        return
    if not environment_open:
        logger.info(
            "bluesky.queue_autostart is on, but the worker environment is closed; not arming"
        )
        return
    async with queue._arming_lock:
        status = await backend.status(reload=True)
        queued = status.get("items_in_queue")
        state = status.get("manager_state")
        if opened_here and queued == 0 and state == IDLE_MANAGER_STATE:
            await backend.autostart(True)
            logger.info("queue autostart enabled (bluesky.queue_autostart)")
            return
    logger.info(
        "bluesky.queue_autostart is on, but a start arms only a new, idle and empty queue; "
        "not arming (environment opened by this start: %s, manager state: %s, "
        "items in queue: %s). The manager's autostart flag stays %s",
        opened_here,
        state,
        queued,
        status.get("queue_autostart_enabled"),
    )


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Bring up the process-wide plumbing the bridge owns, and tear it down once.

    Three things, none of which involves running a plan (execution belongs to
    the queueserver worker):

    - The write-safety startup guard. `_assert_limits_readable_if_writable`
      fail-OPEN refuses startup (raises) only if writes are enabled, limits
      checking is enabled, and the limits database can't be read — every other
      combination, including writes disabled entirely, starts normally. It runs
      unconditionally here, never behind a device-wiring flag such as
      `BLUESKY_DEVICES_FILE`: the posture it guards against is a property of
      the project config, not of whether this deployment wires up any devices
      at all, and a gated guard leaves whole classes of deployment unchecked.
      Alongside it, `queue.device_page_size()` and the two `live_rows` caps are
      parsed once so a malformed `BLUESKY_DEVICE_PAGE_SIZE`,
      `BLUESKY_LIVE_MAX_RUNS` or `BLUESKY_LIVE_MAX_BYTES_PER_RUN` fails the boot
      instead of the first request.
    - The document plane: the 0MQ proxy the queueserver's Publisher connects
      to, and the dispatcher that turns that stream into live rows.
      Unconfigured is a no-op; see `document_plane.start_from_env`.
    - The worker environment, opened in the background, and the queue
      plumbing's single teardown.
    """
    from osprey_connectors.logger import configure_logging

    # The bridge is launched as `uvicorn ...:app`, so it passes through no
    # Osprey entry point. Configuring here — on serve, never on import — keeps
    # the startup breadcrumbs below visible in `docker logs` without turning
    # importing this module into a logging side effect.
    configure_logging()

    # The one startup posture the bridge refuses to come up in (writable +
    # limits checking on + an unreadable limits database), before anything
    # else is brought up.
    _assert_limits_readable_if_writable()

    # A malformed device page size is a boot-time refusal too: the number is
    # read per request downstream, so parsing it once here turns a bad env var
    # into a failed start rather than a surprise 500 on the first caller.
    queue.device_page_size()

    # The live-row buffer caps, for the same reason and one more: the recorder
    # that reads them handles every document inside a try/except, so a bad
    # value there would silently drop every run buffer instead of announcing
    # itself. Parsing both here makes an unusable value fail the start.
    live_rows.max_runs()
    live_rows.max_bytes_per_run()

    # The document plane's 0MQ proxy — the binding element the queueserver's
    # Publisher connects to, and the RemoteDispatcher that turns that stream
    # back into live rows. Unconfigured is a no-op; see
    # `document_plane.start_from_env`.
    document_plane.start_from_env()

    # Environment ownership — kick the startup open in the
    # background (never blocking readiness) and tear the queue plumbing down
    # exactly once on shutdown. Only when no backend was injected before
    # startup: a pre-set backend means a test (or bespoke deploy wiring) owns
    # the backend's whole lifecycle — environment AND close — and an
    # unasked-for probe or a shutdown close() of another owner's handle would
    # be interference, not help. In production nothing runs before the
    # lifespan, so the backend is always un-built here, the open always
    # happens, and whatever `get_queue_backend()` lazily builds while serving
    # is this lifespan's to close.
    backend_injected_before_startup = _queue_backend is not None
    env_open_task: asyncio.Task[None] | None = None
    if not backend_injected_before_startup:
        env_open_task = asyncio.create_task(_open_environment_at_startup())

    yield

    if env_open_task is not None:
        env_open_task.cancel()
        with suppress(asyncio.CancelledError):
            await env_open_task
    await queue.shutdown()
    document_plane.shutdown()
    if _queue_backend is not None and not backend_injected_before_startup:
        await _queue_backend.close()
        set_queue_backend(None)


app = FastAPI(title="OSPREY Bluesky Bridge", lifespan=_lifespan)

# The shared plan draft's routes (`GET`/`PATCH`/`DELETE /draft`, `GET
# /draft/events`) live in their own self-contained module — state, lock, and
# SSE broadcaster all belong together, and don't need anything else this
# module owns. First `include_router` precedent in this app; every other
# route here is still an inline `@app.<verb>`. `POST /draft/run` is NOT part
# of that router: it is one of the retired direct-execute routes this module
# answers with a `use_the_queue` refusal, below.
app.include_router(draft.router)

# The queue surface (`GET /queue`, `POST /queue/items`, move/remove, token-
# gated `POST /queue/start`, `POST /queue/stop`, `GET /queue/events` SSE,
# `GET /queue/removals`) is
# its own self-contained module for the same reason the draft is: its arming
# lock, SSE poller, and last-status cache belong together. It reaches back
# into this module only through `get_queue_backend()`, the process's single
# backend accessor.
app.include_router(queue.router)


async def _capability_dict() -> dict[str, Any]:
    """This deployment's capability record as the JSON object `/health` publishes.

    `QueueBackend.capability` is already fail-closed for every situation it can
    name — an unreadable project config, a connector that cannot drive Channel
    Access, an unconfigured manager, an unanswering one — each with its own
    reason code. This wrapper covers the remainder: if building the backend or
    asking it raises anything at all, the answer is still "no", reported as
    ``manager_unreachable``, which is precisely what that code means here (the
    bridge could not confirm a working queue server). The underlying error goes
    in ``detail`` so the operator sees the real cause rather than a shrug, and
    the route still answers 200 — the container healthcheck must not go red
    over a capability probe. The lane identity is still knowable here: it comes
    from render-time facts (`resolve_lane_identity`, which never raises), not
    from the probe that just failed.
    """
    from .queue_backend import (
        REASON_MANAGER_UNREACHABLE,
        Capability,
        resolve_lane_connector_type,
        resolve_lane_identity,
    )

    try:
        return (await get_queue_backend().capability()).to_dict()
    except Exception as exc:
        logger.warning("capability probe failed; reporting cannot-execute: %s", exc)
        lane, lane_target = resolve_lane_identity()
        return Capability(
            can_execute=False,
            reason=REASON_MANAGER_UNREACHABLE,
            detail=f"The bridge could not determine whether plans can execute: {exc}",
            lane=lane,
            lane_target=lane_target,
            lane_degraded=resolve_lane_connector_type()[1],
        ).to_dict()


@app.get("/health")
async def health() -> dict:
    """Liveness, plus whether this deployment can actually execute plans.

    The capability record rides on the existing status surface rather than a
    route of its own, so no consumer has to learn a second endpoint to find out
    what the bridge in front of it can do:

    ``{"status": "ok", "capability": {"can_execute", "reason", "detail",
    "lane", "lane_target", "lane_degraded", "retryable", "worker_open",
    "worker_error"}}``

    ``can_execute`` is the answer; ``reason`` is one of the machine-readable
    ``REASON_*`` codes in `queue_backend.py`, which panels and MCP tools branch
    on; ``detail`` is the operator-facing sentence, and for a browse-only mock
    deployment it names the exact command that flips it. ``retryable`` is true
    only when asking again can help. ``lane`` and
    ``lane_target`` say which plan lane answered and which control target it
    serves — render-time facts, identical before and after a session switch,
    which the host is what composes against the session's own target.
    ``lane_degraded`` is null unless the lane's declared target resolves to no
    connector type here, in which case it names what its worker was built as
    instead. ``worker_open`` says whether the worker environment is open now,
    and ``worker_error`` why the last attempt to open it failed.
    ``status: "ok"`` means
    only that this process is up — it is deliberately independent of
    ``can_execute``, because a browse-only deployment is a healthy deployment.
    """
    return {"status": "ok", "capability": await _capability_dict()}


async def _manager_view() -> tuple[Any, list[Any], list[Any]]:
    """The three manager documents every run record is projected from.

    Fetched together so one route answer is one consistent picture: the running
    item, the pending queue, and the history. `runs.py` does the projection —
    this function is only the I/O, plus the one OSPREY-side edit to the
    history: entries an operator removed (`DELETE /runs/{id}`) are dropped
    here, so every reader of the runs surface sees the same list.
    """
    backend = get_queue_backend()
    queue_state = await backend.items()
    history = await backend.history()
    history_items = list(history.get("items") or [])
    removed = removed_runs()
    removed.prune(run_id_of(item) for item in history_items if isinstance(item, dict))
    if len(removed):
        history_items = [
            item
            for item in history_items
            if not (isinstance(item, dict) and run_id_of(item) in removed)
        ]
    return (
        queue_state.get("running_item"),
        list(queue_state.get("items") or []),
        history_items,
    )


@app.post("/runs")
def create_run() -> dict:
    """Retired: the bridge mints no launch intent of its own.

    Minting a run id here and launching it in a second call would leave an
    intermediate state nothing owns. Both halves belong to `POST /queue/items`,
    which mints the id AND enqueues in one armed, race-checked step.
    """
    raise _use_the_queue(
        "The bridge no longer records launch intents separately from execution. "
        "Enqueue the draft with POST /queue/items, which mints the run id and "
        "returns it."
    )


@app.get("/runs")
async def list_runs(limit: int = 20) -> list[dict]:
    """Runs OSPREY has enqueued, most relevant first: running, pending, then history.

    Derived live from the queue server rather than from any state this process
    keeps, so the answer survives a bridge restart and cannot drift from what
    the manager is actually holding. Items enqueued out-of-band carry no OSPREY
    run id and are absent here; `GET /queue` shows the manager's queue whole.
    """
    try:
        running_item, queue_items, history_items = await _manager_view()
    except QueueBackendError as exc:
        # The queue surface owns this mapping; duplicating it here is exactly
        # how two halves of one wire contract drift apart.
        raise queue._http_error(exc) from exc
    return runs.list_records(
        running_item=running_item,
        queue_items=queue_items,
        history_items=history_items,
        limit=limit,
    )


@app.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict:
    """One run's record, including its plan name and the params it was enqueued with.

    404 when the manager knows no such run — which is also the honest answer
    for a run whose history the manager has since rotated away. Note that
    `GET /runs/{id}/data` can still serve a run this route 404s: run *data* is
    durable in Tiled long after the manager has forgotten the item.
    """
    try:
        running_item, queue_items, history_items = await _manager_view()
    except QueueBackendError as exc:
        raise queue._http_error(exc) from exc
    record = runs.find_record(
        run_id,
        running_item=running_item,
        queue_items=queue_items,
        history_items=history_items,
    )
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown run {run_id!r}")
    return record


@app.delete("/runs/{run_id}")
async def remove_run(run_id: str) -> dict:
    """Remove one completed run from OSPREY's history view. Ungated: arms nothing.

    Only a run that has finished (completed, stopped, error) can be removed
    here: a pending one is withdrawn with `DELETE /queue/items/{uid}` and a
    running one is halted with `POST /queue/abort`, so those answer 409 and
    name the route. The manager keeps its own history entry and Tiled keeps
    the data; what changes is that the runs surface — `GET /runs`, this id's
    `GET /runs/{id}`, and everything reading them — no longer reports it. See
    `history_removals.py` for why this is recorded on the OSPREY side.
    """
    try:
        running_item, queue_items, history_items = await _manager_view()
    except QueueBackendError as exc:
        raise queue._http_error(exc) from exc
    record = runs.find_record(
        run_id,
        running_item=running_item,
        queue_items=queue_items,
        history_items=history_items,
    )
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown run {run_id!r}")
    if record["status"] in (runs.STATUS_PENDING, runs.STATUS_RUNNING):
        instead = (
            "DELETE /queue/items/{uid}"
            if record["status"] == runs.STATUS_PENDING
            else "POST /queue/abort"
        )
        raise refusal(
            REASON_RUN_NOT_FINISHED,
            f"Run {run_id!r} is {record['status']}; only a finished run "
            f"can be removed from history. Use {instead}.",
            status=record["status"],
        )
    removed_runs().add(run_id)
    queue._notify_change()
    return {"removed": True, "id": run_id}


@app.post("/runs/{run_id}/launch")
def launch_run(run_id: str) -> dict:  # noqa: ARG001 - route path parameter names the run in the URL
    """Retired: launching a pre-minted run in-process is gone.

    Execution is the queueserver worker's, and the only way into it is the
    queue: `POST /queue/items` (enqueue) plus the token-gated `POST
    /queue/start` (arm and drain).
    """
    raise _use_the_queue(
        "Plans now execute in the queue server, not in the bridge. Enqueue the "
        "draft with POST /queue/items, then arm the queue with POST /queue/start."
    )


@app.post("/draft/run")
def launch_draft_run() -> dict:
    """Retired: launching the shared draft directly is gone.

    `POST /queue/items` carries every guarantee a direct launch would — the
    pinned `draft_revision` and the reservation that stops two callers racing
    the same revision onto hardware — while putting the plan in a durable,
    serialized queue instead of a thread in this process. The launch
    token still gates every enqueue that can actually start something: one onto
    a draining queue, or onto a queue armed to autostart.
    """
    raise _use_the_queue(
        "The shared draft is no longer launched directly. Enqueue it with "
        "POST /queue/items (same pinned draft_revision and launch token), then "
        "arm the queue with POST /queue/start."
    )


@app.post("/runs/{run_id}/stop")
def stop_run(run_id: str) -> dict:  # noqa: ARG001 - route path parameter names the run in the URL
    """Retired: stopping is a queue operation.

    This route can only stop a plan running inside the bridge process, and none
    do. Which of the two queue operations a caller wants depends on what they
    need stopped: `POST /queue/stop` halts the queue AFTER
    the running item finishes, and `POST /queue/abort` aborts the item already
    in motion. Neither is token-gated, on the same principle — halting is
    always allowed.
    """
    raise _use_the_queue(
        "Plans run in the queue server, not in the bridge. Halt the queue after the "
        "running item with POST /queue/stop, or abort the running plan now with "
        "POST /queue/abort."
    )


@app.get("/plans")
async def list_plans() -> list:
    """Registered plans: the set this deployment's manager can actually run.

    Two sources, exclusive by worker ownership:

    - **Own worker** (the default): `plan_loader.get_facility_plans()`'s
      trust-resolved set — a layered directory scan
      (`shipped`/`preset`/`facility`/`session`) plus the legacy single-module
      facility-injection contract, merged fail-closed by trust tier (see that
      module's docstring). The worker's namespace is built from the same
      loader, so the catalog and the runnable set are one list.
    - **External worker** (`BLUESKY_EXTERNAL_WORKER`): the manager's own
      ``plans_allowed``. The facility's startup profile — not this
      deployment's plan directories — decides what runs there, so serving the
      local scan would advertise plans the manager refuses on every enqueue.
      Entries are mapped to the same dict shape (`name`/`description`/
      `schema`/`metadata`/`provenance`); the schema is derived from the
      manager's parameter descriptions (names, defaults, and per-parameter
      docs — upstream describes parameters, it does not publish a typed
      model), and provenance is ``"facility"``: the facility authored them.
      An unreachable manager yields an empty list rather than the local scan —
      a wrong catalog is worse than a missing one.

    Each own-worker entry (`PlanSpec.to_dict()`) carries `metadata` (the
    plan's authoring-declared `PLAN_METADATA`, or `None` if it doesn't author
    one) and `provenance` (its loader-assigned trust tier) alongside
    `name`/`description`/`schema` — see `plan_types.py`.
    """
    backend = get_queue_backend()
    if getattr(backend, "external_worker", False):
        from .queue_backend import QueueBackendError

        try:
            return await backend.external_plan_catalog()
        except QueueBackendError as exc:
            logger.warning("external plan catalog unavailable: %s", exc)
            return []

    from .plan_loader import get_facility_plans

    return [spec.to_dict() for spec in get_facility_plans().plans.values()]


# The per-device keys `GET /devices` republishes from the manager's own device
# description: three protocol flags, whether a device can be driven as a
# setpoint or only read as a readback. Absent keys stay absent rather than
# defaulting to False: "the manager did not say" is not "no". Beside them an
# entry states `kind`, what a plan does to the device, read from the manager's
# `classname` through `plan_fields.DEVICE_KINDS`, and a detector's `records`,
# the columns its run records, from the worker (`describe_devices`). The rest
# of the manager's description (`module`, the component tree) is
# worker-internal detail nothing can be done with from outside the worker.
_DEVICE_FLAG_KEYS = ("is_movable", "is_readable", "is_flyable")


def _device_entry(name: str, description: Any) -> dict[str, Any]:
    """One `GET /devices` entry: the name, whichever flags the manager gave it,
    and its ``kind`` when its class has one."""
    if not isinstance(description, dict):
        return {"name": name}
    entry = {
        "name": name,
        **{key: description[key] for key in _DEVICE_FLAG_KEYS if key in description},
    }
    classname = description.get("classname")
    if isinstance(classname, str) and classname in DEVICE_KINDS:
        entry["kind"] = DEVICE_KINDS[classname]
    return entry


async def _with_records(entries: list[dict[str, Any]]) -> str | None:
    """Give each detector entry its ``records``, read with one worker call;
    the sentence naming those the worker did not describe, or ``None``."""
    detectors = [entry for entry in entries if entry.get("kind") == "detector"]
    if not detectors:
        return None
    described = described_devices(await _describe_devices([entry["name"] for entry in detectors]))
    missing = []
    for entry in detectors:
        if entry["name"] in described:
            entry["records"] = list(described[entry["name"]]["data_keys"])
        else:
            missing.append(entry["name"])
    if not missing:
        return None
    return f"The worker did not state what {', '.join(missing)} records."


@app.get("/devices")
async def list_devices(
    prefix: str = "",
    limit: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """Devices the queueserver worker built, by the name plans resolve them under.

    The companion of `GET /plans`: a plan's device parameters carry device
    *names* as strings, and this is the set those names must come from. A name
    absent here is a device the worker does not have, and a plan naming it
    fails on the run's first iteration — after an enqueue and a start — so this
    route is what turns picking a device into a lookup rather than a guess.

    The response is `{"devices", "total", "offset", "limit"}`. `devices` is one
    page, sorted by name; `total` is how many names matched *before* the page
    was cut, so a caller can tell "that is all of them" from "there is more".
    Each entry is `{"name", ...}` plus whatever of `is_movable`/`is_readable`/
    `is_flyable` the manager reported for it, which is how a caller tells a
    drivable setpoint from a read-only readback, and `kind`: what a plan does
    to it (`settable`, `readable`, `triggerable` or `detector`), read from the
    class the worker built it from. A detector entry also carries `records`,
    the columns its run records, from one `describe_devices` call over the
    page's detectors; a detector the worker did not describe carries none, and
    the response's `note` names it.

    `prefix` filters by literal, case-sensitive `str.startswith` — device names
    come out of the worker's namespace verbatim, so folding case here would
    invent matches the worker cannot resolve. A prefix nothing starts with is a
    200 with `devices: []` and `total: 0`: an empty set is an answer, not a
    failure to answer.

    `limit` and `offset` are CLAMPED, never rejected — the same posture as
    `runs.list_records` (`runs.py:236-241`), so a nonsensical query returns a
    sane page instead of a 422 an agent has to learn to avoid. `limit` is
    clamped into `1..queue.device_page_size()` (unset means the full page
    size), `offset` up to at least 0, and both are echoed back as the
    EFFECTIVE values used, so the caller reads the bound it actually got rather
    than the one it asked for.

    `total` is recomputed per request against the manager's current answer. A
    `total` that changes between two pages of one walk means the worker rebuilt
    its namespace mid-walk — the pages either side of that are from different
    device sets, and the walk is worth restarting rather than stitching.
    """
    try:
        reply = await get_queue_backend().devices_allowed()
    except QueueBackendError as exc:
        # Same mapping as every other manager-backed read (see `list_runs`).
        raise queue._http_error(exc) from exc
    cap = queue.device_page_size()
    bound = max(1, min(limit if limit is not None else cap, cap))
    start = max(0, offset)
    allowed = reply.get("devices_allowed")
    if not isinstance(allowed, dict):
        # A manager that answered without the map has no devices to report;
        # normalizing keeps the envelope built in exactly one place below.
        allowed = {}
    matches = [
        _device_entry(name, description)
        for name, description in sorted(allowed.items())
        if name.startswith(prefix)
    ]
    page = matches[start : start + bound]
    body: dict[str, Any] = {
        "devices": page,
        "total": len(matches),
        "offset": start,
        "limit": bound,
    }
    note = await _with_records(page)
    if note is not None:
        body["note"] = note
    return body


# ---------------------------------------------------------------------------
# Session-plan authoring + validation
# ---------------------------------------------------------------------------
# A valid Python identifier: the sanitized name doubles as the on-disk file
# stem (`<name>.py`) and the `PLAN_METADATA["name"]` value, so this also rules
# out path traversal (`../`, absolute paths, path separators) in one check.
# Anchored with `\Z`, NOT `$` — `$` matches at end-of-string OR just before a
# single trailing "\n", so `"foo\n"` would otherwise pass this check while
# still not being a valid identifier.
#
# A LEADING UNDERSCORE is excluded, which makes this narrower than "identifier":
# the queueserver manager's permissions forbid `:^_` plans (private names are
# never exposed), so `_foo` would author and upload perfectly well and then be
# permanently unenqueueable — the worker would hold it while `plans_allowed`
# never listed it, and the session-plan gate would refuse it forever with
# "its upload did not land". Refusing the name up front turns a permanent
# mystery refusal into one legible 400 at authoring time.
_PLAN_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*\Z")

# A generous bound well above any real plan name — exists only so an
# absurdly long name fails closed here (400) rather than surfacing as an
# unhandled OSError from `Path.write_text` (some filesystems reject a
# filename this long outright, which would otherwise 500).
_MAX_PLAN_NAME_LENGTH = 100

# Neither `/plans/session` nor `/plans/validate` is gated on
# `BLUESKY_LAUNCH_TOKEN` (`security.py`) — that token authenticates network
# callers to the two launch routes only, and both these routes MUST keep
# working with writes disabled: authoring and validating a plan
# body never touches a device (the validator's stage-3 dry run drives mock
# devices only, in a subprocess with `EPICS_CA_*` neutralized — see
# `plan_validation.py`). Their protection is the bridge's loopback-only bind
# (see the compose template) plus the MCP-side approval hook
# (`registry/mcp.py`'s `write_plan`/`validate_plan` tiers) —
# not a token gate.


def _sanitize_plan_name(name: str) -> str:
    """Validate ``name`` as a safe plan name, or raise 400.

    Enforced as a Python identifier that does not begin with an underscore
    (not merely "no path separators") because the same string is written into
    the generated ``PLAN_METADATA["name"]`` block as a plain literal, used
    verbatim as the on-disk file stem, and — for a session plan — becomes the
    name the queueserver worker exposes, where a leading underscore is
    permanently unenqueueable (see `_PLAN_NAME_RE`).
    Length-checked FIRST, before the regex echoes ``name`` back in the error
    detail — an oversized name fails closed on its length alone rather than
    being quoted in full into an HTTPException detail.
    """
    if len(name) > _MAX_PLAN_NAME_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"invalid plan name: exceeds the {_MAX_PLAN_NAME_LENGTH}-character limit",
        )
    if not _PLAN_NAME_RE.match(name):
        raise HTTPException(
            status_code=400,
            detail=(
                f"invalid plan name {name!r}: must be a valid Python identifier "
                f"that does not begin with an underscore"
            ),
        )
    return name


@app.post("/plans/session")
def write_session_plan(request: PlanSessionWriteRequest) -> dict:
    """Author a session-tier plan file. NEVER imports or execs it.

    Assembles the final file content as ONE string — a generated
    `PLAN_METADATA = {...}` block carrying the three required fields
    (``name``/``description``/``writes``), followed by the author's own
    ``body`` — and writes exactly that string to ``resolve_session_plan_dir()/<name>.py``,
    overwriting any existing file of the same name (a name reused for
    different content is a re-authoring: its hash changes, so any prior
    validation record no longer matches — the file becomes unvalidated again
    until `POST /plans/validate` is called on it, which is the correct
    fail-closed behavior).

    Returns the plan name and `hash_plan_body` of the EXACT bytes written —
    the same bytes `POST /plans/validate` re-reads and hashes, and the same
    bytes the load and enqueue gates re-hash from disk when checking for a
    passing validation record.
    """
    name = _sanitize_plan_name(request.name)
    metadata = {
        "name": name,
        "description": request.description,
        "writes": request.writes,
    }
    final_content = f"PLAN_METADATA = {metadata!r}\n\n{request.body}"

    plan_path = resolve_session_plan_dir() / f"{name}.py"
    plan_path.write_text(final_content, encoding="utf-8")

    return {"name": name, "content_hash": hash_plan_body(final_content)}


@app.get("/plans/session")
def list_session_plans() -> list[dict[str, Any]]:
    """List every authored session-tier plan file, validated or not. Reaches NO hardware.

    `GET /plans` is the registry — the set a caller can resolve and run — and
    it quarantines a session file with no passing validation record by design
    (the load gate in `plan_loader`). That is the right view for every
    consumer that resolves a plan to run it, and the wrong one for a consumer
    that retires plans it did not author: a file whose validation is still in
    flight, or failed, is on disk and invisible to the registry, so a cleanup
    reading the registry would leave it behind to pass validation later. This
    route is the authored set itself, the read counterpart of
    `POST /plans/session` and `DELETE /plans/session/{name}`.

    Scope is exactly one directory, as for the write and delete routes:
    `resolve_session_plan_dir()` and nowhere else, so every name listed is one
    `DELETE /plans/session/{name}` can retire, and no shipped/preset/facility
    plan is ever handed to a caller that deletes what it lists. Ungated for
    the same reason the delete route is: reading a directory touches no device.

    ``validated`` is computed fresh from each file's current content, exactly
    as `GET /plans/{name}/source` computes it, so a re-authored file reports
    unvalidated until its new bytes pass.

    Returns:
        `[{"name", "validated"}]` sorted by name — `name` is the file stem.
    """
    entries: list[dict[str, Any]] = []
    for path in sorted(resolve_session_plan_dir().glob("*.py")):
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        entries.append(
            {
                "name": path.stem,
                "validated": validation_records.has_passing_record(hash_plan_body(content)),
            }
        )
    return entries


def _named_strings(value: Any) -> list[str]:
    """Every string *value* holds, at any depth, once each, in first-seen order."""
    found: dict[str, None] = {}
    stack = [value]
    while stack:
        item = stack.pop(0)
        if isinstance(item, str):
            found.setdefault(item, None)
        elif isinstance(item, Mapping):
            stack[:0] = list(item.values())
        elif isinstance(item, (list, tuple)):
            stack[:0] = list(item)
    return list(found)


async def _describe_devices(names: list[str]) -> Any:
    """The worker's description of the devices among *names*, or ``None``
    when no worker answers (`qserver_startup.describe_devices`)."""
    if not names:
        return None
    try:
        return await get_queue_backend().function_execute(_DESCRIBE_FUNCTION, names)
    except Exception as exc:
        logger.debug("the worker described no devices: %s", exc)
        return None


@app.post("/plans/validate")
async def validate_session_plan(request: PlanValidateRequest) -> dict:
    """Validate the CURRENT on-disk content of a session plan file.

    Reads the file `POST /plans/session` wrote (never a separately-passed
    body) so "validated bytes == file bytes" is structural, not a caller
    convention. Runs `validate_plan`'s three ordered stages; on a
    pass, records the content hash in `validation_records` so the session-layer
    load gate and the enqueue gate will admit this exact file content.

    A pass is also the ONLY thing that puts a session plan in the queueserver
    worker's namespace: `upload_after_validation` (`session_upload.py`) runs
    the qserver script upload for exactly the bytes that just passed. It
    reports rather than raises, and its outcome rides along as ``upload`` —
    a deployment with no queue server validates plans perfectly well and
    simply has nowhere to upload them, so an upload that did not happen must
    never turn a PASS into an error. It is not a safety gap either: enqueue
    and queue-start re-check namespace presence and refuse on their own.

    A pass is held to the worker's devices when a worker answers: the channels
    the sample arguments supply under the plan's declared roles go through the
    same check the enqueue runs (`queue._check_channel_names_built`), so a
    name the worker never built is refused here with the body ``queue_add``
    would give, and nothing is recorded or uploaded. With no manager, or one
    that cannot be read, the pass stands.

    The dry run rehearses each device the sample arguments name with what the
    worker says that device records (`qserver_startup.describe_devices`, asked
    for every string the sample arguments hold), so a detector's stand-in
    records the run's own columns. ``stand_ins`` names each declared channel
    the worker did not describe — every one, when no worker answers — whose
    rehearsal recorded under its own name instead.

    Raises 404 if no session plan named ``request.name`` has been written, and
    400 ``unknown_device`` if the sample arguments name a device the worker did
    not build.
    """
    name = _sanitize_plan_name(request.name)
    plan_path = resolve_session_plan_dir() / f"{name}.py"
    if not plan_path.is_file():
        raise HTTPException(status_code=404, detail=f"unknown session plan {name!r}")

    content = plan_path.read_text(encoding="utf-8")
    result = await validate_plan(
        content,
        plan_name=name,
        sample_args=request.sample_args,
        dry_run_timeout=request.dry_run_timeout,
        described=await _describe_devices(_named_strings(request.sample_args)),
    )
    upload: dict[str, Any] = {"uploaded": False, "reason": None, "detail": None}
    if result.passed:
        backend = get_queue_backend()
        try:
            status = await backend.status()
        except Exception as exc:
            logger.debug("device check skipped; the queue server status is unreadable: %s", exc)
        else:
            await queue._check_channel_names_built(
                backend,
                name,
                set(result.movable_channels) | set(result.triggered_channels),
                set(result.readable_channels),
                status,
                session_tier=True,
            )
        validation_records.record(result.content_hash)
        upload = await upload_after_validation(name)

    return {
        "passed": result.passed,
        "reasons": result.reasons,
        "content_hash": result.content_hash,
        "upload": upload,
        "stand_ins": list(result.stand_ins),
    }


@app.delete("/plans/session/{name}")
def delete_session_plan(name: str) -> dict:
    """Retire an authored session-tier plan file. Reaches NO hardware.

    The counterpart of `POST /plans/session`, and the only way to un-author a
    plan short of restarting the bridge — session state is ephemeral by design
    (`session_dir.py`), but "ephemeral" only ever meant "lost on restart",
    which left a plan authored once listed in `GET /plans` for the life of the
    container. Ungated for the same reason the write and validate routes are:
    removing a file touches no device, and `BLUESKY_LAUNCH_TOKEN`
    authenticates the two launch routes only.

    Scope is exactly one directory. The name resolves inside
    `resolve_session_plan_dir()` and nowhere else, so the read-only
    `shipped`/`preset`/`facility` layers are unreachable from here — a name
    belonging to one of those simply has no session file behind it and
    answers `deleted: false`.

    The plan leaves `GET /plans` immediately: `plan_loader` re-scans the
    directory layers on every call rather than caching them, so every surface
    that resolves a name through the registry (the draft's plan-name check,
    the load gate, the enqueue gate) stops finding it with no restart. Work
    already under way is untouched — a queued or running item resolved its
    plan out of the queueserver worker's namespace when it was enqueued, and
    that namespace is not this route's to edit.

    Any passing validation record for the removed bytes is deliberately left
    alone. Records are keyed by content hash, not by name, so an orphan can
    only ever be matched again by re-authoring byte-identical content — which
    is the same file the record was made for, and correctly still validated.

    Returns:
        `{"name", "deleted"}` — `deleted` is False when there was no file to
        remove. Idempotent like `DELETE /draft`: a caller that wants the name
        gone gets that outcome either way, and never has to tell "I removed
        it" apart from "it was already absent".
    """
    name = _sanitize_plan_name(name)
    plan_path = resolve_session_plan_dir() / f"{name}.py"
    # missing_ok rather than an is_file() precondition: the check and the
    # unlink cannot be made atomic, and losing that race to a concurrent
    # delete still leaves the caller in the state it asked for.
    existed = plan_path.is_file()
    plan_path.unlink(missing_ok=True)
    return {"name": name, "deleted": existed}


# ---------------------------------------------------------------------------
# Plan source rendering: backs the launch-approval hook's
# human-legible plan excerpt — the human backstop for the plan validator's
# documented, accepted obfuscation residual (see `plan_validation.py`'s
# module docstring). Read-only: the lookup itself never execs anything, only
# reads file text already sitting on disk — it does consult the plan registry
# (`plan_loader.get_facility_plans`) to break a same-name collision the way the
# loader broke it, which is the registry the bridge builds at startup and every
# `GET /plans` already returns, not a new execution surface.
# ---------------------------------------------------------------------------

_SOURCE_TRUNCATE_CHARS = 4000  # default: a few KB, enough for a human skim
# Hard ceiling for an explicit `max_chars` ask (the plan panel's Source tab
# requests full source this way). Far above any real plan file, but still a
# bound — the response can never grow unbounded with the file.
_SOURCE_TRUNCATE_CHARS_MAX = 200_000


def _find_layer_source_path(name: str) -> tuple[Any, Provenance] | None:
    """Best-effort locate the on-disk file behind a shipped/preset/facility plan.

    Directory-layer files are keyed by their declared ``PLAN_METADATA["name"]``,
    not necessarily their filename — so each candidate file's declared name is
    read with `extract_plan_name_from_source`, the shared source-only reader
    for that one key (it parses the file, never imports or execs it).

    Identity, not validity: this scan asks only *which file declares this
    name*, and so must be exactly as permissive as an import. It deliberately
    does not use the full-contract reader
    (`extract_plan_metadata_from_source`), because a file the loader accepts
    and registers can still fail that stricter read — a ``PLAN_METADATA`` whose
    ``description`` is a module-level constant rather than a literal, say — and
    404ing on such a plan would strip the source excerpt out of the human
    approval prompt for a plan that is registered and launchable.

    A file whose declared name cannot be read at all is skipped and the scan
    continues to the next file and the next layer — never fatal. Such a file
    cannot be the plan being asked about under any reading of it, so skipping
    it decides nothing; it is logged at debug level because the route reports
    only a bare 404.

    When several layers declare the same plan name, the file served has to be
    the file that would actually run — anything else shows an operator the
    source of a file that is not the one about to execute, which is worse at an
    approval gate than showing nothing. For a REGISTERED name the collision is
    resolved by the registry itself: the candidate whose tier equals the
    registered spec's ``provenance`` wins, so this agrees with
    `plan_loader._register_plan` by reading its decision rather than re-deriving
    it. Re-deriving it would not be equivalent — `_register_plan` only ever sees
    files that loaded, and this scan cannot tell a loaded file from a
    quarantined one, so a quarantined facility file shadowing a loadable shipped
    one would win here while losing in the registry.

    For an UNREGISTERED name the scan falls back to highest trust seen, last
    match winning. That is the quarantined-file case — nothing registered the
    name, and an operator debugging why their facility plan never appeared needs
    exactly that file's text — so the fallback keeps an unregistered file's
    source reachable instead of 404ing it.

    Plans supplied through the legacy ``BLUESKY_PLAN_MODULE`` contract are
    outside this scan either way: they register at `facility` rank but live in
    no scanned directory, so no candidate file can match them. Pre-existing, and
    unchanged by the registry tie-break.

    Returns `None` for a plan with no backing file at all, or a name this scan
    can't locate; the route degrades to a 404 either way.
    """
    from .plan_loader import (
        _TRUST_ORDER,
        _iter_plan_files,
        _resolve_plan_dir_layers,
        get_facility_plans,
    )

    registered = get_facility_plans().plans.get(name)
    registered_provenance = registered.provenance if registered is not None else None

    matched: tuple[Any, Provenance] | None = None
    found: tuple[Any, Provenance] | None = None
    found_rank = -1
    for directory, provenance in _resolve_plan_dir_layers():
        # The session tier is resolved by filename before this scan is reached,
        # and must never be served as if it carried a directory tier's trust.
        if provenance == "session":
            continue
        rank = _TRUST_ORDER[provenance]
        for path in _iter_plan_files(directory):
            declared = extract_plan_name_from_source(path)
            if declared is None:
                logger.debug("plan source scan: skipping %s (no readable plan name)", path)
                continue
            if declared != name:
                continue
            if provenance == registered_provenance:
                # Last match within the registered tier wins: same-tier
                # directories are scanned in the loader's own order, and
                # `_register_plan` lets the later definition win there too.
                matched = (path, provenance)
            # `>=`, not `>`: an equal-trust redefinition lets the later-scanned
            # file win, which is `_register_plan`'s rule for that case too.
            if rank >= found_rank:
                found, found_rank = (path, provenance), rank
    return matched if matched is not None else found


@app.get("/plans/{name}/source")
async def get_plan_source(
    name: str,
    max_chars: int = Query(default=_SOURCE_TRUNCATE_CHARS, ge=1, le=_SOURCE_TRUNCATE_CHARS_MAX),
) -> dict:
    """Truncated source text for one plan — the approval hook's data source
    for showing a human what the plan they are approving would actually run.

    ``max_chars`` bounds the returned source text. The default stays at the
    approval hook's skim size (the hook embeds the response verbatim in its
    prompt, so its excerpt must stay small); a caller that needs the full
    text — the plan panel's Source tab — asks for more explicitly. The ask is
    itself capped (422 beyond ``_SOURCE_TRUNCATE_CHARS_MAX``) so the response
    stays bounded no matter what the client sends.

    A session-tier file is looked up directly: its filename IS its name (see
    `write_session_plan`). Its ``validated`` flag reflects the SAME
    `hash_plan_body`/`validation_records` check the load and enqueue gates use,
    computed fresh from the file's CURRENT content — never cached — so a
    re-authored file that invalidates a prior pass is reported honestly, even
    if that leaves it quarantined out of `GET /plans` entirely.

    A shipped/preset/facility file is located by `_find_layer_source_path`
    (best-effort) and reported ``validated=True`` unconditionally — those
    tiers carry no validation-record gate; they are operator-trusted by
    construction, not by a passing record.

    Raises 404 if no file can be located for ``name`` in any tier.
    """
    name = _sanitize_plan_name(name)
    session_path = resolve_session_plan_dir() / f"{name}.py"
    provenance: Provenance
    if session_path.is_file():
        content = session_path.read_text(encoding="utf-8")
        validated = validation_records.has_passing_record(hash_plan_body(content))
        provenance = "session"
    else:
        found = _find_layer_source_path(name)
        if found is None:
            # External-worker mode: a plan the facility manager owns has no
            # local file BY DESIGN — its code lives in the facility worker's
            # startup profile, and this deployment only ever holds what the
            # manager publishes about it. Answer honestly instead of 404-ing:
            # the panel's detail view treats a failed source fetch as a failed
            # selection and tears the parameter form down with it, and the
            # approval hook embeds this text as its what-would-run evidence —
            # both are better served by the truth than by an error.
            backend = get_queue_backend()
            if getattr(backend, "external_worker", False):
                from .queue_backend import QueueBackendError

                try:
                    external_names = {
                        entry["name"] for entry in await backend.external_plan_catalog()
                    }
                except QueueBackendError:
                    external_names = set()
                if name in external_names:
                    return {
                        "name": name,
                        "provenance": "facility",
                        # Trusted the way shipped/preset/facility tiers are —
                        # by construction: the facility manager only runs what
                        # its own startup profile defines.
                        "validated": True,
                        "truncated": False,
                        "external": True,
                        "source": (
                            "# Source not held by this deployment.\n"
                            f"# {name!r} is defined by the facility worker's startup\n"
                            "# profile (external-worker mode): the RunEngine, its devices,\n"
                            "# and this plan's code live on the facility qserver host.\n"
                            "# What runs is exactly what that profile defines — consult its\n"
                            "# repository for the source.\n"
                        ),
                    }
            raise HTTPException(status_code=404, detail=f"no source file found for plan {name!r}")
        path, provenance = found
        content = path.read_text(encoding="utf-8")
        validated = True

    truncated_content = content[:max_chars]
    return {
        "name": name,
        "provenance": provenance,
        "validated": validated,
        "truncated": len(truncated_content) < len(content),
        "source": truncated_content,
    }


# ---------------------------------------------------------------------------
# Read-only pre-flight: what running a plan would actually do
# ---------------------------------------------------------------------------
# The other half of the launch-approval hook's evidence. `GET /plans/{name}/source`
# shows a human the code they are approving; this route shows them its
# consequences — the channels the plan declares it will move and read, the
# values it would drive them to, and every channel write the launch makes as its
# devices state them, for the exact parameters about to be launched.
#
# Nothing here moves anything. The worker builds the plan and walks its
# instruction stream without a RunEngine consuming it (`qserver_startup.py`'s
# `preview_plan`), which reads the trajectory without driving it, and this
# process only relays the summary.

# The worker-namespace functions that produce the trajectory summary and the
# description of each named plan device. Called by name, and permitted by name
# in the manager's function permissions — the two deliberate exceptions in an
# otherwise deny-all list.
_PREVIEW_FUNCTION = "preview_plan"
_DESCRIBE_FUNCTION = "describe_devices"

# Length bound on any explanatory sentence this route puts on the wire. The
# approval hook embeds the response verbatim in a prompt a human reads, so an
# unbounded relay — a worker traceback, a deeply nested validation report —
# must not be able to bury the summary it accompanies.
_PREVIEW_DETAIL_CHARS = 2000

# The pre-flight's own words, for causes that are its own. A backend failure is
# named by the backend's reason, a key of `REFUSAL_REASONS`, and the two sets
# share no word. Every answer is a 200 carrying the same payload shape as a
# successful summary, so the approval hook reads `ok` and renders either the
# trajectory or the reason it has none — never a status code, and never an
# error branch of its own.
PREVIEW_REASON_UNKNOWN_PLAN = "unknown_plan"
PREVIEW_REASON_CATALOG_UNAVAILABLE = "plan_catalog_unavailable"
PREVIEW_REASON_FAILED = "preview_failed"
PREVIEW_REASON_PLAN_ERROR = "plan_error"
PREVIEW_REASONS: frozenset[str] = frozenset(
    {
        PREVIEW_REASON_UNKNOWN_PLAN,
        PREVIEW_REASON_CATALOG_UNAVAILABLE,
        PREVIEW_REASON_FAILED,
        PREVIEW_REASON_PLAN_ERROR,
    }
)


def _declared_channels(spec: PlanSpec[Any], params: Any) -> list[dict[str, str]]:
    """The channels *params* supplies, each labelled with the role the plan gave it.

    The plan's own declaration is the only source: `PlanSpec.roles` is what its
    schema declared, and `plan_fields.collect_channels` reads back which names
    the supplied parameters put in those fields. A plan that declares no channel
    roles at all contributes nothing rather than having its parameters guessed
    at by field name.

    Movable entries come first, then triggered ones — the channels a launch
    would write are what an approver needs to see before the ones it would
    merely record.
    """
    if not spec.roles:
        return []
    return [
        {"channel": name, "role": role}
        for role in (MOVABLE_ROLE, TRIGGERED_ROLE, READABLE_ROLE)
        for name in collect_channels(spec.schema, params, role)
    ]


def _preview_params(body: bytes) -> dict[str, Any] | None:
    """The parameters a request body carries, or ``None`` if it carries none.

    The body is read and parsed here rather than declared as a typed argument,
    because a typed one would answer a malformed or non-object body with
    FastAPI's own 422 — the one answer this route promises never to give. No
    body at all, and an explicit ``null``, both mean "no parameters": a plan
    whose parameters all default is previewed by name alone.
    """
    if not body.strip():
        return {}
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    if parsed is None:
        return {}
    return parsed if isinstance(parsed, dict) else None


def _preview_unavailable(
    name: str,
    channels: list[dict[str, str]],
    reason: str,
    detail: str,
    *,
    plan_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The answer when no trajectory could be summarized: same keys, no moves.

    Deliberately identical in shape to a successful summary. Whatever went
    wrong, the caller reads one payload — and keeps whatever channel list and
    resolved argument set could still be derived, because "these are the
    channels this launch declares it would move" stays true and stays worth
    showing even when the trajectory behind them is unavailable.

    ``reason`` is one of the pre-flight's own words or a backend reason; any
    other code fails here, where it is made. ``retryable`` is the backend row's
    answer for a backend reason, and false for the pre-flight's own words: none
    of them names a cause a retry can fix that this code can tell apart.
    """
    if reason not in PREVIEW_REASONS and reason not in REFUSAL_REASONS:
        raise ValueError(f"{reason!r} is not a declared pre-flight or backend reason")
    return {
        "ok": False,
        "plan": name,
        "channels": channels,
        "moves": [],
        "total_moves": 0,
        "truncated": False,
        "move_cap": None,
        "writes": [],
        "total_writes": None,
        "stop_writes": [],
        "reason": reason,
        "detail": detail[:_PREVIEW_DETAIL_CHARS],
        "retryable": REFUSAL_REASONS[reason].retryable if reason in REFUSAL_REASONS else False,
        "plan_args": plan_args,
    }


@app.post(
    "/plans/{name}/preview",
    openapi_extra={
        "requestBody": {
            "required": False,
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
    },
)
async def preview_plan(name: str, request: Request) -> dict:
    """The moves and writes running ``name`` with the posted parameters would make. Moves nothing.

    POST, and the request body is the plan's parameters exactly as the queue
    item carries them — one nested JSON object, the same mapping
    `POST /queue/items` would enqueue. A GET could only carry that shape as
    JSON packed into a query string, which every caller would then have to
    encode by hand; every route on this app that takes a nested object takes it
    as a body, and every one that takes query parameters takes scalars.

    Total by construction, exactly like `GET /runs/{id}/figure`: this answer is
    read by the launch-approval gate, and a gate that errors is a gate that
    stops a human from seeing what they are about to approve. So there is one
    payload shape and one 200 — ``ok`` says whether a trajectory was summarized,
    and when it was not, ``reason`` says why in a machine-readable word and
    ``detail`` in a sentence:

    - ``unknown_plan`` — no plan of that name is registered. Not a 404: an
      unknown name is one more reason the gate has no trajectory to show, and
      it arrives in the same shape as every other.
    - ``plan_catalog_unavailable`` — the plan registry itself could not be read.
    - a backend failure — the queue backend's own ``reason`` and its
      ``retryable``, with the backend's sentence in ``detail``. The common ones:
      ``manager_not_configured`` (this deployment holds no queue server),
      ``manager_unreachable`` (one is configured and did not answer),
      ``queue_request_rejected`` (it answered and refused the call — the
      pre-flight function may not be permitted, or the worker may not be able
      to take it right now; its own sentence is relayed because it does not
      tell the two apart in anything this process could read),
      ``function_timeout`` (accepted, unfinished inside the backend's budget)
      and ``function_failed`` (the call went wrong after it was taken).
    - ``preview_failed`` — the pre-flight answered with something that is not a
      summary, or failed in a way this route cannot classify. The failure's
      own text is relayed in ``detail`` and no cause is named for it.
    - ``plan_error`` — the parameters are what could not produce a plan:
      parameters that do not validate, a channel the worker has no device for,
      anything the plan itself raises. ``detail`` carries the worker's own
      reason, which is the same reason a launch would fail with. A body that is
      not a JSON object at all is reported here too — it is the same fault one
      step earlier, and it is answered before the plan is even looked up, so it
      is what a request with both a bad body and an unknown name reports.

    The posted parameters are first resolved against the plan's own model
    (`plan_fields.resolve_plan_args`), the step the enqueue takes: defaults
    filled, factories called. ``plan_args`` is that complete set, and both
    ``channels`` and the worker's walk read it, so the channels and the moves
    describe the one argument set a queued item would carry. Parameters that do
    not resolve are previewed as posted and ``plan_args`` is ``None``: the
    worker then judges them, and its own reason arrives as ``plan_error``. On
    an external-worker lane nothing is resolved: the enqueue there queues the
    arguments as typed, so they are previewed as posted and ``plan_args`` is
    ``None``.
    ``plan_args`` is present on every answer. A default factory whose value
    changes from call to call is resolved again when the plan is queued, and
    the queued item is the authority on what runs.

    On success the payload carries the worker's summary — ``moves`` (each
    ``{"channel", "target"}``, in the order the run would make them),
    ``total_moves`` (the exact count, whether or not the list holds them all),
    ``truncated``, the ``move_cap`` the worker collected up to, ``writes`` (one
    ``{"channel", "device", "value", "count"}`` per channel address the launch
    writes, in first-write order; ``value`` is ``None`` when the writes to that
    channel carry differing values) and ``total_writes`` (the exact number of
    writes, 0 for a launch that writes nothing) and ``stop_writes`` (one
    ``{"channel", "device", "value"}`` per channel a stop may write if the run
    stops a positioner mid-move, never counted in ``total_writes``) — plus
    ``channels``, this
    process's own reading of the plan's role declaration against these
    parameters. ``total_writes`` is ``None`` on every answer where no walk
    completed, so 0 always means a walked launch that writes nothing. ``channels`` is present on every answer, success
    or not, whenever the plan is known. ``retryable`` is present on every
    answer: false on success and for the pre-flight's own words.
    """
    from .plan_loader import get_facility_plans

    plan_params = _preview_params(await request.body())
    if plan_params is None:
        return _preview_unavailable(
            name,
            [],
            PREVIEW_REASON_PLAN_ERROR,
            "The plan parameters must be a JSON object; this request body is not one.",
        )

    try:
        # Re-scans the session-plan directory on every call, so it runs off the
        # loop (`draft._resolve_plan_schema` states the house rule).
        facility_plans = await asyncio.to_thread(get_facility_plans)
    except Exception as exc:
        logger.warning("pre-flight: the plan registry is unreadable: %s", exc)
        return _preview_unavailable(
            name,
            [],
            PREVIEW_REASON_CATALOG_UNAVAILABLE,
            f"The plan registry could not be read: {exc}",
        )

    spec = facility_plans.plans.get(name)
    if spec is None:
        return _preview_unavailable(
            name, [], PREVIEW_REASON_UNKNOWN_PLAN, f"No plan named {name!r} is registered."
        )

    try:
        # An external-worker lane queues the arguments as typed, so the
        # preview resolves none there either.
        resolves = not getattr(get_queue_backend(), "external_worker", False)
    except Exception:
        # A queue connection that cannot be built is answered by the worker
        # call below, in its own words.
        resolves = False
    resolved: dict[str, Any] | None = None
    if resolves:
        try:
            resolved = resolve_plan_args(spec.schema, plan_params)
        except Exception:
            # Not a set the plan accepts, or a model that raised while judging
            # it: the worker judges the posted set and its reason is the
            # answer, so the route stays total.
            resolved = None
    previewed = plan_params if resolved is None else resolved

    try:
        channels = _declared_channels(spec, previewed)
    except Exception:
        # The parameters are whatever the caller sent, and reading a channel
        # list out of them is a description of the launch — a description must
        # never be the thing that costs an approver their summary.
        logger.warning("pre-flight: reading %r's channel declaration failed", name, exc_info=True)
        channels = []

    try:
        payload = await get_queue_backend().function_execute(_PREVIEW_FUNCTION, name, previewed)
    except QueueBackendError as exc:
        return _preview_unavailable(name, channels, exc.reason, str(exc), plan_args=resolved)
    except Exception as exc:
        # The ladder ends on a rung that cannot be fallen off, and that rung
        # names no cause: a failure outside the backend's vocabulary is relayed
        # in its own text and never reaches an approver as a 500.
        logger.warning("pre-flight: the queue call for %r failed", name, exc_info=True)
        return _preview_unavailable(
            name,
            channels,
            PREVIEW_REASON_FAILED,
            str(exc) or type(exc).__name__,
            plan_args=resolved,
        )

    if not isinstance(payload, dict):
        return _preview_unavailable(
            name,
            channels,
            PREVIEW_REASON_FAILED,
            f"The pre-flight answered with {type(payload).__name__}, not a summary.",
            plan_args=resolved,
        )
    if not payload.get("ok"):
        return _preview_unavailable(
            name,
            channels,
            PREVIEW_REASON_PLAN_ERROR,
            str(payload.get("error") or "The pre-flight reported no reason."),
            plan_args=resolved,
        )

    moves = payload.get("moves")
    total_moves = payload.get("total_moves")
    # `bool` is the one `int` subclass that is never a count, so it is excluded
    # explicitly rather than admitted by `isinstance`.
    counted = isinstance(total_moves, int) and not isinstance(total_moves, bool)
    if not isinstance(moves, list) or not counted:
        # A summary missing its moves or its exact count is not a summary, and
        # relaying it half-formed would let the gate show an approver a move
        # count that is not one.
        return _preview_unavailable(
            name,
            channels,
            PREVIEW_REASON_FAILED,
            "The pre-flight answered without the moves it would make.",
            plan_args=resolved,
        )

    writes = payload.get("writes")
    total_writes = payload.get("total_writes")
    stop_writes = payload.get("stop_writes")
    if (
        not isinstance(writes, list)
        or not isinstance(total_writes, int)
        or isinstance(total_writes, bool)
        or not isinstance(stop_writes, list)
    ):
        # A write total that is not one would let the gate tell an approver a
        # launch is read-only, or writes a count it does not.
        return _preview_unavailable(
            name,
            channels,
            PREVIEW_REASON_FAILED,
            "The pre-flight answered without the writes it would make.",
            plan_args=resolved,
        )

    return {
        "ok": True,
        "plan": name,
        "channels": channels,
        "moves": moves,
        "total_moves": total_moves,
        "truncated": bool(payload.get("truncated")),
        "move_cap": payload.get("move_cap"),
        "writes": writes,
        "total_writes": total_writes,
        "stop_writes": stop_writes,
        "reason": None,
        "detail": None,
        "retryable": False,
        "plan_args": resolved,
    }


def _window(
    columns: list[str],
    rows: list[Any],
    total_seen: int,
    max_rows: int,
    offset: int | None,
    tail: bool,
) -> dict[str, Any]:
    """Compute a bounded, paginated window over a row buffer.

    Shared by every data source `get_run_data` serves from (today: the live
    buffer; later: Tiled) — one implementation is what makes pagination
    parity across sources structural rather than something tests have to
    police across copies.

    ``row_count`` is `total_seen` — the *true* total rows the run has
    produced, even if that's more than what's physically passed in via
    ``rows`` — not ``len(rows)``. ``truncated`` reflects whether this
    response's window omits any of the passed-in rows, or whether more rows
    exist than were passed in at all.
    """
    stored_count = len(rows)
    max_rows = max(0, max_rows)
    skip = max(0, offset) if offset is not None else 0

    if tail:
        end = max(0, stored_count - skip)
        start = max(0, end - max_rows)
    else:
        start = skip
        end = start + max_rows
    window = rows[start:end]

    truncated = start > 0 or end < stored_count or total_seen > stored_count

    return {
        "columns": list(columns),
        "rows": window,
        "row_count": total_seen,
        "truncated": truncated,
    }


def _tiled_client() -> Any | None:
    """A client for the configured Tiled catalog, or ``None`` when unconfigured.

    The runs this catalog holds were written by ``TiledWriter``, which stamps
    each one with the ``BlueskyRun``/``BlueskyEventStream`` specs. Installing
    `bluesky-tiled-plugins` registers the client classes those specs dispatch
    to, so every run this function's client hands back is a `BlueskyRun` — a
    client that knows the catalog's own layout — rather than a bare container
    the bridge would have to walk itself.

    ``BLUESKY_TILED_API_KEY`` is read with ``.get``, never a bare subscript: a
    token-less catalog is a working configuration (`from_uri` accepts
    ``api_key=None``), not a ``KeyError`` on the first read that needs it.

    `tiled` is imported here, never at module level, so `app.py` stays
    import-clean of it (`_BRIDGE_ONLY_MODULES`) even when Tiled *is* configured
    for this deploy.
    """
    uri = os.environ.get(_TILED_URI_ENV)
    if not uri:
        logger.info(
            "tiled read: %s is unset; Tiled is not configured for this deploy", _TILED_URI_ENV
        )
        return None

    from tiled.client import from_uri

    return from_uri(uri, api_key=os.environ.get(_TILED_API_KEY_ENV))


def _newest_run_node(client: Any, run_id: str) -> Any | None:
    """The run for *run_id* — the newest ``start.time`` when several match.

    A re-run of an interrupted item records a second start document under the
    same OSPREY run id, so the search can legitimately return several runs;
    ``matches[0]`` would leave the choice to whatever order the server answers
    in. The newest start is the run the id currently means — the same "latest
    occupant wins" rule the live buffer applies by overwriting on start.

    The start doc `TiledWriter.start` records lives under ``metadata["start"]``
    on the run container — a bare ``Key("osprey_run_id")`` matches nothing.
    ``Key`` comes from the plugin's query surface, which re-exports Tiled's own:
    one import site for everything this module asks the catalog.
    """
    from bluesky_tiled_plugins.queries import Key

    matches = list(client.search(Key("start.osprey_run_id") == run_id).values())
    if not matches:
        return None

    def _start_time(run: Any) -> float:
        time = dict(run.metadata).get("start", {}).get("time")
        return time if isinstance(time, int | float) else float("-inf")

    return max(matches, key=_start_time)


def _row_part_columns(stream: Any) -> list[str]:
    """The stream's table-family column names, in the order the catalog stores them.

    Answered from structure metadata alone — ``structure_family`` and, for a
    table, ``columns`` both come off the item the container already holds, so
    naming a part here costs no payload fetch. That is the whole point: a
    stream's non-table parts are its external arrays (a waveform, an image
    stack), and naming one in a read downloads the entire array before the row
    filter in `_primary_table` throws it away. Reading a run must not cost the
    frames the run happens to carry.

    ``structure_family`` is compared against the bare string ``"table"``
    because Tiled's `StructureFamily` is a ``str`` enum — matching on the value
    keeps `tiled` out of this module's import path (`_BRIDGE_ONLY_MODULES`)
    without a lazy import that buys nothing.

    Order is the container's own part order, then each table's declared column
    order — the order the run was written in. `CompositeClient.read` builds its
    variables from a ``set``, so the read's own order varies with the process's
    string hash salt; carrying the declared order through here is what keeps
    the column list a caller sees stable across bridge restarts, and equal to
    the order the live path served the same run in.
    """
    columns: list[str] = []
    for _name, part in stream.base.items():  # noqa: PERF102 -- a Tiled container is read through items()
        if part.structure_family == "table":
            columns.extend(part.columns)
    return columns


def _primary_table(run: Any) -> Any:
    """The run's ``primary`` stream as a row table, read through the plugin.

    The stream client `BlueskyRun` hands back knows where the stream's own
    parts live, so this asks the stream to read itself, and asks its parts what
    they ARE (`_row_part_columns`) rather than hard-coding the name of the one
    that holds the rows. ``.base["internal"]`` is the layout this used to
    depend on from here; a catalog that stored the rows under a different part
    name would still read correctly now.

    The read names the table parts' columns explicitly (`_row_part_columns`)
    rather than leaning on the stream's default projection: the projection this
    bridge serves is `_data_columns`, and a source read that had already
    dropped columns would leave ``seq_num`` — the ordering key the figure path
    sorts on — unavailable.

    Row-shapedness is then decided per variable — one dimension, and as long as
    the row axis — never from whether the read gave every variable the same
    dimension NAME. When a composite read finds parts of differing length it
    privately renames every variable's dimension, and a rule that compared dim
    names would collapse to ``seq_num`` alone and serve a run's real rows as
    ``columns: []``: a silent empty answer a caller cannot tell from a genuinely
    column-less run. The frame is built from the arrays directly for the same
    reason — ``to_dataframe()`` would cross-join variables whose dims were
    renamed apart.

    A stream with no table part at all reads as an empty frame, not an
    exception: it is a real, if column-less, run.

    The read runs with dask's ``dataframe.convert-string`` turned OFF, and that
    is load-bearing rather than tuning. Tiled's table client fetches each
    partition as Arrow and assembles them through dask; with the option on
    (dask's default) dask casts every object-dtype column to a string dtype on
    the way out. For a text column that is a no-op, but a waveform signal is
    stored as an Arrow ``list<double>`` whose cells are arrays, and ``astype``
    on an array is ``str`` of it — so the whole reading arrives as the TEXT
    ``'[0. 1. 2. 3. 4. 5. 6. 7.]'``, with the numbers gone before this module
    ever sees them. Measured against the pinned server, not reasoned: the same
    read with the option off hands back the arrays. Scoped to this read as a
    context manager, so nothing else in the process inherits it.
    """
    import dask
    import pandas as pd

    stream = run["primary"]
    declared = _row_part_columns(stream)
    if not declared:
        return pd.DataFrame()

    with dask.config.set({"dataframe.convert-string": False}):
        dataset = stream.read(variables=declared)
    lengths = {
        name: dataset[name].values.shape[0]
        for name in declared
        if name in dataset and dataset[name].values.ndim == 1
    }
    if not lengths:
        return pd.DataFrame()

    row_axis = next(
        (lengths[name] for name in ("seq_num", "time") if name in lengths),
        next(iter(lengths.values())),
    )
    return pd.DataFrame(
        {name: dataset[name].values for name, length in lengths.items() if length == row_axis}
    )


def _data_columns(table: Any) -> list[str]:
    """The stored table's data columns, projected onto the live buffer's set.

    Tiled's stored rows carry ``seq_num``, ``time``, and per-signal ``ts_*``
    timestamp columns the live buffer never had (see `LiveRowRecorder`). The
    Tiled read projects them away HERE, so "a run replayed from Tiled has the
    identical column set it had live" is one rule in one place — the same
    reason the data and figure routes share `_tiled_run_snapshot` rather than
    each keeping a filter that happens to agree with the other.
    """
    return [c for c in table.columns if c != "seq_num" and c != "time" and not c.startswith("ts_")]


def _json_rows(frame: Any) -> list[list[Any]]:
    """The frame's rows as JSON-ready lists — arrays become arrays, not text.

    A waveform column's cells are each a `numpy.ndarray`, and an ndarray reaching
    the response encoder comes out as the TEXT ``'[0. 1. 2.]'`` — not a JSON
    array, not round-trippable, and indistinguishable from a signal that really
    did record that string. So every cell that is not a plain number goes
    through `live_rows.json_cell` here, at the one place rows are built, rather
    than being left for whatever encoder happens to see it last: the rule the
    live buffer applies to every cell it stores, so both sources serve the same
    cell — a JSON reading value or a refusal.

    Rows are built column by column, each from its own ``tolist()``: the
    frame's ``.values`` would upcast a frame of integer and float columns to
    float64, so an integer column would read ``1.0`` and an integer past 2**53
    would lose digits. Which cells go through `live_rows.json_cell` is decided
    per COLUMN, from the frame's own dtypes, not per cell: a column whose dtype
    is a numpy boolean, integer or floating dtype holds plain numbers already,
    and every other column (an object column of waveforms or text, a date, a
    complex number) is converted element by element. A scalar-only run is the
    common case and this route is polled at 1 Hz over runs that reach six
    figures of rows, so a run of plain numeric columns pays one ``tolist()``
    per column and nothing more.

    NaN and infinity inside a waveform end up as Python floats, exactly as they
    do in a scalar column, and the response encoder renders both as ``null``
    either way — the same value a caller reads for a scalar the readback could
    not measure. A waveform is not a special case in the wire format; it is a
    cell whose value happens to be a list.
    """
    import numpy as np

    columns: list[list[Any]] = []
    for position, dtype in enumerate(frame.dtypes):
        cells = frame.iloc[:, position].tolist()
        if not (isinstance(dtype, np.dtype) and dtype.kind in "biuf"):
            cells = [live_rows.json_cell(cell) for cell in cells]
        columns.append(cells)
    if not columns:
        return [[] for _ in range(len(frame))]
    return [list(row) for row in zip(*columns, strict=True)]


def _stream_units(stream: Any, columns: Sequence[str]) -> dict[str, str]:
    """Each of ``columns``' units as the stream's stored descriptors declare them.

    Read through the same rule the live recorder applies to a descriptor it
    is sent (`live_rows.declared_units`); a later descriptor adds to an
    earlier one. A column no descriptor gives a unit has none.
    """
    declared: dict[str, str] = {}
    for descriptor in stream.descriptors:
        declared.update(live_rows.declared_units(descriptor))
    return {column: declared[column] for column in columns if column in declared}


def _stream_shapes(stream: Any, columns: Sequence[str]) -> dict[str, list[int | None]]:
    """Each of ``columns``' shapes as the stream's stored descriptors declare them.

    The sibling of `_stream_units`, read through the rule the live recorder
    applies (`live_rows.declared_shapes`). A column no descriptor gives a
    shape has none.
    """
    declared: dict[str, list[int | None]] = {}
    for descriptor in stream.descriptors:
        declared.update(live_rows.declared_shapes(descriptor))
    return {column: declared[column] for column in columns if column in declared}


def _stream_objects(stream: Any) -> dict[str, list[str]]:
    """The columns each device recorded, as the stream's stored descriptors state them.

    The sibling of `_stream_units`, read through the rule and the merge the
    live recorder applies (`live_rows.declared_objects`,
    `live_rows.merge_objects`).
    """
    declared: dict[str, list[str]] = {}
    for descriptor in stream.descriptors:
        live_rows.merge_objects(declared, live_rows.declared_objects(descriptor))
    return declared


def _tiled_run_snapshot(run_id: str) -> RunSnapshot | None:
    """One run's full stored state, read from the durable Tiled catalog.

    The single Tiled read in this module: `_from_tiled` windows this for the
    data route, `get_run_figure` composes a figure from it, and they see the
    same rows in the same order flagged the same way BECAUSE it is one read and
    not two. A run served from Tiled must not look settled on one route and
    in-flight on the other, or ordered on one and shuffled on the other.

    Two situations fall through the live path in `get_run_data` and land here: a
    run with no live buffer at all (a bridge restart drops every buffer, so a
    run that started before it — even one still executing — has nothing in
    memory), and one whose buffer was evicted past `live_rows.max_runs()`. The
    search keys on `osprey_run_id`, the durable stamp the enqueue path threads
    into the item metadata and the worker records onto the start document.

    Every stored row is returned, never a window: a figure is computed over the
    whole run (a windowed ORM fit is silently wrong), and the data route does
    its own bounding afterwards. Rows come back sorted by ``seq_num`` — emission
    order, however the catalog chose to return them — and projected onto the
    live-buffer column set exactly as the live path serves it. Each cell is a
    JSON reading value or a refusal (`live_rows.json_cell`, through
    `_json_rows`): a scalar reading is a number, a waveform reading is a list
    of numbers, and neither is ever text describing itself.

    ``units`` and ``shapes`` are each column's unit and shape as the stream's
    stored descriptors declare them (`_stream_units`, `_stream_shapes`), the
    same maps the live buffer keeps from the descriptors it was sent.
    ``objects`` is the columns each device recorded (`_stream_objects`).

    ``partial`` is the absence of a stop document, the same signal ``partial``
    means everywhere else, and never the run record: a run still executing
    after a bridge restart reads as partial from the catalog alone. ``plan`` is
    the stamp the enqueue path recorded onto the start document, which is what
    tells both routes which channels the run declared — the figure route to
    pick its axes, the data route to compute the statistics over them.

    Returns `None` when Tiled is unconfigured (`BLUESKY_TILED_URI` unset —
    logged, not an error) or when no run in the catalog matches `run_id`; both
    callers turn either into the same 404.

    `tiled` and its Bluesky client plugin are imported below the routes, never
    at module level, so `app.py` stays import-clean of them
    (`_BRIDGE_ONLY_MODULES`) even when Tiled *is* configured for this deploy.
    """
    client = _tiled_client()
    if client is None:
        return None
    run_node = _newest_run_node(client, run_id)
    if run_node is None:
        return None

    metadata = dict(run_node.metadata)
    start = metadata.get("start") or {}

    if "primary" not in run_node:
        # Start doc landed but no Event ever arrived (e.g. a plan that
        # errored before its first point) — the run is real, so this is the
        # "nothing to read yet" shape, not a 404. Deliberately a membership
        # check on `"primary"` alone, never a `try`/`except KeyError` around
        # the read below: a stream whose own parts cannot be resolved raises
        # `KeyError` too, and a broad guard here would silently answer a
        # broken catalog with this empty-but-successful shape.
        columns: list[str] = []
        rows: list[Any] = []
        total_seen = 0
        units: dict[str, str] = {}
        shapes: dict[str, list[int | None]] = {}
        objects: dict[str, list[str]] = {}
    else:
        table = _primary_table(run_node)
        if "seq_num" in table.columns:
            table = table.sort_values("seq_num", kind="stable")
        columns = _data_columns(table)
        rows = _json_rows(table[columns])
        total_seen = len(table)
        units = _stream_units(run_node["primary"], columns)
        shapes = _stream_shapes(run_node["primary"], columns)
        objects = _stream_objects(run_node["primary"])

    return RunSnapshot(
        columns=columns,
        rows=rows,
        total_seen=total_seen,
        units=units,
        shapes=shapes,
        objects=objects,
        partial=metadata.get("stop") is None,
        plan=start.get(PLAN_META_KEY),
        run_uid=start.get("uid"),
    )


def _compute_analysis(
    columns: list[str], rows: list[Any], plan_stamp: Any, objects: Mapping[str, Sequence[str]]
) -> tuple[dict[str, Any], bool]:
    """One settled run's peak statistics, plus whether they may be cached.

    Returns ``(payload, cacheable)``. ``cacheable`` is False only when the
    absence describes a *transient* failure of this process rather than a truth
    about the run — today, a plan catalog that raised — so it never sticks to a
    settled run; the figure route draws the same distinction for the same
    reason.

    Which channels the statistics are computed for comes from the plan the run
    was stamped with, read through the same `_role_channels` the default figure
    reads: the movable channel is the independent variable, the readable ones
    are what is fitted against it, each found through *objects*, the columns
    each device recorded (`plan_fields.device_columns`). A run with no usable stamp, or whose stamped
    name has no current owner in the catalog, has no declaration to read and
    comes back absent with `analysis.REASON_PLAN_IDENTITY_UNAVAILABLE` — the
    same word the figure route uses for the same situation.
    """
    plan_name = _stamp_name(plan_stamp)
    if plan_name is None:
        return analysis.absent(analysis.REASON_PLAN_IDENTITY_UNAVAILABLE), True

    try:
        from .plan_loader import get_facility_plans

        spec = get_facility_plans().plans.get(plan_name)
    except Exception:
        logger.warning(
            "analysis: plan catalog unavailable; this run's payload carries no statistics",
            exc_info=True,
        )
        return analysis.absent(analysis.REASON_STATISTICS_UNAVAILABLE), False
    if spec is None:
        return analysis.absent(analysis.REASON_PLAN_IDENTITY_UNAVAILABLE), True

    movable, readable = _role_channels(spec, plan_stamp.get("kwargs"))
    return analysis.analyze(columns, rows, movable, readable, objects), True


def _run_analysis(
    *,
    run_id: str,
    columns: list[str],
    rows: list[Any],
    total_seen: int,
    partial: bool,
    plan_stamp: Any,
    objects: Mapping[str, Sequence[str]],
    source: str,
    generation: int,
) -> dict[str, Any]:
    """The ``analysis`` block `get_run_data` serves for one run. Never raises.

    Computed over the rows the SOURCE holds — every row, not the window the
    caller asked for, because statistics over a page of a run describe the
    page. A run still producing rows carries
    `analysis.REASON_RUN_IN_PROGRESS` and costs nothing: its peak would move
    with every poll, and settledness here is the source's own verdict, exactly
    as it is for the figure route.

    Settled results are held in `analysis`' own cache, keyed by the same
    per-run generation `figure_cache` compares against, so a polled settled run
    computes its statistics once.
    """
    if partial:
        return analysis.absent(analysis.REASON_RUN_IN_PROGRESS)

    hit = analysis.cached(run_id, source, generation, total_seen)
    if hit is not None:
        return hit

    payload, cacheable = _compute_analysis(columns, rows, plan_stamp, objects)
    if cacheable:
        analysis.store(run_id, source, generation, total_seen, payload)
    return payload


def _data_response(
    held: RunSnapshot,
    *,
    run_id: str,
    source: str,
    generation: int,
    max_rows: int,
    offset: int | None,
    tail: bool,
) -> dict[str, Any]:
    """`get_run_data`'s body, built from whichever source is holding the run.

    *held* is the `RunSnapshot` of whichever source holds the run — the live
    buffer (`live_rows.get`) or the catalog snapshot (`_tiled_run_snapshot`).
    That shared type is what lets one function shape both answers, and
    shaping both here is the point: the route's promise is that a run reads
    the same whichever source served it, and a promise kept by two copies of
    the same code is kept only until one of them is edited.

    The rules the two sources must not diverge on:

    - ``run_uid`` is always present, carrying ``None`` when the source does not
      know it, so a caller never has to tell "unknown" from "omitted".
    - ``partial`` is set only when true. Its ABSENCE is how a caller reads
      "settled", so a source that spelled it ``partial: false`` would be
      answering a different question than the other one.
    - ``analysis`` is computed over ALL the rows the source holds, never the
      window `_window` cuts — statistics over a page of a run describe the
      page.
    - ``columns`` states each column once, in row order, as ``{"name",
      "unit", "shape"}``: ``unit`` is what the run declared for it and
      ``None`` when it declared none; ``shape`` is the size per axis it
      declared (``[]`` for a scalar) and ``None`` when it declared none, never
      a guess from the cells. A row's values are read by position against it.
    - Each cell is a JSON reading value or a refusal (`live_rows.json_cell`):
      a scalar reading is a number, an array reading is a list of numbers, and
      a value with no reading spelling is ``{"refused": "<reason>"}``.

    *generation* is the caller's, read BEFORE the source, as the figure route
    reads it: an eviction landing between the two reads then leaves a cache
    entry that can never match again rather than one holding the previous
    occupant's peak.
    """
    result: dict[str, Any] = {"run_uid": held.run_uid}
    result.update(_window(held.columns, held.rows, held.total_seen, max_rows, offset, tail))
    units, shapes = held.units, held.shapes
    result["columns"] = [
        {"name": column, "unit": units.get(column), "shape": shapes.get(column)}
        for column in result["columns"]
    ]
    if held.partial:
        result["partial"] = True
    result["analysis"] = _run_analysis(
        run_id=run_id,
        columns=held.columns,
        rows=held.rows,
        total_seen=held.total_seen,
        partial=bool(held.partial),
        plan_stamp=held.plan,
        objects=held.objects,
        source=source,
        generation=generation,
    )
    return result


def _from_tiled(
    run_id: str, max_rows: int, offset: int | None, tail: bool
) -> dict[str, Any] | None:
    """Serve `get_run_data` from Tiled once a run's live buffer is gone.

    A window over `_tiled_run_snapshot` and nothing else — the reading, the
    ordering and the ``partial`` verdict all belong to the shared snapshot, so
    the two Tiled-backed routes cannot answer differently about the same run.
    The body is then shaped by `_data_response`, the same function the live
    branch uses, which is what keeps the two sources' answers the same shape.
    """
    generation = figure_cache.snapshot_generation(run_id)
    snapshot = _tiled_run_snapshot(run_id)
    if snapshot is None:
        return None

    return _data_response(
        snapshot,
        run_id=run_id,
        source="tiled",
        generation=generation,
        max_rows=max_rows,
        offset=offset,
        tail=tail,
    )


@app.get("/runs/{run_id}/data")
def get_run_data(
    run_id: str, max_rows: int = 100, offset: int | None = None, tail: bool = False
) -> dict:
    """Read a bounded window of a run's recorded data — dual-source.

    Row-bounded by design — this never returns an unbounded table. Prefers the
    live-row buffer the document plane fills (see `live_rows.py`) whenever it
    has one: ``partial: true`` while the run is still filling in (before its
    stop doc lands), permanently readable once it's marked completed (see
    `live_rows.py`'s retention bound). ``row_count`` is the *true* total rows
    the run has produced so far, even if that's more than what's physically
    stored — ``truncated`` reflects whether this response's window omits any
    of them.

    ``run_id`` is looked up in the buffer directly, with no indirection through
    any record this process keeps. That one lookup covers both keyings by
    construction: the document plane buffers a queue-executed run under its
    OSPREY run id, while a run reaching a bare recorder with no such id is
    buffered under the RunEngine's own uid (`live_rows.LiveRowRecorder`), and
    either identity is a key a caller can pass here.

    Falls back to `_from_tiled` whenever there is no live buffer to serve. The
    fallback trigger is always ``buf is None`` — a present-but-empty buffer
    (``partial: true``, zero rows) is a real in-flight run and stays on the
    live path; checking "falsy rows" instead would incorrectly divert a running
    plan to Tiled before it has ever written anything there. A run still
    executing after a bridge restart legitimately has no buffer and is served
    from Tiled; that is correct, not a gap.

    Raises 404 when neither source has the run — the MCP `get_run_data` tool
    maps 404 to `unknown_run`, and a 200-empty response would make a
    nonexistent run look like a valid empty run. A deployment with no Tiled at
    all reaches that same 404 for a run it never buffered, which is honest: no
    source this bridge has knows the run.

    Raises 503 when Tiled IS configured and could not be reached. That is a
    different answer from the 404 on purpose, and the difference is the whole
    point: a 404 says the run does not exist, and saying that about a run whose
    catalog merely blinked would send a caller looking for a mistake it did not
    make. 503 says come back — the same line the export route draws between
    `tiled_unavailable` and its other refusals. The detail is a plain sentence,
    the shape every refusal on this route already uses, so the MCP tool renders
    it as `bluesky_bridge_error` with the sentence intact.

    ``run_uid`` is the RunEngine's own uid. Present on the Tiled path (it is on
    the stored start document) and ``None`` on the live path, where the bridge
    holds a buffer but no record of the uid the worker's RunEngine minted. The
    key is always present, so a consumer never has to tell "unknown" apart from
    "this response shape omits it".

    ``analysis`` is the run's peak statistics (`analysis.analyze`), computed
    over the whole run rather than this window and always present: a run that
    has none carries the reason it has none. See `_run_analysis`.

    ``columns`` lists each column once, in the order every row's values
    follow, as ``{"name", "unit", "shape"}``; ``unit`` is the one the run's
    descriptors declared for it, ``None`` when they declared none; ``shape``
    is the size per axis they declared (``[]`` for a scalar, ``[1024]`` for a
    waveform), ``None`` when they declared none.
    """
    generation = figure_cache.snapshot_generation(run_id)
    buf = live_rows.get(run_id)

    if buf is not None:
        return _data_response(
            buf,
            run_id=run_id,
            source="live",
            generation=generation,
            max_rows=max_rows,
            offset=offset,
            tail=tail,
        )

    try:
        tiled_result = _from_tiled(run_id, max_rows, offset, tail)
    except HTTPException:
        # Nothing raises one from in there today; passing it through keeps the
        # guard from ever swallowing a refusal that was deliberately named.
        raise
    except Exception as exc:
        # Every line of `_from_tiled`'s read reaches the Tiled server over the
        # network — `from_uri` performs a handshake GET, the search is a query,
        # and the stream membership test and part reads resolve against it — so
        # a catalog that is configured but down, restarting, behind a rotated
        # key, or simply slow raises from any of them. Without this the route
        # answers a routine outage with a bare 500 and the body `Internal
        # Server Error`.
        logger.warning(
            "data: the Tiled catalog could not be read for run %r", run_id, exc_info=True
        )
        raise HTTPException(
            status_code=503,
            detail=(
                f"The Tiled catalog is configured for this deployment but could not be "
                f"reached, so whether run {run_id!r} has stored data is unknown: {exc}"
            ),
        ) from exc

    if tiled_result is not None:
        return tiled_result

    raise HTTPException(status_code=404, detail=f"unknown run {run_id!r}")


# ---------------------------------------------------------------------------
# Run export
# ---------------------------------------------------------------------------

# The formats `GET /runs/{id}/export` offers, each mapped to the media type
# the response carries. CSV is written by this process; parquet is Tiled's own
# format GET, relayed. The binary entry was verified against the pinned server
# image (`ghcr.io/bluesky/tiled:0.2.18`, the tag the compose template pins)
# rather than read off Tiled's serializer registry: the registry lists what the
# library *can* register, and the image's table family registers several
# entries — `application/x-hdf5` among them — whose GET answers 500.
# `application/json` and `application/json-seq` are registered and answer for a
# scalar-only table but 500 for one carrying a list-valued column, which any
# run with a waveform signal has. So the one relayed format is one the image
# serves for every table a run can produce.
#
# Keys are the short aliases a caller passes as `?format=`; a media type is
# never accepted on the wire, so the set of answers this route can give is the
# set of keys here and cannot drift with whatever the server happens to
# register.
_EXPORT_FORMATS = {
    "csv": "text/csv",
    "parquet": "application/x-parquet",
}

# Everything a run id may contribute to a download filename. Deliberately a
# tiny allowlist rather than a blocklist of the characters that are known to
# hurt: the quoted-string form of `Content-Disposition` gives a `"` the power to
# close the parameter and start another, a bare CR or LF the power to end the
# header, and any byte outside latin-1 the power to raise inside the ASGI
# server's header encoder — and a blocklist is only ever as complete as the list
# of tricks its author had heard of.
_FILENAME_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def _content_disposition(run_id: str, extension: str) -> str:
    """The download header for one run's export, built from a SANITIZED run id.

    The filename is a derivative of the run id, never the run id: every
    character outside ``[A-Za-z0-9._-]`` becomes an underscore before it reaches
    the header. `extension` needs no such treatment — it is only ever a key of
    `_EXPORT_FORMATS`, checked before this is called.

    OSPREY mints run ids as ``uuid4().hex`` (`queue.py`), which the allowlist
    passes through untouched, so this changes nothing for a run this deployment
    enqueued. It is written anyway because the catalog is SHARED infrastructure:
    anything else writing through `TiledWriter` — a facility script, a migration,
    a second tool — can stamp an arbitrary string as ``osprey_run_id``, and the
    moment one does, the id is untrusted input on its way into a response header.
    Safety that depends on an invariant held in another module is safety that
    lasts exactly until someone else writes to the same catalog, so the check
    lives here, at the point of use, where the dependency is visible.

    The RFC 5987 ``filename*`` form carries the id percent-encoded alongside the
    sanitized one, so a client that understands it saves the true id and one that
    does not still gets a valid, unambiguous name. Order matters: ``filename``
    comes first, because RFC 6266 has clients prefer ``filename*`` when both are
    present and the plain one is the fallback.
    """
    safe = _FILENAME_UNSAFE.sub("_", run_id)
    encoded = quote(f"{run_id}.{extension}", safe="")
    return f"attachment; filename=\"{safe}.{extension}\"; filename*=UTF-8''{encoded}"


def _resolve_stored_tables(run_id: str) -> list[Any]:
    """`_stored_table_node`'s catalog work: every read, none of the guarding.

    Split out so the guard around it can be one ``try`` over the whole
    resolution rather than a wrapper per call. Each step here reaches the
    catalog — building the client performs a handshake GET, the search is a
    query, and membership and part iteration both resolve against the server —
    so any of them can raise for a reason that has nothing to do with this run.
    Which of those raised is not a distinction a caller can act on; that
    judgement belongs to the caller of this function, which is why it makes
    none itself.

    The refusals raised here are the opposite case. The first, no catalog
    configured, is a fact about the deployment: there is no catalog to ask, so it
    is raised before any read. The two ``None``/``not in`` refusals after it are
    facts about the catalog's contents, learned by asking successfully.

    What comes back is every table-family part of the stream, in container
    order — not the one to export. `TiledWriter` writes exactly one of them
    (``internal``); naming the family rather than that key keeps the export
    reading whatever part actually holds the rows, exactly as
    `_row_part_columns` does on the read path. Deciding what a list of zero,
    one, or several means is `_stored_table_node`'s, not this function's.
    """
    client = _tiled_client()
    if client is None:
        raise refusal(
            REASON_TILED_NOT_CONFIGURED,
            "No Tiled catalog is configured for this deployment, so no run has "
            "stored data to export.",
        )

    run_node = _newest_run_node(client, run_id)
    if run_node is None:
        raise refusal(REASON_UNKNOWN_RUN, f"No run in the catalog matches {run_id!r}.")

    if "primary" not in run_node:
        raise refusal(
            REASON_NOTHING_STORED,
            f"Run {run_id!r} recorded no data — it has no 'primary' stream to export.",
        )

    return [
        part for _name, part in run_node["primary"].base.items() if part.structure_family == "table"
    ]


def _stored_table_node(run_id: str) -> Any:
    """The catalog node holding *run_id*'s stored rows. Raises a refusal, never a 500.

    Three kinds of failure, told apart because a caller acts on them differently:

    **No catalog is configured.** A fact about the deployment, not about the
    run: 409 `tiled_not_configured`, raised by `_resolve_stored_tables` before
    any network read and passed straight through. Retrying does not change it.

    **The catalog answered, and its answer was "no".** No run under that id, a
    run whose ``primary`` stream never landed, a stream with no table part —
    each a named refusal raised here or by `_resolve_stored_tables` and passed
    straight through.

    **The catalog did not answer at all.** Every line of the resolution reaches
    the Tiled server over the network — `from_uri` performs a handshake GET, the
    search is a query, and membership and part iteration both resolve against
    it — so a catalog that is configured but down, restarting, behind a rotated
    key, or simply slow raises from any of them. That is an ordinary operational
    state, not an exotic one, and it becomes 503 `tiled_unavailable` with the
    cause logged. The alternative is what this guard replaced: an unbranchable
    500 with a bare ``Internal Server Error`` body, on a route whose whole
    contract is that a caller can branch on ``detail.code``.

    503 rather than 502 for the outage, deliberately: 502 `export_failed` means
    "the catalog was reached and could not serialize this run", and collapsing
    the two would cost a caller the difference between "retry later" and "this
    run will never export". The figure route draws the same line one route over,
    wrapping `_tiled_run_snapshot` for exactly this reason.

    Only a table part is ever exported, never the run or the stream container:
    the pinned image's container family serves `application/json` alone, so a
    container-level format GET for CSV or parquet answers 406.

    Several table parts are refused rather than picked between, under their own
    `ambiguous_table` code — a caller told `nothing_stored` would act on the
    opposite of what happened, and this route's whole contract is that
    ``detail.code`` is branchable. `TiledWriter` writes one, so this cannot
    happen today — but the read path concatenates every table part's columns
    (`_row_part_columns`) while an export can serialize only one node, so
    silently taking the first would make the export a partial archive with
    nothing to say so, on the one route whose entire promise is completeness. A
    loud refusal on the day the assumption breaks is the point.
    """
    try:
        tables = _resolve_stored_tables(run_id)
    except HTTPException:
        # A refusal `_resolve_stored_tables` already named — the deployment has no
        # catalog, or the catalog answered.
        raise
    except Exception as exc:
        logger.warning(
            "export: the Tiled catalog could not be read for run %r", run_id, exc_info=True
        )
        raise refusal(
            REASON_TILED_UNAVAILABLE,
            f"The Tiled catalog could not be reached to look up this run: {exc}",
        ) from exc

    if not tables:
        raise refusal(
            REASON_NOTHING_STORED,
            f"Run {run_id!r} stored no row table, so there is nothing to serialize.",
        )
    if len(tables) > 1:
        raise refusal(
            REASON_AMBIGUOUS_TABLE,
            f"Run {run_id!r} stored {len(tables)} row tables; an export serializes one "
            "node, and serving part of an archive without saying so is not an option.",
        )
    return tables[0]


@app.get("/runs/{run_id}/export")
def export_run_data(run_id: str, format: str = "csv") -> Response:
    """Download one stored run's rows as a file: CSV written here, parquet relayed.

    This route resolves which node holds the run's rows. CSV is written here
    (`_csv_export`): the table is read from the catalog and every cell is
    spelled by the data route's rule (`_json_rows`), one field per column, so a
    run as CSV reads the same whichever button produced it. Parquet is Tiled's
    own serializer, asked for through the catalog's format GET and relayed.
    Neither path has a row limit or a column filter. A caller that wants the
    parsed, bounded, live-comparable view of a run reads `GET /runs/{id}/data`;
    this route is for getting the recorded run *out*, whole, into a tool that
    reads files.

    Two consequences of that division are worth stating, because they are the
    two ways this answer legitimately differs from the data route's:

    - **Every stored column is present**, including `seq_num`, `time`, and the
      per-signal `ts_*` timestamps that `_data_columns` projects away. Those
      columns exist in the archive and an export is the archive.
    - **Non-scalar signals survive.** A waveform is stored as a list-valued
      column. In CSV it is one field holding its whole JSON list, a gap inside
      it ``null``; in parquet it is a native list column. A refused cell reads
      ``refused: <reason>`` in CSV.

    ``format`` is a short alias, ``csv`` or ``parquet`` — the two the pinned
    server image serves for every table a run can produce (see
    `_EXPORT_FORMATS`). Anything else is refused by name rather than passed
    through, so an unsupported request is answered by this process with the list
    of what works instead of by the catalog with a 406.

    Total by construction, like the data and figure routes: every failure is a
    ``{"code", "detail"}`` body under a status that says which kind it is —
    400 `unsupported_format`, 404 `unknown_run`, 409 `tiled_not_configured`,
    409 `nothing_stored`, 409 `ambiguous_table`, 503 `tiled_unavailable`,
    502 `export_failed`. The three 409s are settled refusals that retrying will
    not change — no catalog in this deployment, nothing to serialize, more than
    one thing — told apart because a caller acts on each differently; 503 is the
    one retryable answer. The two network ones split the
    catalog's failures where a caller can act on the difference: 503 is "could
    not be reached at all, retry later" (`_stored_table_node` owns it, for the
    whole resolution), 502 is "was reached and could not serialize this run",
    which retrying will not fix. Both are catch-alls over an exception the
    catalog raised, because it is a separate process over a network and the ways
    that call can fail are not this module's to enumerate.

    Serving is unbounded by design and the payload is held in memory — more than
    once at peak, not once: for parquet, Tiled's client reads the whole response
    body into `bytes` before writing it into this route's buffer; for CSV, the
    read table and the document text are both held before the encoded bytes go
    into it; and the buffer is copied again on the way into the response.
    Roughly three times the file, briefly.
    That is affordable because a run is bounded, not a stream — the same bound the
    rest of this module relies on — but the multiplier is what to size against,
    not the file.

    ``tiled`` and its Bluesky client plugin stay imported below the routes
    (`_tiled_client`, `_newest_run_node`), so this route adds nothing to the
    module's import closure (`_BRIDGE_ONLY_MODULES`).
    """
    media_type = _EXPORT_FORMATS.get(format)
    if media_type is None:
        raise refusal(
            REASON_UNSUPPORTED_FORMAT,
            f"{format!r} is not an export format; this bridge serves "
            f"{', '.join(sorted(_EXPORT_FORMATS))}.",
        )

    node = _stored_table_node(run_id)

    buffer = io.BytesIO()
    try:
        if format == "csv":
            buffer.write(_csv_export(node).encode())
        else:
            node.export(buffer, format=media_type)
    except Exception as exc:
        logger.warning("export: serializing run %r as %s failed", run_id, format, exc_info=True)
        raise refusal(
            REASON_EXPORT_FAILED,
            f"The Tiled catalog could not serialize this run as {format}: {exc}",
        ) from exc

    return Response(
        content=buffer.getvalue(),
        media_type=media_type,
        headers={"Content-Disposition": _content_disposition(run_id, format)},
    )


def _csv_export(node: Any) -> str:
    """One stored table part as a CSV document, every cell by the data route's rule.

    The table is read with dask's ``dataframe.convert-string`` off, for the
    reason `_primary_table` gives: with it on, an array cell reaches this
    process as numpy's text of the array, which past 1000 samples is the
    shortened ``[0. 1. ... 1023.]`` form. Every stored column is kept, in the
    order the catalog declares.
    """
    import dask

    with dask.config.set({"dataframe.convert-string": False}):
        frame = node.read()
    return _csv_document([str(column) for column in frame.columns], _json_rows(frame))


def _csv_document(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """A header row and one row per record, RFC 4180 quoting, CRLF line ends."""
    import csv

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(columns)
    writer.writerows([_csv_field(cell) for cell in row] for row in rows)
    return out.getvalue()


def _csv_field(cell: Any) -> str:
    """One JSON reading value or refusal as the unquoted text of its CSV field.

    The spelling the panel's own CSV export writes for the same wire value: no
    value is an empty field, a refusal is ``refused: <reason>``, text is
    itself, and anything else is its JSON (`_csv_json`) — an array as its whole
    list, a gap inside it ``null``, a boolean ``true``/``false``, a number as
    `_csv_number` spells it. The panel names a non-finite number only when it
    holds one, and the data route never hands it one: its encoder writes NaN
    and infinity as ``null``, the value the panel receives. So both files
    write a non-finite scalar as an empty field and a non-finite sample inside
    an array as ``null``.
    """
    if cell is None:
        return ""
    if isinstance(cell, dict) and isinstance(cell.get("refused"), str):
        return f"refused: {cell['refused']}"
    if isinstance(cell, str):
        return cell
    text = _csv_json(cell)
    return "" if text == "null" else text


def _csv_json(value: Any) -> str:
    """*value* as JSON text whose every number is spelled by `_csv_number`."""
    from pydantic_core import to_json

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _csv_number(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_csv_json(element) for element in value) + "]"
    return to_json(value, inf_nan_mode="null").decode()


def _csv_number(value: int | float) -> str:
    """One number of a CSV field, spelled as the panel's JavaScript spells it.

    The panel receives every number as a JavaScript number, one type for
    integers and floats alike, and writes it as ECMAScript's Number-to-String
    does; so a float here is spelled the same way: the shortest digits that
    read back to the same float (the digits `repr` finds), laid out without a
    trailing ``.0`` (``2``), negative zero as ``0``, plain notation from
    ``0.000001`` up to below ``1e21`` (``100000000000000000000``) and exponent
    notation outside it with an explicit sign (``1e-7``, ``1e+21``,
    ``1.5e+300``). NaN and infinity are ``null``. An integer is all its
    digits, past 2**53 too; the panel cannot keep those, as a JavaScript
    number rounds an integer that large.
    """
    import math

    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        return "null"
    if value == 0:
        return "0"
    mantissa, _, exponent = repr(abs(value)).partition("e")
    whole, _, fraction = mantissa.partition(".")
    digits = (whole + fraction).lstrip("0")
    point = len(whole) + int(exponent or 0) - (len(whole + fraction) - len(digits))
    digits = digits.rstrip("0")
    sign = "-" if value < 0 else ""
    if len(digits) <= point <= 21:
        return sign + digits + "0" * (point - len(digits))
    if 0 < point <= 21:
        return f"{sign}{digits[:point]}.{digits[point:]}"
    if -6 < point <= 0:
        return f"{sign}0.{'0' * -point}{digits}"
    scale = point - 1
    head = digits[0] + (f".{digits[1:]}" if len(digits) > 1 else "")
    return f"{sign}{head}e{'+' if scale >= 0 else '-'}{abs(scale)}"


# ---------------------------------------------------------------------------
# Run figures
# ---------------------------------------------------------------------------


class _CachedFigure(NamedTuple):
    """What the settled-figure cache stores: the served figure plus check data.

    `figure_cache` stores values opaquely, so the route wraps what it needs
    beside the figure: ``total_seen`` lets the live branch re-validate a hit
    against the buffer snapshot it already holds (a recycled run id whose
    eviction has not landed yet shows up as a row-count mismatch — a free
    check, costing no extra source read), and ``run_uid`` is carried on Tiled
    entries for logging only.
    """

    figure: Figure
    total_seen: int
    run_uid: str | None


def _decimate_figure(figure: Figure) -> Figure:
    """Bound every lines/bars series to `DEFAULT_MAX_POINTS`, truthfully flagged.

    Mutates *figure* in place and returns it. Only marks that actually exceed
    the budget are touched — an already-bounded mark keeps whatever
    ``decimated``/``source_points`` truth its author set, and a touched mark's
    aggregates are recomputed from its per-series truth. `BarsMark` carries no
    `Point` list, so its values ride through `decimate` as index-valued points
    and the kept indices select the surviving category/value pairs — same
    stride, same endpoint rule, and a ``None`` value survives as a gap.
    """
    for panel in figure.panels:
        mark = panel.mark
        if isinstance(mark, LinesMark):
            if not any(len(series.points) > DEFAULT_MAX_POINTS for series in mark.series):
                continue
            mark.series = [
                series
                if len(series.points) <= DEFAULT_MAX_POINTS
                else Series(
                    label=series.label,
                    **decimate(
                        series.points,
                        source_points=series.source_points,
                        decimated=series.decimated,
                    )._asdict(),
                )
                for series in mark.series
            ]
            mark.decimated = any(series.decimated for series in mark.series)
            mark.source_points = sum(series.source_points for series in mark.series)
        elif isinstance(mark, BarsMark) and len(mark.values) > DEFAULT_MAX_POINTS:
            indexed = [Point(x=float(i), y=value) for i, value in enumerate(mark.values)]
            thinned = decimate(indexed, source_points=mark.source_points, decimated=mark.decimated)
            kept = [int(point.x) for point in thinned.points]
            mark.categories = [mark.categories[i] for i in kept]
            mark.values = [mark.values[i] for i in kept]
            mark.decimated = thinned.decimated
            mark.source_points = thinned.source_points
    return figure


def _stamp_name(plan_stamp: Any) -> str | None:
    """The stamp's plan name, or ``None`` unless it is an actual string.

    The stamp is opaque data off a document: a malformed one (non-dict, or a
    name that is a list/number) must degrade to `plan_identity_unavailable`
    like any other unusable identity — never reach a catalog lookup or a cache
    key, where a non-str, possibly unhashable name would raise.
    """
    if not isinstance(plan_stamp, dict):
        return None
    name = plan_stamp.get("name")
    return name if isinstance(name, str) else None


def _role_channels(spec: PlanSpec[Any], params: Any) -> tuple[list[str], list[str]]:
    """The movable and the recorded channels *params* supplies, as two lists.

    `_declared_channels`' counterpart for the read routes, which need the
    channels apart rather than interleaved and labelled: the movable channels
    pick the default figure's x axis and the run's independent variable for
    `analysis`; the recorded ones -- readable, then triggered, since the run
    records both -- order the figure's panels and are what the statistics are
    computed for. Same single authority — `PlanSpec.roles` says
    whether the plan declared anything at all, `plan_fields.collect_channels`
    says which names the parameters put in the declared fields.

    Best-effort and never raises. Role context only chooses an x axis, so a run
    whose stamped parameters no longer validate — or a schema whose walk goes
    wrong — must still get its row-index figure rather than turn a route's
    promised 200 into a 500. Parameters are validated first when they still can
    be, so a channel supplied by a field default rather than by the stamp is
    seen; a stamp that no longer validates is walked exactly as it was stored.
    """
    if not spec.roles:
        return [], []
    try:
        walked: Any = params
        with suppress(ValidationError):
            walked = spec.schema.model_validate({} if params is None else params)
        recorded = collect_channels(spec.schema, walked, READABLE_ROLE)
        recorded += [
            name
            for name in collect_channels(spec.schema, walked, TRIGGERED_ROLE)
            if name not in recorded
        ]
        return collect_channels(spec.schema, walked, MOVABLE_ROLE), recorded
    except Exception:
        logger.warning(
            "could not read plan %r's declared channels; the default figure falls back to "
            "row index and the run's payload carries no statistics",
            spec.name,
            exc_info=True,
        )
        return [], []


def _compose_figure(
    *,
    columns: list[str],
    rows: list[Any],
    total_seen: int,
    plan_stamp: Any,
    partial: bool,
    source: Literal["live", "tiled"],
    units: Mapping[str, str],
    objects: Mapping[str, Sequence[str]],
) -> tuple[Figure, bool]:
    """One source snapshot in, one servable figure out — total, never raises.

    Returns ``(figure, cacheable)``. ``cacheable`` is False only when the
    figure describes a *transient* failure of this process rather than a truth
    about the run — today, a plan catalog that raised — so the route must not
    stick it to a settled run; every other outcome, genuine no-owner lookups
    included, caches normally.

    Every fallback is the default figure carrying its machine-readable
    ``reason``; ``partial`` and ``source`` are stamped from the SOURCE's truth
    on every path, plan-rendered figures included — a `render` is handed the
    `RowWindow`, which says how much of the run its rows are but not which
    store they came from or whether it is still producing them, so both of a
    rendered figure's own values are placeholders by convention (see
    `plans_core/orm.py`).

    Every default figure built once the run's plan is known is handed that
    plan's declared channels (`_role_channels`), so the stand-in view plots
    against the run's own movable rather than against row index. Reading the
    declaration cannot change which reason is served: the ladder is walked in
    the same order either way, and a declaration that cannot be read at all
    degrades to no role context — the row-index figure — never to a failure.

    ``units`` is each column's declared unit as the source holds it; the
    `RowWindow` a render is handed carries it, and every figure served from
    here has its axes' units stated from it by `bind_units`, before
    decimation, on every path. ``objects`` is the columns each device recorded,
    through which a default figure finds a declared detector's results.

    The reason ladder, in the order it is walked:

    - ``plan_identity_unavailable`` — no plan stamp on the source, a stamp
      with no name (a run enqueued before stamping existed, or driven directly
      at the worker), or a malformed stamp whose name is not a string. The
      stamp is the ONLY identity source; the run record is never consulted.
    - ``no_render`` — the stamped name has no current owner in the plan
      catalog (removed or renamed since the run), its spec carries no
      ``render``, or the catalog itself failed to load (logged; the one
      non-cacheable case). Figures are always computed by the plan code
      *currently* owning the name.
    - ``render_not_supported_for_session_plans`` — the name resolves to a
      session/unreviewed spec. Decided on provenance, not on ``render is
      None``, so the authoring agent learns *why* rather than seeing a plain
      ``no_render``.
    - ``params_mismatch`` — the stamped kwargs no longer validate against the
      plan's current schema (schema drift since the run), or the source
      snapshot itself is structurally broken (`rows_from_columnar` refuses a
      window claiming more rows than its run, or ragged rows — same treatment:
      the stored shape no longer matches what the code expects).
    - ``render_failed`` — the plan's `render` raised, returned a non-`Figure`,
      returned a figure `bind_units` refuses (a unit set by hand, an axis
      bound to a column the rows do not hold), or produced marks whose
      decimation truth is inconsistent.
    """
    try:
        window = rows_from_columnar(columns, rows, total_seen, units)
    except ValueError:
        logger.warning("figure: malformed row snapshot; serving the default figure", exc_info=True)
        window = RowWindow(
            rows=[], columns=list(columns), rows_complete=False, total_seen=max(total_seen, 0)
        )
        figure = _decimate_figure(
            bind_units(
                default_figure(
                    window, reason=REASON_PARAMS_MISMATCH, partial=partial, source=source
                ),
                window,
            )
        )
        return figure, True

    def _default(reason: str, roles: tuple[Sequence[str], Sequence[str]] = ((), ())) -> Figure:
        movable, readable = roles
        return _decimate_figure(
            bind_units(
                default_figure(
                    window,
                    reason=reason,
                    partial=partial,
                    source=source,
                    movable=movable,
                    readable=readable,
                    objects=objects,
                ),
                window,
            )
        )

    plan_name = _stamp_name(plan_stamp)
    if plan_name is None:
        return _default(REASON_PLAN_IDENTITY_UNAVAILABLE), True

    try:
        from .plan_loader import get_facility_plans

        spec = get_facility_plans().plans.get(plan_name)
    except Exception:
        # A failing catalog is this process's transient trouble, not a truth
        # about the run — hence cacheable=False, so it never sticks to a
        # settled run the way a genuine no-owner lookup legitimately would.
        logger.warning(
            "figure: plan catalog unavailable; serving the default figure", exc_info=True
        )
        return _default(REASON_NO_RENDER), False
    if spec is None:
        return _default(REASON_NO_RENDER), True

    # Every path below has a spec, so every default figure below is role-aware:
    # a session plan's view and a mismatched-params view get the run's own x
    # axis exactly as a shipped plan's does. The declaration is read off the
    # stamped kwargs, which is all a run that never rendered ever supplies.
    kwargs = plan_stamp.get("kwargs")
    roles = _role_channels(spec, kwargs)

    if spec.provenance in ("session", "unreviewed"):
        return _default(REASON_RENDER_NOT_SUPPORTED_FOR_SESSION_PLANS, roles), True
    if spec.render is None:
        return _default(REASON_NO_RENDER, roles), True

    try:
        params = spec.schema.model_validate({} if kwargs is None else kwargs)
    except ValidationError:
        return _default(REASON_PARAMS_MISMATCH, roles), True

    try:
        rendered = spec.render(window, params)
        if not isinstance(rendered, Figure):
            raise TypeError(f"render returned {type(rendered).__name__}, not a Figure")
        figure = _decimate_figure(
            bind_units(rendered.model_copy(update={"partial": partial, "source": source}), window)
        )
        return figure, True
    except Exception:
        logger.warning(
            "figure: plan %r render failed; serving the default figure",
            plan_name,
            exc_info=True,
        )
        return _default(REASON_RENDER_FAILED, roles), True


@app.get("/runs/{run_id}/figure")
def get_run_figure(run_id: str) -> dict:
    """A run's figure: its plan's own view of the rows, or the default view.

    Total over known runs — every run a DATA source knows has a figure, and
    every degradation is a 200 default figure with a machine-readable
    ``reason`` (this route is polled at 1 Hz; a flaky catalog must never
    become a 500). ``partial`` and ``source`` are always present. 404 only
    when neither the live buffer nor Tiled knows the run — byte-for-byte
    `get_run_data`'s 404; the run RECORD is never consulted anywhere here (it
    would need an awaited manager RPC from this sync def, could raise on a
    never-non-200 route, and would make /figure and /data disagree about a
    pending run).

    Settledness comes from the SOURCE only — the live buffer's ``partial``
    flag, or the stop document's presence in Tiled — never from the run
    record, whose terminal status can precede the last rows and survives a
    re-run of an interrupted item under the same run id. Settled figures are
    cached (`figure_cache`) so a second GET on a settled Tiled run issues zero
    Tiled calls; recycled run ids are handled by the document plane's
    invalidate-on-write eviction plus the generation compare-and-set on store.
    Live runs recompute per tick — ~50 ms end-to-end at facility scale, of
    which the vectorized fit is ~15 ms.

    A plain sync ``def`` (threadpool, like `get_run_data`) — no awaits, no
    single-flight; losers of a cache race simply recompute.
    """
    # Generation before the source snapshot: if an eviction (a new start doc
    # for this id) lands between the two reads, the CAS put below must lose.
    # Read the other way around, a snapshot of the OLD rows could be stored
    # under the NEW generation — a poisoned settled entry.
    generation = figure_cache.snapshot_generation(run_id)

    buf = live_rows.get(run_id)
    if buf is not None:
        plan_stamp = buf.plan
        partial = bool(buf.partial)
        key = figure_cache.make_key(run_id, _stamp_name(plan_stamp), "live")
        if not partial:
            cached = figure_cache.get(key)
            if isinstance(cached, _CachedFigure) and cached.total_seen == buf.total_seen:
                return cached.figure.model_dump()
        figure, cacheable = _compose_figure(
            columns=buf.columns,
            rows=buf.rows,
            total_seen=buf.total_seen,
            plan_stamp=plan_stamp,
            partial=partial,
            source="live",
            units=buf.units,
            objects=buf.objects,
        )
        if not partial and cacheable:
            figure_cache.put(key, _CachedFigure(figure, buf.total_seen, None), generation)
        return figure.model_dump()

    cached = figure_cache.get_for_source(run_id, "tiled")
    if isinstance(cached, _CachedFigure):
        logger.debug(
            "figure: settled Tiled cache hit for run %r (run_uid=%s)", run_id, cached.run_uid
        )
        return cached.figure.model_dump()

    try:
        snapshot = _tiled_run_snapshot(run_id)
    except Exception:
        # `partial=True` because settledness is unknowable without the source:
        # the panel keeps its last good figure and keeps polling, which is the
        # behavior that recovers when the catalog does.
        logger.warning(
            "figure: Tiled read failed for run %r; serving the default figure",
            run_id,
            exc_info=True,
        )
        window = RowWindow(rows=[], columns=[], rows_complete=False, total_seen=0)
        return bind_units(
            default_figure(window, reason=REASON_SOURCE_UNAVAILABLE, partial=True, source="tiled"),
            window,
        ).model_dump()

    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"unknown run {run_id!r}")

    plan_stamp = snapshot.plan
    figure, cacheable = _compose_figure(
        columns=snapshot.columns,
        rows=snapshot.rows,
        total_seen=snapshot.total_seen,
        plan_stamp=plan_stamp,
        partial=snapshot.partial,
        source="tiled",
        units=snapshot.units,
        objects=snapshot.objects,
    )
    if not snapshot.partial and cacheable:
        figure_cache.put(
            figure_cache.make_key(run_id, _stamp_name(plan_stamp), "tiled"),
            _CachedFigure(figure, snapshot.total_seen, snapshot.run_uid),
            generation,
        )
    return figure.model_dump()
