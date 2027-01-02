"""Real-container end-to-end proof of the whole Bluesky *queue* stack.

This is the acceptance instrument for the queue-backed plan stack: a fresh
``osprey init`` + ``osprey build`` of the shipped ``demo`` preset,
deployed with ``osprey up --dev``, driven through the surface an operator (or
the agent, or a panel) actually uses -- ``PATCH /draft`` -> ``POST /queue/items``
-> ``POST /queue/start`` -> ``GET /runs`` -> ``GET /runs/{id}/data`` -- against
real containers: the bluesky bridge, the ``bluesky-queueserver`` RE Manager,
its Redis, the co-deployed Tiled catalog, the Virtual Accelerator soft-IOC,
and the bluesky-web sidecar.

Why this file exists at all: every other test of this stack drives a *mocked*
queue client. Those cover OSPREY's half of a two-party contract. The manager,
Redis durability, the CurveZMQ control socket, the document plane, and the
capability record's dependence on the deployed connector are the other half,
and only a real deploy exercises them.

**The preset is the subject, not a fixture detail.** ``demo``
baselines ``control_system.type`` on its stand-in, so this module
deliberately does NOT override it (unlike ``tests/e2e/_orm_stack.py``, written
when ``mock`` was the default): stage 1 asserts the *shipped baseline* is the
executable one. The three ``--override`` entries and four ``--set`` ports are
host-hygiene only -- drop the event-dispatcher/web-terminal stacks this proof
never touches, and move every published port off the defaults so this can run
on a shared dev machine beside an already-deployed tutorial stack.

The one edit that is not host hygiene: the deployed stack leaves out the
agent's knowledge services (``_orm_stack.KNOWLEDGE_SERVICES_OFF``: qmd, the
graph store, ARIEL's Postgres, the record's ClickHouse). Nothing here reads
them, and with them the stack runs a 72 GB runner out of disk. Stage 0 keeps
the claim about the shipped preset without deploying it.

Stages, in order, each an independently-reportable test:

0. ``test_0_the_shipped_preset_*`` -- the preset with only the host edits
   renders, and its services are the deployed stack's plus the knowledge
   services, nothing else. Render only; qmd with its models is proven in
   the ``qmd-sidecar-e2e`` CI lane.
1. ``test_1_capability_*``       -- bridge ``/health`` and the sidecar's
   ``/bridge/health`` relay both report ``can_execute: true`` / ``executable``.
2. ``test_2_shipped_preset_*``   -- the preset arms the queue at boot
   (``bluesky.queue_autostart``): an unarmed add is refused
   ``launch_token_invalid``; ``test_2_stop_*`` -- the ungated Stop disarms it,
   which is the stopped queue stages 2-3 are written against.
   ``test_2_enqueue_*``          -- two grid scans from two draft revisions; a
   second enqueue of the SAME revision is refused ``draft_revision_already_launched``.
   ``test_2_preflight_*``        -- ``POST /plans/{name}/preview`` walks the plan
   in the real worker and moves nothing: the declared channels with their roles,
   the exact move total, the cap, and one answer shape even for an unknown plan.
3. ``test_3_start_*``            -- ``POST /queue/start`` is token-gated
   (``launch_token_invalid``), the queue drains STRICTLY SERIALLY, live rows
   accumulate at the poller's ~1 s cadence while a plan runs, and the started
   run publishes the point count its plan DECLARED. Two of the stage's starts
   come from the MCP queue TOOL rather than from this module's own client,
   recorded through a loopback hop: the queue an approval prompt bound rides
   on the wire as ``expected_plan_queue_uid`` and the bridge judges the start
   on it, while a start nothing bound names no queue at all.
4. ``test_4_results_*``          -- both runs' data reads back off the live
   buffer (``run_uid: null``, the live path), each carrying the six-key
   analysis block keyed on the plan's declared movable channel.
5. ``test_5_session_plan_*``     -- author -> validate (PASS + uploaded) ->
   stage in the draft -> armed enqueue, which on the queue stage 3 left armed
   IS the drain (no Start), with the author's own channel roles
   and the declared metadata fields served back by the catalog; a session plan whose
   validated bytes no longer match disk is refused ``session_plan_unvalidated``;
   and a write carrying a retired metadata key is refused outright.
6. ``test_6_abort_*``            -- the emergency halt: a long run is aborted
   with NO token, its record reaches ``stopped``, the abort DISARMS the queue,
   the manager returns to a startable state, and an abort with nothing running
   is ``nothing_running``.
7. ``test_7_restart_*``          -- restarting ONLY the bridge preserves queue
   and history (they live in Redis, not in the bridge), the completed runs'
   data now serves off the DURABLE Tiled path (``run_uid`` populated), and that
   stored table exports as a real CSV and parquet file.
8. ``test_8_in_process_flip_*``  -- serve the simulator in process + rebuild +
   redeploy: every container still healthy, ``/health`` still 200 but
   ``can_execute: false`` / ``browse_only_connector``, and enqueue refused --
   a browse-only deployment never holds items it could never run.
9. ``test_9_security_*``         -- Redis is unreachable from ``osprey-network``;
   the queueserver CONTROL socket refuses a client without the server public
   key (the SOLE credential -- see below); and the document plane refuses a
   publisher with no client certificate.

**Refusals are asserted on ``detail.code``, never on the status code alone.**
Every refusal this stack emits is ``{"detail": {"code": <machine-readable>,
"detail": <sentence>, ...}}``; a status-code-only assertion passes while the
body drifts, which is exactly the class of regression this file is here to
catch.

**Ordering is load-bearing, and the fixture is module-scoped**: one build and
one deploy back every stage (a per-test deploy would take hours). Later stages
consume earlier ones' run ids through the module-level ``_S`` state object and
``pytest.skip`` when a prerequisite never happened, so a failure in stage 3
reports as one failure plus honest skips rather than eight cascading errors.
Stage 8 leaves the deployment on the simulator in process on purpose -- it is the
last stage that needs an executable one, and stage 9's probes are connector-
independent.

**Not asserted, deliberately**: a bridge restart mid-run loses that run's live
rows until its next start document. That is CORRECT -- live rows are in-process
and the queue/history are the Redis-durable part -- so stage 7 restarts only
between runs and reads the completed runs back through Tiled.

**Control-socket credential model** (drives stage 9): the RE manager runs
``CURVE_SERVER=1`` with no authenticator and no client allowlist, while
``bluesky-queueserver-api``'s client authenticates with a FIXED keypair
compiled into the package. The server PUBLIC key is therefore the SOLE
credential for driving the queue -- which is why stage 9 probes the control
socket *without* it, and why that key must never reach panels, the sidecar, or
a log line.

CONTAINER SAFETY: every docker invocation below names an EXACT container,
image, or network belonging to this test's own project. Never a wildcard,
never ``system prune``. Teardown goes through the shipped ``osprey down``,
followed by exact-named removal of this project's own volumes
(``tests/e2e/_volumes.py``): ``down`` keeps them by design, and a rerun must
not inherit their state -- the queue itself lives in a Redis named volume.

Gating: needs Docker. Lives in ``tests/e2e/`` so the fast lane
(``pytest tests/ --ignore=tests/e2e``) never collects this ~20-minute
build+deploy; run it by name --
``uv run pytest tests/e2e/test_bluesky_queue_e2e.py -v``.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.services.bluesky_bridge.analysis import REASON_RUN_IN_PROGRESS
from osprey.services.bluesky_bridge.app import PREVIEW_REASON_UNKNOWN_PLAN
from osprey.services.bluesky_bridge.plan_fields import (
    CHANNEL_ROLE_KEY,
    MOVABLE_ROLE,
    READABLE_ROLE,
)
from osprey.services.bluesky_bridge.plan_metadata import PlanMetadata
from osprey.services.bluesky_bridge.queue_backend import (
    FLIP_COMMAND,
    REASON_BROWSE_ONLY_CONNECTOR,
    REASON_EXECUTABLE,
    REASON_SESSION_PLAN_UNVALIDATED,
)
from tests.e2e import _facility_select, _orm_stack
from tests.e2e._deploy_support import (
    docker_inspect,
    env_value,
    format_failure,
    run_command,
    wait_for_container_health,
    wait_for_health,
)
from tests.e2e._volumes import remove_project_volumes
from tests.e2e.profile_edits import e2e_scenario_pin, set_pairs

# The fourteen keys every pre-flight answer carries, success or not: the approval
# gate reads `ok` and never a status code, so the shape cannot vary with the
# outcome.
_PREVIEW_KEYS = {
    "ok",
    "plan",
    "channels",
    "moves",
    "total_moves",
    "truncated",
    "move_cap",
    "writes",
    "total_writes",
    "stop_writes",
    "reason",
    "detail",
    "retryable",
    "plan_args",
}

# The six keys of a data read's analysis block, present whether or not the
# analysis itself is.
_ANALYSIS_KEYS = {"available", "reason", "x_channel", "x_column", "points", "channels"}

# ---------------------------------------------------------------------------
# Ports + names. Every published port is deliberately outside BOTH the
# thousand-port block a deployment claims from ``deployment.port_base``
# (10000-10999 at the default base, plus the VA's Channel Access 5064, the one
# port the base does not move) and every sibling e2e module's pinned port
# (18090/18095/18099/18101/18102/18103/18105/18106), so this module can run on
# a shared dev machine beside an already-deployed tutorial stack without
# touching -- or being blocked by -- anything it does not own.
#
# The list has to be COMPLETE to be worth anything: `osprey up` runs a host
# port preflight and aborts the whole deploy on the first service left inside
# the block, so one unmoved port takes every stage below down at fixture
# setup. The support services keep their historical pins -- each one's protocol
# default plus 20000 -- which the block never reaches, so a service that joins
# the stack later has an obvious slot.
# ---------------------------------------------------------------------------
BRIDGE_PORT = 18108
BRIDGE_URL = f"http://localhost:{BRIDGE_PORT}"
PANELS_PORT = 18096
PANELS_URL = f"http://localhost:{PANELS_PORT}"
TILED_PORT = 18191
VA_CA_PORT = 15064
POSTGRES_PORT = 25432
# The archiver's store, deployed by the preset's `va_archiver:` block.
MONGODB_PORT = 47017

PROJECT_NAME = "queue-e2e"
BRIDGE_CONTAINER = f"{PROJECT_NAME}-bluesky-bridge"
QUEUESERVER_CONTAINER = f"{PROJECT_NAME}-bluesky-queueserver"
REDIS_CONTAINER = f"{PROJECT_NAME}-bluesky-redis"
TILED_CONTAINER = f"{PROJECT_NAME}-bluesky-tiled"
PANELS_CONTAINER = f"{PROJECT_NAME}-bluesky-web"
VA_CONTAINER = f"{PROJECT_NAME}-virtual-accelerator"

# Every container this proof asserts healthy after the in-process flip (stage 8).
_STACK_CONTAINERS = (
    BRIDGE_CONTAINER,
    QUEUESERVER_CONTAINER,
    REDIS_CONTAINER,
    TILED_CONTAINER,
    PANELS_CONTAINER,
    VA_CONTAINER,
)

BRIDGE_IMAGE = _orm_stack.bridge_image(PROJECT_NAME)
VA_IMAGE = _orm_stack.va_image(PROJECT_NAME)
PANELS_IMAGE = _orm_stack.panels_image(PROJECT_NAME)

BUILD_TIMEOUT_SEC = 600
# The VA image compiles PyAT/softioc from source on a cold cache, and the
# bridge/queueserver share an image that bakes in the whole bluesky stack.
DEPLOY_UP_TIMEOUT_SEC = 2400
HEALTH_TIMEOUT_SEC = 420.0
CONTAINER_HEALTH_TIMEOUT_SEC = 240.0
# Opening the RE worker environment connects every substrate device over
# Channel Access, which takes tens of seconds on a cold stack.
WORKER_ENV_TIMEOUT_SEC = 300.0
# One queued plan's wall-clock budget, and the whole-queue drain budget.
RUN_TIMEOUT_SEC = 420.0
DRAIN_TIMEOUT_SEC = 900.0
# How long a document published straight at the bridge's 0MQ proxy may take to
# show up on the read surface (proxy hop + the dispatcher's poll).
DOC_PLANE_ARRIVAL_TIMEOUT_SEC = 45.0

# Grid sizes, calibrated against the real VA rather than guessed. One
# connector-mediated grid_scan point costs one VA publishing pass over every
# served channel: 0.33-0.67 s per point on the CI runner (measured: 604 points
# in 201-407 s). A lighter VA reaches 18 points/second, the fast end. Each
# constant holds at both ends of that range.
#
#   SHORT          — drains in seconds; used wherever only the fact of a
#                    completed run matters.
#   LIVE_SAMPLE    — must stay under way for TENS of seconds so ~1 s polling
#                    can actually observe rows accumulating. At 12 points the
#                    whole run finished between two polls and stage 3 failed
#                    for a sampling artifact, not a product fault. 300 points
#                    run at least ~17 s at the fast end and at most ~200 s at
#                    the slow end, under half of RUN_TIMEOUT_SEC.
#   LONG           — must still be running when stage 6 aborts it, with room
#                    for the abort's own pause-poll composition. At least
#                    ~220 s at the fast end; a slower pace only adds margin.
#
# All three sweep a narrow band inside the corrector's own channel_limits,
# derived from the built project (never a hardcoded channel).
SHORT_POINTS = 4
LIVE_SAMPLE_POINTS = 300
LONG_POINTS = 4000

_LAUNCH_TOKEN_HEADER = "X-Launch-Token"

#: The bridge's launch-token refusal, keyed by the status it answers with: 403
#: when a token is configured and the request carried none (or a wrong one),
#: 503 when no token is configured at all.
_TOKEN_REFUSAL_CODE_BY_STATUS = {403: "launch_token_invalid", 503: "launch_token_required"}

#: The sidecar is gated by WebAuthMiddleware like every interface app, so its
#: helper authenticates the way any non-browser operator client does: the
#: minted operator secret in this header. The bridge keeps its own, separate
#: launch-token gate above.
_OPERATOR_SECRET_HEADER = "X-Osprey-Terminal-Secret"

#: Set by the ``queue_stack`` fixture from the .env ``osprey up`` wrote; module
#: state rather than a fixture return so the plain helpers need no
#: threading-through.
_sidecar_secret: str | None = None


def _auth_headers() -> dict[str, str]:
    return {_OPERATOR_SECRET_HEADER: _sidecar_secret} if _sidecar_secret else {}


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("docker") is None, reason="docker not available"),
]


# ---------------------------------------------------------------------------
# Cross-stage state. Deliberately NOT a fixture: a fixture would have to be
# module-scoped to survive between tests anyway, and this makes the
# "stage N needs what stage M produced" dependency explicit at every
# `pytest.skip` call site.
# ---------------------------------------------------------------------------
@dataclass
class _Shared:
    run_short: str | None = None
    run_live: str | None = None
    run_session: str | None = None
    run_aborted: str | None = None
    # run id -> the rows read off the LIVE buffer, for the post-restart
    # Tiled comparison in stage 7.
    live_rows: dict[str, list[Any]] = field(default_factory=dict)
    live_columns: dict[str, list[str]] = field(default_factory=dict)
    session_plan_name: str | None = None


_S = _Shared()


@dataclass
class QueueStack:
    """Everything the stages need about the one deployment repo."""

    repo: Path
    osprey_bin: Path
    correctors: dict[str, tuple[str, str]]
    bpms: dict[str, str]
    limits: dict[str, Any]
    token: str
    #: The person approving each plan's write request (the switch is at
    #: ``asked``): a :class:`tests.e2e.sdk_helpers.WriteApprover`.
    approver: Any


# ---------------------------------------------------------------------------
# Process + HTTP helpers (same shapes as the sibling e2e modules)
# ---------------------------------------------------------------------------


def _request(
    base: str,
    path: str,
    method: str,
    body: dict[str, Any] | None = None,
    *,
    token: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, Any]:
    """One HTTP call, returning ``(status, parsed_body)`` for 2xx AND 4xx/5xx.

    Refusals carry the body this suite asserts on, so an ``HTTPError`` is a
    normal result here, never an exception to propagate.

    ``body=None`` on a POST sends a genuinely EMPTY body (``b""``, so the
    request still carries ``Content-Length: 0``) with NO content-type -- which
    is what the bodyless routes take, and what proves ``POST /queue/abort``
    needs no parameters at all. Passing ``data=None`` instead would make urllib
    emit a POST with no length header, which is a different (and less
    representative) request.
    """
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    elif method != "GET":
        data = b""
    if token:
        headers[_LAUNCH_TOKEN_HEADER] = token
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(  # localhost only
        f"{base}{path}", data=data, method=method, headers=headers
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            try:
                return resp.status, json.loads(raw.decode("utf-8"))
            except ValueError:
                return resp.status, raw.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw.decode("utf-8"))
        except ValueError:
            return exc.code, raw.decode("utf-8", errors="replace")


def _get(path: str, **kw: Any) -> tuple[int, Any]:
    return _request(BRIDGE_URL, path, "GET", **kw)


def _post(path: str, body: dict[str, Any] | None = None, **kw: Any) -> tuple[int, Any]:
    return _request(BRIDGE_URL, path, "POST", body, **kw)


def _sidecar_get(path: str, **kw: Any) -> tuple[int, Any]:
    return _request(PANELS_URL, path, "GET", extra_headers=_auth_headers(), **kw)


def _code_of(body: Any) -> Any:
    """The machine-readable refusal code off a bridge error body.

    Every refusal on this surface is ``{"detail": {"code": ..., ...}}``.
    Returns ``None`` rather than raising for any other shape, so an assertion
    failure reports the drifted body instead of a ``KeyError`` from the helper.
    """
    if not isinstance(body, dict):
        return None
    detail = body.get("detail")
    if isinstance(detail, dict):
        return detail.get("code")
    return None


def _detail_of(body: Any) -> dict[str, Any]:
    detail = body.get("detail") if isinstance(body, dict) else None
    return detail if isinstance(detail, dict) else {}


def _analysis_of(data: Any) -> dict[str, Any]:
    """The analysis block off a ``/runs/{id}/data`` body, shape-checked.

    Six keys, always the same six. An analysis that could not be produced is
    reported as ``available: false`` plus the reason it is not -- never by
    dropping keys, which would make every consumer guard for two shapes, and
    never by inventing statistics for a run that has none.
    """
    assert isinstance(data, dict), f"the data read is not an object: {data!r}"
    analysis = data.get("analysis")
    assert isinstance(analysis, dict), f"the data read carries no analysis block: {sorted(data)}"
    assert set(analysis) == _ANALYSIS_KEYS, f"the analysis key set drifted: {sorted(analysis)}"
    assert isinstance(analysis["available"], bool)
    assert isinstance(analysis["channels"], list)
    if analysis["available"]:
        assert analysis["reason"] is None, f"an available analysis names no reason: {analysis}"
        assert isinstance(analysis["x_channel"], str) and analysis["x_channel"]
        assert isinstance(analysis["x_column"], str) and analysis["x_column"]
    else:
        assert isinstance(analysis["reason"], str) and analysis["reason"], (
            f"an absent analysis must say WHY it is absent: {analysis}"
        )
        assert analysis["x_channel"] is None and analysis["points"] == 0
    return analysis


def _raw_get(path: str, timeout: float = 60.0) -> tuple[int, dict[str, str], bytes]:
    """A GET returning ``(status, headers, raw body)``, header names lowercased.

    The export route answers with bytes and headers rather than JSON -- a CSV
    body, a parquet body, a ``Content-Disposition`` -- none of which survives
    the JSON-parsing helpers above.

    HTTP header names are case-insensitive and this server sends them
    lowercase, but ``dict(resp.headers)`` drops the case-insensitive lookup the
    parsed message object provides. Lowercasing here keeps one spelling for
    callers instead of pinning whichever case the server happened to use.
    """
    req = urllib.request.Request(f"{BRIDGE_URL}{path}", method="GET")  # localhost
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


# ---------------------------------------------------------------------------
# Draft + queue helpers
# ---------------------------------------------------------------------------


def _grid_axis(stack: QueueStack) -> tuple[str, dict[str, Any]]:
    """The corrector every grid plan here sweeps, with its limits record.

    The corrector NAMES come from the device file the build staged; the band
    VALUES come from the limits table, which holds the records the facility
    tree authors and names no other channel. The two are not the same set, so
    the axis is the first staged corrector a record BOUNDS — indexing the
    table by the first staged name raises inside a fixture the stages cannot
    report from. Every plan's args and every check of what a plan swept take
    the axis from here, so the two cannot disagree.
    """
    axis = next(
        (
            (name, entry)
            for name, (sp_address, _rb) in stack.correctors.items()
            if isinstance(entry := stack.limits.get(sp_address), dict)
            and "min_value" in entry
            and "max_value" in entry
        ),
        None,
    )
    assert axis is not None, (
        "no staged corrector carries a limits record, so this plan has no "
        f"axis to sweep (staged correctors: {sorted(stack.correctors)})"
    )
    return axis


def _grid_args(stack: QueueStack, num_points: int) -> dict[str, Any]:
    """Minimal ``grid_scan`` args: one corrector axis, one BPM readback.

    The axis is ``_grid_axis``'s corrector. The sweep band is the middle half
    of that corrector's OWN limits record, so this never hardcodes a facility
    channel and never asks the reference monitor for a value outside its band.
    """
    axis_name, entry = _grid_axis(stack)
    lo, hi = float(entry["min_value"]), float(entry["max_value"])
    start = lo + 0.375 * (hi - lo)
    stop = lo + 0.625 * (hi - lo)
    return {
        "readbacks": [next(iter(stack.bpms))],
        "axes": [
            {"setpoint": axis_name, "start": start, "stop": stop, "num_points": num_points},
        ],
    }


def _patch_draft(plan_name: str, plan_args: dict[str, Any]) -> int:
    """Replace the shared draft with ``plan_name``/``plan_args``; return the revision.

    ``expected_plan_name`` is deliberately NOT sent: this suite is the only
    writer, and a compare-and-set here would turn an unrelated draft edit into
    a confusing 409 rather than the plain overwrite the stages intend.
    """
    status, body = _request(
        BRIDGE_URL,
        "/draft",
        "PATCH",
        {"plan_name": plan_name, "plan_args_patch": plan_args, "client_id": "queue-e2e"},
    )
    assert status == 200, f"PATCH /draft failed: {status} {body}"
    assert body["plan_name"] == plan_name, f"draft did not take the plan name: {body}"
    revision = body["revision"]
    assert isinstance(revision, int), f"no integer revision on the PATCH response: {body}"
    return revision


def _draft_snapshot() -> dict[str, Any]:
    status, body = _get("/draft")
    assert status == 200, f"GET /draft failed: {status} {body}"
    return body


def _enqueue(revision: int, *, token: str | None = None) -> tuple[int, Any]:
    """Add the draft at *revision* for :func:`_queue_owner`, whose switch the stack armed.

    The worker's writes follow the add's owner's switch: an ownerless add has
    no switch to follow and its first write is refused ``owner_unknown``.
    """
    from osprey.utils.owner_header import OWNER_HEADER

    return _post(
        "/queue/items",
        {"draft_revision": revision},
        token=token,
        extra_headers={OWNER_HEADER: _queue_owner()},
    )


def _queue_owner() -> str:
    """The login every queue add of this module names (``X-Osprey-Owner``)."""
    from osprey_connectors import posture_store

    owner = posture_store.current_owner()
    assert isinstance(owner, str) and owner, f"this process names no owner: {owner!r}"
    return owner


def _arm_queue_owner(repo: Path) -> None:
    """Turn :func:`_queue_owner`'s switch on for the simulator in the deployment's record.

    The preset's tier already allows writes (``control_system.writes:
    allowed``); the switch is the other half. Written through the production
    writers into the control tree the deploy provisions, before ``up`` so the
    worker reads it. At ``asked``, on purpose: every plan here asks for its
    write authorization and the stack fixture's approver answers, so each
    drain also proves the request, approve, run path.
    """
    import yaml

    from osprey.deployment.compose_generator import ensure_control_target_dir
    from osprey_connectors.types import TARGET_VA
    from tests.e2e.sdk_helpers import render_dir, set_switch_in_record

    config = yaml.safe_load((render_dir(repo) / "config.yml").read_text(encoding="utf-8"))
    owner = _queue_owner()
    ensure_control_target_dir(config, repo, owner, relative_to=repo)
    set_switch_in_record(repo, owner=owner, targets=[TARGET_VA])


def _enqueue_ok(revision: int, *, token: str | None = None) -> str:
    status, body = _enqueue(revision, token=token)
    assert status == 200, f"POST /queue/items failed: {status} {body}"
    run_id = body.get("run_id")
    assert run_id, f"no run_id in the enqueue response: {body}"
    assert body.get("revision") == revision, f"enqueue pinned a different revision: {body}"
    return str(run_id)


def _queue_snapshot() -> dict[str, Any]:
    status, body = _get("/queue")
    assert status == 200, f"GET /queue failed: {status} {body}"
    return body


def _run_record(run_id: str) -> tuple[int, Any]:
    return _get(f"/runs/{run_id}")


def _wait_for_run_status(
    run_id: str, wanted: tuple[str, ...], timeout: float, poll: float = 1.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        status, last = _run_record(run_id)
        if status == 200 and isinstance(last, dict) and last.get("status") in wanted:
            return last
        time.sleep(poll)
    raise AssertionError(
        f"run {run_id} never reached {wanted} within {timeout:.0f}s (last record: {last})"
    )


def _wait_for_manager_state(wanted: tuple[str, ...], timeout: float) -> str:
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = _queue_snapshot()["status"].get("manager_state")
        if last in wanted:
            return str(last)
        time.sleep(1.0)
    raise AssertionError(f"manager never reached {wanted} within {timeout:.0f}s (last: {last!r})")


def _wait_for_autostart(wanted: bool, timeout: float) -> None:
    """Block until the manager reports autostart ``wanted`` -- armed or stopped.

    The bridge applies ``bluesky.queue_autostart`` right after the worker
    environment opens, a moment `_wait_for_worker_environment` cannot see, so
    the fixture waits for the flag itself before any stage reads the posture.
    """
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = _queue_snapshot()["status"].get("queue_autostart_enabled")
        if bool(last) is wanted:
            return
        time.sleep(1.0)
    raise AssertionError(
        f"queue_autostart_enabled never read {wanted} within {timeout:.0f}s (last: {last!r})"
    )


def _disarm() -> dict[str, Any]:
    """The ungated Stop on an idle armed queue: nothing to stop after, so the
    halt IS the disarm. Returns the response so a caller can assert its shape."""
    status, body = _post("/queue/stop", timeout=60.0)
    assert status == 200, f"POST /queue/stop failed: {status} {body}"
    _wait_for_autostart(False, 30.0)
    return body


def _wait_for_worker_environment(timeout: float) -> dict[str, Any]:
    """Block until the manager reports an OPEN worker environment.

    Container health is not enqueue readiness. The bridge opens the RE worker
    environment in a background task deliberately excluded from readiness, and
    `POST /queue/items` validates against `plans_allowed` -- which the manager
    downloads from the worker only at that open. Enqueueing before it lands is
    refused 409 "not in the list of allowed plans", which reads like a
    permissions problem and is not one (the shipped permissions allow
    `[":.*"]`; the list was empty because the namespace was).

    `manager_state` is the wrong field to wait on -- it reads `idle` both
    before the environment has ever opened and after it is up.

    Spelled here rather than imported from `_queue_drive` for this module's
    standing reason: the acceptance instrument for the queue surface must not
    be written in terms of a helper that assumes that surface works.
    """
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = _queue_snapshot()["status"]
        if last.get("worker_environment_exists"):
            return dict(last)
        time.sleep(2.0)
    raise AssertionError(
        f"the RE worker environment never opened within {timeout:.0f}s -- the queue "
        f"cannot accept plans until it does (last manager status: {last!r})"
    )


# ---------------------------------------------------------------------------
# Fixture: one build, one deploy, for every stage
# ---------------------------------------------------------------------------


def _profile_edits() -> dict[str, Any]:
    """Host hygiene and CI sizing ONLY -- never ``control_system.type``.

    ``dispatch: null`` drops the event-dispatcher stack (Node + Claude CLI
    image) and ``modules.web_terminals.enabled: false`` drops the per-render
    web-terminal stack: neither is touched by this proof and both are slow to
    build (same convention as ``_orm_stack.profile_edits``). The preset's
    ``services:`` block holds the record archive, which runs the same project
    image, so it goes with the dispatch stack: ``services: {}`` is the spelling
    because a single service cannot be nulled. The config port key moves
    ariel-postgres -- a service the preset deploys unconditionally -- off the
    port a locally running deploy routinely holds.

    The archiver's MongoDB moves through ``va_archiver.port_host`` instead, and
    that difference is load-bearing: the archiver injector RENDERS
    ``services.mongodb.port_host`` from the profile block, so the same key set
    under ``config:`` here is written and then silently overwritten -- the
    deploy still tries to publish 27017 and `osprey up`'s port preflight aborts
    the whole stack. Only the host publish moves; both compose templates address
    the store in-network as ``archiver-mongodb:27017`` regardless.

    ``_orm_stack.VA_ARCHIVER_CI_KNOBS`` shrinks the archive the preset's
    ``va_archiver:`` block declares (see the constant). It is a sizing edit,
    not a behavioral one: the store and its recorder still deploy, still record,
    and still hold both tiers -- there is just far less seeded history to write
    first, none of which this proof reads. Nothing here touches what the stack
    IS, which is the property the docstring above is about: this module inherits
    ``control_system.type`` from the preset on purpose, so that a preset that
    stopped baselining on an executable machine would fail these stages rather
    than be papered over here.

    Written as flat dotted-string keys under ``config:`` (the preset's own
    convention): everything after ``config.`` is one key naming one leaf of
    the rendered config, so the rest of the ``services:`` block stays as the
    preset wrote it.
    """
    return {
        "dispatch": None,
        "services": {},
        "config": {
            "services.postgresql.port_host": POSTGRES_PORT,
            "modules.web_terminals.enabled": False,
        },
        "va_archiver": {
            **_orm_stack.VA_ARCHIVER_CI_KNOBS["va_archiver"],
            "port_host": MONGODB_PORT,
        },
    }


def _drain_leftover_queue_items() -> bool:
    """Empty the manager's PENDING queue before the stages start; whether it held any.

    The queue is Redis-backed, and that Redis lives in a compose NAMED VOLUME
    keyed on the project name. ``osprey down`` removes containers and
    networks but deliberately keeps every volume, so a second run of this module
    against the same project name inherits whatever the previous run left
    queued -- including,
    by design, the plan stage 6 aborted (upstream requeues an interrupted plan;
    see `runs._queue_status`). Stage 2 asserts the queue holds exactly the two
    items it enqueued, so inherited work would fail it for a reason that has
    nothing to do with the code under test.

    Draining is the honest fix rather than making those assertions relative:
    the properties under test are what this stack does with the work THIS run
    submits, and starting from a known state is what makes "exactly two items"
    mean something. HISTORY is deliberately left alone -- it is append-only,
    every stage that reads it looks up its own run ids, and clearing it would
    throw away the very durability stage 7 depends on.

    Only pending items are removed, one by one through the bridge's own
    ``DELETE /queue/items/{uid}`` -- never by reaching into Redis, which would
    be a different (and untested) path from the one an operator has.
    """
    queue = _queue_snapshot()
    leftovers = queue["items"]
    if not leftovers:
        return False
    print(  # surface inherited state in the run log
        f"[fixture] draining {len(leftovers)} queue item(s) left by an earlier run "
        f"(the Redis volume outlives `osprey down`)"
    )
    for item in leftovers:
        uid = item.get("item_uid")
        if not isinstance(uid, str):
            continue
        status, body = _request(BRIDGE_URL, f"/queue/items/{uid}", "DELETE")
        assert status == 200, f"could not drain leftover queue item {uid}: {status} {body}"

    remaining = _queue_snapshot()["status"]["items_in_queue"]
    assert remaining == 0, f"queue still holds {remaining} item(s) after draining leftovers"
    return True


def _init_and_build(repo: Path, edits: dict[str, Any]) -> None:
    """``osprey init`` the preset with ``edits`` and the ports below, then ``osprey build``.

    Two steps, because the surface has two: ``init`` writes the repo's source
    zone from the preset plus these edits, ``build`` renders build/ from it.
    Shared by the deployed stack and the shipped-preset render check, so the
    two differ only by the edits each passes.
    """
    osprey_bin = _orm_stack.find_osprey_console_script()
    init = run_command(
        [
            str(osprey_bin),
            "init",
            str(repo),
            "--preset",
            "demo",
            "--no-git",
            *e2e_scenario_pin(),
            *set_pairs(edits),
            "--set",
            f"virtual_accelerator.port={VA_CA_PORT}",
            "--set",
            f"virtual_accelerator.pva_port={_orm_stack.VA_PVA_PORT}",
            "--set",
            f"bluesky.port={BRIDGE_PORT}",
            "--set",
            f"bluesky.tiled_port={TILED_PORT}",
            "--set",
            f"bluesky_web.port={PANELS_PORT}",
            # This module's own thousand-port block (see
            # test_dispatch_deploy.py's 20700 note): everything not pinned
            # explicitly follows it instead of landing on a real deployment's
            # default 10000 block.
            "--set",
            "port_base=22000",
        ],
        cwd=repo.parent,
        timeout=BUILD_TIMEOUT_SEC,
    )
    if init.returncode != 0:
        pytest.fail(format_failure("osprey init", init))

    build = run_command(
        [str(osprey_bin), "build", "--repo", str(repo), "--skip-deps", "--skip-lifecycle", "--dev"],
        cwd=repo.parent,
        timeout=BUILD_TIMEOUT_SEC,
    )
    if build.returncode != 0:
        pytest.fail(format_failure("osprey build", build))


def _compose_services(repo: Path) -> set[str]:
    """Every service the render at ``repo`` would start."""
    services: set[str] = set()
    for compose in (repo / "build").rglob("docker-compose*.yml"):
        services |= set((yaml.safe_load(compose.read_text()) or {}).get("services") or {})
    return services


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[QueueStack]:
    """Init + build + ``osprey up --dev`` the whole queue stack; tear it down after.

    Deployed without the agent's knowledge services
    (``_orm_stack.KNOWLEDGE_SERVICES_OFF``): nothing in the queue stack reads
    them, and with them the stack does not fit a 72 GB runner.
    ``test_0_the_shipped_preset_differs_only_by_the_knowledge_services`` keeps
    the claim that this is the shipped preset's queue stack.
    """
    osprey_bin = _orm_stack.find_osprey_console_script()
    base = tmp_path_factory.mktemp("bluesky_queue_e2e")
    # The deployment repo. Its directory name IS the deployment name, so the
    # container/image names derived above still hold.
    repo = base / PROJECT_NAME
    _init_and_build(repo, _orm_stack.knowledge_services_off(_profile_edits()))

    # The repo root's `.env` — the deployment's whole secret store, and the file
    # `osprey up` refuses to start without. It is also where `up` mints
    # BLUESKY_LAUNCH_TOKEN, read back below. The plan devices are NOT here: they
    # reach the worker as the device file the build staged (read back below from
    # the render).
    _orm_stack.seed_repo_env(repo)
    _arm_queue_owner(repo)

    # Force fresh --dev builds so the deployed containers run CURRENT source
    # (`osprey up` does not pass --build to compose, so it would otherwise
    # reuse a stale cached image).
    _orm_stack.force_image_rebuild(BRIDGE_IMAGE, VA_IMAGE, PANELS_IMAGE)

    try:
        up = run_command(
            [str(osprey_bin), "up", "-d", "--dev"],
            cwd=repo,
            timeout=DEPLOY_UP_TIMEOUT_SEC,
        )
        if up.returncode != 0:
            pytest.fail(format_failure("osprey up -d --dev", up))

        wait_for_health(f"{BRIDGE_URL}/health", HEALTH_TIMEOUT_SEC, probe_timeout=5.0)
        wait_for_health(f"{PANELS_URL}/health", HEALTH_TIMEOUT_SEC, probe_timeout=5.0)
        wait_for_container_health(QUEUESERVER_CONTAINER, CONTAINER_HEALTH_TIMEOUT_SEC)
        wait_for_container_health(TILED_CONTAINER, CONTAINER_HEALTH_TIMEOUT_SEC)
        _wait_for_worker_environment(WORKER_ENV_TIMEOUT_SEC)
        # The preset arms the queue, and the bridge does so only once the
        # environment above is open -- wait for the posture too, so stage 2
        # reads the shipped default and not the moment before it lands. The
        # bridge never arms a queue that has plans in it, so leftovers go first
        # and a Start then arms the queue they kept stopped.
        if _drain_leftover_queue_items():
            status, body = _post(
                "/queue/start", token=env_value(repo, "BLUESKY_LAUNCH_TOKEN"), timeout=120.0
            )
            assert status == 200, f"arming the drained queue failed: {status} {body}"
        _wait_for_autostart(True, 120.0)

        # `osprey up` minted the sidecar's operator secret into the repo .env;
        # arm the sidecar helper with it before any stage talks to the gate.
        global _sidecar_secret
        _sidecar_secret = env_value(repo, "OSPREY_TERMINAL_SECRET")

        # Device names come from the device file the BUILD staged and the
        # worker mounts -- the build's Bluesky view of the facility file.
        # Reading it rather than re-deriving is what makes
        # the plans this test composes name exactly the devices the deployed
        # worker registered, and a change in that derivation show up here as a
        # real failure rather than a silently-diverging second copy of the logic.
        correctors, bpms = _orm_stack.staged_devices(repo)
        # Narrowed to the correctors and monitors the accelerator model wires,
        # in the file's own order. The stages drive the FIRST settable and read
        # the FIRST readable, and the staged file's order is the derivation's,
        # not a contract: derived from the knowledge graph it leads with
        # booster and transfer-line devices, which the accelerator model does
        # not couple -- a setpoint echo and a static monitor -- so a sweep of
        # one drains in seconds and the ~1 s liveness sampling test_3 rests on
        # never sees a row count advance. The grid sizes above are calibrated
        # against modelled devices.
        # Asked of THIS deployment's simulator view, not of the bundled tree:
        # the answer is about the channels these containers serve, and a
        # deployment harvested from a facility export wires an entirely
        # different set.
        modelled = _facility_select.claimed_addresses(_facility_select.repo_view(repo))
        correctors = {name: pair for name, pair in correctors.items() if pair[0] in modelled}
        bpms = {name: pv for name, pv in bpms.items() if pv in modelled}
        assert correctors, "the build staged no modelled settable device -- nothing to drive"
        assert bpms, "the build staged no modelled readable device -- nothing to read"

        limits = _orm_stack.channel_limits(repo)

        from tests.e2e.sdk_helpers import approving_write_requests

        with approving_write_requests(repo) as approver:
            yield QueueStack(
                repo=repo,
                osprey_bin=osprey_bin,
                correctors=correctors,
                bpms=bpms,
                limits=limits,
                token=env_value(repo, "BLUESKY_LAUNCH_TOKEN"),
                approver=approver,
            )
    finally:
        down = run_command([str(osprey_bin), "down"], cwd=repo, timeout=600)
        if down.returncode != 0:
            print(  # surface teardown issues in CI logs
                f"osprey down rc={down.returncode}\n{down.stdout}\n{down.stderr}"
            )
        # `osprey down` keeps volumes by design; drop this project's own so a
        # rerun cannot inherit their state (see tests/e2e/_volumes.py).
        remove_project_volumes(_orm_stack.project_prefix(PROJECT_NAME))


# ===========================================================================
# Stage 0 -- the deployed stack is the shipped preset's
# ===========================================================================

#: The services the shipped preset deploys and the stack above leaves out: the
#: agent's knowledge services (qmd for the docs and for ARIEL, the graph store,
#: ARIEL's Postgres, and the record's ClickHouse).
KNOWLEDGE_SERVICES = {"qmd-okf", "qmd-ariel", "graphdb", "postgresql", "agent_record_clickhouse"}


def test_0_the_shipped_preset_differs_only_by_the_knowledge_services(
    tmp_path: Path,
) -> None:
    """The preset with only this module's host edits renders, and is the stack plus
    the knowledge services.

    Render only, no images: the queue stages deploy the trimmed stack, and this
    is what keeps them about the shipped preset. A queue-stack service the
    preset drops or adds when its knowledge services are on, or a preset whose
    full render the build refuses, fails here.
    """
    shipped = tmp_path / "shipped" / PROJECT_NAME
    trimmed = tmp_path / "trimmed" / PROJECT_NAME
    shipped.parent.mkdir()
    trimmed.parent.mkdir()
    _init_and_build(shipped, _profile_edits())
    _init_and_build(trimmed, _orm_stack.knowledge_services_off(_profile_edits()))

    shipped_services = _compose_services(shipped)
    trimmed_services = _compose_services(trimmed)
    assert trimmed_services <= shipped_services, trimmed_services - shipped_services
    assert shipped_services - trimmed_services == KNOWLEDGE_SERVICES


# ===========================================================================
# Stage 1 -- capability
# ===========================================================================


@pytest.mark.usefixtures("stack")
def test_1_capability_is_executable_on_the_shipped_preset() -> None:
    """``/health`` reports an EXECUTABLE deployment -- with no connector override.

    The reason code is imported from ``queue_backend`` rather than spelled as a
    literal: the wire contract says consumers import these constants, and a
    hardcoded copy here would keep passing through a rename that broke every
    real consumer.
    """
    status, body = _get("/health")
    assert status == 200, f"GET /health failed: {status} {body}"
    assert body["status"] == "ok", f"bridge not ok: {body}"

    capability = body["capability"]
    assert capability["can_execute"] is True, (
        "the shipped demo preset must deploy EXECUTABLE (it baselines "
        f"control_system.type on the stand-in): {capability}"
    )
    assert capability["reason"] == REASON_EXECUTABLE, f"unexpected reason: {capability}"
    assert capability["detail"], "capability carries no operator-facing detail sentence"


@pytest.mark.usefixtures("stack")
def test_1_capability_relayed_verbatim_by_the_sidecar() -> None:
    """The sidecar's ``/bridge/health`` relays the bridge's record UNCHANGED.

    ``/bridge/health``, not ``/health`` -- the sidecar keeps the latter for its
    own container healthcheck. A deep-equality assert (not a spot-check on
    ``can_execute``) is what makes this a relay test: the sidecar must not
    reshape, summarize, or enrich the record.
    """
    bridge_status, bridge_body = _get("/health")
    relay_status, relay_body = _sidecar_get("/bridge/health")

    assert relay_status == 200, f"GET /bridge/health failed: {relay_status} {relay_body}"
    assert relay_body["capability"] == bridge_body["capability"], (
        "the sidecar reshaped the capability record instead of relaying it:\n"
        f"bridge ({bridge_status}): {bridge_body['capability']}\n"
        f"sidecar: {relay_body['capability']}"
    )
    assert relay_body["capability"]["reason"] == REASON_EXECUTABLE


def test_1_capability_never_leaks_the_control_socket_credential(stack: QueueStack) -> None:
    """Neither health surface may carry the queueserver public key.

    That key is the SOLE credential for the control socket (see the module
    docstring), so "public" is a misnomer: anything that reaches a panel or a
    log must not contain it.
    """
    public_key = env_value(stack.repo, "BLUESKY_QSERVER_ZMQ_PUBLIC_KEY")
    for label, (_status, body) in (
        ("bridge /health", _get("/health")),
        ("sidecar /bridge/health", _sidecar_get("/bridge/health")),
        ("bridge /queue", _get("/queue")),
    ):
        assert public_key not in json.dumps(body), (
            f"{label} leaked the queueserver control-socket public key"
        )


# ===========================================================================
# Stage 2 -- enqueue two plans from two draft revisions
# ===========================================================================


def test_2_shipped_preset_arms_the_queue(stack: QueueStack) -> None:
    """The shipped preset comes up ARMED: an add runs by itself, so an unarmed add is refused.

    ``demo`` pins ``bluesky.queue_autostart: true``, and the
    bridge applies it to the manager once the worker environment is open. On
    an armed queue the add is the write that puts a plan on hardware, so it is
    gated exactly like a Start: ``launch_token_invalid`` (403 with a token
    configured) or ``launch_token_required`` (503 with none), refused BEFORE
    anything is added -- the negative control below is that the queue is
    exactly as long as it was.
    """
    queue = _queue_snapshot()
    assert queue["status"].get("queue_autostart_enabled") is True, (
        f"the shipped preset must arm the queue at boot: {queue['status']}"
    )
    before = queue["status"]["items_in_queue"]

    revision = _patch_draft("grid_scan", _grid_args(stack, SHORT_POINTS))
    status, body = _enqueue(revision)
    assert status in (403, 503), (
        f"an unarmed add to an armed queue must be refused: {status} {body}"
    )
    assert _code_of(body) == _TOKEN_REFUSAL_CODE_BY_STATUS[status], (
        f"wrong refusal code on an unarmed add to an armed queue: {body}"
    )
    assert _detail_of(body).get("manager_state") == "idle", (
        f"the refusal must name the manager state that made the add armed: {body}"
    )
    after = _queue_snapshot()["status"]["items_in_queue"]
    assert after == before, f"the refused add left an item in the queue ({before} -> {after})"


@pytest.mark.usefixtures("stack")
def test_2_stop_disarms_the_idle_queue() -> None:
    """The ungated Stop on an idle armed queue is the disarm, said plainly.

    Nothing is running, so there is nothing to stop after: the response says
    ``stop_pending: false`` rather than dressing the disarm up as a pending
    halt, ``armed`` reads false, and the manager's flag follows. This is the
    stopped queue stages 2 and 3 are written against -- an add sits there until
    an armed Start.
    """
    body = _disarm()
    assert body.get("stop_pending") is False, (
        f"a Stop with nothing running must not report a pending stop: {body}"
    )
    assert body.get("armed") is False, f"a Stop must report the queue disarmed: {body}"
    assert isinstance(body.get("msg"), str) and body["msg"], (
        f"the Stop response carries no sentence for the operator: {body}"
    )
    assert _queue_snapshot()["status"].get("queue_autostart_enabled") is False


def test_2_enqueue_two_revisions_and_refuse_a_replay(stack: QueueStack) -> None:
    """Two plans from two draft revisions; the SAME revision cannot enqueue twice.

    The draft revision is the unit of "this exact plan, as the operator saw
    it": ``POST /queue/items`` takes ``plan_name``/``plan_args`` from the
    server-side snapshot AT that revision, never from the request body. Pinning
    one revision twice would put the same plan on hardware twice from a single
    human confirmation, so the second attempt is refused
    ``draft_revision_already_launched``.

    Both enqueues here are UNARMED (no token) on purpose: the test above
    stopped the queue, so an added item just sits there until an armed start
    -- the compose-now/arm-later half of the model, and stage 3 owns the
    arming half. (The armed half, where the add itself runs the plan, is
    stage 5's.)
    """
    if _queue_snapshot()["status"].get("queue_autostart_enabled"):
        pytest.skip("the queue is still armed -- the disarm test above did not take")
    revision_a = _patch_draft("grid_scan", _grid_args(stack, LIVE_SAMPLE_POINTS))
    _S.run_live = _enqueue_ok(revision_a)

    replay_status, replay_body = _enqueue(revision_a)
    assert replay_status == 409, (
        f"a second enqueue of revision {revision_a} must be refused: {replay_status} {replay_body}"
    )
    assert _code_of(replay_body) == "draft_revision_already_launched", (
        f"wrong refusal code on a replayed revision: {replay_body}"
    )
    assert _detail_of(replay_body).get("revision") == revision_a, (
        f"the refusal does not name the replayed revision: {replay_body}"
    )

    # A second, DIFFERENT revision enqueues normally -- the guard is per
    # revision, not a one-item-per-draft rule.
    revision_b = _patch_draft("grid_scan", _grid_args(stack, SHORT_POINTS))
    assert revision_b != revision_a, "editing the draft did not bump its revision"
    _S.run_short = _enqueue_ok(revision_b)

    queue = _queue_snapshot()
    queued_names = [item.get("name") for item in queue["items"]]
    assert queued_names == ["grid_scan", "grid_scan"], (
        f"expected exactly the two enqueued grid scans, got: {queue['items']}"
    )
    assert queue["status"]["items_in_queue"] == 2, f"queue status disagrees: {queue['status']}"

    # Both runs are visible as `pending` before anything is armed, and carry
    # the params they were enqueued with (unwrapped PARAMS fields, no envelope).
    for run_id in (_S.run_live, _S.run_short):
        status, record = _run_record(str(run_id))
        assert status == 200, f"GET /runs/{run_id} failed: {status} {record}"
        assert record["status"] == "pending", f"unexpected pre-start status: {record}"
        assert record["plan_name"] == "grid_scan"
        assert "axes" in record["plan_args"], f"plan_args lost the PARAMS fields: {record}"
        assert "run_uid" not in record, f"a pending run cannot have a RunEngine uid yet: {record}"


def test_2_preflight_reports_the_trajectory_a_launch_would_drive(stack: QueueStack) -> None:
    """``POST /plans/{name}/preview`` walks the plan in the REAL worker and moves nothing.

    This is what the launch-approval gate shows a human before they decide, so
    both halves matter: the trajectory has to be the one the run would actually
    drive -- same worker, same devices, same params model, walked by iterating
    the plan's message stream without a RunEngine -- and the walk must leave the
    machine and the queue exactly as it found them.

    The channel list is the plan's own role declaration read back against these
    parameters, movables first. For ``grid_scan`` the movable is buried in a
    list of ``GridAxis`` objects, so a consumer only finds it by walking the
    declared roles -- which is precisely what this asserts.
    """
    args = _grid_args(stack, SHORT_POINTS)
    axis = args["axes"][0]
    runs_before = {r["id"] for r in _get("/runs?limit=100")[1]}

    status, payload = _request(BRIDGE_URL, "/plans/grid_scan/preview", "POST", args, timeout=120.0)

    assert status == 200, f"the pre-flight must always answer 200: {status} {payload}"
    assert set(payload) == _PREVIEW_KEYS, f"the pre-flight key set drifted: {sorted(payload)}"
    assert payload["ok"] is True, f"the pre-flight could not walk a valid plan: {payload}"
    assert payload["reason"] is None and payload["detail"] is None
    assert payload["plan"] == "grid_scan"

    assert payload["channels"] == [
        {"channel": axis["setpoint"], "role": MOVABLE_ROLE},
        {"channel": args["readbacks"][0], "role": READABLE_ROLE},
    ], f"the declared channels are wrong or out of movable-first order: {payload['channels']}"

    # A one-axis grid drives exactly one move per point.
    assert payload["total_moves"] == SHORT_POINTS, f"unexpected move total: {payload}"
    assert len(payload["moves"]) == SHORT_POINTS
    assert payload["truncated"] is False
    assert isinstance(payload["move_cap"], int) and payload["move_cap"] > 0

    assert {move["channel"] for move in payload["moves"]} == {axis["setpoint"]}, (
        f"the trajectory names a channel the plan never declared: {payload['moves']}"
    )
    targets = [move["target"] for move in payload["moves"]]
    lo, hi = sorted((axis["start"], axis["stop"]))
    assert all(lo - 1e-6 <= target <= hi + 1e-6 for target in targets), (
        f"the previewed trajectory leaves the requested sweep band [{lo}, {hi}]: {targets}"
    )
    assert targets[0] == pytest.approx(axis["start"]) and targets[-1] == pytest.approx(axis["stop"])

    # Moves nothing: no run was created, and the queue is exactly as stage 2
    # left it. A pre-flight that enqueued anything would be a launch.
    assert {r["id"] for r in _get("/runs?limit=100")[1]} == runs_before, (
        "the pre-flight created a run -- it must walk the plan, never submit it"
    )
    assert _queue_snapshot()["status"]["manager_state"] != "executing_queue"


def test_2_preflight_caps_the_move_list_but_never_the_total(stack: QueueStack) -> None:
    """A trajectory longer than the cap comes back SLICED, with the exact total intact.

    The cap exists because this payload ends up in an approval prompt, but the
    count must stay exact: an approver deciding on a 10,000-move summary of a
    100,000-move sweep would be deciding on the wrong plan. The worker keeps
    walking past the cap and only stops collecting.

    The cap is read off the previous answer rather than hardcoded -- the number
    is the worker's to choose, and pinning a copy of it here would make a
    deployment that raised it fail this test for doing so.
    """
    status, small = _request(
        BRIDGE_URL,
        "/plans/grid_scan/preview",
        "POST",
        _grid_args(stack, SHORT_POINTS),
        timeout=120.0,
    )
    assert status == 200 and small["ok"] is True, f"the sizing pre-flight failed: {small}"
    cap = small["move_cap"]

    status, payload = _request(
        BRIDGE_URL, "/plans/grid_scan/preview", "POST", _grid_args(stack, cap + 3), timeout=180.0
    )

    assert status == 200, f"the pre-flight must always answer 200: {status} {payload}"
    assert payload["ok"] is True, f"the pre-flight could not walk a long plan: {payload}"
    assert payload["total_moves"] == cap + 3, f"the exact total was lost to the cap: {payload}"
    assert len(payload["moves"]) == cap, (
        f"the move list is not capped at {cap}: {len(payload['moves'])}"
    )
    assert payload["truncated"] is True, f"a sliced trajectory must say so: {payload}"


@pytest.mark.usefixtures("stack")
def test_2_preflight_reports_an_unknown_plan_as_a_reason_not_a_404() -> None:
    """An unavailable trajectory answers 200 in the same nine keys.

    A 404 would give the approval gate a status branch beside the ``ok`` branch
    it already has, for a case that is just one more reason there is nothing to
    show.
    """
    status, payload = _request(
        BRIDGE_URL, "/plans/no_such_plan_at_all/preview", "POST", {}, timeout=60.0
    )

    assert status == 200, f"an unknown plan must not 404 on the pre-flight: {status} {payload}"
    assert set(payload) == _PREVIEW_KEYS, f"the pre-flight key set drifted: {sorted(payload)}"
    assert payload["ok"] is False
    assert payload["reason"] == PREVIEW_REASON_UNKNOWN_PLAN, f"wrong reason: {payload}"
    assert isinstance(payload["detail"], str) and payload["detail"]
    assert payload["moves"] == [] and payload["total_moves"] == 0
    assert payload["channels"] == []


# ===========================================================================
# Stage 3 -- token-gated start, serial drain, live rows
# ===========================================================================


@pytest.mark.usefixtures("stack")
def test_3_start_requires_the_launch_token() -> None:
    """``POST /queue/start`` without the token is refused ``launch_token_invalid``.

    Starting a stopped queue is an arming action -- it switches autostart on
    and drains everything waiting -- so the token check runs before any state
    is touched. 403 ``launch_token_invalid`` (a token is configured, this
    request did not carry it) and 503 ``launch_token_required`` (no token
    configured at all) are both correct refusals; the code is what a client
    branches on, so it is the code this asserts, paired with its status.
    """
    if _S.run_live is None:
        pytest.skip("stage 2 never enqueued anything to start")

    status, body = _post("/queue/start")
    assert status in (403, 503), f"an unarmed start must be refused: {status} {body}"
    assert _code_of(body) == _TOKEN_REFUSAL_CODE_BY_STATUS[status], (
        f"wrong refusal code on an unarmed start: {body}"
    )

    # Negative control: the refusal changed nothing.
    queue = _queue_snapshot()
    assert queue["status"]["manager_state"] != "executing_queue", (
        f"the queue started despite the refusal: {queue['status']}"
    )
    assert queue["status"]["items_in_queue"] == 2, (
        f"the refused start disturbed the queue: {queue['status']}"
    )


# ---------------------------------------------------------------------------
# Stage 3's other start: the one the MCP queue TOOL issues.
#
# The queue tools run inside the MCP server a render's web terminal hosts,
# and this module deploys no web terminals (`_profile_edits`), so the tool is
# driven in-process here against the deployed bridge. That still leaves the
# half no mock can stand in for on the far side of a socket: the bytes the
# tool puts on the wire, and the running manager's answer to them. What the
# tool reads LOCALLY -- its write posture, its launch token, the approval
# stamp -- is staged the way the unit rows stage it
# (`tests/mcp_server/bluesky/test_queue_tools.py`), and the osprey imports
# that needs are function-local, so collecting this module stays independent
# of the MCP server's own import graph.
# ---------------------------------------------------------------------------

#: The audit session the approval stamp below is written under. Any string
#: does: the tool hashes it into the stamp's file name and never reads it.
_MCP_SESSION = "kernel:queue-e2e"

#: A queue token no manager can have minted, so a start quoting it names a
#: queue that is definitively not the one the manager holds. The subject here
#: is the FIELD -- that it leaves the tool and that the bridge compares it --
#: not the many ways a real queue moves between an approval and a start.
_UID_NO_MANAGER_MINTED = "queue-uid-no-manager-ever-minted"


@dataclass
class _WireRequest:
    """One request the recording hop relayed, as the client sent it."""

    path: str
    headers: dict[str, str]
    raw: bytes


class _RecordingBridgeHop(http.server.ThreadingHTTPServer):
    """A loopback hop in front of the real bridge that keeps what it relayed.

    The bridge keeps no request log, so the only way to see what a client put
    ON THE WIRE -- rather than what it meant to -- is to stand between the two.
    Bound on an ephemeral port: nothing else addresses this listener, so it
    needs no entry in the port block above and a rerun cannot inherit a
    stranded one.
    """

    daemon_threads = True

    def __init__(self, handler: type[http.server.BaseHTTPRequestHandler]) -> None:
        super().__init__(("127.0.0.1", 0), handler)
        self.relayed: list[_WireRequest] = []

    @property
    def url(self) -> str:
        """Where a client addresses this hop, in the shape a bridge URL takes."""
        return f"http://127.0.0.1:{self.server_address[1]}"


class _BridgeHopHandler(http.server.BaseHTTPRequestHandler):
    """Relay one POST to the bridge and answer with the bridge's own reply."""

    def do_POST(self) -> None:  # the stdlib handler's own spelling
        hop = self.server
        assert isinstance(hop, _RecordingBridgeHop)
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        # The content type and every `X-` header -- what a client
        # authenticates and attributes itself with. The rest belong to the
        # client's own transport (`Host`, `Content-Length`, `Accept-Encoding`),
        # and forwarding those would make this hop answer for a transport it
        # does not implement: a gzipped reply it never decodes, above all.
        forwarded = {
            name: value
            for name, value in self.headers.items()
            if name.lower() == "content-type" or name.lower().startswith("x-")
        }
        hop.relayed.append(_WireRequest(path=self.path, headers=forwarded, raw=raw))

        request = urllib.request.Request(  # localhost only
            f"{BRIDGE_URL}{self.path}", data=raw, method="POST", headers=forwarded
        )
        try:
            with urllib.request.urlopen(request, timeout=60.0) as resp:
                status, payload = resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            # A refusal is the ordinary answer here, not an error to raise:
            # both stages below are written against one.
            status, payload = exc.code, exc.read()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the stdlib's per-request stderr line out of the run log."""


@contextlib.contextmanager
def _recording_bridge_hop() -> Iterator[_RecordingBridgeHop]:
    """Serve the recording hop for one block, then close it."""
    hop = _RecordingBridgeHop(_BridgeHopHandler)
    serving = threading.Thread(
        target=hop.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    serving.start()
    try:
        yield hop
    finally:
        hop.shutdown()
        hop.server_close()
        serving.join(timeout=10.0)


def _stage_the_queue_tools(
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bridge_url: str,
    *,
    token: str | None,
) -> None:
    """Put this process in the posture the MCP server's queue tools run in.

    The armed deployment posture the tools re-read before every start, the
    lane block the stack's own render declares (the machine its plans run on),
    the bridge they address (the recording hop), the launch token they hold --
    the deployment's own, or none at all -- and a control-state directory this
    test owns, so the approval stamp written into it is the only one they can
    find.
    """
    from osprey.audit.posture import POSTURE_SESSION_ENV_VAR
    from osprey.bluesky_bridge_connection import LANE_ONE, lane_env_prefix
    from osprey.mcp_server.bluesky.server_context import initialize_server_context
    from osprey_connectors.posture_store import CONTROL_CONTEXT_DIR_ENV_VAR
    from osprey_connectors.workspace import reset_config_cache
    from tests.e2e.sdk_helpers import render_dir

    rendered = yaml.safe_load((render_dir(repo) / "config.yml").read_text(encoding="utf-8"))
    lane_block = (rendered.get("services") or {}).get(LANE_ONE) or {}
    lane_target = lane_block.get("target")
    assert isinstance(lane_target, str) and lane_target, (
        f"the stack's render declares no services.{LANE_ONE}.target, so the build "
        f"stopped writing the machine its plan lane runs on: {lane_block}"
    )

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text(
        yaml.safe_dump(
            {
                "control_system": {"writes": "allowed"},
                "services": {LANE_ONE: {"target": lane_target}},
            }
        ),
        encoding="utf-8",
    )
    # The builder caches the config it loaded, and the tools load theirs on the
    # first gate they run -- clear it so the posture they read is the one this
    # line just wrote.
    reset_config_cache()

    prefix = lane_env_prefix(LANE_ONE)
    monkeypatch.setenv(f"{prefix}_BRIDGE_URL", bridge_url)
    if token is None:
        monkeypatch.delenv(f"{prefix}_LAUNCH_TOKEN", raising=False)
    else:
        monkeypatch.setenv(f"{prefix}_LAUNCH_TOKEN", token)
    monkeypatch.setenv(POSTURE_SESSION_ENV_VAR, _MCP_SESSION)
    monkeypatch.setenv(CONTROL_CONTEXT_DIR_ENV_VAR, str(tmp_path / "control_target"))
    _switch_on_for_this_login()
    initialize_server_context()


def _switch_on_for_this_login() -> None:
    """Turn this login's switch on for the default target, in the record the tools read.

    The tier above allows writes; the switch is the other half of the verdict
    the queue tools ask before they relay a start. Written through the
    production writers the chip uses -- the record first, then the gesture
    against the epoch it was stamped with -- into the control-state directory
    :func:`_stage_the_queue_tools` bound for this test alone.
    """
    from osprey_connectors import control_context
    from osprey_connectors.types import default_target

    target = default_target({"writes": "allowed"})
    control_context.invalidate_cache()
    path = control_context.record_path()
    assert path is not None, "the control-context record path did not resolve"
    path.parent.mkdir(parents=True, exist_ok=True)
    control_context.write_record(control_context.ControlContext(target=target, generation=1))
    control_context.invalidate_cache()
    current = control_context.read_record(path=path)
    epoch = (current.switch_epoch if current is not None else None) or 0
    try:
        control_context.set_switch([target], "asked", epoch=epoch, path=path)
    except control_context.StoppedSince as refused:
        if not refused.stamped or refused.epoch is None:
            raise
        control_context.set_switch([target], "asked", epoch=refused.epoch, path=path)
    control_context.invalidate_cache()


def _approved_call(tool: str):
    """The ask stamp the approval hook files for an approved *tool* call, bound.

    Stage 1 of approval: where the deployment's policy asks about *tool*, the
    tool runs only on the record the hook left for the call. This is the human's
    yes, filed in the directory the tool reads (``target_state.state_dir()``).
    Stage 2, the queue binding, is :func:`_write_start_approval_stamp`.
    """
    from osprey.mcp_server.control_system import target_state
    from tests._approval_stamp_fixture import ApprovalStamps

    return ApprovalStamps(target_state.state_dir()).approved(tool)


def _write_start_approval_stamp(uid: str) -> Path:
    """Leave the stamp a queue-start approval prompt leaves, in the HOOK's own hand.

    The file name is the hook's, called rather than restated: the approval hook
    runs outside OSPREY's venv and can import nothing from it, so the hook and
    the queue tool derive this name from two separate copies of one rule, and a
    stamp the tool cannot find leaves every start on a real deployment silently
    unbound. A third copy here would pin the tool against the test instead, and
    hook-side drift would pass. Reaching the shipped hook needs no path
    juggling -- the hooks import by dotted path, and this one's module body only
    defines things (`tests/hooks/conftest.py`).

    The DIRECTORY is the tool's own answer, so the stamp cannot land somewhere
    the tool does not look. Between the two, a start that reaches the bridge
    quoting this uid is a hook, a tool and a directory that agree.
    """
    from osprey.bluesky_bridge_connection import LANE_ONE
    from osprey.mcp_server.control_system import target_state
    from osprey.templates.claude_code.claude.hooks import osprey_approval

    directory = target_state.state_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / osprey_approval.queue_start_approval_filename(_MCP_SESSION, LANE_ONE)
    path.write_text(
        json.dumps({"lane": LANE_ONE, "plan_queue_uid": uid, "ts": time.time()}),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def queue_tools_context_reset() -> Iterator[None]:
    """Drop what the two stages below leave loaded in this process.

    The MCP server singleton holds the recording hop's address, which stops
    existing the moment the block serving it ends. The config cache holds the
    staged posture, read from a directory that goes away with the test. Both
    are process-wide, nothing later in this module goes near either, and a
    singleton pointing at a closed port -- or a posture read out of a deleted
    tmp dir -- is a confusing thing to leave behind for whatever does.
    """
    yield

    from osprey.mcp_server.bluesky.server_context import reset_server_context
    from osprey_connectors.workspace import reset_config_cache

    reset_server_context()
    reset_config_cache()


@pytest.mark.usefixtures("queue_tools_context_reset")
async def test_3_the_queue_tool_names_its_approved_queue_on_the_wire(
    stack: QueueStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start an approval bound quotes that queue to the bridge, and is judged on it.

    Read off the wire rather than inferred: the request the queue tool relayed
    through the recording hop carries ``expected_plan_queue_uid``, and the
    bridge -- comparing it against the queue the manager actually holds --
    refuses the start as ``queue_changed_since_approval`` and names both uids.
    The tool composes that body the same way whatever the answer is, so one
    refused start shows both halves at once: the field leaves the tool, and the
    far side reads it. A refusal is also what leaves the queue standing for the
    drain below.
    """
    if _S.run_live is None:
        pytest.skip("stage 2 never enqueued anything to start")

    from osprey.mcp_server.bluesky.tools import queue as queue_tools
    from tests.mcp_server.conftest import assert_raises_error, get_tool_fn

    held = _queue_snapshot()["status"]
    current_uid = held.get("plan_queue_uid")
    assert isinstance(current_uid, str) and current_uid, (
        f"the manager reports no plan_queue_uid for a start to be bound to: {held}"
    )

    with _recording_bridge_hop() as hop:
        _stage_the_queue_tools(stack.repo, tmp_path, monkeypatch, hop.url, token=stack.token)
        _write_start_approval_stamp(_UID_NO_MANAGER_MINTED)
        try:
            with (
                _approved_call("queue_start"),
                assert_raises_error(error_type="queue_changed_since_approval") as ctx,
            ):
                await get_tool_fn(queue_tools.queue_start)()
        finally:
            # A refusal that failed to refuse leaves the queue ARMED, and it
            # would drain into stages 4-8 as a cascade of failures about
            # something else entirely. Stopping it here keeps a regression to
            # the one red row that found it.
            if _queue_snapshot()["status"].get("queue_autostart_enabled"):
                _disarm()

    assert [request.path for request in hop.relayed] == ["/queue/start"], (
        f"the tool addressed something other than exactly one start: {hop.relayed}"
    )
    sent = json.loads(hop.relayed[0].raw)
    assert sent.get("expected_plan_queue_uid") == _UID_NO_MANAGER_MINTED, (
        f"the approved queue never reached the bridge: {sent}"
    )

    details = ctx["envelope"]["details"]
    assert details["expected_plan_queue_uid"] == _UID_NO_MANAGER_MINTED, (
        f"the refusal quotes a different approved queue: {details}"
    )
    assert details["plan_queue_uid"] == current_uid, (
        f"the bridge compared against a queue the manager does not hold: {details}"
    )

    # Negative control: the refusal changed nothing.
    queue = _queue_snapshot()
    assert queue["status"]["manager_state"] != "executing_queue", (
        f"the queue started despite the refusal: {queue['status']}"
    )
    assert queue["status"]["items_in_queue"] == 2, (
        f"the refused start disturbed the queue: {queue['status']}"
    )


@pytest.mark.usefixtures("queue_tools_context_reset")
async def test_3_an_unbound_queue_tool_start_names_no_queue_at_all(
    stack: QueueStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start no approval bound carries no ``expected_plan_queue_uid`` key.

    The ABSENT key is the unbound start: the body every deployment rendered
    before the binding existed sent, and the one the token-only starts in
    ``tests/e2e/_queue_drive.py`` still send. A missing stamp is only one of
    the ways a start goes unbound, and all of them have to leave the request
    exactly as it was -- an empty string or a null would be a queue nobody
    approved, quoted back.

    Proved with the launch token withheld, because that refusal is the one the
    bridge reaches before it touches the queue at all: an unbound start
    carrying the token would arm the queue the drain below is written against.
    """
    if _S.run_live is None:
        pytest.skip("stage 2 never enqueued anything to start")

    from osprey.mcp_server.bluesky.tools import queue as queue_tools
    from tests.mcp_server.conftest import assert_raises_error, get_tool_fn

    with _recording_bridge_hop() as hop:
        _stage_the_queue_tools(stack.repo, tmp_path, monkeypatch, hop.url, token=None)
        try:
            with (
                _approved_call("queue_start"),
                assert_raises_error(error_type="launch_token_invalid"),
            ):
                await get_tool_fn(queue_tools.queue_start)()
        finally:
            # Same blast radius as the row above: an unbound start that was not
            # refused arms the queue the later stages are written against.
            if _queue_snapshot()["status"].get("queue_autostart_enabled"):
                _disarm()

    assert [request.path for request in hop.relayed] == ["/queue/start"], (
        f"the tool addressed something other than exactly one start: {hop.relayed}"
    )
    sent = json.loads(hop.relayed[0].raw)
    assert sent == {}, f"an unbound start named a queue on the wire: {sent}"
    assert _LAUNCH_TOKEN_HEADER not in hop.relayed[0].headers, (
        f"a tool holding no token still sent one: {hop.relayed[0].headers}"
    )

    # Negative control: the refusal changed nothing.
    queue = _queue_snapshot()
    assert queue["status"]["manager_state"] != "executing_queue", (
        f"the queue started despite the refusal: {queue['status']}"
    )
    assert queue["status"]["items_in_queue"] == 2, (
        f"the refused start disturbed the queue: {queue['status']}"
    )


def test_3_armed_start_drains_serially_with_live_rows(stack: QueueStack) -> None:
    """The armed start drains the queue STRICTLY SERIALLY, publishing live rows.

    Three things are proved in one drain, because they are only observable
    while a plan is actually under way:

    * the token-carrying start is accepted;
    * at most ONE item is ever running -- the queue server executes one plan at
      a time and OSPREY never fans out;
    * the document plane delivers rows to the bridge DURING the run, at the
      ~1 s cadence the panel freshness target assumes. Sampled off both
      surfaces that expose it: ``GET /runs/{id}``'s ``progress.rows_seen`` and
      ``GET /runs/{id}/data``'s live path (``run_uid: null``, ``partial: true``).

    Two properties of the DECLARED contract are only observable in this same
    window, so they are sampled here too:

    * the start document carries the point count the plan declared, which is
      what turns a live row count into progress. ``grid_scan`` wraps a stock
      bluesky plan and does not stamp metadata itself -- it INHERITS the
      wrapped plan's, ``num_points`` included -- so this is the assertion that
      the inherited stamping is real and reaches ``progress.expected_points``.
    * a still-running run's analysis block is absent WITH ITS REASON
      (``run_in_progress``), never partial statistics over a half-finished
      run.

    ``progress`` is asserted only where it is PRESENT: an absent progress
    record is the honest answer for a denominator the estimator cannot know,
    and this test must never push the code toward fabricating one.
    """
    if _S.run_live is None or _S.run_short is None:
        pytest.skip("stage 2 never enqueued anything to start")

    status, body = _post("/queue/start", token=stack.token)
    assert status == 200, f"armed POST /queue/start failed: {status} {body}"
    assert body["started"] is True, f"start did not report started: {body}"

    # rows_seen samples keyed PER RUN: the drain moves from one plan to the
    # next, and the next one restarts its count from zero, so a single flat
    # list would show a decrease that says nothing about liveness.
    samples: dict[str, list[int]] = {}
    running_seen: set[str] = set()
    partial_live_read = False
    declared_points: set[Any] = set()
    deadline = time.monotonic() + DRAIN_TIMEOUT_SEC

    while time.monotonic() < deadline:
        queue = _queue_snapshot()
        running_item = queue["running_item"]

        # Serial drain: the manager exposes ONE running item, never a list.
        if isinstance(running_item, dict) and running_item:
            uid = running_item.get("item_uid")
            if isinstance(uid, str):
                running_seen.add(uid)
            progress = running_item.get("progress")
            if isinstance(progress, dict):
                rows_seen = progress.get("rows_seen")
                assert isinstance(rows_seen, int), f"progress.rows_seen not an int: {progress}"
                samples.setdefault(str(uid), []).append(rows_seen)

        data_status, data = _get(f"/runs/{_S.run_live}/data")
        if data_status == 200 and data.get("partial") is True:
            # `run_uid is None` IDENTIFIES the live path rather than being
            # required of every in-flight read. The route serves Tiled whenever
            # there is no live buffer yet, and an in-flight run legitimately
            # hits that in the first second: the catalog's writer and the
            # bridge's own recorder are two subscribers to the same document
            # stream, so the very first poll after a start can find the run in
            # Tiled (uid, no rows) before the buffer exists. Asserting
            # live-only HERE fails the drain on that race; the claim this test
            # actually carries -- rows reach the BRIDGE while the plan runs --
            # is the `partial_live_read` gate below, which is now the stronger
            # statement because only a genuinely live-sourced read sets it.
            if data["run_uid"] is None:
                partial_live_read = True
            analysis = _analysis_of(data)
            assert (
                analysis["available"] is False and analysis["reason"] == REASON_RUN_IN_PROGRESS
            ), f"a run still producing rows must not be analyzed as if it were done: {analysis}"

        records = _get("/runs")[1]
        running_records = [r for r in records if r.get("status") == "running"]

        # The declared point count off the START document, read where it is
        # published. Collected rather than asserted in place: the record has no
        # progress block before the run starts, which is the honest answer.
        live_record = next((r for r in records if r.get("id") == _S.run_live), None)
        if isinstance(live_record, dict) and isinstance(live_record.get("progress"), dict):
            declared_points.add(live_record["progress"].get("expected_points"))
        assert len(running_records) <= 1, (
            f"more than one run reported running -- the drain is not serial: {running_records}"
        )

        if queue["status"]["items_in_queue"] == 0 and not running_item:
            break
        time.sleep(1.0)
    else:
        raise AssertionError(
            f"the queue did not drain within {DRAIN_TIMEOUT_SEC:.0f}s: {_queue_snapshot()}"
        )

    for run_id in (_S.run_live, _S.run_short):
        record = _wait_for_run_status(str(run_id), ("completed",), RUN_TIMEOUT_SEC)
        assert record["status"] == "completed", f"run {run_id} did not complete: {record}"

    # At least one item was OBSERVED as the running item. Deliberately not
    # "both": a short plan can start and finish entirely between two ~1 s
    # polls, and a sampling artifact must not be reported as a seriality
    # failure. The real seriality proof is the `<= 1 running` assertion above,
    # which is checked on EVERY poll and cannot be missed by being too fast.
    assert running_seen, (
        "never observed any item as THE running item across the whole drain -- "
        "the queue reported no running plan while it was draining"
    )
    assert partial_live_read, (
        "never observed a partial read served from the LIVE BUFFER while a plan was "
        "running -- the document plane delivered nothing to the bridge during the run "
        "(a run answered only from Tiled means the bridge's own recorder never saw it)"
    )
    advanced = [
        series for series in samples.values() if len(series) >= 2 and series[-1] > series[0]
    ]
    assert advanced, (
        "no run's live row count was ever seen to ADVANCE across ~1 s polls -- rows "
        f"are not reaching the bridge while a plan runs: {samples}"
    )

    # The declared point count, off the real start document. `grid_scan` stamps
    # none of its own -- it inherits the stock plan's metadata, which is where
    # `num_points` comes from -- so an empty or wrong value here means the
    # inherited stamping did not survive the wrapping.
    assert LIVE_SAMPLE_POINTS in declared_points, (
        "the started run never published the point count its plan declared; "
        f"expected {LIVE_SAMPLE_POINTS}, saw {declared_points or 'no progress record at all'}"
    )


def test_3_each_drained_plan_ran_under_an_approved_write_authorization(
    stack: QueueStack,
) -> None:
    """The drained plans wrote only after a person approved their requests.

    The switch is at ``asked``, so the worker files one write request per plan
    and waits; the approver answers each with ``osprey write-authorization
    approve``, the verb a person runs. Every request the drain filed was
    approved (the CLI refused none, so the limits database covers what the
    plans asked for), and the requests are gone once answered.
    """
    from osprey.deployment.compose_generator import write_requests_relpath
    from osprey_connectors import write_authorization as wa

    if _S.run_live is None or _S.run_short is None:
        pytest.skip("stage 2 enqueued no runs, so stage 3 drained none")
    approver = stack.approver
    assert not approver.refused, f"the CLI refused a request: {approver.describe()}"
    assert len(approver.approved) >= 2, f"two plans drained but {approver.describe()}"
    pending, _unreadable = wa.list_requests(stack.repo / write_requests_relpath())
    assert not pending, f"requests still pending after the drain: {[r.id for r in pending]}"


# ===========================================================================
# Stage 4 -- results retrieval, live-buffer path
# ===========================================================================


def test_4_results_read_back_off_the_live_buffer(stack: QueueStack) -> None:
    """Both completed runs serve their rows off the LIVE buffer.

    The buffer outlives the run (see ``live_rows.py``'s retention bound), so a
    completed run still reads on the live path -- ``run_uid: null``, and no
    ``partial`` flag now that the stop document has landed. The DURABLE Tiled
    path for these same two runs is stage 7's subject: it only becomes
    observable once the bridge restart throws the buffer away.

    The rows are stashed on ``_S`` so stage 7 can compare content, not merely
    counts: an identical row_count with different values would pass a
    length-only check.
    """
    for run_id in (_S.run_live, _S.run_short):
        if run_id is None:
            pytest.skip("stage 2/3 never produced a completed run")

        status, data = _get(f"/runs/{run_id}/data?max_rows=1000")
        assert status == 200, f"GET /runs/{run_id}/data failed: {status} {data}"
        assert data["run_uid"] is None, (
            f"a live-buffer read must report run_uid null: {data['run_uid']!r}"
        )
        assert "partial" not in data, (
            f"a completed run's buffer must not still be marked partial: {data}"
        )
        assert data["row_count"] > 0, f"no rows recorded for {run_id}: {data}"
        assert len(data["rows"]) == data["row_count"], (
            f"row_count disagrees with len(rows) for {run_id}: {data}"
        )
        assert data["columns"], f"no columns recorded for {run_id}: {data}"

        _S.live_rows[str(run_id)] = data["rows"]
        _S.live_columns[str(run_id)] = data["columns"]

        # The analysis block rides along on every data read, in one six-key
        # shape. Its x axis is the channel the PLAN declared movable -- not a
        # column guessed out of the table -- which is the whole reason the role
        # declaration exists. That channel is the corrector the grid plan
        # sweeps: the first staged corrector a limits record bounds.
        analysis = _analysis_of(data)
        if analysis["available"]:
            expected_axis = _grid_axis(stack)[0]
            assert analysis["x_channel"] == expected_axis, (
                "the analysis chose an x axis the plan never declared movable "
                f"(expected the swept corrector {expected_axis!r}): {analysis}"
            )
            assert analysis["x_column"] in [column["name"] for column in data["columns"]], (
                f"the analysis names an x column that is not in the table: {analysis}"
            )
            assert analysis["points"] == data["row_count"]
            assert analysis["channels"], f"an available analysis with no channels: {analysis}"

    # The long run is the positive control: LIVE_SAMPLE_POINTS clean points,
    # one declared movable and one declared readable is exactly the shape the
    # analysis is for, so an absent one here is a real gap rather than an
    # honest refusal.
    live_analysis = _analysis_of(_get(f"/runs/{_S.run_live}/data?max_rows=1000")[1])
    assert live_analysis["available"] is True, (
        f"the analysis is absent for a completed single-axis run: {live_analysis}"
    )

    # The two runs asked for different point counts, so their row counts must
    # differ -- a guard against both reads accidentally serving one run.
    assert len(_S.live_rows[str(_S.run_live)]) != len(_S.live_rows[str(_S.run_short)]), (
        "both runs returned the same number of rows; the two reads may be serving one buffer"
    )


@pytest.mark.usefixtures("stack")
def test_4_unknown_run_data_is_404_not_an_empty_scan() -> None:
    """A run neither source knows 404s -- never a 200 with an empty table.

    A 200-empty answer would make a nonexistent run indistinguishable from a
    valid run that recorded nothing, which is how "the data is gone" gets read
    as "the run produced nothing".
    """
    status, body = _get("/runs/definitely-not-a-real-run-id/data")
    assert status == 404, f"expected 404 for an unknown run, got {status}: {body}"


# ===========================================================================
# Stage 5 -- session plans
# ===========================================================================

# An orm-shaped session plan body, mirroring plans_core/orm.py's house style.
# Deliberately NOT a copy of that plan: it is the smallest body that exercises
# author -> validate -> upload -> enqueue -> execute, so it carries no `sweep`
# mode, no `render`, and an absolute sweep rather than the shipped plan's
# read-relative-restore idiom. Nothing here asserts corrector physics, and the
# idiom adds no import, so it would exercise nothing this file tests.
# NO `from __future__ import annotations`: `POST /plans/session` writes
# `f"PLAN_METADATA = {...}\n\n{body}"`, so the generated metadata assignment
# always precedes this text, and Python requires a __future__ import to be the
# file's first statement -- an inherent consequence of the metadata-prepending
# design, not a bug (PEP 585 makes the hints work natively anyway). Same
# constraint the sandbox-escape e2e documents.
_SESSION_PLAN_BODY = '''"""Session-authored plan for the queue e2e -- sweeps one corrector while
reading BPMs, mirroring plans_core/orm.py's shape. Exists to prove the
author -> validate -> upload -> enqueue -> execute path end to end against a
real queueserver worker."""

import logging
from typing import Any

from bluesky import plan_stubs as bps
from bluesky import preprocessors as bpp
from pydantic import BaseModel, Field, model_validator

from osprey.services.bluesky_bridge.plan_fields import (
    MovableChannels,
    ReadableChannels,
    scan_metadata,
)

logger = logging.getLogger(__name__)


class PARAMS(BaseModel):
    correctors: MovableChannels = Field(..., min_length=1)
    readbacks: ReadableChannels = Field(..., min_length=1)
    span: float = Field(..., gt=0, le=10.0)
    num: int = Field(..., ge=3)

    @model_validator(mode="after")
    def _disjoint(self) -> "PARAMS":
        overlap = set(self.correctors) & set(self.readbacks)
        if overlap:
            raise ValueError(f"correctors and readbacks must be disjoint (overlap: {sorted(overlap)})")
        return self


def build_plan(devices: dict[str, Any], params: PARAMS) -> Any:
    correctors = [(name, devices[name]) for name in params.correctors]
    corrector_devices = [corrector for _, corrector in correctors]
    bpm_devices = [devices[name] for name in params.readbacks]
    step = (2 * params.span) / (params.num - 1)
    setpoints = [-params.span + i * step for i in range(params.num)]
    all_devices = corrector_devices + bpm_devices

    @bpp.stage_decorator(all_devices)
    @bpp.run_decorator(
        md=scan_metadata(
            movable=params.correctors,
            readable=params.readbacks,
            points=params.num * len(params.correctors),
        )
    )
    def _sweep():
        for name, corrector in correctors:
            try:
                for setpoint in setpoints:
                    yield from bps.mv(corrector, setpoint)
                    yield from bps.trigger_and_read(all_devices)
            finally:
                try:
                    yield from bps.mv(corrector, 0.0)
                except Exception:
                    logger.warning("failed to restore corrector %s to 0", name, exc_info=True)

    return _sweep()
'''

_SESSION_PLAN_NAME = "queue_e2e_session_sweep"


def _session_plan_args(stack: QueueStack) -> dict[str, Any]:
    """Args for the session plan: one real corrector, one real BPM, a tiny sweep.

    One place, used by BOTH the validation dry run and the enqueue, so the
    bytes that were validated are exercised with the parameters they will
    actually run with.

    The plan body sweeps ``-span .. span`` absolutely and restores to 0.0,
    so the device must be one whose own limits record contains that range -- a
    bipolar corrector. The staged device set is every channel of the facility
    file (dipoles and all), so the first settable is not that device; pick the
    first one whose record proves it is.
    """
    span = 1.0
    corrector = next(
        (
            name
            for name, (sp_address, _rb) in stack.correctors.items()
            if isinstance(entry := stack.limits.get(sp_address), dict)
            and "min_value" in entry
            and "max_value" in entry
            and float(entry["min_value"]) <= -span
            and float(entry["max_value"]) >= span
        ),
        None,
    )
    assert corrector is not None, (
        f"no staged settable has a limits record covering "
        f"[-{span}, {span}] -- the session sweep needs a bipolar corrector"
    )
    return {
        "correctors": [corrector],
        "readbacks": [next(iter(stack.bpms))],
        "span": span,
        "num": 3,
    }


def _author_session_plan(name: str, body: str) -> str:
    status, response = _post(
        "/plans/session",
        {
            "name": name,
            "description": "queue e2e session-authored corrector sweep",
            "writes": True,
            "body": body,
        },
    )
    assert status == 200, f"POST /plans/session failed: {status} {response}"
    return str(response["content_hash"])


def test_5_session_plan_authored_validated_uploaded_and_executed(stack: QueueStack) -> None:
    """author -> validate (PASS + uploaded) -> stage in the draft -> armed enqueue -> drain.

    A session plan is the only plan tier that must be uploaded into the RE
    worker's namespace before it can run, and the upload happens as a
    consequence of a PASSING validation -- ``upload.uploaded`` on the validate
    response is the proof it reached a real manager, not merely that the bytes
    hashed clean.

    Stage 3's Start left the queue ARMED, and it stays armed until a halt. So
    this stage is also the live proof of the other half of the model: the add
    carries the token, no Start follows, and the plan runs off the add alone.
    """
    _author_session_plan(_SESSION_PLAN_NAME, _SESSION_PLAN_BODY)

    # `sample_args` is not optional in practice: validation's third stage DRY
    # RUNS the plan, which instantiates its PARAMS model, so a plan with
    # required fields fails validation outright without them. They are the
    # same args the enqueue below uses, deliberately -- validating one shape
    # and running another would leave the dry run proving nothing about the
    # plan that actually executes.
    status, result = _post(
        "/plans/validate",
        {"name": _SESSION_PLAN_NAME, "sample_args": _session_plan_args(stack)},
        timeout=180.0,
    )
    assert status == 200, f"POST /plans/validate failed: {status} {result}"
    assert result["passed"] is True, f"session plan failed validation: {result['reasons']}"
    assert result["upload"]["uploaded"] is True, (
        f"a passing validation must upload the plan into the worker namespace: {result['upload']}"
    )
    _S.session_plan_name = _SESSION_PLAN_NAME

    # It is now a real catalog entry -- which is also what lets the draft
    # resolve its schema below.
    plans = _get("/plans")[1]
    assert _SESSION_PLAN_NAME in {p["name"] for p in plans}, (
        f"a validated session plan must appear in GET /plans: {[p['name'] for p in plans]}"
    )

    # An agent-authored plan reaches the catalog under the same declared
    # contract as a shipped one: exactly the declared metadata fields, and
    # channel roles the author wrote into the params model, served to every
    # consumer. The session plan states no layout or summary.
    entry = next(p for p in plans if p["name"] == _SESSION_PLAN_NAME)
    assert set(entry["metadata"]) == set(PlanMetadata.model_fields), (
        f"a session plan's published metadata is not exactly the declared fields: {entry}"
    )
    assert entry["metadata"]["writes"] is True
    assert entry["metadata"]["layout"] is None
    assert entry["metadata"]["summary"] is None
    properties = entry["schema"]["properties"]
    assert properties["correctors"][CHANNEL_ROLE_KEY] == MOVABLE_ROLE, (
        f"the session author's movable declaration did not reach the wire: {properties}"
    )
    assert properties["readbacks"][CHANNEL_ROLE_KEY] == READABLE_ROLE

    revision = _patch_draft(_SESSION_PLAN_NAME, _session_plan_args(stack))
    snapshot = _draft_snapshot()
    assert snapshot["draft"]["plan_name"] == _SESSION_PLAN_NAME, (
        f"the draft did not take the session plan: {snapshot}"
    )

    assert _queue_snapshot()["status"].get("queue_autostart_enabled") is True, (
        "stage 3's Start must have left the queue armed -- the premise of this drain"
    )
    _S.run_session = _enqueue_ok(revision, token=stack.token)

    # No Start: on an armed queue the add above is what runs the plan.
    record = _wait_for_run_status(
        str(_S.run_session), ("completed", "error", "stopped"), RUN_TIMEOUT_SEC
    )
    assert record["status"] == "completed", f"session plan did not complete: {record}"
    assert record["plan_name"] == _SESSION_PLAN_NAME

    # The point count the plan DECLARED, off its real start document. This plan
    # opens its own run and stamps `scan_metadata(..., points=num * len(correctors))`
    # -- the counterpart to grid_scan's inherited stamping in stage 3, and the
    # reason a progress fraction is a fact rather than an estimate.
    args = _session_plan_args(stack)
    expected = args["num"] * len(args["correctors"])
    progress = record.get("progress")
    assert isinstance(progress, dict), (
        f"a run that produced rows must publish a progress record: {record}"
    )
    assert progress["expected_points"] == expected, (
        f"the start document did not carry the declared point count {expected}: {progress}"
    )

    data_status, data = _get(f"/runs/{_S.run_session}/data")
    assert data_status == 200, f"session run produced no readable data: {data_status} {data}"
    assert data["row_count"] > 0, f"session run recorded no rows: {data}"


def test_5_session_plan_with_stale_validation_is_refused_at_enqueue(stack: QueueStack) -> None:
    """Re-authoring a validated session plan makes it UNVALIDATED again -- and unqueueable.

    The enqueue gate re-reads and re-hashes the file every time, so overwriting
    the file's bytes retires its passing record without any explicit
    invalidation step. Reached through the realistic route: pin the draft while
    the plan is still valid, THEN re-author, then enqueue -- exactly the race
    the gate's freshness exists for.

    Asserted on ``detail.code``: the refusal used to carry a bare-string detail,
    which made this very code unreachable at enqueue.
    """
    if _S.session_plan_name is None:
        pytest.skip("stage 5's authoring step never produced a validated session plan")

    revision = _patch_draft(_SESSION_PLAN_NAME, {**_session_plan_args(stack), "span": 2.0})

    # Same name, different bytes -> the recorded hash no longer matches disk.
    _author_session_plan(
        _SESSION_PLAN_NAME,
        _SESSION_PLAN_BODY.replace(
            "span: float = Field(..., gt=0, le=10.0)", "span: float = Field(..., gt=0, le=9.0)"
        ),
    )

    status, body = _enqueue(revision, token=stack.token)
    assert status == 409, f"an unvalidated session plan must be refused: {status} {body}"
    assert _code_of(body) == REASON_SESSION_PLAN_UNVALIDATED, (
        f"wrong refusal code for a stale validation record: {body}"
    )

    # Nothing landed in the queue.
    queue = _queue_snapshot()
    assert queue["status"]["items_in_queue"] == 0, (
        f"the refused enqueue left an item behind: {queue}"
    )


@pytest.mark.usefixtures("stack")
def test_5_session_write_refuses_a_retired_metadata_key() -> None:
    """A deployed bridge rejects ``category``/``required_devices`` on a plan write.

    The write payload is the three required metadata fields. A stale
    client -- an older MCP tool, a hand-rolled request -- gets a 422 naming the
    key it sent rather than having it silently dropped, which would leave an
    author believing a declaration reached the plan file when nothing reads it.

    The accepted shape needs no control of its own here: the test above authors
    a three-field plan through this same route and runs it. Nothing is written
    by a refusal, which is deliberate -- a probe that left a half-formed plan
    file in the session directory would change what every later stage's
    ``GET /plans`` returns.
    """
    for retired_key in ("category", "required_devices"):
        status, body = _post(
            "/plans/session",
            {
                "name": "retired_key_probe",
                "description": "probe",
                "writes": False,
                "body": "def build_plan(devices, params):\n    yield ('noop', 'probe')\n",
                retired_key: "scan",
            },
        )
        assert status == 422, f"{retired_key}: expected a 422, got {status} {body}"
        assert retired_key in json.dumps(body), (
            f"the refusal does not name the rejected key {retired_key!r}: {body}"
        )

    plans = {p["name"] for p in _get("/plans")[1]}
    assert "retired_key_probe" not in plans, (
        f"a refused write still left a plan file behind: {sorted(plans)}"
    )


# ===========================================================================
# Stage 6 -- emergency abort
# ===========================================================================


def test_6_abort_halts_a_running_plan_without_a_token(stack: QueueStack) -> None:
    """The emergency halt stops a plan ALREADY moving hardware, ungated.

    ``POST /queue/stop`` halts the queue only AFTER the running item finishes;
    this is the other one. It is deliberately ungated -- no launch token, no
    capability check, no body -- because a halt that can be refused for a policy
    reason is a halt with a failure mode.

    The aborted run's record reads ``stopped``, not a status of its own: the
    projection collapses aborted/halted/stopped into one operator word for "a
    human stopped it". And the manager must come back to a startable state
    afterwards -- an abort that left the stack wedged would be a worse outcome
    than the run it stopped.

    WHERE THE ITEM GOES, which is the half a mocked test cannot see. Upstream
    does not discard an interrupted plan: it records the run in history AND
    pushes a copy back to the FRONT of the queue with its ``result``. So the
    queue an operator is left holding has the plan they just emergency-stopped
    at its head, and a naive start would put it straight back on the hardware.
    This test drives that whole sequence against the real manager: abort, read
    the record, watch the next armed start REFUSE
    (``interrupted_item_in_queue``), drop the item, and only then start
    normally. The first live run of this file found that gap -- the record read
    ``pending`` and the start went through.
    """
    # The queue is still armed from stage 3 (stage 5 added to it without a
    # Start), so the armed add is what puts this long run in motion.
    assert _queue_snapshot()["status"].get("queue_autostart_enabled") is True, (
        "the queue must still be armed here -- the premise of the add-runs-it flow"
    )
    revision = _patch_draft("grid_scan", _grid_args(stack, LONG_POINTS))
    _S.run_aborted = _enqueue_ok(revision, token=stack.token)

    _wait_for_run_status(str(_S.run_aborted), ("running",), 180.0, poll=0.5)

    # NO token, no body -- the route declares no token header at all.
    abort_status, abort_body = _post("/queue/abort", timeout=180.0)
    assert abort_status == 200, f"the ungated abort was refused: {abort_status} {abort_body}"
    assert abort_body["aborted"] is True, f"abort did not report aborted: {abort_body}"
    assert "abort_pending" in abort_body, f"abort response omits abort_pending: {abort_body}"
    assert isinstance(abort_body.get("msg"), str), (
        f"abort must relay the manager's own sentence: {abort_body}"
    )

    record = _wait_for_run_status(str(_S.run_aborted), ("stopped", "completed", "error"), 240.0)
    assert record["status"] == "stopped", (
        f"an aborted run must project as 'stopped' (aborted/halted/stopped collapse "
        f"to one operator word): {record}"
    )

    state = _wait_for_manager_state(("idle",), 240.0)
    assert state == "idle", f"the manager did not return to a startable state: {state!r}"

    # A halt DISARMS: the queue that was running plans off every add now waits
    # for a Start again. Otherwise the requeued item below would go straight
    # back on the hardware the moment the manager returned to idle.
    _wait_for_autostart(False, 30.0)

    # The manager really did requeue it -- everything below is about that item.
    queue = _queue_snapshot()
    requeued = [
        item
        for item in queue["items"]
        if isinstance(item.get("result"), dict) and item["result"].get("exit_status")
    ]
    assert len(requeued) == 1, (
        f"expected exactly the aborted plan back in the queue, got: {queue['items']}"
    )
    assert requeued[0]["result"]["exit_status"] == "aborted"

    # An armed start must NOT re-run it. This is the safety property: an
    # emergency halt that a later start silently undoes is not a halt.
    status, body = _post("/queue/start", token=stack.token)
    assert status == 409, f"an armed start re-ran the plan a human just aborted: {status} {body}"
    assert _code_of(body) == "interrupted_item_in_queue", (
        f"wrong refusal code for a queue holding an aborted plan: {body}"
    )
    assert _detail_of(body).get("exit_status") == "aborted"
    assert _wait_for_manager_state(("idle",), 60.0) == "idle", (
        "the refused start still moved the manager"
    )

    # The documented way out works, and the queue starts normally again --
    # otherwise the refusal above would be a dead end rather than a decision
    # point. Removing it is the operator's explicit choice; the run stays
    # visible in /runs either way, because it is in history too.
    stranded_uid = requeued[0]["item_uid"]
    removed_status, removed_body = _request(BRIDGE_URL, f"/queue/items/{stranded_uid}", "DELETE")
    assert removed_status == 200, (
        f"could not drop the aborted item: {removed_status} {removed_body}"
    )

    still_listed = _run_record(str(_S.run_aborted))[1]
    assert still_listed["status"] == "stopped", (
        f"dropping the queue copy must not erase the run -- history still has it: {still_listed}"
    )

    revision_after = _patch_draft("grid_scan", _grid_args(stack, SHORT_POINTS))
    run_after = _enqueue_ok(revision_after)
    status, body = _post("/queue/start", token=stack.token)
    assert status == 200, f"the manager is not startable after the abort: {status} {body}"
    after = _wait_for_run_status(str(run_after), ("completed", "error", "stopped"), RUN_TIMEOUT_SEC)
    assert after["status"] == "completed", f"the post-abort run did not complete: {after}"


@pytest.mark.usefixtures("stack")
def test_6_abort_with_nothing_running_is_nothing_running() -> None:
    """An abort with no plan under way is an honest 409, not a fake success.

    ``nothing_running`` is the truth -- nothing was stopped because there was
    nothing to stop -- and it is a different answer from ``abort_pause_timeout``
    (the Run Engine never paused, so the plan MAY STILL BE RUNNING). Collapsing
    the two would be the dangerous direction.
    """
    _wait_for_manager_state(("idle",), 240.0)

    status, body = _post("/queue/abort", timeout=120.0)
    assert status == 409, f"an abort with nothing running must 409: {status} {body}"
    assert _code_of(body) == "nothing_running", f"wrong refusal code for an idle abort: {body}"


# ===========================================================================
# Stage 7 -- bridge restart: Redis durability + the Tiled read path
# ===========================================================================


@pytest.mark.usefixtures("stack")
def test_7_bridge_restart_preserves_queue_and_history() -> None:
    """Restarting ONLY the bridge keeps the queue and the run history.

    The bridge holds no queue state -- it is a facade over the RE manager, whose
    queue and history live in Redis. So a bridge that comes back must still see
    every run it saw before, without replaying anything.

    Only the bridge container is restarted, by exact name: ``osprey restart``
    would bounce Redis and the manager too and defeat the proof.
    """
    known_runs = [r for r in (_S.run_live, _S.run_short, _S.run_session) if r]
    if not known_runs:
        pytest.skip("no completed runs from the earlier stages to look for")

    before = _get("/runs?limit=100")[1]
    before_ids = {r["id"] for r in before}
    for run_id in known_runs:
        assert run_id in before_ids, f"{run_id} missing from /runs BEFORE the restart: {before_ids}"

    restart = subprocess.run(
        ["docker", "restart", BRIDGE_CONTAINER],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert restart.returncode == 0, f"docker restart {BRIDGE_CONTAINER} failed: {restart.stderr}"

    wait_for_health(f"{BRIDGE_URL}/health", HEALTH_TIMEOUT_SEC, probe_timeout=5.0)
    wait_for_container_health(BRIDGE_CONTAINER, CONTAINER_HEALTH_TIMEOUT_SEC)

    queue = _queue_snapshot()
    assert queue["status"]["available"] is True, (
        f"the restarted bridge cannot read the manager: {queue['status']}"
    )

    after = _get("/runs?limit=100")[1]
    after_ids = {r["id"] for r in after}
    for run_id in known_runs:
        assert run_id in after_ids, (
            f"{run_id} vanished from /runs across the bridge restart -- the history is "
            f"not surviving in Redis: {after_ids}"
        )
    assert {r["id"] for r in before} <= after_ids, (
        "the restarted bridge reports fewer runs than it did before"
    )


@pytest.mark.usefixtures("stack")
def test_7_completed_run_data_serves_from_tiled_after_the_restart() -> None:
    """Post-restart, the same run's data comes off the DURABLE Tiled path.

    The live-row buffer is in-process and died with the bridge, so this read can
    only be answered by Tiled -- which is exactly what makes ``run_uid``
    populated here (Tiled has the stored start document; the live buffer never
    knew the uid the worker's RunEngine minted). Content, not just counts, is
    compared against stage 4's live-path read: an identical row_count with
    different values would pass a length-only check.
    """
    run_id = _S.run_live
    if run_id is None or str(run_id) not in _S.live_rows:
        pytest.skip("stage 4 never captured a live-path read to compare against")

    status, data = _get(f"/runs/{run_id}/data?max_rows=1000")
    assert status == 200, f"GET /runs/{run_id}/data after the restart failed: {status} {data}"
    assert data["run_uid"], (
        f"the Tiled path must populate run_uid (null means it served a live buffer "
        f"that should not exist after a restart): {data}"
    )
    assert data["columns"] == _S.live_columns[str(run_id)], (
        f"columns diverged between the live and Tiled paths:\n"
        f"live:  {_S.live_columns[str(run_id)]}\ntiled: {data['columns']}"
    )
    assert data["rows"] == _S.live_rows[str(run_id)], (
        "row CONTENT diverged between the live buffer and Tiled -- the durable copy "
        "is not the same run"
    )


@pytest.mark.usefixtures("stack")
def test_7_a_stored_run_exports_as_csv_and_parquet() -> None:
    """``GET /runs/{id}/export`` hands back the stored table as a real file.

    Placed after the restart deliberately: the export reads the DURABLE copy, so
    a run that is only in the live buffer has nothing to export. Both formats
    are asserted by their own evidence rather than by the status code alone --
    a CSV that parses to a header plus rows, and a parquet body carrying the
    format's magic bytes -- because a route that returned an empty body, or the
    wrong serializer's output under the right media type, would pass a
    status-only check.
    """
    run_id = _S.run_live
    if run_id is None:
        pytest.skip("no completed run from the earlier stages to export")

    status, headers, body = _raw_get(f"/runs/{run_id}/export?format=csv")
    assert status == 200, f"CSV export failed: {status} {body[:500]!r}"
    assert headers.get("content-type", "").startswith("text/csv"), headers
    disposition = headers.get("content-disposition", "")
    assert disposition.startswith("attachment;") and ".csv" in disposition, (
        f"the export must arrive as a named download: {disposition!r}"
    )
    lines = [line for line in body.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) >= 2, f"the CSV carries no data rows: {lines[:3]}"
    header_fields = lines[0].split(",")
    assert len(header_fields) > 1, f"the CSV header has no columns: {lines[0]!r}"
    assert all(len(line.split(",")) == len(header_fields) for line in lines[1:]), (
        "the CSV rows do not all match its header width"
    )

    status, headers, body = _raw_get(f"/runs/{run_id}/export?format=parquet")
    assert status == 200, f"parquet export failed: {status} {body[:500]!r}"
    assert headers.get("content-type", "").startswith("application/x-parquet"), headers
    assert body[:4] == b"PAR1", (
        f"the parquet export is not a parquet file (magic bytes {body[:4]!r})"
    )


@pytest.mark.usefixtures("stack")
def test_7_export_refuses_in_the_uniform_shape() -> None:
    """The export's refusals carry ``detail.code`` like every other route here.

    An unsupported format is the caller's mistake and names what IS supported;
    an unknown run is a 404 rather than an empty file, so "this run has no
    stored data" can never be mistaken for "this run recorded nothing".
    """
    run_id = _S.run_live
    if run_id is None:
        pytest.skip("no completed run from the earlier stages to export")

    status, body = _get(f"/runs/{run_id}/export?format=json")
    assert status == 400, f"an unsupported format must be refused: {status} {body}"
    assert _code_of(body) == "unsupported_format", f"wrong refusal code: {body}"
    detail = _detail_of(body).get("detail", "")
    assert "csv" in detail and "parquet" in detail, (
        f"the refusal must name the formats that ARE supported: {detail!r}"
    )

    status, body = _get("/runs/definitely-not-a-real-run-id/export?format=csv")
    assert status == 404, f"an unknown run must 404 rather than export nothing: {status} {body}"
    assert _code_of(body) == "unknown_run", f"wrong refusal code: {body}"


# ===========================================================================
# Stage 8 -- serve the simulator in process: browse-only
# ===========================================================================


def test_8_in_process_flip_makes_the_deployment_browse_only(stack: QueueStack) -> None:
    """Serve the simulator in process + rebuild + redeploy -> healthy, but browse-only.

    Three claims, and the first is the one people get wrong: a browse-only
    deployment is a HEALTHY deployment. ``/health`` still answers 200 and every
    container still reports healthy; what changes is the capability record
    (``can_execute: false``, ``browse_only_connector``) and the fact that
    enqueue now refuses -- a deployment that cannot execute must never HOLD
    queue items, because an item sitting in a queue reads as work that will
    happen.

    The flip takes three commands rather than two, and that is the surface
    telling the truth: ``osprey set`` writes ``profile.yml`` (the source), and
    ``build/`` is the only thing ``osprey up`` starts. Without the rebuild in
    between, ``up`` refuses outright -- it fingerprints the profile against the
    render and will not quietly deploy an edit that was never built.

    Deliberately last among the functional stages: it leaves the deployment on
    the simulator in process, and stage 9's probes do not care which connector is
    configured.
    """
    flip = run_command(
        [
            str(stack.osprey_bin),
            "set",
            "connector=virtual_accelerator",
            "config.control_system.connector.virtual_accelerator.serving=in_process",
        ],
        cwd=stack.repo,
        timeout=180,
    )
    assert flip.returncode == 0, f"the in-process flip failed: {flip.stdout}\n{flip.stderr}"

    rebuild = run_command(
        [str(stack.osprey_bin), "build", "--skip-deps", "--skip-lifecycle", "--dev"],
        cwd=stack.repo,
        timeout=BUILD_TIMEOUT_SEC,
    )
    assert rebuild.returncode == 0, (
        f"rebuild after the in-process flip failed: {rebuild.stdout}\n{rebuild.stderr}"
    )

    up = run_command(
        [str(stack.osprey_bin), "up", "-d", "--dev"],
        cwd=stack.repo,
        timeout=DEPLOY_UP_TIMEOUT_SEC,
    )
    assert up.returncode == 0, (
        f"redeploy after the in-process flip failed: {up.stdout}\n{up.stderr}"
    )

    wait_for_health(f"{BRIDGE_URL}/health", HEALTH_TIMEOUT_SEC, probe_timeout=5.0)
    wait_for_health(f"{PANELS_URL}/health", HEALTH_TIMEOUT_SEC, probe_timeout=5.0)
    for container in _STACK_CONTAINERS:
        wait_for_container_health(container, CONTAINER_HEALTH_TIMEOUT_SEC)

    status, body = _get("/health")
    assert status == 200, f"a browse-only bridge must still answer 200: {status} {body}"
    assert body["status"] == "ok", f"liveness must not track capability: {body}"

    capability = body["capability"]
    assert capability["can_execute"] is False, (
        f"the simulator in process must not be executable: {capability}"
    )
    assert capability["reason"] == REASON_BROWSE_ONLY_CONNECTOR, (
        f"wrong capability reason in process: {capability}"
    )
    # Asserted against the bridge's own FLIP_COMMAND rather than a literal: the
    # subject is that the detail NAMES the flip command, and a copy of its
    # spelling here would pin whichever verb that constant happened to hold.
    assert FLIP_COMMAND in capability["detail"], (
        f"the browse-only detail must name the command that flips it: {capability}"
    )


def test_8_browse_only_deployment_refuses_to_hold_queue_items(stack: QueueStack) -> None:
    """Enqueue is refused on a browse-only deployment, capability record attached."""
    plans = _get("/plans")[1]
    assert any(p["name"] == "grid_scan" for p in plans), (
        "the shipped catalog must still be BROWSABLE on a browse-only deployment "
        f"-- that is the whole point of the mode: {[p['name'] for p in plans]}"
    )

    # Measured as a DELTA, not against zero. The queue can legitimately carry
    # items from before the flip -- stage 6's abort deliberately leaves one
    # there (upstream requeues an interrupted plan; see `runs._queue_status`) --
    # and "holds nothing at all" would fail on that leftover while saying
    # nothing about the refusal under test. The property that matters is that
    # the browse-only deployment ACCEPTED nothing.
    before = _queue_snapshot()["status"]["items_in_queue"]

    revision = _patch_draft("grid_scan", _grid_args(stack, SHORT_POINTS))
    status, body = _enqueue(revision, token=stack.token)

    assert status == 409, f"a browse-only enqueue must be refused: {status} {body}"
    assert _code_of(body) == REASON_BROWSE_ONLY_CONNECTOR, (
        f"wrong refusal code on a browse-only enqueue: {body}"
    )
    capability = _detail_of(body).get("capability")
    assert isinstance(capability, dict) and capability.get("can_execute") is False, (
        f"the refusal must carry the capability record the status surface publishes: {body}"
    )

    queue = _queue_snapshot()
    assert queue["status"]["items_in_queue"] == before, (
        f"the refused enqueue added an item to a browse-only deployment's queue "
        f"({before} -> {queue['status']['items_in_queue']}): {queue}"
    )
    assert not any(
        item.get("kwargs", {}).get("axes", [{}])[0].get("num_points") == SHORT_POINTS
        for item in queue["items"]
        if isinstance(item, dict) and item.get("kwargs", {}).get("axes")
    ), f"the refused plan is sitting in the queue: {queue['items']}"


# ===========================================================================
# Stage 9 -- security probes
# ===========================================================================


def _project_network(name: str) -> str:
    """The full docker network name for this project's ``osprey-network``.

    Compose prefixes networks with the project name, and the exact prefix
    depends on how ``osprey up`` invoked compose -- so read it off a container
    that is only ever attached to that one network rather than guessing.
    """
    raw = docker_inspect(name, "{{json .NetworkSettings.Networks}}")
    networks = list(json.loads(raw).keys())
    assert networks, f"{name} is attached to no network at all"
    return networks[0]


@pytest.mark.usefixtures("stack")
def test_9_security_redis_is_unreachable_from_osprey_network() -> None:
    """Redis answers only on ``bluesky-internal``, never from ``osprey-network``.

    Redis holds the queue and history and has no authentication of its own; the
    only thing keeping it private is that it is attached to an ``internal:
    true`` network with the RE manager as its sole client. Probed from a
    throwaway container on ``osprey-network`` -- where the bluesky-web sidecar, Tiled
    and the VA live -- using this project's own bridge image (no pull, nothing
    new on the host).

    The positive control matters as much as the probe: the same connect from
    ``bluesky-internal`` MUST succeed, or a DNS-less "connection failed" would
    prove nothing about network isolation.
    """
    # Tiled sits on osprey-network only, so its single network is the one to probe from.
    osprey_network = _project_network(TILED_CONTAINER)
    internal_networks = json.loads(
        docker_inspect(REDIS_CONTAINER, "{{json .NetworkSettings.Networks}}")
    )
    assert osprey_network not in internal_networks, (
        f"Redis is attached to {osprey_network} -- it must be on the internal network only: "
        f"{list(internal_networks)}"
    )
    redis_network = next(iter(internal_networks))

    probe = (
        "import socket,sys\n"
        "try:\n"
        "    socket.create_connection(('bluesky-redis', 6379), timeout=5).close()\n"
        "    print('CONNECTED')\n"
        "except Exception as exc:\n"
        "    print('REFUSED', type(exc).__name__, exc)\n"
    )

    outside = subprocess.run(
        ["docker", "run", "--rm", "--network", osprey_network, BRIDGE_IMAGE, "python", "-c", probe],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert "CONNECTED" not in outside.stdout, (
        f"Redis is reachable from {osprey_network}: {outside.stdout}\n{outside.stderr}"
    )

    inside = subprocess.run(
        ["docker", "run", "--rm", "--network", redis_network, BRIDGE_IMAGE, "python", "-c", probe],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert "CONNECTED" in inside.stdout, (
        "the positive control failed: Redis is not reachable even from "
        f"{redis_network}, so the negative probe above proves nothing.\n"
        f"{inside.stdout}\n{inside.stderr}"
    )


@pytest.mark.usefixtures("stack")
def test_9_security_control_socket_refuses_a_client_without_the_public_key() -> None:
    """The queueserver CONTROL socket answers no one without the server public key.

    The manager runs ``CURVE_SERVER=1`` with NO authenticator and NO client
    allowlist, and ``bluesky-queueserver-api``'s client authenticates with a
    fixed keypair shipped in the package -- so the server PUBLIC key is the
    SOLE credential. A client without it never completes the CURVE handshake
    and gets no answer at all, which is what this probes: ``qserver ping``
    (the container's own healthcheck command) with the key stripped from the
    environment must NOT succeed.

    Run inside the queueserver container against its own loopback -- the
    strongest position an attacker could reach, and still not enough without
    the key. The unstripped ``qserver ping`` is the positive control; without
    it a broken CLI would look like a security guarantee.
    """
    armed = subprocess.run(
        ["docker", "exec", QUEUESERVER_CONTAINER, "sh", "-c", "timeout 30 qserver ping"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert armed.returncode == 0, (
        "the positive control failed: `qserver ping` WITH the public key did not "
        f"succeed, so the negative probe below proves nothing.\n{armed.stdout}\n{armed.stderr}"
    )

    bare = subprocess.run(
        [
            "docker",
            "exec",
            "--env",
            "QSERVER_ZMQ_PUBLIC_KEY=",
            QUEUESERVER_CONTAINER,
            "sh",
            "-c",
            "timeout 30 qserver ping",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert bare.returncode != 0, (
        "an unauthenticated 0MQ client reached the control socket -- the server "
        "public key is not actually gating it.\n"
        f"stdout: {bare.stdout}\nstderr: {bare.stderr}"
    )


@pytest.mark.usefixtures("stack")
def test_9_security_document_plane_rejects_an_uncertified_publisher() -> None:
    """A publisher with no CURVE client certificate lands no documents.

    The bridge's 0MQ Proxy binds with ``ServerCurve`` and a PINNED directory of
    accepted client public keys -- never ``CURVE_ALLOW_ANY`` -- which is what
    stops a container on ``osprey-network`` from injecting forged run documents
    that would show up as a run that never happened. Probed by publishing a
    start/stop pair carrying a fabricated ``osprey_run_id`` from an
    unencrypted publisher and asserting the bridge never buffers it.

    The positive control is what makes this more than "publishing to a socket is
    hard": the SAME documents, published from the SAME container with the
    queueserver's own client certificate, MUST land. Without it, a typo in the
    address or a Publisher that silently no-ops would read as a security
    guarantee.

    Note the pyzmq contract this rests on: the authenticator reads the client-
    certificate directory ONCE, at socket configure. Certificates written to a
    RUNNING bridge have no effect until it restarts -- which is why nothing here
    tries to add one, and why the positive control uses the certificate the
    deploy already installed.
    """
    forged_id = "forged-run-id-queue-e2e"
    certified_id = "certified-run-id-queue-e2e"

    def _publish(run_id: str, *, with_cert: bool) -> subprocess.CompletedProcess:
        # ClientCurve wraps the socket with the publisher's own secret
        # certificate plus the proxy's public one -- the two files the compose
        # template mounts at /app/curve in THIS container.
        curve = (
            "from bluesky.callbacks.zmq import ClientCurve\n"
            "curve_config = ClientCurve(\n"
            "    secret_path='/app/curve/publisher.key_secret',\n"
            "    server_public_key='/app/curve/proxy.key')\n"
            if with_cert
            else "curve_config = None\n"
        )
        # A COMPLETE run -- start, descriptor, one event, stop. A start alone
        # is not enough to be observable: the bridge's live-row recorder needs
        # an event before `GET /runs/{id}/data` has anything to serve, so a
        # partial sequence would make the positive control fail for a reason
        # that has nothing to do with certificates.
        script = (
            "from bluesky.callbacks.zmq import Publisher\n"
            "import time, uuid\n"
            f"{curve}"
            "p = Publisher('bluesky-bridge:5567', curve_config=curve_config)\n"
            # 0MQ SLOW JOINER: a PUB socket silently DROPS everything sent
            # before its connection to the proxy has finished handshaking, so a
            # publisher that constructs and immediately sends reaches nobody --
            # and the certified control then 'fails' for a reason that has
            # nothing to do with certificates. The real queueserver publisher
            # never meets this because it stays connected for the life of the
            # worker. Settle first.
            "time.sleep(3)\n"
            "run_uid = str(uuid.uuid4())\n"
            "desc_uid = str(uuid.uuid4())\n"
            f"p('start', {{'uid': run_uid, 'time': time.time(), 'scan_id': 1,\n"
            f"             'osprey_run_id': {run_id!r}}})\n"
            "p('descriptor', {'uid': desc_uid, 'run_start': run_uid,\n"
            "                 'time': time.time(), 'name': 'primary',\n"
            "                 'data_keys': {'probe_signal': {'dtype': 'number',\n"
            "                                                'shape': [],\n"
            "                                                'source': 'probe'}}})\n"
            "p('event', {'uid': str(uuid.uuid4()), 'descriptor': desc_uid, 'seq_num': 1,\n"
            "            'time': time.time(), 'data': {'probe_signal': 1.0},\n"
            "            'timestamps': {'probe_signal': time.time()}})\n"
            "p('stop', {'uid': str(uuid.uuid4()), 'run_start': run_uid, 'time': time.time(),\n"
            "           'exit_status': 'success', 'reason': '',\n"
            "           'num_events': {'primary': 1}})\n"
            "time.sleep(2)\n"
            "p.close()\n"
            "print('PUBLISHED')\n"
        )
        return subprocess.run(
            ["docker", "exec", QUEUESERVER_CONTAINER, "python", "-c", script],
            capture_output=True,
            text=True,
            timeout=180,
        )

    # --- the probe: no certificate at all ---------------------------------
    proc = _publish(forged_id, with_cert=False)
    assert "PUBLISHED" in proc.stdout, (
        "the forged-publisher probe never got as far as publishing, so it proves "
        f"nothing about the document plane:\n{proc.stdout}\n{proc.stderr}"
    )

    # --- the positive control: the deploy's own client certificate --------
    control = _publish(certified_id, with_cert=True)
    assert "PUBLISHED" in control.stdout, (
        f"the certified positive control failed to publish:\n{control.stdout}\n{control.stderr}"
    )

    # Wait for the CERTIFIED run to appear, bounded — the plane is a proxy plus
    # a polling dispatcher, so arrival is not instantaneous, but a plane that is
    # genuinely broken must make this test FAIL rather than hang.
    control_status, control_body = 0, None
    deadline = time.monotonic() + DOC_PLANE_ARRIVAL_TIMEOUT_SEC
    while time.monotonic() < deadline:
        control_status, control_body = _get(f"/runs/{certified_id}/data")
        if control_status == 200:
            break
        time.sleep(1.0)
    assert control_status == 200, (
        "the positive control never reached the bridge within "
        f"{DOC_PLANE_ARRIVAL_TIMEOUT_SEC:.0f}s, so the refusal below proves nothing about "
        f"certificates: {control_status} {control_body}"
    )

    # Only now is the forged read meaningful: the certified run arriving proves
    # the plane is delivering, and gives the forged one every chance to have
    # arrived too if the socket had accepted it.

    status, body = _get(f"/runs/{forged_id}/data")
    assert status == 404, (
        f"the bridge accepted documents from an uncertified publisher: {status} {body}"
    )
