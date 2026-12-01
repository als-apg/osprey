"""MCP tools: author and validate a session-tier Bluesky plan file.

Both tools are thin HTTP clients of the bridge's authoring routes and reach
NO hardware — ``write_plan`` only writes a file (never imports or
execs it), and ``validate_plan``'s dry run drives mock devices only,
in a subprocess with ``EPICS_CA_*`` neutralized (see
``osprey.services.bluesky_bridge.plan_validation``). Both therefore work
identically whether writes are allowed or not, and
neither carries the kill-switch (``_WRITES_CHECK``) hook — see the ``bluesky``
``ServerDefinition`` in ``registry/mcp.py``. Both are still approval-gated
(``permissions_ask``) so a human sees every authored/validated plan body.

==========================  =================================================
Tool                        Bridge endpoint
==========================  =================================================
write_plan          POST /plans/session
validate_plan       POST /plans/validate
==========================  =================================================

Same conventions as ``read_tools.py``: ``async def``, JSON string return
(``json.dumps`` / ``make_error``), blocking HTTP dispatched via
``anyio.to_thread.run_sync``, and the shared ``_http_post_json`` /
``bridge_error_message`` helpers from ``bluesky/server_context.py``.
"""

from __future__ import annotations

import functools
import json
import logging

import anyio

from osprey.mcp_server.bluesky.server import mcp
from osprey.mcp_server.bluesky.server_context import _http_post_json, bridge_error_message
from osprey.mcp_server.bluesky.tools.draft import _plans_panel_id
from osprey.mcp_server.bluesky.tools.queue import _relay_refusal
from osprey.mcp_server.errors import make_error
from osprey.mcp_server.http import notify_agent_activity
from osprey.services.bluesky_bridge.models import DRY_RUN_TIMEOUT_CEILING_SECONDS
from osprey.services.bluesky_bridge.plan_validation import _DRY_RUN_GRACE_SECONDS

logger = logging.getLogger("osprey.mcp_server.bluesky.tools.authoring")


def _notify_authoring_activity(tool: str, detail: str | None) -> None:
    """Sync body of the fire-and-forget activity emit (worker thread only).

    Authoring a plan changes what the human's BLUESKY panel lists, so the
    highlight targets that panel — the same id draft edits resolve, hence the
    shared :func:`~osprey.mcp_server.bluesky.tools.draft._plans_panel_id`.
    ``notify_agent_activity`` is blocking and the panel-id lookup reads
    config.yml, so both stay off the event loop behind
    ``anyio.to_thread.run_sync``.
    """
    notify_agent_activity(tool=tool, kind="panel", panel=_plans_panel_id(), detail=detail)


# ---------------------------------------------------------------------------
# Tool 1: write a session-tier plan file
# ---------------------------------------------------------------------------
@mcp.tool()
async def write_plan(
    name: str,
    writes: bool,
    body: str,
    description: str = "",
) -> str:
    """Author a session-tier plan file on the bridge. Reaches NO hardware.

    The bridge assembles a `PLAN_METADATA = {...}` block from exactly
    ``name``/``description``/``writes`` and prepends it to ``body`` (your own
    ``PARAMS`` + ``build_plan`` source, per the layered directory catalog's
    file contract), writing the combined text as one file. The bridge NEVER
    imports or execs this file — it is inert until validate_plan passes it
    and, later, a human approves launching it. Re-authoring an existing
    ``name`` overwrites the file and invalidates any prior passing validation
    (its content hash changes).

    Which channels the plan touches is NOT declared here. Declare it in the
    ``body``'s `PARAMS` model with the role-typed field helpers from
    ``osprey.services.bluesky_bridge.plan_fields`` — ``MovableChannels`` /
    ``TriggeredChannels`` / ``ReadableChannels`` for a list field,
    ``MovableChannel`` / ``TriggeredChannel`` / ``ReadableChannel`` for one
    channel inside a nested model. A command the plan fires and waits for is
    triggered, never movable. A channel the plan itself states, and no
    operator chooses, keeps its role type and takes ``fixed(...)`` from the
    same module as its default. Every consumer
    (dry-run mocks, the pre-queue channel check, the devices your
    ``build_plan`` is handed, the default figure) reads those fields, so an
    undeclared channel is simply not available to the plan.

    Args:
        name: Plan name — must be a valid Python identifier; doubles as the
            on-disk file stem and the generated metadata's ``name`` field.
        writes: Whether this plan moves or triggers a channel (vs. reading
            only). Passing true obliges the ``body`` to declare at least one
            movable or triggered channel field; the load gate quarantines a
            plan that declares none, and a ``writes: false`` plan with a
            triggered field. It has
            no effect on whether writes actually happen; that is governed
            entirely by the write verdict (the ``control_system.writes`` tier
            and the owner's switch).
        body: Your plan's own source: a `PARAMS` pydantic model (optional)
            and a `build_plan(devices, params)` callable, exactly as a
            directory-layer plan file needs — see the orm exemplar plan for
            the expected shape. A ``writes: true`` plan that opens its own run
            must declare its point count on that run:
            ``md=scan_metadata(movable=..., readable=..., points=...)``
            (also from ``plan_fields``) on the run decorator, so operators can
            watch its progress. A plan delegating to a stock bluesky plan
            inherits that stamp and needs nothing.
        description: Human-readable summary of what the plan does.

    Returns:
        JSON ``{"name", "content_hash"}`` on success — pass ``name`` to
        validate_plan next. On rejection (e.g. an invalid ``name``),
        an error envelope naming what to fix.
    """
    payload = {
        "name": name,
        "description": description,
        "writes": writes,
        "body": body,
    }
    status, resp_body = await anyio.to_thread.run_sync(_http_post_json, "/plans/session", payload)
    if status != 200:
        return make_error(
            "plan_write_rejected",
            bridge_error_message(resp_body, status),
            [
                "Check name is a valid Python identifier (used as the file stem).",
                "Check writes is present and a bool — it and name/description are "
                "the whole metadata contract.",
                "Declare the channels in the body's PARAMS with the role-typed "
                "field helpers (MovableChannels/TriggeredChannels/ReadableChannels), "
                "not in this call.",
            ],
        )

    # The file exists only past the rejection returns above: best-effort
    # highlight of the panel that now lists it; must never alter the result.
    try:
        await anyio.to_thread.run_sync(_notify_authoring_activity, "write_plan", name)
    except Exception as exc:
        logger.debug("agent-activity emit failed (non-fatal): %s", exc)
    return json.dumps(resp_body)


# ---------------------------------------------------------------------------
# Tool 2: validate a session-tier plan file
# ---------------------------------------------------------------------------
#: Seconds the validate request allows, past the dry run and its grace, for the
#: upload of a passing plan into the queue worker's namespace.
_UPLOAD_MARGIN_SECONDS = 15.0


@mcp.tool()
async def validate_plan(
    name: str,
    sample_args: dict | None = None,
    dry_run_timeout: float = 30.0,
) -> str:
    """Validate a session plan already written by write_plan. Reaches NO hardware.

    Runs the bridge's three-stage validator (static import/pattern allowlist,
    then a mock-device dry run) against the CURRENT on-disk content of the
    named session plan file — never a body you pass here directly, so the
    validated bytes are always exactly the file's bytes. The dry run drives
    in-process mock devices only, in a subprocess whose ``EPICS_CA_*``
    variables are neutralized; it never reaches a real device regardless of
    the write tier or switch. A passing validation is recorded by
    content hash so the plan becomes loadable and enqueueable;
    editing the file afterward changes its hash and drops the record, so it
    must be re-validated.

    Args:
        name: Session plan name, as passed to write_plan.
        sample_args: Sample `PARAMS` field values used to build the dry run's
            generator and mock devices (e.g. device names, point counts).
            Omit only for a `PARAMS` with no required fields. Name channels the
            worker has (list_devices): a pass is held to them when a worker is
            there to ask.
        dry_run_timeout: Seconds the dry-run subprocess is given to drive the
            plan to completion, at most ``DRY_RUN_TIMEOUT_CEILING_SECONDS``
            (300); a sample run that needs longer should sleep less.

    Returns:
        JSON ``{"passed", "reasons", "content_hash", "upload", "stand_ins"}``. ``reasons``
        is empty on a pass; on a failure it names every rejection from
        whichever stage stopped the plan. ``upload`` is
        ``{"uploaded", "reason", "detail"}`` and reports whether the bytes that
        just passed were loaded into the queue worker's namespace — a pass with
        ``uploaded: false`` is still a genuine pass (a deployment with no queue
        server has nowhere to upload to), but the plan is not enqueueable until
        an upload lands, so ``reason``/``detail`` are what to relay if a later
        queue_add is refused with ``session_plan_not_in_namespace``.
        ``stand_ins`` names each channel the dry run rehearsed against a
        stand-in recording under its own name, because no worker described it;
        a ``"note"`` then says so — relay it, since a pass there says nothing
        about the columns those channels record.

    Refusals:
        - unknown_device: ``sample_args`` name a device the queue worker did not
          build. ``details`` carry ``devices`` (every unknown name) and either
          ``available_devices`` or ``available_count`` /
          ``available_devices_url``. Read the names with list_devices, correct
          ``sample_args`` and validate again. Nothing was recorded or uploaded.
    """
    if not 0 < dry_run_timeout <= DRY_RUN_TIMEOUT_CEILING_SECONDS:
        return make_error(
            "validation_error",
            f"dry_run_timeout must be more than 0 and at most "
            f"{DRY_RUN_TIMEOUT_CEILING_SECONDS:.0f} seconds, got {dry_run_timeout}",
            [
                "The dry run bounds how long the bridge and this call wait; give the "
                "sample run less to sleep through rather than more time."
            ],
        )
    payload = {"name": name, "sample_args": sample_args, "dry_run_timeout": dry_run_timeout}
    # The request outlives the work it commissions: the bridge drives the dry
    # run for ``dry_run_timeout`` plus its grace, and only then uploads a pass.
    # Capped below that, the client reports the bridge unreachable while the
    # bridge is still validating, then passes and uploads a plan the agent was
    # told had failed.
    request_timeout = dry_run_timeout + _DRY_RUN_GRACE_SECONDS + _UPLOAD_MARGIN_SECONDS
    status, resp_body = await anyio.to_thread.run_sync(
        functools.partial(_http_post_json, "/plans/validate", payload, timeout=request_timeout)
    )
    if status == 404:
        return make_error(
            "unknown_session_plan",
            bridge_error_message(resp_body, status),
            ["Call write_plan first to author this plan name."],
        )
    if status != 200:
        return _relay_refusal(resp_body, status, fallback_hints=[])

    stand_ins = resp_body.get("stand_ins") or []
    if stand_ins:
        resp_body["note"] = (
            f"Rehearsed against a stand-in for {', '.join(map(str, stand_ins))}; "
            f"{'its' if len(stand_ins) == 1 else 'their'} columns are not the run's."
        )

    # A pass is what changes the plan's standing (loadable, enqueueable) and
    # what the panel re-renders; a failed validation leaves everything as it
    # was, so only a pass is reported.
    if resp_body.get("passed"):
        try:
            await anyio.to_thread.run_sync(
                _notify_authoring_activity, "validate_plan", f"validated {name}"
            )
        except Exception as exc:
            logger.debug("agent-activity emit failed (non-fatal): %s", exc)
    return json.dumps(resp_body)
