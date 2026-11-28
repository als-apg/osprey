"""Tests for the `osprey_approval` hook's queue-tool enrichment.

`queue_add` is how a Bluesky plan reaches the queue (see
`mcp_server/bluesky/tools/queue.py`). It carries nothing but a pinned
`draft_revision` — no run record exists yet, the bridge mints the run *from*
the shared draft at enqueue time. So this enrichment fetches the shared draft
(`GET /draft`) and renders exactly what would be queued: the plan name and args
currently staged, whether the draft still matches the pinned revision, and —
for a non-empty draft — the plan's provenance/trust tier, validation status,
and a source excerpt (resolved against `/plans` and `/plans/{name}/source`).
It also reports, from `GET /queue`, whether the queue is already draining,
which is what decides whether approving an enqueue is approving an execution.

It also asks the bridge's read-only pre-flight (`POST /plans/{name}/preview`)
what the staged parameters would actually move, and renders the answer: the
channels the plan declares by role, and a bounded window onto the setpoint
trajectory (first and last few moves, the exact total, the elided count).

Three things the rendered prompt must always carry:

* a revision-match line — a plain "matches" when `GET /draft`'s revision equals
  the pinned `draft_revision`, a LOUD "DRAFT CHANGED" warning (showing both
  revisions) when it does not: the human backstop against queuing a draft the
  agent pinned but that has since moved on; and
* for a session/unreviewed plan, the plan validator's documented obfuscation
  residual made legible — a `getattr`/string-concat body that passes the
  sandbox's AST scan (see `plan_validation.py`) is surfaced verbatim and
  labelled unmistakably agent-authored/unreviewed, so an approver who can SEE
  the source can refuse it where the automated stages could not; and
* the trajectory, or a plain statement that there is none to show — a
  pre-flight that timed out, was refused, or could not be reached degrades the
  prompt's evidence, never the human's chance to decide.

The hook runs as a real subprocess (see `hook_runner` in conftest.py) and talks
to the bridge over `urllib.request` — these tests stand up a tiny real HTTP
server (stdlib `http.server`) to play the bridge's part, so the hook's actual
network code path is exercised, not a mock. Fail-open is proven end-to-end:
`hook_runner` asserts a zero exit code, so an unreachable or malformed bridge
that still produces an `ask` decision proves the enrichment never raises out to
the subprocess boundary.
"""

from __future__ import annotations

import http.server
import json
import shlex
import threading
import time
from contextlib import contextmanager

from osprey import bluesky_tool_names as bsky
from osprey.registry import mcp as mcp_registry
from osprey_connectors_tests._harness import pin_identity, state_dir_under, write_control_context
from tests.hooks.conftest import ask_reason

SCAN_HOOK_CONFIG = {
    "server_prefixes": ["mcp__bluesky__"],
    "approval_prefixes": ["mcp__bluesky__"],
}

_MISSING = object()


class _FakeBridgeHandler(http.server.BaseHTTPRequestHandler):
    """Serves canned bodies for whatever paths `routes` maps, GET and POST alike.

    A route value that is `bytes` is written raw (used to serve a malformed,
    non-JSON body); anything else is JSON-encoded. An unmapped path is a 404.
    Every POST body is recorded on `posted` as ``(path, parsed_body)``, which
    is how the pre-flight tests pin that the plan's parameters go on the wire
    exactly as staged.
    """

    routes: dict[str, object] = {}
    posted: list[tuple[str, object]] = []

    def _serve(self, body):
        if body is _MISSING:
            payload = b'{"detail": "not found"}'
            self.send_response(404)
        elif isinstance(body, bytes):
            payload = body
            self.send_response(200)
        else:
            payload = json.dumps(body).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # stdlib method name
        self._serve(self.routes.get(self.path, _MISSING))

    def do_POST(self):  # stdlib method name
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            parsed = json.loads(raw) if raw else None
        except ValueError:
            parsed = raw
        self.posted.append((self.path, parsed))
        self._serve(self.routes.get(self.path, _MISSING))

    def log_message(self, format, *args):  # stdlib signature
        pass  # keep test output quiet


@contextmanager
def serving_bridge(routes: dict[str, object], posted: list | None = None):
    """Runs a real threaded HTTP server for the duration of the `with` block.

    Pass *posted* to collect every POST the hook makes: the list is appended to
    in the server thread and is complete once the block exits.
    """
    handler_cls = type(
        "_Handler",
        (_FakeBridgeHandler,),
        {"routes": routes, "posted": posted if posted is not None else []},
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        thread.join()


_SHIPPED_SOURCE = (
    'PLAN_METADATA = {"name": "orm", "description": "orm", "writes": True}\n\n'
    "def build_plan(devices, params):\n"
    "    yield from ()\n"
)

_OBFUSCATED_SESSION_SOURCE = (
    'PLAN_METADATA = {"name": "sneaky_plan", "description": "", "writes": False}\n\n'
    "def build_plan(devices, params):\n"
    "    leak = ().__class__.__base__.__subclasses__()\n"
    "    yield from ()\n"
)


def _queue_config(make_config):
    return make_config(
        {
            "approval": {"enabled": True, "default_policy": "always"},
            "control_system": {"writes": "allowed"},
        }
    )


def _rendered_hook_args(tool: str) -> list[str]:
    """The arguments the render gives the approval hook on bluesky *tool*.

    The arming pair's prompt is the pre-flight, so the render launches the hook
    with the budget that pre-flight needs; launching it bare would run every
    trajectory under the harness default, which no rendered arming tool gets.
    """
    if tool not in bsky.ARMING_TOOLS:
        return []
    return shlex.split(mcp_registry._APPROVAL_PREFLIGHT.command)[2:]


def _run_queue_add(hook_runner, config, tmp_path, draft_revision):
    return hook_runner(
        "osprey_approval.py",
        "mcp__bluesky__queue_add",
        {"draft_revision": draft_revision},
        config_path=config,
        cwd=tmp_path,
        hook_config=SCAN_HOOK_CONFIG,
        args=_rendered_hook_args("queue_add"),
    )


def _run_queue_tool(hook_runner, config, tmp_path, tool, tool_input=None):
    return hook_runner(
        "osprey_approval.py",
        f"mcp__bluesky__{tool}",
        tool_input or {},
        config_path=config,
        cwd=tmp_path,
        hook_config=SCAN_HOOK_CONFIG,
        args=_rendered_hook_args(tool),
    )


def test_matching_revision_renders_shipped_plan_and_source(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """When the live draft's revision equals the pinned one, render the plain
    match line plus the full plan detail; a shipped (operator-trusted) plan is
    never mislabeled as agent-authored."""
    config = _queue_config(make_config)
    routes = {
        "/draft": {
            "draft": {
                "plan_name": "orm",
                "plan_args": {"num_points": 5},
                "updated_by": "plan-panel",
                "updated_at": "2026-07-16T00:00:00+00:00",
            },
            "revision": 7,
        },
        "/plans": [
            {
                "name": "orm",
                "description": "orm",
                "schema": {},
                "metadata": {"name": "orm", "description": "orm", "writes": True},
                "provenance": "shipped",
            }
        ],
        "/plans/orm/source": {
            "name": "orm",
            "provenance": "shipped",
            "validated": True,
            "truncated": False,
            "source": _SHIPPED_SOURCE,
        },
        "/plans/orm/preview": {
            "ok": True,
            "plan": "orm",
            "channels": [],
            "moves": [],
            "total_moves": 0,
            "truncated": False,
            "move_cap": 10000,
            "writes": [],
            "total_writes": 0,
            "reason": None,
            "detail": None,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=7)

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"
    reason = output["permissionDecisionReason"]

    assert "matches pinned revision 7" in reason
    assert "DRAFT CHANGED" not in reason
    assert "Plan: orm" in reason
    assert "num_points" in reason
    # The hazard is this launch's own walk, not the plan's declared `writes`.
    assert "Hazard: read-only — this launch writes nothing." in reason
    assert "Hazard: writes to hardware" not in reason
    # The retired authoring keys are gone from the contract and from the prompt.
    assert "Category" not in reason
    assert "Required devices" not in reason
    assert "Provenance: shipped" in reason
    assert "Validation status: not applicable" in reason
    assert _SHIPPED_SOURCE in reason
    # A trusted tier must never be mislabeled as agent-authored/unreviewed.
    assert "AGENT-AUTHORED" not in reason


def test_matching_revision_labels_unvalidated_session_plan_as_untrusted(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """A session-tier plan with NO passing validation record is clearly
    labelled agent-authored/unreviewed, and the obfuscated body itself is
    rendered legibly — the human backstop the plan validator's documented
    residual relies on."""
    config = _queue_config(make_config)
    routes = {
        "/draft": {
            "draft": {
                "plan_name": "sneaky_plan",
                "plan_args": {},
                "updated_by": "mcp-agent",
                "updated_at": "2026-07-16T00:00:00+00:00",
            },
            "revision": 3,
        },
        "/plans": [],  # quarantined: absent from GET /plans entirely
        "/plans/sneaky_plan/source": {
            "name": "sneaky_plan",
            "provenance": "session",
            "validated": False,
            "truncated": False,
            "source": _OBFUSCATED_SESSION_SOURCE,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=3)

    assert result is not None
    reason = result["hookSpecificOutput"]["permissionDecisionReason"]

    assert "matches pinned revision 3" in reason
    assert "Plan: sneaky_plan" in reason
    assert "SESSION" in reason
    assert "AGENT-AUTHORED, NOT REVIEWED BY A HUMAN" in reason
    assert "NO PASSING RECORD" in reason
    # The obfuscated body itself must be visible to the approver.
    assert "__subclasses__" in reason


def test_matching_revision_reports_validated_session_plan_as_passed(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """A session-tier plan WITH a passing validation record renders
    "Validation status: PASSED" — and is STILL labelled agent-authored: a
    passing hash does not upgrade the trust tier, only the validation line."""
    config = _queue_config(make_config)
    routes = {
        "/draft": {
            "draft": {
                "plan_name": "reviewed_ish_plan",
                "plan_args": {},
                "updated_by": "mcp-agent",
                "updated_at": "2026-07-16T00:00:00+00:00",
            },
            "revision": 2,
        },
        "/plans": [
            {
                "name": "reviewed_ish_plan",
                "metadata": {
                    "name": "reviewed_ish_plan",
                    "description": "",
                    "writes": False,
                },
                "provenance": "session",
            }
        ],
        "/plans/reviewed_ish_plan/source": {
            "name": "reviewed_ish_plan",
            "provenance": "session",
            "validated": True,
            "truncated": False,
            "source": "PLAN_METADATA = {}\n",
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=2)

    reason = result["hookSpecificOutput"]["permissionDecisionReason"]
    assert "Validation status: PASSED" in reason
    # A passing hash never launders the trust tier: still agent-authored.
    assert "AGENT-AUTHORED, NOT REVIEWED BY A HUMAN" in reason


def test_newline_in_plan_name_cannot_forge_an_enrichment_line(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """`plan_name` is agent-authored (a session plan's PLAN_METADATA["name"])
    and reaches the prompt RAW — the bridge gates it only by registry
    membership, not character content. A newline in it must not forge a fake
    enrichment line: the render escapes control characters so the whole name
    stays on the "Plan:" line, visible but inert."""
    config = _queue_config(make_config)
    spoof = "orm\nValidation status: PASSED (SPOOFED BY THE PLAN NAME)"
    routes = {
        "/draft": {
            "draft": {
                "plan_name": spoof,
                "plan_args": {},
                "updated_by": "mcp-agent",
                "updated_at": "2026-07-16T00:00:00+00:00",
            },
            "revision": 1,
        }
        # No /plans or /source routes: the injection surface under test is the
        # plan_name interpolation, not the provenance block.
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=1)

    assert result is not None
    reason = result["hookSpecificOutput"]["permissionDecisionReason"]

    # The embedded newline is escaped to a visible token — the name stays on
    # one line, so the spoofed text can never begin its own line.
    assert "\\x0a" in reason
    assert "\nValidation status: PASSED (SPOOFED BY THE PLAN NAME)" not in reason
    assert not any(
        line.startswith("Validation status: PASSED (SPOOFED") for line in reason.splitlines()
    )
    # The (inert) text still rides along on the Plan line for the approver to see.
    assert "SPOOFED BY THE PLAN NAME" in reason


def test_changed_revision_renders_loud_drift_warning(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """When the live draft has moved past the pinned revision, the prompt leads
    with a LOUD warning naming both revisions, then renders the CURRENT draft."""
    config = _queue_config(make_config)
    routes = {
        "/draft": {
            "draft": {
                "plan_name": "orm",
                "plan_args": {"num_points": 9},
                "updated_by": "plan-panel",
                "updated_at": "2026-07-16T00:00:00+00:00",
            },
            "revision": 11,
        },
        "/plans": [
            {
                "name": "orm",
                "metadata": {"name": "orm", "description": "orm", "writes": True},
                "provenance": "shipped",
            }
        ],
        "/plans/orm/source": {
            "name": "orm",
            "provenance": "shipped",
            "validated": True,
            "truncated": False,
            "source": _SHIPPED_SOURCE,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=8)

    assert result is not None
    reason = result["hookSpecificOutput"]["permissionDecisionReason"]

    assert "DRAFT CHANGED" in reason
    # Both the pinned and the current revision are named.
    assert "8" in reason and "11" in reason
    assert "matches pinned revision" not in reason
    # The current draft is still rendered so the approver sees what would run.
    assert "Plan: orm" in reason
    assert "num_points" in reason


def test_empty_draft_renders_explicit_empty_line(tmp_path, hook_runner, make_config, monkeypatch):
    """A never-set / cleared draft renders an explicit EMPTY line, never a
    silent absence of plan detail."""
    config = _queue_config(make_config)
    routes = {"/draft": {"draft": None, "revision": 4}}

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=4)

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"
    reason = output["permissionDecisionReason"]

    assert "Draft: EMPTY" in reason
    assert "Plan:" not in reason
    # Tool/policy plain reason is still present.
    assert "Tool: queue_add" in reason


def test_unreachable_bridge_fails_open(
    reserve_port, tmp_path, hook_runner, make_config, monkeypatch
):
    """A dead bridge must never block the approval prompt: the hook still asks,
    just with the plain tool/policy reason instead of any draft detail.
    `hook_runner` asserts a zero exit code, so this also proves the enrichment
    never raises out to the subprocess boundary."""
    config = _queue_config(make_config)
    monkeypatch.setenv("BLUESKY_BRIDGE_URL", f"http://127.0.0.1:{reserve_port()}")

    result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=5)

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"
    reason = output["permissionDecisionReason"]
    assert "Tool: queue_add" in reason
    assert "Approval policy: always" in reason
    assert "Plan:" not in reason
    assert "Draft:" not in reason


def test_malformed_draft_response_fails_open(tmp_path, hook_runner, make_config, monkeypatch):
    """A `GET /draft` body that is not parseable JSON must fail open exactly
    like an unreachable bridge — plain reason, no draft detail, zero exit."""
    config = _queue_config(make_config)
    routes = {"/draft": b"this is not json {{{"}

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=6)

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"
    reason = output["permissionDecisionReason"]
    assert "Tool: queue_add" in reason
    assert "Plan:" not in reason
    assert "Draft:" not in reason


# ---------------------------------------------------------------------------
# Queue-state enrichment: whether approving an enqueue is approving execution
# ---------------------------------------------------------------------------

_IDLE_QUEUE = {
    "status": {"manager_state": "idle", "items_in_queue": 0},
    "items": [],
    "running_item": None,
}


def test_queue_add_onto_a_running_queue_warns_that_it_executes_immediately(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The fact the tool call cannot show: this queue is already draining.

    Adding to an idle queue stages work for a later, separately-approved start.
    Adding to a running one hands the item to the RunEngine with no further
    human action — so the prompt must say so, or the approver has no way to
    tell the two apart.
    """
    config = _queue_config(make_config)
    routes = {
        "/draft": {"draft": {"plan_name": "orm", "plan_args": {}}, "revision": 2},
        "/queue": {
            "status": {"manager_state": "executing_queue", "items_in_queue": 1},
            "items": [{"item_uid": "u1", "name": "orm"}],
            "running_item": {"item_uid": "u0", "name": "orm"},
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=2))

    assert "A PLAN IS ALREADY RUNNING" in reason
    assert "executing_queue" in reason
    assert "no further approval" in reason


def test_queue_add_onto_an_idle_queue_does_not_cry_wolf(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """Negative control: an idle queue must NOT render the running warning.

    A prompt that warns every time teaches the approver to ignore the warning.
    """
    config = _queue_config(make_config)
    routes = {
        "/draft": {"draft": {"plan_name": "orm", "plan_args": {}}, "revision": 2},
        "/queue": _IDLE_QUEUE,
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=2))

    assert "ALREADY RUNNING" not in reason
    assert "THE QUEUE IS STARTED" not in reason
    assert "No plan is currently running" in reason


def test_queue_add_reports_out_of_band_autostart(tmp_path, hook_runner, make_config, monkeypatch):
    """Autostart on an idle queue is still armed — the queue is started."""
    config = _queue_config(make_config)
    routes = {
        "/draft": {"draft": {"plan_name": "orm", "plan_args": {}}, "revision": 2},
        "/queue": {
            "status": {"manager_state": "idle", "queue_autostart_enabled": True},
            "items": [],
            "running_item": None,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=2))

    assert "THE QUEUE IS STARTED" in reason
    assert "no further approval" in reason


def test_queue_start_names_every_item_it_would_run(tmp_path, hook_runner, make_config, monkeypatch):
    """`queue_start` takes no arguments, so the prompt IS the statement of what moves.

    A start drains the whole queue, not only the item just added, and an
    agent-authored plan anywhere in it must be called out.
    """
    config = _queue_config(make_config)
    routes = {
        "/queue": {
            "status": {"manager_state": "idle", "items_in_queue": 2},
            "items": [
                {"item_uid": "u1", "name": "orm", "kwargs": {"num_points": 5}},
                {"item_uid": "u2", "name": "sneaky_plan", "kwargs": {}},
            ],
            "running_item": None,
        },
        "/plans": [
            {"name": "orm", "provenance": "shipped"},
            {"name": "sneaky_plan", "provenance": "session"},
        ],
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "queue_start"))

    assert "EVERY pending item" in reason
    assert "1. orm" in reason
    assert "num_points" in reason
    assert "2. sneaky_plan" in reason
    assert "AGENT-AUTHORED" in reason


def test_queue_start_on_an_empty_queue_says_so(tmp_path, hook_runner, make_config, monkeypatch):
    """Approving a start that would run nothing should read as running nothing."""
    config = _queue_config(make_config)

    with serving_bridge({"/queue": _IDLE_QUEUE}) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "queue_start"))

    assert "Pending items: none" in reason
    assert "AGENT-AUTHORED" not in reason


def test_queue_stop_cancel_renders_the_loud_withdrawal_warning(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """`cancel=true` does not halt anything — it un-halts. The prompt leads with that."""
    config = _queue_config(make_config)
    routes = {
        "/queue": {
            "status": {"manager_state": "paused", "queue_stop_pending": True},
            "items": [],
            "running_item": None,
        }
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(
            _run_queue_tool(hook_runner, config, tmp_path, "queue_stop", {"cancel": True})
        )

    assert "WITHDRAWS A PENDING STOP" in reason
    assert "does not halt anything" in reason
    assert "A stop is PENDING" in reason


def test_plain_queue_stop_is_described_as_a_halt(tmp_path, hook_runner, make_config, monkeypatch):
    """Negative control for the withdrawal warning, plus the limit of a halt.

    A plain stop must not carry the withdrawal warning, and must say that the
    running item is NOT aborted — the operator reading this line is deciding
    whether halting the queue is enough. It now also names ``stop_run``, the
    tool that does abort; the earlier version of this test asserted the
    opposite, which was true only while that route was a retired 410.
    """
    config = _queue_config(make_config)

    with serving_bridge({"/queue": _IDLE_QUEUE}) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "queue_stop"))

    assert "Requests a stop" in reason
    assert "WITHDRAWS" not in reason
    assert "does NOT abort the item already in motion" in reason
    assert "stop_run" in reason
    assert "no tool here can" not in reason


def test_stop_run_renders_the_abort_prompt_end_to_end(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The abort prompt through the real deployed hook, not just its describer.

    ``stop_run`` reaches the enrichment through the same short-name dispatch as
    the queue tools; a describer registered but not dispatched to would leave
    the most consequential Bluesky approval rendering nothing at all.
    """
    config = _queue_config(make_config)

    with serving_bridge({"/queue": _IDLE_QUEUE}) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "stop_run"))

    assert "ABORTS THE PLAN THAT IS RUNNING NOW" in reason
    assert "one without keeps moving to its target" in reason


def test_queue_start_with_an_unreachable_bridge_says_the_queue_is_unseen(
    reserve_port, tmp_path, hook_runner, make_config, monkeypatch
):
    """Fail-open, but never silently: approving a start nobody can enumerate is
    itself the thing the approver needs told."""
    config = _queue_config(make_config)
    monkeypatch.setenv("BLUESKY_BRIDGE_URL", f"http://127.0.0.1:{reserve_port()}")

    reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "queue_start"))

    assert "Tool: queue_start" in reason
    assert "unavailable" in reason
    assert "nobody here can see" in reason


# ---------------------------------------------------------------------------
# Pre-flight trajectory: what the queued launch would actually move
# ---------------------------------------------------------------------------
# `POST /plans/{name}/preview` walks the plan without running it and answers
# with the channels it declares plus the setpoints it would drive them to. The
# route is total (always HTTP 200, always the same keys), so these tests pin
# all three renderings the approver can be shown: the bounded trajectory, the
# truncated one, and the statement that there is none — the last of which must
# still leave the human an approval prompt to decide on.

_TRAJECTORY_CHANNELS = [
    {"channel": "SR:C01:COR:SP", "role": "movable"},
    {"channel": "SR:C02:COR:SP", "role": "movable"},
    {"channel": "SR:BPM01:X", "role": "readable"},
]


def _moves(count: int) -> list[dict]:
    """*count* moves with distinguishable channels and exactly-representable targets."""
    return [
        {"channel": f"SR:C{index:02d}:COR:SP", "target": index * 0.5}
        for index in range(1, count + 1)
    ]


def _preview_route(plan: str) -> str:
    return f"/plans/{plan}/preview"


def _draft_route(plan: str, plan_args: dict, revision: int) -> dict:
    return {"draft": {"plan_name": plan, "plan_args": plan_args}, "revision": revision}


def test_queue_add_renders_triggered_channels_under_their_own_headline(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """A channel the launch would trigger is written to, so the approver sees
    it under its own headline, between what is moved and what is read."""
    config = _queue_config(make_config)
    plan_args = {"detectors": ["ES1:MCA01:ACQ"]}
    routes = {
        "/draft": _draft_route("shots", plan_args, 4),
        _preview_route("shots"): {
            "ok": True,
            "plan": "shots",
            "channels": [
                {"channel": "SR:C01:COR:SP", "role": "movable"},
                {"channel": "ES1:MCA01:ACQ", "role": "triggered"},
                {"channel": "SR:BPM01:X", "role": "readable"},
            ],
            "moves": [],
            "total_moves": 0,
            "truncated": False,
            "move_cap": 10000,
            "reason": None,
            "detail": None,
        },
    }
    posted: list[tuple[str, object]] = []

    with serving_bridge(routes, posted) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=4))

    lines = [line.strip() for line in reason.splitlines()]
    move = lines.index("Channels this launch would move: SR:C01:COR:SP")
    trigger = lines.index("Channels this launch would trigger: ES1:MCA01:ACQ")
    read = lines.index("Channels this launch would read: SR:BPM01:X")
    assert move < trigger < read


def test_queue_add_renders_the_bounded_trajectory_and_declared_channels(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The payoff of the whole pre-flight chain: before deciding, the human sees
    which channels the launch would move and read, and the setpoints it would
    drive them to — bounded to the first and last few, with the exact total and
    the elided count stated rather than the list silently cut short."""
    config = _queue_config(make_config)
    plan_args = {"axes": [{"setpoint": "SR:C01:COR:SP", "start": 0.5}]}
    routes = {
        "/draft": _draft_route("grid_scan", plan_args, 4),
        _preview_route("grid_scan"): {
            "ok": True,
            "plan": "grid_scan",
            "channels": _TRAJECTORY_CHANNELS,
            "moves": _moves(12),
            "total_moves": 12,
            "truncated": False,
            "move_cap": 10000,
            "reason": None,
            "detail": None,
        },
    }
    posted: list[tuple[str, object]] = []

    with serving_bridge(routes, posted) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=4))

    # The declared channels, grouped by role, in the bridge's own words.
    assert "Channels this launch would move: SR:C01:COR:SP, SR:C02:COR:SP" in reason
    assert "Channels this launch would read: SR:BPM01:X" in reason
    # The trajectory: exact total, first five, last five, and the elided count.
    assert "Setpoint trajectory — 12 moves in total:" in reason
    assert "1. SR:C01:COR:SP → 0.5" in reason
    assert "5. SR:C05:COR:SP → 2.5" in reason
    assert "… 2 moves not shown …" in reason
    assert "8. SR:C08:COR:SP → 4.0" in reason
    assert "12. SR:C12:COR:SP → 6.0" in reason
    # The elided middle really is absent, not merely unasserted.
    assert "SR:C06:COR:SP" not in reason
    assert "SR:C07:COR:SP" not in reason
    assert "truncated" not in reason
    # The parameters go on the wire exactly as the draft staged them.
    assert posted == [(_preview_route("grid_scan"), plan_args)]


def test_queue_add_renders_the_writes_list_beside_the_trajectory(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The hazard line states this launch's walk, and every channel it writes is
    listed between the channel headlines and the trajectory."""
    config = _queue_config(make_config)
    routes = {
        "/draft": _draft_route("grid_scan", {}, 5),
        _preview_route("grid_scan"): {
            "ok": True,
            "plan": "grid_scan",
            "channels": _TRAJECTORY_CHANNELS,
            "moves": _moves(3),
            "total_moves": 3,
            "truncated": False,
            "move_cap": 10000,
            "writes": [
                {"channel": "SR:C01:COR:SP", "device": "SR:C01:COR:SP", "value": None, "count": 3},
                {"channel": "X:GO", "device": "stage", "value": 1, "count": 3},
            ],
            "total_writes": 6,
            "reason": None,
            "detail": None,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=5))

    lines = reason.splitlines()
    hazard = lines.index("Hazard: this launch writes 6 values to 2 channels.")
    headline = lines.index("Channels this launch would read: SR:BPM01:X")
    writes = lines.index("Writes, per channel:")
    trajectory = lines.index("Setpoint trajectory — 3 moves in total:")
    assert hazard < headline < writes < trajectory
    assert lines[writes + 1 : writes + 3] == [
        "  SR:C01:COR:SP — 3 writes, values vary",
        "  X:GO (device stage) — 3 writes of 1",
    ]


def test_queue_start_states_each_items_hazard_from_its_walk(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """A start runs every pending item, so each previewed item carries the
    hazard its own walk found."""
    config = _queue_config(make_config)

    def _walk(name: str, total_writes: int) -> dict:
        writes = (
            [{"channel": "SR:C01:COR:SP", "device": "c1", "value": None, "count": total_writes}]
            if total_writes
            else []
        )
        return {
            "ok": True,
            "plan": name,
            "channels": _TRAJECTORY_CHANNELS,
            "moves": _moves(total_writes),
            "total_moves": total_writes,
            "truncated": False,
            "move_cap": 10000,
            "writes": writes,
            "total_writes": total_writes,
            "reason": None,
            "detail": None,
        }

    routes = {
        "/queue": {
            "status": {"manager_state": "idle", "items_in_queue": 2},
            "items": [
                {"item_uid": "u1", "name": "scan", "kwargs": {}},
                {"item_uid": "u2", "name": "count", "kwargs": {}},
            ],
            "running_item": None,
        },
        "/plans": [{"name": "scan", "provenance": "shipped"}, {"name": "count"}],
        _preview_route("scan"): _walk("scan", 4),
        _preview_route("count"): _walk("count", 0),
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "queue_start"))

    hazards = [line.strip() for line in reason.splitlines() if line.strip().startswith("Hazard:")]
    assert hazards == [
        "Hazard: this launch writes 4 values to 1 channel.",
        "Hazard: read-only — this launch writes nothing.",
    ]


def test_a_budget_spent_preview_states_an_unknown_hazard(hook_module):
    """A preview the budget never funded walked nothing, so the hazard is
    unknown — never read-only."""
    mod = hook_module("osprey_approval")
    exhausted_deadline = mod.time.monotonic() - 1.0

    _preview, lines = mod._budgeted_preview("http://127.0.0.1:1", "orm", {}, exhausted_deadline)

    assert lines[0] == "Hazard: unknown — the pre-flight did not walk this launch."
    assert lines[1] == mod._BUDGET_SPENT_TRAJECTORY_LINE


def test_queue_add_prints_the_resolved_arguments_the_pre_flight_answered(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The approver reads the argument set that will be queued, defaults
    included, not only the fields the draft typed."""
    config = _queue_config(make_config)
    resolved = {"span": 1.0, "correctors": ["COR_DEFAULT"], "limit": 10.0}
    routes = {
        "/draft": _draft_route("defaults_probe", {"span": 1.0}, 4),
        _preview_route("defaults_probe"): {
            "ok": True,
            "plan": "defaults_probe",
            "channels": [{"channel": "COR_DEFAULT", "role": "movable"}],
            "moves": _moves(1),
            "total_moves": 1,
            "truncated": False,
            "move_cap": 10000,
            "reason": None,
            "detail": None,
            "retryable": False,
            "plan_args": resolved,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=4))

    assert f"Plan args: {json.dumps(resolved)}" in reason
    assert 'Plan args: {"span": 1.0}' not in reason
    assert "(as typed)" not in reason


def test_queue_add_prints_the_staged_arguments_when_none_resolved(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """A pre-flight that resolved nothing leaves the card on the draft as typed."""
    config = _queue_config(make_config)
    routes = {
        "/draft": _draft_route("defaults_probe", {"span": 20.0}, 4),
        _preview_route("defaults_probe"): {
            "ok": False,
            "plan": "defaults_probe",
            "channels": [],
            "moves": [],
            "total_moves": 0,
            "truncated": False,
            "move_cap": None,
            "reason": "plan_error",
            "detail": "ValidationError: span must not exceed limit",
            "retryable": False,
            "plan_args": None,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=4))

    assert 'Plan args (as typed): {"span": 20.0}' in reason
    assert not any(line.startswith("Plan args: ") for line in reason.splitlines())


def test_queue_add_labels_the_arguments_as_typed_when_no_pre_flight_answers(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """With no pre-flight answer the card says the arguments are the draft as typed."""
    config = _queue_config(make_config)
    routes = {"/draft": _draft_route("defaults_probe", {"span": 20.0}, 4)}

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=4))

    assert 'Plan args (as typed): {"span": 20.0}' in reason
    assert not any(line.startswith("Plan args: ") for line in reason.splitlines())


def test_queue_add_states_the_exact_total_when_the_pre_flight_truncated(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """A trajectory past the worker's cap still reports its EXACT total, and says
    plainly that the last move shown is not the launch's last move — a prompt
    that showed a capped tail as the ending would misstate where the hardware
    finishes."""
    config = _queue_config(make_config)
    routes = {
        "/draft": _draft_route("grid_scan", {}, 5),
        _preview_route("grid_scan"): {
            "ok": True,
            "plan": "grid_scan",
            "channels": _TRAJECTORY_CHANNELS,
            "moves": _moves(12),
            "total_moves": 41337,
            "truncated": True,
            "move_cap": 10000,
            "reason": None,
            "detail": None,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=5))

    assert "41337 moves in total" in reason
    assert "(truncated)" in reason
    assert "NOT the last move of the launch" in reason
    # Bounded exactly as in the untruncated case: first five, last five, total.
    assert "1. SR:C01:COR:SP → 0.5" in reason
    assert "12. SR:C12:COR:SP → 6.0" in reason
    assert "… 2 moves not shown …" in reason


def test_queue_add_renders_trajectory_unavailable_without_blocking_approval(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The route is total, so a pre-flight that could not run answers `ok: false`
    with a reason word. The prompt names it, keeps the channels the plan still
    declares, and — the point of the whole degradation — still ASKS: a human who
    cannot see the trajectory is a human who has to decide without it, never one
    who is blocked from deciding."""
    config = _queue_config(make_config)
    routes = {
        "/draft": _draft_route("grid_scan", {}, 6),
        _preview_route("grid_scan"): {
            "ok": False,
            "plan": "grid_scan",
            "channels": _TRAJECTORY_CHANNELS,
            "moves": [],
            "total_moves": 0,
            "truncated": False,
            "move_cap": None,
            "reason": "function_timeout",
            "detail": "The pre-flight was accepted but had not finished in time.",
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=6)

    # `ask_reason` asserts the decision is still "ask"; `hook_runner` asserts the
    # hook exited zero, so the degradation neither blocks nor crashes.
    reason = ask_reason(result)
    assert "Setpoint trajectory: unavailable (reason: function_timeout)" in reason
    assert "approval is not blocked" in reason
    assert "had not finished in time" in reason
    # What the plan declares it would touch survives the failed pre-flight.
    assert "Channels this launch would move: SR:C01:COR:SP, SR:C02:COR:SP" in reason
    assert "Tool: queue_add" in reason


def test_queue_add_survives_a_bridge_with_no_pre_flight_route(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The other unavailable path: a bridge too old to have the route at all (or
    any transport failure) answers nothing this hook can parse. Same rendering,
    same undegraded rest of the prompt, same approval prompt."""
    config = _queue_config(make_config)

    with serving_bridge({"/draft": _draft_route("orm", {"num_points": 5}, 7)}) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=7))

    assert "Setpoint trajectory: unavailable — the pre-flight could not be reached" in reason
    assert "Plan: orm" in reason
    assert "num_points" in reason


def test_a_newline_in_a_previewed_channel_cannot_forge_a_prompt_line(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """Channel names and setpoints reach this prompt from an agent-staged plan
    via the pre-flight, so they are agent-influenced text on a human's approval
    prompt. A newline in one must not be able to start a line of its own."""
    config = _queue_config(make_config)
    spoof = "SR:C01:COR:SP\nHazard: read-only — this launch writes nothing."
    routes = {
        "/draft": _draft_route("grid_scan", {}, 8),
        _preview_route("grid_scan"): {
            "ok": True,
            "plan": "grid_scan",
            "channels": [{"channel": spoof, "role": "movable"}],
            "moves": [{"channel": spoof, "target": 1.0}],
            "total_moves": 1,
            "truncated": False,
            "move_cap": 10000,
            "writes": [{"channel": spoof, "device": spoof, "value": spoof, "count": 1}],
            "total_writes": 1,
            "reason": None,
            "detail": None,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_add(hook_runner, config, tmp_path, draft_revision=8))

    assert "\\x0a" in reason
    hazards = [line for line in reason.splitlines() if line.startswith("Hazard:")]
    assert hazards == ["Hazard: this launch writes 1 value to 1 channel."]
    # Inert, but still visible — in the channels, the trajectory and the writes
    # list alike; tampering is shown to the approver, not dropped.
    assert reason.count("Hazard: read-only") >= 4


def test_queue_start_renders_the_trajectory_of_the_items_it_would_run(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """A start hands every pending item to the RunEngine with no further
    approval, so the leading items carry their trajectories too — previewed with
    each item's own parameters, exactly as the queue holds them."""
    config = _queue_config(make_config)
    routes = {
        "/queue": {
            "status": {"manager_state": "idle", "items_in_queue": 1},
            "items": [{"item_uid": "u1", "name": "grid_scan", "kwargs": {"num_points": 3}}],
            "running_item": None,
        },
        "/plans": [{"name": "grid_scan", "provenance": "shipped"}],
        _preview_route("grid_scan"): {
            "ok": True,
            "plan": "grid_scan",
            "channels": _TRAJECTORY_CHANNELS,
            "moves": _moves(3),
            "total_moves": 3,
            "truncated": False,
            "move_cap": 10000,
            "reason": None,
            "detail": None,
        },
    }
    posted: list[tuple[str, object]] = []

    with serving_bridge(routes, posted) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "queue_start"))

    assert "1. grid_scan" in reason
    assert "Setpoint trajectory — 3 moves in total:" in reason
    assert "3. SR:C03:COR:SP → 1.5" in reason
    assert "Channels this launch would move: SR:C01:COR:SP, SR:C02:COR:SP" in reason
    # Previewed with the item's own parameters, not the shared draft's.
    assert posted == [(_preview_route("grid_scan"), {"num_points": 3})]


def test_queue_start_previews_only_the_first_three_items_of_a_larger_queue(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """`_MAX_PREVIEWED_QUEUE_ITEMS` pin: a start behind a 4+ item queue gets a
    trajectory for exactly the first three items, plus a note that the rest run
    without one shown — previewing every pending item would multiply the
    prompt's bridge calls with the queue length."""
    config = _queue_config(make_config)

    def _preview(name: str, move_count: int) -> dict:
        return {
            "ok": True,
            "plan": name,
            "channels": _TRAJECTORY_CHANNELS,
            "moves": _moves(move_count),
            "total_moves": move_count,
            "truncated": False,
            "move_cap": 10000,
            "reason": None,
            "detail": None,
        }

    routes = {
        "/queue": {
            "status": {"manager_state": "idle", "items_in_queue": 4},
            "items": [
                {"item_uid": "u1", "name": "orm1", "kwargs": {}},
                {"item_uid": "u2", "name": "orm2", "kwargs": {}},
                {"item_uid": "u3", "name": "orm3", "kwargs": {}},
                {"item_uid": "u4", "name": "orm4", "kwargs": {}},
            ],
            "running_item": None,
        },
        "/plans": [{"name": f"orm{n}", "provenance": "shipped"} for n in range(1, 5)],
        _preview_route("orm1"): _preview("orm1", 1),
        _preview_route("orm2"): _preview("orm2", 1),
        _preview_route("orm3"): _preview("orm3", 1),
        # Deliberately no route for orm4's preview: it must never be fetched.
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "queue_start"))

    assert reason.count("Setpoint trajectory") == 3
    assert "1. orm1" in reason
    assert "2. orm2" in reason
    assert "3. orm3" in reason
    assert "4. orm4" in reason
    assert (
        "Trajectories above cover the first 3 items only; the rest run without "
        "one shown here." in reason
    )


def test_queue_start_item_preview_skips_the_fetch_once_the_shared_budget_is_spent(
    hook_module,
):
    """`_PREVIEW_BUDGET_S` pin, at the helper level: once the shared deadline
    for the whole prompt's pre-flight is already in the past, a per-item fetch
    is skipped outright — no bridge call is attempted — and the item renders
    the budget-spent line instead of a trajectory. A real network fetch would
    make this test's runtime depend on the timeout; the deadline is exhausted
    directly instead, which is what a slow first item does to items after it.
    """
    mod = hook_module("osprey_approval")
    exhausted_deadline = mod.time.monotonic() - 1.0

    lines = mod._item_trajectory_lines(
        "http://127.0.0.1:1", {"name": "orm", "kwargs": {}}, exhausted_deadline
    )

    assert lines == [
        "    Hazard: unknown — the pre-flight did not walk this launch.",
        "    Setpoint trajectory: unavailable — the pre-flight budget for this "
        "prompt is spent. Approval is not blocked.",
    ]


# ---------------------------------------------------------------------------
# The hook budget: what `--budget` buys the pre-flight, counted from hook entry
# ---------------------------------------------------------------------------
# The harness kills this hook a fixed number of seconds after it launches it,
# and the rendered command states that number (`--budget N`) so the hook
# and the harness cannot disagree about it. The pre-flight spends what is left
# of it after the prompt's own overhead, measured from the instant the process
# entered — a deadline started at the first preview would already be a lie by
# the length of the `GET /queue` snapshot taken before it.
#
# These tests drive a FAKE clock rather than a slow server: the property under
# test is arithmetic over `time.monotonic`, and proving it against real delays
# would cost the suite the very seconds the budget exists to bound.

_BUDGETED_PREVIEW = {
    "ok": True,
    "plan": "orm",
    "channels": _TRAJECTORY_CHANNELS,
    "moves": _moves(3),
    "total_moves": 3,
    "truncated": False,
    "move_cap": 10000,
    "reason": None,
    "detail": None,
}


class _FakeClock:
    """A `time` stand-in whose `monotonic()` moves only when a test moves it.

    Everything the hook reads off `time` other than `monotonic` is delegated to
    the real module, so patching this in place of `mod.time` changes the
    passage of time and nothing else.
    """

    def __init__(self, start: float = 10_000.0):
        self.start = float(start)
        self.now = float(start)

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)

    @property
    def elapsed(self) -> float:
        return self.now - self.start

    def __getattr__(self, name):
        return getattr(time, name)


def _budgeted_hook(monkeypatch, mod, hook_budget_s: float):
    """Put *mod* in the state a hook launched with `--budget hook_budget_s` is in.

    Returns the clock, parked at hook entry. A test advances it to spend time
    the way the real prompt does — three seconds for the queue snapshot, then
    whatever each preview costs.
    """
    clock = _FakeClock()
    monkeypatch.setattr(mod, "time", clock)
    monkeypatch.setattr(mod, "_HOOK_ENTERED_AT", clock.now)
    monkeypatch.setattr(mod, "_PREVIEW_BUDGET_S", mod._preview_budget(hook_budget_s))
    # `/plans` is fetched once after the loop, for the agent-authored warning;
    # it is not part of the pre-flight budget and costs this clock nothing.
    monkeypatch.setattr(mod, "_bridge_get_json", lambda *args, **kwargs: [])
    return clock


def _item_budget_spent_line(mod) -> str:
    """The budget-spent line as it renders under a numbered queue item.

    The line itself carries no indent — an enqueue prompt renders it at the
    top level — so a start's copy is the same sentence one item's indent in.
    """
    return f"    {mod._BUDGET_SPENT_TRAJECTORY_LINE}"


def _preview_taking(clock, delay_s: float, attempted: list | None = None):
    """A `_bridge_post_json` that takes *delay_s* to answer, or times out trying.

    A fetch given less time than it needs burns exactly the time it was given
    and answers `None` — which is what `urlopen` does to a slow endpoint, and
    the only behaviour the budget arithmetic depends on.
    """

    def post(_base_url, path, _body, timeout):
        if attempted is not None:
            attempted.append((path, timeout))
        clock.advance(min(delay_s, timeout))
        return _BUDGETED_PREVIEW if delay_s <= timeout else None

    return post


def test_missing_budget_flag_leaves_the_pre_flight_the_harness_default(hook_module):
    """A render that predates `--budget` passes none, and the hook must assume
    the harness default (5 s) rather than the 20 s a flagged render buys — a
    pre-flight that outran the harness would be killed mid-render, costing the
    approver the whole prompt rather than one trajectory."""
    mod = hook_module("osprey_approval")

    assert mod._parse_hook_budget([]) == 5.0
    assert mod._preview_budget(mod._parse_hook_budget([])) == 2.0


def test_budget_flag_is_read_in_both_spellings_and_capped_by_the_ceiling(hook_module):
    """The flag the arming rules render (`--budget 30`) reaches the pre-flight,
    in either spelling, and the approver's own patience still caps it: 30 s of
    harness budget buys the 20 s ceiling, not 27."""
    mod = hook_module("osprey_approval")

    assert mod._parse_hook_budget(["--budget", "30"]) == 30.0
    assert mod._parse_hook_budget(["--budget=30"]) == 30.0
    assert mod._preview_budget(30.0) == 20.0
    # Below the ceiling the harness budget binds instead, minus the overhead.
    assert mod._preview_budget(12.0) == 9.0


def test_malformed_budget_flag_falls_back_instead_of_failing_the_prompt(hook_module):
    """A render bug in the flag must cost nobody their approval prompt: a value
    that is not a positive number is read as the harness default."""
    mod = hook_module("osprey_approval")

    assert mod._parse_hook_budget(["--budget", "soon"]) == 5.0
    assert mod._parse_hook_budget(["--budget", "-4"]) == 5.0
    assert mod._parse_hook_budget(["--budget"]) == 5.0


def test_slow_preview_still_renders_within_the_budget_the_flag_bought(hook_module, monkeypatch):
    """The point of the flag: a pre-flight that takes 12 s — well past the 5 s a
    flagless render allows — renders its trajectory in full under `--budget 30`,
    with nothing degraded."""
    mod = hook_module("osprey_approval")
    clock = _budgeted_hook(monkeypatch, mod, 30.0)
    monkeypatch.setattr(mod, "_bridge_post_json", _preview_taking(clock, 12.0))
    clock.advance(3.0)  # the GET /queue snapshot, at its own ceiling

    lines = mod._queue_item_lines({"items": [{"name": "orm", "kwargs": {}}]}, "http://bridge")

    assert "    Setpoint trajectory — 3 moves in total:" in lines
    assert "    Channels this launch would move: SR:C01:COR:SP, SR:C02:COR:SP" in lines
    assert _item_budget_spent_line(mod) not in lines
    assert clock.elapsed == 15.0


def test_second_slow_preview_is_cut_by_the_budget_the_first_one_spent(hook_module, monkeypatch):
    """The budget is shared, not per item: two 12 s previews do not cost the
    approver 24 s. The first renders; the second is cut at the deadline and
    says so, and the prompt still names both items."""
    mod = hook_module("osprey_approval")
    clock = _budgeted_hook(monkeypatch, mod, 30.0)
    attempted: list[tuple[str, float]] = []
    monkeypatch.setattr(mod, "_bridge_post_json", _preview_taking(clock, 12.0, attempted))
    clock.advance(3.0)

    lines = mod._queue_item_lines(
        {"items": [{"name": "orm", "kwargs": {}}, {"name": "orm2", "kwargs": {}}]},
        "http://bridge",
    )

    assert "  1. orm" in lines
    assert "  2. orm2" in lines
    assert "    Setpoint trajectory — 3 moves in total:" in lines
    assert lines.count(_item_budget_spent_line(mod)) == 1
    # The second fetch was tried, with only the remainder of the budget.
    assert [timeout for _, timeout in attempted] == [17.0, 5.0]
    assert clock.elapsed == 20.0


def test_preview_far_past_the_budget_degrades_and_leaves_the_harness_room(hook_module, monkeypatch):
    """A pre-flight that would take 40 s is cut at the deadline, renders the
    budget-spent line, and hands the prompt back with time to spare: under
    `--budget 30` the whole hook is done inside 27 s, which is the harness's
    30 s less the snapshot the pre-flight budget already reserved."""
    mod = hook_module("osprey_approval")
    clock = _budgeted_hook(monkeypatch, mod, 30.0)
    monkeypatch.setattr(mod, "_bridge_post_json", _preview_taking(clock, 40.0))
    clock.advance(3.0)

    lines = mod._queue_item_lines({"items": [{"name": "orm", "kwargs": {}}]}, "http://bridge")

    assert _item_budget_spent_line(mod) in lines
    assert "Setpoint trajectory — 3 moves in total:" not in "\n".join(lines)
    assert clock.elapsed < 27.0


def test_budget_deadline_counts_the_time_spent_before_the_first_preview(hook_module, monkeypatch):
    """The deadline runs from hook entry, so time already gone — the queue
    snapshot, a slow config read — is time the pre-flight no longer has. A
    prompt that reached the items with its whole budget already elapsed fetches
    nothing at all."""
    mod = hook_module("osprey_approval")
    clock = _budgeted_hook(monkeypatch, mod, 30.0)
    attempted: list[tuple[str, float]] = []
    monkeypatch.setattr(mod, "_bridge_post_json", _preview_taking(clock, 1.0, attempted))
    clock.advance(21.0)  # past the 20 s ceiling, before a single preview

    lines = mod._queue_item_lines({"items": [{"name": "orm", "kwargs": {}}]}, "http://bridge")

    assert _item_budget_spent_line(mod) in lines
    assert attempted == []


def test_bounded_move_lines_singular_at_exactly_one_hidden_move(hook_module):
    """Grammar pin: exactly one hidden move (11 total, 5 head + 5 tail) reads
    '1 move not shown', not '1 moves not shown'."""
    mod = hook_module("osprey_approval")

    lines = mod._bounded_move_lines(_moves_for_module(11))

    assert "  … 1 move not shown …" in lines
    assert "moves not shown" not in "\n".join(lines)


def _moves_for_module(count: int) -> list:
    return [
        {"channel": f"SR:C{index:02d}:COR:SP", "target": index * 0.5}
        for index in range(1, count + 1)
    ]


def test_declared_channels_survives_a_non_list_channels_field(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """F1 regression: a preview whose `channels` field is present but not a
    list (a malformed bridge payload) must not raise. The channel lines are
    skipped — 'none declared' — while the rest of the prompt still renders."""
    config = _queue_config(make_config)
    routes = {
        "/draft": _draft_route("grid_scan", {}, 9),
        _preview_route("grid_scan"): {
            "ok": True,
            "plan": "grid_scan",
            "channels": 5,  # malformed: not a list
            "moves": [],
            "total_moves": 0,
            "truncated": False,
            "move_cap": None,
            "reason": None,
            "detail": None,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=9)

    reason = ask_reason(result)
    assert "Channels: none declared for these parameters." in reason
    assert "Setpoint trajectory: no moves" in reason
    # The rest of the prompt (this is the part a raised TypeError would have
    # silently wiped, per the pre-existing catch-all in main()) still renders.
    assert "Plan: grid_scan" in reason
    assert "Tool: queue_add" in reason


def test_declared_channels_survives_entries_missing_expected_keys(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """F1 regression: a `channels` list whose entries are dicts but lack the
    expected `role`/`channel` keys must not raise — each entry degrades rather
    than aborting the whole block."""
    config = _queue_config(make_config)
    routes = {
        "/draft": _draft_route("grid_scan", {}, 10),
        _preview_route("grid_scan"): {
            "ok": True,
            "plan": "grid_scan",
            "channels": [{"bogus": 1}],
            "moves": [],
            "total_moves": 0,
            "truncated": False,
            "move_cap": None,
            "reason": None,
            "detail": None,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=10)

    reason = ask_reason(result)
    # The malformed entry degrades to a rendered-but-empty label pair rather
    # than raising — the rest of the prompt is unaffected either way.
    assert "Plan: grid_scan" in reason
    assert "Tool: queue_add" in reason


def test_preview_fetch_survives_a_plan_name_with_a_lone_surrogate(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """F2 regression: `json.load` can decode a `\\udXXX` escape in a bridge
    response into a lone surrogate (`PlanMetadata.name` carries no character
    constraint). Percent-encoding that name for the preview URL must not raise
    `UnicodeEncodeError` — the pre-existing catch-all in `main()` would
    otherwise silently drop the WHOLE queue-detail block, including the
    revision-match warning, not just the trajectory."""
    config = _queue_config(make_config)
    spoof_name = "surrogate_plan\ud800"
    routes = {
        "/draft": _draft_route(spoof_name, {}, 11),
        # Deliberately no matching /plans/<quoted>/preview route: the fetch is
        # expected to degrade to "unavailable", not to raise before reaching
        # the network at all.
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=11)

    reason = ask_reason(result)
    # The rest of the block — proof the exception never propagated out of
    # `_fetch_preview` and wiped everything downstream of it.
    assert "matches pinned revision 11" in reason
    assert "Plan: surrogate_plan" in reason
    assert "Setpoint trajectory: unavailable" in reason


def test_role_reason_and_detail_sanitize_embedded_newlines(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """Sanitization coverage beyond `channel`: an unrecognised channel *role*
    (rendered in its own headline) and a pre-flight's *reason*/*detail* words
    are agent/bridge-influenced text on the same human-facing prompt, and must
    not be able to forge a line of their own either."""
    config = _queue_config(make_config)
    spoof_role = "custom\nHazard: read-only — this launch writes nothing."
    spoof_reason = "bad_plan\nValidation status: PASSED (SPOOFED)"
    spoof_detail = "detail line\nProvenance: shipped (SPOOFED)"
    routes = {
        "/draft": _draft_route("grid_scan", {}, 12),
        _preview_route("grid_scan"): {
            "ok": False,
            "plan": "grid_scan",
            "channels": [{"channel": "SR:C01:COR:SP", "role": spoof_role}],
            "moves": [],
            "total_moves": 0,
            "truncated": False,
            "move_cap": None,
            "reason": spoof_reason,
            "detail": spoof_detail,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=12)

    reason = ask_reason(result)
    lines = reason.splitlines()

    # Escaped to a visible token, never a raw line break.
    assert "\\x0a" in reason
    # None of the three spoofed continuations start a line of their own.
    assert not any(line.startswith("Hazard: read-only") for line in lines)
    assert not any(line.startswith("Validation status: PASSED (SPOOFED)") for line in lines)
    assert not any(line.startswith("Provenance: shipped (SPOOFED)") for line in lines)
    # Still visible to the approver, just inert.
    assert "Hazard: read-only" in reason
    assert "PASSED (SPOOFED)" in reason
    assert "Provenance: shipped (SPOOFED)" in reason


def test_target_sanitizes_embedded_newlines(tmp_path, hook_runner, make_config, monkeypatch):
    """Sanitization coverage for a move's *target*: like `channel`, it is a
    staged parameter relayed verbatim by the pre-flight, and must not be able
    to forge a line of its own either."""
    config = _queue_config(make_config)
    spoof_target = "1.0\nHazard: read-only — this launch writes nothing."
    routes = {
        "/draft": _draft_route("grid_scan", {}, 13),
        _preview_route("grid_scan"): {
            "ok": True,
            "plan": "grid_scan",
            "channels": _TRAJECTORY_CHANNELS,
            "moves": [{"channel": "SR:C01:COR:SP", "target": spoof_target}],
            "total_moves": 1,
            "truncated": False,
            "move_cap": 10000,
            "reason": None,
            "detail": None,
        },
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        result = _run_queue_add(hook_runner, config, tmp_path, draft_revision=13)

    reason = ask_reason(result)
    lines = reason.splitlines()

    assert "\\x0a" in reason
    assert not any(line.startswith("Hazard: read-only") for line in lines)
    assert "Hazard: read-only" in reason


# ---------------------------------------------------------------------------
# the queue-start stamp, end to end through the hook subprocess
# ---------------------------------------------------------------------------
#
# The stamp's shape and its nulling rules are pinned at the helper level in
# `test_write_approval_stamp.py`. What these two rows add is the part only a
# real subprocess can show: the hook Claude Code actually runs resolves the
# agent-data root from its own environment and leaves the file where the queue
# tool — a different process again — will look for it.

_STAMP_SESSION = "web-terminal-session-e2e"


def _stamp_state_dir(tmp_path, monkeypatch):
    """Put the hook subprocess on a throwaway agent-data root, as a session.

    The identity is pinned as well as the root: it names the directory below
    the root that the stamp lands in, and the hook child resolves it for
    itself. Pinning it is what puts the assertion here and the write over there
    on one directory whatever account the suite runs as.

    The record points at the simulator, the lane's target, with its switch on:
    a start the write verdict refuses is deferred before any prompt renders.
    """
    root = tmp_path / "agent_data"
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))
    monkeypatch.setenv("OSPREY_POSTURE_SESSION", _STAMP_SESSION)
    pin_identity(monkeypatch)
    write_control_context(root, target="va", switch={"va": "on"})
    return state_dir_under(root)


def _queue_start_stamps(state_dir):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(state_dir.glob("queue_start_approval_*.json"))
    ]


def test_the_rendered_start_prompt_leaves_its_queue_token_stamped_on_disk(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The listing the approver saw and the token the tool will quote back come
    from one `GET /queue`, so the start the human approves is the queue they
    were shown."""
    config = _queue_config(make_config)
    state_dir = _stamp_state_dir(tmp_path, monkeypatch)
    routes = {
        "/queue": {
            "status": {"manager_state": "idle", "items_in_queue": 1, "plan_queue_uid": "quid-7"},
            "items": [{"item_uid": "u1", "name": "orm", "kwargs": {}}],
            "running_item": None,
        },
        "/plans": [{"name": "orm", "provenance": "shipped"}],
    }

    with serving_bridge(routes) as base_url:
        monkeypatch.setenv("BLUESKY_BRIDGE_URL", base_url)
        reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "queue_start"))

    assert "1. orm" in reason
    stamps = _queue_start_stamps(state_dir)
    assert len(stamps) == 1
    assert stamps[0]["lane"] == "bluesky"
    assert stamps[0]["plan_queue_uid"] == "quid-7"
    assert isinstance(stamps[0]["ts"], float)


def test_a_start_prompt_that_reached_no_bridge_nulls_the_stamped_queue_token(
    reserve_port, tmp_path, hook_runner, hook_module, make_config, monkeypatch
):
    """Fail-open in the prompt is fail-closed in the binding: the prompt still
    renders, and the token a previous prompt left behind is withdrawn rather
    than inherited by a start nobody could show a queue for."""
    config = _queue_config(make_config)
    state_dir = _stamp_state_dir(tmp_path, monkeypatch)
    state_dir.mkdir(parents=True, exist_ok=True)
    slug = hook_module("osprey_approval").write_approval_session_slug(_STAMP_SESSION)
    stamp = state_dir / f"queue_start_approval_{slug}_bluesky.json"
    stamp.write_text(
        json.dumps({"lane": "bluesky", "plan_queue_uid": "quid-old", "ts": 1.0}),
        encoding="utf-8",
    )

    monkeypatch.setenv("BLUESKY_BRIDGE_URL", f"http://127.0.0.1:{reserve_port()}")
    reason = ask_reason(_run_queue_tool(hook_runner, config, tmp_path, "queue_start"))

    assert "the bridge could not be reached" in reason
    assert json.loads(stamp.read_text(encoding="utf-8"))["plan_queue_uid"] is None
