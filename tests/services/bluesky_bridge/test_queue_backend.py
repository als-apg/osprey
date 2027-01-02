"""Contract tests for the bridge's queueserver adapter (`queue_backend.py`).

Everything here runs against a scripted stand-in for
``bluesky_queueserver_api``'s ``REManagerAPI`` — no manager, no Redis, no
container. That is the point: this is OSPREY's half of a two-party contract, so
these tests pin the translation (which manager call each method makes, and which
typed error each manager failure becomes) and the two pieces of policy the
adapter owns on top of it — environment lifecycle and capability derivation.
The other half, that a real manager behaves the way this stand-in does, is the
container-bound e2e's job.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from bluesky_queueserver_api import BPlan
from bluesky_queueserver_api.comm_base import RequestFailedError, RequestTimeoutError

from osprey.services.bluesky_bridge import queue_backend as qb
from osprey.services.bluesky_bridge.queue_backend import (
    Capability,
    EnvironmentUnavailableError,
    ExecutionUnavailableError,
    QueueBackend,
    QueueRequestRejectedError,
    QueueUnavailableError,
)
from osprey_connectors.posture_store import RESERVED_OWNER_KWARG
from tests._control_system import IN_PROCESS
from tests.services.bluesky_bridge._queue_fakes import FakeManager, status_doc


@pytest.fixture
def fast_backend():
    """Build a backend whose environment-open window is short enough to test."""

    def _build(manager: Any, **kwargs: Any) -> QueueBackend:
        kwargs.setdefault("env_open_attempts", 2)
        kwargs.setdefault("env_open_polls", 3)
        kwargs.setdefault("env_poll_interval", 0)
        return QueueBackend(manager, **kwargs)

    return _build


# --------------------------------------------------------------- error mapping


async def test_manager_timeout_becomes_queue_unavailable() -> None:
    manager = FakeManager(status=RequestTimeoutError("no answer", {}))
    with pytest.raises(QueueUnavailableError) as excinfo:
        await QueueBackend(manager).status()
    assert excinfo.value.reason == qb.REASON_MANAGER_UNREACHABLE


async def test_manager_refusal_becomes_request_rejected() -> None:
    manager = FakeManager(item_remove=RequestFailedError({}, {"msg": "unknown uid"}))
    with pytest.raises(QueueRequestRejectedError) as excinfo:
        await QueueBackend(manager).remove("nope")
    assert "unknown uid" in str(excinfo.value)
    assert excinfo.value.reason == "queue_request_rejected"


async def test_every_call_fails_closed_without_a_manager() -> None:
    backend = QueueBackend(None)
    for call in (backend.status(), backend.items(), backend.history(), backend.start()):
        with pytest.raises(QueueUnavailableError) as excinfo:
            await call
        assert excinfo.value.reason == qb.REASON_MANAGER_NOT_CONFIGURED
        assert str(excinfo.value) == qb.MANAGER_NOT_CONFIGURED_DETAIL


async def test_close_is_safe_without_a_manager() -> None:
    await QueueBackend(None).close()

    manager = FakeManager()
    await QueueBackend(manager).close()
    assert manager.closed


# ----------------------------------------------------------------- queue reads


async def test_status_passes_reload_through() -> None:
    manager = FakeManager(status=status_doc())
    backend = QueueBackend(manager)

    await backend.status()
    await backend.status(reload=True)

    assert manager.kwargs_for("status") == [{"reload": False}, {"reload": True}]


async def test_items_and_history_read_the_manager() -> None:
    queue = {"success": True, "items": [{"item_uid": "a"}], "running_item": {}}
    history = {"success": True, "items": [{"item_uid": "old"}]}
    backend = QueueBackend(FakeManager(queue_get=queue, history_get=history))

    assert (await backend.items())["items"] == [{"item_uid": "a"}]
    assert (await backend.history())["items"] == [{"item_uid": "old"}]


# -------------------------------------------------------------- queue mutation


async def test_add_item_threads_the_run_id_through_item_metadata() -> None:
    manager = FakeManager()
    await QueueBackend(manager).add_item({"item_type": "plan", "name": "count"}, run_id="run-7")

    (kwargs,) = manager.kwargs_for("item_add")
    assert kwargs["item"]["meta"] == {
        qb.RUN_ID_META_KEY: "run-7",
        qb.PLAN_META_KEY: {"name": "count", "kwargs": {}},
    }


async def test_add_item_stamps_the_plan_kwargs_as_enqueued() -> None:
    manager = FakeManager()
    item = {"item_type": "plan", "name": "grid_scan", "kwargs": {"num": 5, "readbacks": ["det"]}}
    await QueueBackend(manager).add_item(item, run_id="run-7")

    (kwargs,) = manager.kwargs_for("item_add")
    assert kwargs["item"]["meta"][qb.PLAN_META_KEY] == {
        "name": "grid_scan",
        "kwargs": {"num": 5, "readbacks": ["det"]},
    }


async def test_add_item_preserves_existing_metadata() -> None:
    manager = FakeManager()
    item = {"item_type": "plan", "name": "count", "meta": {"operator": "ada"}}
    await QueueBackend(manager).add_item(item, run_id="run-7")

    (kwargs,) = manager.kwargs_for("item_add")
    assert kwargs["item"]["meta"] == {
        "operator": "ada",
        qb.RUN_ID_META_KEY: "run-7",
        qb.PLAN_META_KEY: {"name": "count", "kwargs": {}},
    }
    # The caller's own dict is never mutated.
    assert item["meta"] == {"operator": "ada"}


async def test_add_item_accepts_a_bplan() -> None:
    manager = FakeManager()
    await QueueBackend(manager).add_item(BPlan("count", ["det"], num=3), run_id="run-9")

    (kwargs,) = manager.kwargs_for("item_add")
    assert kwargs["item"]["name"] == "count"
    assert kwargs["item"]["kwargs"] == {"num": 3}
    assert kwargs["item"]["meta"] == {
        qb.RUN_ID_META_KEY: "run-9",
        qb.PLAN_META_KEY: {"name": "count", "kwargs": {"num": 3}},
    }


async def test_add_item_without_a_run_id_adds_no_metadata() -> None:
    manager = FakeManager()
    await QueueBackend(manager).add_item({"item_type": "plan", "name": "count"})

    (kwargs,) = manager.kwargs_for("item_add")
    assert "meta" not in kwargs["item"]


async def test_add_item_stamps_the_call_ids_into_meta() -> None:
    manager = FakeManager()
    await QueueBackend(manager).add_item(
        {"item_type": "plan", "name": "count"},
        run_id="run-7",
        session_id="conv-7",
        tool_use_id="toolu_7",
    )

    (kwargs,) = manager.kwargs_for("item_add")
    meta = kwargs["item"]["meta"]
    assert meta[qb.SESSION_META_KEY] == "conv-7"
    assert meta[qb.TOOL_USE_META_KEY] == "toolu_7"
    assert qb.SESSION_META_KEY == "osprey_session_id"
    assert qb.TOOL_USE_META_KEY == "osprey_tool_use_id"


async def test_the_call_ids_never_reach_plan_kwargs() -> None:
    manager = FakeManager()
    await QueueBackend(manager).add_item(
        {"item_type": "plan", "name": "count", "kwargs": {"num": 2}},
        run_id="run-7",
        owner="bob",
        session_id="conv-7",
        tool_use_id="toolu_7",
    )

    (kwargs,) = manager.kwargs_for("item_add")
    plan_kwargs = kwargs["item"]["kwargs"]
    assert "conv-7" not in plan_kwargs.values()
    assert "toolu_7" not in plan_kwargs.values()
    assert kwargs["item"]["meta"][qb.PLAN_META_KEY] == {"name": "count", "kwargs": {"num": 2}}


async def test_an_external_worker_item_carries_them_in_meta(connector, fast_backend) -> None:
    connector("epics")
    manager = FakeManager()
    backend = fast_backend(manager, external_worker=True)
    await backend.add_item(
        {"item_type": "plan", "name": "count", "kwargs": {"num": 2}},
        session_id="conv-7",
        tool_use_id="toolu_7",
    )

    (kwargs,) = manager.kwargs_for("item_add")
    assert kwargs["item"]["kwargs"] == {"num": 2}
    assert kwargs["item"]["meta"] == {
        qb.SESSION_META_KEY: "conv-7",
        qb.TOOL_USE_META_KEY: "toolu_7",
    }


async def test_add_item_forwards_only_the_placement_it_was_given() -> None:
    manager = FakeManager()
    await QueueBackend(manager).add_item({"name": "count"}, pos="front")

    (kwargs,) = manager.kwargs_for("item_add")
    assert kwargs["pos"] == "front"
    assert "before_uid" not in kwargs and "after_uid" not in kwargs


async def test_add_item_rejects_a_non_item() -> None:
    with pytest.raises(QueueRequestRejectedError):
        await QueueBackend(FakeManager()).add_item("count")


async def test_reorder_moves_the_item() -> None:
    manager = FakeManager()
    await QueueBackend(manager).reorder("uid-1", before_uid="uid-2")

    assert manager.kwargs_for("item_move") == [{"uid": "uid-1", "before_uid": "uid-2"}]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"pos_dest": "front", "before_uid": "uid-2"},
        {"pos_dest": "front", "after_uid": "uid-2"},
    ],
)
async def test_reorder_needs_exactly_one_destination(kwargs: dict[str, Any]) -> None:
    manager = FakeManager()
    with pytest.raises(QueueRequestRejectedError):
        await QueueBackend(manager).reorder("uid-1", **kwargs)
    assert manager.calls == []


async def test_start_and_stop_hit_the_matching_manager_calls() -> None:
    manager = FakeManager()
    backend = QueueBackend(manager)

    await backend.start()
    await backend.stop()
    await backend.stop(cancel=True)

    assert manager.method_names() == ["queue_start", "queue_stop", "queue_stop_cancel"]


# -------------------------------------------------------------- emergency abort
#
# The one composed operation in the adapter. Upstream will not abort a plan that
# is still running -- `re_abort` acts only on a PAUSED Run Engine -- so these
# pin the composition itself: which manager calls are made, in what order, on
# fresh status reads, and that every outcome that did NOT stop the machine says
# so instead of returning a success shape.


@pytest.fixture
def fast_abort_backend():
    """A backend whose abort pause window is short enough to test."""

    def _build(manager: Any, **kwargs: Any) -> QueueBackend:
        kwargs.setdefault("abort_pause_polls", 3)
        kwargs.setdefault("abort_poll_interval", 0)
        return QueueBackend(manager, **kwargs)

    return _build


async def test_abort_pauses_immediately_then_aborts(fast_abort_backend) -> None:
    """The whole composition on the ordinary path: a running plan is paused
    with the IMMEDIATE option (deferred would run it on to the next checkpoint,
    or past the last one to completion) and only then aborted."""
    manager = FakeManager(
        status=[
            status_doc(manager_state="executing_queue"),
            status_doc(manager_state="paused"),
            status_doc(manager_state="idle"),
        ],
        re_abort={"success": True, "msg": "plan aborted"},
    )

    result = await fast_abort_backend(manager).abort()

    # `queue_get` names the plan being stopped, and sits AFTER the pause: by
    # then the hardware is held, so the read delays the unwind and not the stop.
    # The disarm comes before `re_abort`: once that is sent the manager may go
    # idle with the plan back in its queue, and an armed one would start it.
    assert manager.method_names() == [
        "status",
        "re_pause",
        "status",
        "queue_get",
        "queue_autostart",
        "re_abort",
        "status",
    ]
    assert manager.kwargs_for("queue_autostart") == [{"enable": False}]
    assert manager.kwargs_for("re_pause") == [{"option": "immediate"}]
    assert result["aborted"] is True
    assert result["paused_first"] is True
    assert result["abort_pending"] is False
    assert result["manager_state"] == "idle"
    assert result["msg"] == "plan aborted"


async def test_abort_reads_status_fresh_at_every_step(fast_abort_backend) -> None:
    """`reload=True` everywhere, because every decision here turns on the live
    manager state: the client caches status for ~0.5s, and a half-second-stale
    read is what makes a halt lie about what it did."""
    manager = FakeManager(
        status=[status_doc(manager_state="paused"), status_doc(manager_state="idle")]
    )

    await fast_abort_backend(manager).abort()

    assert manager.kwargs_for("status") == [{"reload": True}, {"reload": True}]


async def test_abort_skips_the_pause_when_the_engine_is_already_paused(
    fast_abort_backend,
) -> None:
    """A human may have paused from qserver's own console. Re-pausing there is
    at best noise and at worst a refusal on the halt path."""
    manager = FakeManager(
        status=[status_doc(manager_state="paused"), status_doc(manager_state="idle")]
    )

    result = await fast_abort_backend(manager).abort()

    assert manager.method_names() == [
        "status",
        "queue_get",
        "queue_autostart",
        "re_abort",
        "status",
    ]
    assert result["paused_first"] is False


async def test_abort_retries_the_pause_across_the_starting_queue_window(
    fast_abort_backend,
) -> None:
    """A pause is refused while the plan has not begun yet (`starting_queue`),
    so a single attempt would time out on exactly the window an operator is
    most likely to hit -- the seconds right after a start."""
    manager = FakeManager(
        status=[
            status_doc(manager_state="starting_queue"),
            status_doc(manager_state="executing_queue"),
            status_doc(manager_state="paused"),
            status_doc(manager_state="idle"),
        ],
        re_pause=[RequestFailedError("no plan is running", {}), {"success": True, "msg": ""}],
    )

    result = await fast_abort_backend(manager).abort()

    assert manager.method_names() == [
        "status",
        "re_pause",  # refused: the plan has not started
        "status",
        "re_pause",  # retried once it is executing
        "status",
        "queue_get",  # names the paused plan, once the pause has landed
        "queue_autostart",
        "re_abort",
        "status",
    ]
    assert result["aborted"] is True


async def test_abort_returns_the_plan_it_stopped(fast_abort_backend) -> None:
    """``stopped_item`` is what lets a caller say WHICH plan was halted. It is
    the manager's own object, arguments and all, so it is the caller's to shape
    before it reaches anybody."""
    running = {"item_uid": "u1", "name": "count_scan", "kwargs": {"detectors": ["det1"]}}
    manager = FakeManager(
        status=[status_doc(manager_state="paused"), status_doc(manager_state="idle")],
        queue_get={"success": True, "items": [], "running_item": running},
    )

    result = await fast_abort_backend(manager).abort()

    assert result["stopped_item"] == running


@pytest.mark.parametrize(
    ("failing", "sent"),
    [
        pytest.param(
            {"queue_autostart": RequestFailedError("manager said no", {})},
            ["queue_get", "queue_autostart", "re_abort"],
            id="disarm-refused",
        ),
        pytest.param(
            {"queue_autostart": RequestTimeoutError("no answer", {})},
            ["queue_get", "queue_autostart", "re_abort"],
            id="disarm-not-answered",
        ),
        pytest.param(
            {"queue_get": RequestFailedError("manager said no", {})},
            ["queue_get", "queue_autostart", "re_abort"],
            id="read-refused",
        ),
        # A manager that just let one call time out is not given a second one
        # to sit on ahead of the discard.
        pytest.param(
            {"queue_get": RequestTimeoutError("no answer", {})},
            ["queue_get", "re_abort"],
            id="read-not-answered",
        ),
    ],
)
async def test_a_failed_disarm_never_holds_up_the_abort(
    fast_abort_backend, failing: dict[str, Any], sent: list[str]
) -> None:
    manager = FakeManager(
        status=[status_doc(manager_state="paused"), status_doc(manager_state="idle")], **failing
    )

    result = await fast_abort_backend(manager).abort()

    assert result["aborted"] is True
    assert manager.method_names() == ["status", *sent, "status"]


@pytest.mark.parametrize(
    "queue_get",
    [
        {"success": True, "items": [], "running_item": {}},
        RequestFailedError("manager said no", {}),
    ],
    ids=["nothing-running-in-the-answer", "refused"],
)
async def test_an_unnamed_plan_never_holds_up_the_abort(fast_abort_backend, queue_get: Any) -> None:
    """Whatever the read answers, the discard follows it: the read exists to
    name the plan, and a stop that depended on naming it would be a stop with
    one more failure mode."""
    manager = FakeManager(
        status=[status_doc(manager_state="paused"), status_doc(manager_state="idle")],
        queue_get=queue_get,
    )

    result = await fast_abort_backend(manager).abort()

    assert result["aborted"] is True
    assert result["stopped_item"] is None
    assert "re_abort" in manager.method_names()


async def test_abort_refuses_when_nothing_is_running(fast_abort_backend) -> None:
    """An honest 'there is nothing to stop', not a failure -- and nothing is
    sent to the manager, so an idle queue cannot be disturbed by a stray abort."""
    manager = FakeManager(status=status_doc(manager_state="idle"))

    with pytest.raises(qb.NothingRunningError) as excinfo:
        await fast_abort_backend(manager).abort()

    assert excinfo.value.reason == "nothing_running"
    assert manager.method_names() == ["status"]


async def test_abort_reports_a_plan_that_ended_while_it_was_being_prepared(
    fast_abort_backend,
) -> None:
    """The race: the plan finishes between the first status read and the pause.
    Nothing was aborted, and the answer must say that rather than claim a halt."""
    manager = FakeManager(
        status=[status_doc(manager_state="executing_queue"), status_doc(manager_state="idle")]
    )

    with pytest.raises(qb.NothingRunningError):
        await fast_abort_backend(manager).abort()

    assert "re_abort" not in manager.method_names()


async def test_abort_that_never_reaches_paused_says_nothing_was_aborted(
    fast_abort_backend,
) -> None:
    """The dangerous outcome. The plan may still be running, so this must NOT
    come back as a success shape and must not reach `re_abort` (which would be
    refused anyway, with a message about the wrong thing)."""
    manager = FakeManager(status=status_doc(manager_state="executing_queue"))

    with pytest.raises(qb.AbortPauseTimeoutError) as excinfo:
        await fast_abort_backend(manager).abort()

    assert excinfo.value.reason == "abort_pause_timeout"
    assert "NOTHING WAS ABORTED" in str(excinfo.value)
    assert "re_abort" not in manager.method_names()
    # One pause per poll plus the opening one: the retry loop is bounded.
    assert manager.method_names().count("re_pause") == 4


async def test_abort_propagates_an_unreachable_manager(fast_abort_backend) -> None:
    manager = FakeManager(status=RequestTimeoutError("no answer", {}))

    with pytest.raises(QueueUnavailableError):
        await fast_abort_backend(manager).abort()


async def test_abort_relays_a_manager_refusal_of_the_abort_itself(fast_abort_backend) -> None:
    manager = FakeManager(
        status=status_doc(manager_state="paused"),
        re_abort=RequestFailedError("cannot abort", {}),
    )

    with pytest.raises(QueueRequestRejectedError):
        await fast_abort_backend(manager).abort()


async def test_abort_survives_a_failed_follow_up_status_read(fast_abort_backend) -> None:
    """The abort is already accepted at that point. Turning a REPORTING failure
    into a raise would tell the operator the machine did not stop when it did."""
    manager = FakeManager(
        status=[status_doc(manager_state="paused"), RequestTimeoutError("gone", {})]
    )

    result = await fast_abort_backend(manager).abort()

    assert result["aborted"] is True
    assert result["manager_state"] is None
    # Unknown state reads as not yet ended, never as settled.
    assert result["abort_pending"] is True


async def test_abort_waits_for_an_unwinding_manager_to_settle(fast_abort_backend) -> None:
    """A manager still active on the first read after ``re_abort`` is
    unwinding the run; the answer waits for it to settle rather than
    reporting an ordinary unwind as an abort that has not taken effect."""
    manager = FakeManager(
        status=[
            status_doc(manager_state="paused"),
            status_doc(manager_state="executing_queue"),
            status_doc(manager_state="idle"),
        ]
    )

    result = await fast_abort_backend(manager).abort()

    assert result["aborted"] is True
    assert result["abort_pending"] is False
    assert result["manager_state"] == "idle"
    assert manager.method_names()[-3:] == ["re_abort", "status", "status"]


async def test_abort_says_so_when_the_manager_stays_active_after_the_abort(
    fast_abort_backend,
) -> None:
    """The plan ran on after ``re_abort``: the manager never leaves
    ``executing_queue``. The answer must not read as a settled abort — it
    carries ``abort_pending`` and the live state, after a bounded wait."""
    manager = FakeManager(
        status=[status_doc(manager_state="paused"), status_doc(manager_state="executing_queue")]
    )

    result = await fast_abort_backend(manager).abort()

    assert result["aborted"] is True
    assert result["abort_pending"] is True
    assert result["manager_state"] == "executing_queue"
    # One opening read, then exactly `abort_pause_polls` (3) reads after the abort.
    calls = manager.method_names()
    assert calls[calls.index("re_abort") + 1 :] == ["status"] * 3


@pytest.mark.parametrize("method", ["abort", "devices_allowed"])
async def test_a_call_without_a_manager_fails_closed(method: str) -> None:
    with pytest.raises(QueueUnavailableError) as excinfo:
        await getattr(QueueBackend(None), method)()
    assert excinfo.value.reason == qb.REASON_MANAGER_NOT_CONFIGURED


# ------------------------------------------------------------ worker namespace


async def test_upload_script_refreshes_the_plan_lists_by_default() -> None:
    manager = FakeManager(script_upload={"success": True, "task_uid": "task-1"})
    result = await QueueBackend(manager).upload_script("def my_plan(): ...")

    assert result["task_uid"] == "task-1"
    assert manager.kwargs_for("script_upload") == [
        {"script": "def my_plan(): ...", "update_lists": True}
    ]


async def test_task_result_and_plans_allowed_read_the_manager() -> None:
    manager = FakeManager(
        task_result={"success": True, "status": "completed"},
        plans_allowed={"success": True, "plans_allowed": {"grid_scan": {}}},
    )
    backend = QueueBackend(manager)

    assert (await backend.task_result("task-1"))["status"] == "completed"
    assert "grid_scan" in (await backend.plans_allowed())["plans_allowed"]
    assert manager.kwargs_for("task_result") == [{"task_uid": "task-1"}]


async def test_devices_allowed_reads_the_manager() -> None:
    manager = FakeManager(
        devices_allowed={"success": True, "devices_allowed": {"COR1": {"is_movable": True}}}
    )

    reply = await QueueBackend(manager).devices_allowed()

    assert reply["devices_allowed"]["COR1"] == {"is_movable": True}
    assert manager.method_names() == ["devices_allowed"]


# ------------------------------------------------------------------ capability


@pytest.mark.parametrize(
    ("configured", "can_execute", "reason"),
    [
        pytest.param(
            "virtual_accelerator",
            True,
            qb.REASON_EXECUTABLE,
            id="executable-on-a-virtual-accelerator",
        ),
        pytest.param(
            "doocs", False, qb.REASON_UNSUPPORTED_CONNECTOR, id="rejects-an-unsupported-connector"
        ),
        pytest.param(
            FileNotFoundError("no config mounted"),
            False,
            qb.REASON_CONFIG_UNREADABLE,
            id="fails-closed-when-the-config-is-unreadable",
        ),
    ],
)
async def test_capability_follows_the_connector(
    connector, configured: object, can_execute: bool, reason: str
) -> None:
    connector(configured)
    capability = await QueueBackend(FakeManager(status=status_doc())).capability()

    assert capability.can_execute is can_execute
    assert capability.reason == reason


async def test_capability_on_mock_names_the_flip_command(connector) -> None:
    connector(IN_PROCESS)
    capability = await QueueBackend(FakeManager(status=status_doc())).capability()

    assert capability.can_execute is False
    assert capability.reason == qb.REASON_BROWSE_ONLY_CONNECTOR
    assert qb.FLIP_COMMAND in capability.detail


async def test_capability_never_probes_the_manager_on_mock(connector) -> None:
    connector(IN_PROCESS)
    manager = FakeManager(status=status_doc())
    await QueueBackend(manager).capability()

    # A browse-only deployment is not expected to have a queue server at all, so
    # the connector answer must win before anything reaches for one.
    assert manager.calls == []


async def test_capability_fails_closed_without_a_configured_manager(connector) -> None:
    connector("virtual_accelerator")
    capability = await QueueBackend(None).capability()

    assert capability.can_execute is False
    assert capability.reason == qb.REASON_MANAGER_NOT_CONFIGURED
    assert capability.detail == qb.MANAGER_NOT_CONFIGURED_DETAIL


async def test_capability_fails_closed_when_the_manager_is_silent(connector) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=RequestTimeoutError("no answer", {}))
    capability = await QueueBackend(manager).capability()

    assert capability.can_execute is False
    assert capability.reason == qb.REASON_MANAGER_UNREACHABLE


def test_capability_serializes_to_the_wire_shape() -> None:
    payload = Capability(
        can_execute=False,
        reason="browse_only_connector",
        detail="why",
        lane="bluesky",
        lane_target="live",
    ).to_dict()
    assert payload == {
        "can_execute": False,
        "reason": "browse_only_connector",
        "detail": "why",
        "lane": "bluesky",
        "lane_target": "live",
        "lane_degraded": None,
        "retryable": False,
        "worker_open": None,
        "worker_error": None,
    }


# ------------------------------------------------------------- refusal reasons


def _declared_refusal_reasons() -> set[str]:
    """Every refusal reason the module states: its `REASON_*` constants and the
    `reason` of every `QueueBackendError` subclass, found by walking the module
    and the class tree."""
    constants = {
        value
        for name, value in vars(qb).items()
        if name.startswith("REASON_") and value != qb.REASON_EXECUTABLE
    }

    def walk(cls: type[qb.QueueBackendError]) -> set[type[qb.QueueBackendError]]:
        found = {cls}
        for sub in cls.__subclasses__():
            found |= walk(sub)
        return found

    class_reasons = {
        cls.reason
        for cls in walk(qb.QueueBackendError)
        if cls.reason != qb.ExecutionUnavailableError.reason
    }
    return constants | class_reasons


def test_every_refusal_reason_has_a_record() -> None:
    assert _declared_refusal_reasons() <= set(qb.REFUSAL_REASONS)
    assert qb.REASON_EXECUTABLE not in qb.REFUSAL_REASONS
    assert qb.ExecutionUnavailableError.reason not in qb.REFUSAL_REASONS


@pytest.mark.parametrize(
    ("can_execute", "reason"),
    [
        (False, "nope"),
        (False, qb.REASON_EXECUTABLE),
        (True, qb.REASON_MANAGER_UNREACHABLE),
        (True, "nope"),
    ],
)
def test_a_capability_with_an_undeclared_or_contradictory_reason_fails(
    can_execute: bool, reason: str
) -> None:
    with pytest.raises(ValueError):
        Capability(
            can_execute=can_execute,
            reason=reason,
            detail="why",
            lane="bluesky",
            lane_target="live",
        )


@pytest.mark.parametrize("reason", sorted(qb.REFUSAL_REASONS))
def test_a_refused_capability_is_retryable_exactly_as_its_record_says(reason: str) -> None:
    capability = Capability(
        can_execute=False, reason=reason, detail="why", lane="bluesky", lane_target="live"
    )
    assert capability.retryable is qb.REFUSAL_REASONS[reason].retryable
    assert capability.to_dict()["retryable"] is capability.retryable


def test_an_executable_capability_is_never_retryable() -> None:
    capability = Capability(
        can_execute=True,
        reason=qb.REASON_EXECUTABLE,
        detail="ok",
        lane="bluesky",
        lane_target="live",
    )
    assert capability.retryable is False


# -------------------------------------------------------- environment lifecycle


async def test_mock_deployments_never_open_the_environment(connector, fast_backend) -> None:
    connector(IN_PROCESS)
    manager = FakeManager(status=status_doc(worker_environment_exists=False))
    backend = fast_backend(manager)

    assert await backend.ensure_environment() is False
    assert "environment_open" not in manager.method_names()


async def test_ensure_environment_is_a_no_op_when_already_open(connector, fast_backend) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc())

    assert await fast_backend(manager).ensure_environment() is True
    assert "environment_open" not in manager.method_names()


async def test_ensure_environment_opens_and_waits_for_the_worker(connector, fast_backend) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(
        status=[
            status_doc(worker_environment_exists=False),  # capability probe
            status_doc(worker_environment_exists=False),  # pre-open check
            status_doc(worker_environment_exists=False),  # still coming up
            status_doc(worker_environment_exists=True),
        ]
    )

    assert await fast_backend(manager).ensure_environment() is True
    assert manager.method_names().count("environment_open") == 1


async def test_ensure_environment_does_not_reopen_while_one_is_being_created(
    connector, fast_backend
) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(
        status=[
            status_doc(worker_environment_exists=False),
            status_doc(manager_state="creating_environment", worker_environment_exists=False),
            status_doc(worker_environment_exists=True),
        ]
    )

    assert await fast_backend(manager).ensure_environment() is True
    assert "environment_open" not in manager.method_names()


async def test_ensure_environment_gives_up_after_its_bounded_retries(
    connector, fast_backend
) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(worker_environment_exists=False))
    backend = fast_backend(manager, env_open_attempts=2)

    with pytest.raises(EnvironmentUnavailableError):
        await backend.ensure_environment()
    assert manager.method_names().count("environment_open") == 2


async def test_capability_says_whether_the_worker_is_open(connector, fast_backend) -> None:
    connector("virtual_accelerator")

    opened = await fast_backend(FakeManager(status=status_doc())).capability()
    closed = await fast_backend(
        FakeManager(status=status_doc(worker_environment_exists=False))
    ).capability()

    assert (opened.can_execute, opened.worker_open, opened.worker_error) == (True, True, None)
    assert (closed.can_execute, closed.worker_open, closed.worker_error) == (True, False, None)


async def test_capability_keeps_a_failed_open_until_the_worker_is_open(
    connector, fast_backend
) -> None:
    """The deployment still executes plans, so the next Start tries again; the
    record says the last attempt failed rather than nothing."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(worker_environment_exists=False))
    backend = fast_backend(manager)
    with pytest.raises(EnvironmentUnavailableError) as excinfo:
        await backend.ensure_environment()

    failed = await backend.capability()

    assert failed.can_execute is True
    assert failed.worker_open is False
    assert failed.worker_error == str(excinfo.value)

    manager.responses["status"] = status_doc()
    assert await backend.ensure_environment() is True
    recovered = await backend.capability()
    assert (recovered.worker_open, recovered.worker_error) == (True, None)


async def test_a_refusal_says_nothing_about_the_worker(connector, fast_backend) -> None:
    """The bridge did not ask, so it has no answer to give."""
    connector(IN_PROCESS)

    record = (await fast_backend(FakeManager(status=status_doc())).capability()).to_dict()

    assert record["can_execute"] is False
    assert record["worker_open"] is None
    assert record["worker_error"] is None


async def test_ensure_environment_survives_a_refused_open(connector, fast_backend) -> None:
    """A concurrent opener wins the race: the refusal is not the answer, the poll is."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=[
            status_doc(worker_environment_exists=False),
            status_doc(worker_environment_exists=False),
            status_doc(worker_environment_exists=True),
        ],
        environment_open=RequestFailedError({}, {"msg": "Manager state is not idle"}),
    )

    assert await fast_backend(manager).ensure_environment() is True


async def test_ensure_environment_for_execute_refuses_a_browse_only_deployment(
    connector, fast_backend
) -> None:
    connector(IN_PROCESS)
    backend = fast_backend(FakeManager(status=status_doc()))

    with pytest.raises(ExecutionUnavailableError) as excinfo:
        await backend.ensure_environment_for_execute()

    # The refusal carries the capability record so the route layer can put the
    # same reason and remediation on the wire that the status surface publishes.
    assert excinfo.value.reason == qb.REASON_BROWSE_ONLY_CONNECTOR
    assert excinfo.value.capability.can_execute is False
    assert qb.FLIP_COMMAND in str(excinfo.value)


async def test_ensure_environment_for_execute_passes_when_the_worker_is_up(
    connector, fast_backend
) -> None:
    connector("virtual_accelerator")
    await fast_backend(FakeManager(status=status_doc())).ensure_environment_for_execute()


# --------------------------------------------------------------------- helpers


def test_is_environment_open_reads_the_status_document() -> None:
    assert qb.is_environment_open(status_doc()) is True
    assert qb.is_environment_open(status_doc(worker_environment_exists=False)) is False
    assert qb.is_environment_open({}) is False


@pytest.mark.parametrize(
    ("state", "active"),
    [
        ("idle", False),
        ("creating_environment", False),
        ("closing_environment", False),
        ("starting_queue", True),
        ("executing_queue", True),
        ("executing_task", True),
        ("paused", True),
    ],
)
def test_is_queue_active_covers_the_armed_states(state: str, active: bool) -> None:
    assert qb.is_queue_active(status_doc(manager_state=state)) is active


def test_run_id_of_tolerates_items_without_osprey_metadata() -> None:
    assert qb.run_id_of({"meta": {qb.RUN_ID_META_KEY: "run-3"}}) == "run-3"
    assert qb.run_id_of({"meta": {"other": 1}}) is None
    assert qb.run_id_of({"meta": None}) is None
    assert qb.run_id_of({}) is None


def test_owner_meta_key_is_the_stamp_queueserver_carries() -> None:
    """The metadata spelling crosses into the manager's history, so it is pinned."""
    assert qb.OWNER_META_KEY == "osprey_owner"


def test_split_owner_lifts_the_reserved_kwarg_off_the_item() -> None:
    item = {"name": "scan", "kwargs": {"detectors": ["d1"], RESERVED_OWNER_KWARG: "alice"}}

    stripped, owner = qb.split_owner(item)

    assert owner == "alice"
    assert stripped == {"name": "scan", "kwargs": {"detectors": ["d1"]}}


def test_split_owner_lifts_the_owner_from_the_metadata_stamp() -> None:
    item = {"name": "scan", "kwargs": {"detectors": ["d1"]}, "meta": {qb.OWNER_META_KEY: "bob"}}

    stripped, owner = qb.split_owner(item)

    assert owner == "bob"
    assert stripped == item


def test_split_owner_prefers_the_kwarg_over_the_metadata_stamp() -> None:
    """The kwarg is what the worker will bind, so it is the owner of record."""
    item = {
        "name": "scan",
        "kwargs": {RESERVED_OWNER_KWARG: "alice"},
        "meta": {qb.OWNER_META_KEY: "bob"},
    }

    stripped, owner = qb.split_owner(item)

    assert owner == "alice"
    assert stripped == {"name": "scan", "kwargs": {}, "meta": {qb.OWNER_META_KEY: "bob"}}


def test_split_owner_yields_no_owner_when_the_item_carries_neither() -> None:
    assert qb.split_owner({"name": "scan", "kwargs": {"detectors": ["d1"]}}) == (
        {"name": "scan", "kwargs": {"detectors": ["d1"]}},
        None,
    )
    assert qb.split_owner({"name": "scan"}) == ({"name": "scan"}, None)


@pytest.mark.parametrize("unusable", [None, "", 7, ["alice"]])
def test_split_owner_reads_an_unusable_owner_as_no_owner(unusable: Any) -> None:
    """Both reads are shape-tolerant: `kwargs` and `meta` are the enqueuer's own."""
    kwarg_item = {"kwargs": {RESERVED_OWNER_KWARG: unusable}}
    assert qb.split_owner(kwarg_item) == ({"kwargs": {}}, None)
    assert qb.split_owner({"meta": {qb.OWNER_META_KEY: unusable}})[1] is None


def test_split_owner_tolerates_items_whose_kwargs_are_not_a_mapping() -> None:
    assert qb.split_owner({"kwargs": None}) == ({"kwargs": None}, None)
    assert qb.split_owner({"meta": None}) == ({"meta": None}, None)


def test_split_owner_never_mutates_the_item_it_was_handed() -> None:
    """Callers read items they do not own — the queue's own dicts included."""
    item = {
        "name": "scan",
        "kwargs": {"detectors": ["d1"], RESERVED_OWNER_KWARG: "alice"},
        "meta": {qb.OWNER_META_KEY: "bob", qb.RUN_ID_META_KEY: "run-3"},
    }
    snapshot = json.loads(json.dumps(item))

    stripped, _ = qb.split_owner(item)

    assert item == snapshot
    assert stripped["kwargs"] is not item["kwargs"]


# --------------------------------------------------------------- construction


def test_from_env_yields_a_managerless_backend_when_no_address_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(qb.QSERVER_CONTROL_ADDRESS_ENV, raising=False)
    assert QueueBackend.from_env()._manager is None


def test_from_env_builds_a_client_when_an_address_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(qb.QSERVER_CONTROL_ADDRESS_ENV, "tcp://queueserver:60615")
    sentinel = FakeManager()
    monkeypatch.setattr("bluesky_queueserver_api.zmq.aio.REManagerAPI", lambda *a, **kw: sentinel)

    assert QueueBackend.from_env()._manager is sentinel


def test_module_stays_import_clean_of_the_bluesky_stack() -> None:
    """The bridge's import-hygiene boundary (`app.py`'s `_BRIDGE_ONLY_MODULES`).

    `app.py` imports this module, so a top-level `bluesky`/`ophyd`/`tiled`
    import here would breach that boundary from one step away. Must run in a
    fresh interpreter — see `test_app_import_clean.py` for why.
    """
    import subprocess
    import sys

    from osprey.services.bluesky_bridge.app import _BRIDGE_ONLY_MODULES

    code = (
        "import osprey.services.bluesky_bridge.queue_backend, sys; "
        f"leaked = sorted(set({sorted(_BRIDGE_ONLY_MODULES)!r}) & sys.modules.keys()); "
        "assert not leaked, leaked"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


# ------------------------------------------------- external worker (ownership)


async def test_external_backend_reports_but_never_opens_the_environment(
    connector, fast_backend
) -> None:
    """Environment ownership stays with whoever runs the external manager."""
    connector("epics")
    manager = FakeManager(status=status_doc(worker_environment_exists=False))
    backend = fast_backend(manager, external_worker=True)

    assert await backend.ensure_environment() is False
    assert "environment_open" not in manager.method_names()


async def test_external_backend_follows_an_environment_the_facility_opened(
    connector, fast_backend
) -> None:
    connector("epics")
    manager = FakeManager(status=status_doc(worker_environment_exists=True))

    assert await fast_backend(manager, external_worker=True).ensure_environment() is True
    assert "environment_open" not in manager.method_names()


async def test_external_execute_guard_names_the_facility_side(connector, fast_backend) -> None:
    """The armed path's refusal says WHO can open the environment, not just that it is closed."""
    connector("epics")
    manager = FakeManager(status=status_doc(worker_environment_exists=False))
    backend = fast_backend(manager, external_worker=True)

    with pytest.raises(EnvironmentUnavailableError, match="facility side"):
        await backend.ensure_environment_for_execute()


def test_from_env_reads_the_external_worker_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """The compose render's flag reaches the backend without a manager in the way."""
    monkeypatch.delenv(qb.QSERVER_CONTROL_ADDRESS_ENV, raising=False)
    monkeypatch.setenv(qb.EXTERNAL_WORKER_ENV, "1")
    backend = QueueBackend.from_env()
    assert backend._external_worker is True

    monkeypatch.setenv(qb.EXTERNAL_WORKER_ENV, "0")
    assert QueueBackend.from_env()._external_worker is False


async def test_external_plan_catalog_is_the_managers_own(connector, fast_backend) -> None:
    """The panel composes against plans_allowed, not this deployment's plan scan."""
    connector("epics")
    manager = FakeManager(
        plans_allowed={
            "success": True,
            "plans_allowed": {
                "scan_request_plan": {
                    "name": "scan_request_plan",
                    "description": "Run one validated ScanRequest.",
                    "parameters": [
                        {"name": "request", "description": "The ScanRequest document."},
                        {"name": "dry_run", "default": "False"},
                    ],
                },
                "run_action_plan": "not-a-mapping",
            },
        }
    )
    catalog = await fast_backend(manager, external_worker=True).external_plan_catalog()

    assert [entry["name"] for entry in catalog] == [
        "run_action_plan",
        "scan_request_plan",
    ]
    scan = catalog[1]
    assert scan["provenance"] == "facility"
    assert scan["description"] == "Run one validated ScanRequest."
    assert scan["schema"]["required"] == ["request"]
    assert scan["schema"]["properties"]["dry_run"]["default"] is False
    assert scan["schema"]["properties"]["dry_run"]["type"] == "boolean"
    # A non-mapping description still yields a name-only entry.
    assert catalog[0]["schema"]["properties"] == {}


async def test_external_catalog_decodes_the_managers_default_text(connector, fast_backend) -> None:
    """Each default the manager encodes as literal text is stated as its value."""
    from bluesky_queueserver.manager.profile_ops import _process_plan

    def plan(
        detector="abc",
        num=10,
        step=0.5,
        positions=[1.0, 2.5],  # noqa: B006
        md=None,
        flag=False,
        label="it's",
    ):
        yield (detector, num, step, positions, md, flag, label)

    connector("epics")
    described = _process_plan(plan, existing_devices={}, existing_plans={})
    manager = FakeManager(plans_allowed={"success": True, "plans_allowed": {"plan": described}})
    catalog = await fast_backend(manager, external_worker=True).external_plan_catalog()

    schema = catalog[0]["schema"]
    props = schema["properties"]
    assert (props["detector"]["default"], props["detector"]["type"]) == ("abc", "string")
    assert props["num"]["default"] == 10
    assert props["num"]["type"] == "number"
    assert (props["step"]["default"], props["step"]["type"]) == (0.5, "number")
    assert props["flag"]["default"] is False
    assert props["flag"]["type"] == "boolean"
    assert (props["label"]["default"], props["label"]["type"]) == ("it's", "string")
    for pname in ("positions", "md"):
        assert "default" not in props[pname]
        assert "type" not in props[pname]
    assert "required" not in schema


async def test_external_catalog_states_no_default_it_cannot_decode(connector, fast_backend) -> None:
    """A default that is not literal text leaves the parameter optional, value unstated."""
    connector("epics")
    manager = FakeManager(
        plans_allowed={
            "success": True,
            "plans_allowed": {
                "plan": {
                    "name": "plan",
                    "parameters": [
                        {"name": "computed", "default": "make_it()"},
                        {"name": "raw", "default": 5},
                    ],
                }
            },
        }
    )
    catalog = await fast_backend(manager, external_worker=True).external_plan_catalog()

    schema = catalog[0]["schema"]
    assert schema["properties"] == {
        "computed": {"title": "computed"},
        "raw": {"title": "raw"},
    }
    assert "required" not in schema


async def test_external_catalog_grafts_a_facility_published_parameter_schema(
    connector, fast_backend, tmp_path, monkeypatch
) -> None:
    """A document-shaped parameter gets its published schema, $defs hoisted."""
    connector("epics")
    artifact = {
        "title": "ScanRequest",
        "type": "object",
        "required": ["mode"],
        "properties": {"mode": {"$ref": "#/$defs/ScanMode"}},
        "$defs": {"ScanMode": {"type": "string", "enum": ["step", "noscan"]}},
    }
    schema_file = tmp_path / "scan_request.schema.json"
    schema_file.write_text(json.dumps(artifact))
    monkeypatch.setenv(
        qb.EXTERNAL_PARAM_SCHEMAS_ENV,
        json.dumps({"scan_request_plan.request": str(schema_file)}),
    )
    manager = FakeManager(
        plans_allowed={
            "success": True,
            "plans_allowed": {
                "scan_request_plan": {
                    "description": "Run one validated ScanRequest.",
                    "parameters": [{"name": "request", "description": "The queue's JSON shape."}],
                }
            },
        }
    )
    (entry,) = await fast_backend(manager, external_worker=True).external_plan_catalog()

    request = entry["schema"]["properties"]["request"]
    assert request["title"] == "ScanRequest"
    assert request["required"] == ["mode"]
    # The artifact carried no description, so the manager's survives.
    assert request["description"] == "The queue's JSON shape."
    # $defs hoisted to the top level so the root-anchored $ref still resolves.
    assert "$defs" not in request
    assert entry["schema"]["$defs"]["ScanMode"]["enum"] == ["step", "noscan"]


async def test_external_catalog_survives_an_unreadable_graft_file(
    connector, fast_backend, monkeypatch
) -> None:
    """A missing artifact degrades to the un-grafted schema, never a missing plan."""
    connector("epics")
    monkeypatch.setenv(
        qb.EXTERNAL_PARAM_SCHEMAS_ENV,
        json.dumps({"scan_request_plan.request": "/nonexistent/schema.json"}),
    )
    manager = FakeManager(
        plans_allowed={
            "success": True,
            "plans_allowed": {"scan_request_plan": {"parameters": [{"name": "request"}]}},
        }
    )
    (entry,) = await fast_backend(manager, external_worker=True).external_plan_catalog()
    assert entry["schema"]["properties"]["request"] == {"title": "request"}
