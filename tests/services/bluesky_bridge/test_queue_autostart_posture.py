"""The bridge's startup posture for the plan queue: ``bluesky.queue_autostart``.

On, a bridge start arms the queue (autostart on) only when it brings up a
manager that has just started, idle and with an empty queue: a plan added to it
then runs without a separate Start. A manager that kept running keeps its own
flag, so a queue somebody stopped stays stopped, and one that drains goes on.
Off, the manager is explicitly disarmed: a manager that outlived the bridge
still holds the flag of the old configuration.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import pytest
from bluesky_queueserver_api.comm_base import RequestTimeoutError

from osprey.services.bluesky_bridge import app as app_module
from osprey.services.bluesky_bridge import queue
from osprey.services.bluesky_bridge.queue_backend import QueueBackend
from tests.services.bluesky_bridge._queue_fakes import FakeManager, status_doc


def _configure(monkeypatch: pytest.MonkeyPatch, config: Any) -> None:
    """Stand in for the bridge's config read (`get_config_value`), the same
    seam the route tests' `connector` fixture patches."""

    def fake_get_config_value(key: str, default: Any = None) -> Any:
        if isinstance(config, Exception):
            raise config
        return config.get(key, default)

    monkeypatch.setattr("osprey_connectors.config.get_config_value", fake_get_config_value)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"bluesky": {"queue_autostart": True}}, True),
        ({"bluesky": {"queue_autostart": False}}, False),
        ({"bluesky": {}}, False),
        ({}, False),
        # Only a literal true arms: a string or a number is not a posture.
        ({"bluesky": {"queue_autostart": "yes"}}, False),
        ({"bluesky": {"queue_autostart": 1}}, False),
        (RuntimeError("no config"), False),
    ],
)
def test_the_posture_is_read_off_config_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch, config: Any, expected: bool
) -> None:
    _configure(monkeypatch, config)
    assert app_module.queue_autostart_configured() is expected


class RestartedLane(FakeManager):
    """The manager a new bridge process finds: its status, and an environment
    that opens when the bridge asks for it. A status field set to ``None`` is
    absent from the document."""

    def __init__(self, **status: Any) -> None:
        doc = {key: value for key, value in status_doc(**status).items() if value is not None}
        super().__init__(status=doc)

    def _answer(self, method: str) -> Any:
        if method == "environment_open":
            self.responses["status"]["worker_environment_exists"] = True
        return super()._answer(method)


@pytest.fixture
def start_bridge(
    monkeypatch: pytest.MonkeyPatch, connector: Callable[[str], None]
) -> Callable[..., Any]:
    """Run the bridge's startup task over a manager, with autostart configured on."""

    async def _start(manager: FakeManager, **backend: Any) -> None:
        import osprey_connectors.config as config_module

        connector("epics")
        lane_config = config_module.get_config_value

        def get_config_value(key: str, default: Any = None) -> Any:
            if key == "bluesky":
                return {"queue_autostart": True}
            return lane_config(key, default)

        monkeypatch.setattr(config_module, "get_config_value", get_config_value)
        app_module.set_queue_backend(QueueBackend(manager, env_poll_interval=0, **backend))
        await app_module._open_environment_at_startup()

    return _start


async def test_a_new_manager_with_an_empty_queue_comes_up_armed(start_bridge) -> None:
    manager = RestartedLane(worker_environment_exists=False)

    await start_bridge(manager)

    assert manager.kwargs_for("queue_autostart") == [{"enable": True}]


@pytest.mark.parametrize(
    ("status", "said"),
    [
        # The manager outlived the bridge: it knows about each Stop, Abort and
        # failure, and its own flag stands.
        pytest.param({}, "autostart flag stays False", id="stopped-while-empty"),
        # An aborted or failed plan is back at the front of the queue, or plans
        # wait behind a Stop: the manager reports all three the same way.
        pytest.param({"items_in_queue": 1}, "items in queue: 1", id="stopped-with-a-plan-queued"),
        # Armed and draining: a disarm here would end the drain.
        pytest.param(
            {
                "manager_state": "executing_queue",
                "items_in_queue": 1,
                "queue_autostart_enabled": True,
            },
            "autostart flag stays True",
            id="draining",
        ),
        pytest.param(
            {"manager_state": "executing_queue", "queue_stop_pending": True},
            "manager state: executing_queue",
            id="stop-pending-behind-the-running-plan",
        ),
        # The manager started again too and lost its flag; Redis kept the queue.
        pytest.param(
            {"worker_environment_exists": False, "items_in_queue": 2},
            "items in queue: 2",
            id="new-manager-with-plans-queued",
        ),
        pytest.param(
            {"worker_environment_exists": False, "manager_state": "executing_task"},
            "manager state: executing_task",
            id="new-manager-busy",
        ),
        # A status that does not say is never read as "empty" or as "new".
        pytest.param(
            {"worker_environment_exists": False, "items_in_queue": None},
            "items in queue: None",
            id="queue-size-not-reported",
        ),
        pytest.param(
            {"worker_environment_exists": None},
            "environment opened by this start: False",
            id="environment-not-reported",
        ),
    ],
)
async def test_a_bridge_restart_never_arms_any_other_queue(
    start_bridge, caplog: pytest.LogCaptureFixture, status: dict[str, Any], said: str
) -> None:
    """Whatever the queue holds is run by a person's Start, never by a restart.
    No call at all, so an armed drain that outlived the bridge is not ended."""
    caplog.set_level(logging.INFO, logger=app_module.logger.name)
    manager = RestartedLane(**status)

    await start_bridge(manager)

    assert manager.kwargs_for("queue_autostart") == []
    assert said in caplog.text


async def test_an_environment_state_that_could_not_be_read_does_not_arm(start_bridge) -> None:
    # The manager answers only after the first read: whether it had just
    # started is not known, so its queue is left alone.
    manager = FakeManager(status=[RequestTimeoutError("no answer", {}), status_doc()])

    await start_bridge(manager)

    assert manager.kwargs_for("queue_autostart") == []


async def test_a_facility_run_manager_is_never_armed_by_a_bridge_start(start_bridge) -> None:
    # The facility opens the environment while this bridge starts. The bridge
    # did not open it, so the facility's own flag stands.
    manager = FakeManager(status=[status_doc(worker_environment_exists=False), status_doc()])

    await start_bridge(manager, external_worker=True)

    assert manager.kwargs_for("queue_autostart") == []


async def test_a_plan_added_while_the_bridge_arms_is_not_started(start_bridge) -> None:
    """An add to a stopped queue needs no token, because the plan waits for a
    Start. One in progress is over before the bridge reads the queue, so the
    arming either sees the plan or comes first."""
    manager = RestartedLane(worker_environment_exists=False)

    await queue._arming_lock.acquire()
    startup = asyncio.create_task(start_bridge(manager))
    try:
        await asyncio.wait({startup}, timeout=0.05)
        manager.responses["status"]["items_in_queue"] = 1
    finally:
        queue._arming_lock.release()
    await asyncio.wait_for(startup, timeout=5)

    assert manager.kwargs_for("queue_autostart") == []


async def test_an_on_posture_does_not_arm_over_a_closed_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Autostart drains only with an open environment; an armed flag over a
    # closed one would read as "ready" while nothing could run.
    _configure(monkeypatch, {"bluesky": {"queue_autostart": True}})
    manager = FakeManager()
    app_module.set_queue_backend(QueueBackend(manager))

    await app_module._apply_queue_autostart_posture(environment_open=False, opened_here=False)

    assert manager.calls == []


async def test_an_off_posture_disarms_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    # A manager that outlived the bridge keeps its flag, so "off" is a write,
    # not an absence of one.
    _configure(monkeypatch, {"bluesky": {}})
    manager = FakeManager()
    app_module.set_queue_backend(QueueBackend(manager))

    await app_module._apply_queue_autostart_posture(environment_open=True, opened_here=False)

    assert manager.kwargs_for("queue_autostart") == [{"enable": False}]
