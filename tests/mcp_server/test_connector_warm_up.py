"""The controls server builds its control-system connector once, ahead of the first call.

Covers: one creation however many calls ask for it together, the warm-up the
server lifespan starts, a call that arrives during it, a warm-up that fails,
and shutdown while a creation is in flight.
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock

import pytest
import yaml

from osprey.mcp_server.control_system import server as server_mod
from osprey.mcp_server.control_system import server_context as context_mod
from osprey.mcp_server.control_system.server_context import (
    ControlSystemContext,
    initialize_server_context,
)

_FACTORY = "osprey_connectors.factory.ConnectorFactory.create_control_system_connector"

#: A deployment whose only connector is the in-process virtual accelerator.
_VA_IN_PROCESS = {
    "control_system": {
        "type": "virtual_accelerator",
        "connector": {"virtual_accelerator": {"serving": "in_process"}},
    }
}


@pytest.fixture
def context(tmp_path, monkeypatch) -> ControlSystemContext:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text(yaml.dump(_VA_IN_PROCESS))
    return initialize_server_context()


class _GatedFactory:
    """A connector factory that holds every creation until it is released."""

    def __init__(self, outcome: object) -> None:
        self.calls = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self._outcome = outcome

    async def __call__(self, *args: object, **kwargs: object) -> object:
        self.calls += 1
        self.entered.set()
        await self.release.wait()
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


# ---------------------------------------------------------------------------
# One creation
# ---------------------------------------------------------------------------


async def test_calls_that_arrive_together_share_one_creation(context, monkeypatch):
    connector = AsyncMock()
    factory = _GatedFactory(connector)
    monkeypatch.setattr(_FACTORY, factory)

    first = asyncio.ensure_future(context.control_system())
    second = asyncio.ensure_future(context.control_system())
    await factory.entered.wait()
    await asyncio.sleep(0)
    factory.release.set()
    one, two = await asyncio.gather(first, second)

    assert factory.calls == 1
    assert one.connector is connector
    assert two.connector is connector


async def test_a_cancelled_call_does_not_cancel_the_creation_others_wait_on(context, monkeypatch):
    connector = AsyncMock()
    factory = _GatedFactory(connector)
    monkeypatch.setattr(_FACTORY, factory)

    impatient = asyncio.ensure_future(context.control_system())
    patient = asyncio.ensure_future(context.control_system())
    await factory.entered.wait()
    impatient.cancel()
    with pytest.raises(asyncio.CancelledError):
        await impatient
    factory.release.set()

    assert (await patient).connector is connector
    assert factory.calls == 1


# ---------------------------------------------------------------------------
# The warm-up
# ---------------------------------------------------------------------------


async def test_a_call_during_the_warm_up_awaits_the_same_creation(context, monkeypatch):
    connector = AsyncMock()
    factory = _GatedFactory(connector)
    monkeypatch.setattr(_FACTORY, factory)

    warm_up = asyncio.ensure_future(context.warm_control_system())
    await factory.entered.wait()
    call = asyncio.ensure_future(context.control_system())
    await asyncio.sleep(0)
    factory.release.set()
    await warm_up

    assert (await call).connector is connector
    assert factory.calls == 1


async def test_a_warmed_connector_serves_the_first_call_without_a_second_creation(
    context, monkeypatch
):
    connector = AsyncMock()
    factory = AsyncMock(return_value=connector)
    monkeypatch.setattr(_FACTORY, factory)

    await context.warm_control_system()

    assert (await context.control_system()).connector is connector
    assert factory.await_count == 1


async def test_the_warm_up_says_what_it_is_doing_and_how_long_it_took(
    context, monkeypatch, caplog, capsys
):
    monkeypatch.setattr(_FACTORY, AsyncMock(return_value=AsyncMock()))

    with caplog.at_level(logging.INFO, logger=context_mod.logger.name):
        await context.warm_control_system()

    assert any("warming the control_system connector" in r.getMessage() for r in caplog.records)
    # The label, not the number: how long a creation takes is the host's business.
    timing = [line for line in capsys.readouterr().err.splitlines() if "connector_warm_up" in line]
    assert len(timing) == 1
    assert timing[0].startswith("[STARTUP-TIMING] ")


async def test_a_failed_warm_up_is_survived_and_the_first_call_fails_as_a_lazy_one_does(
    context, monkeypatch, caplog
):
    lazy = AsyncMock(side_effect=ConnectionError("the gateway refused the connection"))
    monkeypatch.setattr(_FACTORY, lazy)

    with pytest.raises(ConnectionError, match="gateway refused") as without_warm_up:
        await context.control_system()

    with caplog.at_level(logging.WARNING, logger=context_mod.logger.name):
        await context.warm_control_system()  # does not raise

    assert any("gateway refused" in r.getMessage() for r in caplog.records)
    with pytest.raises(ConnectionError, match="gateway refused") as after_warm_up:
        await context.control_system()
    assert type(after_warm_up.value) is type(without_warm_up.value)
    assert str(after_warm_up.value) == str(without_warm_up.value)
    # Nothing is kept from a failed creation: each of the three attempts ran its own.
    assert lazy.await_count == 3


async def test_a_call_after_a_failed_warm_up_builds_the_connector(context, monkeypatch):
    connector = AsyncMock()
    monkeypatch.setattr(_FACTORY, AsyncMock(side_effect=[ConnectionError("not yet"), connector]))

    await context.warm_control_system()

    assert (await context.control_system()).connector is connector


async def test_the_warm_up_of_a_switch_capable_deployment_starts_its_connector_host(
    context, monkeypatch
):
    """The first call would start the child; the warm-up starts it instead, once."""
    in_process = AsyncMock()
    monkeypatch.setattr(_FACTORY, in_process)
    manager = AsyncMock()
    manager.is_started = lambda: False
    context._switch_capable = True
    context._connector_hosts = manager
    monkeypatch.setattr(context_mod, "launch_target_from_record", lambda: "va")

    await context.warm_control_system()

    manager.ensure_started.assert_awaited_once_with("va")
    in_process.assert_not_awaited()


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


async def test_shutdown_during_a_creation_leaves_no_connector_behind(context, monkeypatch):
    connector = AsyncMock()
    factory = _GatedFactory(connector)
    monkeypatch.setattr(_FACTORY, factory)
    warm_up = asyncio.ensure_future(context.warm_control_system())
    await factory.entered.wait()

    await context.shutdown()
    factory.release.set()
    await asyncio.wait([warm_up])

    # The creation was stopped, so whatever waited on it was stopped with it.
    assert warm_up.cancelled()
    assert context._connectors["control_system"].instance is None
    assert not context._creating


# ---------------------------------------------------------------------------
# The lifespan
# ---------------------------------------------------------------------------


@pytest.fixture
def quiet_lifespan(monkeypatch):
    """The lifespan's other two tasks, switched off."""

    async def nothing() -> None:
        return None

    monkeypatch.setattr(server_mod, "start_background", nothing)
    monkeypatch.setattr(server_mod, "start_session_control", nothing)
    monkeypatch.setattr(server_mod, "_warm_up", None)


@pytest.mark.usefixtures("quiet_lifespan")
async def test_the_lifespan_warms_the_connector_without_waiting_for_it(context, monkeypatch):
    connector = AsyncMock()
    factory = _GatedFactory(connector)
    monkeypatch.setattr(_FACTORY, factory)

    async with server_mod._lifespan(server_mod.mcp):
        # Entered while the creation is still held: the server serves meanwhile.
        await factory.entered.wait()
        assert context._connectors["control_system"].instance is None
        factory.release.set()
        assert (await context.control_system()).connector is connector

    assert factory.calls == 1
    connector.disconnect.assert_awaited_once()


@pytest.mark.usefixtures("quiet_lifespan")
async def test_the_lifespan_exits_while_the_warm_up_is_still_running(context, monkeypatch):
    factory = _GatedFactory(AsyncMock())
    monkeypatch.setattr(_FACTORY, factory)

    async with server_mod._lifespan(server_mod.mcp):
        await factory.entered.wait()

    assert server_mod._warm_up is None
    assert context._connectors["control_system"].instance is None


@pytest.mark.usefixtures("quiet_lifespan")
async def test_a_warm_up_that_cannot_start_does_not_stop_the_server(monkeypatch):
    def explode() -> ControlSystemContext:
        raise RuntimeError("no context today")

    monkeypatch.setattr(context_mod, "get_server_context", explode)

    async with server_mod._lifespan(server_mod.mcp):
        pass
