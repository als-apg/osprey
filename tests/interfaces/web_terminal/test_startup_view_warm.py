"""The terminal reads the project's simulator view as it starts, before anything is served.

The view is held once per process and read on first use. The panel servers are
threads of the terminal's process, so a view left unread is read by the first
page a browser loads, while that page's requests wait on the interpreter. The
start-up reads it first: off the event loop, before the panel servers are
launched, and never at the cost of the start itself: a read that does not
return is left behind after a bounded wait.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from osprey.health import offload
from osprey.interfaces.web_terminal import app as web_terminal_app
from osprey_connectors import workspace
from osprey_connectors.factory import ConnectorFactory
from osprey_connectors.simulation import view as view_module
from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    ADDRESSES_SCHEMA,
    VARIABLES_FILE,
    VARIABLES_SCHEMA,
    VIEW_RELPATH,
    SimulatorView,
)
from tests.interfaces.web_terminal._started_app import terminal_client

_APP = "osprey.interfaces.web_terminal.app"


def test_the_view_is_read_before_the_panel_servers_are_launched(workspace_dir: Path) -> None:
    steps: list[str] = []
    threads: dict[str, threading.Thread] = {}

    def warm() -> None:
        steps.append("view")
        threads["view"] = threading.current_thread()

    async def sidecars(_app: object, _enabled: set[str]) -> None:
        steps.append("sidecars")
        threads["loop"] = threading.current_thread()

    with terminal_client(
        workspace_dir,
        patch(f"{_APP}._warm_simulator_view", warm),
        patch(
            f"{_APP}._launch_enabled_panel_servers", lambda _app, _enabled: steps.append("panels")
        ),
        patch(f"{_APP}._launch_enabled_sidecars", sidecars),
    ):
        # The lifespan has yielded: all three ran before anything was served.
        assert steps == ["view", "panels", "sidecars"]

    assert steps == ["view", "panels", "sidecars"]
    # Off the event loop, on a thread that cannot hold the interpreter at exit.
    assert threads["view"] is not threads["loop"]
    assert threads["view"].daemon


async def test_a_read_that_does_not_return_is_left_behind_after_the_wait(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    release = threading.Event()
    monkeypatch.setattr(web_terminal_app, "_warm_simulator_view", release.wait)
    abandoned_before = offload.abandoned_count()
    started = time.monotonic()

    try:
        with caplog.at_level(logging.WARNING, logger=web_terminal_app.logger.name):
            await web_terminal_app._warm_simulator_view_within(0.05)

        assert time.monotonic() - started < 2.0
        (record,) = caplog.records
        assert "starting without it" in record.getMessage()
        # The thread is the terminal's: the health panel's breaker does not count it.
        assert offload.abandoned_count() == abandoned_before
        assert offload.abandoned_alive_count() == 0
    finally:
        release.set()


def test_a_start_up_whose_read_hangs_still_serves(
    workspace_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    monkeypatch.setattr(web_terminal_app, "_warm_simulator_view", release.wait)
    monkeypatch.setattr(web_terminal_app, "_VIEW_WARM_TIMEOUT_S", 0.05)
    steps: list[str] = []

    async def sidecars(_app: object, _enabled: set[str]) -> None:
        steps.append("sidecars")

    try:
        with terminal_client(
            workspace_dir,
            patch(
                f"{_APP}._launch_enabled_panel_servers",
                lambda _app, _enabled: steps.append("panels"),
            ),
            patch(f"{_APP}._launch_enabled_sidecars", sidecars),
        ):
            assert steps == ["panels", "sidecars"]
    finally:
        release.set()


#: A config whose build has a simulator, so the ``va`` directory is the view's.
_WITH_DIRECTORY: dict[str, Any] = {
    "channel_directory": {},
    "services": {"virtual_accelerator": {"port": 5064}},
}

ADDRESS = "FAC:MAG:01:SP"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A repo root whose render the terminal resolves, with no view held before or after."""
    render = tmp_path / "build"
    render.mkdir()
    (render / "config.yml").write_text("facility_name: Test\n", encoding="utf-8")
    monkeypatch.setattr(workspace, "resolve_config_path", lambda: render / "config.yml")
    monkeypatch.setattr(workspace, "load_osprey_config", lambda: _WITH_DIRECTORY)
    view_module._OPENED.clear()
    yield tmp_path
    view_module._OPENED.clear()


def _write_view(project: Path, *, variables_schema: str = VARIABLES_SCHEMA) -> Path:
    """A one-channel view under *project*'s render, written long enough ago to be held."""
    view_dir = project / "build" / VIEW_RELPATH
    view_dir.mkdir(parents=True)
    channel = {
        "address": ADDRESS,
        "role": "setpoint",
        "pair": ADDRESS,
        "value_type": "float",
        "unit": "A",
        "description": "A magnet. Its current.",
        "writable": True,
        "value_range": None,
        "owner": "RING",
        "on": None,
    }
    wiring = {
        "id": "w1",
        "inputs": [{"address": ADDRESS}],
        "direction": "write",
        "engine_role": "setpoint",
        "plane": "x",
        "refresh": "pass",
    }
    model = {
        "name": "RING",
        "engine": "pyat",
        "simulated": True,
        "settings": {},
        "wiring": [wiring],
    }
    documents = {
        ADDRESSES_FILE: {
            "schema": ADDRESSES_SCHEMA,
            "channels": [ADDRESS],
            "status": ["FAC:SIM:RING:STATUS"],
        },
        VARIABLES_FILE: {
            "schema": variables_schema,
            "code": "FAC",
            "models": [model],
            "channels": [channel],
        },
    }
    then = time.time() - 60.0
    for name, document in documents.items():
        (view_dir / name).write_text(json.dumps(document), encoding="utf-8")
        os.utime(view_dir / name, (then, then))
    return view_dir


def _refuse(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("read again after the start-up read")


async def test_the_start_up_read_leaves_nothing_for_the_first_request(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view_dir = _write_view(project)

    # As the lifespan calls it: on a daemon thread, off the event loop.
    await web_terminal_app._warm_simulator_view_within()

    # What the first health refresh and the first directory call ask for is
    # held: no file is parsed and no directory row is built again.
    monkeypatch.setattr(view_module.json, "loads", _refuse)
    monkeypatch.setattr(SimulatorView, "channel", _refuse)
    view = SimulatorView.find(project)
    assert view is SimulatorView.open(view_dir)
    assert [model.name for model in view.physics_models()] == ["RING"]
    assert dict(view.status_addresses()) == {"RING": "FAC:SIM:RING:STATUS"}
    (spec,) = [
        spec
        for spec in web_terminal_app._simulator_directory_specs(_WITH_DIRECTORY)
        if spec is not None
    ]
    backend: Any = await ConnectorFactory.create_service(spec, project_dir=project / "build")
    assert await backend.probe(1.0) == "simulator view read: 2 PVs"


@pytest.mark.usefixtures("project")
def test_a_project_without_a_view_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(ConnectorFactory, "create_service", _refuse)

    with caplog.at_level(logging.DEBUG, logger=web_terminal_app.logger.name):
        web_terminal_app._warm_simulator_view()

    assert caplog.records == []
    assert view_module._OPENED == {}


def test_without_a_simulator_directory_only_the_view_is_read(
    project: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _write_view(project)
    monkeypatch.setattr(
        workspace, "load_osprey_config", lambda: {"services": {"virtual_accelerator": {"port": 1}}}
    )
    monkeypatch.setattr(ConnectorFactory, "create_service", _refuse)

    with caplog.at_level(logging.DEBUG, logger=web_terminal_app.logger.name):
        web_terminal_app._warm_simulator_view()

    assert caplog.records == []
    monkeypatch.setattr(view_module.json, "loads", _refuse)
    view = SimulatorView.find(project)
    assert view is not None
    assert [model.name for model in view.models()] == ["RING"]
    assert view.channel(ADDRESS).unit == "A"


def test_a_view_on_disk_is_not_read_when_no_simulator_is_configured(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_view(project)
    monkeypatch.setattr(workspace, "load_osprey_config", lambda: {"channel_directory": {}})
    monkeypatch.setattr(view_module.json, "loads", _refuse)

    web_terminal_app._warm_simulator_view()

    assert view_module._OPENED == {}


async def test_a_view_built_just_before_the_start_is_the_one_held(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stat is trusted 0.2 s after the write here, so the wait is short.
    monkeypatch.setattr(view_module, "_SETTLE_NS", 200_000_000)
    view_dir = _write_view(project)
    for name in (ADDRESSES_FILE, VARIABLES_FILE):
        os.utime(view_dir / name)

    await web_terminal_app._warm_simulator_view_within()

    monkeypatch.setattr(view_module.json, "loads", _refuse)
    view = SimulatorView.find(project)
    assert view is not None
    assert view.channel(ADDRESS).unit == "A"


def test_a_view_that_cannot_be_read_is_logged_and_start_up_goes_on(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_view(project, variables_schema="another/1")

    with caplog.at_level(logging.WARNING, logger=web_terminal_app.logger.name):
        web_terminal_app._warm_simulator_view()

    (record,) = caplog.records
    assert "Could not read the simulator view at startup" in record.getMessage()
    assert record.exc_info is not None


def test_connectors_that_hold_no_shared_view_are_left_alone(
    project: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _write_view(project)
    monkeypatch.delattr(SimulatorView, "warm_project")
    monkeypatch.setattr(ConnectorFactory, "create_service", _refuse)

    with caplog.at_level(logging.DEBUG, logger=web_terminal_app.logger.name):
        web_terminal_app._warm_simulator_view()

    assert caplog.records == []
