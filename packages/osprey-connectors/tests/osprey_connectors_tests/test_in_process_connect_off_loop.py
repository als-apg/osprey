"""The in-process simulator builds its model off the event loop.

Building the composite imports the model stack and instantiates every engine,
which is seconds of synchronous work on a cold start. A server builds it while
it is already answering requests, so ``connect()`` hands the build to a worker
thread and the loop stays free.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from osprey_connectors.simulation import composite as composite_module
from osprey_connectors.simulation.view import SCHEMAS, ViewSchemaError

CHANNEL = "SIM:A:SP"


@pytest.fixture
def view(tmp_path: Path) -> Path:
    """A texture-only simulator view of one float setpoint."""
    documents = {
        "simulated_models.json": {"models": ["texture"]},
        "addresses.json": {"channels": [CHANNEL], "status": []},
        "variables.json": {
            "code": "SIM",
            "models": [
                {
                    "name": "texture",
                    "engine": "texture",
                    "simulated": True,
                    "settings": {},
                    "deck": None,
                    "wiring": [],
                }
            ],
            "channels": [
                {
                    "address": CHANNEL,
                    "role": "setpoint",
                    "pair": CHANNEL,
                    "value_type": "float",
                    "unit": None,
                    "description": None,
                    "writable": True,
                    "value_range": None,
                    "owner": "texture",
                    "on": None,
                }
            ],
        },
        "behaviours.json": {"behaviours": {CHANNEL: {"start": 0.0}}},
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    directory = tmp_path / "data" / "simulator"
    directory.mkdir(parents=True)
    for name, document in documents.items():
        (directory / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    (tmp_path / "config.yml").write_text(
        json.dumps({"project_root": str(tmp_path)}), encoding="utf-8"
    )
    return directory


async def test_connect_builds_the_composite_in_a_worker_thread(view, monkeypatch):
    built_on: list[threading.Thread] = []
    real = composite_module.Composite

    def recording(*args, **kwargs):
        built_on.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(composite_module, "Composite", recording)
    connector = VAInProcessConnector()

    await connector.connect({"simulator_view": str(view), "response_delay_ms": 0})

    try:
        assert len(built_on) == 1
        assert built_on[0] is not threading.main_thread()
        assert CHANNEL in await connector.read_multiple_channels([CHANNEL])
    finally:
        await connector.disconnect()


async def test_a_view_the_composite_refuses_still_fails_connect(view, monkeypatch):
    """A build that fails in the worker thread fails ``connect()`` with the same error."""

    def refusing(*args, **kwargs):
        raise ViewSchemaError("the view is from an older build")

    monkeypatch.setattr(composite_module, "Composite", refusing)
    connector = VAInProcessConnector()

    with pytest.raises(RuntimeError, match="older build"):
        await connector.connect({"simulator_view": str(view), "response_delay_ms": 0})
    assert not connector._connected
