"""The in-process simulator builds its model off the event loop.

Building the composite imports the model stack and instantiates every engine,
which is seconds of synchronous work on a cold start. A controls server builds
it while it is already answering requests, so ``connect()`` hands the build to
a worker thread and the loop stays free.
"""

from __future__ import annotations

import threading

import pytest

from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from osprey_connectors.simulation import composite as composite_module
from osprey_connectors.simulation.view import ViewSchemaError
from tests.facility.served_tree import in_process_config, served_tree


async def test_connect_builds_the_composite_in_a_worker_thread(tmp_path, monkeypatch):
    view = served_tree(tmp_path, {"SR:CH:SP": None})
    built_on: list[threading.Thread] = []
    real = composite_module.Composite

    def recording(*args, **kwargs):
        built_on.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(composite_module, "Composite", recording)
    connector = VAInProcessConnector()

    await connector.connect(in_process_config(view, response_delay_ms=0))

    try:
        assert len(built_on) == 1
        assert built_on[0] is not threading.main_thread()
        assert "SR:CH:SP" in await connector.read_multiple_channels(["SR:CH:SP"])
    finally:
        await connector.disconnect()


async def test_a_view_the_composite_refuses_still_fails_connect(tmp_path, monkeypatch):
    """A build that fails in the worker thread fails ``connect()`` with the same error."""
    view = served_tree(tmp_path, {"SR:CH:SP": None})

    def refusing(*args, **kwargs):
        raise ViewSchemaError("the view is from an older build")

    monkeypatch.setattr(composite_module, "Composite", refusing)
    connector = VAInProcessConnector()

    with pytest.raises(RuntimeError, match="older build"):
        await connector.connect(in_process_config(view, response_delay_ms=0))
    assert not connector._connected
