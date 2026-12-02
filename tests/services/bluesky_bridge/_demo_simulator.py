"""A real RunEngine and the in-process simulator serving a copy of the demo's simulator view.

The connector lives on the RunEngine's loop, so a device built on it is driven
by the RunEngine as the worker drives it; :func:`on_loop` runs anything else
the test needs on that same loop.
"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from bluesky import RunEngine

from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from tests._builds import BuiltProject
from tests.facility.served_tree import in_process_config

#: The simulator's tick.
TICK_S = 0.05


def on_loop(run_engine: RunEngine, coroutine: Coroutine[Any, Any, Any], hang_s: float) -> Any:
    """Run ``coroutine`` on the RunEngine's loop, the connector's loop."""
    return asyncio.run_coroutine_threadsafe(coroutine, run_engine.loop).result(timeout=hang_s)


@contextmanager
def demo_simulator(
    built: BuiltProject, tmp_path: Path, hang_s: float
) -> Iterator[tuple[RunEngine, VAInProcessConnector]]:
    """A RunEngine and a connector to the simulator over a copy of ``built``'s view.

    ``hang_s`` bounds every call made on the loop here; the connector is
    disconnected on exit.
    """
    render = tmp_path / "build"
    view = render / "data" / "simulator"
    shutil.copytree(built.build_dir / "data" / "simulator", view)
    (render / "config.yml").write_text(f"simulation:\n  tick_s: {TICK_S}\n")
    run_engine = RunEngine(context_managers=[])
    connector = VAInProcessConnector()
    on_loop(run_engine, connector.connect(in_process_config(view, response_delay_ms=0)), hang_s)
    try:
        yield run_engine, connector
    finally:
        on_loop(run_engine, connector.disconnect(), hang_s)
