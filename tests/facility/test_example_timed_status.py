"""The example's ES1 stage plays its act in real time when the in-process simulator serves it.

A write to the stage's move command makes its status read its act for the
``for_s`` its seed states, then its ``idle`` again. A subscriber sees both
edges; the idle edge arrives on the simulator's next tick after ``for_s``. The
simulator view is the demo build's, served from a copy that ticks every
:data:`TICK_S`.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests._builds import BuiltProject
from tests._live import async_wait_until
from tests.facility.served_tree import in_process_config

pytestmark = [pytest.mark.slow, pytest.mark.wallclock]

#: The simulator's tick in these tests: the idle edge arrives on the tick after ``for_s``.
TICK_S = 0.05
#: How much later than ``for_s`` plus one tick the idle edge may arrive.
LATE_S = 1.0

MOVE, MOVE_STATUS = "ES1:MOT:STAGE:01:MOVE:SP", "ES1:MOT:STAGE:01:STATUS:MOVE"


@pytest.fixture
def _armed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The login's switch on for the simulator target, with a write tier that allows."""
    arm_switch(monkeypatch, tmp_path / "armed-data")
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)


@pytest.fixture
def view(built_demo: BuiltProject, tmp_path: Path) -> Path:
    """A copy of the demo's simulator view, its render ticking every :data:`TICK_S`."""
    render = tmp_path / "build"
    copied = render / "data" / "simulator"
    shutil.copytree(built_demo.build_dir / "data" / "simulator", copied)
    (render / "config.yml").write_text(f"simulation:\n  tick_s: {TICK_S}\n")
    return copied


@pytest.mark.asyncio
@pytest.mark.usefixtures("_armed")
async def test_a_subscriber_sees_the_stage_moving_then_done(
    view: Path, built_demo: BuiltProject
) -> None:
    """The subscriber sees ``MOVING`` by the write's return, then ``idle`` in its window.

    The window is ``for_s`` after the write, up to one tick plus :data:`LATE_S` later.
    """
    (status,) = [c for c in built_demo.facility["channels"] if c["id"] == MOVE_STATUS]
    for_s: float = status["simulation"]["responds"]["for_s"]
    connector = VAInProcessConnector()
    await connector.connect(in_process_config(view, response_delay_ms=0))
    seen: list[tuple[Any, float]] = []
    try:
        await connector.subscribe(
            MOVE_STATUS, lambda reading: seen.append((reading.value, time.monotonic()))
        )
        await async_wait_until(lambda: len(seen) >= 1, what=f"the current value of {MOVE_STATUS}")
        t0 = time.monotonic()
        await connector.write_channel(MOVE, "TRUE")
        at_return = [value for value, _ in seen[1:]]
        await async_wait_until(
            lambda: len(seen) >= 3,
            timeout=for_s + TICK_S + LATE_S,
            what=f"the idle edge of {MOVE_STATUS}",
        )
    finally:
        await connector.disconnect()

    # The simulator serves a labelled status by index into its options.
    labels = [status["options"][value] for value, _ in seen[1:]]
    assert labels == ["MOVING", status["idle"]]
    assert [status["options"][value] for value in at_return] == ["MOVING"]
    assert t0 + for_s <= seen[2][1] <= t0 + for_s + TICK_S + LATE_S
