"""End station ES1 of the example facility: the sample stage moves on its start command.

A write to the stage's position setpoint alone leaves the readback where it
is; a write to the move command that starts it moves the readback to the
demand. The example's ES1 records are pinned by the seed baseline, the
device-file digest and the demo-view tests of ``test_bluesky_view.py``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from osprey_connectors.simulation.view import VARIABLES_FILE, SimulatorView
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests._builds import BuiltProject
from tests.facility.served_tree import (
    assert_unmoved,
    assert_write_visible,
    in_process_config,
    unmoved_band,
)

#: The stage's position setpoint, its readback and the command that starts its move.
POSITION, POSITION_RB, MOVE = (
    "ES1:MOT:STAGE:01:POSITION:SP",
    "ES1:MOT:STAGE:01:POSITION:RB",
    "ES1:MOT:STAGE:01:MOVE:SP",
)


@pytest.fixture
def _armed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The login's switch on for the simulator target, with a write tier that allows."""
    arm_switch(monkeypatch, tmp_path / "armed-data")
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_armed")
async def test_the_stage_setpoint_is_started_by_its_move_command(
    built_demo: BuiltProject, tmp_path: Path
) -> None:
    view_dir = tmp_path / "build" / "data" / "simulator"
    shutil.copytree(built_demo.build_dir / "data" / "simulator", view_dir)
    view = SimulatorView.open(view_dir)
    (written,) = [c for c in view.document(VARIABLES_FILE)["channels"] if c["address"] == POSITION]
    assert written["started_by"] == MOVE

    band = unmoved_band(view, POSITION_RB)
    connector = VAInProcessConnector()
    await connector.connect(in_process_config(view_dir, response_delay_ms=0))
    try:
        held = float((await connector.read_channel(POSITION_RB)).value)
        demand = held + 5.0
        assert_write_visible(demand, held, band)

        await connector.write_channel(POSITION, demand)
        assert_unmoved(
            POSITION_RB, held, float((await connector.read_channel(POSITION_RB)).value), band
        )

        await connector.write_channel(MOVE, "TRUE")
        moved = float((await connector.read_channel(POSITION_RB)).value)
        assert_unmoved(POSITION_RB, demand, moved, band)
    finally:
        await connector.disconnect()
