"""A write pass reads back only what its write can change.

An apply writes one setting per corrector, and a write that arrives alone is a
pass of its own, so a pass that read the whole roster back would put a full
publishing pass behind every such write. A physics setting reaches its own model
alone, and there moves itself, its readback and what the model computes from
its settings; a texture setpoint moves itself, its echo and the texture
channels derived from either. The first tests check that on the built example's
composite in process, through the helpers the runner uses: every value a
corrector, a quadrupole or a texture setpoint write changes is one of the
setpoint's records. The last checks that the runner reads back exactly that for
a pass of setpoints, and the usual roster for a pass that writes nothing; it
needs the serving package but no transport.

A command's write pass reads back the status its write starts an act on, and
a tick on the composite's clock once the act's stated time has passed reads
that status idle again.
"""

from __future__ import annotations

import math
import queue
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from osprey.services.virtual_accelerator.serving.step_clock import StepClock
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.passes import PassRoster
from osprey_connectors.simulation.passes import readback as pass_readback
from osprey_connectors.simulation.view import BEHAVIOURS_FILE, SimulatorView

if TYPE_CHECKING:
    from tests._builds import BuiltProject

pytestmark = pytest.mark.slow

T0 = 1_760_000_000.0

CORRECTOR = "SR:MAG:HCM:01:CURRENT:SP"
CORRECTOR_READBACK = "SR:MAG:HCM:01:CURRENT:RB"
MONITOR = "SR:DIAG:BPM:01:POSITION:X"


def periodic_addresses(view: SimulatorView) -> frozenset[str]:
    return PassRoster.of(view).periodic


def setting_records(view: SimulatorView) -> Mapping[str, frozenset[str]]:
    return PassRoster.of(view).writes


def write_records(
    view: SimulatorView, reach: Mapping[str, frozenset[str]]
) -> Mapping[str, frozenset[str]]:
    return PassRoster.of(view, reach).writes


@pytest.fixture
def view(built_demo: BuiltProject) -> SimulatorView:
    return SimulatorView.of_render(built_demo.build_dir)


@pytest.fixture
def composite(view: SimulatorView, tmp_path: Path) -> Composite:
    return Composite(view, state_dir=tmp_path / "state", clock=lambda: T0, model_log=False)


def _roster(composite: Composite, view: SimulatorView) -> list[str]:
    """What a write pass reads back before it is narrowed to a setting's records."""
    periodic = periodic_addresses(view)
    return [name for name in composite.supported_variables if name not in periodic]


def _same(before: Any, after: Any) -> bool:
    if isinstance(before, np.ndarray) or isinstance(after, np.ndarray):
        return bool(np.array_equal(np.asarray(before), np.asarray(after), equal_nan=True))
    if isinstance(before, float) and isinstance(after, float):
        return before == after or (np.isnan(before) and np.isnan(after))
    return bool(before == after)


def _changed_by(composite: Composite, roster: list[str], values: dict[str, Any]) -> set[str]:
    """The roster's addresses whose value ``values``'s write changed."""
    before = composite.get(roster)
    composite.set(values)
    after = composite.get(roster)
    return {name for name in roster if not _same(before[name], after[name])}


@pytest.mark.parametrize(
    ("setting", "readback"),
    [
        (CORRECTOR, CORRECTOR_READBACK),
        ("SR:MAG:VCM:10:CURRENT:SP", "SR:MAG:VCM:10:CURRENT:RB"),
        ("SR:MAG:QF:01:CURRENT:SP", "SR:MAG:QF:01:CURRENT:RB"),
    ],
)
def test_every_value_a_setting_write_changes_is_one_of_its_setting_records(
    composite: Composite, view: SimulatorView, setting: str, readback: str
) -> None:
    roster = _roster(composite, view)
    level = composite.get(setting)

    changed = _changed_by(composite, roster, {setting: level + 0.5})

    assert {setting, readback, MONITOR} <= changed
    assert changed <= pass_readback(setting_records(view), [setting])


def _texture_setpoints(composite: Composite, view: SimulatorView) -> list[str]:
    """The writable setpoints no physics model binds, in address order."""
    bound = setting_records(view)
    return sorted(
        address
        for address, variable in composite.supported_variables.items()
        if not variable.read_only and address not in bound
    )


def test_every_setpoint_has_write_records(composite: Composite, view: SimulatorView) -> None:
    records = write_records(view, composite.texture_reach())

    assert _texture_setpoints(composite, view)
    assert {
        address
        for address, variable in composite.supported_variables.items()
        if not variable.read_only
    } <= records.keys()


def test_every_value_a_texture_write_changes_is_one_of_its_write_records(
    composite: Composite, view: SimulatorView
) -> None:
    roster = _roster(composite, view)
    records = write_records(view, composite.texture_reach())

    # Each write's "before" is the previous write's "after": on the fixed clock
    # nothing but a write moves a value, so one roster read per write suffices.
    before = composite.get(roster)
    for setpoint in _texture_setpoints(composite, view)[:25]:
        level = composite.get(setpoint)
        if not isinstance(level, float):
            continue
        low, high = composite.supported_variables[setpoint].value_range or (None, None)
        target = level + 0.5 if high is None or level + 0.5 <= high else level - 0.5

        composite.set({setpoint: target})
        after = composite.get(roster)
        changed = {name for name in roster if not _same(before[name], after[name])}
        before = after

        assert setpoint in changed
        assert changed <= pass_readback(records, [setpoint]), setpoint


#: The example's ES1 commands, each with the status that reads its act.
COMMANDS = {
    "ES1:MOT:STAGE:01:MOVE:SP": "ES1:MOT:STAGE:01:STATUS:MOVE",
    "ES1:DET:MCA:01:ACQUIRE:SP": "ES1:DET:MCA:01:STATUS:ACQUIRE",
}


@pytest.mark.parametrize(("command", "status"), sorted(COMMANDS.items()))
def test_a_command_write_pass_reads_back_its_status(
    composite: Composite, view: SimulatorView, command: str, status: str
) -> None:
    records = write_records(view, composite.texture_reach())

    assert status in records[command]
    assert status in pass_readback(records, [command])


@pytest.mark.parametrize(("command", "status"), sorted(COMMANDS.items()))
def test_a_tick_after_the_stated_time_reads_the_status_idle(
    view: SimulatorView, tmp_path: Path, command: str, status: str
) -> None:
    now = [T0]
    composite = Composite(view, state_dir=tmp_path / "state", clock=lambda: now[0], model_log=False)
    seed = view.document(BEHAVIOURS_FILE)["behaviours"][status]
    idle, act = seed["start"], seed["responds"]["value"]

    composite.write({command: "TRUE"})
    acting = composite.get(status)
    now[0] = math.nextafter(T0 + seed["responds"]["for_s"], math.inf)
    composite.advance()

    assert (acting, composite.get(status)) == (act, idle)


def test_each_write_pass_reads_back_what_its_write_can_change(
    composite: Composite, view: SimulatorView, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip(
        "lume_pva_apg", reason="the served VA runs on lume-pva-apg, which ships for Linux only"
    )
    from lume_pva_apg.runner import Runner

    from osprey.services.virtual_accelerator.serving.runner import ModelRunner

    texture = _texture_setpoints(composite, view)[0]
    other = view.status_addresses()["BTS"]
    roster = sorted({CORRECTOR, "SR:DIAG:TUNE:X", texture, other})
    read: list[list[str]] = []
    monkeypatch.setattr(Runner, "_cycle_output_names", lambda _self: list(roster))
    monkeypatch.setattr(
        Runner, "_run_cycle", lambda self, _item: read.append(self._cycle_output_names())
    )
    runner = object.__new__(ModelRunner)
    runner._step_clock = StepClock()
    runner.queue = queue.Queue()
    runner._periodic = periodic_addresses(view)
    runner._setting_records = write_records(view, composite.texture_reach())

    for values in ({CORRECTOR: 0.5}, {texture: 1.0}, {CORRECTOR: 0.5, texture: 1.0}, {}):
        ModelRunner._run_cycle(runner, {"values": values, "done": []})

    setting_pass, texture_pass, mixed_pass, empty_pass = read
    assert setting_pass == ["SR:DIAG:TUNE:X", CORRECTOR]
    assert texture_pass == [texture]
    assert mixed_pass == sorted({"SR:DIAG:TUNE:X", CORRECTOR, texture})
    assert empty_pass == roster
