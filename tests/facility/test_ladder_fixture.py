"""The ladder fixture facility builds, and an evolving composite serves its presses.

The fixture under ``tests/facility/fixtures/ladder`` is one deckless ladder
whose commands two channels no model wires refuse: a mode switch while it
reads ``Local`` and a permit while it reads 0. These cases hold the whole
path: the build takes a channel no model wires as an input, the view carries
it, and the composite delivers what the texture reads to the ladder before
each press.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import osprey_connectors.simulation.composite as composite_module
from osprey import repo_layout
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.view import SimulatorView
from tests._builds import FRAMEWORK_CHECKS

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "ladder"
MODEL = "DEVICE"
OFF, STANDBY, RUN = "DEV:OFF:CMD", "DEV:STANDBY:CMD", "DEV:RUN:CMD"
COMMANDS = (OFF, STANDBY, RUN)
STATES = ("DEV:STANDBY:ON", "DEV:READY:ON", "DEV:RUN:ON")
MODE, PERMIT = "DEV:MODE", "DEV:PERMIT"
T0 = 1000.0

_REPORTED: set[str] = set()


@pytest.fixture(scope="module")
def view_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from osprey.facility.views.outputs import render_facility_outputs
    from osprey_facility.build import build_facility
    from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG

    root = tmp_path_factory.mktemp("ladder")
    facility_dir = root / repo_layout.entry("facility").path
    shutil.copytree(FIXTURE, facility_dir)
    render_dir = root / "build"
    render_dir.mkdir(parents=True)
    document = build_facility(facility_dir, project_name="ladder", extra_checks=FRAMEWORK_CHECKS)
    render_facility_outputs(
        render_dir, document, IN_PROCESS_RENDER_CONFIG, facility_dir, omitted_reported=_REPORTED
    )
    return render_dir / "data" / "simulator"


@pytest.fixture(autouse=True)
def _no_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """No stray config resolves a model log directory for the composite."""
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)


@pytest.fixture
def composite(view_dir: Path) -> Composite:
    served = Composite(view_dir, clock=lambda: T0, evolve=True, model_log=False)
    served.set({MODE: "Remote", PERMIT: 1.0})
    return served


def _bits(composite: Composite) -> tuple[float, ...]:
    read = composite.get(list(STATES))
    return tuple(float(read[name]) for name in STATES)


def test_the_view_serves_the_ladder_and_carries_its_inputs(view_dir: Path) -> None:
    view = SimulatorView.open(view_dir)
    assert view.model(MODEL).engine == "ladder"
    owners = {address: view.channel(address).owner for address in view.channels()}
    assert {a for a, owner in owners.items() if owner == MODEL} == {*COMMANDS, *STATES}
    assert [dict(record)["address"] for record in view.model(MODEL).inputs] == [MODE, PERMIT]
    bindings = {b.address: b for b in view.bindings(model=MODEL)}
    assert {(b.engine_role, b.refresh) for a, b in bindings.items() if a in COMMANDS} == {
        ("setpoint", "pass")
    }
    assert {(b.engine_role, b.refresh) for a, b in bindings.items() if a in STATES} == {
        ("output", "event")
    }


def test_the_ladder_starts_on_its_start_rung(composite: Composite) -> None:
    assert composite.status(MODEL) == "ok"
    assert _bits(composite) == (1.0, 0.0, 0.0)


def test_a_press_climbs_and_a_lower_press_clears_the_bits_above(composite: Composite) -> None:
    composite.set({RUN: 1.0})
    assert _bits(composite) == (1.0, 1.0, 1.0)
    assert set(composite.emitted()) >= {"DEV:READY:ON", "DEV:RUN:ON"}
    composite.set({OFF: 1.0})
    assert _bits(composite) == (0.0, 0.0, 0.0)


def test_a_press_does_nothing_while_the_mode_switch_reads_its_label(composite: Composite) -> None:
    composite.set({MODE: "Local"})
    composite.set({RUN: 1.0})
    assert _bits(composite) == (1.0, 0.0, 0.0)
    composite.set({MODE: "Remote"})
    composite.set({RUN: 1.0})
    assert _bits(composite) == (1.0, 1.0, 1.0)


def test_a_press_does_nothing_while_the_permit_reads_zero(composite: Composite) -> None:
    composite.set({PERMIT: 0.0})
    composite.set({RUN: 1.0})
    assert _bits(composite) == (1.0, 0.0, 0.0)
    assert composite.status(MODEL) == "ok"


def test_a_restore_puts_a_command_back_and_presses_nothing(composite: Composite) -> None:
    composite.restore({RUN: 1.0})
    assert composite.get(RUN) == 1.0
    assert _bits(composite) == (1.0, 0.0, 0.0)
