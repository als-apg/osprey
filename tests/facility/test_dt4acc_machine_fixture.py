"""The dt4acc machine fixture declares its engine and library, and serves its ring.

``tests/fixtures/dt4acc_machine`` is a facility tree whose
``simulation/engines.yaml`` declares the ``dt4acc`` engine as a wheel built
from ``packages/osprey-dt4acc`` and the ``dt4acc-lib`` release it is tested
with as one exact pin, side by side -- the form a deployment outside this
repository uses. The wheel is not committed: the container lane builds it.
The deck is the engine suite's synthetic ring, written by its harness.

The cases that read the deck, the declaration and the wiring run anywhere.
Building the facility solves the ring with dt4acc-lib, so every case that
builds or serves takes the ``dt4acc_lib`` fixture: it skips where the library
is absent and fails instead under ``OSPREY_DT4ACC_REQUIRE_LIB=1``. (The
package suite's conftest, which states the same fixture, is not loaded here.)
The machine declares no texture drivers and no noise, so served readings hold
still between writes.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import shutil
import warnings
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

import osprey_connectors.simulation.composite as composite_module
from osprey import repo_layout
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.engine_runtime import lookup_engine
from osprey_connectors.simulation.engines import (
    EnginePlugin,
    PreparedFacts,
    prepared_facts,
    wired_channels,
)
from osprey_dt4acc import deck as deck_module
from osprey_dt4acc import engine as plugin
from osprey_dt4acc_tests._harness.ring import ring_variant, save_deck, synthetic_ring
from osprey_facility.engine_packages import read_declaration
from osprey_facility.errors import FacilityBuildError
from tests._builds import FRAMEWORK_CHECKS
from tests._simulator_view import channel_record

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "dt4acc_machine"
ENGINE = "dt4acc"
MODEL = "RING"
#: The place every fixture channel sits at, under which a scenario states an element error.
PLACE = "RING"
DECK = FIXTURE / "simulation" / "decks" / "ring.json"
WHEEL = "wheels/osprey_dt4acc-0.0.0-py3-none-any.whl"
LIBRARY_PIN = "dt4acc-lib==2.0.0a1"
SCENARIO = "quad-shift"
CELLS = [f"{cell:02d}" for cell in range(1, 9)]
HCM, HCM_RB = "RING:HCM01:KICK:SP", "RING:HCM01:KICK:RB"
QF, QF_RB = "RING:QF01:K1:SP", "RING:QF01:K1:RB"
RF_FREQUENCY = "RING:RF:FREQUENCY:SP"
BPMS_X = [f"RING:BPM{cell}:POSITION:X" for cell in CELLS]
BPMS_Y = [f"RING:BPM{cell}:POSITION:Y" for cell in CELLS]
TUNES = ["RING:TUNE:X", "RING:TUNE:Y"]
KICK = 1e-5  # rad
T0 = 1000.0

#: Set to ``1`` where the library must be installed: its absence fails the test.
REQUIRE_LIB = "OSPREY_DT4ACC_REQUIRE_LIB"


@pytest.fixture(scope="module")
def dt4acc_lib() -> ModuleType:
    """The ``dt4acc_lib`` module; skips where it is absent, fails if it is required."""
    try:
        return importlib.import_module("dt4acc_lib")
    except ImportError as error:
        if os.environ.get(REQUIRE_LIB) == "1":
            pytest.fail(f"{REQUIRE_LIB}=1 and dt4acc_lib does not import: {error}")
        pytest.skip(
            "dt4acc-lib runs only where it is installed "
            "(uv sync --all-packages --group lib --extra dev)"
        )


def _model() -> dict[str, Any]:
    (model,) = yaml.safe_load((FIXTURE / "simulation" / "models.yaml").read_text(encoding="utf-8"))
    return model


def _channels() -> dict[str, dict[str, Any]]:
    records = yaml.safe_load((FIXTURE / "records" / "channels.yaml").read_text(encoding="utf-8"))
    return {record["id"]: record for record in records}


def _wiring() -> list[dict[str, Any]]:
    return [
        {**record, "direction": "write" if record.get("inputs") else "read"}
        for record in _model()["wiring"]
    ]


# -- what the host reads -------------------------------------------------------------


def test_the_committed_deck_is_the_harness_ring(tmp_path: Path) -> None:
    fresh = save_deck(synthetic_ring(), tmp_path / "ring.json")

    # The same file but for the last digits of a computed number (the RF
    # frequency), which differ between platforms.
    _assert_same_deck(json.loads(DECK.read_text()), json.loads(fresh.read_text()), "deck")


def _assert_same_deck(committed: object, fresh: object, where: str) -> None:
    if isinstance(fresh, dict):
        assert isinstance(committed, dict) and list(committed) == list(fresh), where
        for key in fresh:
            _assert_same_deck(committed[key], fresh[key], f"{where}.{key}")
    elif isinstance(fresh, list):
        assert isinstance(committed, list) and len(committed) == len(fresh), where
        for index, (ours, theirs) in enumerate(zip(committed, fresh, strict=True)):
            _assert_same_deck(ours, theirs, f"{where}[{index}]")
    elif isinstance(fresh, float):
        assert isinstance(committed, float) and committed == pytest.approx(fresh, rel=1e-12), where
    else:
        assert type(committed) is type(fresh) and committed == fresh, where


def test_the_declaration_names_the_engine_wheel_and_the_library_pin(tmp_path: Path) -> None:
    machine = tmp_path / "facility"
    shutil.copytree(FIXTURE, machine)
    # What the lane places before it builds: the engine's wheel.
    (machine / WHEEL).parent.mkdir(parents=True)
    (machine / WHEEL).write_bytes(b"")

    declaration = read_declaration(machine)

    assert declaration is not None
    assert [(p.form, p.spec) for p in declaration.packages] == [
        ("wheel", WHEEL),
        ("requirement", LIBRARY_PIN),
    ]
    assert all((p.system_build, p.system_run) == ((), ()) for p in declaration.packages)


def test_the_committed_fixture_carries_no_wheel() -> None:
    assert not (FIXTURE / WHEEL).exists()
    with pytest.raises(FacilityBuildError) as refused:
        read_declaration(FIXTURE)
    assert WHEEL in str(refused.value)


def test_the_engine_states_the_contract_for_the_ring() -> None:
    assert isinstance(plugin, EnginePlugin)
    assert lookup_engine(ENGINE) is plugin
    model = _model()
    assert (model["engine"], "settings" in model) == (ENGINE, False)

    facts = prepared_facts(plugin.prepare(str(DECK), None, model=MODEL), engine=ENGINE, model=MODEL)

    assert facts == PreparedFacts(solve="periodic", length_m=pytest.approx(34.4))


def test_every_wired_record_is_a_channel_the_engine_describes() -> None:
    channels = _channels()
    roles: dict[str, set[str]] = {}
    for record in wired_channels(_wiring()):
        assert record["address"] in channels, record["address"]
        roles.setdefault(plugin.describe(channel_record(record))["engine_role"], set()).add(
            record["address"]
        )

    assert set(channels) == {record["address"] for record in wired_channels(_wiring())}
    assert roles["monitor"] == {*BPMS_X, *BPMS_Y}
    assert roles["output"] == set(TUNES)
    # Every kick, quadrupole and cavity setpoint is paired with its readback.
    assert {a.replace(":SP", ":RB") for a in roles["setpoint"]} == roles["readback"]
    assert len(roles["setpoint"]) == 2 * len(CELLS) + 2 * len(CELLS) + 2


def test_the_scenario_displaces_a_wired_quadrupole() -> None:
    scenario = yaml.safe_load(
        (FIXTURE / "simulation" / "scenarios" / f"{SCENARIO}.yaml").read_text(encoding="utf-8")
    )
    errors = scenario["errors"]["elements"][PLACE]

    declared = plugin.error_variables(_wiring())

    assert {f"{element}/{field}" for element, fields in errors.items() for field in fields} <= set(
        declared
    )
    assert set(errors) == {"QF_03"}


# -- built and served: dt4acc-lib -----------------------------------------------------


def _build(facility_dir: Path, name: str) -> dict[str, Any]:
    from osprey_facility.build import build_facility

    return build_facility(facility_dir, project_name=name, extra_checks=FRAMEWORK_CHECKS)


def _copy(root: Path) -> Path:
    facility_dir = root / repo_layout.entry("facility").path
    shutil.copytree(FIXTURE, facility_dir)
    return facility_dir


@pytest.fixture(scope="module")
def view_dir(tmp_path_factory: pytest.TempPathFactory, dt4acc_lib: ModuleType) -> Path:  # noqa: ARG001
    """The fixture built in a scaffolded root and rendered: its simulator view."""
    from osprey.facility.views.outputs import render_facility_outputs
    from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG

    root = tmp_path_factory.mktemp("dt4acc-machine")
    facility_dir = _copy(root)
    document = _build(facility_dir, "dt4acc-machine")
    render_dir = root / "build"
    render_dir.mkdir()
    render_facility_outputs(
        render_dir, document, IN_PROCESS_RENDER_CONFIG, facility_dir, omitted_reported=set()
    )
    return render_dir / "data" / "simulator"


@pytest.mark.usefixtures("dt4acc_lib")
def test_building_the_machine_parses_the_deck_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import at

    facility_dir = _copy(tmp_path)
    parsed: list[str] = []
    original = at.load_lattice

    def counting(path: Any, *args: Any, **kwargs: Any) -> Any:
        parsed.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(at, "load_lattice", counting)
    deck_module._load_cached.cache_clear()

    _build(facility_dir, "dt4acc-deck-once")

    assert parsed == [str((facility_dir / "simulation" / "decks" / "ring.json").resolve())]


class _Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def state_dir(tmp_path: Path) -> Path:
    state = tmp_path / "state"
    state.mkdir()
    return state


@pytest.fixture
def served(
    view_dir: Path, state_dir: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> Composite:
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)
    return Composite(view_dir, state_dir=state_dir, clock=clock, evolve=True, model_log=False)


def _read(served: Composite, names: list[str]) -> dict[str, float]:
    return {name: float(value) for name, value in served.get(names).items()}


def _activate(state_dir: Path, *names: str) -> None:
    """Write the active set, moving the file's modification time forward."""
    path = state_dir / "active_scenarios"
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
    stamp = max(before + 1_000_000, path.stat().st_mtime_ns)
    os.utime(path, ns=(stamp, stamp))


def _pyat_orbit_x(edit: Callable[[Any], None]) -> list[float]:
    """The horizontal closed orbit at every monitor of the deck after ``edit``, by plain pyAT."""
    import at

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ring = at.load_lattice(str(DECK))
    edit(ring)
    monitors = [i for i, e in enumerate(ring) if e.FamName.startswith("BPM_")]
    _, _, at_monitors = ring.get_optics(monitors)
    return [float(orbit[0]) for orbit in at_monitors["closed_orbit"]]


def test_the_served_ring_reads_still_between_writes(served: Composite, clock: _Clock) -> None:
    names = [*BPMS_X, *BPMS_Y, *TUNES]
    first = _read(served, names)

    clock.now += 60.0

    assert _read(served, names) == first
    assert first["RING:TUNE:X"] == pytest.approx(0.862, abs=1e-3)


def test_a_kick_moves_the_orbit_exactly_as_plain_pyat_does(served: Composite) -> None:
    before = _read(served, BPMS_X)

    served.set({HCM: KICK})

    after = _read(served, [*BPMS_X, HCM_RB])
    assert after[HCM_RB] == pytest.approx(KICK)
    assert max(abs(after[n] - before[n]) for n in BPMS_X) > 1e-6

    def kick(ring: Any) -> None:
        (corrector,) = [e for e in ring if e.FamName == "HCM_01"]
        corrector.KickAngle = [KICK, 0.0]

    expected = _pyat_orbit_x(kick)
    assert [after[n] for n in BPMS_X] == pytest.approx(expected, rel=1e-9, abs=1e-15)


def test_an_rf_frequency_write_moves_the_orbit_at_a_dispersive_monitor(served: Composite) -> None:
    frequency = _read(served, [RF_FREQUENCY])[RF_FREQUENCY]
    before = _read(served, BPMS_X)

    served.set({RF_FREQUENCY: frequency + 1000.0})

    after = _read(served, BPMS_X)
    # Every monitor sits where the dispersion is about 1.9 m.
    assert all(abs(after[n] - before[n]) > 1e-6 for n in BPMS_X)


def test_an_over_focusing_write_has_no_orbit_and_a_restoring_write_brings_it_back(
    served: Composite,
) -> None:
    design = _read(served, [QF, *BPMS_X])

    served.set({QF: design[QF] * 3})

    lost = _read(served, [QF_RB, *BPMS_X, *TUNES])
    assert lost[QF_RB] == pytest.approx(design[QF] * 3)
    assert all(math.isnan(lost[n]) for n in [*BPMS_X, *TUNES])
    assert "closed orbit" in served.status(MODEL)

    served.set({QF: design[QF]})

    back = _read(served, BPMS_X)
    assert back == pytest.approx({n: design[n] for n in BPMS_X}, rel=1e-9, abs=1e-15)
    assert "closed orbit" not in served.status(MODEL)


def test_the_scenario_moves_the_orbit_and_clearing_it_restores_it(
    served: Composite, state_dir: Path
) -> None:
    before = _read(served, BPMS_X)

    _activate(state_dir, SCENARIO)
    shifted = _read(served, BPMS_X)

    assert max(abs(shifted[n] - before[n]) for n in BPMS_X) > 1e-6

    _activate(state_dir)
    assert _read(served, BPMS_X) == pytest.approx(before, rel=1e-9, abs=1e-15)


@pytest.mark.usefixtures("dt4acc_lib")
@pytest.mark.parametrize("element", ["HCM_02", "BPM_02"])
def test_a_scenario_displacing_a_corrector_or_a_monitor_stops_the_build(
    tmp_path: Path, element: str
) -> None:
    facility_dir = _copy(tmp_path)
    (facility_dir / "simulation" / "scenarios" / "bad-shift.yaml").write_text(
        yaml.safe_dump(
            {"description": "displaced", "errors": {"elements": {PLACE: {element: {"dx": 1e-4}}}}}
        ),
        encoding="utf-8",
    )

    with pytest.raises(FacilityBuildError) as stopped:
        _build(facility_dir, "dt4acc-bad-shift")

    assert f"errors.elements.{PLACE}.{element}.dx" in str(stopped.value)


@pytest.mark.usefixtures("dt4acc_lib")
def test_a_wiring_record_on_a_repeated_element_id_stops_the_build_naming_it(
    tmp_path: Path,
) -> None:
    facility_dir = _copy(tmp_path)
    save_deck(ring_variant("repeated_name"), facility_dir / "simulation" / "decks" / "ring.json")

    with pytest.raises(FacilityBuildError) as stopped:
        _build(facility_dir, "dt4acc-repeated")

    text = str(stopped.value)
    assert "wiring RING/RING/QF_01.property=main_strength" in text
    assert "QF_01 appears 2 times" in text
