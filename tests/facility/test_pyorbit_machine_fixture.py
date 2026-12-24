"""The pyorbit machine fixture declares PyORBIT3 and the engine, and serves its line.

``tests/fixtures/pyorbit_machine`` is a facility tree whose
``simulation/engines.yaml`` declares PyORBIT3 as a source directory and the
``pyorbit`` engine as a wheel built from ``packages/osprey-pyorbit`` -- the form
a deployment outside this repository uses. Neither is committed: the container
lane fetches PyORBIT3 into the scaffolded machine and builds the wheel there.

The cases that read the deck and the records run anywhere. The cases that
track need PyORBIT3 and skip without it; ``packages/osprey-pyorbit/tests/image/run.sh``
runs this module in the package test image, where PyORBIT3 is installed, so
none of them skips there.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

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
from osprey_facility.engine_packages import read_declaration
from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit import engine as plugin
from tests._builds import FRAMEWORK_CHECKS
from tests._simulator_view import channel_record

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pyorbit_machine"
ENGINE = "pyorbit"
MODEL = "LINE"
DECK = FIXTURE / "simulation" / "decks" / "line.xdxf"
PYORBIT3 = "engines/pyorbit3"
WHEEL = "wheels/osprey_pyorbit-0.0.0-py3-none-any.whl"
HC1, VC1 = "LN:HC1:FIELD:SP", "LN:VC1:FIELD:SP"
PHASE = "LN:CAV1:PHASE:SP"
BPMS = ("BPM1", "BPM2", "BPM3")
#: Each BPM's centre in m along the line, as the deck places it.
BPM_S = {"BPM1": 0.8, "BPM2": 1.9, "BPM3": 2.8}
S = "LN:BEAM:S"
OUTPUTS = (S, "LN:BEAM:ENERGY", "LN:BEAM:SIZE:X", "LN:BEAM:SIZE:Y", "LN:BEAM:SIZE:Z")
SAMPLES = 31
T0 = 1000.0


def _models() -> list[dict]:
    return yaml.safe_load((FIXTURE / "simulation" / "models.yaml").read_text(encoding="utf-8"))


def _model() -> dict:
    (model,) = _models()
    return model


def _channels() -> dict[str, dict]:
    records = yaml.safe_load((FIXTURE / "records" / "channels.yaml").read_text(encoding="utf-8"))
    return {record["id"]: record for record in records}


def _wiring() -> list[dict]:
    return [
        {**record, "direction": "write" if record.get("inputs") else "read"}
        for record in _model()["wiring"]
    ]


@pytest.fixture
def orbit():
    return pytest.importorskip(
        "orbit", reason="PyORBIT3 runs only in the package test image (tests/image/run.sh)"
    )


# -- what the host reads -------------------------------------------------------------


def test_the_declaration_names_pyorbit3_by_path_and_the_engine_by_wheel(tmp_path: Path) -> None:
    machine = tmp_path / "facility"
    shutil.copytree(FIXTURE, machine)
    # What the lane places before it builds: the PyORBIT3 source and the wheel.
    (machine / PYORBIT3).mkdir(parents=True)
    (machine / PYORBIT3 / "pyproject.toml").write_text("[project]\nname = 'PyORBIT'\n")
    (machine / WHEEL).parent.mkdir(parents=True)
    (machine / WHEEL).write_bytes(b"")

    declaration = read_declaration(machine)

    assert declaration is not None
    assert [(p.form, p.spec) for p in declaration.packages] == [
        ("path", PYORBIT3),
        ("wheel", WHEEL),
    ]
    pyorbit3, engine = declaration.packages
    assert pyorbit3.system_build == ("libfftw3-dev", "pkgconf")
    assert pyorbit3.system_run == ("libfftw3-double3",)
    assert (engine.system_build, engine.system_run) == ((), ())
    assert [rel for rel, _ in declaration.inputs()] == ["simulation/engines.yaml", PYORBIT3, WHEEL]


def test_the_committed_fixture_carries_neither_package() -> None:
    assert not (FIXTURE / PYORBIT3).exists()
    assert not (FIXTURE / WHEEL).exists()
    with pytest.raises(FacilityBuildError) as refused:
        read_declaration(FIXTURE)
    assert PYORBIT3 in str(refused.value)


def test_the_engine_states_the_contract_for_the_line() -> None:
    assert isinstance(plugin, EnginePlugin)
    assert lookup_engine(ENGINE) is plugin
    settings = _model()["settings"]

    facts = prepared_facts(
        plugin.prepare(str(DECK), settings, model=MODEL), engine=ENGINE, model=MODEL
    )

    assert facts == PreparedFacts(solve="single_pass", length_m=3.0)
    assert plugin.locate(str(DECK), "BPM2", model=MODEL) == (pytest.approx(1.9), 0.0)
    assert plugin.locate(str(DECK), "QF1", model=MODEL) == (pytest.approx(0.45), pytest.approx(0.1))


def test_every_wired_record_is_one_the_engine_describes() -> None:
    described = {
        record["address"]: plugin.describe(channel_record(record))
        for record in wired_channels(_wiring())
    }
    roles = {address: about["engine_role"] for address, about in described.items()}

    assert {address for address, role in roles.items() if role == "output"} == set(OUTPUTS)
    for bpm in BPMS:
        advance = described[f"LN:{bpm}:PHASE:ADVANCE"]
        assert (advance["engine_role"], advance["plane"]) == ("monitor", None), bpm
    # A size's plane is its transverse axis; the longitudinal size states none.
    assert [described[f"LN:BEAM:SIZE:{p}"]["plane"] for p in "XYZ"] == ["x", "y", None]


def test_the_waveforms_start_on_the_s_grid_of_the_line() -> None:
    channels = _channels()
    wiring = _wiring()
    wired = [entry["address"] for entry in wired_channels(wiring)]
    value_types = {address: channels[address].get("value_type", "float") for address in wired}
    shapes = {
        address: channels[address]["shape"] for address in wired if "shape" in channels[address]
    }

    values = plugin.start_values(
        str(DECK), wiring, _model()["settings"], value_types=value_types, shapes=shapes
    )

    assert values[S] == pytest.approx([3.0 * i / (SAMPLES - 1) for i in range(SAMPLES)])
    for address in OUTPUTS[1:]:
        assert values[address] == [0.0] * SAMPLES, address
    for bpm in BPMS:
        assert values[f"LN:{bpm}:PHASE:ADVANCE"] == 0.0


def test_every_monitor_channel_sits_on_its_bpm_device() -> None:
    devices = yaml.safe_load((FIXTURE / "records" / "devices.yaml").read_text(encoding="utf-8"))
    ids = [device["id"] for device in devices]
    monitors = [f"LN/{bpm}" for bpm in BPMS]
    assert [id_ for id_ in ids if id_ in monitors] == monitors
    wired = {entry["address"] for entry in wired_channels(_wiring())}
    for address, record in _channels().items():
        bpm = address.split(":")[1]
        if bpm in BPMS:
            assert record["on"] == {"device": f"LN/{bpm}"}, address
        elif address in wired:
            # A wired channel sits on a device, and no other kind sits on a monitor.
            assert record["on"]["device"] in ids, address
            assert record["on"]["device"] not in monitors, address
        else:
            assert "on" not in record, address


def test_a_response_kind_other_than_orbit_is_refused_before_any_track() -> None:
    with pytest.raises(plugin.REFUSAL_ERRORS) as refused:
        plugin.response_matrix(
            str(DECK), _wiring(), _model()["settings"], [HC1], {HC1: 1e-4}, kind="trajectory"
        )
    assert "'trajectory'" in str(refused.value)


# -- tracked: PyORBIT3 -----------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_the_orbit_response_rows_are_the_bpm_planes_each_corrector_steers() -> None:
    answer = plugin.response_matrix(
        str(DECK), _wiring(), _model()["settings"], [HC1, VC1], {HC1: 1e-4, VC1: 1e-4}
    )

    assert answer.columns == [HC1, VC1]
    assert not answer.unsolved
    rows = {name: i for i, name in enumerate(answer.rows)}
    for bpm in BPMS:
        x, y = rows[f"LN:{bpm}:POSITION:X"], rows[f"LN:{bpm}:POSITION:Y"]
        # Each corrector steers its own plane and leaves the other alone.
        assert abs(answer.matrix[x][0]) > 1e-6
        assert abs(answer.matrix[y][1]) > 1e-6
        assert abs(answer.matrix[x][1]) < 1e-3 * abs(answer.matrix[y][1])
        assert abs(answer.matrix[y][0]) < 1e-3 * abs(answer.matrix[x][0])


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict]:
    """The fixture built in a scaffolded root: the root, its facility tree, the document."""
    from osprey_facility.build import build_facility

    root = tmp_path_factory.mktemp("pyorbit-machine")
    facility_dir = root / repo_layout.entry("facility").path
    shutil.copytree(FIXTURE, facility_dir)
    document = build_facility(
        facility_dir, project_name="pyorbit-machine", extra_checks=FRAMEWORK_CHECKS
    )
    return root, facility_dir, document


def test_the_built_bpms_carry_their_deck_s(built: tuple[Path, Path, dict]) -> None:
    _, _, document = built
    devices = {device["id"]: device for device in document["devices"]}

    for bpm, s in BPM_S.items():
        device = devices[f"LN/{bpm}"]
        assert device["model"] == MODEL
        assert device["s"] == pytest.approx(s), bpm
        assert device["length"] == pytest.approx(0.0), bpm


@pytest.fixture(scope="module")
def view_dir(built: tuple[Path, Path, dict]) -> Path:
    from osprey.facility.views.outputs import render_facility_outputs
    from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG

    root, facility_dir, document = built
    render_dir = root / "build"
    render_dir.mkdir(parents=True)
    render_facility_outputs(
        render_dir, document, IN_PROCESS_RENDER_CONFIG, facility_dir, omitted_reported=set()
    )
    return render_dir / "data" / "simulator"


@pytest.fixture
def served(view_dir: Path, orbit, monkeypatch: pytest.MonkeyPatch) -> Composite:  # noqa: ARG001
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)
    return Composite(view_dir, clock=lambda: T0, evolve=True, model_log=False)


def _read(served: Composite, names: list[str]) -> dict[str, float]:
    return {name: float(value) for name, value in served.get(names).items()}


def test_a_corrector_write_moves_every_downstream_monitor(served: Composite) -> None:
    monitors = [f"LN:{bpm}:POSITION:X" for bpm in BPMS]
    before = _read(served, monitors)

    served.set({HC1: 1e-3})

    after = _read(served, [*monitors, "LN:HC1:FIELD:RB"])
    assert after["LN:HC1:FIELD:RB"] == pytest.approx(1e-3)
    for name in monitors:
        assert abs(after[name] - before[name]) > 1e-5, name


def test_the_served_waveforms_read_the_line_after_the_track(served: Composite) -> None:
    values = served.get(list(OUTPUTS))

    s = [float(v) for v in values[S]]
    assert s == pytest.approx([3.0 * i / (SAMPLES - 1) for i in range(SAMPLES)])
    energy = [float(v) for v in values["LN:BEAM:ENERGY"]]
    assert len(energy) == SAMPLES
    # The cavity at s 1.0 m to 1.2 m changes the energy; upstream it is the injected 2.5 MeV.
    assert energy[0] == pytest.approx(2.5, rel=1e-2)
    assert abs(energy[-1] - energy[0]) > 1e-4
    for plane in "XYZ":
        size = [float(v) for v in values[f"LN:BEAM:SIZE:{plane}"]]
        assert len(size) == SAMPLES
        assert all(v > 0.0 for v in size), plane


def test_the_served_phase_advance_is_nan_where_the_pair_straddles(served: Composite) -> None:
    advances = _read(served, [f"LN:{bpm}:PHASE:ADVANCE" for bpm in BPMS])

    # BPM1 has no BPM upstream; BPM3 reads at 700 MHz, BPM2 upstream of it at 350 MHz.
    assert math.isnan(advances["LN:BPM1:PHASE:ADVANCE"])
    assert math.isfinite(advances["LN:BPM2:PHASE:ADVANCE"])
    assert math.isnan(advances["LN:BPM3:PHASE:ADVANCE"])


def test_a_cavity_phase_write_moves_the_downstream_phase_only(served: Composite) -> None:
    phases = [f"LN:{bpm}:PHASE" for bpm in BPMS]
    before = _read(served, [*phases, "LN:CAV1:PHASE:RB"])

    served.set({PHASE: before["LN:CAV1:PHASE:RB"] + 20.0})

    after = _read(served, phases)
    # BPM1 is upstream of the cavity: its reading is the same track.
    assert after["LN:BPM1:PHASE"] == before["LN:BPM1:PHASE"]
    for name in ("LN:BPM2:PHASE", "LN:BPM3:PHASE"):
        moved = (after[name] - before[name] + 180.0) % 360.0 - 180.0
        assert abs(moved) > 1e-3, name
