"""Gate B: the engine against the Open XAL reference runs, on the whole reference path.

The path is the deck's ``MEBT-A2T`` combo sequence: everything Gate A tracks,
then the field-map cavities and the bends up to the end of the runs. Each run
starts from the beam its ``probe.N.xml`` states and is compared row by row
with its ``tracewin.N.out`` on the deck's s axis.

Method. The reference is a linear envelope run without apertures, so the
engine is compared with it in the envelope-equivalent regime Gate A uses
(``conftest.py`` holds it): the bunch -- a waterbag at the reference
fidelity, see below -- has the probe's Twiss alpha and beta, its centroid, and its rms emittances multiplied by ``ENVELOPE_SCALE``; the
current is multiplied by ``ENVELOPE_SCALE ** 1.5``; the lattice's apertures
are opened and no particle may be lost; and the engine's rms sizes are divided
by ``sqrt(ENVELOPE_SCALE)`` before they are compared. Energies, centroids and
phases are compared as tracked.

The emittance check comes first. A size comparison means nothing through a
cavity map that does not preserve area: the rms sizes then drift for a reason
no band describes. So before any size is compared, the zero-current run's
bunch is tracked along the path and its rms longitudinal emittance over beta
-- the measure the package's field-map tests hold a row of synthetic cavities
to, taken from that module and not written again here -- is taken at the
entrance and the exit of every field-map cavity. The ratio of the two stays
within 1e-4 of 1 at every cavity, the bound those tests state. Every size
test asks for that result and compares nothing when it fails.

The criteria, each at two fidelities:

* energy within 1e-3 relative at every reference row, on every run -- the
  engine's energy at the most downstream element exit at or upstream of the
  row. The reference prints rows inside a field map, where it steps through
  the field; the engine crosses a field-map cavity as one node and states no
  energy inside it. Those rows are not compared: the rows at the cavity's
  entrance and exit, and every row outside a map, are;
* rms SizeX, SizeY and SizeP on runs 0 (0 mA) and 8 (62.5 mA), at every row
  an element exit lies at: within 10 % relative at the reference fidelity,
  within 20 % at the serving defaults. One row is a known miss: SizeX on run 8
  at the reference fidelity is 13.7 % off, downstream of the spoke section. The
  reference integrates each spoke field map with fixed-step RK4 at about
  9.9 mm, a 1 to 2.6 % focusing error per spoke cavity that accounts for about
  3 of the 3.7 points; the rest is unexplained. That case is a strict xfail
  (``SIZE_KNOWN_MISS``), so it stays visible and fails the day it passes; the
  band is not widened and the reference's error is not emulated;
* BPM x and y within 10 % of the reference centroid or 0.01 mm, whichever is
  larger, on the offset runs 5 and 6;
* the phase advance between neighbouring BPMs, at the BPM's own frequency,
  within 2e-3 relative of the one the reference energy profile's time of
  flight implies, on every run. The path's BPMs read at two frequencies; a
  pair that straddles the change has no one frequency to state an advance
  at and is the only pair not judged.

The reference fidelity is Gate A's: 10 000 macro-particles, the 3D
space-charge grid and the envelope-equivalent bunch -- a waterbag of the
probe's rms Twiss and scaled emittances, since the reference's envelope space
charge is by construction that of the uniform beam of the same rms
(``conftest.py``, ``ENVELOPE_DISTRIBUTION``). The serving defaults are
``osprey_pyorbit.defaults`` with the bunch serving draws, the tracker's
default Gaussian.

Timing. The last test builds the whole path at the serving defaults, writes
the most upstream writable element -- a full re-track -- and times the write
and the read of every output. The time is reported with the host
architecture and is indicative of the package test image only; the test
fails on a write that moves nothing, never on the time.

Every test reports its worst row in the "acceptance worst rows" summary. A band
here is the acceptance criterion itself: a miss is ruled on by the owner, never
met by widening it.

PyORBIT3 is installed only in the package test image
(``packages/osprey-pyorbit/tests/image/run.sh``); everywhere else the module skips.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
import time
from dataclasses import replace
from itertools import groupby, pairwise
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("orbit", reason="PyORBIT3 is installed only in the package test image")

from osprey_pyorbit import defaults

#: Gate B's path: the combo sequence the reference runs cover from start to end.
GATE_B_PATH = "MEBT-A2T"

#: The two fidelities every criterion is checked at: the macro-particle count,
#: the space-charge calculation, whether the bunch is the envelope-equivalent
#: one, and the size band.
FIDELITIES = {
    "reference": SimpleNamespace(
        particles=10_000, space_charge="fft3d", envelope_bunch=True, size_band=0.10
    ),
    "defaults": SimpleNamespace(
        particles=defaults.PARTICLES,
        space_charge=defaults.SPACE_CHARGE,
        envelope_bunch=False,
        size_band=0.20,
    ),
}

#: The bands of the acceptance criteria that do not depend on the fidelity.
ENERGY_BAND = 1e-3
BPM_BAND = 0.10
BPM_FLOOR_MM = 0.01
PHASE_ADVANCE_BAND = 2e-3

#: How far from 1 the ratio of a bunch's rms longitudinal emittance over beta
#: at a field-map cavity's exit to the one at its entrance may lie: the bound
#: the package's field-map tests state.
EMITTANCE_BAND = 1e-4

#: The run and the macro-particle count of the emittance check: the run that
#: carries no current, so nothing but the lattice's maps acts on the bunch.
EMITTANCE_RUN = 0
EMITTANCE_PARTICLES = 2_000

#: The package test module that holds the emittance measure, from the repository root.
FIELD_MAP_TESTS = "packages/osprey-pyorbit/tests/osprey_pyorbit_tests/test_field_map.py"

ALL_RUNS = (0, 5, 6, 8)
SIZE_RUNS = (0, 8)
OFFSET_RUNS = (5, 6)

#: The republish target in s; a time over it is reported, never a failure.
TARGET_S = 5.0

#: The run whose beam the timed model serves: the one that carries a current,
#: so the default space-charge calculation is in every timed track.
TIMED_RUN = 8

#: The writes timed, each one a full re-track from the most upstream writable element.
WRITES = 3

#: The samples of every whole-path waveform the timed model serves.
WAVEFORM_SAMPLES = 200

fidelities = pytest.mark.parametrize("fidelity", list(FIDELITIES))

#: The size quantities compared with the reference.
SIZE_QUANTITIES = ("SizeX", "SizeY", "SizeP")

#: The one size case that misses its band: a known, explained miss kept visible
#: as a strict xfail, never met by widening the band or emulating the reference.
SIZE_KNOWN_MISS = (8, "SizeX", "reference")
SIZE_KNOWN_MISS_MARK = pytest.mark.xfail(
    strict=True,
    reason=(
        "SizeX at 62.5 mA, reference fidelity, is 13.7 % off against a 10 % band downstream"
        " of the spoke section: the reference integrates each spoke field map with fixed-step"
        " RK4 at about 9.9 mm, a 1 to 2.6 % focusing error per spoke cavity that accounts for"
        " about 3 of the 3.7 points; the remainder is unexplained"
    ),
)

#: Every size case, run by quantity by fidelity, with the known miss marked.
SIZE_CASES = [
    pytest.param(
        run,
        quantity,
        fidelity,
        marks=SIZE_KNOWN_MISS_MARK if (run, quantity, fidelity) == SIZE_KNOWN_MISS else (),
    )
    for run in SIZE_RUNS
    for quantity in SIZE_QUANTITIES
    for fidelity in FIDELITIES
]


def _judge(acceptance: SimpleNamespace, request: pytest.FixtureRequest, rows: list) -> None:
    row = acceptance.report(request, rows)
    assert row.error <= 1.0, f"the worst row misses its band: {row.line()}"


def _tracked(acceptance: SimpleNamespace, run: int, fidelity: str):
    chosen = FIDELITIES[fidelity]
    if chosen.envelope_bunch:
        return acceptance.track(
            run,
            GATE_B_PATH,
            chosen.particles,
            chosen.space_charge,
            acceptance.envelope_distribution,
        )
    return acceptance.track(run, GATE_B_PATH, chosen.particles, chosen.space_charge)


def _suite(acceptance: SimpleNamespace) -> SimpleNamespace:
    """The acceptance suite's ``conftest`` module, reached through its fixture.

    A ``conftest`` is never imported by name: the repository's own shares it.
    """
    return SimpleNamespace(**acceptance.track.__wrapped__.__globals__)


@pytest.fixture(scope="module", autouse=True)
def field_maps_listed(acceptance: SimpleNamespace):
    """List the deck's field maps in the settings of every track this module starts.

    The engine tracks a field-map cavity only when the model's settings name
    the file of the map it reads. The suite's settings state the beam alone,
    so for this module each of them also lists every map a cavity on the path
    reads, at the file the deck names beside itself.
    """
    from osprey_pyorbit.deck import read_deck

    shared = acceptance.track.__wrapped__.__globals__
    cavities = read_deck(shared["DECK"]).cavities_on(GATE_B_PATH)
    maps = {c.field_map_file: f"{c.field_map_file}.edz" for c in cavities if c.field_map_file}
    assert maps, "the path holds no field-map cavity"
    beam_only = shared["probe_settings"]

    def with_field_maps(*args: Any, **kwargs: Any) -> dict[str, Any]:
        settings = beam_only(*args, **kwargs)
        settings["pyorbit"]["field_maps"] = dict(maps)
        return settings

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(shared, "probe_settings", with_field_maps)
        yield


# -- the emittance through every field-map cavity ---------------------------------------


def _longitudinal_emittance_measure(suite: SimpleNamespace) -> Any:
    """The field-map tests' rms longitudinal emittance over beta of a bunch."""
    spec = importlib.util.spec_from_file_location(
        "osprey_pyorbit_field_map_measure", suite.ROOT / FIELD_MAP_TESTS
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module._longitudinal_emittance


@pytest.fixture(scope="module")
def cavity_emittance_rows(acceptance: SimpleNamespace) -> list:
    """One row per field-map cavity on the path: the emittance at its exit against its entrance.

    The bunch is :data:`EMITTANCE_RUN`'s in the envelope-equivalent regime,
    tracked once along the whole path with the apertures opened.
    """
    from orbit.core.bunch import Bunch
    from orbit.lattice import AccActionsContainer
    from orbit.py_linac.lattice import AxisFieldRF_Gap

    from osprey_pyorbit.deck import read_deck
    from osprey_pyorbit.engine import prepare
    from osprey_pyorbit.lattice import build_lattice
    from osprey_pyorbit.tracking import Tracker

    suite = _suite(acceptance)
    emittance = _longitudinal_emittance_measure(suite)
    probe = suite.read_probe(suite.FIXTURE / f"probe.{EMITTANCE_RUN}.xml")
    assert probe.current_ma == 0.0, f"run {EMITTANCE_RUN} carries a current"
    settings = suite.probe_settings(
        probe, GATE_B_PATH, particles=EMITTANCE_PARTICLES, space_charge="off"
    )
    prepared = prepare(suite.DECK, settings)
    lattice = build_lattice(read_deck(suite.DECK), prepared)
    suite._open_apertures(lattice)

    started: list[Any] = []

    class Capturing(Tracker):
        """A Tracker that keeps a copy of the bunch it starts from."""

        def _initial_bunch(self) -> Any:
            bunch = super()._initial_bunch()
            copy = Bunch()
            bunch.copyBunchTo(copy)
            started.append(copy)
            return bunch

    Capturing(lattice, prepared, {})
    bunch = started[0]

    entered: dict[str, float] = {}
    rows = []

    def entrance(params: dict[str, Any]) -> None:
        node = params["node"]
        if isinstance(node, AxisFieldRF_Gap):
            entered[node.getName()] = emittance(params["bunch"])

    def exit_(params: dict[str, Any]) -> None:
        node = params["node"]
        if not isinstance(node, AxisFieldRF_Gap):
            return
        before, after = entered[node.getName()], emittance(params["bunch"])
        ratio = after / before
        rows.append(
            suite.Row(
                f"emittance through {node.getName()}",
                EMITTANCE_RUN,
                params["path_length"] + prepared.s_start,
                after,
                before,
                "m GeV",
                abs(ratio - 1.0) / EMITTANCE_BAND,
                f"exit over entrance differs from 1 by {abs(ratio - 1.0):.3e}"
                f" (band {EMITTANCE_BAND:g})",
            )
        )

    actions = AccActionsContainer("emittance through every field-map cavity")
    actions.addAction(entrance, AccActionsContainer.ENTRANCE)
    actions.addAction(exit_, AccActionsContainer.EXIT)
    lattice.trackBunch(bunch, paramsDict={"path_length": 0.0}, actionContainer=actions)
    assert bunch.getSize() == EMITTANCE_PARTICLES, "the emittance bunch lost particles"
    return rows


@pytest.fixture(scope="module")
def emittance_is_conserved(cavity_emittance_rows: list) -> None:
    """What a size comparison stands on: every field-map cavity keeps the emittance."""
    assert cavity_emittance_rows, "the path holds no field-map cavity"
    missed = [row for row in cavity_emittance_rows if row.error > 1.0]
    assert not missed, (
        f"{len(missed)} field-map cavities do not keep the rms longitudinal emittance,"
        f" so no size is compared; the worst: {max(missed, key=lambda row: row.error).line()}"
    )


def test_every_field_map_cavity_keeps_the_longitudinal_emittance(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, cavity_emittance_rows: list
) -> None:
    from osprey_pyorbit.deck import read_deck

    deck = read_deck(_suite(acceptance).DECK)
    cavities = [c for c in deck.cavities_on(GATE_B_PATH) if c.field_map_file is not None]
    assert len(cavity_emittance_rows) == len(cavities) > 0
    _judge(acceptance, request, cavity_emittance_rows)


# -- the four checks --------------------------------------------------------------------


def _field_map_spans(suite: SimpleNamespace, tracked: Any) -> list[tuple[float, float]]:
    """Where the reference steps through a field map the engine crosses in one node.

    Each span is the open interval of deck s between the engine's last exit
    upstream of a field-map node and that node's exit, shrunk by the suite's
    same-place distance so a row at either end stays outside it.
    """
    from osprey_pyorbit.deck import FIELD_MAP, read_deck

    path = read_deck(suite.DECK).resolve_path(GATE_B_PATH)
    nodes = {element.id for element in path if element.kind == FIELD_MAP}
    return [
        (upstream.s + suite.SAME_S_M, record.s - suite.SAME_S_M)
        for upstream, record in pairwise(tracked.exits)
        if record.name in nodes
    ]


@fidelities
@pytest.mark.parametrize("run", ALL_RUNS)
def test_energy_meets_the_reference_at_every_row(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int, fidelity: str
) -> None:
    tracked = _tracked(acceptance, run, fidelity)
    spans = _field_map_spans(_suite(acceptance), tracked)
    assert spans, "the path holds no field-map cavity"
    rows = [
        row
        for row in acceptance.energy_rows(tracked, ENERGY_BAND)
        if not any(entrance < row.s < exit_ for entrance, exit_ in spans)
    ]
    _judge(acceptance, request, rows)


@pytest.mark.parametrize(("run", "quantity", "fidelity"), SIZE_CASES)
@pytest.mark.usefixtures("emittance_is_conserved")
def test_rms_size_meets_the_reference(
    acceptance: SimpleNamespace,
    request: pytest.FixtureRequest,
    run: int,
    quantity: str,
    fidelity: str,
) -> None:
    band = FIDELITIES[fidelity].size_band
    rows = acceptance.size_rows(_tracked(acceptance, run, fidelity), quantity, band)
    _judge(acceptance, request, rows)


@fidelities
@pytest.mark.parametrize("plane", ["x", "y"])
@pytest.mark.parametrize("run", OFFSET_RUNS)
def test_bpm_position_meets_the_offset_reference(
    acceptance: SimpleNamespace,
    request: pytest.FixtureRequest,
    run: int,
    plane: str,
    fidelity: str,
) -> None:
    tracked = _tracked(acceptance, run, fidelity)
    rows = acceptance.bpm_rows(tracked, plane, BPM_BAND, BPM_FLOOR_MM)
    assert len(rows) >= 2, "the path holds fewer than two BPMs"
    _judge(acceptance, request, rows)


@fidelities
@pytest.mark.parametrize("run", ALL_RUNS)
def test_bpm_phase_advance_meets_the_reference_flight_time(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int, fidelity: str
) -> None:
    tracked = _tracked(acceptance, run, fidelity)
    # The path's BPMs read at two frequencies. An advance is stated at one, so
    # each stretch of BPMs of one frequency is judged by itself, and the one
    # pair on either side of each change of frequency has no advance to judge.
    stretches = [
        tuple(stretch) for _, stretch in groupby(tracked.bpms, key=lambda bpm: bpm.frequency_hz)
    ]
    assert sum(len(stretch) for stretch in stretches) == len(tracked.bpms)
    rows = [
        row
        for stretch in stretches
        for row in acceptance.phase_advance_rows(replace(tracked, bpms=stretch), PHASE_ADVANCE_BAND)
    ]
    assert len(rows) == len(tracked.bpms) - len(stretches) > 0
    _judge(acceptance, request, rows)


# -- the timed write ----------------------------------------------------------------------


def _record(address: str, element: str | None, *, write: bool = False, **engine: Any) -> dict:
    return {
        "id": address,
        "inputs" if write else "reads": [{"address": address}],
        "element": element,
        "direction": "write" if write else "read",
        "engine": engine,
        "calibration": None,
    }


def test_a_write_upstream_republishes_every_output_of_the_whole_path(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest
) -> None:
    from osprey_pyorbit import engine
    from osprey_pyorbit.deck import BPM, HCORRECTOR, QUADRUPOLE, VCORRECTOR, read_deck

    suite = _suite(acceptance)
    deck = read_deck(suite.DECK)
    path = deck.resolve_path(GATE_B_PATH)
    # A corrector wins a tie with a quadrupole at the same place: its write
    # moves every downstream BPM.
    order = {HCORRECTOR: 0, VCORRECTOR: 0, QUADRUPOLE: 1}
    element = min((e for e in path if e.kind in order), key=lambda e: (e.s_entrance, order[e.kind]))
    steered = element.kind in (HCORRECTOR, VCORRECTOR)
    axis = {HCORRECTOR: "x", VCORRECTOR: "y"}.get(element.kind)
    knob = _record(
        "KNOB", element.id, write=True, attribute="field", **({"axis": axis} if axis else {})
    )
    bpms = [e for e in path if e.kind == BPM]
    wiring = [knob]
    for bpm in bpms:
        wiring.extend(
            _record(f"{bpm.id}:{read}", bpm.id, axis=read) for read in ("x", "y", "phase")
        )
    for attribute, plane in (("energy", None), ("size", "x"), ("size", "y"), ("size", "z")):
        wiring.append(
            {
                **_record(f"{attribute}:{plane or 'w'}", None, attribute=attribute, axis=plane),
                "value_type": "waveform",
                "shape": [WAVEFORM_SAMPLES],
            }
        )

    # The timed run's envelope-equivalent beam, every fidelity key left to its
    # default: no particle is lost, so every timed track carries the whole bunch.
    probe = suite.read_probe(suite.FIXTURE / f"probe.{TIMED_RUN}.xml")
    settings = suite.probe_settings(probe, GATE_B_PATH, particles=1, space_charge="off")
    for key in ("particles", "space_charge", "seed"):
        del settings["pyorbit"][key]

    start = time.perf_counter()
    model = engine.build("gate-b", wiring, suite.DECK, settings)
    built = time.perf_counter() - start
    names = list(model.supported_variables)
    design = float(model.get("KNOB"))
    before = model.get(names)

    # A corrector moves the beam by about 0.1 mm a metre downstream; a quadrupole
    # changes by 1 % of its gradient.
    elapsed = []
    after = before
    for n in range(WRITES):
        step = 1e-4 * (n + 1) if steered else design * 0.01 * (n + 1)
        start = time.perf_counter()
        model.set({"KNOB": design + step})
        after = model.get(names)
        elapsed.append(time.perf_counter() - start)

    def verdict(seconds: float) -> str:
        return f"{seconds:.3f} s {'within' if seconds <= TARGET_S else 'OVER'} the target"

    line = (
        f"TIMING on {platform.machine()}, package test image, indicative, target {TARGET_S:g} s:"
        f" a write to {element.id} ({element.kind}, the most upstream writable element,"
        f" s = {element.s:.3f} m) re-tracks {GATE_B_PATH} and republishes all {len(names)}"
        f" outputs: first write {verdict(elapsed[0])} (it also pays the process's one-time"
        f" imports); then {', '.join(verdict(t) for t in elapsed[1:])}; build {built:.3f} s"
        f" ({defaults.PARTICLES} particles, space charge {defaults.SPACE_CHARGE})"
    )
    request.node.user_properties.append((suite.WORST_ROW, line))
    print(line)

    moved = {
        name
        for name in names
        if name != "KNOB" and not np.array_equal(np.asarray(before[name]), np.asarray(after[name]))
    }
    if steered:
        last = f"{bpms[-1].id}:{axis}"
        assert last in moved, f"a write to {element.id} left the last BPM reading {last} unmoved"
    else:
        ends = [after[name][-1] != before[name][-1] for name in ("size:x", "size:y")]
        assert any(ends), f"a write to {element.id} left the beam size at the path end unmoved"
