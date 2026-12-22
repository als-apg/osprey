"""The serving profile: the defaults the engine tracks with, against the Gate-A bands.

The values in ``osprey_pyorbit.defaults`` are the tracking fidelity a model is
served with unless its settings state otherwise. They were chosen by
measurement: the smallest macro-particle count and the cheapest space-charge
calculation that keep every Gate-A band on the Gate-A path (``MEBT`` and
``DTL``), the size band widened to 20 % for the served profile. Bands come
first and the 5 s republish target second: a time over the target is
reported, never traded for a band.

The measurement, on the Gate-A path in the envelope-equivalent regime
``conftest.py`` states, every band checked on every reference run, each
particle count tried on 40 seeds:

* ``space_charge: off`` misses the 62.5 mA run's sizes by about twice the
  20 % band at every particle count: that run needs space charge on;
* ``ellipse`` keeps every band; ``fft3d`` keeps them too, at tens of times
  the tracking cost, so ``ellipse`` is the default;
* with ``ellipse``, 100 particles miss the size band on 3 of 10 seeds and
  200 on 1 of 40; 500 hold on all 40 but their worst seed reaches 0.98 of
  the band, so the next seed may miss; 1000 hold on all 40 with the worst
  seed at 0.73 of it. 1000 is the default.

The energy, BPM and phase-advance rows do not depend on the particle count
in this regime; the sizes alone set it.

The served phase advance. :func:`test_the_served_bpm_phase_advance_meets_the_acceptance_rows`
builds the Gate-A path with each run's beam and the default fidelity, wires
``axis: phase_advance`` on every BPM, and judges each served advance against
the reference advance of the acceptance phase-advance row in the same band.

Timing. :func:`test_a_write_upstream_republishes_every_output` builds the
Gate-A path with the default profile, writes the most upstream writable
element -- a full re-track -- and times the write and the read of every
output, three times: the first write of a process also pays its one-time
imports, so it is reported apart from the writes after it. The times are
reported in the "acceptance worst rows" summary with the host architecture:
the package CI job's run gives the amd64 number, a local run on Apple
silicon the arm64 one. They are indicative of the package test image only;
the deployment image's timing is measured by the engine-package lane. The
test fails on a write that moves nothing, never on the time.

PyORBIT3 is installed only in the package test image
(``packages/osprey-pyorbit/tests/image/run.sh``); everywhere else the module skips.
"""

from __future__ import annotations

import inspect
import math
import platform
import sys
import time
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("orbit", reason="PyORBIT3 is installed only in the package test image")

from osprey_pyorbit import defaults

#: The Gate-A path: the sequences that end before the first field-map cavity.
GATE_A_PATH = ("MEBT", "DTL")

#: The bands the served profile keeps: Gate A's, with the size band at 20 %.
ENERGY_BAND = 1e-3
SIZE_BAND = 0.20
BPM_BAND = 0.10
BPM_FLOOR_MM = 0.01
PHASE_ADVANCE_BAND = 2e-3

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

#: The user property the summary prints, the one ``conftest.report`` stores under.
SUMMARY_KEY = "acceptance_worst_row"


def _judge(acceptance: SimpleNamespace, request: pytest.FixtureRequest, rows: list) -> None:
    row = acceptance.report(request, rows)
    assert row.error <= 1.0, f"the worst row misses its band: {row.line()}"


def _tracked(acceptance: SimpleNamespace, run: int):
    return acceptance.track(run, GATE_A_PATH, defaults.PARTICLES, defaults.SPACE_CHARGE)


def _suite(acceptance: SimpleNamespace) -> SimpleNamespace:
    """The acceptance suite's ``conftest`` module, reached through its fixture.

    A ``conftest`` is never imported by name: the repository's own shares it.
    """
    return SimpleNamespace(**acceptance.track.__wrapped__.__globals__)


def test_the_tracks_use_the_default_seed(acceptance: SimpleNamespace) -> None:
    signature = inspect.signature(_suite(acceptance).probe_settings)
    assert signature.parameters["seed"].default == defaults.SEED


@pytest.mark.parametrize("run", ALL_RUNS)
def test_default_energy_meets_the_reference_at_every_row(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int
) -> None:
    rows = acceptance.energy_rows(_tracked(acceptance, run), ENERGY_BAND)
    _judge(acceptance, request, rows)


@pytest.mark.parametrize("quantity", ["SizeX", "SizeY", "SizeP"])
@pytest.mark.parametrize("run", SIZE_RUNS)
def test_default_rms_size_meets_the_widened_band(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int, quantity: str
) -> None:
    rows = acceptance.size_rows(_tracked(acceptance, run), quantity, SIZE_BAND)
    _judge(acceptance, request, rows)


@pytest.mark.parametrize("plane", ["x", "y"])
@pytest.mark.parametrize("run", OFFSET_RUNS)
def test_default_bpm_position_meets_the_offset_reference(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int, plane: str
) -> None:
    rows = acceptance.bpm_rows(_tracked(acceptance, run), plane, BPM_BAND, BPM_FLOOR_MM)
    assert len(rows) >= 2, "the path holds fewer than two BPMs"
    _judge(acceptance, request, rows)


@pytest.mark.parametrize("run", ALL_RUNS)
def test_default_bpm_phase_advance_meets_the_reference_flight_time(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int
) -> None:
    rows = acceptance.phase_advance_rows(_tracked(acceptance, run), PHASE_ADVANCE_BAND)
    assert rows, "the path holds fewer than two BPMs"
    _judge(acceptance, request, rows)


# -- the served phase advance ------------------------------------------------------------


@pytest.mark.parametrize("run", ALL_RUNS)
def test_the_served_bpm_phase_advance_meets_the_acceptance_rows(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int
) -> None:
    """Each BPM's served ``axis: phase_advance`` against the reference advance of its row.

    The model is built with the run's envelope-equivalent beam and the default
    fidelity, every Gate-A BPM wired. The served advance is the unwrapped one, so
    no branch is chosen for it: it must be the reference advance itself.
    """
    from osprey_pyorbit import engine

    suite = _suite(acceptance)
    tracked = _tracked(acceptance, run)
    probe = suite.read_probe(suite.FIXTURE / f"probe.{run}.xml")
    settings = suite.probe_settings(
        probe, GATE_A_PATH, particles=defaults.PARTICLES, space_charge=defaults.SPACE_CHARGE
    )
    wiring = [_record(f"{bpm.id}:ADV", bpm.id, axis="phase_advance") for bpm in tracked.bpms]
    model = engine.build("serving", wiring, suite.DECK, settings)
    served = model.get([f"{bpm.id}:ADV" for bpm in tracked.bpms])
    assert math.isnan(served[f"{tracked.bpms[0].id}:ADV"]), "the first BPM has an upstream one"
    reference_rows = acceptance.phase_advance_rows(tracked, PHASE_ADVANCE_BAND)
    assert reference_rows, "the path holds fewer than two BPMs"
    rows = [
        suite.relative_row(
            f"served {row.quantity}",
            run,
            row.s,
            float(served[f"{downstream.id}:ADV"]),
            row.reference,
            row.unit,
            PHASE_ADVANCE_BAND,
        )
        for (_, downstream), row in zip(pairwise(tracked.bpms), reference_rows, strict=True)
    ]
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


def _most_upstream_writable(deck: Any) -> Any:
    """The writable element on the Gate-A path with the smallest entrance s.

    A corrector wins a tie with a quadrupole at the same place: its write moves
    every downstream BPM, which is what the timed write proves.
    """
    from osprey_pyorbit.deck import HCORRECTOR, QUADRUPOLE, VCORRECTOR

    order = {HCORRECTOR: 0, VCORRECTOR: 0, QUADRUPOLE: 1}
    writable = [e for e in deck.resolve_path(GATE_A_PATH) if e.kind in order]
    cavity = min(deck.cavities_on(GATE_A_PATH), key=lambda c: c.s)
    element = min(writable, key=lambda e: (e.s_entrance, order[e.kind]))
    assert element.s_entrance < cavity.s, "a cavity is the most upstream writable element"
    return element


def _timed_settings(suite: SimpleNamespace) -> dict[str, Any]:
    """:data:`TIMED_RUN`'s beam on the Gate-A path, every fidelity key left to its default.

    The beam is the envelope-equivalent one the acceptance tracks start from, so
    no particle is lost and every timed track carries the whole bunch.
    """
    probe = suite.read_probe(suite.FIXTURE / f"probe.{TIMED_RUN}.xml")
    settings = suite.probe_settings(probe, GATE_A_PATH, particles=1, space_charge="off")
    for key in ("particles", "space_charge", "seed"):
        del settings["pyorbit"][key]
    return settings


def test_a_write_upstream_republishes_every_output(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest
) -> None:
    from osprey_pyorbit import engine
    from osprey_pyorbit.deck import BPM, HCORRECTOR, VCORRECTOR, read_deck

    suite = _suite(acceptance)
    deck = read_deck(suite.DECK)
    element = _most_upstream_writable(deck)
    if element.kind in (HCORRECTOR, VCORRECTOR):
        axis = "x" if element.kind == HCORRECTOR else "y"
        knob = _record("KNOB", element.id, write=True, attribute="field", axis=axis)
    else:
        knob = _record("KNOB", element.id, write=True, attribute="field")
    bpms = [e for e in deck.resolve_path(GATE_A_PATH) if e.kind == BPM]
    wiring = [knob]
    for bpm in bpms:
        for read in ("x", "y", "phase"):
            wiring.append(_record(f"{bpm.id}:{read}", bpm.id, axis=read))
    for attribute, axis in (("energy", None), ("size", "x"), ("size", "y"), ("size", "z")):
        address = f"{attribute}:{axis or 'w'}"
        wiring.append(
            {
                **_record(address, None, attribute=attribute, axis=axis),
                "value_type": "waveform",
                "shape": [WAVEFORM_SAMPLES],
            }
        )

    start = time.perf_counter()
    model = engine.build("serving", wiring, suite.DECK, _timed_settings(suite))
    built = time.perf_counter() - start
    names = list(model.supported_variables)
    design = float(model.get("KNOB"))
    before = model.get(names)

    # A corrector moves the beam by about 0.1 mm a metre downstream; a quadrupole
    # changes by 1 % of its gradient.
    steps = [1e-4 * (n + 1) for n in range(WRITES)]
    if element.kind not in (HCORRECTOR, VCORRECTOR):
        steps = [design * 0.01 * (n + 1) for n in range(WRITES)]
    cold = "matplotlib.pyplot" not in sys.modules
    elapsed = []
    after = before
    for step in steps:
        start = time.perf_counter()
        model.set({"KNOB": design + step})
        after = model.get(names)
        elapsed.append(time.perf_counter() - start)
    # The first write of a process pays its one-time imports; name the one that dominates.
    first_cost = (
        " (it imported matplotlib.pyplot, which builds its font cache in a fresh image)"
        if cold and "matplotlib.pyplot" in sys.modules
        else ""
    )

    def verdict(seconds: float) -> str:
        return f"{seconds:.3f} s {'within' if seconds <= TARGET_S else 'OVER'} the target"

    line = (
        f"TIMING on {platform.machine()}, package test image, target {TARGET_S:g} s: a write to"
        f" {element.id} ({element.kind}, the most upstream writable element, s = {element.s:.3f} m)"
        f" re-tracks the path and republishes all {len(names)} outputs: first write"
        f" {verdict(elapsed[0])}{first_cost}; then"
        f" {', '.join(verdict(t) for t in elapsed[1:])}; build {built:.3f} s"
        f" ({defaults.PARTICLES} particles, space charge {defaults.SPACE_CHARGE})"
    )
    request.node.user_properties.append((SUMMARY_KEY, line))
    print(line)

    moved = {
        name
        for name in names
        if name != "KNOB" and not np.array_equal(np.asarray(before[name]), np.asarray(after[name]))
    }
    if element.kind in (HCORRECTOR, VCORRECTOR):
        last = f"{bpms[-1].id}:{axis}"
        assert last in moved, f"a write to {element.id} left the last BPM reading {last} unmoved"
    else:
        ends = {name: after[name][-1] != before[name][-1] for name in ("size:x", "size:y")}
        assert any(ends.values()), f"a write to {element.id} left the beam size at the path end"
