"""Gate A: the engine against the Open XAL reference runs, up to the first field-map cavity.

The path is the deck's ``MEBT`` and ``DTL`` sequences, which end before the first
field-map cavity. Each run starts from the beam its ``probe.N.xml`` states and is
compared row by row with its ``tracewin.N.out`` on the deck's s axis.

Method. The reference is a linear envelope run without apertures, so the engine
is compared with it in the envelope-equivalent regime (``conftest.py`` holds
it): the bunch is a waterbag -- the reference's envelope space charge is that
of the uniform beam of the same rms -- with the probe's Twiss alpha and beta,
its centroid, and its rms emittances multiplied by ``ENVELOPE_SCALE``; the current is multiplied by
``ENVELOPE_SCALE ** 1.5``, which keeps the rms envelope equation of a bunched
beam unchanged; the lattice's apertures are opened and no particle may be
lost; and the engine's rms sizes are divided by ``sqrt(ENVELOPE_SCALE)`` before
they are compared. Energies, centroids and phases are compared as tracked.
What the particle beam of the probe's full emittance does in the deck's
apertures and the RF's non-linear range is outside this gate: the reference
does not state it. The criteria:

* energy within 1e-3 relative at every reference row, on every run -- the
  engine's energy at the most downstream element exit at or upstream of the
  row, so a row at a zero-length gap meets the downstream side of the step;
* rms SizeX, SizeY and SizeP within 10 % relative on runs 0 (0 mA) and 8
  (62.5 mA), at every row an element exit lies at;
* BPM x and y within 10 % of the reference centroid or 0.01 mm, whichever is
  larger, on the offset runs 5 and 6, the reference interpolated at each BPM's s;
* the phase advance between neighbouring BPMs, at the BPM's own frequency,
  within 2e-3 relative of the one the reference energy profile's time of flight
  implies, on every run.

Every test reports its worst row in the "acceptance worst rows" summary. A band
here is the acceptance criterion itself: a miss is ruled on by the owner, never
met by widening it.

PyORBIT3 is installed only in the package test image
(``packages/osprey-pyorbit/tests/image/run.sh``); everywhere else the module skips.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("orbit", reason="PyORBIT3 is installed only in the package test image")

#: Gate A's path: the sequences that end before the first field-map cavity.
GATE_A_PATH = ("MEBT", "DTL")

#: The tracking fidelity of every Gate A run: enough macro-particles that an rms
#: size carries well under 1 % sampling noise and a centroid well under the
#: BPM floor, and the 3D space-charge grid on the run that carries a current.
#: The bunch is the envelope-equivalent one, ``conftest.ENVELOPE_DISTRIBUTION``.
PARTICLES = 10_000
SPACE_CHARGE = "fft3d"

#: The bands of the acceptance criteria.
ENERGY_BAND = 1e-3
SIZE_BAND = 0.10
BPM_BAND = 0.10
BPM_FLOOR_MM = 0.01
PHASE_ADVANCE_BAND = 2e-3

ALL_RUNS = (0, 5, 6, 8)
SIZE_RUNS = (0, 8)
OFFSET_RUNS = (5, 6)


def _judge(acceptance: SimpleNamespace, request: pytest.FixtureRequest, rows: list) -> None:
    row = acceptance.report(request, rows)
    assert row.error <= 1.0, f"the worst row misses its band: {row.line()}"


def _tracked(acceptance: SimpleNamespace, run: int):
    return acceptance.track(
        run, GATE_A_PATH, PARTICLES, SPACE_CHARGE, acceptance.envelope_distribution
    )


@pytest.mark.parametrize("run", ALL_RUNS)
def test_energy_meets_the_reference_at_every_row(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int
) -> None:
    rows = acceptance.energy_rows(_tracked(acceptance, run), ENERGY_BAND)
    _judge(acceptance, request, rows)


@pytest.mark.parametrize("quantity", ["SizeX", "SizeY", "SizeP"])
@pytest.mark.parametrize("run", SIZE_RUNS)
def test_rms_size_meets_the_reference(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int, quantity: str
) -> None:
    rows = acceptance.size_rows(_tracked(acceptance, run), quantity, SIZE_BAND)
    _judge(acceptance, request, rows)


@pytest.mark.parametrize("plane", ["x", "y"])
@pytest.mark.parametrize("run", OFFSET_RUNS)
def test_bpm_position_meets_the_offset_reference(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int, plane: str
) -> None:
    rows = acceptance.bpm_rows(_tracked(acceptance, run), plane, BPM_BAND, BPM_FLOOR_MM)
    assert len(rows) >= 2, "the path holds fewer than two BPMs"
    _judge(acceptance, request, rows)


@pytest.mark.parametrize("run", ALL_RUNS)
def test_bpm_phase_advance_meets_the_reference_flight_time(
    acceptance: SimpleNamespace, request: pytest.FixtureRequest, run: int
) -> None:
    rows = acceptance.phase_advance_rows(_tracked(acceptance, run), PHASE_ADVANCE_BAND)
    assert rows, "the path holds fewer than two BPMs"
    _judge(acceptance, request, rows)
