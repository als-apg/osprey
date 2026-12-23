"""The orbit response matrix: the wired monitors' response to stepped correctors.

Tests that solve take the ``dt4acc_lib`` fixture and skip where the library is
absent. The refusals of a request are raised before anything is solved and
need no library.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest

from osprey_dt4acc import engine
from osprey_dt4acc.deck import load_deck
from osprey_dt4acc.model import RequestRefused
from osprey_dt4acc.response import ResponseMatrix, response_matrix
from osprey_dt4acc_tests._harness.ring import (
    HORIZONTAL_CORRECTORS,
    MONITORS,
    QUAD_K,
    VERTICAL_CORRECTORS,
    save_deck,
    synthetic_ring,
)
from osprey_facility.errors import FacilityBuildError

HCM, HCM_RB = "SR:HCM01:SP", "SR:HCM01:RB"
VCM = "SR:VCM03:SP"
QF = "SR:QF01:SP"
TUNE_X = "SR:TUNE:X"
BPMS_X = tuple(f"SR:BPM{n + 1:02d}:X" for n in range(len(MONITORS)))
BPMS_Y = tuple(f"SR:BPM{n + 1:02d}:Y" for n in range(len(MONITORS)))

#: The horizontal corrector's hardware unit is the microradian.
HCM_GAIN = 1e-6
#: The horizontal monitors read millimetres.
BPM_X_GAIN = 1e-3
#: The kicks the deck holds, in rad: the step is taken about them, not about zero.
HCM_HELD, VCM_HELD = 1.0e-5, -5.0e-6
#: Each corrector's full step in its hardware unit: 20 urad, and 2e-5 rad.
STEPS = {HCM: 20.0, VCM: 2.0e-5}

#: Marks a test that solves: it skips where dt4acc-lib is absent.
needs_lib = pytest.mark.usefixtures("dt4acc_lib")


def record(
    address: str,
    engine_block: dict[str, Any],
    *,
    element: str | None = None,
    write: bool = False,
    gain: float | None = None,
) -> dict[str, Any]:
    """One wiring record as the facility build hands it over."""
    wired: dict[str, Any] = {
        "id": f"wire-{address}",
        "inputs" if write else "reads": [{"address": address}],
        "element": element,
        "direction": "write" if write else "read",
        "engine": engine_block,
    }
    if gain is not None:
        wired["calibration"] = {"curve": {"linear": {"gain": gain, "offset": 0.0}}}
    return wired


def wiring() -> list[dict[str, Any]]:
    """Two correctors, a readback, a quadrupole, a tune and every monitor, y wired before x."""
    records = [
        record(
            HCM,
            {"property": "x_kick"},
            element=HORIZONTAL_CORRECTORS[0],
            write=True,
            gain=HCM_GAIN,
        ),
        record(HCM_RB, {"property": "x_kick"}, element=HORIZONTAL_CORRECTORS[0]),
        record(VCM, {"property": "y_kick"}, element=VERTICAL_CORRECTORS[2], write=True),
        record(QF, {"property": "main_strength"}, element="QF_01", write=True),
        record(TUNE_X, {"result": "tune", "axis": "x"}),
    ]
    for monitor, x, y in reversed(list(zip(MONITORS, BPMS_X, BPMS_Y, strict=True))):
        records.append(record(y, {"result": "orbit", "axis": "y"}, element=monitor))
        records.append(
            record(x, {"result": "orbit", "axis": "x"}, element=monitor, gain=BPM_X_GAIN)
        )
    return records


def held_ring() -> at.Lattice:
    """The harness ring with both correctors holding a kick."""
    ring = synthetic_ring()
    (hcm,) = ring[HORIZONTAL_CORRECTORS[0]]
    hcm.KickAngle = np.array([HCM_HELD, 0.0])
    (vcm,) = ring[VERTICAL_CORRECTORS[2]]
    vcm.KickAngle = np.array([0.0, VCM_HELD])
    return ring


@pytest.fixture
def deck(tmp_path: Path) -> Path:
    """The harness ring, both correctors holding a kick, saved as a deck."""
    return save_deck(held_ring(), tmp_path / "ring.json")


def plain_orbit(deck: Path, corrector: str, plane: int, kick: float) -> np.ndarray:
    """The closed orbit at every monitor, ``x`` then ``y``, solved with pyAT alone."""
    ring = at.load_lattice(str(deck))
    (element,) = ring[corrector]
    angle = np.array(element.KickAngle, dtype=float)
    angle[plane] = kick
    element.KickAngle = angle
    monitors = [index for index, element in enumerate(ring) if element.FamName in MONITORS]
    _, _, data = ring.get_optics(refpts=monitors)
    orbit = data["closed_orbit"]
    return np.concatenate([orbit[:, 0], orbit[:, 2]])


def plain_column(deck: Path, corrector: str, plane: int, held: float, width: float) -> np.ndarray:
    """The central difference ``(plus - minus) / width``, rows ``x`` then ``y`` per monitor."""
    plus = plain_orbit(deck, corrector, plane, held + 0.5 * width)
    minus = plain_orbit(deck, corrector, plane, held - 0.5 * width)
    return np.asarray((plus - minus) / width, dtype=np.float64)


def by_row(answer: ResponseMatrix) -> dict[str, np.ndarray]:
    return {row: answer.matrix[number] for number, row in enumerate(answer.rows)}


# -- refusals, before anything is solved ----------------------------------------------


NOT_A_CORRECTOR = "is not a wired corrector setpoint"
NOT_A_STEP = "give a finite non-zero step"


@pytest.mark.parametrize(
    ("correctors", "step", "says"),
    [
        pytest.param(["SR:NOT:WIRED"], {"SR:NOT:WIRED": 1.0}, NOT_A_CORRECTOR, id="not-wired"),
        pytest.param([HCM_RB], {HCM_RB: 1.0}, NOT_A_CORRECTOR, id="a-readback"),
        pytest.param([QF], {QF: 1.0}, NOT_A_CORRECTOR, id="a-strength-setpoint"),
        pytest.param([BPMS_X[0]], {BPMS_X[0]: 1.0}, NOT_A_CORRECTOR, id="a-monitor"),
        pytest.param([TUNE_X], {TUNE_X: 1.0}, NOT_A_CORRECTOR, id="a-tune"),
        pytest.param([HCM, VCM, HCM], STEPS, "is named twice", id="named-twice"),
        pytest.param([HCM], {}, NOT_A_STEP, id="step-missing"),
        pytest.param([HCM], {HCM: 0.0}, NOT_A_STEP, id="step-zero"),
        pytest.param([HCM], {HCM: math.nan}, NOT_A_STEP, id="step-nan"),
        pytest.param([HCM], {HCM: math.inf}, NOT_A_STEP, id="step-inf"),
        pytest.param([HCM], {HCM: "wide"}, NOT_A_STEP, id="step-not-a-number"),
    ],
)
def test_a_request_the_engine_cannot_step_is_refused(
    deck: Path, correctors: list[str], step: dict[str, Any], says: str
) -> None:
    with pytest.raises(RequestRefused, match=f"corrector {correctors[0]} .*{says}"):
        response_matrix(deck, wiring(), None, correctors, step)


@pytest.mark.parametrize("kind", ["trajectory", "Orbit", ""])
def test_a_kind_other_than_orbit_is_refused(deck: Path, kind: str) -> None:
    with pytest.raises(RequestRefused, match=f"response kind {kind!r} is not one"):
        response_matrix(deck, wiring(), None, [HCM], STEPS, kind=kind)


def test_refusals_are_the_engines_refusal_errors() -> None:
    assert issubclass(RequestRefused, engine.REFUSAL_ERRORS)


def test_settings_are_refused_as_the_engine_takes_none(deck: Path) -> None:
    with pytest.raises(FacilityBuildError) as stop:
        response_matrix(deck, wiring(), {"dt4acc": {"tol": 1}}, [HCM], STEPS)

    assert stop.value.kind == "engine-invalid"
    assert "takes no settings" in str(stop.value)


def test_the_engine_exports_the_response_matrix() -> None:
    assert engine.response_matrix is response_matrix
    assert engine.ResponseMatrix is ResponseMatrix
    assert {"ResponseMatrix", "response_matrix"} <= set(engine.__all__)


def test_the_answer_is_frozen() -> None:
    answer = ResponseMatrix(
        rows=[], columns=[], matrix=np.empty((0, 0)), unsolved={}, row_positions=[]
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        answer.rows = ["x"]  # type: ignore[misc]


# -- the matrix ----------------------------------------------------------------------


@needs_lib
def test_the_matrix_equals_a_central_difference_with_plain_pyat(deck: Path) -> None:
    answer = response_matrix(deck, wiring(), None, [HCM, VCM], STEPS)

    assert answer.columns == [HCM, VCM]
    assert answer.unsolved == {}
    assert answer.matrix.shape == (2 * len(MONITORS), 2)
    rows = by_row(answer)
    x_rows = [rows[name] for name in BPMS_X]
    y_rows = [rows[name] for name in BPMS_Y]
    # Hardware per hardware: monitor x in mm, monitor y in m; HCM in urad, VCM in rad.
    for column, corrector, plane, held, gain, width in (
        (0, HORIZONTAL_CORRECTORS[0], 0, HCM_HELD, HCM_GAIN, STEPS[HCM]),
        (1, VERTICAL_CORRECTORS[2], 1, VCM_HELD, 1.0, STEPS[VCM]),
    ):
        # pyAT's metres per radian, times the corrector's radians per hardware unit.
        expected = plain_column(deck, corrector, plane, held, width * gain)
        scale = gain
        expected_x = expected[: len(MONITORS)] / BPM_X_GAIN * scale
        expected_y = expected[len(MONITORS) :] * scale
        largest = float(np.max(np.abs(np.concatenate([expected_x, expected_y]))))
        assert largest > 0.0
        got_x = np.array([row[column] for row in x_rows])
        got_y = np.array([row[column] for row in y_rows])
        np.testing.assert_allclose(got_x, expected_x, rtol=1e-6, atol=1e-9 * largest)
        np.testing.assert_allclose(got_y, expected_y, rtol=1e-6, atol=1e-9 * largest)


@needs_lib
def test_each_corrector_moves_its_own_plane(deck: Path) -> None:
    answer = response_matrix(deck, wiring(), None, [HCM, VCM], STEPS)
    rows = by_row(answer)

    horizontal = np.array([rows[name][0] for name in BPMS_X])
    vertical = np.array([rows[name][1] for name in BPMS_Y])

    assert np.max(np.abs(horizontal)) > 0.0
    assert np.max(np.abs(vertical)) > 0.0


@needs_lib
def test_rows_and_columns_line_up_with_their_positions(deck: Path) -> None:
    loaded = load_deck(deck)
    answer = response_matrix(deck, wiring(), None, [VCM, HCM], STEPS)

    expected_rows = [name for pair in zip(BPMS_X, BPMS_Y, strict=True) for name in pair]
    assert answer.rows == expected_rows
    monitor_places = [loaded.indices[monitor][0] for monitor in MONITORS]
    assert answer.row_positions == [place for place in monitor_places for _ in range(2)]
    assert answer.columns == [VCM, HCM]
    assert answer.column_positions == [
        loaded.indices[VERTICAL_CORRECTORS[2]][0],
        loaded.indices[HORIZONTAL_CORRECTORS[0]][0],
    ]
    assert answer.matrix.shape == (len(answer.rows), len(answer.columns))


@needs_lib
def test_the_order_asked_is_the_column_order(deck: Path) -> None:
    forward = response_matrix(deck, wiring(), None, [HCM, VCM], STEPS)
    backward = response_matrix(deck, wiring(), None, [VCM, HCM], STEPS)

    np.testing.assert_allclose(forward.matrix, backward.matrix[:, ::-1], rtol=1e-9, atol=0.0)


@needs_lib
def test_an_unstable_deck_reports_every_corrector_unsolved(tmp_path: Path) -> None:
    ring = synthetic_ring()
    for quadrupole in ring["QF_*"]:
        quadrupole.K = 5 * QUAD_K
    deck = save_deck(ring, tmp_path / "unstable.json")

    answer = response_matrix(deck, wiring(), None, [HCM, VCM], STEPS)

    assert answer.columns == []
    assert answer.column_positions == []
    assert answer.matrix.shape == (2 * len(MONITORS), 0)
    assert list(answer.unsolved) == [HCM, VCM]
    for corrector, text in answer.unsolved.items():
        assert "no closed orbit" in text
        assert text.endswith(f"(while stepping {corrector})")


@needs_lib
def test_the_callers_cached_deck_is_unchanged(deck: Path) -> None:
    loaded = load_deck(deck)
    pristine = copy.deepcopy(loaded.lattice)

    response_matrix(deck, wiring(), None, [HCM, VCM], STEPS)

    assert load_deck(deck) is loaded
    for kept, written in zip(pristine, loaded.lattice, strict=True):
        assert kept.equals(written)


@needs_lib
def test_a_wiring_without_monitors_has_no_rows(deck: Path) -> None:
    records = [entry for entry in wiring() if entry["engine"].get("result") != "orbit"]

    answer = response_matrix(deck, records, None, [HCM], STEPS)

    assert answer.rows == []
    assert answer.row_positions == []
    assert answer.columns == [HCM]
    assert answer.matrix.shape == (0, 1)
