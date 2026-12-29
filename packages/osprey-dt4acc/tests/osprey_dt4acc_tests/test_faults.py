"""Element displacement errors: what the engine declares and what a seed does to the ring.

The declaration and every refusal happen before anything is solved and need no
library. Tests that solve take the ``dt4acc_lib`` fixture and skip where the
library is absent; they compare the served orbit with plain pyAT on the same
displaced deck.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest

from osprey_connectors.simulation.engines import record_addresses
from osprey_dt4acc import engine, errors
from osprey_dt4acc.deck import load_deck
from osprey_dt4acc.model import Dt4accModel, RequestRefused
from osprey_dt4acc_tests._harness.ring import (
    HORIZONTAL_CORRECTORS,
    MONITORS,
    save_deck,
    synthetic_ring,
)

MODEL = "SR"
QF, QF_RB = "SR:QF01:SP", "SR:QF01:RB"
QD_RB = "SR:QD01:RB"
HCM = "SR:HCM01:SP"
BPMS_X = tuple(f"SR:BPM{n + 1:02d}:X" for n in range(len(MONITORS)))
BPMS_Y = tuple(f"SR:BPM{n + 1:02d}:Y" for n in range(len(MONITORS)))

#: A displacement in metres: large enough to move the orbit by tens of micrometres.
SHIFT = 1e-4

#: Marks a test that solves: it skips where dt4acc-lib is absent.
needs_lib = pytest.mark.usefixtures("dt4acc_lib")


def record(
    address: str, engine_block: dict[str, Any], *, element: str | None, write: bool = False
) -> dict[str, Any]:
    """One wiring record as the facility build hands it over."""
    return {
        "id": f"wire-{address}",
        "inputs" if write else "reads": [{"address": address}],
        "element": element,
        "direction": "write" if write else "read",
        "engine": engine_block,
    }


def wiring() -> list[dict[str, Any]]:
    """A corrector, a quadrupole setpoint and readback, a readback-only quadrupole, monitors."""
    records = [
        record(HCM, {"property": "x_kick"}, element=HORIZONTAL_CORRECTORS[0], write=True),
        record(QF, {"property": "main_strength"}, element="QF_01", write=True),
        record(QF_RB, {"property": "main_strength"}, element="QF_01"),
        record(QD_RB, {"property": "main_strength"}, element="QD_01"),
    ]
    for monitor, x, y in zip(MONITORS, BPMS_X, BPMS_Y, strict=True):
        records.append(record(x, {"result": "orbit", "axis": "x"}, element=monitor))
        records.append(record(y, {"result": "orbit", "axis": "y"}, element=monitor))
    return records


def saved(tmp_path: Path, name: str = "ring.json", **shifts: tuple[Any, Any]) -> Path:
    """The harness ring as a deck; a keyword names an element and gives its ``(T1, T2)``."""
    ring = synthetic_ring()
    for element_name, (t1, t2) in shifts.items():
        (element,) = ring[element_name]
        element.T1 = np.asarray(t1, dtype=float)
        element.T2 = np.asarray(t2, dtype=float)
    return save_deck(ring, tmp_path / name)


@pytest.fixture
def deck(tmp_path: Path) -> Path:
    """The harness ring saved as a deck, every element aligned."""
    return saved(tmp_path)


def plain_orbit(deck: Path, **displacements: dict[str, float]) -> np.ndarray:
    """The closed orbit (x then y) at every monitor with pyAT alone, after displacing elements.

    A keyword names an element; its value is ``{"dx": ..., "dy": ...}`` in metres.
    """
    ring = at.load_lattice(str(deck))
    for name, offsets in displacements.items():
        (element,) = ring[name]
        at.shift_elem(element, dx=offsets.get("dx"), dy=offsets.get("dy"))
    monitors = [index for index, element in enumerate(ring) if element.FamName in MONITORS]
    _, _, data = ring.get_optics(refpts=monitors)
    return np.concatenate([data["closed_orbit"][:, 0], data["closed_orbit"][:, 2]])


def served_orbit(model: Dt4accModel) -> np.ndarray:
    """The orbit the model serves at every monitor, x then y."""
    names = [*BPMS_X, *BPMS_Y]
    values = model.get(names)
    return np.array([values[name] for name in names])


def assert_same_orbit(served: np.ndarray, plain: np.ndarray) -> None:
    np.testing.assert_allclose(served, plain, rtol=1e-9, atol=1e-15)


# -- error_variables ---------------------------------------------------------------------


def test_error_variables_declares_dx_and_dy_only_for_a_main_strength_setpoint() -> None:
    slots = engine.error_variables(wiring(), None)

    assert list(slots) == ["QF_01/dx", "QF_01/dy"]
    for name, slot in slots.items():
        assert slot.address == "QF_01"
        assert slot.element == "QF_01"
        assert slot.field == name.split("/")[1]
        assert slot.scope == "element"
        assert slot.options is None
        assert slot.value_range == (-errors.MAX_OFFSET_M, errors.MAX_OFFSET_M)


def test_error_variables_returns_frozen_records() -> None:
    slot = engine.error_variables(wiring(), None)["QF_01/dx"]

    assert dataclasses.is_dataclass(slot)
    with pytest.raises(dataclasses.FrozenInstanceError):
        slot.field = "roll"  # type: ignore[misc]


def test_error_variables_declares_nothing_for_correctors_monitors_or_readbacks() -> None:
    no_setpoint = [entry for entry in wiring() if QF not in record_addresses(entry)]

    assert engine.error_variables(no_setpoint, None) == {}


def test_error_variables_declares_an_element_once_whatever_its_records() -> None:
    again = record("SR:QF01:SP2", {"property": "main_strength"}, element="QF_01", write=True)
    qd = record("SR:QD01:SP", {"property": "main_strength"}, element="QD_01", write=True)

    slots = engine.error_variables([*wiring(), again, qd], None)

    assert list(slots) == ["QD_01/dx", "QD_01/dy", "QF_01/dx", "QF_01/dy"]


def test_error_variables_leaves_a_record_the_vocabulary_refuses_to_describe() -> None:
    refused = record("SR:QF02:SP", {"property": "roll"}, element="QF_02", write=True)

    assert list(engine.error_variables([*wiring(), refused], None)) == ["QF_01/dx", "QF_01/dy"]


def test_the_engine_exports_the_package_s_error_variables() -> None:
    assert engine.error_variables is errors.error_variables
    assert "error_variables" in engine.__all__
    assert engine.ErrorSlot is errors.ErrorSlot
    assert "ErrorSlot" in engine.__all__


# -- build: refusals before anything is solved --------------------------------------------


NO_SLOT = "names no wired setpoint of the model and no error it declares"
OUT_OF_RANGE = "write a value inside"


@pytest.mark.parametrize(
    ("key", "value", "says"),
    [
        pytest.param("HCM_01/dx", SHIFT, NO_SLOT, id="a-corrector"),
        pytest.param("BPM_01/dy", SHIFT, NO_SLOT, id="a-monitor"),
        pytest.param("QF_01/roll", SHIFT, NO_SLOT, id="no-such-field"),
        pytest.param("QD_01/dx", SHIFT, NO_SLOT, id="a-readback-only-quadrupole"),
        pytest.param("nowhere", SHIFT, NO_SLOT, id="no-element"),
        pytest.param("QF_01/dx", 2 * errors.MAX_OFFSET_M, OUT_OF_RANGE, id="over-its-range"),
        pytest.param("QF_01/dx", -math.inf, OUT_OF_RANGE, id="minus-infinity"),
        pytest.param("QF_01/dx", math.nan, OUT_OF_RANGE, id="nan"),
    ],
)
def test_build_refuses_an_undeclared_key_and_a_seed_outside_its_range(
    deck: Path, key: str, value: float, says: str
) -> None:
    with pytest.raises(RequestRefused, match=f"{key} .*{says}"):
        engine.build(MODEL, wiring(), deck, None, active={key: value})


@pytest.mark.parametrize("key", [HCM, "QF_01/dx"])
@pytest.mark.parametrize("value", ["two", None, [SHIFT]])
def test_build_refuses_an_active_value_that_is_not_a_number(
    deck: Path, key: str, value: Any
) -> None:
    with pytest.raises(RequestRefused, match=MODEL) as refusal:
        engine.build(MODEL, wiring(), deck, None, active={key: value})

    assert key in str(refusal.value) and repr(value) in str(refusal.value)


def test_build_refuses_an_error_on_an_element_whose_deck_shifts_are_not_opposite(
    tmp_path: Path,
) -> None:
    deck = saved(
        tmp_path,
        QF_01=([-SHIFT, 0, 0, 0, 0, 0], [2 * SHIFT, 0, 0, 0, 0, 0]),
    )

    with pytest.raises(RequestRefused, match="QF_01") as refusal:
        engine.build(MODEL, wiring(), deck, None, active={"QF_01/dy": SHIFT})

    assert "T1" in str(refusal.value) and "T2" in str(refusal.value)


# -- build: what a seed does ---------------------------------------------------------------


@needs_lib
def test_a_build_without_a_seed_serves_the_error_free_orbit(deck: Path) -> None:
    model = engine.build(MODEL, wiring(), deck, None, active={})

    assert_same_orbit(served_orbit(model), plain_orbit(deck))


@needs_lib
def test_a_seeded_dx_on_a_quadrupole_moves_the_closed_orbit(deck: Path) -> None:
    model = engine.build(MODEL, wiring(), deck, None, active={"QF_01/dx": SHIFT})

    served = served_orbit(model)
    assert_same_orbit(served, plain_orbit(deck, QF_01={"dx": SHIFT}))
    moved = served[: len(MONITORS)] - plain_orbit(deck)[: len(MONITORS)]
    assert np.max(np.abs(moved)) > SHIFT / 10


@needs_lib
def test_seeded_dx_and_dy_both_displace_the_element(deck: Path) -> None:
    active = {"QF_01/dx": SHIFT, "QF_01/dy": -SHIFT / 2}

    model = engine.build(MODEL, wiring(), deck, None, active=active)

    assert_same_orbit(served_orbit(model), plain_orbit(deck, QF_01={"dx": SHIFT, "dy": -SHIFT / 2}))


@needs_lib
def test_a_seed_on_one_axis_keeps_the_deck_s_own_shift_on_the_other(tmp_path: Path) -> None:
    deck = saved(
        tmp_path,
        QF_01=([0, 0, -SHIFT, 0, 0, 0], [0, 0, SHIFT, 0, 0, 0]),
    )

    model = engine.build(MODEL, wiring(), deck, None, active={"QF_01/dx": SHIFT})

    assert_same_orbit(served_orbit(model), plain_orbit(deck, QF_01={"dx": SHIFT, "dy": SHIFT}))


@needs_lib
def test_setpoints_and_seeds_start_together(deck: Path) -> None:
    model = engine.build(MODEL, wiring(), deck, None, active={HCM: 2e-5, "QF_01/dx": SHIFT})

    assert model.get([HCM])[HCM] == pytest.approx(2e-5)
    unkicked = engine.build(MODEL, wiring(), deck, None, active={"QF_01/dx": SHIFT})
    assert not np.allclose(served_orbit(model), served_orbit(unkicked), rtol=0, atol=1e-9)


@needs_lib
def test_reset_keeps_the_seeded_displacement(deck: Path) -> None:
    model = engine.build(MODEL, wiring(), deck, None, active={"QF_01/dx": SHIFT})
    shifted = served_orbit(model)
    model.set({HCM: 2e-5})

    model.reset()

    assert_same_orbit(served_orbit(model), shifted)


@needs_lib
def test_a_seeded_build_never_touches_the_cached_deck(deck: Path) -> None:
    engine.build(MODEL, wiring(), deck, None, active={"QF_01/dx": SHIFT})

    (element,) = load_deck(deck).lattice["QF_01"]
    assert not hasattr(element, "T1") or not np.any(element.T1)
    assert_same_orbit(served_orbit(engine.build(MODEL, wiring(), deck, None)), plain_orbit(deck))


@needs_lib
def test_an_element_with_shifts_that_are_not_opposite_builds_when_no_error_names_it(
    tmp_path: Path,
) -> None:
    deck = saved(
        tmp_path,
        QF_01=([-SHIFT, 0, 0, 0, 0, 0], [2 * SHIFT, 0, 0, 0, 0, 0]),
    )

    model = engine.build(MODEL, wiring(), deck, None, active={})

    assert_same_orbit(served_orbit(model), plain_orbit(deck))
