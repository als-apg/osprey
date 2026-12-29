"""A real ring's magnets: kicks on any magnet, multipole components, a combined-function bend.

A storage ring wires steerer coils inside sextupoles, skew-quadrupole coils on
quadrupoles and sextupoles, the gradient of a combined-function bend and
octupoles a deck types ``Multipole``. The deck here is the harness ring with an
octupole of type ``Multipole`` added. Tests that solve take the ``dt4acc_lib``
fixture and skip where the library is absent; the vocabulary checks need none.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest

from osprey_dt4acc import engine, vocabulary
from osprey_dt4acc.deck import LoadedDeck, load_deck
from osprey_dt4acc_tests._harness.ring import MONITORS, save_deck, synthetic_ring
from osprey_facility.errors import FacilityBuildError

#: The sextupole carrying a steerer coil, a skew-quadrupole coil and its own strength.
SEXTUPOLE = "SF_01"
#: The quadrupole carrying a skew-quadrupole coil.
QUADRUPOLE = "QD_01"
#: The combined-function bend.
DIPOLE = "BA_01"
#: The octupole the deck types ``Multipole``.
OCTUPOLE = "OCT_01"

HSTEER, VSTEER = "SR:SF01:HSTEER:SP", "SR:SF01:VSTEER:SP"
SKEW_SEXT, SKEW_QUAD = "SR:SF01:SKEW:SP", "SR:QD01:SKEW:SP"
BEND_K, BEND_FIELD = "SR:BA01:K:SP", "SR:BA01:FIELD:RB"
OCT = "SR:OCT01:SP"
TUNE_X, TUNE_Y = "SR:TUNE:X", "SR:TUNE:Y"
BPMS_X = tuple(f"SR:BPM{n + 1:02d}:X" for n in range(len(MONITORS)))
BPMS_Y = tuple(f"SR:BPM{n + 1:02d}:Y" for n in range(len(MONITORS)))

needs_lib = pytest.mark.usefixtures("dt4acc_lib")


def real_ring() -> at.Lattice:
    """The harness ring with an octupole of pyAT type ``Multipole`` after the first quadrupole."""
    ring = synthetic_ring()
    ring.insert(1, at.Multipole(OCTUPOLE, 0.1, [0.0] * 4, [0.0, 0.0, 0.0, 5.0]))
    return ring


@pytest.fixture
def deck(tmp_path: Path) -> Path:
    return save_deck(real_ring(), tmp_path / "ring.json")


@pytest.fixture
def loaded(deck: Path) -> LoadedDeck:
    return load_deck(deck)


def record(
    address: str,
    prop: str | None = None,
    *,
    element: str | None = None,
    write: bool = False,
    result: dict[str, str] | None = None,
) -> dict[str, Any]:
    """One wiring record as the facility build hands it over."""
    return {
        "id": f"wire-{address}",
        "inputs" if write else "reads": [{"address": address}],
        "element": element,
        "direction": "write" if write else "read",
        "engine": {"property": prop} if prop is not None else dict(result or {}),
    }


def wiring() -> list[dict[str, Any]]:
    """The magnets' setpoints and readback, the tunes and every monitor."""
    records = [
        record(HSTEER, "x_kick", element=SEXTUPOLE, write=True),
        record(VSTEER, "y_kick", element=SEXTUPOLE, write=True),
        record(SKEW_SEXT, "A2", element=SEXTUPOLE, write=True),
        record(SKEW_QUAD, "A2", element=QUADRUPOLE, write=True),
        record(BEND_K, "B2", element=DIPOLE, write=True),
        record(BEND_FIELD, "main_strength", element=DIPOLE),
        record(OCT, "B4", element=OCTUPOLE, write=True),
        record(TUNE_X, result={"result": "tune", "axis": "x"}),
        record(TUNE_Y, result={"result": "tune", "axis": "y"}),
    ]
    for monitor, x, y in zip(MONITORS, BPMS_X, BPMS_Y, strict=True):
        records.append(record(x, result={"result": "orbit", "axis": "x"}, element=monitor))
        records.append(record(y, result={"result": "orbit", "axis": "y"}, element=monitor))
    return records


def read(model: Any, names: tuple[str, ...]) -> np.ndarray:
    values = model.get(list(names))
    return np.array([values[name] for name in names])


# --- the vocabulary ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("prop", "element", "plane", "kind"),
    [
        ("x_kick", SEXTUPOLE, "x", "kick"),
        ("y_kick", SEXTUPOLE, "y", "kick"),
        ("x_kick", QUADRUPOLE, "x", "kick"),
        ("y_kick", DIPOLE, "y", "kick"),
        ("x_kick", OCTUPOLE, "x", "kick"),
        ("A2", SEXTUPOLE, None, "strength"),
        ("A2", QUADRUPOLE, None, "strength"),
        ("B2", DIPOLE, None, "strength"),
        ("B4", OCTUPOLE, None, "strength"),
        ("B3", OCTUPOLE, None, "strength"),
        ("A3", SEXTUPOLE, None, "strength"),
    ],
)
def test_a_magnet_takes_kicks_and_multipole_components(
    loaded: LoadedDeck, prop: str, element: str, plane: str | None, kind: str
) -> None:
    entry = vocabulary.check_record(record("SR:T:SP", prop, element=element, write=True), loaded)

    assert (entry.engine_role, entry.plane, entry.kind) == ("setpoint", plane, kind)


def test_a_dipole_s_main_strength_is_a_readback(loaded: LoadedDeck) -> None:
    entry = vocabulary.check_record(record("SR:T:RB", "main_strength", element=DIPOLE), loaded)

    assert (entry.engine_role, entry.kind) == ("readback", "strength")


def test_a_dipole_s_main_strength_setpoint_stops_with_its_remedy(loaded: LoadedDeck) -> None:
    with pytest.raises(FacilityBuildError) as caught:
        vocabulary.check_record(
            record("SR:T:SP", "main_strength", element=DIPOLE, write=True), loaded
        )

    stop = caught.value
    assert stop.kind == "engine-invalid"
    assert stop.record_id == "wire-SR:T:SP"
    assert "read only" in stop.detail
    assert DIPOLE in stop.detail
    assert "readback" in stop.remedy


@pytest.mark.parametrize(
    ("prop", "element", "main"),
    [("B2", QUADRUPOLE, "Quadrupole"), ("B3", SEXTUPOLE, "Sextupole")],
)
def test_the_coefficient_main_strength_sets_is_refused_naming_main_strength(
    loaded: LoadedDeck, prop: str, element: str, main: str
) -> None:
    with pytest.raises(FacilityBuildError) as caught:
        vocabulary.check_record(record("SR:T:SP", prop, element=element, write=True), loaded)

    stop = caught.value
    assert prop in stop.detail
    assert main in stop.detail
    assert "main_strength" in stop.remedy


def test_the_octupole_coefficient_is_refused_on_an_octupole(tmp_path: Path) -> None:
    ring = synthetic_ring()
    ring.insert(1, at.Octupole("OCTO", 0.1, [0.0] * 4, [0.0, 0.0, 0.0, 5.0]))
    loaded = load_deck(save_deck(ring, tmp_path / "octupole.json"))

    with pytest.raises(FacilityBuildError, match="main_strength"):
        vocabulary.check_record(record("SR:T:SP", "B4", element="OCTO", write=True), loaded)


@pytest.mark.parametrize("prop", ["B1", "A1", "B20", "A0", "B", "b2"])
def test_a_dipole_term_or_an_order_outside_the_library_is_no_property(prop: str) -> None:
    with pytest.raises(ValueError, match="unknown property") as caught:
        vocabulary.describe(record("SR:T:SP", prop, element=SEXTUPOLE, write=True))

    assert "x_kick" in str(caught.value)
    assert "B2 to B19" in str(caught.value)


@pytest.mark.parametrize("direction", [True, False])
def test_a_component_beyond_the_element_s_order_stops_naming_the_order(
    loaded: LoadedDeck, direction: bool
) -> None:
    with pytest.raises(FacilityBuildError) as caught:
        vocabulary.check_record(record("SR:T:SP", "B6", element=SEXTUPOLE, write=direction), loaded)

    stop = caught.value
    assert "B6" in stop.detail
    assert SEXTUPOLE in stop.detail
    assert "MaxOrder" in stop.remedy


@pytest.mark.parametrize(
    ("prop", "element"),
    [("A2", "HCM_01"), ("x_kick", "BPM_01"), ("B2", "RF"), ("main_strength", OCTUPOLE)],
)
def test_a_property_on_a_type_that_does_not_take_it_still_stops(
    loaded: LoadedDeck, prop: str, element: str
) -> None:
    with pytest.raises(FacilityBuildError, match=prop):
        vocabulary.check_record(record("SR:T:SP", prop, element=element, write=True), loaded)


@needs_lib
def test_the_vocabulary_offers_only_what_dt4acc_lib_takes() -> None:
    from dt4acc_lib.pyat_simulator.proxies.proxy_factory import at_element_properties_lut

    library = {
        type_name: {prop.handles_property() for prop in props}
        for type_name, props in at_element_properties_lut().items()
    }
    for type_name, props in vocabulary.TYPE_PROPERTIES.items():
        assert type_name in library, type_name
        assert set(props) <= library[type_name], type_name
    assert vocabulary.READ_ONLY == {("Dipole", "main_strength")}


# --- serving -----------------------------------------------------------------------


@needs_lib
def test_build_accepts_the_wiring_and_starts_at_the_deck_s_values(deck: Path) -> None:
    values = engine.start_values(deck, wiring(), None)

    assert values[HSTEER] == values[VSTEER] == values[SKEW_SEXT] == values[SKEW_QUAD] == 0.0
    assert values[BEND_K] == pytest.approx(0.0)
    assert values[OCT] == pytest.approx(5.0)
    assert values[BEND_FIELD] > 0.0


@needs_lib
def test_a_steerer_in_a_sextupole_moves_the_orbit_and_reads_back(deck: Path) -> None:
    model = engine.build("SR", wiring(), deck, None)
    before = read(model, BPMS_X)

    model.set({HSTEER: 1.0e-4})

    assert model.get([HSTEER])[HSTEER] == pytest.approx(1.0e-4)
    assert np.max(np.abs(read(model, BPMS_X) - before)) > 1.0e-5


@needs_lib
def test_a_skew_quadrupole_couples_the_planes(deck: Path) -> None:
    model = engine.build("SR", wiring(), deck, None)
    model.set({HSTEER: 1.0e-4})
    flat = read(model, BPMS_Y)

    model.set({SKEW_QUAD: 0.05})

    assert np.max(np.abs(flat)) < 1.0e-12
    assert np.max(np.abs(read(model, BPMS_Y))) > 1.0e-7


@needs_lib
def test_the_gradient_of_a_bend_moves_the_tune(deck: Path) -> None:
    model = engine.build("SR", wiring(), deck, None)
    before = read(model, (TUNE_X, TUNE_Y))

    model.set({BEND_K: 0.05})

    assert model.get([BEND_K])[BEND_K] == pytest.approx(0.05)
    assert np.max(np.abs(read(model, (TUNE_X, TUNE_Y)) - before)) > 1.0e-3


@needs_lib
def test_an_octupole_typed_multipole_is_written_and_read(deck: Path) -> None:
    model = engine.build("SR", wiring(), deck, None)

    model.set({OCT: 12.0})

    assert model.get([OCT])[OCT] == pytest.approx(12.0)


@needs_lib
def test_a_steerer_in_a_sextupole_is_a_column_of_the_response_matrix(deck: Path) -> None:
    answer = engine.response_matrix(
        deck, wiring(), None, [HSTEER, VSTEER], {HSTEER: 2.0e-5, VSTEER: 2.0e-5}
    )

    assert answer.columns == [HSTEER, VSTEER]
    assert answer.unsolved == {}
    rows = {address: row for row, address in enumerate(answer.rows)}
    horizontal = np.array([answer.matrix[rows[x], 0] for x in BPMS_X])
    vertical = np.array([answer.matrix[rows[y], 1] for y in BPMS_Y])
    assert np.max(np.abs(horizontal)) > 1.0
    assert np.max(np.abs(vertical)) > 1.0


@needs_lib
def test_a_strength_setpoint_on_any_magnet_declares_its_displacement() -> None:
    declared = engine.error_variables(wiring())

    for element in (SEXTUPOLE, QUADRUPOLE, DIPOLE, OCTUPOLE):
        assert f"{element}/dx" in declared
        assert f"{element}/dy" in declared


# --- the polynomial-kick copy -------------------------------------------------------


def test_polynomial_kicks_folds_a_steerer_into_its_sextupole(tmp_path: Path) -> None:
    ring = real_ring()
    (sextupole,) = ring[SEXTUPOLE]
    sextupole.KickAngle = np.array([2.0e-5, -1.0e-5])
    deck = save_deck(ring, tmp_path / "kicked.json")

    copied_path = tmp_path / "copy.json"
    copied_path.write_text(engine.polynomial_kicks(deck, [SEXTUPOLE]), encoding="utf-8")
    copied = at.load_lattice(str(copied_path))

    (folded,) = copied[SEXTUPOLE]
    length = float(folded.Length)
    assert type(folded).__name__ == "Sextupole"
    assert folded.PolynomB[0] == pytest.approx(-np.sin(2.0e-5) / length)
    assert folded.PolynomA[0] == pytest.approx(np.sin(-1.0e-5) / length)
    assert folded.PolynomB[2] == pytest.approx(sextupole.PolynomB[2])
    assert list(folded.KickAngle) == [0.0, 0.0]
    monitors = [index for index, element in enumerate(ring) if element.FamName in MONITORS]
    deck_orbit = ring.find_orbit6(refpts=monitors)[1]
    copy_orbit = copied.find_orbit6(refpts=monitors)[1]
    np.testing.assert_allclose(copy_orbit[:, :4], deck_orbit[:, :4], atol=1e-9)


def test_polynomial_kicks_names_an_element_by_its_dt4acc_id(tmp_path: Path) -> None:
    ring = real_ring()
    (sextupole,) = ring[SEXTUPOLE]
    sextupole.KickAngle = np.array([2.0e-5, 0.0])
    sextupole.UUID = "steerer-uuid"
    deck = save_deck(ring, tmp_path / "kicked.json")

    by_id = json.loads(engine.polynomial_kicks(deck, ["steerer-uuid"]))
    untouched = json.loads(engine.polynomial_kicks(deck, []))

    assert by_id != untouched


def test_polynomial_kicks_leaves_the_deck_as_it_is(deck: Path) -> None:
    before = deck.read_bytes()

    engine.polynomial_kicks(deck, [SEXTUPOLE])

    assert deck.read_bytes() == before


def test_the_engine_states_its_deck_a_pyat_lattice() -> None:
    assert engine.deck_format == "pyat"
