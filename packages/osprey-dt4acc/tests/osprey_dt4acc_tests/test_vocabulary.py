"""The wiring vocabulary: what ``describe`` says a record is, and the record stops.

These run without dt4acc-lib: the vocabulary is the engine's own, and the deck
is pyAT's alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import at
import pytest

from osprey_connectors.simulation.engines import wired_channels
from osprey_dt4acc import vocabulary
from osprey_dt4acc.deck import ElementStop, LoadedDeck, load_deck
from osprey_dt4acc_tests._harness.ring import (
    HORIZONTAL_CORRECTORS,
    MONITORS,
    QUADRUPOLES,
    REPEATED_NAME,
    RF_CAVITY,
    SEXTUPOLES,
    VERTICAL_CORRECTORS,
    ring_variant,
    save_deck,
    synthetic_ring,
)
from osprey_facility.errors import FacilityBuildError

DIPOLE = "BA_01"
OCTUPOLE = "OCT_01"


def record(
    engine: Any,
    *,
    element: str | None = "QF_01",
    direction: str = "read",
    address: str = "SR:TEST:1",
    record_id: str = "wiring-test-1",
    **extra: Any,
) -> dict[str, Any]:
    """A wiring record as the facility build hands it to the engine."""
    built: dict[str, Any] = {
        "id": record_id,
        "inputs" if direction == "write" else "reads": [{"address": address}],
        "direction": direction,
        "engine": engine,
        **extra,
    }
    if element is not None:
        built["element"] = element
    return built


@pytest.fixture
def ring(tmp_path: Path) -> LoadedDeck:
    return load_deck(save_deck(synthetic_ring(), tmp_path / "ring.json"))


@pytest.fixture
def ring_4d(tmp_path: Path) -> LoadedDeck:
    return load_deck(save_deck(ring_variant("4d"), tmp_path / "ring4d.json"))


# --- describe ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prop", "element", "plane", "kind"),
    [
        ("x_kick", HORIZONTAL_CORRECTORS[0], "x", "kick"),
        ("y_kick", VERTICAL_CORRECTORS[0], "y", "kick"),
        ("main_strength", QUADRUPOLES[0], None, "strength"),
        ("frequency", RF_CAVITY, None, "rf"),
        ("voltage", RF_CAVITY, None, "rf"),
    ],
)
def test_a_written_property_is_a_setpoint_and_a_read_one_a_readback(
    prop: str, element: str, plane: str | None, kind: str
) -> None:
    write = vocabulary.describe(record({"property": prop}, element=element, direction="write"))
    read = vocabulary.describe(record({"property": prop}, element=element))

    assert write == {"engine_role": "setpoint", "plane": plane, "refresh": "pass", "kind": kind}
    assert read == {"engine_role": "readback", "plane": plane, "refresh": "pass", "kind": kind}


@pytest.mark.parametrize("axis", ["x", "y"])
def test_an_orbit_result_is_a_monitor_on_its_axis(axis: str) -> None:
    description = vocabulary.describe(
        record({"result": "orbit", "axis": axis}, element=MONITORS[0])
    )

    assert description == {
        "engine_role": "monitor",
        "plane": axis,
        "refresh": "pass",
        "kind": "monitor",
    }


@pytest.mark.parametrize("parameter", ["beta", "alpha", "nu"])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_twiss_result_is_an_output_on_its_axis(parameter: str, axis: str) -> None:
    description = vocabulary.describe(
        record({"result": "twiss", "parameter": parameter, "axis": axis}, element=MONITORS[0])
    )

    assert description == {"engine_role": "output", "plane": axis, "refresh": "pass", "kind": None}


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_tune_is_an_output_with_no_element(axis: str) -> None:
    description = vocabulary.describe(record({"result": "tune", "axis": axis}, element=None))

    assert description == {"engine_role": "output", "plane": axis, "refresh": "pass", "kind": None}


def test_describe_reads_a_record_by_attribute_too() -> None:
    class Record:
        id = "wiring-attr"
        inputs = [{"address": "SR:ATTR"}]
        element = QUADRUPOLES[0]
        engine = {"property": "main_strength"}

    assert vocabulary.describe(Record())["engine_role"] == "setpoint"


def test_describe_returns_only_the_four_contract_keys() -> None:
    description = vocabulary.describe(record({"property": "main_strength"}))

    assert set(description) == {"engine_role", "plane", "refresh", "kind"}


@pytest.mark.parametrize(
    ("engine", "allowed"),
    [
        ({"property": "k1"}, ["x_kick", "y_kick", "main_strength", "frequency", "voltage"]),
        ({"result": "dispersion", "axis": "x"}, ["orbit", "twiss", "tune"]),
        ({"result": "twiss", "parameter": "gamma", "axis": "x"}, ["beta", "alpha", "nu"]),
        ({"result": "orbit", "axis": "z"}, ["x", "y"]),
    ],
)
def test_an_unknown_word_is_refused_listing_what_is_allowed(
    engine: dict[str, str], allowed: list[str]
) -> None:
    with pytest.raises(ValueError, match="SR:TEST:1") as caught:
        vocabulary.describe(record(engine, element=MONITORS[0]))

    for word in allowed:
        assert word in str(caught.value)


@pytest.mark.parametrize(
    ("engine", "element", "direction", "says"),
    [
        (None, QUADRUPOLES[0], "read", "engine block"),
        ({}, QUADRUPOLES[0], "read", "property"),
        ({"property": "main_strength", "result": "orbit"}, QUADRUPOLES[0], "read", "one of"),
        ({"property": "main_strength", "axis": "x"}, QUADRUPOLES[0], "read", "axis"),
        ({"property": "main_strength", "gain": 2}, QUADRUPOLES[0], "read", "gain"),
        ({"property": "main_strength"}, None, "write", "element"),
        ({"result": "orbit"}, MONITORS[0], "read", "axis"),
        ({"result": "orbit", "axis": "x"}, None, "read", "element"),
        ({"result": "orbit", "axis": "x", "parameter": "beta"}, MONITORS[0], "read", "parameter"),
        ({"result": "twiss", "axis": "x"}, MONITORS[0], "read", "parameter"),
        ({"result": "twiss", "parameter": "beta", "axis": "x"}, None, "read", "element"),
        ({"result": "tune", "axis": "x"}, MONITORS[0], "read", "element"),
        ({"result": "orbit", "axis": "x"}, MONITORS[0], "write", "write"),
        ({"result": "tune", "axis": "y"}, None, "write", "write"),
    ],
)
def test_a_record_outside_the_vocabulary_is_refused_naming_its_address(
    engine: Any, element: str | None, direction: str, says: str
) -> None:
    with pytest.raises(ValueError, match="SR:TEST:1") as caught:
        vocabulary.describe(record(engine, element=element, direction=direction))

    assert says in str(caught.value)


def test_a_record_of_several_inputs_is_refused() -> None:
    summing = record({"property": "main_strength"}, direction="write")
    summing["inputs"].append({"address": "SR:B"})

    with pytest.raises(ValueError, match="SR:TEST:1: states several inputs; the dt4acc engine"):
        vocabulary.describe(summing)


# --- parse ---------------------------------------------------------------------


def test_parse_carries_the_block_and_the_description() -> None:
    (channel,) = wired_channels(
        [record({"result": "twiss", "parameter": "beta", "axis": "y"}, element=MONITORS[2])]
    )
    entry = vocabulary.parse(channel)

    assert entry == vocabulary.WiredRecord(
        record_id="wiring-test-1",
        address="SR:TEST:1",
        element=MONITORS[2],
        engine_role="output",
        plane="y",
        kind=None,
        property=None,
        result="twiss",
        axis="y",
        parameter="beta",
        index=None,
    )
    with pytest.raises(AttributeError):
        entry.address = "SR:OTHER"  # type: ignore[misc]


# --- check_record --------------------------------------------------------------


@pytest.mark.parametrize(
    ("prop", "element"),
    [
        ("x_kick", HORIZONTAL_CORRECTORS[0]),
        ("y_kick", VERTICAL_CORRECTORS[3]),
        ("main_strength", QUADRUPOLES[1]),
        ("main_strength", SEXTUPOLES[0]),
        ("frequency", RF_CAVITY),
        ("voltage", RF_CAVITY),
    ],
)
def test_check_record_accepts_each_property_on_an_element_that_takes_it(
    ring: LoadedDeck, prop: str, element: str
) -> None:
    entry = vocabulary.check_record(
        record({"property": prop}, element=element, direction="write"), ring
    )

    assert entry.property == prop
    assert entry.index == ring.index(element, record_id="t", record_kind="wiring")


def test_check_record_accepts_main_strength_on_an_octupole(tmp_path: Path) -> None:
    lattice = synthetic_ring()
    lattice.insert(2, at.Octupole(OCTUPOLE, 0.0, [0.0] * 4, [0.0, 0.0, 0.0, 1.0]))
    loaded = load_deck(save_deck(lattice, tmp_path / "octupole.json"))

    entry = vocabulary.check_record(
        record({"property": "main_strength"}, element=OCTUPOLE, direction="write"), loaded
    )

    assert entry.index == 2


@pytest.mark.parametrize(
    ("prop", "element", "type_name"),
    [
        ("main_strength", DIPOLE, "Dipole"),
        ("main_strength", HORIZONTAL_CORRECTORS[0], "Corrector"),
        ("x_kick", QUADRUPOLES[0], "Quadrupole"),
        ("y_kick", MONITORS[0], "Monitor"),
        ("frequency", QUADRUPOLES[0], "Quadrupole"),
        ("voltage", DIPOLE, "Dipole"),
    ],
)
@pytest.mark.parametrize("direction", ["write", "read"])
def test_a_property_on_an_element_type_that_does_not_take_it_stops(
    ring: LoadedDeck, prop: str, element: str, type_name: str, direction: str
) -> None:
    with pytest.raises(FacilityBuildError) as caught:
        vocabulary.check_record(
            record({"property": prop}, element=element, direction=direction), ring
        )

    stop = caught.value
    assert stop.kind == "engine-invalid"
    assert stop.record_id == "wiring-test-1"
    assert stop.record_kind == "wiring"
    assert prop in stop.detail
    assert element in stop.detail
    assert type_name in stop.detail


@pytest.mark.parametrize("prop", ["frequency", "voltage"])
def test_an_rf_setpoint_on_a_4d_deck_stops_naming_the_cavity(
    ring_4d: LoadedDeck, prop: str
) -> None:
    with pytest.raises(FacilityBuildError) as caught:
        vocabulary.check_record(
            record({"property": prop}, element=RF_CAVITY, direction="write"), ring_4d
        )

    stop = caught.value
    assert stop.kind == "engine-invalid"
    assert stop.record_id == "wiring-test-1"
    assert RF_CAVITY in stop.detail
    assert "6D" in stop.detail


@pytest.mark.parametrize("prop", ["frequency", "voltage"])
def test_an_rf_readback_on_a_4d_deck_is_accepted(ring_4d: LoadedDeck, prop: str) -> None:
    entry = vocabulary.check_record(record({"property": prop}, element=RF_CAVITY), ring_4d)

    assert entry.engine_role == "readback"


def test_a_corrector_setpoint_on_a_4d_deck_is_accepted(ring_4d: LoadedDeck) -> None:
    entry = vocabulary.check_record(
        record({"property": "x_kick"}, element=HORIZONTAL_CORRECTORS[0], direction="write"),
        ring_4d,
    )

    assert entry.engine_role == "setpoint"


@pytest.mark.parametrize("element", [MONITORS[0], DIPOLE, QUADRUPOLES[0]])
def test_orbit_and_twiss_are_read_on_any_element(ring: LoadedDeck, element: str) -> None:
    orbit = vocabulary.check_record(record({"result": "orbit", "axis": "x"}, element=element), ring)
    twiss = vocabulary.check_record(
        record({"result": "twiss", "parameter": "nu", "axis": "y"}, element=element), ring
    )

    assert orbit.index == twiss.index is not None


def test_a_tune_record_is_checked_without_an_element(ring: LoadedDeck) -> None:
    entry = vocabulary.check_record(record({"result": "tune", "axis": "x"}, element=None), ring)

    assert entry.index is None
    assert entry.element is None


def test_an_element_the_deck_does_not_hold_stops_naming_the_record(ring: LoadedDeck) -> None:
    with pytest.raises(ElementStop) as caught:
        vocabulary.check_record(record({"result": "orbit", "axis": "x"}, element="NOPE"), ring)

    assert caught.value.record_id == "wiring-test-1"
    assert caught.value.record_kind == "wiring"
    assert caught.value.count == 0


def test_a_repeated_element_id_stops_naming_the_record(tmp_path: Path) -> None:
    loaded = load_deck(save_deck(ring_variant("repeated_name"), tmp_path / "repeated.json"))

    with pytest.raises(ElementStop) as caught:
        vocabulary.check_record(
            record({"property": "main_strength"}, element=REPEATED_NAME, direction="write"),
            loaded,
        )

    assert caught.value.record_id == "wiring-test-1"
    assert caught.value.count == 2


def test_a_record_outside_the_vocabulary_stops_at_check_naming_the_record(
    ring: LoadedDeck,
) -> None:
    with pytest.raises(FacilityBuildError) as caught:
        vocabulary.check_record(record({"property": "k1"}), ring)

    stop = caught.value
    assert stop.kind == "engine-invalid"
    assert stop.record_id == "wiring-test-1"
    assert stop.record_kind == "wiring"
    assert "main_strength" in stop.detail
    assert stop.sources == (str(ring.path),)
