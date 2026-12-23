"""The engine functions a facility build calls without tracking a beam.

``prepare``, ``locate``, ``element_index``, ``deck_length``, ``describe``,
``start_values`` and ``served_settings`` answer from the deck reader and the
records alone, so the suite runs where PyORBIT3 is absent. It reads the
synthetic branching deck (``decks/branching.xdxf``): ``LINE`` holds a
quadrupole, two correctors, a BPM and a one-gap cavity ``BUN``; ``TANK`` a
multi-gap tank ``T1``; ``FM`` a field-map cavity ``K1`` reading
``maps/cavity_a``; ``SRC`` a long element no engine models.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest

from osprey_connectors.simulation.engines import (
    OPTIONAL_NAMES,
    PreparedFacts,
    prepared_facts,
)
from osprey_connectors.simulation.view import ENGINE_ROLES, PLANES, REFRESH
from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit import defaults, engine
from osprey_pyorbit.deck import ElementStop

DECK = Path(__file__).parent / "decks" / "branching.xdxf"
MODEL = "line"
FIELD_MAP = "maps/cavity_a"

#: A complete initial beam.
BEAM = {
    "kinetic_energy_mev": 3.6,
    "twiss": {
        "x": {"alpha": -0.5, "beta": 0.2, "emittance": 2.0e-7},
        "y": {"alpha": 0.4, "beta": 0.3, "emittance": 2.1e-7},
        "z": {"alpha": 0.1, "beta": 0.5, "emittance": 3.0e-7},
    },
}


def _settings(**block):
    return {"pyorbit": {"solve": "single_pass", "path": "SIDE", "beam": BEAM, **block}}


@pytest.fixture
def mapped_deck(tmp_path):
    """The deck copied beside the field-map file its ``K1`` cavity reads."""
    deck = tmp_path / "branching.xdxf"
    shutil.copyfile(DECK, deck)
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps" / "cavity_a.edz").write_text("0.6 1\n1.0\n", encoding="utf-8")
    return deck


def _stop_text(raised) -> str:
    return str(raised.value)


# --- the plug-in contract ----------------------------------------------------


def test_the_module_states_every_static_function_and_optional_name_it_answers():
    for name in ("locate", "prepare", "start_values", "describe"):
        assert callable(getattr(engine, name))
    for name in ("deck_length", "element_index", "served_settings"):
        assert name in OPTIONAL_NAMES
        assert callable(getattr(engine, name))
    assert engine.ENGINE == "pyorbit"


def test_refusal_and_solve_errors_are_exception_classes_of_the_engine():
    assert engine.REFUSAL_ERRORS == (engine._RequestRefused,)
    assert issubclass(engine._RequestRefused, ValueError)
    assert engine.SOLVE_ERRORS == (engine.BeamSolveError,)
    assert issubclass(engine.BeamSolveError, Exception)
    assert not issubclass(engine.BeamSolveError, engine._RequestRefused)


def test_prepare_meets_the_prepare_contract_on_a_combo_path():
    prepared = engine.prepare(str(DECK), _settings(), model=MODEL)
    assert prepared_facts(prepared, engine="pyorbit", model=MODEL) == PreparedFacts(
        solve="single_pass", length_m=4.0
    )


def test_importing_the_engine_never_imports_pyorbit():
    import sys

    assert "orbit" not in sys.modules


# --- prepare -----------------------------------------------------------------


def test_prepare_takes_the_path_end_in_deck_s_as_the_length():
    prepared = engine.prepare(DECK, _settings(path=["LINE", "TANK"]), model=MODEL)
    assert prepared.length_m == pytest.approx(4.0)
    assert prepared.path == ("LINE", "TANK")
    assert prepared.s_start == pytest.approx(1.0)


def test_prepare_fills_every_fidelity_key_from_the_defaults():
    prepared = engine.prepare(DECK, _settings(), model=MODEL)
    assert prepared.solve == "single_pass"
    assert prepared.path == "SIDE"
    assert prepared.particles == defaults.PARTICLES
    assert prepared.current_ma == defaults.CURRENT_MA
    assert prepared.space_charge == defaults.SPACE_CHARGE
    assert prepared.seed == defaults.SEED
    assert prepared.aperture_m == defaults.APERTURE_M
    assert prepared.beam.mass_mev == defaults.MASS_MEV
    assert prepared.beam.charge == defaults.CHARGE
    assert dict(prepared.field_maps) == {}


def test_prepare_reads_the_stated_fidelity_and_beam():
    prepared = engine.prepare(
        DECK,
        _settings(
            particles=2000,
            current_ma=62.5,
            space_charge="fft3d",
            seed=7,
            aperture_m=0.015,
            beam={**BEAM, "mass_mev": 1875.6, "charge": 1},
        ),
        model=MODEL,
    )
    assert (prepared.particles, prepared.current_ma, prepared.space_charge, prepared.seed) == (
        2000,
        62.5,
        "fft3d",
        7,
    )
    assert prepared.aperture_m == 0.015
    assert prepared.beam.kinetic_energy_mev == 3.6
    assert prepared.beam.mass_mev == 1875.6
    assert prepared.beam.charge == 1.0
    assert prepared.beam.twiss["y"] == engine.Twiss(alpha=0.4, beta=0.3, emittance=2.1e-7)
    assert set(prepared.beam.twiss) == {"x", "y", "z"}


def test_prepared_is_frozen():
    prepared = engine.prepare(DECK, _settings(), model=MODEL)
    with pytest.raises(AttributeError):
        prepared.solve = "periodic"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("settings", "words"),
    [
        (None, "no pyorbit block"),
        ({"pyorbit": ["solve"]}, "is not a map"),
        (_settings(frobnicate=1), "unknown keys frobnicate"),
        ({"pyorbit": {"path": "SIDE", "beam": BEAM}}, "solve"),
        (_settings(solve="periodic"), "'periodic'"),
        ({"pyorbit": {"solve": "single_pass", "beam": BEAM}}, "path"),
        (_settings(path=3), "path"),
        (_settings(path=["LINE", 4]), "path"),
        (_settings(particles=0), "particles"),
        (_settings(particles=2.5), "particles"),
        (_settings(particles=True), "particles"),
        (_settings(current_ma=-1.0), "current_ma"),
        (_settings(current_ma=math.nan), "current_ma"),
        (_settings(space_charge="exact"), "space_charge"),
        (_settings(seed="one"), "seed"),
        (_settings(aperture_m=0.0), "aperture_m"),
        (_settings(field_maps=["maps/cavity_a"]), "field_maps"),
        ({"pyorbit": {"solve": "single_pass", "path": "SIDE"}}, "beam"),
        (_settings(beam={**BEAM, "kinetic_energy_mev": 0}), "kinetic_energy_mev"),
        (_settings(beam={**BEAM, "spin": 1}), "spin"),
        (_settings(beam={**BEAM, "mass_mev": -1}), "mass_mev"),
        (_settings(beam={**BEAM, "charge": 0}), "charge"),
        (_settings(beam={"kinetic_energy_mev": 3.6}), "twiss"),
        (
            _settings(beam={**BEAM, "twiss": {k: v for k, v in BEAM["twiss"].items() if k != "z"}}),
            "z",
        ),
        (
            _settings(beam={**BEAM, "twiss": {**BEAM["twiss"], "x": {"alpha": 0, "beta": 1}}}),
            "emittance",
        ),
        (
            _settings(
                beam={
                    **BEAM,
                    "twiss": {**BEAM["twiss"], "x": {"alpha": 0, "beta": -1, "emittance": 1e-7}},
                }
            ),
            "beta",
        ),
    ],
)
def test_prepare_refuses_a_malformed_block_naming_the_model(settings, words):
    with pytest.raises(FacilityBuildError) as raised:
        engine.prepare(DECK, settings, model=MODEL)
    assert raised.value.kind == "engine-invalid"
    assert raised.value.record_id == MODEL
    assert words in _stop_text(raised)


def test_prepare_names_the_deck_stem_when_no_model_is_given():
    with pytest.raises(FacilityBuildError) as raised:
        engine.prepare(DECK, None)
    assert raised.value.record_id == "branching"


def test_prepare_refuses_an_unknown_path_listing_the_available_ones():
    with pytest.raises(FacilityBuildError) as raised:
        engine.prepare(DECK, _settings(path="NOWHERE"), model=MODEL)
    assert "NOWHERE" in _stop_text(raised)
    assert "MAIN" in _stop_text(raised)
    assert "SIDE" in _stop_text(raised)


def test_prepare_refuses_a_path_that_is_not_contiguous():
    with pytest.raises(FacilityBuildError) as raised:
        engine.prepare(DECK, _settings(path=["LINE", "FM"]), model=MODEL)
    assert "not contiguous" in _stop_text(raised)


def test_prepare_refuses_a_path_crossing_a_long_unmodelled_element():
    with pytest.raises(ElementStop) as raised:
        engine.prepare(DECK, _settings(path="UPSTREAM"), model=MODEL)
    assert raised.value.element == "SOL"


def test_prepare_refuses_a_field_map_the_settings_do_not_list(mapped_deck):
    with pytest.raises(FacilityBuildError) as raised:
        engine.prepare(mapped_deck, _settings(path="MAIN"), model=MODEL)
    assert FIELD_MAP in _stop_text(raised)
    assert "field_maps" in _stop_text(raised)


def test_prepare_refuses_a_listed_field_map_file_that_does_not_exist(mapped_deck):
    with pytest.raises(FacilityBuildError) as raised:
        engine.prepare(
            mapped_deck,
            _settings(path="MAIN", field_maps={FIELD_MAP: "maps/missing.edz"}),
            model=MODEL,
        )
    assert "maps/missing.edz" in _stop_text(raised)


def test_prepare_resolves_listed_field_maps_beside_the_deck(mapped_deck):
    prepared = engine.prepare(
        mapped_deck,
        _settings(path="MAIN", field_maps={FIELD_MAP: "maps/cavity_a.edz"}),
        model=MODEL,
    )
    assert dict(prepared.field_maps) == {
        FIELD_MAP: (mapped_deck.parent / "maps" / "cavity_a.edz").resolve()
    }
    assert prepared.length_m == pytest.approx(5.0)


def test_prepare_ignores_field_maps_off_the_path():
    prepared = engine.prepare(DECK, _settings(path="SIDE"), model=MODEL)
    assert prepared.length_m == pytest.approx(4.0)


def test_prepare_refuses_a_deck_that_does_not_exist(tmp_path):
    with pytest.raises(FacilityBuildError) as caught:
        engine.prepare(tmp_path / "absent.xdxf", _settings(), model=MODEL)
    assert "the deck cannot be read" in caught.value.detail


# --- locate, element_index, deck_length -------------------------------------


@pytest.mark.parametrize(
    ("element", "placed"),
    [
        ("Q1", (1.25, 0.1)),
        ("C1H", (1.3, 0.0)),
        ("B1", (1.5, 0.0)),
        ("TQ1", (3.14, 0.02)),
        ("BEND", (3.1, 0.8)),
        ("BUN", (1.8, 0.0)),
        ("T1", (3.1, 0.8)),
        ("K1", (4.2, 0.6)),
    ],
)
def test_locate_places_elements_and_cavities_in_deck_s(element, placed):
    s_entrance, length = engine.locate(str(DECK), element, model=MODEL)
    assert (s_entrance, length) == (pytest.approx(placed[0]), pytest.approx(placed[1]))


@pytest.mark.parametrize(("element", "count"), [("NOPE", 0), ("SPLIT", 2)])
def test_locate_refuses_an_absent_or_twice_named_element_naming_the_model(element, count):
    with pytest.raises(ElementStop) as raised:
        engine.locate(DECK, element, model=MODEL)
    assert raised.value.element == element
    assert raised.value.count == count
    assert raised.value.record_id == MODEL
    assert raised.value.kind == "engine-invalid"


def test_element_index_tells_co_located_elements_apart_in_deck_order():
    indices = [engine.element_index(DECK, name, model=MODEL) for name in ("Q1", "C1H", "C1V")]
    assert indices == sorted(indices)
    assert len(set(indices)) == 3
    assert engine.element_index(DECK, "START") == 0


def test_element_index_places_a_cavity_at_its_first_gap():
    assert engine.element_index(DECK, "T1") == engine.element_index(DECK, "TG1")
    assert engine.element_index(DECK, "B1") < engine.element_index(DECK, "BUN")


def test_element_index_refuses_an_absent_element():
    with pytest.raises(ElementStop):
        engine.element_index(DECK, "NOPE", model=MODEL)


def test_deck_length_is_the_furthest_sequence_end():
    assert engine.deck_length(DECK) == pytest.approx(5.0)
    assert engine.deck_length(DECK, model=MODEL) == pytest.approx(5.0)


# --- describe ----------------------------------------------------------------


def _record(address, *, direction="read", element=None, value_type=None, **block):
    record = {
        "inputs" if direction == "write" else "reads": [{"address": address}],
        "id": address,
        "direction": direction,
        "engine": block,
    }
    if element is not None:
        record["element"] = element
    if value_type is not None:
        record["value_type"] = value_type
    return record


@pytest.mark.parametrize(
    ("record", "described"),
    [
        (
            _record("AMP", direction="write", element="BUN", attribute="amp"),
            ("setpoint", None, "rf"),
        ),
        (
            _record("PHS", direction="write", element="T1", attribute="phase"),
            ("setpoint", None, "rf"),
        ),
        (
            _record("QF", direction="write", element="Q1", attribute="field"),
            ("setpoint", None, "strength"),
        ),
        (
            _record("CH", direction="write", element="C1H", attribute="field", axis="x"),
            ("setpoint", "x", "kick"),
        ),
        (
            _record("CV", direction="write", element="C1V", attribute="field", axis="y"),
            ("setpoint", "y", "kick"),
        ),
        (_record("QF:RB", element="Q1", attribute="field"), ("readback", None, "strength")),
        (
            _record("CH:RB", element="C1H", attribute="field", axis="x"),
            ("readback", "x", "kick"),
        ),
        (_record("PHS:RB", element="T1", attribute="phase"), ("readback", None, "rf")),
        (_record("BX", element="B1", axis="x"), ("monitor", "x", "monitor")),
        (_record("BY", element="B1", axis="y"), ("monitor", "y", "monitor")),
        (_record("BP", element="B1", axis="phase"), ("monitor", None, "monitor")),
        (_record("BA", element="B1", axis="phase_advance"), ("monitor", None, "monitor")),
        (_record("E", attribute="energy"), ("output", None, None)),
        (_record("SX", attribute="size", axis="x"), ("output", "x", None)),
        (_record("SY", attribute="size", axis="y"), ("output", "y", None)),
        (_record("SZ", attribute="size", axis="z"), ("output", None, None)),
        (_record("S", attribute="s"), ("output", None, None)),
    ],
)
def test_describe_reads_the_record_alone(record, described):
    description = engine.describe(record)
    role, plane, kind = described
    assert dict(description) == {
        "engine_role": role,
        "plane": plane,
        "refresh": "pass",
        "kind": kind,
    }
    assert description["engine_role"] in ENGINE_ROLES
    assert description["plane"] in (*PLANES, None)
    assert description["refresh"] in REFRESH


@pytest.mark.parametrize(
    "record",
    [
        _record("W1", direction="write", element="B1", axis="x"),
        _record("W2", direction="write", attribute="energy"),
        _record("W3", direction="write", element="Q1", attribute="gradient"),
        _record("W4", direction="write", element="C1H", attribute="field", axis="z"),
        _record("R1", element="Q1", attribute="gradient"),
        _record("R2", element="B1", axis="z"),
        _record("R3", attribute="size"),
        _record("R4", attribute="energy", axis="x"),
        _record("R5", attribute="tune"),
        _record("R6"),
        _record("R7", element="B1"),
        _record("R8", attribute="s", axis="x"),
        _record("R9", element="B1", attribute="s"),
        _record("W5", direction="write", attribute="s"),
        _record("W6", direction="write", element="B1", axis="phase_advance"),
        _record("R10", attribute="phase_advance"),
        _record("R11", element="B1", attribute="phase_advance"),
    ],
)
def test_describe_refuses_a_record_no_rule_describes_naming_its_address(record):
    with pytest.raises(ValueError, match=record["id"]):
        engine.describe(record)


def test_describe_refuses_a_record_of_several_inputs_naming_its_address():
    summing = _record("S1", direction="write", element="Q1", attribute="field")
    assert engine.describe(summing)["engine_role"] == "setpoint"
    summing["inputs"].append({"address": "S2", "weight": 0.5})

    with pytest.raises(
        ValueError, match="S1 is one of several inputs; the pyorbit engine sums no inputs"
    ):
        engine.describe(summing)


def test_start_values_refuses_a_record_of_several_inputs():
    summing = _record("S1", direction="write", element="Q1", attribute="field")
    summing["inputs"].append({"address": "S2"})

    with pytest.raises(FacilityBuildError, match="the pyorbit engine takes one") as refused:
        engine.start_values(DECK, [summing], _settings())
    assert refused.value.kind == "engine-invalid"


def test_describe_reads_records_by_attribute_too():
    class Record:
        reads = [{"address": "BX"}]
        element = "B1"
        engine = {"axis": "x"}

    assert engine.describe(Record())["engine_role"] == "monitor"


# --- start_values ------------------------------------------------------------


def test_start_values_take_deck_design_values_for_setpoints_and_readbacks():
    wiring = [
        _record("QF", direction="write", element="Q1", attribute="field"),
        _record("QF:RB", element="Q1", attribute="field"),
        _record("CH", direction="write", element="C1H", attribute="field", axis="x"),
        _record("CV", direction="write", element="C1V", attribute="field", axis="y"),
        _record("AMP", direction="write", element="T1", attribute="amp"),
        _record("PHS", direction="write", element="BUN", attribute="phase"),
        _record("BX", element="B1", axis="x"),
        _record("BP", element="B1", axis="phase"),
        _record("BA", element="B1", axis="phase_advance"),
    ]
    values = engine.start_values(DECK, wiring, _settings(), readbacks={"QF:RB": "QF"})
    assert values == {
        "AMP": 2.5,
        "BA": 0.0,
        "BP": 0.0,
        "BX": 0.0,
        "CH": 0.001,
        "CV": -0.002,
        "PHS": -90.0,
        "QF": -10.5,
        "QF:RB": -10.5,
    }
    assert list(values) == sorted(values)


def test_start_values_map_physics_to_hardware_through_the_calibration():
    wiring = [
        {
            **_record("QF", direction="write", element="Q1", attribute="field"),
            "calibration": {"curve": {"linear": {"gain": 2.0, "offset": 1.0}}},
        },
        {
            **_record("PHS", direction="write", element="T1", attribute="phase"),
            "calibration": {
                "curve": {"table": {"grid": [0, 10], "values": [0, 100]}},
                "inverse": {"table": {"grid": [-100, 100], "values": [-10, 10]}},
            },
        },
        {
            **_record("BX", element="B1", axis="x"),
            "calibration": {"curve": {"linear": {"gain": 1.0, "offset": -0.5}}},
        },
    ]
    values = engine.start_values(DECK, wiring, _settings())
    assert values["QF"] == pytest.approx((-10.5 - 1.0) / 2.0)
    assert values["PHS"] == pytest.approx(-3.5)
    assert values["BX"] == pytest.approx(0.5)


def test_start_values_start_whole_path_outputs_as_zeros_of_their_shape():
    wiring = [
        _record("E", attribute="energy", value_type="waveform"),
        _record("SX", attribute="size", axis="x", value_type="waveform"),
    ]
    values = engine.start_values(
        DECK,
        wiring,
        _settings(),
        value_types={"E": "waveform", "SX": "waveform"},
        shapes={"E": [4], "SX": (3,)},
    )
    assert values == {"E": [0.0] * 4, "SX": [0.0] * 3}


def test_start_values_seed_the_s_output_with_the_prepared_deck_s_grid():
    wiring = [
        _record("S", attribute="s", value_type="waveform"),
        _record("E", attribute="energy", value_type="waveform"),
    ]
    values = engine.start_values(
        DECK,
        wiring,
        _settings(),
        value_types={"S": "waveform", "E": "waveform"},
        shapes={"S": [4], "E": [4]},
    )
    prepared = engine.prepare(DECK, _settings())
    assert values["S"] == pytest.approx([1.0, 2.0, 3.0, 4.0], abs=1e-12)
    assert values["S"][0] == prepared.s_start
    assert values["S"][-1] == prepared.length_m
    assert values["E"] == [0.0] * 4


def test_start_values_seed_a_one_sample_s_output_at_the_path_entrance():
    values = engine.start_values(
        DECK,
        [_record("S", attribute="s")],
        _settings(),
        value_types={"S": "waveform"},
        shapes={"S": [1]},
    )
    assert values == {"S": [1.0]}


def test_start_values_refuse_an_s_output_on_a_scalar_channel():
    stop = _start_stop([_record("A", attribute="s")], value_types={"A": "float"})
    assert "waveform" in str(stop)


def _start_stop(wiring, **kwargs):
    with pytest.raises(FacilityBuildError) as raised:
        engine.start_values(DECK, wiring, _settings(), **kwargs)
    return raised.value


@pytest.mark.parametrize(
    ("record", "words"),
    [
        (_record("A", direction="write", element="Q1", attribute="amp"), "no cavity"),
        (_record("A", direction="write", element="BUN", attribute="field"), "BUN"),
        (_record("A", direction="write", element="BEND", attribute="field"), "BEND"),
        (_record("A", direction="write", element="Q1", attribute="field", axis="x"), "axis"),
        (_record("A", direction="write", element="C1H", attribute="field"), "axis"),
        (_record("A", direction="write", element="C1H", attribute="field", axis="y"), "axis"),
        (_record("A", direction="write", element="BUN", attribute="amp", axis="x"), "axis"),
        (_record("A", element="Q1", axis="x"), "BPM"),
    ],
)
def test_start_values_refuse_a_record_the_deck_contradicts_naming_the_wiring(record, words):
    stop = _start_stop([record])
    assert stop.record_id == "A"
    assert stop.kind == "engine-invalid"
    assert words in str(stop)


def test_start_values_refuse_an_element_the_deck_does_not_hold_once():
    stop = _start_stop([_record("A", element="NOPE", axis="x")])
    assert isinstance(stop, ElementStop)
    assert stop.element == "NOPE"
    assert stop.record_id == "A"


@pytest.mark.parametrize(
    ("record", "value_type"),
    [
        (_record("A", direction="write", element="Q1", attribute="field"), "waveform"),
        (_record("A", element="B1", axis="x"), "int"),
        (_record("A", attribute="energy"), "float"),
    ],
)
def test_start_values_refuse_a_channel_of_the_wrong_value_type(record, value_type):
    stop = _start_stop([record], value_types={"A": value_type})
    assert value_type in str(stop)


def test_start_values_refuse_a_table_calibration_without_inverse():
    record = {
        **_record("A", direction="write", element="Q1", attribute="field"),
        "calibration": {"curve": {"table": {"grid": [0, 1], "values": [0, 2]}}},
    }
    stop = _start_stop([record])
    assert "inverse" in str(stop)


# --- served_settings ---------------------------------------------------------


def _carry(path: str) -> str:
    return f"served/{path}"


def test_served_settings_carry_every_listed_field_map():
    settings = _settings(field_maps={FIELD_MAP: "maps/cavity_a.edz", "maps/b": "b.edz"})
    served = engine.served_settings(settings, _carry)
    assert served["pyorbit"]["field_maps"] == {
        FIELD_MAP: "served/maps/cavity_a.edz",
        "maps/b": "served/b.edz",
    }
    assert served["pyorbit"]["path"] == "SIDE"
    assert settings["pyorbit"]["field_maps"][FIELD_MAP] == "maps/cavity_a.edz"


@pytest.mark.parametrize(
    "settings",
    [None, {}, {"pyorbit": "x"}, _settings(), _settings(field_maps={}), _settings(field_maps=[1])],
)
def test_served_settings_return_settings_unchanged_when_nothing_is_carried(settings):
    assert engine.served_settings(settings, _carry) is settings


def test_served_settings_leave_a_malformed_entry_for_prepare_to_refuse():
    settings = _settings(field_maps={FIELD_MAP: "maps/cavity_a.edz", "bad": 3})
    served = engine.served_settings(settings, _carry)
    assert served["pyorbit"]["field_maps"] == {FIELD_MAP: "served/maps/cavity_a.edz", "bad": 3}


def test_served_settings_then_prepare_resolve_beside_the_served_deck(tmp_path, mapped_deck):
    served_dir = tmp_path / "view"
    (served_dir / "served" / "maps").mkdir(parents=True)
    shutil.copyfile(mapped_deck, served_dir / "deck.xdxf")
    shutil.copyfile(
        mapped_deck.parent / "maps" / "cavity_a.edz", served_dir / "served/maps/cavity_a.edz"
    )
    served = engine.served_settings(
        _settings(path="MAIN", field_maps={FIELD_MAP: "maps/cavity_a.edz"}), _carry
    )
    prepared = engine.prepare(served_dir / "deck.xdxf", served, model=MODEL)
    assert prepared.field_maps[FIELD_MAP] == (served_dir / "served/maps/cavity_a.edz").resolve()
