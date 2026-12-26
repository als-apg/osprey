"""What each part of a pyAML configuration maps to, on configurations read by hand.

:func:`map_configuration` is pure: each case builds the
:class:`Configuration` that reading would return, with a lattice of a few
elements, and checks the records and the report. Reading through pyAML and
the round trip through the pyAML view are proved in the framework's
``tests/facility/test_pyaml_import.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from osprey_facility.layers.pyaml import mapping
from osprey_facility.layers.pyaml.mapping import (
    Reference,
    map_configuration,
    parse_reference,
    safe_identifier,
)
from osprey_facility.layers.pyaml.reading import CatalogEntry, Configuration, DeckElement

ENERGY = 3.0e9
BRHO = ENERGY / 299792458.0

#: A quadrupole of two slices, a thin corrector, a BPM and a cavity.
ELEMENTS = [
    DeckElement("Q1", 0.2, False),
    DeckElement("Q1", 0.3, False),
    DeckElement("HC1", 0.0, False),
    DeckElement("BPM1", 0.0, False),
    DeckElement("CAV", 0.0, True),
    DeckElement("Q2", 0.5, False),
]


#: Each lattice name's deck positions.
_AT = {"Q1": (0, 1), "HC1": (2,), "BPM1": (3,), "Q2": (5,)}


def _quad(name: str = "Q1", **model: Any) -> dict[str, Any]:
    return {
        "type": "pyaml.magnet.quadrupole",
        "name": name,
        "lattice_names": "Q1",
        "model": {
            "type": "pyaml.magnet.linear_model",
            "unit": "1/m",
            "hardware_unit": "A",
            "powerconverter": "Q1",
            "calibration_factor": 0.02,
            "calibration_offset": 1.5,
            **model,
        },
    }


def _configuration(*devices: dict[str, Any], **read: Any) -> Configuration:
    document = {
        "type": "pyaml.accelerator",
        "facility": "Test Ring",
        "machine": "sr",
        "energy": ENERGY,
        "simulators": [{"type": "pyaml.lattice.simulator", "name": "design", "lattice": "x"}],
        "devices": list(devices),
    }
    configuration = Configuration(
        path=Path("configuration.yaml"),
        document=document,
        energy=ENERGY,
        deck=object(),
        simulator=document["simulators"][0],
        devices=list(devices),
        elements=list(ELEMENTS),
        positions={
            str(d["name"]): _AT[d["lattice_names"]]
            for d in devices
            if d.get("lattice_names") in _AT
        },
    )
    for key, value in read.items():
        setattr(configuration, key, value)
    return configuration


def _gaps(plan: Any) -> list[tuple[str, str]]:
    return [(item.gap, item.element) for item in plan.report.unexpressed]


# -- references -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "parsed"),
    [
        ("SR:Q1:I", Reference("SR:Q1:I", None, None, None)),
        ("SR:Q1:I[A]", Reference("SR:Q1:I", None, "A", None)),
        ("(RB, SP)[A]", Reference("SP", "RB", "A", None)),
        ("(WO)", Reference("WO", None, None, None)),
        ("ORBIT:X@4[mm]", Reference("ORBIT:X", None, "mm", 4)),
        ("srmag/vps-qf1/c04-e/current", Reference("srmag/vps-qf1/c04-e/current", None, None, None)),
    ],
)
def test_each_reference_form_parses(text: str, parsed: Reference) -> None:
    assert parse_reference(text) == parsed


@pytest.mark.parametrize("text", [None, 3, "(A, B, C)", "a b"])
def test_a_reference_that_follows_no_form_is_none(text: Any) -> None:
    assert parse_reference(text) is None


def test_an_identifier_is_made_from_any_name() -> None:
    assert safe_identifier("Test Ring-2") == "Test_Ring_2"
    assert safe_identifier("2nd ring") == "_2nd_ring"


# -- magnets --------------------------------------------------------------------


def test_a_linear_model_inverts_to_the_curve_the_view_reads_back() -> None:
    plan = map_configuration(_configuration(_quad()))

    (record,) = plan.wiring
    gain = 0.02 / (0.5 * BRHO)
    assert record["slices"] == [{"element": "Q1_1"}, {"element": "Q1_2"}]
    assert record["engine"] == {"attribute": "PolynomB", "index": 1}
    linear = record["calibration"]["curve"]["linear"]
    assert linear["gain"] == pytest.approx(gain)
    assert linear["offset"] == pytest.approx(-1.5 * gain)
    assert plan.deck_names == {0: "Q1_1", 1: "Q1_2"}
    assert plan.devices["Q1"]["class"] == "Quadrupole"
    assert plan.channels["Q1"] == {
        "id": "Q1",
        "role": "setpoint",
        "unit": "A",
        "on": {"device": "Q1"},
    }


def test_a_curve_becomes_a_table_and_its_inverse() -> None:
    quad = _quad(curve={"type": "pyaml.magnet.inline_curve", "mat": []})
    plan = map_configuration(_configuration(quad, curves={"Q1": [(0.0, 0.0), (10.0, 2.0)]}))

    calibration = plan.wiring[0]["calibration"]
    value = (2.0 * 0.02 + 1.5) / (0.5 * BRHO)
    assert calibration["curve"]["table"]["grid"] == [0.0, 10.0]
    assert calibration["curve"]["table"]["values"] == pytest.approx([1.5 / (0.5 * BRHO), value])
    assert calibration["inverse"]["table"]["values"] == [0.0, 10.0]


def test_a_corrector_is_scaled_by_its_count_and_an_identity_model_is_one_over_it() -> None:
    corrector = {
        "type": "pyaml.magnet.hcorrector",
        "name": "HC1",
        "lattice_names": "HC1",
        "model": {"type": "pyaml.magnet.identity_model", "unit": "rad", "physics": "HC1:K"},
    }

    plan = map_configuration(_configuration(corrector))

    (record,) = plan.wiring
    assert record["element"] == "HC1"
    assert record["engine"] == {"attribute": "KickAngle", "index": 0}
    assert record["calibration"] == {"curve": {"linear": {"gain": 1.0, "offset": 0.0}}}
    assert plan.channels["HC1:K"]["unit"] == "rad"


def test_a_readback_is_paired_and_wired_beside_its_setpoint() -> None:
    plan = map_configuration(_configuration(_quad(powerconverter="(Q1:RB, Q1:SP)[A]")))

    assert plan.channels["Q1:SP"]["pair"] == "Q1:RB"
    assert "role" not in plan.channels["Q1:RB"]
    assert [record["address"] for record in plan.wiring] == ["Q1:SP", "Q1:RB"]


def test_a_catalog_key_stands_for_its_address_unit_and_range() -> None:
    catalog = {"Q1": CatalogEntry("sr/q1/current", "A", -10.0, 10.0)}

    plan = map_configuration(_configuration(_quad(name="sr/q1/current"), catalog=catalog))

    assert plan.wiring[0]["address"] == "sr/q1/current"
    assert plan.bands == {"sr/q1/current": (-10.0, 10.0)}


def _seeded_limit(plan: Any, facility_dir: Path) -> dict[str, Any]:
    from osprey_connectors import yaml_loader
    from osprey_facility.layers.pyaml.seed import LIMITS_FILE, seed_once

    seed_once(plan, facility_dir)
    (record,) = yaml_loader.safe_load((facility_dir / LIMITS_FILE).read_text())["records"]
    return record


@pytest.mark.parametrize(
    ("low", "high", "mapped", "empty"),
    [
        (-10.0, 10.0, ["sr/q1/current min -10, max 10"], []),
        (-10.0, None, ["sr/q1/current min -10"], ["max: sr/q1/current"]),
        (None, None, [], ["min and max: sr/q1/current"]),
    ],
)
def test_a_seeded_limit_names_the_catalog_range_and_a_missing_side_stays_empty(
    tmp_path: Path, low: float | None, high: float | None, mapped: list[str], empty: list[str]
) -> None:
    catalog = {"Q1": CatalogEntry("sr/q1/current", "A", low, high)}

    plan = map_configuration(_configuration(_quad(name="sr/q1/current"), catalog=catalog))
    record = _seeded_limit(plan, tmp_path)

    assert [
        line.removeprefix("limit from the catalog range: ")
        for line in plan.report.mapped
        if line.startswith("limit ")
    ] == mapped
    assert [
        line.removeprefix("limit ").removesuffix(" (the catalog states no range)")
        for line in plan.report.empty
        if line.startswith("limit ")
    ] == empty
    stated = {
        key: value for key, value in (("min_value", low), ("max_value", high)) if value is not None
    }
    assert {key: record[key] for key in ("min_value", "max_value") if key in record} == stated
    assert record["writable"] is (low is not None and high is not None)


def test_a_magnet_is_a_device_of_its_own_name_whatever_its_setpoint_is_called() -> None:
    plan = map_configuration(_configuration(_quad(name="QF")))

    assert _gaps(plan) == []
    assert "QF" in plan.devices
    assert plan.channels["Q1"]["on"] == {"device": "QF"}


def test_an_octupole_is_a_device_of_its_class_on_the_octupole_term() -> None:
    octupole = _quad(name="O1") | {"type": "pyaml.magnet.octupole"}
    plan = map_configuration(_configuration(octupole))

    assert _gaps(plan) == []
    assert plan.devices["O1"]["class"] == "Octupole"
    assert plan.wiring[0]["engine"] == {"attribute": "PolynomB", "index": 3}


@pytest.mark.parametrize(
    ("kind", "klass", "index"),
    [
        ("skewquad", "SkewQuadrupole", 1),
        ("skewsext", "SkewSextupole", 2),
        ("skewoctu", "SkewOctupole", 3),
    ],
)
def test_a_skew_magnet_is_a_device_of_its_class_on_the_skew_term(
    kind: str, klass: str, index: int
) -> None:
    skew = _quad(name="S1") | {"type": f"pyaml.magnet.{kind}"}
    plan = map_configuration(_configuration(skew))

    assert _gaps(plan) == []
    assert plan.devices["S1"]["class"] == klass
    assert plan.wiring[0]["engine"] == {"attribute": "PolynomA", "index": index}


# -- combined-function magnets -----------------------------------------------------


def _combined(name: str = "Q2", **model: Any) -> dict[str, Any]:
    """A magnet of four strengths, each on a channel holding the strength itself."""
    return {
        "type": "pyaml.magnet.cfm_magnet",
        "name": name,
        "mapping": [["B0", "Q2-H"], ["A0", "Q2-V"], ["A1", "Q2-SQ"], ["B2", "Q2-S"]],
        "model": {
            "type": "pyaml.magnet.identity_cfm_model",
            "multipoles": ["B0", "A0", "A1", "B2"],
            "units": ["rad", "rad", "m-1", "m-2"],
            "physics": ["M:H", "M:V", "M:SQ", "(M:S:RB, M:S)"],
            **model,
        },
    }


def _read_combined(section: dict[str, Any]) -> Configuration:
    return _configuration(section, positions={str(section["name"]): _AT[str(section["name"])]})


def test_a_combined_function_magnet_is_one_device_and_one_per_strength() -> None:
    plan = map_configuration(_read_combined(_combined()))

    assert _gaps(plan) == []
    assert {name: record["class"] for name, record in plan.devices.items()} == {
        "Q2": "CombinedFunctionMagnet",
        "Q2-H": "HCorrector",
        "Q2-V": "VCorrector",
        "Q2-SQ": "SkewQuadrupole",
        "Q2-S": "Sextupole",
    }
    assert plan.relations == [
        {
            "id": f"{strength}-part-of-Q2",
            "type": "part_of",
            "subject": {"device": strength},
            "object": {"device": "Q2"},
        }
        for strength in ("Q2-H", "Q2-V", "Q2-SQ", "Q2-S")
    ]


def test_each_strength_is_a_channel_on_its_own_device_wired_to_the_one_element() -> None:
    plan = map_configuration(_read_combined(_combined()))

    assert {address: record["on"] for address, record in plan.channels.items()} == {
        "M:H": {"device": "Q2-H"},
        "M:V": {"device": "Q2-V"},
        "M:SQ": {"device": "Q2-SQ"},
        "M:S": {"device": "Q2-S"},
        "M:S:RB": {"device": "Q2-S"},
    }
    assert plan.channels["M:S"]["pair"] == "M:S:RB"
    assert plan.channels["M:SQ"]["unit"] == "m-1"
    assert {record["element"] for record in plan.wiring} == {"Q2"}
    assert {record["address"]: record["engine"] for record in plan.wiring} == {
        "M:H": {"attribute": "KickAngle", "index": 0},
        "M:V": {"attribute": "KickAngle", "index": 1},
        "M:SQ": {"attribute": "PolynomA", "index": 1},
        "M:S": {"attribute": "PolynomB", "index": 2},
        "M:S:RB": {"attribute": "PolynomB", "index": 2},
    }


def test_a_strength_channel_holds_the_integrated_strength() -> None:
    plan = map_configuration(_read_combined(_combined()))

    gains = {
        record["address"]: record["calibration"]["curve"]["linear"]["gain"]
        for record in plan.wiring
    }
    # a kick is the channel's value; a multipole term is it over the element's 0.5 m
    assert gains["M:H"] == gains["M:V"] == 1.0
    assert gains["M:SQ"] == gains["M:S"] == pytest.approx(2.0)


def test_an_array_names_a_strength_as_any_other_magnet() -> None:
    read = _read_combined(_combined())
    read.arrays = {"HCorr": ["Q2-H"], "All": ["Q2"]}

    plan = map_configuration(read)

    assert plan.groups["HCorr"] == {"id": "HCorr", "members": ["Q2-H"]}
    assert _gaps(plan) == [(mapping.VIEW_SCOPE, "All")]


@pytest.mark.parametrize(
    ("section", "gap"),
    [
        (
            _combined(type="pyaml.magnet.linear_cfm_model", matrix={"mat": [[1.0]]}),
            mapping.MATRIX_CALIBRATION,
        ),
        (_combined(physics=None, powerconverters=["A", "B", "C", "D"]), mapping.COMBINED_FUNCTION),
        (_combined(multipoles=["B0", "A0", "A1", "B2", "B3"]), mapping.COMBINED_FUNCTION),
        (_combined(name="Q1"), mapping.COMBINED_FUNCTION),
        (_combined(physics=["M:H", "M:V", "M:SQ", "WAVE@3"]), mapping.WAVEFORM_INDEX),
    ],
)
def test_a_combined_function_magnet_the_file_cannot_hold_writes_nothing(
    section: dict[str, Any], gap: str
) -> None:
    read = _read_combined(section)
    read.arrays = {"HCorr": ["Q2-H"]}

    plan = map_configuration(read)

    assert (gap, section["name"]) in _gaps(plan)
    assert plan.devices == {}
    assert plan.relations == []
    assert plan.wiring == []
    # the strength an array names is reported with its magnet, not once more
    assert [element for _, element in _gaps(plan) if element == "HCorr"] == ["HCorr"]


@pytest.mark.parametrize(
    ("change", "gap"),
    [
        ({"crosstalk": 0.98}, mapping.CROSSTALK),
        ({"powerconverter": "Q1:I@2"}, mapping.WAVEFORM_INDEX),
        ({"type": "pyaml.magnet.spline_model"}, mapping.CURVE_MODEL),
        ({"curve": {"type": "pyaml.magnet.csv_curve"}}, mapping.CURVE_MODEL),
    ],
)
def test_a_model_the_file_cannot_hold_writes_no_magnet(change: dict[str, Any], gap: str) -> None:
    plan = map_configuration(_configuration(_quad(**change)))

    assert (gap, "Q1") in _gaps(plan)
    assert plan.devices == {}
    assert plan.wiring == []


def _second_quad(**model: Any) -> dict[str, Any]:
    return _quad(name="Q2", **model) | {"lattice_names": "Q2"}


def test_a_second_magnet_on_one_setpoint_shares_its_wiring_record() -> None:
    plan = map_configuration(_configuration(_quad(), _second_quad()))

    assert _gaps(plan) == []
    assert list(plan.devices) == ["Q1", "Q2"]
    assert plan.channels["Q1"]["on"] == {"device": "Q1"}
    (record,) = plan.wiring
    assert record["slices"] == [
        {"element": "Q1_1", "device": "Q1"},
        {"element": "Q1_2", "device": "Q1"},
        {"element": "Q2", "device": "Q2"},
    ]
    assert "element" not in record


def test_a_shared_setpoint_s_second_calibration_is_its_slices_factor() -> None:
    """Q2 is as long as Q1, so twice the calibration factor is twice the strength."""
    plan = map_configuration(_configuration(_quad(), _second_quad(calibration_factor=0.04)))

    assert _gaps(plan) == []
    (record,) = plan.wiring
    assert record["slices"][2] == {"element": "Q2", "device": "Q2", "factor": pytest.approx(2.0)}


@pytest.mark.parametrize(
    ("second", "reason"),
    [
        (_quad(name="Q1B"), "on a lattice element that one drives"),
        (_second_quad(calibration_offset=0.5), "under a calibration that is no multiple of its"),
        (
            _second_quad() | {"type": "pyaml.magnet.sextupole"},
            "as another kind of magnet",
        ),
    ],
    ids=["same-element", "other-zero", "other-kind"],
)
def test_a_second_magnet_one_wiring_record_cannot_hold_is_not_written(
    second: dict[str, Any], reason: str
) -> None:
    plan = map_configuration(_configuration(_quad(), second))

    (item,) = plan.report.unexpressed
    assert (item.gap, item.element) == (mapping.SHARED_SETPOINT, second["name"])
    assert item.reason == f"shares setpoint Q1 with Q1 {reason}"
    assert list(plan.devices) == ["Q1"]
    assert plan.wiring[0]["slices"] == [{"element": "Q1_1"}, {"element": "Q1_2"}]


def test_an_unlocated_magnet_is_reported_with_pyamls_reason() -> None:
    read = _configuration(_quad(), unlocated={"Q1": "Q1 not found"}, positions={})

    plan = map_configuration(read)

    assert (mapping.UNSUPPORTED, "Q1") in _gaps(plan)
    assert str(plan.report.unexpressed[0]) == "Q1: lattice: Q1 not found [unsupported]"


# -- other devices ----------------------------------------------------------------


def test_a_bpm_wires_its_planes_and_reports_offsets_it_drops() -> None:
    bpm = {
        "type": "pyaml.diagnostics.bpm",
        "name": "BPM1",
        "lattice_names": "BPM1",
        "x_pos": "BPM1:X[mm]",
        "y_pos": "BPM1:Y[mm]",
        "tilt": "BPM1:TILT",
    }

    plan = map_configuration(_configuration(bpm))

    assert [record["engine"] for record in plan.wiring] == [{"axis": "x"}, {"axis": "y"}]
    assert plan.channels["BPM1:X"]["unit"] == "mm"
    assert (mapping.BPM_OFFSET, "BPM1") in _gaps(plan)


def test_the_rf_plant_drives_every_cavity_in_hz() -> None:
    rf = {"type": "pyaml.rf.rf_plant", "name": "DEFAULT_RF_PLANT", "masterclock": "RF:F[MHz]"}

    plan = map_configuration(_configuration(rf))

    (record,) = plan.wiring
    assert record == {
        "address": "RF:F",
        "element": "CAV",
        "engine": {"attribute": "Frequency"},
        "calibration": {"curve": {"linear": {"gain": 1.0e6, "offset": 0.0}}},
    }
    assert plan.instruments == {"rf": "RF:F"}
    assert _gaps(plan) == []


def test_the_tune_monitor_wires_the_models_tune() -> None:
    tune = {
        "type": "pyaml.diagnostics.tune_monitor",
        "name": "BETATRON_TUNE",
        "tune_h": "TUNE:H",
        "tune_v": "TUNE:V",
    }

    plan = map_configuration(_configuration(tune))

    assert [record["engine"] for record in plan.wiring] == [
        {"attribute": "tune", "axis": "x"},
        {"attribute": "tune", "axis": "y"},
    ]
    assert plan.instruments == {"tune": "TUNE:H"}


@pytest.mark.parametrize(
    ("section", "gap"),
    [
        ({"type": "pyaml.magnet.cfm_magnet", "name": "O1", "mapping": []}, mapping.UNSUPPORTED),
        ({"type": "pyaml.tuning_tools.bba", "name": "O1"}, mapping.MEASUREMENT_TOOL),
        ({"type": "my.own.thing", "name": "O1"}, mapping.UNSUPPORTED),
    ],
)
def test_a_section_with_no_record_is_named_under_its_gap(section: dict[str, Any], gap: str) -> None:
    plan = map_configuration(_configuration(section))

    assert _gaps(plan) == [(gap, "O1")]


# -- arrays, tools and the report -------------------------------------------------


def test_a_tool_names_its_arrays_as_roles_and_its_steps() -> None:
    tool = {
        "type": "pyaml.tuning_tools.tune_response_matrix",
        "name": "DEFAULT_TUNE_RESPONSE_MATRIX",
        "quad_array_name": "Q",
        "betatron_tune_name": "BETATRON_TUNE",
        "quad_delta": 1.0e-3,
    }
    tune = {
        "type": "pyaml.diagnostics.tune_monitor",
        "name": "BETATRON_TUNE",
        "tune_h": "TUNE:H",
        "tune_v": "TUNE:V",
    }
    read = _configuration(_quad(), tune, tool)
    read.arrays = {"Q": ["Q1"]}

    plan = map_configuration(read)

    assert plan.groups == {"Q": {"id": "Q", "members": ["Q1"]}}
    assert plan.kinds == ["trm"]
    assert plan.roles == {"quad": "Q"}
    assert plan.steps == {"quad_delta": 1.0e-3}
    assert _gaps(plan) == []


def test_a_magnet_in_no_role_group_is_in_the_view_all_the_same() -> None:
    plan = map_configuration(_configuration(_quad()))

    assert _gaps(plan) == []


def test_the_report_lists_each_gap_under_its_heading() -> None:
    plan = map_configuration(_configuration(_quad(crosstalk=0.9), _quad(name="Q2", crosstalk=0.8)))

    lines = plan.report.lines()

    at = lines.index("could not express: 2")
    assert lines[at + 1 :] == ["  crosstalk: 2", "    Q1: crosstalk 0.9", "    Q2: crosstalk 0.8"]
    assert plan.report.gaps() == {mapping.CROSSTALK: 2}
