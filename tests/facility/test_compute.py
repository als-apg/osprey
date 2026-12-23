"""Stage S6 and the in-memory build, on synthetic decks."""

from __future__ import annotations

import copy
import io
from pathlib import Path
from typing import Any

import at
import pytest
import yaml

from osprey.cli.facility_report import validate_facility
from osprey_facility import compute
from osprey_facility.build import (
    LATER_STAGES,
    build_facility,
    build_facility_with_warnings,
)
from osprey_facility.errors import FacilityBuildError
from osprey_facility.records import FacilityRecords
from osprey_facility.simulated import server_health_addresses
from osprey_facility.validate import StageReport, run_stages
from tests._builds import FRAMEWORK_CHECKS

QUAD = "Quadrupole"
BPM = "BeamPositionMonitor"
SETTING = {"attribute": "PolynomB", "index": 1}
READING = {"attribute": "PolynomB", "index": 0}
#: Another quantity of an element than :data:`SETTING`, for a second record that writes it.
OTHER_QUANTITY = {"attribute": "PolynomA", "index": 1}

#: The periodic deck: QF split in two halves at its start and end.
QF_HALF = 0.25
SR_LENGTH = 3.8
#: How ``:.9g`` prints (SR_LENGTH + 13e-6) % SR_LENGTH.
WRAPPED = "1.3e-05"


def _sr_deck(path: Path) -> None:
    """QFA 0-0.25, M1, D, QD 1.25-1.55, D, M2 + BPM1 at 2.55, D, M3, QFB 3.55-3.8.

    The three drifts share the name ``D``; nothing wires them.
    """
    _save(
        path,
        [
            at.Quadrupole("QFA", QF_HALF, 1.1),
            at.Marker("M1"),
            at.Drift("D", 1.0),
            at.Quadrupole("QD", 0.3, -1.0),
            at.Drift("D", 1.0),
            at.Marker("M2"),
            at.Monitor("BPM1"),
            at.Drift("D", 1.0),
            at.Marker("M3"),
            at.Quadrupole("QFB", QF_HALF, 1.1),
        ],
    )


def _line_deck(path: Path) -> None:
    """M0 at 0, Q1 at 1.0-1.2, BPM at 2.2."""
    _save(
        path,
        [
            at.Marker("M0"),
            at.Drift("DL", 1.0),
            at.Quadrupole("Q1", 0.2, 0.9),
            at.Drift("DL2", 1.0),
            at.Monitor("LBPM"),
        ],
    )


def _save(path: Path, elements: list[Any]) -> None:
    lattice = at.Lattice(elements, energy=3e9, particle="electron", periodicity=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    at.save_lattice(lattice, str(path))


def _setpoint(address: str, device: str) -> dict[str, Any]:
    return {"id": address, "role": "setpoint", "on": {"device": device}}


def _tree() -> dict[str, Any]:
    """Model SR (periodic) with spans SR > SR/A, SR/B; model LINE (single_pass)."""
    return {
        "records/places.yaml": [
            {"id": "SR", "span": {"model": "SR", "from_marker": "M1"}},
            {"id": "SR/A", "span": {"model": "SR", "from_marker": "M1", "to_marker": "M2"}},
            {"id": "SR/B", "span": {"model": "SR", "from_marker": "M2", "to_marker": "M1"}},
            {"id": "LINE", "span": {"model": "LINE", "from_marker": "M0"}},
        ],
        "records/devices.yaml": [
            {"id": "SR/QF", "class": QUAD},
            {"id": "SR/QD", "class": QUAD},
            {"id": "SR/BPM1", "class": BPM},
            {"id": "LINE/Q1", "class": QUAD},
            {"id": "SR/SPARE", "class": QUAD},
        ],
        "records/channels.yaml": [
            _setpoint("QF:SP", "SR/QF"),
            _setpoint("QD:SP", "SR/QD"),
            {"id": "BPM1:X", "on": {"device": "SR/BPM1"}},
            _setpoint("LQ:SP", "LINE/Q1"),
        ],
        "records/groups.yaml": [{"id": "SR/QUADS", "members": ["SR/QF", "SR/QD"]}],
        "simulation/models.yaml": [
            {
                "name": "SR",
                "engine": "pyat",
                "deck": "simulation/decks/sr.json",
                "wiring": [
                    {
                        "inputs": [{"address": "QF:SP"}],
                        "slices": [{"element": "QFA"}, {"element": "QFB"}],
                        "engine": SETTING,
                    },
                    {"inputs": [{"address": "QD:SP"}], "element": "QD", "engine": SETTING},
                    {"reads": [{"address": "BPM1:X"}], "element": "BPM1", "engine": READING},
                ],
            },
            {
                "name": "LINE",
                "engine": "pyat",
                "deck": "simulation/decks/line.json",
                "settings": {
                    "pyat": {
                        "solve": "single_pass",
                        "twiss_in": {"beta": [5.0, 3.0], "alpha": [0.0, 0.0]},
                    }
                },
                "wiring": [{"inputs": [{"address": "LQ:SP"}], "element": "Q1", "engine": SETTING}],
            },
        ],
    }


def _write(root: Path, files: dict[str, Any]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    _sr_deck(root / "simulation" / "decks" / "sr.json")
    _line_deck(root / "simulation" / "decks" / "line.json")
    return root


def _run(tmp_path: Path, files: dict[str, Any]) -> StageReport:
    return run_stages(
        _write(tmp_path / "facility", files),
        project_name="p",
        later=LATER_STAGES,
        extra_checks=FRAMEWORK_CHECKS,
    )


def _lines(result: StageReport) -> list[str]:
    return [error.format_message() for error in result.errors]


def _ok(tmp_path: Path, files: dict[str, Any]) -> dict[str, Any]:
    result = _run(tmp_path, files)
    assert result.ok, _lines(result)
    document = result.validated.document
    assert document is not None
    return document


def _warnings(tmp_path: Path, files: dict[str, Any]) -> list[str]:
    result = _run(tmp_path, files)
    assert result.ok, _lines(result)
    return [warning.line for warning in result.validated.warnings]


def _devices(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {device["id"]: device for device in document["devices"]}


def _stops(tmp_path: Path, files: dict[str, Any]) -> list[tuple[str, str, str]]:
    result = _run(tmp_path, files)
    assert result.failed == "compute", _lines(result)
    return [(e.kind, e.record_kind, e.record_id) for e in result.errors]


def _model(files: dict[str, Any], name: str) -> dict[str, Any]:
    return next(model for model in files["simulation/models.yaml"] if model["name"] == name)


@pytest.fixture
def built(tmp_path: Path) -> dict[str, dict[str, Any]]:
    return _devices(_ok(tmp_path, _tree()))


class TestPositions:
    def test_a_split_magnet_takes_the_short_arc_through_the_end(self, built):
        qf = built["SR/QF"]
        assert qf["model"] == "SR"
        assert qf["s"] == pytest.approx(SR_LENGTH - QF_HALF, abs=1e-12)
        assert qf["length"] == pytest.approx(2 * QF_HALF, abs=1e-12)

    def test_one_element_gives_its_entrance_and_length(self, built):
        assert (built["SR/QD"]["s"], built["SR/QD"]["length"]) == pytest.approx((1.25, 0.3))

    def test_a_single_pass_model_takes_lowest_entrance_to_highest_exit(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"].append({"id": "LINE/PAIR", "class": QUAD})
        files["records/channels.yaml"].append(_setpoint("LP:SP", "LINE/PAIR"))
        _model(files, "LINE")["wiring"].append(
            {
                "inputs": [{"address": "LP:SP"}],
                "slices": [{"element": "Q1"}, {"element": "M0"}],
                "engine": OTHER_QUANTITY,
            }
        )
        pair = _devices(_ok(tmp_path, files))["LINE/PAIR"]
        assert (pair["s"], pair["length"]) == pytest.approx((0.0, 1.2), abs=1e-12)

    def test_a_device_without_wiring_has_no_position(self, built):
        assert not {"model", "s", "length"} & set(built["SR/SPARE"])

    def test_repeated_names_of_unwired_elements_build(self, built):
        assert built["SR/BPM1"]["s"] == pytest.approx(2.55, abs=1e-12)

    def test_computed_slots_are_recorded(self, built):
        defaults = built["SR/QD"]["provenance"]["defaults"]
        assert {"model", "s", "length", "ordinalInModel", "ordinalInPlace"} <= set(defaults)


class TestSpans:
    def test_the_deepest_containing_span_places_the_device(self, built):
        assert built["SR/QD"]["place"] == "SR/A"
        assert built["SR/QD"]["provenance"]["place_from"] == "span"

    def test_a_span_wraps_on_a_periodic_model(self, built):
        assert built["SR/QF"]["place"] == "SR/B"

    def test_spans_are_half_open(self, built):
        assert built["SR/BPM1"]["place"] == "SR/B"

    def test_a_span_places_only_its_own_model_devices(self, built):
        assert built["LINE/Q1"]["s"] == pytest.approx(1.0, abs=1e-12)
        assert built["LINE/Q1"]["place"] == "LINE"

    def test_overlapping_spans_of_one_level_stop(self, tmp_path):
        files = _tree()
        files["records/places.yaml"].append(
            {"id": "SR/C", "span": {"model": "SR", "from_marker": "M3"}}
        )
        assert _stops(tmp_path, files) == [("span-invalid", "place", "SR/C")]

    def test_an_absent_marker_stops(self, tmp_path):
        files = _tree()
        files["records/places.yaml"][1]["span"]["to_marker"] = "NOPE"
        result = _run(tmp_path, files)
        assert _lines(result) == [
            "facility: span-invalid: place SR/A — `span.to_marker`: element NOPE is not in "
            "the deck of model SR; fix: name a marker that appears once in the deck"
        ]

    def test_a_repeated_marker_stops(self, tmp_path):
        files = _tree()
        files["records/places.yaml"][1]["span"]["to_marker"] = "D"
        assert _stops(tmp_path, files) == [("span-invalid", "place", "SR/A")]

    def test_a_span_on_a_deckless_model_stops(self, tmp_path):
        files = _tree()
        files["simulation/models.yaml"].append({"name": "PLAIN", "engine": "pyat", "wiring": []})
        files["records/places.yaml"].append(
            {"id": "OTHER", "span": {"model": "PLAIN", "from_marker": "M0"}}
        )
        assert _stops(tmp_path, files) == [("span-invalid", "place", "OTHER")]

    def test_a_backwards_span_on_a_single_pass_model_stops(self, tmp_path):
        files = _tree()
        files["records/places.yaml"][3]["span"] = {
            "model": "LINE",
            "from_marker": "LBPM",
            "to_marker": "M0",
        }
        assert _stops(tmp_path, files) == [("span-invalid", "place", "LINE")]

    def test_validate_prints_the_span_stop(self, tmp_path):
        files = _tree()
        files["records/places.yaml"][1]["span"]["to_marker"] = "NOPE"
        stream = io.StringIO()
        code = validate_facility(
            _write(tmp_path / "facility", files),
            project_name="p",
            file=stream,
            extra_checks=FRAMEWORK_CHECKS,
        )
        assert code == 1
        assert stream.getvalue().splitlines() == [
            "facility: span-invalid: place SR/A — `span.to_marker`: element NOPE is not in "
            "the deck of model SR; fix: name a marker that appears once in the deck"
        ]


class TestPlaces:
    @pytest.mark.parametrize(
        ("hand_place", "place", "place_from"),
        [
            pytest.param("SR", "SR/A", "span", id="ancestor-hand-place-is-refined"),
            pytest.param("SR/B", "SR/B", "authored", id="authored-contradiction-is-recorded"),
        ],
    )
    def test_a_hand_place_builds_and_records_where_it_came_from(
        self, tmp_path, hand_place, place, place_from
    ):
        files = _tree()
        files["records/devices.yaml"][1]["place"] = hand_place
        qd = _devices(_ok(tmp_path, files))["SR/QD"]
        assert qd["place"] == place
        assert qd["provenance"]["place_from"] == place_from

    def test_an_imported_contradiction_stops(self, tmp_path):
        files = _tree()
        files["imported/mml/devices.yaml"] = [{"id": "SR/QD", "place": "SR/B"}]
        assert _stops(tmp_path, files) == [("place-conflict", "device", "SR/QD")]

    def test_an_imported_place_under_a_span_that_holds_it_stands(self, tmp_path):
        files = _tree()
        for place in files["records/places.yaml"]:
            if place["id"] in ("SR/A", "SR/B"):
                del place["span"]
        files["imported/mml/devices.yaml"] = [{"id": "SR/QD", "place": "SR/B"}]
        qd = _devices(_ok(tmp_path, files))["SR/QD"]
        assert qd["place"] == "SR/B"
        assert qd["provenance"]["place_from"] == "imported"

    def test_an_imported_place_its_span_agrees_with_is_the_span(self, tmp_path):
        files = _tree()
        files["imported/mml/devices.yaml"] = [{"id": "SR/QD", "place": "SR/A"}]
        qd = _devices(_ok(tmp_path, files))["SR/QD"]
        assert qd["place"] == "SR/A"
        assert qd["provenance"]["place_from"] == "span"

    def test_an_imported_place_no_span_holds_is_recorded_imported(self, tmp_path):
        files = _tree()
        files["imported/mml/devices.yaml"] = [{"id": "SR/SPARE", "place": "SR/B"}]
        spare = _devices(_ok(tmp_path, files))["SR/SPARE"]
        assert spare["place"] == "SR/B"
        assert spare["provenance"]["place_from"] == "imported"

    def test_a_fix_keeps_an_imported_place(self, tmp_path):
        files = _tree()
        files["imported/mml/devices.yaml"] = [{"id": "SR/QD", "place": "SR/B"}]
        files["provenance/fixes.yaml"] = {
            "schema": "osprey.facility.fixes/1",
            "fixes": [
                {
                    "op": "set",
                    "kind": "device",
                    "id": "SR/QD",
                    "fields": {"place": "SR/B"},
                    "was": {"place": {"mml": "SR/B"}},
                    "why": "The magnet is counted with its downstream neighbours.",
                }
            ],
        }
        qd = _devices(_ok(tmp_path, files))["SR/QD"]
        assert qd["place"] == "SR/B"
        assert qd["provenance"]["place_from"] == "fix"
        assert [fix["op"] for fix in qd["provenance"]["fixes"]] == ["set"]

    def test_a_device_without_s_or_place_has_no_place_from(self, built):
        assert "place" not in built["SR/SPARE"]
        assert "place_from" not in built["SR/SPARE"]["provenance"]


class TestStatedPositions:
    def test_a_stated_s_of_an_unwired_device_is_placed_by_its_span(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][4].update(model="SR", s=2.0)
        spare = _devices(_ok(tmp_path, files))["SR/SPARE"]
        assert (spare["model"], spare["s"]) == ("SR", 2.0)
        assert spare["place"] == "SR/A"
        assert spare["provenance"]["place_from"] == "span"
        assert spare["ordinalInPlace"] == 2
        assert spare["ordinalInModel"] == 2
        assert "length" not in spare
        assert not {"model", "s"} & set(spare["provenance"]["defaults"])

    def test_a_stated_s_without_a_model_is_numbered_in_no_model(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][4]["s"] = 2.0
        spare = _devices(_ok(tmp_path, files))["SR/SPARE"]
        assert spare["s"] == 2.0
        assert not {"model", "place", "ordinalInModel", "ordinalInPlace"} & set(spare)

    def test_a_wired_device_stating_its_computed_s_builds(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][1].update(model="SR", s=1.25)
        qd = _devices(_ok(tmp_path, files))["SR/QD"]
        assert (qd["model"], qd["s"]) == ("SR", 1.25)
        assert qd["length"] == pytest.approx(0.3)
        defaults = set(qd["provenance"]["defaults"])
        assert "length" in defaults
        assert not {"model", "s"} & defaults
        assert _warnings(tmp_path / "again", files) == []

    def test_a_periodic_s_agrees_modulo_the_deck_length(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][0]["s"] = -QF_HALF
        result = _run(tmp_path, files)
        assert result.ok, _lines(result)
        qf = _devices(result.validated.document)["SR/QF"]
        assert qf["s"] == -QF_HALF
        assert qf["ordinalInModel"] == 2
        assert [(w.kind, w.record_kind, w.record_id) for w in result.validated.warnings] == [
            ("place-wrapped", "device", "SR/QF")
        ]

    def test_a_stated_length_without_s_is_carried(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][4]["length"] = 0.4
        spare = _devices(_ok(tmp_path, files))["SR/SPARE"]
        assert spare["length"] == 0.4
        assert "s" not in spare

    def test_a_wired_device_stating_another_s_stops(self, tmp_path):
        files = _tree()
        files["imported/mml/devices.yaml"] = [{"id": "SR/QD", "s": 99.0}]
        assert _lines(_run(tmp_path, files)) == [
            "facility: place-conflict: device SR/QD — layer mml states s 99 in model SR, but "
            "the deck puts the device at s 1.25; fix: drop `s` from the layer, or add a fix "
            "`set` of the deck's value"
        ]

    def test_a_wired_device_stating_another_model_stops(self, tmp_path):
        files = _tree()
        files["imported/mml/devices.yaml"] = [{"id": "SR/QD", "model": "LINE"}]
        assert _stops(tmp_path, files) == [("place-conflict", "device", "SR/QD")]

    def test_a_stated_s_past_the_end_of_a_periodic_deck_wraps(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][4].update(model="SR", s=SR_LENGTH + 2.0)
        spare = _devices(_ok(tmp_path, files))["SR/SPARE"]
        assert spare["s"] == SR_LENGTH + 2.0
        assert spare["place"] == "SR/A"
        assert (spare["ordinalInPlace"], spare["ordinalInModel"]) == (2, 2)
        result = _run(tmp_path / "again", files)
        assert [(w.kind, w.record_kind, w.record_id) for w in result.validated.warnings] == [
            ("place-wrapped", "device", "SR/SPARE")
        ]

    def test_a_stated_s_outside_a_single_pass_deck_stops(self, tmp_path):
        files = _tree()
        files["imported/mml/devices.yaml"] = [{"id": "SR/SPARE", "model": "LINE", "s": 9.0}]
        result = _run(tmp_path, files)
        assert _lines(result) == [
            "facility: place-conflict: device SR/SPARE — layer mml states s 9 in model LINE, "
            "outside its deck of length 2.2; fix: state an s inside the deck, or drop it"
        ]
        assert result.validated.warnings == []

    def test_a_stated_s_just_past_a_periodic_deck_warns_once_per_device(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][4].update(model="SR", s=SR_LENGTH + 13e-6)
        files["records/devices.yaml"].append(
            {"id": "SR/SPARE2", "class": QUAD, "model": "SR", "s": SR_LENGTH + 13e-6}
        )
        # Nine significant digits show the float residue of the modulo.
        assert _warnings(tmp_path, files) == [
            f"facility: place-wrapped: device {device} — layer authored states s 3.800013 in "
            "periodic model SR, outside its deck of length 3.8; the device is placed at "
            f"s {WRAPPED}; fix: state an s within [0, 3.8], or drop it"
            for device in ("SR/SPARE", "SR/SPARE2")
        ]

    @pytest.mark.parametrize("s", [2.0, 0.0, SR_LENGTH])
    def test_a_stated_s_inside_a_periodic_deck_does_not_warn(self, tmp_path, s):
        files = _tree()
        files["records/devices.yaml"][4].update(model="SR", s=s)
        assert _warnings(tmp_path, files) == []

    def test_a_negative_stated_s_on_a_periodic_deck_warns(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][4].update(model="SR", s=-0.5)
        assert _warnings(tmp_path, files) == [
            "facility: place-wrapped: device SR/SPARE — layer authored states s -0.5 in "
            "periodic model SR, outside its deck of length 3.8; the device is placed at "
            "s 3.3; fix: state an s within [0, 3.8], or drop it"
        ]

    def test_a_failing_stage_keeps_its_stops_and_a_wrap_does_not_hide_them(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][4].update(model="SR", s=-0.5)
        files["records/devices.yaml"].append(
            {"id": "LINE/SPARE", "class": QUAD, "model": "LINE", "s": 9.0}
        )
        result = _run(tmp_path, files)
        assert _lines(result) == [
            "facility: place-conflict: device LINE/SPARE — layer authored states s 9 in "
            "model LINE, outside its deck of length 2.2; fix: state an s inside the deck, "
            "or drop it"
        ]

    def test_the_build_returns_the_warnings_beside_the_file(self, tmp_path):
        files = _tree()
        files["records/devices.yaml"][4].update(model="SR", s=-0.5)
        root = _write(tmp_path / "facility", files)
        document, warnings = build_facility_with_warnings(
            root, project_name="p", extra_checks=FRAMEWORK_CHECKS
        )
        assert document == build_facility(root, project_name="p", extra_checks=FRAMEWORK_CHECKS)
        assert [w.record_id for w in warnings] == ["SR/SPARE"]
        stream = io.StringIO()
        assert (
            validate_facility(root, project_name="p", file=stream, extra_checks=FRAMEWORK_CHECKS)
            == 0
        )
        assert stream.getvalue().splitlines() == [w.line for w in warnings]


class TestOrdinals:
    def test_per_class_in_model_and_in_place(self, built):
        assert built["SR/QD"]["ordinalInModel"] == 1
        assert built["SR/QF"]["ordinalInModel"] == 2
        assert built["SR/QD"]["ordinalInPlace"] == 1
        assert built["SR/QF"]["ordinalInPlace"] == 1

    def test_no_ordinal_crosses_models(self, built):
        assert built["LINE/Q1"]["ordinalInModel"] == 1

    def test_a_device_without_s_has_no_ordinal(self, built):
        assert not {"ordinalInModel", "ordinalInPlace"} & set(built["SR/SPARE"])

    def test_ties_break_by_id(self):
        devices = [
            {"id": "B", "class": QUAD, "model": "SR", "s": 1.0, "place": "SR"},
            {"id": "A", "class": QUAD, "model": "SR", "s": 1.0, "place": "SR"},
            {"id": "C", "class": BPM, "model": "SR", "s": 0.5},
        ]
        assert compute.compute_ordinals(devices) == {
            "A": {"ordinalInModel": 1, "ordinalInPlace": 1},
            "B": {"ordinalInModel": 2, "ordinalInPlace": 2},
            "C": {"ordinalInModel": 1},
        }


class TestGroups:
    def test_a_device_lists_the_groups_naming_it(self, built):
        assert built["SR/QD"]["groups"] == ["SR/QUADS"]
        assert "groups" not in built["SR/BPM1"]

    def test_resolve_groups_sorts(self):
        groups = [{"id": "Z", "members": ["A"]}, {"id": "Y", "members": ["A", "B"]}]
        assert compute.resolve_groups(groups) == {"A": ["Y", "Z"], "B": ["Y"]}


class TestWiringConflicts:
    def test_an_address_wired_by_two_models(self, tmp_path):
        files = _tree()
        _model(files, "LINE")["wiring"].append(
            {"inputs": [{"address": "QD:SP"}], "element": "Q1", "engine": OTHER_QUANTITY}
        )
        assert ("wiring-conflict", "channel", "QD:SP") in _stops(tmp_path, files)

    def test_a_device_wired_in_two_models(self, tmp_path):
        files = _tree()
        files["records/channels.yaml"].append(_setpoint("QD2:SP", "SR/QD"))
        _model(files, "LINE")["wiring"].append(
            {"inputs": [{"address": "QD2:SP"}], "element": "Q1", "engine": OTHER_QUANTITY}
        )
        assert _stops(tmp_path, files) == [("wiring-conflict", "device", "SR/QD")]

    def test_a_wired_element_repeated_in_its_deck(self, tmp_path):
        files = _tree()
        _model(files, "SR")["wiring"][0]["slices"].append({"element": "D"})
        assert _stops(tmp_path, files) == [
            ("wiring-conflict", "wiring", "SR/SR/QF/QFA+2.PolynomB[1]")
        ]


def _wire_element(files: dict[str, Any], where: str, element: str) -> str:
    """Point one wiring record's element at ``element``; return the record's id.

    The id names the record's first element and how many more it sets.
    """
    wiring = _model(files, "SR")["wiring"]
    if where == "element":
        wiring[1]["element"] = element
        return f"SR/SR/QD/{element}.PolynomB[1]"
    if where == "first slice":
        wiring[0]["slices"][0]["element"] = element
        return f"SR/SR/QF/{element}+1.PolynomB[1]"
    if where == "later slice":
        wiring[0]["slices"].append({"element": element})
        return "SR/SR/QF/QFA+2.PolynomB[1]"
    wiring[2]["element"] = element
    return f"SR/SR/BPM1/{element}.PolynomB[0]"


_PLACES = ("element", "first slice", "later slice", "readback")


class TestWiredElementStops:
    """One line for a wired element, whatever slice or role it sits on."""

    @pytest.mark.parametrize("where", _PLACES)
    def test_a_repeated_element_is_a_wiring_conflict(self, tmp_path, where):
        files = _tree()
        record = _wire_element(files, where, "D")
        assert _lines(_run(tmp_path, files)) == [
            f"facility: wiring-conflict: wiring {record} — element D appears 3 times in the "
            "deck of model SR; fix: give the element a unique name in the deck"
        ]

    @pytest.mark.parametrize("where", _PLACES)
    def test_a_missing_element_names_the_wiring_record(self, tmp_path, where):
        files = _tree()
        record = _wire_element(files, where, "GHOST")
        assert _lines(_run(tmp_path, files)) == [
            f"facility: engine-invalid: wiring {record} — element GHOST is not in the deck "
            "of model SR; fix: name an element the deck holds"
        ]


class TestEngineStops:
    def test_the_locate_stop_names_the_wiring_record_not_the_deck(self, tmp_path):
        files = _tree()
        sr = _model(files, "SR")
        sr["deck"] = "simulation/decks/lattice_v2.json"
        sr["wiring"][0]["slices"].append({"element": "GHOST"})
        root = _write(tmp_path / "facility", files)
        _sr_deck(root / "simulation" / "decks" / "lattice_v2.json")
        result = run_stages(
            root, project_name="p", later=LATER_STAGES, extra_checks=FRAMEWORK_CHECKS
        )
        assert _lines(result) == [
            "facility: engine-invalid: wiring SR/SR/QF/QFA+2.PolynomB[1] — element GHOST is not "
            "in the deck "
            "of model SR; fix: name an element the deck holds"
        ]

    def test_prepare_runs_for_every_deck(self, tmp_path):
        files = _tree()
        _model(files, "LINE")["settings"]["pyat"]["solve"] = "sideways"
        result = _run(tmp_path, files)
        assert [(e.kind, e.record_id) for e in result.errors] == [("engine-invalid", "LINE")]


class TestModelConflicts:
    def test_a_declared_texture_model(self, tmp_path):
        files = _tree()
        files["simulation/models.yaml"].append(
            {"name": "texture", "engine": "texture", "wiring": []}
        )
        assert _stops(tmp_path, files) == [("model-conflict", "model", "texture")]

    def test_a_channel_on_a_status_address(self, tmp_path):
        files = _tree()
        files["records/channels.yaml"].append({"id": "p:SIM:SR:STATUS"})
        assert _stops(tmp_path, files) == [("model-conflict", "channel", "p:SIM:SR:STATUS")]

    @pytest.mark.parametrize("model", ["SR", "texture"])
    @pytest.mark.parametrize("signal", ["HEARTBEAT", "UPTIME", "ENGINEER"])
    def test_a_channel_on_a_server_health_address(self, tmp_path, model, signal):
        address = f"p:SIM:{model}:{signal}"
        files = _tree()
        files["records/channels.yaml"].append({"id": address})
        assert _stops(tmp_path, files) == [("model-conflict", "channel", address)]

    def test_every_server_health_address_is_guarded(self, tmp_path):
        files = _tree()
        files["records/channels.yaml"].extend(
            {"id": address} for address in server_health_addresses("p", "SR")
        )
        stopped = _stops(tmp_path, files)
        assert {code for code, _, _ in stopped} == {"model-conflict"}
        assert sorted(address for _, _, address in stopped) == sorted(
            server_health_addresses("p", "SR")
        )

    def test_a_channel_on_another_signal_of_a_model_builds(self, tmp_path):
        files = _tree()
        files["records/channels.yaml"].append({"id": "p:SIM:SR:OTHER"})
        assert "p:SIM:SR:OTHER" in {c["id"] for c in _ok(tmp_path, files)["channels"]}

    def test_texture_is_listed_last(self, tmp_path):
        document = _ok(tmp_path, _tree())
        assert [m["name"] for m in document["models"]] == ["LINE", "SR", "texture"]
        assert document["models"][-1] == {"name": "texture", "engine": "texture"}


class TestModelPaths:
    def test_each_deck_gives_its_model_length_and_whether_it_closes(self, tmp_path):
        models = {m["name"]: m for m in _ok(tmp_path, _tree())["models"]}
        assert (models["SR"]["length"], models["SR"]["periodic"]) == (
            pytest.approx(SR_LENGTH),
            True,
        )
        assert (models["LINE"]["length"], models["LINE"]["periodic"]) == (
            pytest.approx(2.2),
            False,
        )
        assert {"length", "periodic"} <= set(models["SR"]["provenance"]["defaults"])
        assert not {"length", "periodic"} & set(models["texture"])

    @pytest.mark.parametrize("slot, value", [("length", 9.0), ("periodic", False)])
    def test_a_deck_model_stating_a_path_slot_stops(self, tmp_path, slot, value):
        files = _tree()
        _model(files, "SR")[slot] = value
        assert _stops(tmp_path, files) == [("model-conflict", "model", "SR")]

    def test_a_model_without_a_deck_may_state_its_path(self, tmp_path):
        files = _tree()
        files["simulation/models.yaml"].append(
            {"name": "LIST", "engine": "pyat", "length": 12.5, "periodic": False, "wiring": []}
        )
        listed = next(m for m in _ok(tmp_path, files)["models"] if m["name"] == "LIST")
        assert (listed["length"], listed["periodic"]) == (12.5, False)


class TestNominalBand:
    def test_a_default_outside_its_band_stops(self, tmp_path):
        files = _tree()
        files["limits.yaml"] = {"records": [{"address": "QD:SP", "min_value": 0, "max_value": 1}]}
        result = _run(tmp_path, files)
        assert [(e.kind, e.record_id) for e in result.errors] == [("behaviour-invalid", "QD:SP")]
        assert "below `min_value` 0" in result.errors[0].detail

    def test_an_unwired_nominal_outside_its_band_stops(self, tmp_path):
        files = _tree()
        files["records/channels.yaml"].append({"id": "T:X", "simulation": {"start": 7.0}})
        files["limits.yaml"] = {"records": [{"address": "T:X", "min_value": 0, "max_value": 5}]}
        result = _run(tmp_path, files)
        assert [(e.kind, e.record_id) for e in result.errors] == [("behaviour-invalid", "T:X")]
        assert "start value 7 lies above `max_value` 5" in result.errors[0].detail
        assert result.errors[0].sources == ("limits.yaml", "records/channels.yaml")

    def test_a_nominal_inside_its_band_builds(self, tmp_path):
        files = _tree()
        files["limits.yaml"] = {"records": [{"address": "QD:SP", "min_value": -2, "max_value": 0}]}
        _ok(tmp_path, files)

    def test_a_nominal_off_its_band_prints_every_digit_it_carries(self, tmp_path):
        files = _tree()
        files["records/channels.yaml"].append({"id": "T:X", "simulation": {"start": -52.57394123}})
        files["limits.yaml"] = {
            "records": [{"address": "T:X", "min_value": -52.5739, "max_value": 0}]
        }
        result = _run(tmp_path, files)
        assert [(e.kind, e.record_id) for e in result.errors] == [("behaviour-invalid", "T:X")]
        assert "start value -52.57394123 lies below `min_value` -52.5739" in result.errors[0].detail

    def test_widening_the_edge_to_the_stated_nominal_builds(self, tmp_path):
        files = _tree()
        files["records/channels.yaml"].append({"id": "T:X", "simulation": {"start": -52.57394123}})
        record = {"address": "T:X", "min_value": -52.5739, "max_value": 0}
        files["limits.yaml"] = {"records": [record]}
        (error,) = _run(tmp_path / "stopped", files).errors
        record["min_value"] = float(error.detail.split()[2])
        _ok(tmp_path / "remedied", files)


def _with_a_noisy_readback(noise: dict[str, float], tolerance: float) -> dict[str, Any]:
    """The tree with ``QD:RB`` read by the engine beside ``QD:SP``, whose deck strength is -1.2."""
    files = _tree()
    (setpoint,) = [c for c in files["records/channels.yaml"] if c["id"] == "QD:SP"]
    setpoint.update(unit="1/m^2", tolerance={"absolute": tolerance}, pair="QD:RB")
    files["records/channels.yaml"].append(
        {
            **_setpoint("QD:RB", "SR/QD"),
            "role": "readback",
            "unit": "1/m^2",
            "simulation": {"noise": noise},
        }
    )
    _model(files, "SR")["wiring"][1]["reads"] = [{"address": "QD:RB"}]
    return files


class TestRelativeNoiseOnAWiredReading:
    """A wired reading states no ``start``: its engine's start value takes its place."""

    def test_it_builds_and_the_envelope_is_taken_at_the_engines_start_value(self, tmp_path):
        from osprey_connectors.simulation.envelope import motion_envelope

        document = _ok(tmp_path, _with_a_noisy_readback({"relative": 0.01}, tolerance=0.1))
        records = FacilityRecords(document)
        start = records.engine_start("QD:RB")
        assert abs(start) > 0
        behaviour = records.record("channel", "QD:RB")["simulation"]
        assert motion_envelope(behaviour, start=start) == pytest.approx(6 * 0.01 * abs(start))
        assert records.engine_start("nowhere") is None

    def test_motion_beyond_the_setpoints_tolerance_stops(self, tmp_path):
        result = _run(tmp_path, _with_a_noisy_readback({"relative": 0.01}, tolerance=0.01))
        (error,) = result.errors
        assert (error.kind, error.record_id) == ("behaviour-invalid", "QD:SP")
        assert "QD:RB moves up to" in error.detail and "at its start value" in error.detail

    def test_a_scenario_may_state_it(self, tmp_path):
        files = _with_a_noisy_readback({"absolute": 0.0001}, tolerance=0.1)
        files["simulation/scenarios/loud.yaml"] = {"noise": {"QD:RB": {"relative": 0.001}}}
        _ok(tmp_path, files)

    def test_a_channel_wired_only_as_a_weight_has_no_start_value_and_stops(self, tmp_path):
        """The engine gives a weight channel no start value, so the fraction is of nothing."""
        files = _tree()
        files["records/channels.yaml"] += [
            _setpoint("QD:SP2", "SR/QD"),
            _setpoint("QD:W", "SR/QD"),
        ]
        _model(files, "SR")["wiring"][1]["inputs"].append({"address": "QD:SP2", "weight": "QD:W"})
        files["simulation/scenarios/loud.yaml"] = {"noise": {"QD:W": {"relative": 0.001}}}

        (error,) = _run(tmp_path, files).errors

        assert (error.kind, error.record_id) == ("behaviour-invalid", "loud")
        assert "`noise.QD:W` is relative" in error.detail

    def test_a_scenario_may_state_it_on_a_further_address_of_a_reading(self, tmp_path):
        files = _with_a_noisy_readback({"absolute": 0.0001}, tolerance=0.1)
        files["records/channels.yaml"].append({"id": "QD:RB2", "on": {"device": "SR/QD"}})
        _model(files, "SR")["wiring"][1]["reads"][0]["also"] = ["QD:RB2"]
        files["simulation/scenarios/loud.yaml"] = {"noise": {"QD:RB2": {"relative": 0.001}}}
        _ok(tmp_path, files)


# --- the in-memory build on the synthetic A/B slice deck ------------------------------

GAIN = 0.37
OFFSET = -0.012
K_A = 1.234
K_B = -0.456
INVERTED = (K_A / 2 - OFFSET) / GAIN
TWISS_IN = {"beta": [5.0, 3.0], "alpha": [0.0, 0.0]}


def _ab_tree(root: Path, **extra: Any) -> Path:
    """Elements A at s 1.0-1.2 and B at 3.0-3.2 of a line, sliced into one setpoint."""
    files: dict[str, Any] = {
        "records/devices.yaml": [{"id": "SR/Q1", "class": QUAD}],
        "records/channels.yaml": [
            {"id": "Q1:SP", "role": "setpoint", "pair": "Q1:RB", "on": {"device": "SR/Q1"}},
            {"id": "Q1:RB", "on": {"device": "SR/Q1"}},
        ],
        "simulation/models.yaml": [
            {
                "name": "SR",
                "engine": "pyat",
                "deck": "simulation/decks/ab.json",
                "settings": {"pyat": {"solve": "single_pass", "twiss_in": TWISS_IN}},
                "wiring": [
                    {
                        "inputs": [{"address": "Q1:SP"}],
                        "slices": [{"element": "A", "weight": 2}, {"element": "B"}],
                        "engine": SETTING,
                        "calibration": {"curve": {"linear": {"gain": GAIN, "offset": OFFSET}}},
                    }
                ],
            }
        ],
    }
    files.update(extra)
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    _save(
        root / "simulation" / "decks" / "ab.json",
        [
            at.Drift("D0", 1.0),
            at.Quadrupole("A", 0.2, K_A),
            at.Drift("D1", 1.8),
            at.Quadrupole("B", 0.2, K_B),
            at.Drift("D2", 0.5),
            at.Monitor("BPM1"),
        ],
    )
    return root


def _with_readback_nominal(root: Path, nominal: float) -> Path:
    tree = _ab_tree(root)
    channels = yaml.safe_load((tree / "records/channels.yaml").read_text())
    channels[1]["simulation"] = {"start": nominal}
    (tree / "records/channels.yaml").write_text(yaml.safe_dump(channels), encoding="utf-8")
    return tree


class TestBuildFacility:
    def test_the_wiring_default_is_the_inverted_first_slice(self, tmp_path):
        document = build_facility(
            _ab_tree(tmp_path / "facility"), project_name="p", extra_checks=FRAMEWORK_CHECKS
        )
        record = document["models"][0]["wiring"][0]
        assert record["inputs"][0]["default"] == pytest.approx(INVERTED, abs=1e-12)
        device = document["devices"][0]
        assert (device["s"], device["length"]) == pytest.approx((1.0, 2.2), abs=1e-12)

    def test_a_nominal_outside_the_band_around_the_default_stops(self, tmp_path):
        band = {"records": [{"address": "Q1:RB", "min_value": INVERTED + 1, "max_value": 9}]}
        root = _ab_tree(tmp_path / "facility", **{"limits.yaml": band})
        with pytest.raises(FacilityBuildError) as caught:
            build_facility(root, project_name="p", extra_checks=FRAMEWORK_CHECKS)
        assert (caught.value.kind, caught.value.record_id) == ("behaviour-invalid", "Q1:RB")

    def test_an_unwired_readback_at_its_setpoint_default_builds(self, tmp_path):
        root = _with_readback_nominal(tmp_path / "facility", INVERTED)
        build_facility(root, project_name="p", extra_checks=FRAMEWORK_CHECKS)

    def test_an_unwired_readback_off_its_setpoint_default_stops(self, tmp_path):
        root = _with_readback_nominal(tmp_path / "facility", 0.5)
        report = run_stages(
            root, project_name="p", later=LATER_STAGES, extra_checks=FRAMEWORK_CHECKS
        )
        assert _lines(report) == [
            f"facility: behaviour-invalid: channel Q1:RB — `start` 0.5 differs from its setpoint "
            f"Q1:SP's {INVERTED}; fix: remove `start` from Q1:RB; a paired readback starts "
            "at its setpoint's value"
        ]

    def test_a_missing_directory_is_the_zero_source_file(self, tmp_path):
        document = build_facility(
            tmp_path / "absent", project_name="my proj", extra_checks=FRAMEWORK_CHECKS
        )
        assert document["identity"] == {"code": "my_proj", "name": "my proj"}
        assert document["models"] == [{"name": "texture", "engine": "texture"}]
        assert document["devices"] == document["channels"] == document["places"] == []

    def test_the_first_error_is_raised(self, tmp_path):
        files = _tree()
        files["records/places.yaml"][1]["span"]["to_marker"] = "NOPE"
        with pytest.raises(FacilityBuildError, match="span-invalid: place SR/A"):
            build_facility(
                _write(tmp_path / "facility", copy.deepcopy(files)),
                project_name="p",
                extra_checks=FRAMEWORK_CHECKS,
            )
