"""Stages S3 to S5 of the facility build and the stage runner, on synthetic trees."""

from __future__ import annotations

import copy
import io
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.facility_report import validate_facility
from osprey_connectors.simulation.values import DEFAULT_BOOL_OPTIONS
from osprey_facility.build import LATER_STAGES
from osprey_facility.errors import FacilityBuildError
from osprey_facility.schema import core
from osprey_facility.sources import SET_VALUED_SLOTS, load_sources
from osprey_facility.validate import (
    FACILITY_HEADER,
    LIMIT_BOUNDS,
    STAGES,
    STREAM_LARGE_ELEMENTS,
    STREAM_LARGE_MAX_RATE_HZ,
    StageReport,
    known_classes,
    limit_records,
    missing_text,
    ordered_slots,
    record_missing,
    record_range,
    record_writable,
    run_stages,
    schema_document,
    signal_roles,
    sort_errors,
    validate,
)
from tests._builds import FRAMEWORK_CHECKS

CORE_YAML = (
    Path(__file__).parents[2]
    / "packages"
    / "osprey-facility"
    / "src"
    / "osprey_facility"
    / "schema"
    / "core.yaml"
)

QUAD = {"id": "SR/Q1", "class": "Quadrupole"}
BPM = {"id": "SR/BPM1", "class": "BeamPositionMonitor"}
SP = {"id": "Q1:SP", "role": "setpoint", "pair": "Q1:RB", "on": {"device": "SR/Q1"}}
RB = {"id": "Q1:RB", "on": {"device": "SR/Q1"}}
X = {"id": "BPM1:X", "on": {"device": "SR/BPM1"}}


def _write(root: Path, files: dict[str, Any]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        text = data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False)
        path.write_text(text, encoding="utf-8")
    return root


def _tree(**extra: Any) -> dict[str, Any]:
    """A clean tree: one quadrupole with a setpoint/readback pair, one BPM."""
    files: dict[str, Any] = {
        "records/devices.yaml": [QUAD, BPM],
        "records/channels.yaml": [SP, RB, X],
    }
    files.update(extra)
    return files


def _with_channels(*channels: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return _tree(**{"records/channels.yaml": [SP, RB, X, *channels]}, **extra)


def _placed(files: dict[str, Any], address: str) -> dict[str, Any]:
    """``files`` with channel ``address`` on the quadrupole: a wired channel is on a node."""
    files["records/channels.yaml"] = [
        {**channel, "on": {"device": "SR/Q1"}} if channel["id"] == address else channel
        for channel in files["records/channels.yaml"]
    ]
    return files


def _run(tmp_path: Path, files: dict[str, Any]) -> StageReport:
    return run_stages(
        _write(tmp_path / "facility", files), project_name="my proj", extra_checks=FRAMEWORK_CHECKS
    )


def _built(tmp_path: Path, files: dict[str, Any]) -> StageReport:
    """Every stage of the build, through the compute stage that judges scenario errors."""
    return run_stages(
        _write(tmp_path / "facility", files),
        project_name="my proj",
        later=LATER_STAGES,
        extra_checks=FRAMEWORK_CHECKS,
    )


def _computed(tmp_path: Path, files: dict[str, Any]) -> FacilityBuildError:
    result = _built(tmp_path, files)
    assert result.failed == "compute", _lines(result)
    assert len(result.errors) == 1, _lines(result)
    return result.errors[0]


def _lines(result: StageReport) -> list[str]:
    return [error.format_message() for error in result.errors]


def _one(tmp_path: Path, files: dict[str, Any], stage: str) -> FacilityBuildError:
    result = _run(tmp_path, files)
    assert result.failed == stage, _lines(result)
    assert len(result.errors) == 1, _lines(result)
    return result.errors[0]


def _wired(
    address: str, model: str = "optics", side: str | None = None, **wiring: Any
) -> dict[str, Any]:
    """A model of one wiring record; a ``:SP`` address is an input and any other a read."""
    side = side or ("inputs" if address.endswith(":SP") else "reads")
    entry = {side: [{"address": address}], **(wiring or {"element": "Q1"})}
    return {"name": model, "engine": "pyat", "wiring": [entry]}


# --- the stage runner ---------------------------------------------------------------


class TestStageRunner:
    def test_the_stages_are_fixed(self) -> None:
        assert STAGES == (
            "load",
            "combine",
            "schema",
            "references",
            "records",
            "compute",
            "views",
        )

    def test_a_clean_tree_passes_every_stage(self, tmp_path: Path) -> None:
        result = _run(tmp_path, _tree())
        assert result.ok and result.failed is None and result.errors == []

    def test_a_missing_directory_passes_every_stage(self, tmp_path: Path) -> None:
        result = run_stages(
            tmp_path / "absent", project_name="my proj", extra_checks=FRAMEWORK_CHECKS
        )
        assert result.ok
        assert result.validated.document is not None
        assert result.validated.document["identity"] == {"code": "my_proj", "name": "my proj"}

    def test_a_tree_without_limits_passes_every_stage(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/models.yaml": [_wired("Q1:SP")]})
        assert not (tmp_path / "facility" / "limits.yaml").exists()
        result = _run(tmp_path, files)
        assert result.ok, _lines(result)
        assert "limits" not in result.validated.document

    def test_a_load_error_stops_before_combine(self, tmp_path: Path) -> None:
        files = _tree(**{"provenance/fixes.yaml": {"stray": "x"}, "records/extra.yaml": []})
        result = _run(tmp_path, files)
        assert result.failed == "load"
        assert result.validated.combined is None
        assert [e.kind for e in result.errors] == ["source-invalid"]

    def test_a_combine_error_stops_before_the_schema(self, tmp_path: Path) -> None:
        files = _tree(**{"imported/mml/devices.yaml": [{"id": "SR/Q1", "class": "Sextupole"}]})
        result = _run(tmp_path, files)
        assert result.failed == "combine"
        assert result.validated.document is None
        assert [e.kind for e in result.errors] == ["layer-conflict"]

    def test_a_missing_reference_stops_before_the_record_rules(self, tmp_path: Path) -> None:
        # The pair names a missing channel: reference-missing only, never pair-invalid.
        setpoint = {**SP, "pair": "Q1:GONE"}
        files = _tree(**{"records/channels.yaml": [setpoint, RB, X]})
        error = _one(tmp_path, files, "references")
        assert error.kind == "reference-missing"

    def test_later_stages_run_only_when_the_earlier_ones_are_clean(self, tmp_path: Path) -> None:
        seen: list[str] = []

        def compute(_validated: Any) -> list[FacilityBuildError]:
            seen.append("compute")
            return [
                FacilityBuildError(
                    "span-invalid", "P", ["x"], "fix", record_kind="place", detail="bad"
                )
            ]

        def views(_validated: Any) -> list[FacilityBuildError]:
            seen.append("views")
            return []

        root = _write(tmp_path / "facility", _tree())
        result = run_stages(
            root,
            project_name="p",
            later=[("compute", compute), ("views", views)],
            extra_checks=FRAMEWORK_CHECKS,
        )
        assert result.failed == "compute" and seen == ["compute"]

        bad = _write(
            tmp_path / "bad",
            _tree(**{"simulation/behaviours.yaml": {"NOPE": {"noise": {"absolute": 1.0}}}}),
        )
        seen.clear()
        result = run_stages(
            bad, project_name="p", later=[("compute", compute)], extra_checks=FRAMEWORK_CHECKS
        )
        assert result.failed == "references" and seen == []

    def test_raise_first_raises_the_first_sorted_error(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/behaviours.yaml": {
                    "B:GONE": {"noise": {"absolute": 1.0}},
                    "A:GONE": {"noise": {"absolute": 1.0}},
                }
            }
        )
        result = _run(tmp_path, files)
        with pytest.raises(FacilityBuildError) as caught:
            result.raise_first()
        assert caught.value is result.errors[0]
        assert caught.value.record_id == "A:GONE"


class TestGather:
    def test_errors_sort_by_table_row_then_record_kind_then_id(self) -> None:
        def error(kind: str, record_kind: str, rid: str) -> FacilityBuildError:
            return FacilityBuildError(kind, rid, ["f"], "r", record_kind=record_kind, detail="d")

        errors = [
            error("limit-invalid", "limit", "Q1:RB"),
            error("source-invalid", "path", "b"),
            error("class-unknown", "device", "A"),
            error("reference-missing", "seed", "A"),
            error("reference-missing", "channel", "Z"),
            error("source-invalid", "path", "a"),
        ]
        ordered = [(e.kind, e.record_kind, e.record_id) for e in sort_errors(errors)]
        assert ordered == [
            ("source-invalid", "path", "a"),
            ("source-invalid", "path", "b"),
            ("reference-missing", "channel", "Z"),
            ("reference-missing", "seed", "A"),
            ("class-unknown", "device", "A"),
            ("limit-invalid", "limit", "Q1:RB"),
        ]

    def test_validate_prints_every_error_of_the_first_failing_stage(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/behaviours.yaml": {
                    "B:GONE": {"noise": {"absolute": 1.0}},
                    "A:GONE": {"noise": {"absolute": 1.0}},
                },
                "records/devices.yaml": [QUAD, {**BPM, "class": "NoSuchClass"}],
            }
        )
        stream = io.StringIO()
        code = validate_facility(
            _write(tmp_path / "facility", files),
            project_name="p",
            file=stream,
            extra_checks=FRAMEWORK_CHECKS,
        )
        assert code == 1
        assert stream.getvalue().splitlines() == [
            "facility: reference-missing: seed A:GONE — simulation/behaviours.yaml `address` names channel "
            "A:GONE, which does not exist; fix: add channel A:GONE or correct `address`",
            "facility: reference-missing: seed B:GONE — simulation/behaviours.yaml `address` names channel "
            "B:GONE, which does not exist; fix: add channel B:GONE or correct `address`",
            "facility: class-unknown: device SR/BPM1 — class NoSuchClass is in neither the "
            "vocabulary nor vocabulary/classes.yaml; fix: use a vocabulary class or add it to vocabulary/classes.yaml",
        ]

    def test_validate_of_a_clean_tree_prints_nothing(self, tmp_path: Path) -> None:
        stream = io.StringIO()
        assert (
            validate_facility(
                _write(tmp_path / "f", _tree()),
                project_name="p",
                file=stream,
                extra_checks=FRAMEWORK_CHECKS,
            )
            == 0
        )
        assert stream.getvalue() == ""

    def test_the_description_validate_returns_its_lines_and_prints_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        files = _tree(**{"records/devices.yaml": [QUAD, {**BPM, "class": "NoSuchClass"}]})
        code, lines = validate(
            _write(tmp_path / "facility", files), project_name="p", extra_checks=FRAMEWORK_CHECKS
        )
        assert code == 1
        assert lines == [
            "facility: class-unknown: device SR/BPM1 — class NoSuchClass is in neither the "
            "vocabulary nor vocabulary/classes.yaml; fix: use a vocabulary class or add it to vocabulary/classes.yaml",
        ]
        assert capsys.readouterr() == ("", "")

    def test_load_stops_keep_pn_local_and_case_rules(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/models.yaml": [
                    {"name": "Optics", "engine": "pyat"},
                    {"name": "optics", "engine": "pyat"},
                    {"name": "bad-name", "engine": "pyat"},
                ],
                "identity.yaml": {"code": "1bad"},
            }
        )
        result = _run(tmp_path, files)
        assert result.failed == "load"
        assert [(e.kind, e.record_kind, e.record_id) for e in result.errors] == [
            ("source-invalid", "model", "Optics"),
            ("source-invalid", "model", "bad-name"),
            ("source-invalid", "path", "identity.yaml.code"),
        ]


# --- S3: schema ---------------------------------------------------------------------


class TestSchemaStage:
    def test_the_document_gets_a_header_and_the_folded_identity(self, tmp_path: Path) -> None:
        result = _run(tmp_path, _tree())
        document = result.validated.document
        assert list(document)[:2] == ["schema", "identity"]
        assert document["schema"] == FACILITY_HEADER
        assert document["identity"] == {"code": "my_proj", "name": "my proj"}

    def test_identity_yaml_supplies_the_identity(self, tmp_path: Path) -> None:
        files = _tree(**{"identity.yaml": {"code": "demo", "name": "Demo"}})
        result = _run(tmp_path, files)
        assert result.ok
        assert result.validated.document["identity"] == {"code": "demo", "name": "Demo"}

    def test_the_sources_and_the_combined_document_are_not_modified(self, tmp_path: Path) -> None:
        loaded = load_sources(_write(tmp_path / "facility", _tree()))
        before = copy.deepcopy(loaded.sources)
        document = {"channels": [], "identity": {"code": "x"}}
        filled = schema_document(document, loaded.sources, project_name="p")
        assert document == {"channels": [], "identity": {"code": "x"}}
        assert loaded.sources == before
        assert filled["identity"] == {"code": "p", "name": "p"}

    def test_a_pydantic_failure_is_one_line_per_path(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/behaviours.yaml": {
                    "Q1:RB": {"noise": "loud", "drift": {"amplitude": 1.0}}
                }
            }
        )
        result = _run(tmp_path, files)
        assert result.failed == "schema"
        assert [(e.kind, e.record_kind, e.record_id) for e in result.errors] == [
            ("source-invalid", "path", "channels.1.simulation.drift.period_s"),
            ("source-invalid", "path", "channels.1.simulation.noise"),
        ]
        assert result.errors[0].format_message() == (
            "facility: source-invalid: path channels.1.simulation.drift.period_s — "
            "simulation/behaviours.yaml: field required; fix: add `period_s` to simulation/behaviours.yaml"
        )
        assert result.errors[0].sources == ("simulation/behaviours.yaml",)

    def test_a_union_slot_failure_is_one_line(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {"linear": {"BPM1:X": "much"}}}})
        error = _one(tmp_path, files, "schema")
        assert (error.kind, error.record_id) == (
            "source-invalid",
            "channels.1.simulation.linear.BPM1:X",
        )

    def test_a_bad_value_names_the_record_file(self, tmp_path: Path) -> None:
        files = _with_channels({"id": "T", "value_type": "complex"})
        error = _one(tmp_path, files, "schema")
        assert error.record_id == "channels.3.value_type"
        assert error.sources == ("records/channels.yaml",)
        assert error.remedy == "correct `value_type` in records/channels.yaml"

    def test_limits_hold_records_only(self, tmp_path: Path) -> None:
        records = [
            {"address": "Q1:SP", "min_value": 0.0, "max_value": 1.0},
            {"address": "Q1:RB"},
        ]
        result = _run(tmp_path, _tree(**{"limits.yaml": {"records": records}}))
        assert result.ok, _lines(result)
        assert result.validated.document["limits"] == {"records": records}
        schema = yaml.safe_load(CORE_YAML.read_text(encoding="utf-8"))
        stated = schema["classes"]["LimitRecord"]["attributes"]
        fields = core.LimitRecord.model_fields
        for slot in ("writable", "confirm"):
            assert fields[slot].description == stated[slot]["description"]

    @pytest.mark.parametrize("text", ["", "# no limits yet\n"], ids=["empty", "comment-only"])
    def test_a_limits_file_holding_no_limits_counts_as_absent(
        self, tmp_path: Path, text: str
    ) -> None:
        result = _run(tmp_path, _tree(**{"limits.yaml": text}))
        assert result.ok, _lines(result)
        assert "limits" not in result.validated.document

    def test_a_limits_header_is_refused_as_an_unknown_key(self, tmp_path: Path) -> None:
        files = _tree(**{"limits.yaml": "schema: osprey.facility.limits/1\n"})
        error = _one(tmp_path, files, "load")
        assert (error.kind, error.record_id) == ("source-invalid", "limits.yaml")
        assert error.detail == "unknown key `schema`"

    def test_a_defaults_block_is_an_unknown_key(self, tmp_path: Path) -> None:
        files = _tree(**{"limits.yaml": {"defaults": {"writable": False, "confirm": True}}})
        error = _one(tmp_path, files, "load")
        assert (error.kind, error.record_id) == ("source-invalid", "limits.yaml")
        assert error.remedy == "remove `defaults` from limits.yaml"

    @pytest.mark.parametrize(
        ("slot", "value"),
        [("overrides", ["Q1:SP", 1.0]), ("errors", {"channels": 3})],
    )
    def test_scenario_maps_have_their_shape(self, tmp_path: Path, slot: str, value: Any) -> None:
        files = _tree(**{"simulation/scenarios/s.yaml": {slot: value}})
        error = _one(tmp_path, files, "schema")
        assert (error.kind, error.record_id) == ("source-invalid", f"scenarios.0.{slot}")
        assert error.sources == ("simulation/scenarios/s.yaml",)


# --- S4: references -----------------------------------------------------------------


def _missing(error: FacilityBuildError, record_kind: str, rid: str, fragment: str) -> None:
    assert error.kind == "reference-missing", error.format_message()
    assert (error.record_kind, error.record_id) == (record_kind, rid)
    assert fragment in error.detail, error.format_message()


class TestReferences:
    @pytest.mark.parametrize(
        ("channel", "fragment"),
        [
            ({"id": "T", "on": {"device": "SR/GONE"}}, "`on.device` names device SR/GONE"),
            ({"id": "T", "on": {"place": "SR"}}, "`on.place` names place SR"),
            ({"id": "T", "role": "setpoint", "pair": "GONE"}, "`pair` names channel GONE"),
            ({"id": "T", "endpoint_of": ["SR/GONE"]}, "`endpoint_of` names device SR/GONE"),
        ],
        ids=["on-device", "on-place", "pair", "endpoint_of"],
    )
    def test_channel_slots(self, tmp_path: Path, channel: dict[str, Any], fragment: str) -> None:
        error = _one(tmp_path, _with_channels(channel), "references")
        _missing(error, "channel", "T", fragment)
        assert error.sources == ("records/channels.yaml",)

    def test_line_names_file_and_field(self, tmp_path: Path) -> None:
        files = _with_channels({"id": "T", "on": {"device": "SR/GONE"}})
        assert _one(tmp_path, files, "references").format_message() == (
            "facility: reference-missing: channel T — records/channels.yaml `on.device` names "
            "device SR/GONE, which does not exist; fix: add device SR/GONE or correct "
            "`on.device`"
        )

    def test_linear_input(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {"linear": {"GONE": 1.0}}}})
        error = _one(tmp_path, files, "references")
        _missing(
            error,
            "channel",
            "Q1:RB",
            "simulation/behaviours.yaml `simulation.linear` names channel GONE",
        )

    def test_group_member(self, tmp_path: Path) -> None:
        files = _tree(**{"records/groups.yaml": [{"id": "G", "members": ["SR/Q1", "SR/GONE"]}]})
        error = _one(tmp_path, files, "references")
        _missing(error, "group", "G", "`members` names device SR/GONE")

    def test_place_parent_path(self, tmp_path: Path) -> None:
        files = _tree(**{"records/places.yaml": [{"id": "SR/S01"}]})
        error = _one(tmp_path, files, "references")
        _missing(error, "place", "SR/S01", "names place SR,")

    def test_span_model(self, tmp_path: Path) -> None:
        span = {"model": "optics", "from_marker": "M1"}
        files = _tree(**{"records/places.yaml": [{"id": "SR", "span": span}]})
        error = _one(tmp_path, files, "references")
        _missing(error, "place", "SR", "`span.model` names model optics")

    def test_device_place(self, tmp_path: Path) -> None:
        files = _tree(**{"records/devices.yaml": [{**QUAD, "place": "SR"}, BPM]})
        error = _one(tmp_path, files, "references")
        _missing(error, "device", "SR/Q1", "`place` names place SR")

    def test_wiring_address(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/models.yaml": [_wired("GONE")]})
        error = _one(tmp_path, files, "references")
        _missing(
            error, "wiring", "optics/GONE/Q1", "models.yaml `reads.address` names channel GONE"
        )

    def test_slice_device(self, tmp_path: Path) -> None:
        slices = [{"element": "Q1"}, {"element": "Q2", "device": "SR/GONE"}]
        files = _tree(**{"simulation/models.yaml": [_wired("Q1:SP", slices=slices)]})
        error = _one(tmp_path, files, "references")
        _missing(error, "wiring", "optics/SR/Q1/Q1+1", "`slices.device` names device SR/GONE")

    def test_a_filled_slice_device_is_reported_once_on_the_channel(self, tmp_path: Path) -> None:
        channel = {"id": "T", "on": {"device": "SR/GONE"}}
        files = _with_channels(
            channel, **{"simulation/models.yaml": [_wired("T", slices=[{"element": "Q1"}])]}
        )
        error = _one(tmp_path, files, "references")
        _missing(error, "channel", "T", "`on.device` names device SR/GONE")

    def test_seed_address(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"GONE": {"noise": {"absolute": 0.1}}}})
        _missing(_one(tmp_path, files, "references"), "seed", "GONE", "simulation/behaviours.yaml")

    def test_limit_address(self, tmp_path: Path) -> None:
        limits = {"records": [{"address": "G"}]}
        files = _tree(**{"limits.yaml": limits})
        error = _one(tmp_path, files, "references")
        _missing(error, "limit", "G", "limits.yaml `records.address` names channel G")

    @pytest.mark.parametrize(
        ("scenario", "fragment"),
        [
            ({"overrides": {"GONE": 1.0}}, "`overrides` names channel GONE"),
            ({"archiver": [{"channel": "GONE", "events": []}]}, "`archiver.channel` names"),
            (
                {"errors": {"channels": {"GONE": {"offset": 1.0}}}},
                "`errors.channels` names channel GONE",
            ),
            (
                {"errors": {"devices": {"SR/GONE": {"dx": 1.0}}}},
                "`errors.devices` names device SR/GONE",
            ),
            (
                {"errors": {"elements": {"GONE": {"Q1": {"dx": 1.0}}}}},
                "`errors.elements` names place GONE",
            ),
            (
                {"errors": {"places": {"GONE": {"circumference_error": 1.0}}}},
                "`errors.places` names place GONE",
            ),
            ({"couple": {"GONE": [{"driver": "d", "gain": 1.0}]}}, "`couple` names channel GONE"),
            ({"noise": {"GONE": {"absolute": 0.1}}}, "`noise` names channel GONE"),
            ({"still": ["GONE"]}, "`still` names channel GONE"),
            (
                {"channel_faults": {"frozen": ["GONE"]}},
                "`channel_faults.frozen` names channel GONE",
            ),
        ],
        ids=[
            "override",
            "archiver",
            "error-channel",
            "error-device",
            "error-element-place",
            "error-place",
            "couple",
            "noise",
            "still",
            "channel-fault",
        ],
    )
    def test_scenario_entries(
        self, tmp_path: Path, scenario: dict[str, Any], fragment: str
    ) -> None:
        files = _tree(
            **{"simulation/scenarios/s.yaml": scenario, "simulation/models.yaml": [_wired("Q1:SP")]}
        )
        error = _one(tmp_path, files, "references")
        _missing(error, "scenario", "s", fragment)
        assert error.sources == ("simulation/scenarios/s.yaml",)

    def test_an_element_name_under_a_place_is_left_to_the_engine(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "records/places.yaml": [{"id": "SR"}],
                "simulation/scenarios/s.yaml": {
                    "errors": {"elements": {"SR": {"QX": {"dx": 1.0}}}}
                },
                "simulation/models.yaml": [_wired("Q1:SP")],
            }
        )
        result = _run(tmp_path, files)
        assert result.ok, _lines(result)

    @pytest.mark.parametrize(
        ("measurement", "rid", "fragment"),
        [
            ({"kinds": ["orm"], "groups": {"bpm": "NOGROUP"}}, "optics", "names group NOGROUP"),
            ({"kinds": ["orm"], "instruments": {"tune": "GONE"}}, "optics", "names channel GONE"),
        ],
        ids=["group", "instrument"],
    )
    def test_measurement_references(
        self, tmp_path: Path, measurement: dict[str, Any], rid: str, fragment: str
    ) -> None:
        files = _tree(
            **{
                "simulation/models.yaml": [_wired("Q1:SP")],
                "simulation/measurement/optics.yaml": measurement,
            }
        )
        _missing(_one(tmp_path, files, "references"), "measurement", rid, fragment)

    def test_measurement_file_of_a_missing_model(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/measurement/nomodel.yaml": {"kinds": ["orm"]}})
        error = _one(tmp_path, files, "references")
        _missing(error, "measurement", "nomodel", "names model nomodel")

    def test_a_former_address_names_the_new_address(self, tmp_path: Path) -> None:
        renamed = {**X, "former_addresses": ["OLD:X"]}
        files = _tree(
            **{
                "records/channels.yaml": [SP, RB, renamed],
                "simulation/behaviours.yaml": {"OLD:X": {"noise": {"absolute": 0.1}}},
            }
        )
        error = _one(tmp_path, files, "references")
        assert error.format_message() == (
            "facility: reference-missing: seed OLD:X — simulation/behaviours.yaml `address` names channel "
            "OLD:X, which does not exist; channel BPM1:X lists it in former_addresses; "
            "fix: point `address` at BPM1:X"
        )


def _dropping_tree(**extra: Any) -> dict[str, Any]:
    """The tree plus an imported channel X2 that fixes.yaml drops."""
    fixes = {
        "fixes": [{"op": "drop", "kind": "channel", "id": "X2", "why": "A duplicate."}],
    }
    return _tree(
        **{
            "imported/mml/channels.yaml": [{"id": "X2", "on": {"device": "SR/BPM1"}}],
            "provenance/fixes.yaml": fixes,
            "simulation/models.yaml": [_wired("Q1:SP")],
        },
        **extra,
    )


class TestDroppedReferences:
    DROP = "names channel X2, dropped by fix drop channel X2: A duplicate."

    def _check(self, error: FacilityBuildError, record_kind: str, rid: str) -> None:
        _missing(error, record_kind, rid, self.DROP)
        assert error.remedy == "remove the entry or drop the fix"
        assert "provenance/fixes.yaml" in error.sources

    def test_limits_record(self, tmp_path: Path) -> None:
        limits = {"records": [{"address": "X2"}]}
        error = _one(tmp_path, _dropping_tree(**{"limits.yaml": limits}), "references")
        self._check(error, "limit", "X2")

    def test_seed(self, tmp_path: Path) -> None:
        error = _one(
            tmp_path,
            _dropping_tree(**{"simulation/behaviours.yaml": {"X2": {"noise": {"absolute": 0.1}}}}),
            "references",
        )
        self._check(error, "seed", "X2")

    def test_scenario_override(self, tmp_path: Path) -> None:
        files = _dropping_tree(**{"simulation/scenarios/s.yaml": {"overrides": {"X2": 1.0}}})
        self._check(_one(tmp_path, files, "references"), "scenario", "s")

    def test_scenario_error(self, tmp_path: Path) -> None:
        files = _dropping_tree(
            **{"simulation/scenarios/s.yaml": {"errors": {"channels": {"X2": {"offset": 1.0}}}}}
        )
        self._check(_one(tmp_path, files, "references"), "scenario", "s")

    def test_the_drop_alone_builds(self, tmp_path: Path) -> None:
        result = _run(tmp_path, _dropping_tree())
        assert result.ok, _lines(result)


class TestClasses:
    def test_known_classes_join_vocabulary_and_classes_yaml(self) -> None:
        known = known_classes([{"class": "Undulator", "parent": "Magnet"}])
        assert {"Quadrupole", "Magnet", "Undulator"} <= known

    def test_unknown_device_class(self, tmp_path: Path) -> None:
        files = _tree(**{"records/devices.yaml": [QUAD, {**BPM, "class": "Undulator"}]})
        error = _one(tmp_path, files, "references")
        assert (error.kind, error.record_kind, error.record_id) == (
            "class-unknown",
            "device",
            "SR/BPM1",
        )

    def test_a_facility_added_class_is_known(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "vocabulary/classes.yaml": [
                    {"class": "Undulator", "parent": "Magnet"},
                    {"class": "PlanarUndulator", "parent": "Undulator"},
                ],
                "records/devices.yaml": [QUAD, {**BPM, "class": "PlanarUndulator"}],
            }
        )
        assert _run(tmp_path, files).ok

    def test_a_parent_must_be_listed_earlier(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "vocabulary/classes.yaml": [
                    {"class": "PlanarUndulator", "parent": "Undulator"},
                    {"class": "Undulator", "parent": "Magnet"},
                ]
            }
        )
        error = _one(tmp_path, files, "references")
        assert (error.kind, error.record_kind, error.record_id) == (
            "class-unknown",
            "class",
            "PlanarUndulator",
        )

    def test_an_unknown_parent(self, tmp_path: Path) -> None:
        files = _tree(**{"vocabulary/classes.yaml": [{"class": "Kicker", "parent": "Widget"}]})
        error = _one(tmp_path, files, "references")
        assert (error.kind, error.record_kind, error.record_id) == (
            "class-unknown",
            "class",
            "Kicker",
        )
        assert "`parent` Widget is neither" in error.detail

    def test_a_channel_signal_must_be_a_vocabulary_role(self, tmp_path: Path) -> None:
        role = sorted(signal_roles())[0]
        clean = _with_channels({"id": "T", "signal": role})
        assert _run(tmp_path / "clean", clean).ok
        files = _with_channels({"id": "T", "signal": "hcm_current_sp"})
        error = _one(tmp_path / "bad", files, "references")
        assert error.format_message() == (
            "facility: class-unknown: channel T — signal hcm_current_sp is in neither the "
            "vocabulary nor vocabulary/signals.yaml; fix: use a vocabulary signal role, add it to "
            "vocabulary/signals.yaml or remove `signal`"
        )


# --- S5: record rules ---------------------------------------------------------------


def _rule(tmp_path: Path, files: dict[str, Any], kind: str) -> FacilityBuildError:
    error = _one(tmp_path, files, "records")
    assert error.kind == kind, error.format_message()
    return error


class TestPairRules:
    def test_pair_on_a_readback(self, tmp_path: Path) -> None:
        files = _with_channels({"id": "T", "pair": "Q1:RB"})
        error = _rule(tmp_path, files, "pair-invalid")
        assert error.detail == "a `pair` on a readback channel"

    def test_pair_on_a_none_channel(self, tmp_path: Path) -> None:
        files = _with_channels({"id": "T", "role": "none", "pair": "Q1:RB"})
        assert _rule(tmp_path, files, "pair-invalid").detail == "a `pair` on a none channel"

    def test_pair_naming_another_setpoint(self, tmp_path: Path) -> None:
        files = _with_channels({"id": "T", "role": "setpoint", "pair": "Q1:SP"})
        error = _rule(tmp_path, files, "pair-invalid")
        assert error.detail == "`pair` names setpoint channel Q1:SP"

    def test_a_readback_two_setpoints_name_is_the_pair_of_both(self, tmp_path: Path) -> None:
        files = _with_channels({"id": "T", "role": "setpoint", "pair": "Q1:RB"})
        assert _run(tmp_path, files).ok

    def test_a_setpoint_without_pair_pairs_itself(self, tmp_path: Path) -> None:
        files = _with_channels({"id": "T", "role": "setpoint"})
        assert _run(tmp_path, files).ok

    @pytest.mark.parametrize(
        ("setpoint", "readback", "slots"),
        [
            ({"value_type": "int"}, {}, "`value_type`"),
            (
                {"value_type": "enum", "options": ["A", "B"]},
                {"value_type": "enum", "options": ["A", "C"]},
                "`options`",
            ),
            (
                {"value_type": "waveform", "shape": [2]},
                {"value_type": "waveform", "shape": [3]},
                "`shape`",
            ),
        ],
        ids=["value_type", "options", "shape"],
    )
    def test_a_setpoint_and_readback_of_one_quantity_share_their_type(
        self, tmp_path: Path, setpoint: dict[str, Any], readback: dict[str, Any], slots: str
    ) -> None:
        sp = {**SP, "signal": "gap_setpoint", **setpoint}
        rb = {**RB, "signal": "gap_readback", **readback}
        files = _tree(**{"records/channels.yaml": [sp, rb, X]})
        error = _rule(tmp_path, files, "pair-invalid")
        assert error.detail == f"setpoint and pair Q1:RB differ in {slots}"

    @pytest.mark.parametrize(
        ("setpoint", "readback"),
        [
            # a command of no stated signal and the two-state status it reads back on
            ({}, {"value_type": "bool", "options": ["Active", "Bypassed"]}),
            (
                {
                    "signal": "power_on_command",
                    "value_type": "enum",
                    "options": ["Idle", "On", "Off", "Cycle"],
                },
                {
                    "signal": "power_on_status",
                    "value_type": "enum",
                    "options": ["Unknown", "Off", "On"],
                },
            ),
        ],
        ids=["no signal", "command and status"],
    )
    def test_a_command_or_a_pair_of_no_stated_quantity_may_differ_in_type(
        self, tmp_path: Path, setpoint: dict[str, Any], readback: dict[str, Any]
    ) -> None:
        files = _tree(**{"records/channels.yaml": [{**SP, **setpoint}, {**RB, **readback}, X]})
        assert _run(tmp_path, files).ok, _lines(_run(tmp_path, files))

    def test_setpoint_and_pair_are_owned_by_one_model(self, tmp_path: Path) -> None:
        files = _tree(
            **{"simulation/models.yaml": [_wired("Q1:SP"), _wired("Q1:RB", model="other")]}
        )
        error = _rule(tmp_path, files, "pair-invalid")
        assert error.record_id == "Q1:SP"
        assert error.detail == "model optics wires the setpoint and model other its pair Q1:RB"

    def test_element_and_slices_both_present(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/models.yaml": [
                    _wired("Q1:SP", element="Q1", slices=[{"element": "Q1"}])
                ]
            }
        )
        error = _rule(tmp_path, files, "pair-invalid")
        assert (error.record_kind, error.record_id) == ("wiring", "optics/SR/Q1/Q1")
        assert error.detail == "states both `element` and `slices`"

    @pytest.mark.parametrize("weight", [0, float("inf"), float("nan")], ids=["zero", "inf", "nan"])
    def test_slice_weight(self, tmp_path: Path, weight: float) -> None:
        slices = [{"element": "Q1", "weight": weight}]
        files = _tree(**{"simulation/models.yaml": [_wired("Q1:SP", slices=slices)]})
        assert "zero or not finite" in _rule(tmp_path, files, "pair-invalid").detail

    def test_a_first_slice_curve(self, tmp_path: Path) -> None:
        slices = [
            {"element": "Q1", "curve": {"linear": {"gain": 1.0, "offset": 0.0}}},
            {"element": "Q2"},
        ]
        files = _tree(**{"simulation/models.yaml": [_wired("Q1:SP", slices=slices)]})
        error = _rule(tmp_path, files, "pair-invalid")
        assert error.detail == "the first slice states a `curve`"
        assert error.remedy == (
            "drop `curve` from the first slice; it converts through `calibration.curve`"
        )

    def test_a_later_slice_curve_passes(self, tmp_path: Path) -> None:
        slices = [
            {"element": "Q1"},
            {"element": "Q2", "curve": {"linear": {"gain": 1.0, "offset": 0.0}}},
        ]
        files = _tree(**{"simulation/models.yaml": [_wired("Q1:SP", slices=slices)]})
        assert _run(tmp_path, files).ok

    def test_a_wired_endpoint_device_is_named_by_a_slice(self, tmp_path: Path) -> None:
        channel = {"id": "PS", "endpoint_of": ["SR/Q1", "SR/BPM1"], "on": {"device": "SR/Q1"}}
        slices = [{"element": "Q1", "device": "SR/Q1"}]
        models = [_wired("PS", slices=slices)]
        files = _with_channels(channel, **{"simulation/models.yaml": models})
        error = _rule(tmp_path, files, "pair-invalid")
        assert error.detail == "`endpoint_of` device SR/BPM1 is named by no slice"

    def test_an_unwired_endpoint_channel_is_free(self, tmp_path: Path) -> None:
        files = _with_channels({"id": "PS", "endpoint_of": ["SR/Q1", "SR/BPM1"]})
        assert _run(tmp_path, files).ok

    def test_a_split_magnet_covers_every_endpoint(self, tmp_path: Path) -> None:
        channel = {"id": "PS", "endpoint_of": ["SR/Q1", "SR/BPM1"], "on": {"device": "SR/Q1"}}
        slices = [
            {"element": "Q1", "device": "SR/Q1", "weight": 2.0},
            {"element": "B1", "device": "SR/BPM1"},
        ]
        models = [_wired("PS", slices=slices)]
        files = _with_channels(channel, **{"simulation/models.yaml": models})
        assert _run(tmp_path, files).ok


#: The kind of a refused value's stop, by the stage that refuses it.
_STOP_KIND = {"schema": "source-invalid", "records": "value-invalid"}


class TestValueRules:
    @pytest.mark.parametrize(
        ("channel", "detail"),
        [
            ({"value_type": "enum"}, "a enum channel has no `options`"),
            ({"value_type": "enum", "options": ["ONLY"]}, "fewer than 2 `options`"),
            ({"value_type": "bool", "options": ["A", "B", "C"]}, "has 3 `options`, not 2"),
            (
                {"value_type": "enum", "options": [f"L{i}" for i in range(17)]},
                "more than 16",
            ),
            ({"value_type": "enum", "options": ["A", "X" * 26]}, "at most 25 characters"),
            ({"value_type": "enum", "options": ["A", "A"]}, "repeats a label"),
            ({"options": ["A", "B"]}, "a float channel carries `options`"),
            ({"value_type": "waveform"}, "needs `shape`"),
            ({"value_type": "waveform", "shape": [0]}, "needs `shape`"),
            ({"value_type": "int", "shape": [2]}, "a int channel carries `shape`"),
            ({"value_type": "string", "shape": [2, 2]}, "`shape` is not one int above 0"),
            ({"value_type": "string", "shape": [0]}, "`shape` is not one int above 0"),
            ({"value_type": "int", "precision": 2}, "a int channel carries `precision`"),
            ({"precision": -1}, "`precision` is not an int from 0 to 17"),
            ({"precision": 18}, "`precision` is not an int from 0 to 17"),
        ],
        ids=[
            "enum-no-options",
            "enum-one-label",
            "bool-three-labels",
            "enum-too-many",
            "label-too-long",
            "label-repeated",
            "options-on-float",
            "waveform-no-shape",
            "waveform-zero-dim",
            "shape-on-int",
            "string-two-dims",
            "string-zero-length",
            "precision-on-int",
            "precision-negative",
            "precision-above-17",
        ],
    )
    def test_options_and_shape_presence(
        self, tmp_path: Path, channel: dict[str, Any], detail: str
    ) -> None:
        error = _rule(tmp_path, _with_channels({"id": "T", **channel}), "value-invalid")
        assert detail in error.detail

    def test_a_channel_named_as_the_value_field_of_a_record_is_refused(
        self, tmp_path: Path
    ) -> None:
        error = _rule(tmp_path, _with_channels({"id": "T.VAL"}), "value-invalid")
        assert error.detail == "the address ends in `.VAL`, the value field of the record before it"
        assert error.remedy == "state the record; its value field is served with it"

    def test_the_value_field_of_a_stated_record_is_refused_too(self, tmp_path: Path) -> None:
        files = _with_channels({"id": "T"}, {"id": "T.VAL"})
        error = _rule(tmp_path, files, "value-invalid")
        assert error.record_id == "T.VAL"

    @pytest.mark.parametrize("address", ["T.DESC", "T.HIGH", "T.VALUE", "TVAL", "T.VAL.X"])
    def test_another_field_name_is_a_channel_of_its_own(self, tmp_path: Path, address: str) -> None:
        result = _run(tmp_path, _with_channels({"id": address}))
        assert result.ok, _lines(result)

    def test_a_precision_of_17_is_accepted(self, tmp_path: Path) -> None:
        assert _run(tmp_path, _with_channels({"id": "T", "precision": 17})).ok

    def test_a_bool_gets_its_default_labels(self, tmp_path: Path) -> None:
        result = _run(tmp_path, _with_channels({"id": "T", "value_type": "bool"}))
        assert result.ok, _lines(result)
        [channel] = [c for c in result.validated.document["channels"] if c["id"] == "T"]
        assert channel["options"] == list(DEFAULT_BOOL_OPTIONS)
        assert "options" in channel["provenance"]["defaults"]

    @pytest.mark.parametrize(
        "seed", [{"noise": {"absolute": 0.1}}, {"drift": {"amplitude": 1, "period_s": 5}}]
    )
    def test_motion_on_a_non_float_is_value_invalid_only(
        self, tmp_path: Path, seed: dict[str, Any]
    ) -> None:
        # A non-float setpoint with motion: value-invalid, never also behaviour-invalid.
        files = _tree(
            **{
                "records/channels.yaml": [
                    {**SP, "value_type": "int"},
                    {**RB, "value_type": "int"},
                    X,
                ],
                "simulation/behaviours.yaml": {"Q1:SP": seed},
            }
        )
        error = _rule(tmp_path, files, "value-invalid")
        assert "apply to float channels only" in error.detail
        assert error.sources == ("simulation/behaviours.yaml",)

    def test_drift_period_must_be_positive(self, tmp_path: Path) -> None:
        files = _tree(
            **{"simulation/behaviours.yaml": {"Q1:RB": {"drift": {"amplitude": 1, "period_s": 0}}}}
        )
        assert "period_s" in _rule(tmp_path, files, "value-invalid").detail

    @pytest.mark.parametrize(
        ("clamp", "stage", "said"),
        [
            ([2.0, 1.0], "records", "`clamp` low 2.0 is above high 1.0"),
            ([1.0], "schema", "path channels.1.simulation.clamp "),
            ([None, float("inf")], "records", "`clamp` side inf is not a finite number or null"),
            (["low", 1.0], "records", "`clamp` side low is not a finite number or null"),
        ],
        ids=["low-above-high", "one-side", "infinite", "string"],
    )
    def test_clamp_shape(self, tmp_path: Path, clamp: list[Any], stage: str, said: str) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {"clamp": clamp}}})
        error = _one(tmp_path, files, stage)
        assert error.kind == _STOP_KIND[stage]
        assert said in error.format_message()

    def test_clamp_with_open_sides_builds(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {"clamp": [None, 5.0]}}})
        assert _run(tmp_path, files).ok

    def test_clamp_on_a_non_float(self, tmp_path: Path) -> None:
        files = _with_channels(
            {"id": "T", "value_type": "int"},
            **{"simulation/behaviours.yaml": {"T": {"clamp": [0, 1]}}},
        )
        assert "`clamp`" in _rule(tmp_path, files, "value-invalid").detail

    @pytest.mark.parametrize(
        "limits",
        [
            {"warning": [None, 1.0]},
            {"alarm": [-2.0, None]},
            {"warning": [-1.0, 1.0], "alarm": [-2.0, 2.0]},
            {"warning": [None, 1.0], "alarm": [None, 1.0]},
            {"warning": [0, 1]},
        ],
        ids=["warning-high", "alarm-low", "both", "equal-sides", "ints"],
    )
    def test_alarm_limits_build(self, tmp_path: Path, limits: dict[str, Any]) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {"alarm_limits": limits}}})
        assert _run(tmp_path, files).ok

    @pytest.mark.parametrize(
        ("limits", "stage", "said"),
        [
            ({}, "records", "`alarm_limits` {} states neither"),
            ({"warning": [None, None]}, "records", "`alarm_limits.warning` states neither side"),
            (
                {"warning": [2.0, 1.0]},
                "records",
                "`alarm_limits.warning` low 2.0 is not below high 1.0",
            ),
            (
                {"warning": [1.0, 1.0]},
                "records",
                "`alarm_limits.warning` low 1.0 is not below high 1.0",
            ),
            ({"warning": [1.0]}, "schema", "path channels.1.simulation.alarm_limits.warning "),
            (
                {"alarm": [None, float("inf")]},
                "records",
                "`alarm_limits.alarm` side inf is not a finite number or null",
            ),
            (
                {"alarm": ["low", 1.0]},
                "records",
                "`alarm_limits.alarm` side low is not a finite number or null",
            ),
            (
                {"warning": [None, 2.0], "alarm": [None, 1.0]},
                "records",
                "`alarm_limits.alarm` high 1.0 is below `warning` high 2.0",
            ),
            (
                {"warning": [-2.0, None], "alarm": [-1.0, None]},
                "records",
                "`alarm_limits.alarm` low -1.0 is above `warning` low -2.0",
            ),
            ({"minor": [None, 1.0]}, "schema", "path channels.1.simulation.alarm_limits.minor "),
            ([None, 1.0], "schema", "path channels.1.simulation.alarm_limits "),
        ],
        ids=[
            "empty",
            "no-side",
            "low-above-high",
            "low-equals-high",
            "one-side",
            "infinite",
            "string",
            "alarm-high-inside-warning",
            "alarm-low-inside-warning",
            "unknown-band",
            "bare-list",
        ],
    )
    def test_alarm_limits_shape(self, tmp_path: Path, limits: Any, stage: str, said: str) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {"alarm_limits": limits}}})
        error = _one(tmp_path, files, stage)
        assert error.kind == _STOP_KIND[stage]
        assert said in error.format_message()

    def test_alarm_limits_on_a_non_float(self, tmp_path: Path) -> None:
        files = _with_channels(
            {"id": "T", "value_type": "int"},
            **{"simulation/behaviours.yaml": {"T": {"alarm_limits": {"warning": [0, 1]}}}},
        )
        assert "`alarm_limits`" in _rule(tmp_path, files, "value-invalid").detail

    def test_linear_with_nominal(self, tmp_path: Path) -> None:
        seeds = {"T": {"linear": {"BPM1:X": 1.0}, "start": 2.0}}
        files = _with_channels({"id": "T"}, **{"simulation/behaviours.yaml": seeds})
        assert "`start`" in _rule(tmp_path, files, "value-invalid").detail

    def test_linear_on_a_non_float(self, tmp_path: Path) -> None:
        seeds = {"T": {"linear": {"BPM1:X": 1.0}}}
        files = _with_channels(
            {"id": "T", "value_type": "int"}, **{"simulation/behaviours.yaml": seeds}
        )
        assert "`linear`" in _rule(tmp_path, files, "value-invalid").detail

    def test_linear_with_a_wired_input(self, tmp_path: Path) -> None:
        seeds = {"T": {"linear": {"Q1:SP": 1.0}}}
        files = _with_channels(
            {"id": "T"},
            **{"simulation/behaviours.yaml": seeds, "simulation/models.yaml": [_wired("Q1:SP")]},
        )
        error = _rule(tmp_path, files, "value-invalid")
        assert error.detail == "`linear` input Q1:SP is wired"

    def test_linear_with_a_non_float_input(self, tmp_path: Path) -> None:
        seeds = {"T": {"linear": {"S": 1.0}}}
        files = _with_channels(
            {"id": "T"},
            {"id": "S", "value_type": "string"},
            **{"simulation/behaviours.yaml": seeds},
        )
        assert "not float" in _rule(tmp_path, files, "value-invalid").detail

    def test_linear_cycle(self, tmp_path: Path) -> None:
        seeds = {"A": {"linear": {"B": 1.0}}, "B": {"linear": {"A": -1.0}}}
        files = _with_channels({"id": "A"}, {"id": "B"}, **{"simulation/behaviours.yaml": seeds})
        error = _rule(tmp_path, files, "value-invalid")
        assert (error.record_id, error.detail) == ("A", "`linear` inputs form a cycle: A -> B -> A")

    def test_linear_over_unwired_inputs_builds(self, tmp_path: Path) -> None:
        seeds = {"NET": {"linear": {"FWD": 1.0, "REV": -1.0}}}
        files = _with_channels(
            {"id": "FWD"}, {"id": "REV"}, {"id": "NET"}, **{"simulation/behaviours.yaml": seeds}
        )
        assert _run(tmp_path, files).ok

    @pytest.mark.parametrize(
        ("channel", "nominal"),
        [
            ({}, True),
            ({}, "high"),
            ({"value_type": "int"}, "3"),
            ({"value_type": "bool"}, "MAYBE"),
            ({"value_type": "enum", "options": ["A", "B"]}, 5),
            ({"value_type": "string"}, 1),
            ({"value_type": "string"}, "s" * 40),
            ({"value_type": "string", "shape": [8]}, "s" * 8),
            ({"value_type": "waveform", "shape": [2]}, [1.0, 2.0, 3.0]),
        ],
        ids=[
            "float-bool",
            "float-str",
            "int-str",
            "bool-label",
            "enum-index",
            "string",
            "short-text-too-long",
            "long-text-too-long",
            "waveform",
        ],
    )
    def test_a_nominal_is_coerced_by_value_type(
        self, tmp_path: Path, channel: dict[str, Any], nominal: Any
    ) -> None:
        files = _with_channels(
            {"id": "T", **channel}, **{"simulation/behaviours.yaml": {"T": {"start": nominal}}}
        )
        error = _rule(tmp_path, files, "value-invalid")
        assert error.detail.startswith("`start` of channel T: ")
        assert error.sources == ("simulation/behaviours.yaml",)

    def test_a_coercible_nominal_builds(self, tmp_path: Path) -> None:
        channels = [
            {"id": "I", "value_type": "int"},
            {"id": "E", "value_type": "enum", "options": ["A", "B"]},
            {"id": "W", "value_type": "waveform", "shape": [2, 2]},
        ]
        seeds = {"I": {"start": 3.0}, "E": {"start": 1}, "W": {"start": [[1, 2], [3, 4]]}}
        assert _run(tmp_path, _with_channels(*channels, **{"simulation/behaviours.yaml": seeds})).ok

    def test_a_text_that_fits_its_channel_builds_and_the_view_carries_the_length(
        self, tmp_path: Path
    ) -> None:
        channels = [
            {"id": "S", "value_type": "string"},
            {"id": "L", "value_type": "string", "shape": [64]},
        ]
        seeds = {"S": {"start": "s" * 39}, "L": {"start": "s" * 63}}
        result = _run(tmp_path, _with_channels(*channels, **{"simulation/behaviours.yaml": seeds}))
        assert result.ok, _lines(result)
        shapes = {c["id"]: c.get("shape") for c in result.validated.document["channels"]}
        assert (shapes["S"], shapes["L"]) == (None, [64])

    def test_limit_bounds_on_a_non_numeric_channel(self, tmp_path: Path) -> None:
        limits = {
            "records": [{"address": "T", "min_value": 0.0}],
        }
        files = _with_channels({"id": "T", "value_type": "string"}, **{"limits.yaml": limits})
        error = _rule(tmp_path, files, "value-invalid")
        assert (error.record_kind, error.record_id) == ("limit", "T")
        assert error.detail == "`min_value` on a string channel"

    def test_override_is_coerced(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/scenarios/s.yaml": {"overrides": {"Q1:SP": "high"}}})
        error = _rule(tmp_path, files, "value-invalid")
        assert (error.record_kind, error.record_id) == ("scenario", "s")
        assert error.detail.startswith("`overrides.Q1:SP` of channel Q1:SP: ")

    def test_error_value_is_coerced(self, tmp_path: Path) -> None:
        files = self._monitor_map({"channels": {"BPM1:X": {"offset": [1, 2]}}})
        error = _computed(tmp_path, files)
        assert error.kind == "value-invalid", error.format_message()
        assert error.detail.startswith("`errors.channels.BPM1:X.offset`: ")

    def test_stuck_under_errors_channels_is_refused_as_no_map_of_fields(
        self, tmp_path: Path
    ) -> None:
        models = {"simulation/models.yaml": [_wired("Q1:SP")]}
        files = _tree(
            **models,
            **{"simulation/scenarios/s.yaml": {"errors": {"channels": {"Q1:SP": "stuck"}}}},
        )
        error = _computed(tmp_path, files)
        assert error.format_message() == (
            "facility: value-invalid: scenario s — `errors.channels.Q1:SP` is 'stuck', not a map "
            "of error fields; fix: list the channel under `channel_faults.stuck`; an error is "
            "`{<field>: <value>}`"
        )

    @pytest.mark.parametrize(
        ("word", "builds", "refused"),
        [
            ("stuck", ["Q1:SP"], ["Q1:RB", "N"]),
            ("frozen", ["Q1:RB", "N"], ["Q1:SP"]),
            ("disconnected", ["Q1:SP", "Q1:RB", "N"], []),
            ("unreachable", ["Q1:SP", "Q1:RB", "N"], []),
        ],
    )
    def test_a_channel_fault_holds_its_roles(
        self, tmp_path: Path, word: str, builds: list[str], refused: list[str]
    ) -> None:
        roles = {"Q1:SP": "setpoint", "Q1:RB": "readback", "N": "none"}
        for address in builds:
            files = _with_channels(
                {"id": "N", "role": "none"},
                **{"simulation/scenarios/s.yaml": {"channel_faults": {word: [address]}}},
            )
            assert _run(tmp_path / f"ok-{address}", files).ok
        for address in refused:
            files = _with_channels(
                {"id": "N", "role": "none"},
                **{"simulation/scenarios/s.yaml": {"channel_faults": {word: [address]}}},
            )
            error = _rule(tmp_path / f"bad-{address}", files, "value-invalid")
            assert error.detail == (
                f"`channel_faults.{word}` {address} is a {roles[address]} channel"
            )
            assert error.remedy == (
                "`stuck` faults a setpoint, `frozen` a reading, `disconnected` and "
                "`unreachable` any channel"
            )

    @pytest.mark.parametrize("block", [["Q1:RB"], {"Q1:RB": 1}])
    def test_channel_faults_map_words_to_lists(self, tmp_path: Path, block: Any) -> None:
        files = _tree(**{"simulation/scenarios/s.yaml": {"channel_faults": block}})
        error = _rule(tmp_path, files, "value-invalid")
        assert error.detail == (
            f"`channel_faults` is {block!r}, not a mapping of fault word to a list"
        )

    @pytest.mark.parametrize("clock", ["wall", "passes"])
    def test_a_scenario_states_its_clock(self, tmp_path: Path, clock: str) -> None:
        files = _tree(**{"simulation/scenarios/s.yaml": {"clock": clock}})
        assert _run(tmp_path, files).ok

    def test_a_clock_that_is_neither_wall_nor_passes_is_refused(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/scenarios/s.yaml": {"clock": "ticks"}})
        error = _one(tmp_path, files, "schema")
        assert error.record_id.endswith(".clock"), error.format_message()
        assert "s.yaml" in " ".join(error.sources), error.format_message()

    @pytest.mark.parametrize("per_step", [1, 2, 50])
    def test_a_passes_clock_states_the_writes_of_a_step(
        self, tmp_path: Path, per_step: int
    ) -> None:
        scenario = {"clock": "passes", "writes_per_step": per_step}
        files = _tree(**{"simulation/scenarios/s.yaml": scenario})
        assert _run(tmp_path, files).ok

    @pytest.mark.parametrize("per_step", [0, -1, 1.5, "two"])
    def test_writes_of_a_step_that_are_no_whole_number_of_one_or_more_are_refused(
        self, tmp_path: Path, per_step: object
    ) -> None:
        scenario = {"clock": "passes", "writes_per_step": per_step}
        files = _tree(**{"simulation/scenarios/s.yaml": scenario})
        error = _one(tmp_path, files, "schema")
        assert error.record_id.endswith(".writes_per_step"), error.format_message()

    @pytest.mark.parametrize("stated", [{}, {"clock": "wall"}])
    def test_writes_of_a_step_without_the_passes_clock_are_refused(
        self, tmp_path: Path, stated: dict[str, str]
    ) -> None:
        files = _tree(**{"simulation/scenarios/s.yaml": {**stated, "writes_per_step": 2}})
        error = _one(tmp_path, files, "records")
        assert error.kind == "value-invalid", error.format_message()
        assert "writes_per_step" in error.format_message()
        assert "clock: passes" in error.format_message()

    def _monitor_map(self, errors: dict[str, Any]) -> dict[str, Any]:
        model = _wired("Q1:SP")
        model["wiring"].append(
            {"reads": [{"address": "BPM1:X"}], "element": "BPM1", "engine": {"axis": "x"}}
        )
        return _tree(
            **{
                "simulation/models.yaml": [model],
                "simulation/scenarios/s.yaml": {"errors": errors},
            }
        )

    def test_an_error_field_map_on_a_monitor_reading_and_its_device_builds(
        self, tmp_path: Path
    ) -> None:
        files = self._monitor_map(
            {
                "channels": {"BPM1:X": {"offset": 1e-4}},
                "devices": {"SR/BPM1": {"roll": 0.01}},
            }
        )
        result = _built(tmp_path, files)
        assert result.ok, _lines(result)

    def test_an_error_field_map_names_the_engine_fields(self, tmp_path: Path) -> None:
        files = self._monitor_map({"channels": {"BPM1:X": {"cal_factor": 1.1}}})
        error = _computed(tmp_path, files)
        assert error.format_message() == (
            "facility: value-invalid: scenario s — `errors.channels.BPM1:X.cal_factor` is not an "
            "error field of BPM1:X; fix: use one of gain, noise, offset, polarity"
        )

    def test_roll_on_a_monitor_reading_names_the_monitor(self, tmp_path: Path) -> None:
        files = self._monitor_map({"channels": {"BPM1:X": {"roll": 0.01}}})
        error = _computed(tmp_path, files)
        assert error.format_message() == (
            "facility: value-invalid: scenario s — `errors.channels.BPM1:X.roll` is not an "
            "error field of BPM1:X; fix: state `roll` on the monitor's device: `errors.devices.SR/BPM1`"
        )


class TestStillRules:
    def test_still_all_and_a_list_of_float_readings_build(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/scenarios/a.yaml": {"still": "all"},
                "simulation/scenarios/b.yaml": {"still": ["BPM1:X", "Q1:RB"]},
            }
        )
        assert _run(tmp_path, files).ok

    @pytest.mark.parametrize(
        "still", ["none", [], [1.0], True], ids=["word", "empty", "number", "bool"]
    )
    def test_still_is_all_or_a_list_of_addresses(self, tmp_path: Path, still: Any) -> None:
        files = _tree(**{"simulation/scenarios/s.yaml": {"still": still}})
        error = _rule(tmp_path, files, "value-invalid")
        assert (error.record_kind, error.record_id) == ("scenario", "s")
        assert error.detail == (
            f"`still` is {still!r}, neither `all` nor a list of addresses and selections"
        )
        assert error.remedy == "write `still: all` or a list of addresses and selections"

    def test_a_still_entry_may_be_a_scoped_selection(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "records/places.yaml": [{"id": "SR"}],
                "records/groups.yaml": [{"id": "bpms", "members": ["SR/BPM1"]}],
                "simulation/scenarios/s.yaml": {
                    "still": [
                        "BPM1:X",
                        {"place": "SR", "engine_role": "monitor", "plane": "x"},
                        {"group": "bpms"},
                        {"group": "bpms", "signal": "current"},
                    ]
                },
            },
        )
        report = _run(tmp_path, files)
        assert report.ok, _lines(report)

    @pytest.mark.parametrize(
        ("entry", "detail"),
        [
            ({"place": "SR", "kind": "bpm"}, "has no key `kind`"),
            ({"engine_role": "monitor"}, "names neither a place nor a group"),
            ({}, "names neither a place nor a group"),
            ({"model": "optics"}, "has no key `model`"),
            ({"place": "SR", "engine_role": "sensor"}, "an engine role, not 'sensor'"),
            ({"place": "SR", "plane": "z"}, "a wiring plane, not 'z'"),
            ({"place": 7}, "a selection's values are strings, not 7"),
        ],
        ids=["unknown-key", "unscoped", "empty", "model", "bad-role", "bad-plane", "non-string"],
    )
    def test_a_refused_still_selection_stops_with_its_reason(
        self, tmp_path: Path, entry: dict[str, Any], detail: str
    ) -> None:
        files = _tree(
            **{
                "records/places.yaml": [{"id": "SR"}],
                "records/groups.yaml": [{"id": "bpms", "members": ["SR/BPM1"]}],
                "simulation/scenarios/s.yaml": {"still": [entry]},
            }
        )
        error = _rule(tmp_path, files, "value-invalid")
        assert (error.record_kind, error.record_id) == ("scenario", "s")
        assert detail in error.detail
        assert error.remedy

    def test_a_still_selection_keyed_role_is_refused_with_the_selection_keys(
        self, tmp_path: Path
    ) -> None:
        files = _tree(
            **{
                "records/places.yaml": [{"id": "SR"}],
                "records/groups.yaml": [{"id": "bpms", "members": ["SR/BPM1"]}],
                "simulation/scenarios/s.yaml": {"still": [{"place": "SR", "role": "monitor"}]},
            }
        )
        error = _rule(tmp_path, files, "value-invalid")
        assert (error.record_kind, error.record_id) == ("scenario", "s")
        assert "has no key `role`" in error.detail
        assert "model" not in error.remedy
        assert all(
            key in error.remedy for key in ("place", "group", "signal", "engine_role", "plane")
        )

    @pytest.mark.parametrize(
        ("entry", "kind", "named"),
        [
            ({"place": "GONE"}, "place", "GONE"),
            ({"group": "GONE"}, "group", "GONE"),
        ],
        ids=["place", "group"],
    )
    def test_a_still_selection_names_records_of_the_file(
        self, tmp_path: Path, entry: dict[str, Any], kind: str, named: str
    ) -> None:
        files = _tree(
            **{
                "records/places.yaml": [{"id": "SR"}],
                "records/groups.yaml": [{"id": "bpms", "members": ["SR/BPM1"]}],
                "simulation/scenarios/s.yaml": {"still": [entry]},
            }
        )
        error = _one(tmp_path, files, "references")
        assert error.kind == "reference-missing"
        assert f"`still` names {kind} {named}" in error.format_message()

    def test_still_lists_only_float_readings(self, tmp_path: Path) -> None:
        files = _with_channels(
            {"id": "T", "value_type": "string"}, **{"simulation/scenarios/s.yaml": {"still": ["T"]}}
        )
        error = _rule(tmp_path, files, "value-invalid")
        assert error.detail == "`still` lists T, a string channel"
        assert error.remedy == "remove T from `still`; only a float reading moves"

    @pytest.mark.parametrize(
        ("still", "slot", "block"),
        [
            (["BPM1:X"], "noise", {"BPM1:X": {"absolute": 0.1}}),
            ("all", "noise", {"BPM1:X": {"absolute": 0.1}}),
            (["BPM1:X"], "couple", {"BPM1:X": [{"driver": "d", "gain": 1.0}]}),
        ],
        ids=["listed-noise", "all-noise", "listed-couple"],
    )
    def test_a_scenario_stilling_a_reading_sets_none_of_its_motion(
        self, tmp_path: Path, still: Any, slot: str, block: dict[str, Any]
    ) -> None:
        files = _tree(**{"simulation/scenarios/s.yaml": {"still": still, slot: block}})
        error = _rule(tmp_path, files, "value-invalid")
        assert error.detail == f"`{slot}.BPM1:X` sets the motion of a reading `still` stills"
        assert error.remedy == "a scenario either stills a reading or sets its motion"

    def test_a_scenario_stilling_one_reading_sets_anothers_noise(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/scenarios/s.yaml": {
                    "still": ["Q1:RB"],
                    "noise": {"BPM1:X": {"absolute": 0.1}},
                }
            }
        )
        assert _run(tmp_path, files).ok


class TestMachineStateRules:
    FILE = "machine_state.yaml"

    def _stop(self, tmp_path: Path, stage: str, *entries: Any) -> FacilityBuildError:
        """The one stop of a list of ``entries``, which names its file in the printed line."""
        channels = (
            {"id": "ON", "value_type": "bool"},
            {"id": "MODE", "value_type": "enum", "options": ["Off", "Run"]},
            {"id": "NAME", "value_type": "string"},
            {"id": "TRACE", "value_type": "waveform", "shape": [4]},
        )
        error = _one(tmp_path, _with_channels(*channels, **{self.FILE: list(entries)}), stage)
        assert error.record_kind == "channel"
        assert error.sources == (self.FILE,)
        assert self.FILE in error.format_message()
        return error

    def test_a_list_with_every_key_builds_as_written(self, tmp_path: Path) -> None:
        listed = [
            {"channel": "ON", "system": "Power", "kind": "switch"},
            {"channel": "Q1:SP", "system": "Magnets", "kind": "setting", "limit": {"absolute": 1}},
            {
                "channel": "Q1:RB",
                "system": "Magnets",
                "kind": "reading",
                "limit": {"relative": 0.01},
            },
            {"channel": "COUNT", "limit": {"absolute": 0.5}},
            {"channel": "NAME"},
        ]
        channels = (
            {"id": "ON", "value_type": "bool"},
            {"id": "COUNT", "value_type": "int"},
            {"id": "NAME", "value_type": "string"},
        )
        result = _built(tmp_path, _with_channels(*channels, **{self.FILE: listed}))
        assert result.ok, _lines(result)
        assert result.validated.document["machine_state"] == listed

    @pytest.mark.parametrize(
        ("entry", "stated"),
        [
            pytest.param({"kind": "knob"}, "`kind`: input should be 'setting'", id="kind"),
            pytest.param({"kind": None}, "`kind` is empty", id="kind-empty"),
            pytest.param({"system": 5}, "`system`: input should be a valid string", id="system"),
            pytest.param({"system": None}, "`system` is empty", id="system-empty"),
            pytest.param({"system": ""}, "`system` is empty", id="system-empty-text"),
            pytest.param({"limit": None}, "`limit` is empty", id="limit-empty"),
            pytest.param({"limit": 5}, "`limit` is 5, not `absolute` or `relative`", id="bare"),
            pytest.param({"limit": {}}, "neither `absolute` nor `relative`", id="neither"),
            pytest.param(
                {"limit": {"absolute": 1, "relative": 0.1}},
                "both `absolute` and `relative`",
                id="both",
            ),
            pytest.param({"limit": {"absolute": 0}}, "`limit.absolute` is 0", id="zero"),
            pytest.param({"limit": {"relative": -0.1}}, "`limit.relative` is -0.1", id="negative"),
            pytest.param({"limit": {"absolute": None}}, "`limit.absolute` is None", id="no-number"),
            pytest.param({"limit": {"absolute": True}}, "`limit.absolute` is True", id="bool"),
            pytest.param({"limit": {"absolute": "x"}}, "`limit.absolute` is 'x'", id="text"),
            pytest.param({"limit": {"absolute": float("inf")}}, "is inf", id="infinite"),
            pytest.param({"limit": {"absolute": float("nan")}}, "is nan", id="not-a-number"),
        ],
    )
    def test_an_entry_of_the_wrong_form(
        self, tmp_path: Path, entry: dict[str, Any], stated: str
    ) -> None:
        error = self._stop(tmp_path, "schema", {"channel": "Q1:RB"}, {"channel": "Q1:SP", **entry})
        assert (error.kind, error.record_id) == ("source-invalid", "Q1:SP")
        assert stated in error.detail

    def test_an_exponent_that_yaml_reads_as_text(self, tmp_path: Path) -> None:
        files = _tree(**{self.FILE: "- channel: Q1:SP\n  limit: {absolute: 1e-5}\n"})
        error = _one(tmp_path, files, "schema")
        assert "`limit.absolute` is '1e-5'" in error.detail
        assert error.remedy == "write the number with a decimal point and no quotes, as in `1.0e-5`"
        files[self.FILE] = "- channel: Q1:SP\n  limit: {absolute: 1.0e-5}\n"
        assert _run(tmp_path, files).ok

    def test_an_unknown_key(self, tmp_path: Path) -> None:
        error = self._stop(tmp_path, "load", {"channel": "Q1:SP", "tolerance": 1})
        assert (error.kind, error.record_id) == ("source-invalid", "Q1:SP")

    def test_a_channel_listed_twice(self, tmp_path: Path) -> None:
        error = self._stop(
            tmp_path,
            "schema",
            {"channel": "Q1:SP", "system": "Magnets"},
            {"channel": "Q1:RB"},
            {"channel": "Q1:SP", "system": "Power"},
        )
        assert (error.kind, error.record_id) == ("source-invalid", "Q1:SP")
        assert "entries 0 and 2" in error.detail

    def test_an_unknown_channel(self, tmp_path: Path) -> None:
        error = self._stop(tmp_path, "references", {"channel": "Q1:SP"}, {"channel": "Q9:SP"})
        _missing(error, "channel", "Q9:SP", "names channel Q9:SP, which does not exist")

    def test_a_former_address_names_the_new_one(self, tmp_path: Path) -> None:
        channels = [{**SP, "former_addresses": ["OLD:SP"]}, RB, X]
        files = _tree(**{"records/channels.yaml": channels, self.FILE: [{"channel": "OLD:SP"}]})
        error = _one(tmp_path, files, "references")
        _missing(error, "channel", "OLD:SP", "channel Q1:SP lists it in former_addresses")
        assert error.remedy == "point `channel` at Q1:SP"

    @pytest.mark.parametrize("address", ["ON", "MODE", "NAME"])
    def test_a_limit_on_a_channel_that_is_not_numeric(self, tmp_path: Path, address: str) -> None:
        error = self._stop(
            tmp_path,
            "records",
            {"channel": address, "limit": {"absolute": 1}},
            {"channel": "Q1:SP"},
        )
        assert (error.kind, error.record_id) == ("value-invalid", address)
        assert "states a `limit` on a" in error.detail

    @pytest.mark.parametrize("entry", [{}, {"limit": {"absolute": 1}}], ids=["plain", "limit"])
    def test_an_array_channel(self, tmp_path: Path, entry: dict[str, Any]) -> None:
        error = self._stop(tmp_path, "records", {"channel": "TRACE", **entry})
        assert (error.kind, error.record_id) == ("value-invalid", "TRACE")
        assert "lists a waveform channel" in error.detail

    def test_a_further_address_has_the_type_of_its_record(self, tmp_path: Path) -> None:
        wired = _wired("ON")
        wired["wiring"][0]["reads"][0]["also"] = ["ON:COPY"]
        files = _placed(
            _with_channels(
                {"id": "ON", "value_type": "bool"},
                {"id": "ON:COPY"},
                **{
                    "simulation/models.yaml": [wired],
                    self.FILE: [{"channel": "ON:COPY", "limit": {"absolute": 1}}],
                },
            ),
            "ON",
        )
        error = _rule(tmp_path, files, "value-invalid")
        assert error.record_id == "ON:COPY"
        assert "a `limit` on a bool channel" in error.detail


class TestLimitRules:
    def _limits(self, *records: dict[str, Any]) -> dict[str, Any]:
        return {"limits.yaml": {"records": list(records)}}

    def test_writable_only_on_a_setpoint(self, tmp_path: Path) -> None:
        files = _tree(**self._limits({"address": "Q1:RB", "writable": True}))
        error = _rule(tmp_path, files, "limit-invalid")
        assert error.format_message() == (
            "facility: limit-invalid: limit Q1:RB — `writable: true` on a readback channel; "
            "fix: remove `writable`; only a setpoint is writable"
        )

    def test_a_locked_setpoint_builds(self, tmp_path: Path) -> None:
        files = _tree(
            **self._limits(
                {"address": "Q1:SP", "writable": False, "min_value": 0.0, "max_value": 1.0}
            )
        )
        assert _run(tmp_path, files).ok

    def test_the_limit_bounds_are_float_slots_of_a_limits_record(self) -> None:
        record = yaml.safe_load(CORE_YAML.read_text(encoding="utf-8"))["classes"]["LimitRecord"]
        attributes = record["attributes"]
        assert {slot: attributes[slot].get("range") for slot in LIMIT_BOUNDS} == dict.fromkeys(
            LIMIT_BOUNDS, "float"
        )

    @pytest.mark.parametrize(
        ("record", "role", "value_type", "answer"),
        [
            ({"min_value": 0.0}, "setpoint", "float", ("max_value",)),
            ({"max_step": 0.5}, "setpoint", "float", ("min_value", "max_value")),
            ({"min_value": 0.0, "max_value": 1.0}, "setpoint", "float", ()),
            ({"min_value": 0.0, "max_value": 1.0, "writable": False}, "setpoint", "float", None),
            ({"min_value": 0.0}, "readback", "float", None),
            ({}, "setpoint", "bool", ("writable",)),
            ({"writable": True}, "setpoint", "bool", ()),
        ],
        ids=[
            "one-edge",
            "no-edge",
            "both-edges",
            "locked",
            "readback",
            "bool-unstated",
            "bool-writable",
        ],
    )
    def test_a_record_says_what_it_lacks_to_be_writable(
        self,
        record: dict[str, Any],
        role: str,
        value_type: str,
        answer: tuple[str, ...] | None,
    ) -> None:
        assert record_missing(record, role, value_type) == answer
        assert record_writable(record, role, value_type) is (answer == ())

    @pytest.mark.parametrize(
        ("record", "answer"),
        [
            ({"min_value": 0.0, "max_value": 1.0}, (0.0, 1.0)),
            ({"min_value": 0, "max_value": 250}, (0.0, 250.0)),
            ({"min_value": 0.0}, None),
            ({"max_step": 0.5}, None),
            ({"writable": True}, None),
        ],
        ids=["both-edges", "ints", "one-edge", "no-edge", "non-numeric"],
    )
    def test_a_record_states_its_range(
        self, record: dict[str, Any], answer: tuple[float, float] | None
    ) -> None:
        span = record_range(record)
        assert span == answer
        assert span is None or all(type(edge) is float for edge in span)

    def test_limit_records_are_the_records_by_address(self) -> None:
        document = {
            "limits": {
                "records": [
                    {"address": "Q2:SP", "min_value": 0.0},
                    {"address": "Q1:SP", "max_value": 1.0},
                ]
            }
        }
        records = limit_records(document)
        assert list(records) == ["Q1:SP", "Q2:SP"]
        assert records["Q2:SP"] == {"address": "Q2:SP", "min_value": 0.0}
        assert limit_records({}) == {}

    def test_what_a_record_lacks_reads_as_one_phrase(self) -> None:
        assert missing_text({"min_value": 0.0}, ("max_value",)) == "min_value 0.0, no max_value"
        assert missing_text({}, ("writable",)) == "no writable: true"

    def test_the_writable_stop_names_both_edges_when_both_are_missing(self, tmp_path: Path) -> None:
        files = _tree(**self._limits({"address": "Q1:SP", "writable": True}))
        error = _rule(tmp_path, files, "limit-invalid")
        assert error.format_message() == (
            "facility: limit-invalid: limit Q1:SP — `writable: true` on a float setpoint "
            "without `min_value`, `max_value`; fix: state `min_value`, `max_value`"
        )

    def test_integral_bounds_on_an_int_channel(self, tmp_path: Path) -> None:
        files = _with_channels(
            {"id": "T", "role": "setpoint", "value_type": "int"},
            **self._limits({"address": "T", "min_value": 0, "max_value": 2.5}),
        )
        error = _rule(tmp_path, files, "limit-invalid")
        assert error.detail == "`max_value` 2.5 on an int channel is not integral"


class TestSeedRules:
    def test_noise_on_a_setpoint(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:SP": {"noise": {"absolute": 0.1}}}})
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert error.detail == "a setpoint carries `noise`"

    def test_noise_on_a_wired_readback_builds(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/models.yaml": [_wired("BPM1:X")],
                "simulation/behaviours.yaml": {"BPM1:X": {"noise": {"absolute": 1}}},
            }
        )
        assert _run(tmp_path, files).ok

    def test_nominal_on_a_wired_channel(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/models.yaml": [_wired("BPM1:X")],
                "simulation/behaviours.yaml": {"BPM1:X": {"start": 1.0}},
            }
        )
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert error.detail == "a `start` on a channel model optics wires"

    @pytest.mark.parametrize(
        "behaviour",
        [
            {"linear": {"Q1:RB": 1.0}},
            {"gate": {"inputs": {"Q1:RB": "OFF"}, "gated": 0.5}},
            {"pulse": {"driver": "Q1:RB", "enable": "Q1:RB"}},
            {"topoff": {"ceiling": 5.0, "lifetime_h": 1.0, "period_s": 1.0}},
            {"topoff_lifetime": {"of": "Q1:RB"}},
            {"counts": "Q1:RB"},
        ],
        ids=lambda behaviour: next(iter(behaviour)),
    )
    def test_a_key_that_gives_a_wired_channel_its_value_is_refused(
        self, tmp_path: Path, behaviour: dict[str, Any]
    ) -> None:
        (key,) = behaviour
        files = _tree(
            **{
                "simulation/models.yaml": [_wired("BPM1:X")],
                "simulation/behaviours.yaml": {"BPM1:X": {**behaviour, "clamp": [-1, 1]}},
            }
        )
        errors = [e for e in _run(tmp_path, files).errors if e.record_id == "BPM1:X"]
        # The one rule alone: what the key itself holds is not judged as well.
        (error,) = errors
        assert error.kind == "behaviour-invalid"
        assert error.detail == f"a `{key}` on a channel model optics wires"
        assert f"remove `{key}`; the model gives the channel its value" in error.format_message()

    def test_non_integral_nominal_on_an_int_channel(self, tmp_path: Path) -> None:
        files = _with_channels(
            {"id": "T", "value_type": "int"},
            **{"simulation/behaviours.yaml": {"T": {"start": 2.5}}},
        )
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert error.detail == "`start` of int channel T is 2.5, not integral"

    def test_non_integral_override_on_an_int_channel(self, tmp_path: Path) -> None:
        files = _with_channels(
            {"id": "T", "value_type": "int"},
            **{"simulation/scenarios/s.yaml": {"overrides": {"T": 0.5}}},
        )
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert (error.record_kind, error.record_id) == ("scenario", "s")
        assert error.detail == "`overrides.T` of int channel T is 0.5, not integral"

    def test_a_paired_readback_starts_at_its_setpoint(self, tmp_path: Path) -> None:
        agree = _tree(
            **{"simulation/behaviours.yaml": {"Q1:SP": {"start": 2.0}, "Q1:RB": {"start": 2}}}
        )
        assert _run(tmp_path / "agree", agree).ok
        differ = _tree(
            **{"simulation/behaviours.yaml": {"Q1:SP": {"start": 2.0}, "Q1:RB": {"start": 3.0}}}
        )
        error = _rule(tmp_path / "differ", differ, "behaviour-invalid")
        assert error.record_id == "Q1:RB"
        assert error.detail == "`start` 3.0 differs from its setpoint Q1:SP's 2.0"

    def test_a_paired_readback_against_an_unseeded_setpoint(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {"start": 1.0}}})
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert error.detail == "`start` 1.0 differs from its setpoint Q1:SP's 0.0"


class TestFollowsSeed:
    """A readback's seed ``follows`` names the setpoint the simulation copies a write from."""

    def test_follows_names_the_one_setpoint_that_pairs_with_it(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {"follows": "Q1:SP"}}})
        assert _run(tmp_path / "sp", files).ok, _lines(_run(tmp_path / "sp", files))
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {"follows": "none"}}})
        assert _run(tmp_path / "none", files).ok, _lines(_run(tmp_path / "none", files))

    def test_follows_a_channel_that_does_not_name_this_readback(self, tmp_path: Path) -> None:
        files = _with_channels(
            {"id": "T", "role": "setpoint"},
            **{"simulation/behaviours.yaml": {"Q1:RB": {"follows": "T"}}},
        )
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert (error.record_id, error.sources) == ("Q1:RB", ("simulation/behaviours.yaml",))
        assert error.detail == "`follows` names T, whose `pair` is not Q1:RB"

    def test_follows_on_a_channel_no_setpoint_names(self, tmp_path: Path) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"BPM1:X": {"follows": "none"}}})
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert error.record_id == "BPM1:X"
        assert error.detail == "`follows` on a channel no setpoint names as its `pair`"

    def test_follows_on_a_readback_several_setpoints_name(self, tmp_path: Path) -> None:
        files = _with_channels(
            {"id": "T", "role": "setpoint", "pair": "Q1:RB"},
            **{"simulation/behaviours.yaml": {"Q1:RB": {"follows": "Q1:SP"}}},
        )
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert error.detail == (
            "`follows` on a readback several setpoints name (Q1:SP, T); the simulation "
            "follows it from none of them"
        )

    def _typed(
        self, setpoint: dict[str, Any], readback: dict[str, Any], **seeds: Any
    ) -> dict[str, Any]:
        return _tree(
            **{
                "records/channels.yaml": [{**SP, **setpoint}, {**RB, **readback}, X],
                "simulation/behaviours.yaml": {"Q1:RB": {"follows": "Q1:SP"}, **seeds},
            }
        )

    @pytest.mark.parametrize(
        "setpoint",
        [
            {"value_type": "enum", "options": ["Idle", "On"]},
            {"value_type": "float"},
            {"value_type": "int"},
        ],
        ids=["labels", "float", "int"],
    )
    def test_follows_into_a_labelled_readback_by_index(
        self, tmp_path: Path, setpoint: dict[str, Any]
    ) -> None:
        files = self._typed(setpoint, {"value_type": "bool", "options": ["Off", "On"]})
        assert _run(tmp_path, files).ok, _lines(_run(tmp_path, files))

    @pytest.mark.parametrize(
        ("setpoint", "readback", "detail"),
        [
            (
                {"value_type": "enum", "options": ["A", "B", "C"]},
                {"value_type": "bool"},
                "`follows` names Q1:SP, which holds 3 labels to Q1:RB's 2; the state is "
                "copied by index",
            ),
            (
                {"value_type": "string"},
                {"value_type": "bool"},
                "`follows` names Q1:SP, which holds neither labels nor a number; the state "
                "is copied by index",
            ),
            (
                {"value_type": "enum", "options": ["Idle", "On"]},
                {"value_type": "float"},
                "`follows` names Q1:SP, which holds values of another type; the simulation "
                "copies the setpoint's value",
            ),
        ],
        ids=["label-count", "no-state", "unlabelled-readback"],
    )
    def test_follows_a_setpoint_it_cannot_copy(
        self, tmp_path: Path, setpoint: dict[str, Any], readback: dict[str, Any], detail: str
    ) -> None:
        error = _rule(tmp_path, self._typed(setpoint, readback), "behaviour-invalid")
        assert error.detail == detail

    def test_a_number_setpoint_starts_at_an_index_of_the_readback(self, tmp_path: Path) -> None:
        readback = {"value_type": "enum", "options": ["Off", "On", "Fault"]}
        ok = self._typed({"value_type": "float"}, readback, **{"Q1:SP": {"start": 2.0}})
        assert _run(tmp_path / "ok", ok).ok, _lines(_run(tmp_path / "ok", ok))
        for name, nominal in (("fraction", 0.5), ("past", 3.0)):
            files = self._typed({"value_type": "float"}, readback, **{"Q1:SP": {"start": nominal}})
            error = _rule(tmp_path / name, files, "behaviour-invalid")
            assert error.record_id == "Q1:RB"
            assert error.detail == (
                f"the start value {nominal} of Q1:SP is no index of Q1:RB's 3 labels"
            )

    def test_a_readback_nominal_agrees_with_its_setpoint_by_index(self, tmp_path: Path) -> None:
        setpoint = {"value_type": "enum", "options": ["Clear", "Set"]}
        readback = {"value_type": "bool", "options": ["Off", "On"]}
        agree = self._typed(setpoint, readback, **{"Q1:SP": {"start": "Set"}})
        agree["simulation/behaviours.yaml"]["Q1:RB"]["start"] = "On"
        assert _run(tmp_path / "agree", agree).ok, _lines(_run(tmp_path / "agree", agree))
        differ = self._typed(setpoint, readback, **{"Q1:SP": {"start": "Set"}})
        differ["simulation/behaviours.yaml"]["Q1:RB"]["start"] = "Off"
        assert _rule(tmp_path / "differ", differ, "behaviour-invalid").record_id == "Q1:RB"

    def test_two_layers_that_state_follows_differently_conflict(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "imported/a/channels.yaml": [{"id": "Q1:RB", "simulation": {"follows": "none"}}],
                "imported/b/channels.yaml": [{"id": "Q1:RB", "simulation": {"follows": "Q1:SP"}}],
            }
        )
        result = _run(tmp_path, files)
        assert result.failed == "combine", _lines(result)
        assert [(e.kind, e.record_id) for e in result.errors] == [("layer-conflict", "Q1:RB")]

    @pytest.mark.parametrize(
        "seed",
        [
            {"topoff": {"ceiling": 500.0, "lifetime_h": 7.0, "period_s": 30.0}},
            {"linear": {"BPM1:X": 2.0}},
        ],
        ids=["topoff", "linear"],
    )
    def test_a_followed_readback_with_a_value_of_its_own(
        self, tmp_path: Path, seed: dict[str, Any]
    ) -> None:
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": seed}})
        error = _rule(tmp_path / "followed", files, "behaviour-invalid")
        key = next(iter(seed))
        assert error.record_id == "Q1:RB"
        assert error.detail == (
            f"`{key}` on a readback the simulation follows from Q1:SP; a write to Q1:SP "
            f"would replace the value `{key}` gives it"
        )
        assert error.remedy == f"state `follows: none` on Q1:RB, or remove `{key}`"
        files = _tree(**{"simulation/behaviours.yaml": {"Q1:RB": {**seed, "follows": "none"}}})
        assert _run(tmp_path / "none", files).ok, _lines(_run(tmp_path / "none", files))

    def test_a_readback_followed_from_none_starts_at_its_own_seed(self, tmp_path: Path) -> None:
        files = _tree(
            **{
                "simulation/behaviours.yaml": {
                    "Q1:SP": {"start": 2.0},
                    "Q1:RB": {"start": 3.0, "follows": "none"},
                }
            }
        )
        assert _run(tmp_path, files).ok, _lines(_run(tmp_path, files))


# --- pulse and gate seeds ------------------------------------------------------------

EXAMPLE_TREE = Path(__file__).parents[2] / "src" / "osprey" / "templates" / "facilities" / "example"

TRACE = {"id": "SEK:TRACE", "value_type": "waveform", "shape": [500]}
DRIVE = {"id": "SEK:SP", "role": "setpoint"}
ON = {"id": "SEK:STATUS:ON", "value_type": "bool", "options": ["OFF", "ON"]}
PADDLE = {"id": "TV1:PADDLE:RB", "value_type": "bool", "options": ["OFF", "ON"]}
MODE = {"id": "GUN:MODE", "value_type": "enum", "options": ["OFF", "STANDBY", "BEAM"]}
SUM = {"id": "BPM1:SUM"}
COUNT = {"id": "PADDLES:IN", "value_type": "int"}
LAMP = {"id": "TV1:LAMP", "value_type": "bool", "options": ["OFF", "ON"]}
PULSE = {"pulse": {"driver": "SEK:SP", "enable": "SEK:STATUS:ON"}}


def _pulse_tree(*channels: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """The clean tree plus a pulsed septum and the channels a gate reads."""
    seeds = {"SEK:TRACE": PULSE, **extra.pop("seeds", {})}
    return _with_channels(
        TRACE,
        DRIVE,
        ON,
        PADDLE,
        MODE,
        SUM,
        COUNT,
        LAMP,
        *channels,
        **{"simulation/behaviours.yaml": seeds},
        **extra,
    )


def _gate(inputs: dict[str, str], gated: Any, **seed: Any) -> dict[str, Any]:
    return {**seed, "gate": {"inputs": inputs, "gated": gated}}


def _event(channel: str) -> dict[str, Any]:
    return {"channel": channel, "events": [{"shape": "step", "at_offset": -3600, "to": 1.0}]}


class TestPulseRules:
    def test_a_pulse_on_a_waveform_builds(self, tmp_path: Path) -> None:
        result = _run(tmp_path, _pulse_tree())
        assert result.ok, _lines(result)

    def test_a_pulse_on_a_float_channel(self, tmp_path: Path) -> None:
        error = _rule(tmp_path, _pulse_tree(seeds={"BPM1:SUM": PULSE}), "value-invalid")
        assert error.record_id == "BPM1:SUM"
        assert (
            error.detail
            == "a float channel carries `pulse`; `pulse` applies to waveform channels only"
        )
        assert error.sources == ("simulation/behaviours.yaml",)

    def test_a_wired_driver(self, tmp_path: Path) -> None:
        files = _pulse_tree(**{"simulation/models.yaml": [_wired("SEK:SP", element="Q1")]})
        error = _rule(tmp_path, _placed(files, "SEK:SP"), "value-invalid")
        assert error.record_id == "SEK:TRACE"
        assert error.detail == "`pulse.driver` SEK:SP is wired"

    @pytest.mark.parametrize(
        ("driver", "enable", "detail"),
        [
            (
                "SEK:STATUS:ON",
                "SEK:STATUS:ON",
                "`pulse.driver` SEK:STATUS:ON is bool, not float",
            ),
            ("PADDLES:IN", "SEK:STATUS:ON", "`pulse.driver` PADDLES:IN is int, not float"),
            ("SEK:SP", "SEK:SP", "`pulse.enable` SEK:SP is float, not bool"),
            ("SEK:SP", "GUN:MODE", "`pulse.enable` GUN:MODE is enum, not bool"),
        ],
        ids=["bool-driver", "int-driver", "float-enable", "enum-enable"],
    )
    def test_a_pulse_channel_of_the_wrong_type(
        self, tmp_path: Path, driver: str, enable: str, detail: str
    ) -> None:
        seeds = {"SEK:TRACE": {"pulse": {"driver": driver, "enable": enable}}}
        error = _rule(tmp_path, _pulse_tree(seeds=seeds), "value-invalid")
        assert error.detail == detail

    def test_a_wired_enable(self, tmp_path: Path) -> None:
        files = _pulse_tree(**{"simulation/models.yaml": [_wired("SEK:STATUS:ON", element="Q1")]})
        error = _rule(tmp_path, _placed(files, "SEK:STATUS:ON"), "value-invalid")
        assert error.detail == "`pulse.enable` SEK:STATUS:ON is wired"

    @pytest.mark.parametrize("slot", ["driver", "enable"])
    def test_a_missing_pulse_channel(self, tmp_path: Path, slot: str) -> None:
        pulse = {"driver": "SEK:SP", "enable": "SEK:STATUS:ON", slot: "GONE"}
        files = _pulse_tree(seeds={"SEK:TRACE": {"pulse": pulse}})
        error = _one(tmp_path, files, "references")
        _missing(error, "channel", "SEK:TRACE", f"`simulation.pulse.{slot}` names channel GONE")


class TestGateRules:
    def test_a_gate_beside_nominal_builds(self, tmp_path: Path) -> None:
        seeds = {
            "BPM1:SUM": _gate({"TV1:PADDLE:RB": "ON"}, 0.02, start=5.0),
            "TV1:LAMP": _gate({"TV1:PADDLE:RB": "ON"}, "ON"),
            "PADDLES:IN": _gate({"TV1:PADDLE:RB": "ON", "GUN:MODE": "OFF"}, 1, start=0),
        }
        result = _run(tmp_path, _pulse_tree(seeds=seeds))
        assert result.ok, _lines(result)

    def test_a_float_input(self, tmp_path: Path) -> None:
        seeds = {"BPM1:SUM": _gate({"SEK:SP": "ON"}, 0.02, start=5.0)}
        error = _rule(tmp_path, _pulse_tree(seeds=seeds), "value-invalid")
        assert error.record_id == "BPM1:SUM"
        assert error.detail == "`gate` input SEK:SP is float, not bool or enum"

    def test_a_wired_input(self, tmp_path: Path) -> None:
        seeds = {"BPM1:SUM": _gate({"TV1:PADDLE:RB": "ON"}, 0.02)}
        models = [_wired("TV1:PADDLE:RB", element="Q1")]
        files = _pulse_tree(seeds=seeds, **{"simulation/models.yaml": models})
        error = _rule(tmp_path, _placed(files, "TV1:PADDLE:RB"), "value-invalid")
        assert error.detail == "`gate` input TV1:PADDLE:RB is wired"

    def test_a_blocking_label_the_input_lacks(self, tmp_path: Path) -> None:
        seeds = {"BPM1:SUM": _gate({"GUN:MODE": "FIRING"}, 0.02)}
        error = _rule(tmp_path, _pulse_tree(seeds=seeds), "value-invalid")
        assert error.detail.startswith("`gate` input GUN:MODE blocking label `FIRING`:")

    @pytest.mark.parametrize(
        ("target", "gated", "detail"),
        [
            ("BPM1:SUM", "ON", "`gate.gated` of float channel BPM1:SUM is 'ON', not a factor > 0"),
            ("BPM1:SUM", 0, "`gate.gated` of float channel BPM1:SUM is 0, not a factor > 0"),
            ("BPM1:SUM", -0.5, "`gate.gated` of float channel BPM1:SUM is -0.5, not a factor > 0"),
            ("BPM1:SUM", True, "`gate.gated` of float channel BPM1:SUM is True, not a factor > 0"),
            ("TV1:LAMP", 0.5, "`gate.gated` of bool channel TV1:LAMP is 0.5, not a label"),
            (
                "GUN:MODE",
                "FIRING",
                "`gate.gated` of enum channel GUN:MODE is 'FIRING', not a label",
            ),
            ("PADDLES:IN", 1.5, "`gate.gated` of int channel PADDLES:IN is 1.5, not an integer"),
            (
                "PADDLES:IN",
                "ONE",
                "`gate.gated` of int channel PADDLES:IN is 'ONE', not an integer",
            ),
        ],
        ids=[
            "label-on-float",
            "zero-factor",
            "negative-factor",
            "bool-factor",
            "factor-on-bool",
            "unknown-enum-label",
            "fraction-on-int",
            "label-on-int",
        ],
    )
    def test_a_mistyped_gated(self, tmp_path: Path, target: str, gated: Any, detail: str) -> None:
        seeds = {target: _gate({"TV1:PADDLE:RB": "ON"}, gated)}
        error = _rule(tmp_path, _pulse_tree(seeds=seeds), "value-invalid")
        assert (error.record_id, error.detail) == (target, detail)

    def test_a_gate_on_a_waveform(self, tmp_path: Path) -> None:
        seeds = {"SEK:TRACE": {**PULSE, **_gate({"TV1:PADDLE:RB": "ON"}, 0.5)}}
        error = _rule(tmp_path, _pulse_tree(seeds=seeds), "value-invalid")
        assert error.detail == (
            "a waveform channel carries `gate`; `gate` applies to float, int, bool and enum "
            "channels"
        )

    def test_a_gate_cycle(self, tmp_path: Path) -> None:
        seeds = {
            "TV1:PADDLE:RB": _gate({"TV1:LAMP": "ON"}, "ON"),
            "TV1:LAMP": _gate({"TV1:PADDLE:RB": "ON"}, "ON"),
        }
        error = _rule(tmp_path, _pulse_tree(seeds=seeds), "value-invalid")
        assert (error.record_id, error.detail) == (
            "TV1:LAMP",
            "`gate` inputs form a cycle: TV1:LAMP -> TV1:PADDLE:RB -> TV1:LAMP",
        )

    def test_a_gate_chain_builds(self, tmp_path: Path) -> None:
        seeds = {
            "TV1:LAMP": _gate({"TV1:PADDLE:RB": "ON"}, "ON"),
            "BPM1:SUM": _gate({"TV1:LAMP": "ON"}, 0.02),
        }
        result = _run(tmp_path, _pulse_tree(seeds=seeds))
        assert result.ok, _lines(result)

    def test_a_missing_gate_input(self, tmp_path: Path) -> None:
        seeds = {"BPM1:SUM": _gate({"GONE": "ON"}, 0.02)}
        error = _one(tmp_path, _pulse_tree(seeds=seeds), "references")
        _missing(error, "channel", "BPM1:SUM", "`simulation.gate.inputs` names channel GONE")


# --- stream and counter seeds --------------------------------------------------------

FRAME = {"id": "CAM1:image1:ArrayData", "value_type": "waveform", "shape": [300, 300]}
ACQUIRE = {"id": "CAM1:cam1:Acquire", "role": "setpoint", "value_type": "bool"}
COUNTER = {"id": "CAM1:image1:ArrayCounter_RBV", "value_type": "int"}
STREAM = {"stream": {"rate_hz": 1, "enable": "CAM1:cam1:Acquire"}}


def _stream_tree(*channels: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """The clean tree plus a camera frame posted at a rate, its switch and its counter."""
    seeds = {
        FRAME["id"]: STREAM,
        COUNTER["id"]: {"counts": FRAME["id"]},
        **extra.pop("seeds", {}),
    }
    return _with_channels(
        FRAME, ACQUIRE, COUNTER, SUM, *channels, **{"simulation/behaviours.yaml": seeds}, **extra
    )


class TestStreamRules:
    def test_a_stream_with_a_counter_builds(self, tmp_path: Path) -> None:
        result = _run(tmp_path, _stream_tree())
        assert result.ok, _lines(result)

    def test_a_stream_without_enable_builds(self, tmp_path: Path) -> None:
        result = _run(tmp_path, _stream_tree(seeds={FRAME["id"]: {"stream": {"rate_hz": 0.5}}}))
        assert result.ok, _lines(result)

    def test_a_stream_reaches_the_facility_file(self, tmp_path: Path) -> None:
        result = _run(tmp_path, _stream_tree())
        document = result.validated.document
        assert document is not None
        seeds = {
            channel["id"]: channel["simulation"]
            for channel in document["channels"]
            if "simulation" in channel
        }
        assert seeds[FRAME["id"]]["stream"] == STREAM["stream"]
        assert seeds[COUNTER["id"]]["counts"] == FRAME["id"]

    def test_a_stream_on_a_float_channel(self, tmp_path: Path) -> None:
        seeds = {"BPM1:SUM": {"stream": {"rate_hz": 1}}}
        error = _rule(tmp_path, _stream_tree(seeds=seeds), "value-invalid")
        assert error.record_id == "BPM1:SUM"
        assert (
            error.detail
            == "a float channel carries `stream`; `stream` applies to waveform channels only"
        )
        assert error.sources == ("simulation/behaviours.yaml",)

    def test_a_stream_on_a_wired_channel(self, tmp_path: Path) -> None:
        files = _stream_tree(**{"simulation/models.yaml": [_wired(FRAME["id"])]})
        result = _run(tmp_path, files)
        details = [e.detail for e in result.errors if e.record_id == FRAME["id"]]
        assert "a `stream` on a channel model optics wires" in details, _lines(result)

    def test_a_stream_beside_a_pulse(self, tmp_path: Path) -> None:
        seeds = {"SEK:TRACE": {**PULSE, "stream": {"rate_hz": 1}}}
        error = _rule(tmp_path, _pulse_tree(seeds=seeds), "behaviour-invalid")
        assert (error.record_id, error.detail) == ("SEK:TRACE", "`stream` beside `pulse`")

    @pytest.mark.parametrize("rate", [0, -1, float("inf"), float("nan"), True])
    def test_a_rate_that_is_no_number_above_zero(self, tmp_path: Path, rate: Any) -> None:
        seeds = {FRAME["id"]: {"stream": {"rate_hz": rate}}}
        error = _rule(tmp_path, _stream_tree(seeds=seeds), "value-invalid")
        assert error.record_id == FRAME["id"]
        assert error.detail == f"`stream.rate_hz` is {rate}, not a number above 0"

    @pytest.mark.parametrize("stream", [{}, {"enable": "CAM1:cam1:Acquire"}, {"rate_hz": "fast"}])
    def test_a_stream_without_a_rate_fails_the_schema(
        self, tmp_path: Path, stream: dict[str, Any]
    ) -> None:
        error = _one(tmp_path, _stream_tree(seeds={FRAME["id"]: {"stream": stream}}), "schema")
        assert error.record_id == "channels.4.simulation.stream.rate_hz"

    def test_the_limits_are_the_documented_ones(self) -> None:
        assert (STREAM_LARGE_ELEMENTS, STREAM_LARGE_MAX_RATE_HZ) == (100_000, 2.0)

    @pytest.mark.parametrize(
        ("shape", "rate", "builds"),
        [
            ([1000, 100], 50, True),
            ([1000, 100], 2.5, True),
            ([1001, 100], 2, True),
            ([1001, 100], 2.5, False),
            ([1038, 1390], 1, True),
            ([1038, 1390], 10, False),
        ],
        ids=["at-size-fast", "at-size", "large-at-limit", "large-over", "frame", "frame-over"],
    )
    def test_a_large_waveform_is_held_to_the_rate_limit(
        self, tmp_path: Path, shape: list[int], rate: float, builds: bool
    ) -> None:
        frame = {**FRAME, "shape": shape}
        files = _with_channels(
            frame, **{"simulation/behaviours.yaml": {frame["id"]: {"stream": {"rate_hz": rate}}}}
        )
        if builds:
            result = _run(tmp_path, files)
            assert result.ok, _lines(result)
            return
        error = _rule(tmp_path, files, "value-invalid")
        elements = shape[0] * shape[1]
        assert error.detail == (
            f"`stream.rate_hz` is {rate} on a waveform of {elements} elements; a waveform of "
            "more than 100000 elements is posted at most 2 times a second"
        )
        assert error.remedy == "state `stream.rate_hz` at or below 2"

    @pytest.mark.parametrize(
        ("enable", "detail"),
        [
            ("BPM1:SUM", "`stream.enable` BPM1:SUM is float, not bool"),
            (COUNTER["id"], f"`stream.enable` {COUNTER['id']} is int, not bool"),
        ],
        ids=["float", "int"],
    )
    def test_an_enable_of_the_wrong_type(self, tmp_path: Path, enable: str, detail: str) -> None:
        seeds = {FRAME["id"]: {"stream": {"rate_hz": 1, "enable": enable}}}
        error = _rule(tmp_path, _stream_tree(seeds=seeds), "value-invalid")
        assert (error.record_id, error.detail) == (FRAME["id"], detail)

    def test_a_wired_enable(self, tmp_path: Path) -> None:
        models = [_wired(ACQUIRE["id"], side="inputs", element="Q1")]
        files = _stream_tree(**{"simulation/models.yaml": models})
        error = _rule(tmp_path, _placed(files, ACQUIRE["id"]), "value-invalid")
        assert error.detail == f"`stream.enable` {ACQUIRE['id']} is wired"

    def test_a_missing_enable(self, tmp_path: Path) -> None:
        seeds = {FRAME["id"]: {"stream": {"rate_hz": 1, "enable": "GONE"}}}
        error = _one(tmp_path, _stream_tree(seeds=seeds), "references")
        _missing(error, "channel", FRAME["id"], "`simulation.stream.enable` names channel GONE")

    def test_an_archiver_event_on_the_enable_builds(self, tmp_path: Path) -> None:
        files = _stream_tree(
            **{"simulation/scenarios/s.yaml": {"archiver": [_event(ACQUIRE["id"])]}}
        )
        result = _run(tmp_path, files)
        assert result.ok, _lines(result)


class TestCounterRules:
    def test_a_counter_on_a_float_channel(self, tmp_path: Path) -> None:
        seeds = {"BPM1:SUM": {"counts": FRAME["id"]}}
        error = _rule(tmp_path, _stream_tree(seeds=seeds), "value-invalid")
        assert (error.record_id, error.detail) == (
            "BPM1:SUM",
            "a float channel carries `counts`; `counts` applies to int channels only",
        )

    def test_a_counter_of_a_channel_without_a_stream(self, tmp_path: Path) -> None:
        seeds = {COUNTER["id"]: {"counts": "BPM1:SUM"}}
        error = _rule(tmp_path, _stream_tree(seeds=seeds), "behaviour-invalid")
        assert (error.record_id, error.detail) == (
            COUNTER["id"],
            "`counts` names BPM1:SUM, whose behaviour states no `stream`",
        )

    def test_a_counter_of_a_missing_channel(self, tmp_path: Path) -> None:
        seeds = {COUNTER["id"]: {"counts": "GONE"}}
        error = _one(tmp_path, _stream_tree(seeds=seeds), "references")
        _missing(error, "channel", COUNTER["id"], "`simulation.counts` names channel GONE")

    def test_a_counter_beside_a_nominal(self, tmp_path: Path) -> None:
        seeds = {COUNTER["id"]: {"counts": FRAME["id"], "start": 3}}
        error = _rule(tmp_path, _stream_tree(seeds=seeds), "behaviour-invalid")
        assert (error.record_id, error.detail) == (COUNTER["id"], "`counts` beside `start`")

    def test_a_counter_on_a_setpoint(self, tmp_path: Path) -> None:
        setpoint = {**COUNTER, "id": "CAM1:image1:Count:SP", "role": "setpoint"}
        files = _stream_tree(setpoint, seeds={setpoint["id"]: {"counts": FRAME["id"]}})
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert (error.record_id, error.detail) == (setpoint["id"], "a setpoint carries `counts`")

    def test_a_counter_on_a_wired_channel(self, tmp_path: Path) -> None:
        files = _stream_tree(**{"simulation/models.yaml": [_wired(COUNTER["id"])]})
        result = _run(tmp_path, files)
        details = [e.detail for e in result.errors if e.record_id == COUNTER["id"]]
        assert "a `counts` on a channel model optics wires" in details, _lines(result)

    def test_an_archiver_event_on_the_counted_channel_builds(self, tmp_path: Path) -> None:
        files = _stream_tree(**{"simulation/scenarios/s.yaml": {"archiver": [_event("BPM1:SUM")]}})
        result = _run(tmp_path, files)
        assert result.ok, _lines(result)


class TestRefusedArchiverEvents:
    GATED = {"BPM1:SUM": _gate({"TV1:PADDLE:RB": "ON"}, 0.02, start=5.0)}

    @pytest.mark.parametrize(
        ("channel", "reason"),
        [
            ("SEK:STATUS:ON", "the `pulse.enable` of SEK:TRACE"),
            ("SEK:SP", "the `pulse.driver` of SEK:TRACE"),
            ("TV1:PADDLE:RB", "a `gate` input of BPM1:SUM"),
        ],
        ids=["pulse-enable", "pulse-driver", "gate-input"],
    )
    def test_an_event_on_a_refused_address(self, tmp_path: Path, channel: str, reason: str) -> None:
        files = _pulse_tree(
            seeds=self.GATED, **{"simulation/scenarios/s.yaml": {"archiver": [_event(channel)]}}
        )
        error = _rule(tmp_path, files, "behaviour-invalid")
        assert (error.record_kind, error.record_id) == ("scenario", "s")
        assert error.sources == ("simulation/scenarios/s.yaml",)
        assert error.detail == f"`archiver` steps {channel}, {reason}"
        line = error.format_message()
        assert "\n" not in line
        assert line.startswith("facility: behaviour-invalid: scenario s — ")

    def test_one_error_per_refused_entry(self, tmp_path: Path) -> None:
        archiver = [_event("SEK:SP"), _event("BPM1:X"), _event("TV1:PADDLE:RB")]
        files = _pulse_tree(
            seeds=self.GATED, **{"simulation/scenarios/s.yaml": {"archiver": archiver}}
        )
        result = _run(tmp_path, files)
        assert result.failed == "records"
        assert [e.kind for e in result.errors] == ["behaviour-invalid", "behaviour-invalid"]

    def test_an_event_on_a_linear_input_builds(self, tmp_path: Path) -> None:
        seeds = {**self.GATED, "Q1:RB": {"linear": {"BPM1:X": 1.0}, "follows": "none"}}
        files = _pulse_tree(
            seeds=seeds, **{"simulation/scenarios/s.yaml": {"archiver": [_event("BPM1:X")]}}
        )
        result = _run(tmp_path, files)
        assert result.ok, _lines(result)

    def test_an_event_on_the_gated_channel_builds(self, tmp_path: Path) -> None:
        files = _pulse_tree(
            seeds=self.GATED, **{"simulation/scenarios/s.yaml": {"archiver": [_event("BPM1:SUM")]}}
        )
        result = _run(tmp_path, files)
        assert result.ok, _lines(result)

    def test_the_example_tree_builds(self) -> None:
        scenario = yaml.safe_load(
            (EXAMPLE_TREE / "simulation" / "scenarios" / "rf-thermal.yaml").read_text(
                encoding="utf-8"
            )
        )
        stepped = {entry["channel"] for entry in scenario["archiver"]}
        assert "SR:RF:CAVITY:01:POWER:REV" in stepped
        result = run_stages(EXAMPLE_TREE, project_name="example", extra_checks=FRAMEWORK_CHECKS)
        assert result.ok, _lines(result)


# --- ordered slots ------------------------------------------------------------------


class TestOrderedSlots:
    def test_ordered_slots_are_every_multivalued_slot_but_the_sets(self) -> None:
        core = yaml.safe_load(CORE_YAML.read_text(encoding="utf-8"))
        multivalued = {
            (name, slot)
            for name, cls in core["classes"].items()
            for slot, spec in (cls.get("attributes") or {}).items()
            if (spec or {}).get("multivalued")
        }
        assert SET_VALUED_SLOTS <= multivalued
        assert ordered_slots() == multivalued - SET_VALUED_SLOTS

    @pytest.mark.parametrize(
        "slot",
        [
            ("Wiring", "slices"),
            ("Channel", "options"),
            ("Channel", "shape"),
            ("Behaviour", "clamp"),
        ],
    )
    def test_the_named_lists_are_ordered(self, slot: tuple[str, str]) -> None:
        assert slot in ordered_slots()

    @pytest.mark.parametrize(
        "slot",
        [("Place", "names"), ("Device", "names"), ("Channel", "names"), ("Group", "names")],
    )
    def test_names_are_a_set(self, slot: tuple[str, str]) -> None:
        assert slot in SET_VALUED_SLOTS
