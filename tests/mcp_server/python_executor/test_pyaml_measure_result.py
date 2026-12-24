"""What the ``pyaml_measure`` script printed, read back and labelled.

The parser reads the script's one result line from stdout: every result lists
the setpoints the call moved with their values before the call. The labels name
every row, column and moved setpoint by the address and device id it stands
for, through the pyAML view's one name mapping, on a render of a small
two-model facility.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from osprey.facility.views.outputs import render_facility_outputs
from osprey.mcp_server.python_executor.tools._pyaml_measure_result import (
    RESULT_TAG,
    MeasureResultError,
    label_result,
    measure_labels,
    parse_measure_result,
)
from osprey_facility.errors import FacilityFileError
from tests._facility_file import write_facility_document, write_facility_v4
from tests.facility._pyaml_trees import built_document, measured_tree, with_correctors, with_rf

SHA = "a" * 64


def _line(**fields: Any) -> str:
    return f"{RESULT_TAG} {json.dumps(fields)}\n"


def _orm(**changes: Any) -> dict[str, Any]:
    return {
        "kind": "orm",
        "model": "SR",
        "sha256": SHA,
        "completed": True,
        "deltas": {"SR_COR1_h": 1e-5, "SR_COR1_v": 1e-5},
        "shape": [2, 2],
        "observables": [["SR_BPM1", "x"], ["SR_BPM1", "y"]],
        "variables": ["SR_COR1_h", "SR_COR1_v"],
        "data_file": "/exec/pyaml_measure_orm.json",
        "moved": [["SCOR:H:SP", 0.25]],
        "restored": ["SCOR:H:SP"],
        "missing": {},
    } | changes


# --- parsing ----------------------------------------------------------------------


def test_a_completed_orm_reads_its_shape_names_and_steps():
    result = parse_measure_result("noise\n" + _line(**_orm()), "orm", matrix=True)

    assert result == _orm()


def test_a_kinds_result_shape_is_its_blocks_matrix_flag_not_its_name():
    line = _orm(kind="registry_kind", data_file="/exec/pyaml_measure_registry_kind.json")

    assert parse_measure_result(_line(**line), "registry_kind", matrix=True) == line
    with pytest.raises(MeasureResultError, match="chromaticity"):
        parse_measure_result(_line(**_orm()), "orm", matrix=False, scalar="chromaticity")


def test_the_stepping_and_what_sized_each_step_are_carried():
    group = _orm(
        kind="trm",
        modulation="unipolar",
        by="group",
        deltas={"SR_QF": 2.5e-4},
        delta_basis="tune excursion",
        delta_limited_by=None,
        variables=["SR_QF"],
        shape=[2, 1],
        observables=[["BETATRON_TUNE", "x"], ["BETATRON_TUNE", "y"]],
    )
    crm = _orm(kind="crm", e_delta_used=1e-3, rf_span_hz=40.0, rf_limited_by="SR:RF:SP")

    assert parse_measure_result(_line(**group), "trm", matrix=True) == group
    parsed = parse_measure_result(_line(**crm), "crm", matrix=True)
    assert (parsed["e_delta_used"], parsed["rf_span_hz"], parsed["rf_limited_by"]) == (
        1e-3,
        40.0,
        "SR:RF:SP",
    )


def test_a_limit_that_is_not_an_address_is_refused():
    with pytest.raises(MeasureResultError, match="delta_limited_by"):
        parse_measure_result(_line(**_orm(delta_limited_by=3)), "orm", matrix=True)


def test_a_completed_chromaticity_monitor_reads_the_chromaticity():
    line = _line(
        kind="chromaticity_monitor",
        model="SR",
        sha256=SHA,
        completed=True,
        chromaticity=[1.5, -2.5],
        data_file="/exec/c.json",
        moved=[],
        restored=[],
        missing={},
    )

    result = parse_measure_result(line, "chromaticity_monitor", matrix=False, scalar="chromaticity")

    assert result["chromaticity"] == [1.5, -2.5]
    assert result["missing"] == {}
    assert "deltas" not in result


def test_a_completed_scalar_kind_reads_the_field_its_plan_names():
    line = _line(
        kind="registry_kind",
        model="SR",
        sha256=SHA,
        completed=True,
        coupling=[0.25, -0.5],
        data_file="/exec/c.json",
        moved=[],
        restored=[],
        missing={},
    )

    result = parse_measure_result(line, "registry_kind", matrix=False, scalar="coupling")

    assert result["coupling"] == [0.25, -0.5]
    assert "chromaticity" not in result
    with pytest.raises(MeasureResultError, match="'tilt'"):
        parse_measure_result(line, "registry_kind", matrix=False, scalar="tilt")


def _stopped_orm() -> dict[str, Any]:
    stopped = _orm(completed=False, missing={"SR_COR1_v": None})
    for key in ("shape", "observables", "variables", "data_file"):
        del stopped[key]
    return stopped


def test_every_result_carries_what_it_moved():
    completed = parse_measure_result(_line(**_orm()), "orm", matrix=True)
    stopped = parse_measure_result(_line(**_stopped_orm()), "orm", matrix=True)

    assert completed["moved"] == [["SCOR:H:SP", 0.25]]
    assert completed["missing"] == {}
    assert stopped["moved"] == [["SCOR:H:SP", 0.25]]
    assert stopped["missing"] == {"SR_COR1_v": None}


@pytest.mark.parametrize("completed", [True, False], ids=["completed", "stopped"])
@pytest.mark.parametrize(
    ("field", "match"),
    [
        pytest.param("moved", "has no 'moved' field", id="moved"),
        pytest.param("restored", "has no 'restored' field", id="restored"),
        pytest.param("missing", "has no 'missing' field", id="missing"),
    ],
)
def test_a_line_without_a_required_field_is_an_error(completed: bool, field: str, match: str):
    line = _orm() if completed else _stopped_orm()
    del line[field]

    with pytest.raises(MeasureResultError, match=match):
        parse_measure_result(_line(**line), "orm", matrix=True)


@pytest.mark.parametrize(
    "moved", [[["SCOR:H:SP"]], [[1, 0.25]], "SCOR:H:SP", [["SCOR:H:SP", True]]]
)
def test_a_moved_that_is_not_address_value_pairs_is_an_error(moved: Any):
    with pytest.raises(MeasureResultError, match="moved"):
        parse_measure_result(_line(**_orm(moved=moved)), "orm", matrix=True)


def test_a_result_names_the_moved_setpoints_that_were_written_back():
    moved = [["SCOR:H:SP", 0.25], ["SCOR:V:SP", 0.5]]
    why = {"SCOR:H:SP": "the run stopped before it was written back"}
    line = _stopped_orm() | {"moved": moved, "restored": ["SCOR:V:SP"], "not_restored": why}

    result = parse_measure_result(_line(**line), "orm", matrix=True)

    assert result["moved"] == moved
    assert result["restored"] == ["SCOR:V:SP"]
    assert result["not_restored"] == why


def test_a_result_with_every_moved_setpoint_back_has_no_not_restored():
    assert "not_restored" not in parse_measure_result(_line(**_orm()), "orm", matrix=True)


@pytest.mark.parametrize(
    "not_restored",
    [
        pytest.param(None, id="left-out"),
        pytest.param({}, id="empty"),
        pytest.param({"SCOR:H:SP": ""}, id="no-reason"),
        pytest.param({"SCOR:H:SP": "why", "SCOR:V:SP": "why"}, id="names-one-that-is-back"),
        pytest.param({"SCOR:H:SP": "why", "RF:SP": "why"}, id="names-one-never-moved"),
    ],
)
def test_restored_and_not_restored_must_cover_what_moved(not_restored: Any):
    moved = [["SCOR:H:SP", 0.25], ["SCOR:V:SP", 0.5]]
    line = _stopped_orm() | {"moved": moved, "restored": ["SCOR:V:SP"]}
    if not_restored is not None:
        line["not_restored"] = not_restored

    with pytest.raises(MeasureResultError, match="not_restored"):
        parse_measure_result(_line(**line), "orm", matrix=True)


@pytest.mark.parametrize(
    "restored", ["SCOR:H:SP", [1], [["SCOR:H:SP", 0.25]], ["SCOR:V:SP"]], ids=repr
)
def test_a_restored_that_is_not_a_list_of_moved_addresses_is_an_error(restored: Any):
    with pytest.raises(MeasureResultError, match="restored"):
        parse_measure_result(_line(**_orm(restored=restored)), "orm", matrix=True)


def test_a_stopped_line_names_what_stopped_it_in_missing():
    line = _stopped_orm() | {"missing": {"SR_COR1_v": "KeyboardInterrupt"}}

    result = parse_measure_result(_line(**line), "orm", matrix=True)

    assert result["missing"] == {"SR_COR1_v": "KeyboardInterrupt"}
    assert "error" not in result


@pytest.mark.parametrize(
    "missing", [["SR_COR1_v"], "orm", {"SR_COR1_v": 3}, {}], ids=["list", "name", "number", "empty"]
)
def test_a_stopped_line_whose_missing_is_not_a_text_map_is_an_error(missing: Any):
    line = _stopped_orm() | {"missing": missing}

    with pytest.raises(MeasureResultError, match="'missing'"):
        parse_measure_result(_line(**line), "orm", matrix=True)


def test_a_completed_line_that_names_something_missing_is_an_error():
    line = _orm(missing={"SR_COR1_v": None})

    with pytest.raises(MeasureResultError, match="'missing'"):
        parse_measure_result(_line(**line), "orm", matrix=True)


def test_a_non_finite_before_value_is_spelled():
    moved = [["SCOR:H:SP", "nan"], ["SCOR:V:SP", "-inf"], ["RF:SP", 5.0e8]]

    back = [address for address, _before in moved]
    result = parse_measure_result(_line(**_orm(moved=moved, restored=back)), "orm", matrix=True)

    assert result["moved"] == moved


def test_a_stopped_run_with_no_partial_column_names_the_kind():
    stopped = {
        "kind": "chromaticity_monitor",
        "model": "SR",
        "sha256": SHA,
        "completed": False,
        "missing": {"chromaticity_monitor": "the tune readback went away"},
    }

    result = parse_measure_result(
        _line(**stopped, moved=[], restored=[]),
        "chromaticity_monitor",
        matrix=False,
        scalar="chromaticity",
    )

    assert result["missing"] == {"chromaticity_monitor": "the tune readback went away"}


def test_a_refusal_is_returned_as_the_refusal():
    result = parse_measure_result(_line(kind="orm", refused="view changed"), "orm", matrix=True)

    assert result == {"kind": "orm", "refused": "view changed"}


def test_the_last_result_line_wins():
    first = _line(**_orm(sha256="b" * 64))
    result = parse_measure_result(first + _line(**_orm()), "orm", matrix=True)

    assert result["sha256"] == SHA


@pytest.mark.parametrize(
    ("stdout", "match"),
    [
        ("", "printed no OSPREY_PYAML_MEASURE line"),
        (f"{RESULT_TAG} not json\n", "not valid JSON"),
        (f"{RESULT_TAG} [1]\n", "not a JSON object"),
        (_line(**_orm(kind="trm")), "is for kind 'trm'"),
        (_line(**_orm(shape=[3, 2])), "does not match"),
        (_line(**_orm(observables=[["SR_BPM1", "s"]], shape=[1, 2])), "observables"),
        (_line(**_orm(deltas={"SR_COR1_h": float("nan")})), "not a finite number"),
        (_line(**_orm(completed="yes")), "'completed' is not a boolean"),
    ],
)
def test_a_malformed_result_is_an_error(stdout: str, match: str):
    with pytest.raises(MeasureResultError, match=match):
        parse_measure_result(stdout, "orm", matrix=True)


@pytest.mark.parametrize(
    ("plane", "read"), [("H", "x"), ("h", "x"), ("x", "x"), ("V", "y"), ("Y", "y")]
)
def test_every_plane_spelling_reads_back_as_x_or_y(plane: str, read: str):
    line = _line(**_orm(observables=[["SR_BPM1", plane], ["SR_BPM1", "y"]]))

    result = parse_measure_result(line, "orm", matrix=True)

    assert result["observables"] == [["SR_BPM1", read], ["SR_BPM1", "y"]]


@pytest.mark.parametrize(
    ("observables", "match"),
    [
        pytest.param(
            [["SR_BPM1", ""], ["SR_BPM1", "y"]],
            r"observable 'SR_BPM1' has no plane",
            id="without-a-plane",
        ),
        pytest.param(
            [["SR_BPM1", "s"], ["SR_BPM1", "y"]],
            r"observable 'SR_BPM1' has plane 's'",
            id="with-an-unknown-plane",
        ),
        pytest.param([["", "x"], ["SR_BPM1", "y"]], "has no name", id="without-a-name"),
    ],
)
def test_an_observable_without_a_usable_name_or_plane_is_refused(observables, match):
    line = _line(**_orm(observables=observables))

    with pytest.raises(MeasureResultError, match=match):
        parse_measure_result(line, "orm", matrix=True)


def test_bytes_are_read_as_text():
    result = parse_measure_result(_line(**_orm()).encode(), "orm", matrix=True)

    assert result["model"] == "SR"


# --- labels -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def render(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("pyaml")
    root = tmp_path_factory.mktemp("pyaml-measure-result")
    tree = with_correctors(with_rf(measured_tree()))
    tree["simulation/measurement/SR.yaml"]["kinds"] = ["orm", "dispersion", "trm"]
    tree["simulation/measurement/SR.yaml"] |= {"corrector_delta": 1.0e-5, "frequency_delta": 100.0}
    document, facility = built_document(root / "tree", tree)
    out = root / "render"
    out.mkdir()
    render_facility_outputs(out, document, {}, facility)
    return out


def _labels(render: Path) -> Any:
    return measure_labels(render, "SR", render / "data/pyaml/SR/configuration.yaml")


def test_orm_rows_and_columns_are_labelled_by_device_and_address(render: Path):
    labelled = label_result(_orm(), _labels(render))

    assert labelled["rows"] == [
        {"name": "SR_BPM1", "plane": "x", "address": "BPM1:X", "device": "SR/BPM1"},
        {"name": "SR_BPM1", "plane": "y", "address": "BPM1:Y", "device": "SR/BPM1"},
    ]
    assert labelled["columns"] == [
        {"name": "SR_COR1_h", "address": "SCOR:H:SP", "device": "SR/COR1"},
        {"name": "SR_COR1_v", "address": "SCOR:V:SP", "device": "SR/COR1"},
    ]
    # One device steering both planes is two magnets: each step goes by its magnet's name.
    assert labelled["deltas"] == {"SR_COR1_h": 1e-5, "SR_COR1_v": 1e-5}
    assert "observables" not in labelled and "variables" not in labelled


def test_a_dispersion_column_is_the_rf_setpoint(render: Path):
    result = _orm(
        kind="dispersion",
        variables=["DEFAULT_RF_PLANT"],
        shape=[2, 1],
        deltas={"DEFAULT_RF_PLANT": 100.0},
    )

    labelled = label_result(result, _labels(render))

    assert labelled["columns"] == [
        {"name": "DEFAULT_RF_PLANT", "address": "RF:SP", "device": "SR/CAV"}
    ]
    assert labelled["deltas"] == {"RF:SP": 100.0}


def test_a_tune_response_by_group_names_the_group_and_the_tune_readbacks(render: Path):
    result = _orm(
        kind="trm",
        observables=[["BETATRON_TUNE", "x"], ["BETATRON_TUNE", "y"]],
        variables=["SR_Q"],
        shape=[2, 1],
        deltas={"SR_Q": 1e-3},
    )

    labelled = label_result(result, _labels(render))

    assert labelled["rows"] == [
        {"name": "BETATRON_TUNE", "plane": "x", "address": "SR:TUNE:X", "device": None},
        {"name": "BETATRON_TUNE", "plane": "y", "address": "SR:TUNE:Y", "device": None},
    ]
    assert labelled["columns"] == [{"name": "SR_Q", "groups": ["SR/Q"]}]
    assert labelled["deltas"] == {"SR_Q": 1e-3}


def test_a_tune_response_by_magnet_names_each_quadrupole_setpoint(render: Path):
    result = _orm(
        kind="trm",
        observables=[["BETATRON_TUNE", "x"], ["BETATRON_TUNE", "y"]],
        variables=["SR_QD", "SR_QF"],
        deltas={"SR_QD": 1e-3, "SR_QF": 1e-3},
    )

    labelled = label_result(result, _labels(render))

    assert labelled["columns"] == [
        {"name": "SR_QD", "address": "QD:SP", "device": "SR/QD"},
        {"name": "SR_QF", "address": "QF:SP", "device": "SR/QF"},
    ]


def test_a_stopped_run_s_missing_is_keyed_by_address(render: Path):
    stopped = {**_orm(completed=False), "missing": {"DEFAULT_RF_PLANT": "lost", "orm": None}}

    assert label_result(stopped, _labels(render))["missing"] == {"RF:SP": "lost", "orm": None}


def test_moved_is_labelled_by_address_and_device(render: Path):
    result = _orm(moved=[["SCOR:H:SP", 0.25], ["RF:SP", "nan"], ["NOT:A:CHANNEL", 1.0]])

    labelled = label_result(result, _labels(render))

    assert labelled["moved"] == [
        {"address": "SCOR:H:SP", "device": "SR/COR1", "before": 0.25},
        {"address": "RF:SP", "device": "SR/CAV", "before": "nan"},
        {"address": "NOT:A:CHANNEL", "device": None, "before": 1.0},
    ]


def test_restored_stays_a_list_of_addresses(render: Path):
    result = _orm(moved=[["SCOR:H:SP", 0.25], ["RF:SP", 5.0e8]], restored=["RF:SP"])

    assert label_result(result, _labels(render))["restored"] == ["RF:SP"]


def test_a_refusal_is_labelled_unchanged(render: Path):
    refusal = {"kind": "orm", "refused": "nope"}

    assert label_result(refusal, _labels(render)) == refusal


def _private(render: Path, tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """A copy of the render and its facility document without the header."""
    copy = tmp_path / "render"
    shutil.copytree(render, copy, symlinks=True)
    document: dict[str, Any] = json.loads((copy / "facility.json").read_text(encoding="utf-8"))
    document.pop("schema", None)
    return copy, document


@pytest.mark.foreign_header
def test_labels_refuse_a_v3_facility_file_naming_the_rebuild(render: Path, tmp_path: Path):
    copy, document = _private(render, tmp_path)
    path = write_facility_document(copy, document, schema="osprey.facility.facility/3")

    with pytest.raises(FacilityFileError) as raised:
        _labels(copy)

    assert str(raised.value) == (
        f"{path} is osprey.facility.facility/3; this reader reads "
        "osprey.facility.facility/6 -- rebuild with osprey build"
    )


def test_labels_read_a_v4_facility_file_as_before(render: Path, tmp_path: Path):
    copy, document = _private(render, tmp_path)
    write_facility_v4(copy, document)

    assert _labels(copy) == _labels(render)
