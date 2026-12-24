"""The ``pyaml_measure`` tool: what it hands the gate sequence and what it answers.

Each case renders a small facility with a measured ``SR`` and runs the tool
against that render with ``run_gated_execution`` replaced, so the script it
renders, the arguments it forwards and the way it reads the script's output
are what is checked. The server registers the tool only when the render's facts
record a pyAML view.
"""

from __future__ import annotations

import inspect
import json
import os
import pwd
import shutil
import socket
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from osprey.audit.call import call_scope
from osprey.facility.views.outputs import render_facility_outputs
from osprey.mcp_server.python_executor import executor, server
from osprey.mcp_server.python_executor.executor import ExecutionResult
from osprey.mcp_server.python_executor.tools import _pyaml_correction as records
from osprey.mcp_server.python_executor.tools import pyaml_measure as tool
from osprey.mcp_server.python_executor.tools import pyaml_measure_preview as preview_tool
from osprey.mcp_server.python_executor.tools._pyaml_measure_script import PREVIEW_TAG, RESULT_TAG
from tests._facility_file import write_facility_document, write_facility_v4
from tests.facility._pyaml_trees import built_document, measured_tree, with_correctors, with_rf


def _tree() -> dict[str, Any]:
    tree = with_correctors(with_rf(measured_tree()))
    tree["simulation/measurement/SR.yaml"]["kinds"] = ["orm", "dispersion", "trm"]
    tree["simulation/measurement/SR.yaml"] |= {
        "corrector_delta": 1.0e-5,
        "frequency_delta": 100.0,
        "sleep_between_step": 0.25,
        "n_avg_meas": 3,
    }
    return tree


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pyaml-measure-tool")
    document, facility = built_document(root / "tree", _tree())
    render = root / "render"
    render.mkdir()
    render_facility_outputs(render, document, {}, facility)
    (render / "config.yml").write_text("project_name: demo\n", encoding="utf-8")
    return render


def _result(stdout: str = "", stderr: str = "", **changes: Any) -> ExecutionResult:
    fields: dict[str, Any] = {
        "success": True,
        "stdout": stdout,
        "stderr": stderr,
        "figures": [],
        "execution_method_used": "subprocess",
        "execution_time_seconds": 0.5,
    } | changes
    return ExecutionResult(**fields)


@pytest.fixture
def gated(rendered: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The gate sequence, answering with ``gated.result``; the render the tool reads."""
    gate = AsyncMock()
    gate.result = _result()
    gate.side_effect = lambda **_kwargs: (gate.result, {"has_writes": True})
    monkeypatch.setattr(tool, "run_gated_execution", gate)
    monkeypatch.setattr(tool, "enforce_posture_clamp", lambda mode, *, tool: None)
    monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: rendered)
    monkeypatch.setattr(
        "osprey_connectors.workspace.load_osprey_config",
        lambda: {"python_executor": {"execution_timeout_seconds": 60}},
    )
    return gate


def _line(**fields: Any) -> str:
    return f"{RESULT_TAG} {json.dumps(fields)}\n"


def _call(**arguments: Any) -> dict[str, Any]:
    import asyncio

    arguments.setdefault("model", "SR")
    answer: dict[str, Any] = json.loads(asyncio.run(tool.pyaml_measure(**arguments)))
    return answer


def _error(**arguments: Any) -> dict[str, Any]:
    with pytest.raises(ToolError) as raised:
        _call(**arguments)
    envelope: dict[str, Any] = json.loads(str(raised.value))
    return envelope


# --- the signature ---------------------------------------------------------------


def test_the_tool_takes_the_request_and_the_two_approved_fields():
    assert list(inspect.signature(tool.pyaml_measure).parameters) == [
        "kind",
        "model",
        "correctors",
        "modulation",
        "by",
        "record",
        "approved_target",
        "approved_view_sha256",
    ]


def test_each_approved_field_says_the_hook_sets_it():
    doc = inspect.getdoc(tool.pyaml_measure) or ""
    for name in ("approved_target", "approved_view_sha256"):
        assert f"{name}: Set by the approval hook; a value you pass is" in doc


# --- what reaches the gate sequence ----------------------------------------------


def test_a_request_runs_its_script_readwrite_with_the_approved_fields(gated, rendered):
    gated.result = _result(_line(kind="orm", refused="probe"))

    _error(
        kind="orm",
        correctors=["SR/COR1"],
        approved_target="live",
        approved_view_sha256="cd" * 32,
    )

    kwargs = gated.await_args.kwargs
    assert (kwargs["tool"], kwargs["execution_mode"]) == ("pyaml_measure", "readwrite")
    assert kwargs["approved_target"] == "live"
    assert kwargs["approved_view_sha256"] == "cd" * 32
    script = kwargs["code"]
    assert 'KIND = "orm"\n' in script
    # One device steering both planes is stepped in both.
    assert 'CORRECTORS = ["SR_COR1_h", "SR_COR1_v"]\n' in script
    assert f'APPROVED_VIEW = "{"cd" * 32}"\n' in script
    assert f'RENDER_ROOT = "{rendered}"\n' in script
    assert "SETTLE = 0.25\n" in script and "N_AVG_MEAS = 3\n" in script


def _one_plane_tree() -> dict[str, Any]:
    """SR/COR1 steers both planes and is a horizontal corrector only; SR/COR2 is the vertical one."""
    from osprey.apps.sdk.testing import Deck, calibrated_setting, measured_sr_deck

    tree = _tree()
    (deck,) = [name for name, held in tree.items() if isinstance(held, Deck) and "sr" in name]
    tree[deck] = Deck(
        lambda at: [*measured_sr_deck().elements(at), at.Corrector("VCOR", 0.0, [0.0, 0.0])]
    )
    tree["records/devices.yaml"].append({"id": "SR/COR2", "class": "VCorrector"})
    tree["records/channels.yaml"].append(
        {"id": "VCOR:V:SP", "role": "setpoint", "unit": "A", "on": {"device": "SR/COR2"}}
    )
    (vertical,) = [g for g in tree["records/groups.yaml"] if g["id"] == "SR/VCM"]
    vertical["members"] = ["SR/COR2"]
    (sr,) = [model for model in tree["simulation/models.yaml"] if model["name"] == "SR"]
    sr["wiring"].append(calibrated_setting("VCOR:V:SP", "KickAngle", 1, element="VCOR"))
    return tree


def test_a_device_of_one_corrector_group_is_stepped_in_that_plane_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script steps the magnets the approval prompt lists the setpoints of."""
    from osprey.facility.views.facts import hook_measurement, read_facts

    document, facility = built_document(tmp_path / "tree", _one_plane_tree())
    render = tmp_path / "render"
    render.mkdir()
    render_facility_outputs(render, document, {}, facility)
    (render / "config.yml").write_text("project_name: demo\n", encoding="utf-8")
    gate = AsyncMock()
    gate.side_effect = lambda **_kwargs: (_result(_line(kind="orm", refused="probe")), {})
    monkeypatch.setattr(tool, "run_gated_execution", gate)
    monkeypatch.setattr(tool, "enforce_posture_clamp", lambda mode, *, tool: None)
    monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: render)
    monkeypatch.setattr(
        "osprey_connectors.workspace.load_osprey_config",
        lambda: {"python_executor": {"execution_timeout_seconds": 60}},
    )

    _error(kind="orm", correctors=["SR/COR1"])

    assert 'CORRECTORS = ["SR_COR1_h"]\n' in gate.await_args.kwargs["code"]
    listed = hook_measurement(read_facts(render, ""), render)["SR"]["devices"]
    assert listed["hcor"]["SR/COR1"] == ["SCOR:H:SP"]
    assert "SR/COR1" not in listed["vcor"]


def test_an_argument_the_render_refuses_never_reaches_the_gate(gated):
    envelope = _error(kind="trm", modulation="bipolar", by="group")

    assert envelope["error_type"] == "validation_error"
    assert gated.await_count == 0


@pytest.mark.usefixtures("gated")
def test_the_posture_clamp_comes_first(monkeypatch):
    def clamp(mode: str, *, tool: str) -> None:  # noqa: ARG001 - the clamp's signature
        raise ToolError(json.dumps({"error": True, "error_type": "safety_error"}))

    monkeypatch.setattr(tool, "enforce_posture_clamp", clamp)
    monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: 1 / 0)

    with pytest.raises(ToolError, match="safety_error"):
        _call(kind="orm")


@pytest.mark.usefixtures("gated")
def test_a_switched_off_machine_is_refused_by_the_real_clamp(tmp_path, monkeypatch):
    """The tool reaches the executor's entry gate: an off switch refuses the measurement.

    The real clamp, not a stand-in: the deployment allows writes by its tier and
    is on the simulator, whose switch is off, so the write verdict refuses before
    the render is read or the gate sequence is reached.
    """
    from osprey.audit import posture
    from osprey.mcp_server.python_executor.tools import _execution_gates
    from osprey_connectors.refusals import refusal_text
    from osprey_connectors_tests._write_fakes import (
        ARMED_SECTION,
        ARMED_TARGET,
        arm_switch,
        turn_switch,
    )

    monkeypatch.setattr(posture, "control_system_section", lambda: dict(ARMED_SECTION))
    arm_switch(monkeypatch, tmp_path / "agent_data", ARMED_TARGET, stamp=False)
    turn_switch(ARMED_TARGET, "off")
    monkeypatch.setattr(tool, "enforce_posture_clamp", _execution_gates.enforce_posture_clamp)
    monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: 1 / 0)

    envelope = _error(kind="orm")

    assert envelope["error_type"] == "safety_error"
    assert envelope["error_message"] == refusal_text("switch_off", "virtual")
    assert envelope["details"] == {"reason": "switch_off", "target": ARMED_TARGET}


# --- what the tool answers ---------------------------------------------------------


def test_a_refusal_before_any_write_is_a_validation_error(gated):
    gated.result = _result(_line(kind="orm", refused="the pyAML view of SR differs"))

    envelope = _error(kind="orm")

    assert envelope["error_type"] == "validation_error"
    assert envelope["error_message"] == "the pyAML view of SR differs"
    assert envelope["details"] == {"kind": "orm", "model": "SR"}


def test_a_completed_orm_is_named_by_device_and_address(gated, monkeypatch):
    saved: list[dict[str, Any]] = []
    monkeypatch.setattr(
        tool, "_save_measurement", lambda result, args, folder: saved.append(result)
    )
    gated.result = _result(
        _line(
            kind="orm",
            model="SR",
            sha256="ab" * 32,
            completed=True,
            modulation="bipolar",
            deltas={"SR_COR1_h": 1e-5},
            delta_limited_by=None,
            shape=[2, 1],
            observables=[["SR_BPM1", "x"], ["SR_BPM1", "y"]],
            variables=["SR_COR1_h"],
            data_file="/exec/pyaml_measure_orm.json",
            moved=[["SCOR:H:SP", 0.25]],
            restored=["SCOR:H:SP"],
            missing={},
        )
    )

    answer = _call(kind="orm", correctors=["SR/COR1"])

    assert answer["columns"] == [{"name": "SR_COR1_h", "address": "SCOR:H:SP", "device": "SR/COR1"}]
    assert [row["plane"] for row in answer["rows"]] == ["x", "y"]
    assert all(row["address"] for row in answer["rows"])
    assert answer["deltas"] == {"SR_COR1_h": 1e-5}
    assert answer["moved"] == [{"address": "SCOR:H:SP", "device": "SR/COR1", "before": 0.25}]
    assert answer["restored"] == ["SCOR:H:SP"]
    assert answer["missing"] == {}
    assert saved == [answer]


def _completed_orm_line(data_file: str, observables: list[list[str]] | None = None) -> str:
    return _line(
        kind="orm",
        model="SR",
        sha256="ab" * 32,
        completed=True,
        modulation="bipolar",
        deltas={"SR_COR1_h": 1e-5},
        delta_limited_by=None,
        shape=[2, 1],
        observables=observables
        if observables is not None
        else [["SR_BPM1", "x"], ["SR_BPM1", "y"]],
        variables=["SR_COR1_h"],
        data_file=data_file,
        moved=[["SCOR:H:SP", 0.25]],
        restored=["SCOR:H:SP"],
        missing={},
    )


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What reaches the artifact store: each saved file's name and bytes."""
    saved: list[dict[str, Any]] = []

    def save_file(**fields: Any) -> Any:
        saved.append(fields)
        return type("Entry", (), {"id": f"artifact-{len(saved)}"})()

    monkeypatch.setattr(
        "osprey.stores.artifact_store.get_artifact_store",
        lambda: type("Store", (), {"save_file": staticmethod(save_file)})(),
    )
    return saved


def test_the_measurement_file_saved_is_the_one_in_the_runs_own_folder(gated, store, tmp_path):
    folder = tmp_path / "execution"
    folder.mkdir()
    measured = folder / "pyaml_measure_orm.json"
    measured.write_text('{"matrix": [[1.0], [2.0]]}', encoding="utf-8")
    gated.result = _result(_completed_orm_line(str(measured.resolve())), execution_folder=folder)

    answer = _call(kind="orm", correctors=["SR/COR1"])

    ((saved,),) = [store]
    assert saved["file_content"] == measured.read_bytes()
    assert saved["filename"] == "pyaml_measure_orm.json"
    assert answer["artifact_id"] == "artifact-1"
    assert "data_file_refused" not in answer


@pytest.mark.parametrize("named", ["outside", "other-name"])
def test_a_printed_measurement_file_outside_the_runs_folder_is_never_opened(
    gated, store, tmp_path, named
):
    folder = tmp_path / "execution"
    folder.mkdir()
    (folder / "pyaml_measure_orm.json").write_text("{}", encoding="utf-8")
    secret = tmp_path / "secret.json" if named == "outside" else folder / "other.json"
    secret.write_text('{"token": "x"}', encoding="utf-8")
    gated.result = _result(_completed_orm_line(str(secret.resolve())), execution_folder=folder)

    answer = _call(kind="orm", correctors=["SR/COR1"])

    assert store == []
    assert answer["data_file"] is None
    assert "artifact_id" not in answer
    assert str(secret.resolve()) in answer["data_file_refused"]


def test_a_run_notes_its_writes_on_the_call_record(gated, monkeypatch):
    monkeypatch.setattr(tool, "_save_measurement", lambda result, args, folder: None)
    gated.result = _result(
        _line(
            kind="orm",
            model="SR",
            sha256="ab" * 32,
            completed=True,
            modulation="bipolar",
            deltas={"SR_COR1_h": 1e-5},
            delta_limited_by=None,
            shape=[2, 1],
            observables=[["SR_BPM1", "x"], ["SR_BPM1", "y"]],
            variables=["SR_COR1_h"],
            data_file="/exec/pyaml_measure_orm.json",
            moved=[["SCOR:H:SP", 0.25]],
            restored=["SCOR:H:SP"],
            missing={},
        ),
        written_channels=["SCOR:H:SP"],
    )

    with call_scope("toolu_x", None) as call:
        _call(kind="orm", correctors=["SR/COR1"])

    assert call.facts["channels"] == ["SCOR:H:SP"]
    assert call.facts["ca_user"] == pwd.getpwuid(os.getuid()).pw_name
    assert call.facts["ca_host"] == socket.gethostname()


def test_a_run_without_a_result_line_still_notes_its_writes(gated):
    gated.result = _result("", written_channels=["SCOR:H:SP"])

    with call_scope("toolu_x", None) as call:
        _error(kind="orm", correctors=["SR/COR1"])

    assert call.facts["channels"] == ["SCOR:H:SP"]


_PLANE_LESS = [["SR_BPM1", ""], ["SR_BPM1", "y"]]


def test_a_completed_run_whose_result_is_unreadable_names_its_saved_data(gated, tmp_path):
    folder = tmp_path / "execution"
    folder.mkdir()
    measured = folder / "pyaml_measure_orm.json"
    measured.write_text("{}", encoding="utf-8")
    line = _completed_orm_line(str(measured.resolve()), observables=_PLANE_LESS)
    gated.result = _result(line, execution_folder=folder)

    envelope = _error(kind="orm", correctors=["SR/COR1"])

    assert envelope["error_type"] == "execution_error"
    assert "ended without a usable result" in envelope["error_message"]
    assert str(measured.resolve()) in envelope["error_message"]
    assert envelope["details"]["data_file"] == str(measured.resolve())
    assert "Nothing was stepped" not in json.dumps(envelope)


def test_a_failed_exit_after_the_run_saved_its_data_names_it(gated, tmp_path):
    folder = tmp_path / "execution"
    folder.mkdir()
    measured = folder / "pyaml_measure_orm.json"
    measured.write_text("{}", encoding="utf-8")
    line = _completed_orm_line(str(measured.resolve()), observables=_PLANE_LESS)
    gated.result = _result(
        line, "Traceback: the script failed", success=False, execution_folder=folder
    )

    envelope = _error(kind="orm", correctors=["SR/COR1"])

    assert envelope["error_type"] == "execution_error"
    assert envelope["details"]["data_file"] == str(measured.resolve())
    assert "Nothing was stepped" not in json.dumps(envelope)


@pytest.mark.parametrize("success", [True, False])
def test_a_run_that_saved_nothing_names_no_data_file(gated, tmp_path, success):
    folder = tmp_path / "execution"
    folder.mkdir()
    gated.result = _result("", "the script failed", success=success, execution_folder=folder)

    envelope = _error(kind="orm", correctors=["SR/COR1"])

    assert envelope["error_type"] == "execution_error"
    assert "data_file" not in envelope["details"]


NOT_BACK = "the run stopped before it was written back"


def _stopped_line(**changes: Any) -> str:
    return _line(
        **{
            "kind": "orm",
            "model": "SR",
            "sha256": "ab" * 32,
            "completed": False,
            "deltas": {"SR_COR1_h": 1e-5},
            "missing": {"orm": None},
            "moved": [["SCOR:H:SP", 0.25]],
            "restored": [],
        }
        | ({} if "restored" in changes else {"not_restored": {"SCOR:H:SP": NOT_BACK}})
        | changes
    )


def test_a_stopped_run_answers_what_it_did_not_measure_and_what_it_moved(gated):
    gated.result = _result(_stopped_line())

    answer = _call(kind="orm")

    assert answer["completed"] is False
    assert answer["missing"] == {"orm": None}
    assert answer["moved"] == [{"address": "SCOR:H:SP", "device": "SR/COR1", "before": 0.25}]
    assert answer["restored"] == [], "the setpoint is where the run stopped"
    assert answer["not_restored"] == {"SCOR:H:SP": NOT_BACK}
    assert "restore" not in answer


def test_an_interrupted_run_answers_which_setpoints_it_wrote_back(gated):
    """An interrupted bipolar orm puts its corrector back; the answer says so."""
    gated.result = _result(_stopped_line(restored=["SCOR:H:SP"]))

    answer = _call(kind="orm")

    assert answer["completed"] is False
    assert answer["moved"] == [{"address": "SCOR:H:SP", "device": "SR/COR1", "before": 0.25}]
    assert answer["restored"] == ["SCOR:H:SP"]


def test_a_failed_run_that_printed_its_line_answers_it_as_a_stopped_result(gated):
    line = _stopped_line(missing={"orm": "the tune readback went away"})
    gated.result = _result(line, "Traceback: RuntimeError", success=False)

    answer = _call(kind="orm")

    assert answer["completed"] is False
    assert answer["missing"] == {"orm": "the tune readback went away"}
    assert "error" not in answer
    assert answer["moved"] == [{"address": "SCOR:H:SP", "device": "SR/COR1", "before": 0.25}]


@pytest.mark.parametrize("count", [2, 21])
def test_a_killed_run_names_the_channels_it_attempted(gated, count):
    channels = [f"SCOR:{index:02d}:SP" for index in range(count)]
    gated.result = _result(
        "",
        "Execution timed out after 60 seconds",
        success=False,
        failure_kind=executor.FAILURE_KIND_TIMEOUT,
        written_channels=channels,
    )

    envelope = _error(kind="orm")

    assert envelope["details"]["written_channels"] == channels
    assert envelope["details"]["kind"] == "timeout"
    message = envelope["error_message"]
    assert message.startswith("The run ended before it could list its setpoints;")
    assert "did not report which it wrote back" in message
    if count <= 20:
        assert ", ".join(channels) in message
    else:
        assert f"{count} channels" in message and channels[0] not in message


#: What a run on a held target says, naming its holder.
_BUSY = (
    "another guarded run is live under /repo/var/guarded_run/va "
    "(pid 31337, since 2026-10-02T09:30:00Z)"
)


@pytest.mark.parametrize(
    "failure_kind",
    [
        executor.FAILURE_KIND_APPROVAL_MISSING,
        executor.FAILURE_KIND_SWITCH_IN_PROGRESS,
        executor.FAILURE_KIND_GUARDED_RUN_BUSY,
    ],
)
def test_a_run_the_executor_declined_reads_like_executes(gated, failure_kind):
    busy = failure_kind == executor.FAILURE_KIND_GUARDED_RUN_BUSY
    gated.result = _result(
        success=False,
        stderr=_BUSY if busy else "not run",
        failure_kind=failure_kind,
        execution_time_seconds=0.0,
    )

    envelope = _error(kind="orm")

    assert envelope["error_type"] == "execution_error"
    assert envelope["details"]["kind"] == failure_kind
    if busy:
        assert "pid 31337" in envelope["error_message"]


# --- registration ------------------------------------------------------------------


def test_the_server_registers_both_tools_only_with_a_pyaml_view(rendered, tmp_path):
    bare = tmp_path / "bare"
    (bare / "data").mkdir(parents=True)

    with_view = FastMCP("with-view")
    without = FastMCP("without")
    server.register_optional_tools(with_view, rendered)
    server.register_optional_tools(without, bare)
    server.register_optional_tools(without, None)

    import asyncio

    assert {t.name for t in asyncio.run(with_view.list_tools())} == {
        "pyaml_measure",
        "pyaml_measure_preview",
        "pyaml_correct",
        "pyaml_apply",
        "model_response_matrix",
    }
    assert asyncio.run(without.list_tools()) == []


# --- the facility file the script inputs are read from -------------------------------

REBUILD = "-- rebuild with osprey build"


def _copied(rendered: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private copy of the render the tool now reads, its facility document returned."""
    copy = tmp_path / "render"
    shutil.copytree(rendered, copy, symlinks=True)
    monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: copy)
    return copy


def _document(render: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads((render / "facility.json").read_text(encoding="utf-8"))
    document.pop("schema", None)
    return document


@pytest.mark.foreign_header
def test_a_v3_facility_file_is_refused_before_any_write(gated, rendered, tmp_path, monkeypatch):
    copy = _copied(rendered, tmp_path, monkeypatch)
    path = write_facility_document(copy, _document(copy), schema="osprey.facility.facility/3")

    envelope = _error(kind="orm")

    assert envelope["error_type"] == "validation_error"
    assert envelope["error_message"] == (
        f"{path} is osprey.facility.facility/3; this reader reads "
        f"osprey.facility.facility/6 {REBUILD}"
    )
    assert any("osprey build" in hint for hint in envelope["suggestions"])
    gated.assert_not_called()


def test_a_v4_facility_file_reaches_the_gate(gated, rendered, tmp_path, monkeypatch):
    copy = _copied(rendered, tmp_path, monkeypatch)
    write_facility_v4(copy, _document(copy))
    gated.result = _result(_line(kind="orm", refused="stopped here"))

    envelope = _error(kind="orm")

    assert envelope["error_message"] == "stopped here"
    gated.assert_called_once()


# --- the preview and its record ---------------------------------------------------

SUPPLIES = [
    {"address": "SR:SH1:PS1:SP", "before": 1.0, "after": 0.25},
    {"address": "SR:SH1:PS2:SP", "before": 0.0, "after": 0.75},
]


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setattr("osprey.mcp_server.control_system.target_state.state_dir", lambda: folder)
    return folder


@pytest.fixture
def previewed(gated: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The preview tool on the same gate sequence and render."""
    monkeypatch.setattr(preview_tool, "run_gated_execution", gated)
    monkeypatch.setattr(preview_tool, "enforce_posture_clamp", lambda mode, *, tool: None)
    return gated


def _view_sha256(rendered: Path) -> str:
    facts = json.loads((rendered / "data" / "facility_facts.json").read_text(encoding="utf-8"))
    return str(facts["measurement_models"]["SR"]["sha256"])


def _preview(rendered: Path, **changes: Any) -> dict[str, Any]:
    line: dict[str, Any] = {
        "kind": "orm",
        "model": "SR",
        "view_sha256": _view_sha256(rendered),
        "deltas": {"SR_COR1_h": 1e-5},
        "shared_supplies": SUPPLIES,
    }
    return line | changes


def _stored(rendered: Path, **changes: Any) -> str:
    """A preview record of ``orm`` on every corrector, bipolar, as the preview tool stores it."""
    request = {"modulation": "bipolar", "by": None, "correctors": None}
    return records.store_record({"tool": "measure", **request, **_preview(rendered), **changes})


def _previewed(**arguments: Any) -> dict[str, Any]:
    import asyncio

    arguments.setdefault("model", "SR")
    answer: dict[str, Any] = json.loads(
        asyncio.run(preview_tool.pyaml_measure_preview(**arguments))
    )
    return answer


def test_the_preview_takes_the_measurements_arguments_and_no_approved_field():
    assert list(inspect.signature(preview_tool.pyaml_measure_preview).parameters) == [
        "kind",
        "model",
        "correctors",
        "modulation",
        "by",
    ]


def test_the_server_registers_the_preview_with_a_view(rendered):
    import asyncio

    mcp = FastMCP("probe")
    server.register_optional_tools(mcp, rendered)

    assert "pyaml_measure_preview" in {t.name for t in asyncio.run(mcp.list_tools())}


def test_the_preview_runs_the_measurement_script_readonly_and_stores_a_record(
    previewed, state, rendered
):
    printed = _preview(rendered)
    previewed.result = _result(f"{PREVIEW_TAG} {json.dumps(printed)}\n")

    answer = _previewed(kind="orm", correctors=["SR/COR1"])

    kwargs = previewed.await_args.kwargs
    assert (kwargs["tool"], kwargs["execution_mode"]) == ("pyaml_measure_preview", "readonly")
    assert "approved_target" not in kwargs and "approved_view_sha256" not in kwargs
    script = kwargs["code"]
    assert "PREVIEW = True\n" in script and "APPROVED_VIEW = None\n" in script
    assert 'CORRECTORS = ["SR_COR1_h", "SR_COR1_v"]\n' in script
    stored = json.loads((state / records.CORRECTIONS_DIR / f"{answer['record']}.json").read_bytes())
    request = {"modulation": "bipolar", "by": None, "correctors": ["SR/COR1"]}
    assert stored == {"tool": "measure", **printed, **request}
    assert {key: answer[key] for key in stored} == stored


def test_the_preview_script_meets_no_readonly_gate(previewed, state, rendered):  # noqa: ARG001
    from osprey.services.python_executor.analysis.pattern_detection import (
        detect_control_system_operations,
    )
    from osprey.services.python_executor.analysis.safety_checks import check_readonly_imports

    previewed.result = _result(f"{PREVIEW_TAG} {json.dumps(_preview(rendered))}\n")
    _previewed(kind="orm")
    script = previewed.await_args.kwargs["code"]

    assert check_readonly_imports(script) == []
    assert (
        detect_control_system_operations(script, control_system_type="mock")["has_writes"] is False
    )


def test_a_refused_preview_stores_nothing(previewed, state):
    previewed.result = _result(f"{PREVIEW_TAG} {json.dumps({'kind': 'orm', 'refused': 'no'})}\n")

    with pytest.raises(ToolError) as raised:
        _previewed(kind="orm")

    assert json.loads(str(raised.value))["error_message"] == "no"
    assert not (state / records.CORRECTIONS_DIR).exists()


def test_a_measurement_hands_its_script_the_records_supplies(gated, state, rendered):  # noqa: ARG001
    name = _stored(rendered)
    gated.result = _result(_line(kind="orm", refused="probe"))

    _error(kind="orm", record=name)

    script = gated.await_args.kwargs["code"]
    (line,) = [row for row in script.splitlines() if row.startswith("RECORD_SUPPLIES = ")]
    assert json.loads(line.partition(" = ")[2]) == SUPPLIES
    assert "PREVIEW = False\n" in script


def test_a_measurement_without_a_record_hands_its_script_none(gated):
    gated.result = _result(_line(kind="orm", refused="probe"))

    _error(kind="orm")

    assert "RECORD_SUPPLIES = None\n" in gated.await_args.kwargs["code"]


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"kind": "trm"}, "is of kind trm, not orm"),
        ({"view_sha256": "cd" * 32}, "the pyAML view of SR changed since preview record"),
        ({"modulation": "unipolar"}, "is of modulation unipolar, not bipolar"),
        ({"correctors": ["SR/COR1"]}, "is of correctors ['SR/COR1'], not None"),
    ],
)
@pytest.mark.usefixtures("state")
def test_a_record_of_another_measurement_is_refused_before_the_gate(
    gated,
    rendered,
    changes,
    why,
):
    name = _stored(rendered, **changes)

    envelope = _error(kind="orm", record=name)

    assert why in envelope["error_message"]
    assert gated.await_count == 0


def test_a_correction_record_is_no_preview_record(gated, state):  # noqa: ARG001
    name = records.store_record({"tool": "tune", "setpoints": []})

    envelope = _error(kind="orm", record=name)

    assert envelope["error_message"] == f"preview record {name} is not a preview record"
    assert gated.await_count == 0


def test_a_killed_run_on_a_record_names_where_the_shared_supplies_were(gated, state, rendered):  # noqa: ARG001
    name = _stored(rendered)
    gated.result = _result(
        "",
        "Execution timed out after 60 seconds",
        success=False,
        failure_kind=executor.FAILURE_KIND_TIMEOUT,
        written_channels=["SR:SH1:PS1:SP"],
    )

    envelope = _error(kind="orm", record=name)

    assert envelope["details"]["shared_supplies"] == [
        {"address": "SR:SH1:PS1:SP", "before": 1.0, "after": 0.25, "unit": None},
        {"address": "SR:SH1:PS2:SP", "before": 0.0, "after": 0.75, "unit": None},
    ]
    assert (
        "Before the run the shared supplies held: SR:SH1:PS1:SP 1.0, SR:SH1:PS2:SP 0.0"
        in json.dumps(envelope)
    )


def test_a_run_the_timeout_stopped_answers_as_a_stopped_run_and_says_so(gated):
    """The executor interrupts at the timeout; the script's own account is the answer."""
    gated.result = _result(
        _stopped_line(restored=["SCOR:H:SP"]),
        "Execution timed out after 60 seconds; the script was interrupted and ended on its own.",
        success=False,
        failure_kind=executor.FAILURE_KIND_TIMEOUT,
    )

    answer = _call(kind="orm")

    assert answer["timed_out"] is True
    assert answer["completed"] is False
    assert answer["restored"] == ["SCOR:H:SP"]
