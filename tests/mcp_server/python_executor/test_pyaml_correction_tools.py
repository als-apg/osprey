"""The ``pyaml_correct`` and ``pyaml_apply`` tools: what they hand the gates and the record.

Each case runs the tool against a render built from a small facility with a
measured ``SR`` and ``run_gated_execution`` replaced, so the mode, the script,
the forwarded approval fields and the stored record are what is checked. The
record store sits in a temporary state directory.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from osprey.facility.views.outputs import render_facility_outputs
from osprey.mcp_server.python_executor import server
from osprey.mcp_server.python_executor.executor import ExecutionResult
from osprey.mcp_server.python_executor.tools import _pyaml_correction as correction
from osprey.mcp_server.python_executor.tools import pyaml_apply, pyaml_correct
from osprey.services.python_executor.analysis.pattern_detection import (
    detect_control_system_operations,
)
from osprey.services.python_executor.analysis.safety_checks import check_readonly_imports
from tests.facility._pyaml_trees import built_document, measured_tree

QUADS = ("SR:QD:SP", "SR:QF:SP")


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pyaml-correction-tools")
    document, facility = built_document(root / "tree", measured_tree())
    render = root / "render"
    render.mkdir()
    render_facility_outputs(render, document, {}, facility)
    (render / "config.yml").write_text("project_name: demo\n", encoding="utf-8")
    return render


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setattr("osprey.mcp_server.control_system.target_state.state_dir", lambda: folder)
    return folder


def _result(stdout: str = "", **changes: Any) -> ExecutionResult:
    fields: dict[str, Any] = {
        "success": True,
        "stdout": stdout,
        "stderr": "",
        "figures": [],
        "execution_method_used": "subprocess",
        "execution_time_seconds": 0.5,
    } | changes
    return ExecutionResult(**fields)


def _gate(module: Any, rendered: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    gate = AsyncMock()
    gate.result = _result()
    gate.side_effect = lambda **_kwargs: (gate.result, {"has_writes": False})
    monkeypatch.setattr(module, "run_gated_execution", gate)
    monkeypatch.setattr(module, "enforce_posture_clamp", lambda mode, *, tool: None)
    monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: rendered)
    return gate


@pytest.fixture
def correct_gate(rendered, state, monkeypatch) -> AsyncMock:  # noqa: ARG001 - the store
    return _gate(pyaml_correct, rendered, monkeypatch)


@pytest.fixture
def apply_gate(rendered, state, monkeypatch) -> AsyncMock:  # noqa: ARG001 - the store
    return _gate(pyaml_apply, rendered, monkeypatch)


def _record(**changes: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "tool": "tune",
        "model": "SR",
        "view_sha256": "cd" * 32,
        "array": "SR_Q",
        "present": [0.262, 0.214],
        "present_from": correction.PRESENT_FROM_MONITOR,
        "target": [0.25, 0.2],
        "predicted": [0.25, 0.2],
        "setpoints": [
            {
                "magnet": address,
                "address": address,
                "before": 50.0,
                "after": 51.0,
                "strength_before": 0.5,
                "strength_after": 0.51,
            }
            for address in QUADS
        ],
        "strength_unit": "1/m",
    }
    return record | changes


def _envelope(coroutine: Any) -> dict[str, Any]:
    with pytest.raises(ToolError) as raised:
        asyncio.run(coroutine)
    envelope: dict[str, Any] = json.loads(str(raised.value))
    return envelope


# --- the signatures ---------------------------------------------------------------


def test_correct_takes_no_approved_field_and_apply_takes_both():
    assert list(inspect.signature(pyaml_correct.pyaml_correct).parameters) == [
        "tool",
        "target",
        "model",
        "measured",
    ]
    assert list(inspect.signature(pyaml_apply.pyaml_apply).parameters) == [
        "record",
        "approved_target",
        "approved_view_sha256",
    ]


def test_the_server_registers_both_tools_with_a_view(rendered):
    mcp = FastMCP("probe")
    server.register_optional_tools(mcp, rendered)

    names = {tool.name for tool in asyncio.run(mcp.list_tools())}
    assert {"pyaml_correct", "pyaml_apply"} <= names


# --- pyaml_correct ------------------------------------------------------------------


def test_correct_runs_its_script_readonly_and_stores_the_record(correct_gate, state, rendered):
    printed = _record()
    correct_gate.result = _result(f"{correction.CORRECT_TAG} {json.dumps(printed)}\n")

    answer = json.loads(asyncio.run(pyaml_correct.pyaml_correct("tune", [0.25, 0.2], "SR")))

    kwargs = correct_gate.await_args.kwargs
    assert (kwargs["tool"], kwargs["execution_mode"]) == ("pyaml_correct", "readonly")
    assert "approved_target" not in kwargs and "approved_view_sha256" not in kwargs
    script = kwargs["code"]
    assert "run_tool" not in script and "settling" not in script
    assert f'RENDER_ROOT = "{rendered}"\n' in script and "TARGET = [0.25, 0.2]\n" in script
    stored = (state / correction.CORRECTIONS_DIR / f"{answer['record']}.json").read_bytes()
    assert hashlib.sha256(stored).hexdigest() == answer["record"]
    assert json.loads(stored) == printed
    assert {key: answer[key] for key in printed} == printed


def test_the_correct_script_meets_no_readonly_gate():
    script = correction.build_correct_script(
        correction.CorrectScript(
            tool="tune",
            model="SR",
            render_root="/render",
            view_path="data/pyaml/SR/configuration.yaml",
            target=[0.25, 0.2],
            measured=None,
        )
    )

    assert check_readonly_imports(script) == []
    assert (
        detect_control_system_operations(script, control_system_type="mock")["has_writes"] is False
    )


def test_a_chromaticity_correction_needs_the_measured_chromaticity(correct_gate):
    envelope = _envelope(pyaml_correct.pyaml_correct("chromaticity", [1.0, 1.0], "SR"))

    assert envelope["error_type"] == "validation_error"
    assert "stepping the RF" in envelope["error_message"]
    assert correct_gate.await_count == 0


def test_a_tune_correction_takes_no_measured_values(correct_gate):
    envelope = _envelope(
        pyaml_correct.pyaml_correct("tune", [0.25, 0.2], "SR", measured=[0.26, 0.21])
    )

    assert envelope["error_type"] == "validation_error"
    assert correct_gate.await_count == 0


@pytest.mark.parametrize("target", [[0.25], [0.25, float("nan")], ["0.25", 0.2]])
def test_a_target_that_is_not_two_finite_numbers_is_refused(correct_gate, target):
    envelope = _envelope(pyaml_correct.pyaml_correct("tune", target, "SR"))

    assert envelope["error_type"] == "validation_error"
    assert correct_gate.await_count == 0


def test_a_refusal_the_script_prints_is_answered_and_nothing_is_stored(correct_gate, state):
    refusal = {"tool": "tune", "refused": "the pyAML view of SR has no tune correction"}
    correct_gate.result = _result(f"{correction.CORRECT_TAG} {json.dumps(refusal)}\n")

    envelope = _envelope(pyaml_correct.pyaml_correct("tune", [0.25, 0.2], "SR"))

    assert envelope["error_message"] == refusal["refused"]
    assert not (state / correction.CORRECTIONS_DIR).exists()


# --- pyaml_apply --------------------------------------------------------------------


def test_apply_runs_its_record_readwrite_with_the_approved_fields(apply_gate):
    name = correction.store_record(_record())
    moved = [[address, 50.0] for address in QUADS]
    apply_gate.result = _result(
        f"{correction.APPLY_TAG} {json.dumps({'completed': True, 'moved': moved})}\n"
    )

    answer = json.loads(asyncio.run(pyaml_apply.pyaml_apply(name, "live", "cd" * 32)))

    kwargs = apply_gate.await_args.kwargs
    assert (kwargs["tool"], kwargs["execution_mode"]) == ("pyaml_apply", "readwrite")
    assert kwargs["approved_target"] == "live"
    assert kwargs["approved_view_sha256"] == "cd" * 32
    script = kwargs["code"]
    assert f'APPROVED_VIEW = "{"cd" * 32}"\n' in script
    assert f'RECORD_VIEW = "{"cd" * 32}"\n' in script
    assert "run_tool(array.strength.set, strengths)" in script
    assert answer == {
        "record": name,
        "tool": "tune",
        "model": "SR",
        "completed": True,
        "moved": [{"address": address, "before": 50.0} for address in QUADS],
    }


def test_a_record_whose_bytes_changed_is_refused_before_the_gate(apply_gate, state):
    name = correction.store_record(_record())
    path = state / correction.CORRECTIONS_DIR / f"{name}.json"
    path.write_bytes(path.read_bytes().replace(b"51.0", b"61.0"))

    envelope = _envelope(pyaml_apply.pyaml_apply(name))

    assert "differs from the one pyaml_correct stored" in envelope["error_message"]
    assert apply_gate.await_count == 0


@pytest.mark.parametrize("name", ["../etc/passwd", "ab" * 32, None])
def test_a_name_that_names_no_stored_record_is_refused(apply_gate, name):
    envelope = _envelope(pyaml_apply.pyaml_apply(name))

    assert envelope["error_type"] == "validation_error"
    assert apply_gate.await_count == 0


def test_a_stale_refusal_says_nothing_was_written(apply_gate):
    name = correction.store_record(_record())
    refusal = {"refused": "the machine moved since the correction was computed: ..."}
    apply_gate.result = _result(f"{correction.APPLY_TAG} {json.dumps(refusal)}\n")

    envelope = _envelope(pyaml_apply.pyaml_apply(name, "live", "cd" * 32))

    assert envelope["error_message"] == refusal["refused"]
    assert "Nothing was written" in envelope["suggestions"][0]
