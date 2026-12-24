"""``model_response_matrix``: a simulated model's orbit response, solved in a child process.

The SR cases read the built demo's render; the line cases read a three-cell
synthetic render. The tool's own cases run the real executor: the generated
script, the readonly sandbox and its child process. The child's solve is the
engine plug-in's ``response_matrix``, so the tool's matrix must equal the
plug-in called directly with the same steps.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import shutil
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest
import yaml
from fastmcp.exceptions import ToolError

from osprey.audit.posture import OSPREY_AGENT_DATA_ROOT
from osprey.facility.views.simulator import simulator_wiring
from osprey.mcp_server.errors import MISSING_KEY
from osprey.mcp_server.python_executor import executor
from osprey.mcp_server.python_executor.tools import (
    model_response_matrix as tool,
)
from osprey.simulation import model_request
from osprey.simulation.engines import pyat as engine
from osprey.simulation.response import RESULT_TAG, solve_and_print
from osprey_connectors.simulation.engines import wired_channels
from osprey_connectors.simulation.view import VARIABLES_SCHEMA
from osprey_facility.records import FacilityRecords
from tests._facility_file import write_facility_v4
from tests._simulator_view import view_channel
from tests.apps.test_sdk_model import _record, solver_processes
from tests.mcp_server.conftest import assert_raises_error

CORRECTOR_X = "SR:MAG:HCM:01:CURRENT:SP"
CORRECTOR_Y = "SR:MAG:VCM:01:CURRENT:SP"

LINE = "LINE"
LINE_KICK = "COR_1:X:SP"
LINE_TWISS = {
    "beta": [5.0, 3.0],
    "alpha": [0.1, -0.2],
    "closed_orbit": [1.0e-4, 2.0e-5, -5.0e-5, 1.0e-5],
}

#: Wide enough for a cold child to import pyAT and solve two SR columns.
TIMEOUT_S = 120

#: The executor timeout the spinning plug-in is stopped at: wide enough for a
#: cold child on the slowest runner to load the view and enter the plug-in. The
#: test moves the event loop's clock past it once the plug-in spins.
SPIN_TIMEOUT_S = 60


# ---------------------------------------------------------------------------
# Renders
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sr_render(built_demo: Any) -> Path:
    """The built demo's render, read and never written."""
    return Path(built_demo.build_dir)


def _copy_render(source: Path, target: Path) -> Path:
    """The parts of a render the tool reads, copied so a test may edit them."""
    target.mkdir(parents=True)
    shutil.copy2(source / "facility.json", target / "facility.json")
    shutil.copytree(source / "data" / "simulator", target / "data" / "simulator")
    return target


def _set_step(render: Path, model: str, value: Any) -> None:
    """Set ``corrector_delta`` in a copied render's facility file; ``None`` drops it."""
    path = render / "facility.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    for record in document["models"]:
        if record["name"] == model:
            measurement = record.setdefault("measurement", {})
            if value is None:
                measurement.pop(tool.STEP_KEY, None)
            else:
                measurement[tool.STEP_KEY] = value
    path.write_text(json.dumps(document), encoding="utf-8")


def _line_render(root: Path, corrector_delta: float | None) -> Path:
    """A render serving one three-cell line, a corrector and a monitor in each cell."""
    view = root / "data" / "simulator"
    (view / "decks").mkdir(parents=True)
    elements: list[Any] = []
    for cell in (1, 2, 3):
        elements += [
            at.Drift(f"DA_{cell}", 0.5),
            at.Quadrupole(f"QF_{cell}", 0.3, 1.2),
            at.Drift(f"DB_{cell}", 0.5),
            at.Corrector(f"COR_{cell}", 0.0, [0.0, 0.0]),
            at.Monitor(f"BPM_{cell}"),
            at.Drift(f"DC_{cell}", 0.5),
            at.Quadrupole(f"QD_{cell}", 0.3, -1.1),
        ]
    lattice = at.Lattice(elements, energy=3e9, particle="electron", periodicity=1)
    at.save_lattice(lattice, str(view / "decks" / f"{LINE}.json"))
    wiring: list[dict[str, Any]] = [
        {
            "id": f"{LINE}/BPM_{cell}:{axis.upper()}",
            "reads": [{"address": f"BPM_{cell}:{axis.upper()}"}],
            "direction": "read",
            "element": f"BPM_{cell}",
            "engine": {"axis": axis},
            "engine_role": "monitor",
            "plane": axis,
            "refresh": "pass",
        }
        for cell in (1, 2, 3)
        for axis in ("x", "y")
    ]
    wiring.append(
        {
            "id": f"{LINE}/{LINE_KICK}",
            "inputs": [{"address": LINE_KICK}],
            "direction": "write",
            "element": "COR_1",
            "engine": {"attribute": "KickAngle", "index": 0},
            "default": 0.0,
            "engine_role": "setpoint",
            "plane": "x",
            "refresh": "pass",
        }
    )
    channels = [
        view_channel(
            record["address"],
            LINE,
            role="setpoint" if record["direction"] == "write" else "readback",
            writable=record["direction"] == "write",
            on={"device": f"{LINE}/{record['element']}"},
        )
        for record in wired_channels(wiring)
    ]
    files = {
        "addresses.json": {
            "schema": "osprey.facility.addresses/1",
            "channels": sorted(channel["address"] for channel in channels),
            "status": [],
        },
        "simulated_models.json": {"schema": "osprey.facility.simulated_models/1", "models": [LINE]},
        "variables.json": {
            "schema": VARIABLES_SCHEMA,
            "code": "TEST",
            "models": [
                {
                    "name": LINE,
                    "engine": "pyat",
                    "simulated": True,
                    "settings": {"pyat": {"solve": "single_pass", "twiss_in": LINE_TWISS}},
                    "deck": f"decks/{LINE}.json",
                    "wiring": wiring,
                }
            ],
            "channels": channels,
        },
    }
    for name, document in files.items():
        (view / name).write_text(json.dumps(document), encoding="utf-8")
    measurement = {} if corrector_delta is None else {tool.STEP_KEY: corrector_delta}
    write_facility_v4(root, {"models": [{"name": LINE, "measurement": measurement}]})
    return root


# ---------------------------------------------------------------------------
# A real executor, reading the render the test names
# ---------------------------------------------------------------------------


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A deployment the executor runs readonly children in, rendering from ``render``.

    Set ``state["render"]`` to the render the tool reads; ``state["folders"]``
    collects each execution folder handed out, and ``state["seed"]`` maps file
    names to text each new folder receives first.
    """
    from osprey_connectors.workspace import reset_config_cache

    root = tmp_path / "deployment"
    (root / "var" / "agent_data").mkdir(parents=True)
    config = {
        "project_root": str(root),
        "agent_data": {"base_dir": "var/agent_data"},
        "approval": {"enabled": False},
        "control_system": {"type": "epics", "writes_enabled": False},
        "python_executor": {"execution_timeout_seconds": TIMEOUT_S},
    }
    config_path = root / "config.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("OSPREY_CONFIG", str(config_path))
    monkeypatch.setenv("CONFIG_FILE", str(config_path))
    monkeypatch.setenv(OSPREY_AGENT_DATA_ROOT, str(root / "var" / "agent_data"))
    reset_config_cache()

    state: dict[str, Any] = {"render": None, "folders": [], "seed": {}, "timeout": TIMEOUT_S}

    def stamp(sandbox_env: dict[str, str]) -> str:
        sandbox_env["OSPREY_CONTROL_TARGET"] = "live"
        return "live"

    def folder() -> Path:
        made = root / "executions" / f"run{len(state['folders'])}"
        (made / "figures").mkdir(parents=True)
        for name, text in state["seed"].items():
            (made / name).write_text(text, encoding="utf-8")
        state["folders"].append(made)
        return made

    monkeypatch.setattr(executor, "_resolve_project_root", lambda: root)
    monkeypatch.setattr(executor, "resolve_agent_interpreter", lambda root=None: sys.executable)
    monkeypatch.setattr(executor, "_apply_target_stamp", stamp)
    monkeypatch.setattr(executor, "_create_execution_folder", folder)
    monkeypatch.setattr(
        executor,
        "_read_config",
        lambda: {"execution_method": "subprocess", "timeout": state["timeout"]},
    )
    monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: state["render"])
    return state


def _call(**arguments: Any) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(asyncio.run(tool.model_response_matrix(**arguments)))
    return result


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------


class TestSolve:
    def test_the_matrix_equals_the_plug_in_called_directly(self, sandbox, sr_render):
        sandbox["render"] = sr_render

        result = _call(model="SR", correctors=[CORRECTOR_X, CORRECTOR_Y])

        facility = json.loads((sr_render / "facility.json").read_text(encoding="utf-8"))
        (record,) = [model for model in facility["models"] if model["name"] == "SR"]
        steps = {column["address"]: column["step"] for column in result["columns"]}
        expected = engine.response_matrix(
            sr_render / "data" / "simulator" / "decks" / "SR.json",
            simulator_wiring(FacilityRecords(facility), "SR"),
            record.get("settings"),
            [CORRECTOR_X, CORRECTOR_Y],
            steps,
        )
        assert [row["address"] for row in result["rows"]] == expected.rows
        np.testing.assert_allclose(
            np.asarray(result["matrix"]), expected.matrix, rtol=1e-12, atol=0
        )
        assert result["missing"] == {}

    def test_rows_and_columns_name_their_address_and_device(self, sandbox, sr_render):
        sandbox["render"] = sr_render

        result = _call(model="SR", correctors=[CORRECTOR_X, CORRECTOR_Y])

        assert result["model"] == "SR"
        assert [column["address"] for column in result["columns"]] == [CORRECTOR_X, CORRECTOR_Y]
        assert [column["device"] for column in result["columns"]] == ["SR/HCM01", "SR/VCM01"]
        first = result["rows"][0]
        deck = sr_render / "data" / "simulator" / "decks" / "SR.json"
        assert first == {
            "address": "SR:DIAG:BPM:01:POSITION:X",
            "device": "SR/BPM01",
            "position": engine.element_index(deck, "BPM01"),
        }
        assert all(row["device"] for row in result["rows"])

    def test_every_row_and_column_carries_the_plug_ins_position(self, sandbox, sr_render):
        sandbox["render"] = sr_render

        result = _call(model="SR", correctors=[CORRECTOR_Y, CORRECTOR_X])

        facility = json.loads((sr_render / "facility.json").read_text(encoding="utf-8"))
        (record,) = [model for model in facility["models"] if model["name"] == "SR"]
        expected = engine.response_matrix(
            sr_render / "data" / "simulator" / "decks" / "SR.json",
            simulator_wiring(FacilityRecords(facility), "SR"),
            record.get("settings"),
            [CORRECTOR_Y, CORRECTOR_X],
            {column["address"]: column["step"] for column in result["columns"]},
        )
        rows = [row["position"] for row in result["rows"]]
        columns = [column["position"] for column in result["columns"]]
        assert rows == expected.row_positions
        assert columns == expected.column_positions
        assert all(type(position) is int for position in rows + columns)
        assert rows == sorted(rows)
        assert len(set(columns)) == 2

    @pytest.mark.parametrize(
        "positions",
        [
            {},
            {"row_positions": None, "column_positions": None},
            {"row_positions": [3], "column_positions": [7, 8]},
            {"row_positions": [3.5, 4], "column_positions": ["7"]},
        ],
        ids=["absent", "null", "not-lined-up", "not-whole-numbers"],
    )
    def test_a_line_that_states_no_positions_answers_null_positions(
        self, sr_render, monkeypatch, positions
    ):
        line = {
            "rows": ["SR:DIAG:BPM:01:POSITION:X", "SR:DIAG:BPM:02:POSITION:X"],
            "columns": [CORRECTOR_X],
            "matrix": [[1.0], [2.0]],
            MISSING_KEY: {},
            **positions,
        }

        async def solved(**_: Any) -> executor.ExecutionResult:
            return executor.ExecutionResult(
                success=True, stdout=f"{RESULT_TAG} {json.dumps(line)}\n", stderr=""
            )

        monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: sr_render)
        monkeypatch.setattr(executor, "execute_code", solved)

        result = _call(model="SR", correctors=[CORRECTOR_X])

        assert [row["position"] for row in result["rows"]] == [None, None]
        assert [column["position"] for column in result["columns"]] == [None]
        assert result["matrix"] == [[1.0], [2.0]]

    def test_a_line_with_positions_places_each_row_and_column(self, sr_render, monkeypatch):
        line = {
            "rows": ["SR:DIAG:BPM:01:TBT:X", "SR:DIAG:BPM:02:TBT:X"],
            "columns": [CORRECTOR_X],
            "matrix": [[0.0], [2.0]],
            MISSING_KEY: {},
            "row_positions": [2, 9],
            "column_positions": [5],
        }

        async def solved(**_: Any) -> executor.ExecutionResult:
            return executor.ExecutionResult(
                success=True, stdout=f"{RESULT_TAG} {json.dumps(line)}\n", stderr=""
            )

        monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: sr_render)
        monkeypatch.setattr(executor, "execute_code", solved)

        result = _call(model="SR", correctors=[CORRECTOR_X], kind="trajectory")

        assert [(row["address"], row["position"]) for row in result["rows"]] == [
            ("SR:DIAG:BPM:01:TBT:X", 2),
            ("SR:DIAG:BPM:02:TBT:X", 9),
        ]
        assert set(result["rows"][0]) == {"address", "device", "position"}
        assert result["columns"] == [
            {
                "address": CORRECTOR_X,
                "device": "SR/HCM01",
                "step": result["columns"][0]["step"],
                "position": 5,
            }
        ]

    def test_each_step_spans_corrector_delta_in_physics(self, sandbox, sr_render):
        from osprey_connectors.simulation.engines import curve_from_record, to_physics

        sandbox["render"] = sr_render
        request = tool.resolve_model_request("SR", [CORRECTOR_X], render_root=sr_render)
        facility = json.loads((sr_render / "facility.json").read_text(encoding="utf-8"))
        (record,) = [
            entry
            for entry in wired_channels(simulator_wiring(FacilityRecords(facility), "SR"))
            if entry["address"] == CORRECTOR_X
        ]
        curve = curve_from_record(record["calibration"]["curve"])
        width = request.steps[CORRECTOR_X]

        span = to_physics(curve, 0.5 * width) - to_physics(curve, -0.5 * width)

        assert span == pytest.approx(request.corrector_delta, rel=1e-12)
        (model,) = [entry for entry in facility["models"] if entry["name"] == "SR"]
        assert request.corrector_delta == model["measurement"][tool.STEP_KEY]

    def test_omitted_correctors_are_every_wired_corrector_x_then_y(self, sr_render):
        request = tool.resolve_model_request("SR", None, render_root=sr_render)

        planes = [address.split(":")[2] for address in request.correctors]
        assert planes == sorted(planes, key=lambda name: name != "HCM")
        assert len(request.correctors) == 144


#: A plug-in whose solve raises an exception it declares as a request refusal.
REFUSING_ENGINE = textwrap.dedent(
    """
    class NoOptics(Exception):
        pass


    REFUSAL_ERRORS = (NoOptics,)


    def response_matrix(deck, wiring, settings, correctors, step):
        raise NoOptics("no optics for this deck")
    """
)

#: A plug-in whose solve raises an exception it declares as meaning "no solve".
NO_SOLVE_ENGINE = textwrap.dedent(
    """
    class NoOptics(Exception):
        pass


    SOLVE_ERRORS = (NoOptics,)


    def response_matrix(deck, wiring, settings, correctors, step):
        raise NoOptics("no optics for this deck")
    """
)

#: A plug-in whose solve fails inside itself with a builtin ``ValueError``.
INTERNAL_ENGINE = textwrap.dedent(
    """
    def response_matrix(deck, wiring, settings, correctors, step):
        raise ValueError("operands could not be broadcast")
    """
)

#: A plug-in whose solve stops on a defect of the facility file.
BROKEN_FACILITY_ENGINE = textwrap.dedent(
    """
    from osprey_facility.errors import FacilityBuildError


    def response_matrix(deck, wiring, settings, correctors, step):
        raise FacilityBuildError(
            "engine-invalid",
            "SR:BPM:01",
            ["facility.yaml"],
            "wire the monitor to one element",
            record_kind="channel",
            detail="the monitor names no element",
        )
    """
)

#: A plug-in that solves the first corrector asked and names the others unsolved.
PARTIAL_ENGINE = textwrap.dedent(
    """
    from types import SimpleNamespace


    def response_matrix(deck, wiring, settings, correctors, step):
        return SimpleNamespace(
            rows=["SR:DIAG:BPM:01:POSITION:X"],
            columns=correctors[:1],
            matrix=[[2.5]],
            unsolved={
                address: f"lost (while stepping {address})" for address in correctors[1:]
            },
        )
    """
)

#: The same refusing plug-in, declaring nothing.
UNDECLARED_ENGINE = textwrap.dedent(
    """
    class NoOptics(Exception):
        pass


    def response_matrix(deck, wiring, settings, correctors, step):
        raise NoOptics("no optics for this deck")
    """
)


def _refuse_solves(monkeypatch: pytest.MonkeyPatch, calls: set[int]) -> None:
    """Make the closed orbit solves numbered in ``calls`` raise; every other one solves."""
    original = at.find_orbit6
    count = {"value": 0}

    def raiser(*args: Any, **kwargs: Any) -> Any:
        count["value"] += 1
        if count["value"] in calls:
            raise at.AtError("no synchronous phase")
        return original(*args, **kwargs)

    monkeypatch.setattr(at, "find_orbit6", raiser)


def _child_line(request: Any) -> dict[str, Any]:
    """The one result line the child prints for ``request``, solved in this process."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        solve_and_print(tool._child_payload(request))
    tag, payload = printed.getvalue().strip().split(" ", 1)
    assert tag == RESULT_TAG
    line: dict[str, Any] = json.loads(payload)
    return line


class TestSolveErrors:
    def test_an_oversized_step_on_a_line_answers_nothing_naming_the_corrector(
        self, sandbox, tmp_path
    ):
        sandbox["render"] = _line_render(tmp_path / "line", corrector_delta=1.0)

        with assert_raises_error() as raised:
            _call(model=LINE)

        envelope = raised["envelope"]
        assert envelope["error_type"] == "nothing_answered"
        assert (
            envelope["error_message"]
            == f"{tool.TOOL_NAME}: none of the 1 requested correctors answered"
        )
        assert envelope["details"].keys() == {"model", "missing"}
        assert envelope["details"]["model"] == LINE
        assert list(envelope["details"]["missing"]) == [LINE_KICK]
        text = envelope["details"]["missing"][LINE_KICK]
        assert text.startswith("lost")
        assert text.endswith(f"(while stepping {LINE_KICK})")
        assert envelope["suggestions"] == [
            "Name each entry of details.missing and its text to the operator."
        ]

    def test_a_destabilising_step_on_sr_names_the_corrector(self, sandbox, sr_render, tmp_path):
        render = _copy_render(sr_render, tmp_path / "sr")
        _set_step(render, "SR", 0.5)
        sandbox["render"] = render

        with assert_raises_error() as raised:
            _call(model="SR", correctors=[CORRECTOR_X])

        envelope = raised["envelope"]
        assert envelope["error_type"] == "nothing_answered"
        assert list(envelope["details"]["missing"]) == [CORRECTOR_X]
        assert envelope["details"]["missing"][CORRECTOR_X].endswith(
            f"(while stepping {CORRECTOR_X})"
        )

    def test_an_engine_refusing_the_request_is_refused_with_its_text(
        self, sandbox, tmp_path, monkeypatch
    ):
        sandbox["render"] = _line_render(tmp_path / "line", corrector_delta=1.0e-5)
        sandbox["seed"] = {"refusing_engine.py": REFUSING_ENGINE}
        monkeypatch.setattr(model_request, "engine_module", lambda engine_name: "refusing_engine")

        with assert_raises_error() as raised:
            _call(model=LINE)

        envelope = raised["envelope"]
        assert envelope["error_type"] == "validation_error"
        assert envelope["error_message"] == (
            f"the response of {LINE} was refused: no optics for this deck"
        )
        assert envelope["suggestions"] == []
        assert envelope["details"] == {"model": LINE}

    def test_a_declared_solve_error_out_of_the_request_has_no_solve_with_its_text(
        self, sandbox, tmp_path, monkeypatch
    ):
        sandbox["render"] = _line_render(tmp_path / "line", corrector_delta=1.0e-5)
        sandbox["seed"] = {"no_solve_engine.py": NO_SOLVE_ENGINE}
        monkeypatch.setattr(model_request, "engine_module", lambda engine_name: "no_solve_engine")

        with assert_raises_error() as raised:
            _call(model=LINE)

        envelope = raised["envelope"]
        assert envelope["error_type"] == "execution_error"
        assert envelope["error_message"] == (
            f"the response of {LINE} has no solve: no optics for this deck"
        )
        assert envelope["suggestions"] == []
        assert envelope["details"] == {"model": LINE}

    def test_an_internal_value_error_is_a_failure_with_its_stderr(
        self, sandbox, tmp_path, monkeypatch
    ):
        sandbox["render"] = _line_render(tmp_path / "line", corrector_delta=1.0e-5)
        sandbox["seed"] = {"internal_engine.py": INTERNAL_ENGINE}
        monkeypatch.setattr(model_request, "engine_module", lambda engine_name: "internal_engine")

        with assert_raises_error() as raised:
            _call(model=LINE)

        envelope = raised["envelope"]
        assert envelope["error_type"] == "execution_error"
        assert envelope["error_message"] == f"the solve of {LINE} ended without a result"
        assert "operands could not be broadcast" in envelope["details"]["stderr"]
        assert "refused" not in envelope["error_message"]

    def test_a_facility_build_error_is_refused_with_the_rebuild_remedy(
        self, sandbox, tmp_path, monkeypatch
    ):
        sandbox["render"] = _line_render(tmp_path / "line", corrector_delta=1.0e-5)
        sandbox["seed"] = {"broken_facility_engine.py": BROKEN_FACILITY_ENGINE}
        monkeypatch.setattr(
            model_request, "engine_module", lambda engine_name: "broken_facility_engine"
        )

        with assert_raises_error() as raised:
            _call(model=LINE)

        envelope = raised["envelope"]
        assert envelope["error_type"] == "validation_error"
        assert envelope["error_message"].startswith(f"the response of {LINE} was refused: ")
        assert "the monitor names no element" in envelope["error_message"]
        assert envelope["suggestions"] == ["Fix the facility file and run `osprey build`."]
        assert envelope["details"] == {"model": LINE}

    def test_a_solve_error_the_plug_in_does_not_declare_ends_without_a_result(
        self, sandbox, tmp_path, monkeypatch
    ):
        sandbox["render"] = _line_render(tmp_path / "line", corrector_delta=1.0e-5)
        sandbox["seed"] = {"refusing_engine.py": UNDECLARED_ENGINE}
        monkeypatch.setattr(model_request, "engine_module", lambda engine_name: "refusing_engine")

        with assert_raises_error() as raised:
            _call(model=LINE)

        assert raised["envelope"]["error_message"] == (
            f"the solve of {LINE} ended without a result"
        )

    @pytest.mark.parametrize(
        "printed",
        [
            {"rows": ["SR:BPM:01:X:RB"]},
            {"error": "x"},
            {"refused": "x", "cause": "other"},
            {"refused": "x"},
        ],
        ids=[
            "without-a-matrix",
            "retired-error-key",
            "refused-with-an-unknown-cause",
            "refused-with-no-cause",
        ],
    )
    def test_a_result_line_without_a_matrix_ends_without_a_result(
        self, sr_render, monkeypatch, printed
    ):
        async def solved(**_: Any) -> executor.ExecutionResult:
            line = json.dumps(printed)
            return executor.ExecutionResult(
                success=True, stdout=f"{RESULT_TAG} {line}\n", stderr=""
            )

        monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: sr_render)
        monkeypatch.setattr(executor, "execute_code", solved)

        with assert_raises_error() as raised:
            _call(model="SR", correctors=[CORRECTOR_X])

        envelope = raised["envelope"]
        assert envelope["error_type"] == "execution_error"
        assert envelope["error_message"] == "the solve of SR ended without a result"

    def test_a_partial_solve_returns_the_solved_columns_and_names_the_rest(
        self, sandbox, sr_render, monkeypatch
    ):
        sandbox["render"] = sr_render
        sandbox["seed"] = {"partial_engine.py": PARTIAL_ENGINE}
        monkeypatch.setattr(model_request, "engine_module", lambda engine_name: "partial_engine")

        result = _call(model="SR", correctors=[CORRECTOR_X, CORRECTOR_Y])

        assert [column["address"] for column in result["columns"]] == [CORRECTOR_X]
        assert result["matrix"] == [[2.5]]
        assert result["missing"] == {CORRECTOR_Y: f"lost (while stepping {CORRECTOR_Y})"}
        # The plug-in states no positions, and none are made up for it.
        assert [row["position"] for row in result["rows"]] == [None] * len(result["rows"])
        assert [column["position"] for column in result["columns"]] == [None]

    def test_an_orbit_solver_that_raises_names_the_corrector(self, sr_render, monkeypatch):
        _refuse_solves(monkeypatch, {3})
        request = tool.resolve_model_request(
            "SR", [CORRECTOR_X, CORRECTOR_Y], render_root=sr_render
        )

        line = _child_line(request)

        assert line["columns"] == [CORRECTOR_X]
        assert len(line["matrix"][0]) == 1
        assert list(line["missing"]) == [CORRECTOR_Y]
        assert line["missing"][CORRECTOR_Y].startswith("closed orbit solve raised AtError:")
        assert line["missing"][CORRECTOR_Y].endswith(f"(while stepping {CORRECTOR_Y})")

    def test_the_childs_map_is_under_the_contract_key(self, sr_render, monkeypatch):
        _refuse_solves(monkeypatch, {3})
        request = tool.resolve_model_request(
            "SR", [CORRECTOR_X, CORRECTOR_Y], render_root=sr_render
        )

        assert set(_child_line(request)) == {
            "rows",
            "columns",
            "matrix",
            MISSING_KEY,
            "row_positions",
            "column_positions",
        }

    def test_the_childs_positions_line_up_with_what_solved(self, sr_render, monkeypatch):
        _refuse_solves(monkeypatch, {3})
        request = tool.resolve_model_request(
            "SR", [CORRECTOR_X, CORRECTOR_Y], render_root=sr_render
        )

        line = _child_line(request)

        assert len(line["row_positions"]) == len(line["rows"])
        assert len(line["column_positions"]) == len(line["columns"]) == 1

    def test_no_solved_column_is_a_refusal_naming_every_corrector(self, sr_render, monkeypatch):
        _refuse_solves(monkeypatch, {1, 3})
        request = tool.resolve_model_request(
            "SR", [CORRECTOR_X, CORRECTOR_Y], render_root=sr_render
        )

        line = _child_line(request)

        assert line["columns"] == []
        assert list(line["missing"]) == [CORRECTOR_X, CORRECTOR_Y]
        for address, text in line["missing"].items():
            assert text.startswith("closed orbit solve raised AtError:")
            assert text.endswith(f"(while stepping {address})")


class TestRefusals:
    def test_a_model_without_a_corrector_delta_is_refused_naming_its_file(self, tmp_path):
        render = _line_render(tmp_path / "line", corrector_delta=None)

        with assert_raises_error() as raised:
            tool.resolve_model_request(LINE, None, render_root=render)

        message = raised["envelope"]["error_message"]
        assert message.startswith(f"simulation/measurement/{LINE}.yaml states no corrector_delta")

    def test_an_unserved_or_unknown_model_is_refused_listing_the_served(self, sr_render):
        with assert_raises_error() as raised:
            tool.resolve_model_request("ELSEWHERE", None, render_root=sr_render)

        assert raised["envelope"]["error_message"] == (
            "model 'ELSEWHERE' is not a served deck model of this render; "
            "the served ones: BR, BTS, LTB, SR"
        )

    @pytest.mark.parametrize(
        ("correctors", "fragment"),
        [
            (["SR:DIAG:BPM:01:POSITION:X"], "is no corrector setpoint SR wires"),
            ([CORRECTOR_X, CORRECTOR_X], "appears more than once"),
            ([], "correctors is empty"),
            (CORRECTOR_X, "must be a list"),
        ],
    )
    def test_a_corrector_list_the_model_cannot_step_is_refused(
        self, sr_render, correctors, fragment
    ):
        with assert_raises_error() as raised:
            tool.resolve_model_request("SR", correctors, render_root=sr_render)

        assert fragment in raised["envelope"]["error_message"]


# ---------------------------------------------------------------------------
# A solve that never returns
# ---------------------------------------------------------------------------

#: The file the spinning plug-in leaves beside itself once its solve is entered.
SPINNING = "spinning"

#: A plug-in whose solve holds the interpreter in pure Python until it is killed.
SPIN_ENGINE = textwrap.dedent(
    f"""
    from pathlib import Path


    def response_matrix(deck, wiring, settings, correctors, step):
        Path(__file__).with_name("{SPINNING}").touch()
        while True:
            pass
    """
)


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_a_solve_that_never_returns_is_refused_at_the_timeout(
    sandbox, tmp_path, monkeypatch
) -> None:
    sandbox["render"] = _line_render(tmp_path / "line", corrector_delta=1.0e-5)
    sandbox["seed"] = {"spin_engine.py": SPIN_ENGINE}
    sandbox["timeout"] = SPIN_TIMEOUT_S
    monkeypatch.setattr(model_request, "engine_module", lambda engine_name: "spin_engine")
    finished: dict[str, float] = {}
    recorded: list[executor.ExecutionResult] = []
    real_execute_code = executor.execute_code

    async def spy(*args: Any, **kwargs: Any) -> executor.ExecutionResult:
        result = await real_execute_code(*args, **kwargs)
        if kwargs.get("tool") == tool.TOOL_NAME:
            recorded.append(result)
        return result

    monkeypatch.setattr(executor, "execute_code", spy)

    async def solve() -> None:
        try:
            await tool.model_response_matrix(model=LINE)
        finally:
            finished["solve"] = time.monotonic()

    async def execute() -> Any:
        result = await executor.execute_code("print('alongside')", "readonly", "alongside")
        finished["execute"] = time.monotonic()
        return result

    async def expire() -> None:
        """Once the solve spins and the other run is back, the timeout is now.

        A run the solve held up never comes back before the real timeout does,
        which leaves ``solve`` finished first.
        """
        while "execute" not in finished or not any(
            (folder / SPINNING).exists() for folder in sandbox["folders"]
        ):
            if "solve" in finished:
                return
            await asyncio.sleep(0.05)
        loop = asyncio.get_running_loop()
        clock = loop.time
        monkeypatch.setattr(loop, "time", lambda: clock() + SPIN_TIMEOUT_S)

    async def both() -> list[Any]:
        refusal, alongside, _ = await asyncio.gather(
            solve(), execute(), expire(), return_exceptions=True
        )
        return [refusal, alongside]

    refusal, alongside = asyncio.run(both())

    assert isinstance(refusal, ToolError)
    envelope = json.loads(str(refusal))
    assert envelope["error_message"].startswith(
        f"the response of {LINE} was not solved within the executor's timeout"
    )
    assert envelope["details"] == {"model": LINE, "kind": executor.FAILURE_KIND_TIMEOUT}
    pid = recorded[0].pid
    assert pid is not None
    assert _gone(pid)
    assert alongside.success, alongside.stderr
    assert alongside.stdout.strip() == "alongside"
    assert finished["execute"] < finished["solve"]


# ---------------------------------------------------------------------------
# A declared engine's model, solved by the model solver
# ---------------------------------------------------------------------------


@pytest.fixture
def on_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool runs on the host, with no solver URL handed to it."""
    monkeypatch.delenv(model_request.SOLVER_URL_ENV_VAR, raising=False)
    monkeypatch.setattr("osprey.health.derive.in_container", lambda: False)


@pytest.fixture
def solver() -> Any:
    yield from solver_processes()


@pytest.mark.usefixtures("on_host")
class TestModelSolver:
    def test_the_executor_child_asks_the_solver_and_answers_as_a_local_solve(
        self, sandbox, tmp_path, solver
    ):
        sandbox["render"] = _line_render(tmp_path / "local", corrector_delta=1.0e-5)
        local = _call(model=LINE)
        declared = _line_render(tmp_path / "declared", corrector_delta=1.0e-5)
        _record(declared, host_url=solver(declared))
        sandbox["render"] = declared

        served = _call(model=LINE)

        assert served == local
        assert served["columns"]

    def test_the_child_is_handed_the_executors_timeout_plus_the_grace(
        self, sandbox, tmp_path, monkeypatch
    ):
        declared = _line_render(tmp_path / "declared", corrector_delta=1.0e-5)
        _record(declared, host_url="http://127.0.0.1:4321")
        sandbox["render"] = declared
        sandbox["timeout"] = 42
        seen: dict[str, str] = {}

        async def execute_code(**kwargs: Any) -> executor.ExecutionResult:
            seen["code"] = kwargs["code"]
            raise RuntimeError("stop here")

        monkeypatch.setattr(executor, "execute_code", execute_code)

        with pytest.raises(RuntimeError, match="stop here"):
            _call(model=LINE)

        request = model_request.resolve_model_request(LINE, None, render_root=declared)
        assert seen["code"] == model_request.child_script(request, timeout_s=42)
        assert '"deadline_s": 47.0' in seen["code"]

    def test_a_solver_that_is_down_is_an_execution_error_naming_it(
        self, sandbox, tmp_path, reserve_port
    ):
        declared = _line_render(tmp_path / "declared", corrector_delta=1.0e-5)
        _record(declared, host_url=f"http://127.0.0.1:{reserve_port()}")
        sandbox["render"] = declared

        with assert_raises_error(error_type="execution_error") as raised:
            _call(model=LINE)

        envelope = raised["envelope"]
        assert "model_solver" in envelope["error_message"]
        assert envelope["error_message"].startswith(f"the response of {LINE} was not solved")
        assert envelope["suggestions"] == [
            "Start the deployment with `osprey up` so model_solver runs."
        ]
        assert envelope["details"] == {"model": LINE}
