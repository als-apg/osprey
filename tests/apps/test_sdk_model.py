"""The SDK's model accessor: a served model's orbit response.

The cases read a two-cell ring render written here. The real solve of the
example ring is ``test_sdk_orm_example_ring.py``; here the child is stubbed,
but for the one case that checks the positions against the deck.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import at
import pytest

from osprey.apps import sdk
from osprey.facility.views.facts import FACTS_FILE, zero_source_facts
from osprey.simulation import model_request
from osprey.simulation.engines import pyat as engine
from osprey.simulation.response import RESULT_TAG
from tests._facility_file import write_facility_v4
from tests._scoped_stdlib import scoped
from tests._simulator_view import view_channel

RING = "RING"

#: Each wired address of the synthetic ring: (element, role, plane).
WIRED = {
    "BPM_1:X": ("BPM_1", "monitor", "x"),
    "BPM_1:Y": ("BPM_1", "monitor", "y"),
    "BPM_2:X": ("BPM_2", "monitor", "x"),
    "COR_1:X:SP": ("COR_1", "setpoint", "x"),
    "COR_2:Y:SP": ("COR_2", "setpoint", "y"),
}

#: The readback each corrector setpoint pairs with.
PAIRS = {"COR_1:X:SP": "COR_1:X:RB", "COR_2:Y:SP": "COR_2:Y:RB"}


def _deck(path: Path) -> None:
    """Two cells; in each a monitor then a corrector at one ``s``."""
    elements: list[Any] = []
    for cell in (1, 2):
        elements += [
            at.Drift(f"DA_{cell}", 1.0),
            at.Quadrupole(f"QF_{cell}", 0.3, 1.2),
            at.Drift(f"DB_{cell}", 1.0),
            at.Monitor(f"BPM_{cell}"),
            at.Corrector(f"COR_{cell}", 0.0, [0.0, 0.0]),
            at.Drift(f"DC_{cell}", 1.0),
            at.Quadrupole(f"QD_{cell}", 0.3, -1.1),
        ]
    lattice = at.Lattice(elements, energy=3e9, particle="electron", periodicity=1)
    at.save_lattice(lattice, str(path))


def _facts_model(name: str, engine_name: str, served: bool, solve: str | None) -> dict[str, Any]:
    return {"name": name, "engine": engine_name, "served": served, "solve": solve}


def _ring_render(root: Path) -> Path:
    """A render serving one pyat ring, with facts listing every kind of model."""
    view = root / "data" / "simulator"
    (view / "decks").mkdir(parents=True)
    _deck(view / "decks" / f"{RING}.json")
    wiring = [
        {
            "id": f"{RING}/{address}",
            "address": address,
            "direction": "write" if role == "setpoint" else "read",
            "element": element,
            "engine": {"attribute": "KickAngle", "index": 0 if plane == "x" else 1}
            if role == "setpoint"
            else {"axis": plane},
            "default": 0.0,
            "engine_role": role,
            "plane": plane,
            "refresh": "pass",
        }
        for address, (element, role, plane) in WIRED.items()
    ]
    channels = [
        view_channel(
            address,
            RING,
            role=role if role == "setpoint" else "readback",
            pair=PAIRS.get(address),
            writable=role == "setpoint",
            unit="A" if role == "setpoint" else "mm",
            on={"device": f"{RING}/{element}"},
        )
        for address, (element, role, plane) in WIRED.items()
    ]
    files = {
        "addresses.json": {
            "schema": "osprey.facility.addresses/1",
            "channels": sorted(channel["address"] for channel in channels),
            "status": [],
        },
        "served_models.json": {"schema": "osprey.facility.served_models/1", "models": [RING]},
        "variables.json": {
            "schema": "osprey.facility.simulator/3",
            "code": "TEST",
            "models": [
                {
                    "name": RING,
                    "engine": "pyat",
                    "served": True,
                    "settings": {"pyat": {}},
                    "deck": f"decks/{RING}.json",
                    "wiring": wiring,
                }
            ],
            "channels": channels,
        },
    }
    for name, document in files.items():
        (view / name).write_text(json.dumps(document), encoding="utf-8")
    facility = {
        "models": [
            {
                "name": RING,
                "engine": "pyat",
                "settings": {"pyat": {}},
                "measurement": {"corrector_delta": 1e-5},
            }
        ],
        "channels": [
            {"id": "BPM_1:X", "on": {"device": f"{RING}/BPM_1"}, "signal": "position_x_readback"},
            {
                "id": "BPM_1:GOLDEN:X",
                "on": {"device": f"{RING}/BPM_1"},
                "signal": "position_x_golden_readback",
            },
            {
                "id": "BPM_1:GOLDEN:Y",
                "on": {"device": f"{RING}/BPM_1"},
                "signal": "position_y_golden_readback",
            },
            {"id": "BPM_2:X", "on": {"device": f"{RING}/BPM_2"}, "signal": "position_x_readback"},
            {
                "id": "COR_1:X:SP",
                "role": "setpoint",
                "pair": "COR_1:X:RB",
                "tolerance": {"absolute": -0.02},
                "on": {"device": f"{RING}/COR_1"},
            },
            {
                "id": "COR_2:Y:SP",
                "role": "setpoint",
                "pair": "COR_2:Y:RB",
                "tolerance": {"relative": 0.01},
                "on": {"device": f"{RING}/COR_2"},
            },
        ],
    }
    write_facility_v4(root, facility)
    facts = zero_source_facts({"code": "TEST", "name": "Test", "description": None})
    facts["models"] = [
        _facts_model("LINE", "pyat", True, "single_pass"),
        _facts_model(RING, "pyat", True, None),
        _facts_model("PERIODIC", "pyat", True, "periodic"),
        _facts_model("RESTING", "pyat", False, None),
        _facts_model("OTHER", "elegant", True, None),
        _facts_model("texture", "texture", True, None),
    ]
    (root / "data" / FACTS_FILE).write_text(json.dumps(facts), encoding="utf-8")
    return root


@pytest.fixture
def ring(tmp_path: Path) -> Path:
    return _ring_render(tmp_path / "render")


@pytest.fixture(scope="module")
def example_render(built_demo: Any) -> Path:
    """The built demo's render, read and never written."""
    return Path(built_demo.build_dir)


# ---------------------------------------------------------------------------
# model_response_matrix
# ---------------------------------------------------------------------------


def _completed(stdout: str, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=stderr)


class TestModelResponseMatrix:
    def test_the_child_runs_the_shared_script_and_its_line_becomes_the_result(
        self, ring, monkeypatch
    ):
        seen: dict[str, Any] = {}
        line = {
            "rows": ["BPM_1:X", "BPM_2:X"],
            "columns": ["COR_1:X:SP"],
            "matrix": [[1.5], [-2.0]],
            "missing": {"COR_2:Y:SP": "no orbit"},
        }

        def run(argv, **kwargs):
            seen["argv"] = argv
            seen["timeout"] = kwargs["timeout"]
            return _completed(f"noise\n{RESULT_TAG} {json.dumps(line)}\n")

        scoped(monkeypatch, "osprey.apps.sdk._model", "subprocess", run=run)

        result = sdk.model_response_matrix(RING, render_root=ring, timeout_s=7)

        request = model_request.resolve_model_request(RING, None, render_root=ring)
        assert seen["argv"] == [
            sys.executable,
            "-c",
            model_request.child_script(request, timeout_s=7),
        ]
        assert seen["timeout"] == 7
        assert result.model == RING
        assert result.rows == ["BPM_1:X", "BPM_2:X"]
        assert result.columns == ["COR_1:X:SP"]
        assert result.matrix == [[1.5], [-2.0]]
        assert result.unsolved == {"COR_2:Y:SP": "no orbit"}
        # A line that states no positions gives none, not made-up ones.
        assert result.row_positions is None
        assert result.column_positions is None

    def test_the_lines_positions_place_each_row_and_column(self, ring, monkeypatch):
        line = {
            "rows": ["BPM_1:TBT:X", "BPM_2:TBT:X"],
            "columns": ["COR_1:X:SP"],
            "matrix": [[0.0], [-2.0]],
            "missing": {},
            "row_positions": [1, 6],
            "column_positions": [4],
        }
        scoped(
            monkeypatch,
            "osprey.apps.sdk._model",
            "subprocess",
            run=lambda argv, **kw: _completed(f"{RESULT_TAG} {json.dumps(line)}"),
        )

        result = sdk.model_response_matrix(RING, render_root=ring, kind="trajectory")

        assert result.rows == ["BPM_1:TBT:X", "BPM_2:TBT:X"]
        assert result.row_positions == [1, 6]
        assert result.column_positions == [4]

    @pytest.mark.parametrize(
        "positions",
        [
            {"row_positions": None, "column_positions": None},
            {"row_positions": [1], "column_positions": [4, 5]},
            {"row_positions": [1.5, 6], "column_positions": [True]},
        ],
        ids=["null", "not-lined-up", "not-whole-numbers"],
    )
    def test_positions_a_line_does_not_state_are_none(self, ring, monkeypatch, positions):
        line = {
            "rows": ["BPM_1:X", "BPM_2:X"],
            "columns": ["COR_1:X:SP"],
            "matrix": [[1.5], [-2.0]],
            "missing": {},
            **positions,
        }
        scoped(
            monkeypatch,
            "osprey.apps.sdk._model",
            "subprocess",
            run=lambda argv, **kw: _completed(f"{RESULT_TAG} {json.dumps(line)}"),
        )

        result = sdk.model_response_matrix(RING, render_root=ring)

        assert result.row_positions is None
        assert result.column_positions is None
        assert result.matrix == [[1.5], [-2.0]]

    def test_the_dataclass_is_built_without_positions_as_before(self):
        result = sdk.ResponseMatrix(model=RING, rows=[], columns=[], matrix=[], unsolved={})

        assert result.row_positions is None
        assert result.column_positions is None

    def test_the_ring_is_solved_with_positions_in_ring_order(self, ring):
        from osprey_connectors.simulation.view import SimulatorView

        result = sdk.model_response_matrix(RING, render_root=ring)

        [model] = [m for m in SimulatorView.of_render(ring).physics_models() if m.name == RING]
        index = {
            address: engine.element_index(model.deck, element, model=RING)
            for address, (element, _role, _plane) in WIRED.items()
        }
        assert result.row_positions == [index[row] for row in result.rows]
        assert result.column_positions == [index[column] for column in result.columns]

    def test_a_timeout_raises_naming_the_model(self, ring, monkeypatch):
        def run(argv, **kwargs):
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

        scoped(monkeypatch, "osprey.apps.sdk._model", "subprocess", run=run)

        with pytest.raises(TimeoutError, match=RING):
            sdk.model_response_matrix(RING, render_root=ring, timeout_s=1)

    def test_an_engine_refusal_raises(self, ring, monkeypatch):
        refused = {"refused": "no closed orbit", "cause": "request"}
        scoped(
            monkeypatch,
            "osprey.apps.sdk._model",
            "subprocess",
            run=lambda argv, **kw: _completed(f"{RESULT_TAG} {json.dumps(refused)}"),
        )

        with pytest.raises(ValueError, match="no closed orbit"):
            sdk.model_response_matrix(RING, render_root=ring)

    def test_a_child_without_a_result_raises_with_its_stderr(self, ring, monkeypatch):
        scoped(
            monkeypatch,
            "osprey.apps.sdk._model",
            "subprocess",
            run=lambda argv, **kw: _completed("", "Traceback boom"),
        )

        with pytest.raises(RuntimeError, match="boom"):
            sdk.model_response_matrix(RING, render_root=ring)

    def test_a_resolver_refusal_raises_before_any_child(self, ring, monkeypatch):
        def run(*args, **kwargs):
            raise AssertionError("no child may start")

        scoped(monkeypatch, "osprey.apps.sdk._model", "subprocess", run=run)

        with pytest.raises(model_request.ModelRequestRefused, match="is no corrector setpoint"):
            sdk.model_response_matrix(RING, ["BPM_1:X"], render_root=ring)


# ---------------------------------------------------------------------------
# The route: a declared engine's model is solved by the model solver
# ---------------------------------------------------------------------------

#: The pure-Python fixture engine: one row per monitor, each entry derived from
#: the corrector's step, after an optional sleep.
FIXTURE_ENGINE = """
import os, time, types

def response_matrix(deck, wiring, settings, correctors, steps):
    time.sleep(float(os.environ.get("FIXTURE_ENGINE_SLEEP", "0")))
    rows = ["BPM_1:X", "BPM_2:X"]
    return types.SimpleNamespace(
        rows=rows,
        columns=list(correctors),
        matrix=[[(place + 1) * 1e3 * steps[c] for c in correctors] for place in range(len(rows))],
        unsolved={},
    )
"""

#: The solver's entry point with the ring's engine mapped onto the fixture.
_MAIN_ON_FIXTURE_ENGINE = (
    "import sys\n"
    "from osprey_connectors.simulation import engine_runtime\n"
    "engine_runtime.engine_module_name = "
    "lambda name: 'fixture_engine' if name == 'pyat' else None\n"
    "from osprey.services.model_solver.__main__ import main\n"
    "main(sys.argv[1:])\n"
)


def _record(render: Path, *, host_url: str | None, engines: dict[str, str] | None = None) -> None:
    """Write the render's engine record, declaring the ring's engine by default."""
    solver = (
        None if host_url is None else {"host_url": host_url, "docker_url": "http://model-solver:1"}
    )
    record = {
        "source": "simulation/engines.yaml",
        "digest": "sha256:0",
        "image": "va:test",
        "engines": {"pyat": "fixture-engine"} if engines is None else engines,
        "image_digest_tag": "va:test",
        "solver": solver,
    }
    (render / "engine-packages.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def on_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process runs on the host, with no solver URL handed to it."""
    monkeypatch.delenv(model_request.SOLVER_URL_ENV_VAR, raising=False)
    monkeypatch.setattr("osprey.health.derive.in_container", lambda: False)


@pytest.fixture
def fixture_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Put the fixture engine on every child's path; returns its module name."""
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "fixture_engine.py").write_text(FIXTURE_ENGINE, encoding="utf-8")
    path = os.pathsep.join(filter(None, [str(modules), os.environ.get("PYTHONPATH")]))
    monkeypatch.setenv("PYTHONPATH", path)
    return "fixture_engine"


def solver_processes() -> Iterator[Any]:
    """Start ``python -m osprey.services.model_solver`` over a render; stopped at the end.

    Yields ``start(render, *, fixture=False)``, which returns the solver's URL;
    ``fixture`` maps the ring's engine onto the fixture engine in the solver.
    """
    started: list[subprocess.Popen[str]] = []

    def start(render: Path, *, fixture: bool = False) -> str:
        argv = [sys.executable, "-c", _MAIN_ON_FIXTURE_ENGINE] if fixture else [
            sys.executable, "-m", "osprey.services.model_solver",
        ]  # fmt: skip
        process = subprocess.Popen(
            [*argv, "--port", "0", "--render-root", str(render)],
            stderr=subprocess.PIPE,
            text=True,
        )
        started.append(process)
        assert process.stderr is not None
        ready = process.stderr.readline()
        assert ready.startswith("model_solver listening on "), ready
        threading.Thread(target=process.stderr.read, daemon=True).start()
        return ready.split(" on ", 1)[1].strip()

    yield start
    for process in started:
        process.terminate()
        process.wait(timeout=30)


@pytest.fixture
def solver() -> Iterator[Any]:
    yield from solver_processes()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.mark.usefixtures("on_host")
class TestRoute:
    def test_a_render_without_an_engine_record_resolves_locally_as_before(self, ring):
        request = model_request.resolve_model_request(RING, None, render_root=ring)

        assert request.route == "local"
        assert request.engine_module == model_request.engine_module("pyat")
        assert request.service_url is None
        assert "solve_and_print" in model_request.child_script(request, timeout_s=5)

    def test_a_declared_engine_routes_to_the_solver_and_needs_no_plug_in_here(
        self, ring, monkeypatch
    ):
        _record(ring, host_url="http://127.0.0.1:4321/")
        monkeypatch.setattr(
            "osprey_connectors.simulation.engine_runtime.engine_module_name", lambda name: None
        )

        request = model_request.resolve_model_request(RING, None, render_root=ring)

        assert request.route == "service"
        assert request.engine_module is None
        assert request.service_url == "http://127.0.0.1:4321"

    def test_a_handed_url_wins(self, ring, monkeypatch):
        _record(ring, host_url="http://127.0.0.1:4321")
        monkeypatch.setenv(model_request.SOLVER_URL_ENV_VAR, "http://model-solver:9/")

        request = model_request.resolve_model_request(RING, None, render_root=ring)

        assert request.service_url == "http://model-solver:9"

    def test_in_a_container_the_compose_name_is_dialed(self, ring, monkeypatch):
        _record(ring, host_url="http://127.0.0.1:4321")
        monkeypatch.setattr("osprey.health.derive.in_container", lambda: True)

        request = model_request.resolve_model_request(RING, None, render_root=ring)

        assert request.service_url == "http://model-solver:1"

    def test_a_host_networked_container_dials_the_host_url_its_render_states(
        self, ring, monkeypatch
    ):
        _record(ring, host_url="http://127.0.0.1:4321")
        (ring / "config.yml").write_text(
            "health:\n  auto:\n    mcp:\n      url_key: host_url\n", encoding="utf-8"
        )
        monkeypatch.setattr("osprey.health.derive.in_container", lambda: True)

        request = model_request.resolve_model_request(RING, None, render_root=ring)

        assert request.service_url == "http://127.0.0.1:4321"

    def test_an_engine_neither_declared_nor_installed_is_refused_naming_the_declaration(
        self, ring, monkeypatch
    ):
        _record(ring, host_url="http://127.0.0.1:4321", engines={"tao": "tao-engine"})
        monkeypatch.setattr(
            "osprey_connectors.simulation.engine_runtime.engine_module_name", lambda name: None
        )

        with pytest.raises(model_request.ModelRequestRefused) as refused:
            model_request.resolve_model_request(RING, None, render_root=ring)

        assert "simulation/engines.yaml does not declare" in refused.value.message
        assert "simulation/engines.yaml" in refused.value.suggestion

    def test_without_a_record_an_engine_not_installed_is_refused_as_before(self, ring, monkeypatch):
        monkeypatch.setattr(
            "osprey_connectors.simulation.engine_runtime.engine_module_name", lambda name: None
        )

        with pytest.raises(model_request.ModelRequestRefused) as refused:
            model_request.resolve_model_request(RING, None, render_root=ring)

        assert refused.value.message == (
            "no simulation engine plug-in is installed for engine 'pyat'"
        )

    def test_a_declared_engine_without_a_deployed_solver_is_refused(self, ring):
        _record(ring, host_url=None)

        with pytest.raises(model_request.ModelRequestRefused, match="no model_solver"):
            model_request.resolve_model_request(RING, None, render_root=ring)

    @pytest.mark.parametrize(("timeout_s", "deadline_s"), [(7, 12.0), (1000, 300.0)])
    def test_the_solver_deadline_outlasts_the_callers_kill(self, ring, timeout_s, deadline_s):
        _record(ring, host_url="http://127.0.0.1:4321")
        request = model_request.resolve_model_request(RING, None, render_root=ring)

        body = model_request.service_body(request, timeout_s=timeout_s)

        assert body["deadline_s"] == deadline_s
        assert set(body) == {"model", "correctors", "steps", "kind", "deadline_s"}
        assert "engine_module" not in model_request.child_script(request, timeout_s=timeout_s)

    def test_a_service_refusal_raises_a_runtime_error_naming_the_solver(self, ring, monkeypatch):
        _record(ring, host_url="http://127.0.0.1:4321")
        refused = {"refused": "the model_solver at x cannot be reached", "cause": "service"}
        scoped(
            monkeypatch,
            "osprey.apps.sdk._model",
            "subprocess",
            run=lambda argv, **kw: _completed(f"{RESULT_TAG} {json.dumps(refused)}"),
        )

        with pytest.raises(RuntimeError, match="model_solver") as raised:
            sdk.model_response_matrix(RING, render_root=ring)

        assert "osprey up" in str(raised.value)


@pytest.mark.usefixtures("on_host")
class TestRoundTrip:
    """The SDK asking a real model solver, run as a local subprocess."""

    def test_the_solver_answers_the_same_matrix_as_a_local_solve(self, tmp_path, ring, solver):
        local = sdk.model_response_matrix(RING, render_root=ring, timeout_s=120)
        declared = _ring_render(tmp_path / "declared")
        _record(declared, host_url=solver(declared))

        served = sdk.model_response_matrix(RING, render_root=declared, timeout_s=120)

        assert served == local
        assert served.columns

    def test_a_fixture_engine_answers_the_same_over_the_solver_as_locally(
        self, tmp_path, ring, fixture_engine, solver, monkeypatch
    ):
        monkeypatch.setattr(model_request, "engine_module", lambda engine_name: fixture_engine)
        local = sdk.model_response_matrix(RING, render_root=ring, timeout_s=60)
        declared = _ring_render(tmp_path / "declared")
        _record(declared, host_url=solver(declared, fixture=True))
        monkeypatch.setattr(
            "osprey_connectors.simulation.engine_runtime.engine_module_name", lambda name: None
        )

        served = sdk.model_response_matrix(RING, render_root=declared, timeout_s=60)

        assert served == local
        steps = model_request.resolve_model_request(RING, None, render_root=ring).steps
        assert served.matrix == [
            [(place + 1) * 1e3 * steps[column] for column in served.columns] for place in (0, 1)
        ]

    @pytest.mark.usefixtures("fixture_engine")
    def test_a_solve_past_the_timeout_raises_timeout_error_at_timeout_s(
        self, tmp_path, solver, monkeypatch
    ):
        monkeypatch.setenv("FIXTURE_ENGINE_SLEEP", "60")
        declared = _ring_render(tmp_path / "declared")
        _record(declared, host_url=solver(declared, fixture=True))

        started = time.monotonic()
        with pytest.raises(TimeoutError, match=RING):
            sdk.model_response_matrix(RING, render_root=declared, timeout_s=3)

        assert time.monotonic() - started < 20

    def test_a_solver_that_is_down_raises_a_runtime_error_naming_it(self, tmp_path):
        declared = _ring_render(tmp_path / "declared")
        _record(declared, host_url=f"http://127.0.0.1:{_free_port()}")

        with pytest.raises(RuntimeError, match="model_solver") as raised:
            sdk.model_response_matrix(RING, render_root=declared, timeout_s=30)

        assert "osprey up" in str(raised.value)


@pytest.mark.usefixtures("on_host")
def test_a_service_child_script_needs_the_callers_timeout(ring):
    _record(ring, host_url="http://127.0.0.1:4321")
    request = model_request.resolve_model_request(RING, None, render_root=ring)

    with pytest.raises(ValueError, match="timeout_s"):
        model_request.child_script(request)
