"""The model solver: its HTTP contract, its children, its wiring into a deployment.

The server runs in this process on a free loopback port and solves over the
SDK tests' two-cell ring render. The engine is resolved from the render and
the registry of the Python the server runs in; a test that needs a solve it
can time or interrupt maps the ring's engine onto a pure-Python fixture
module that sleeps, written beside the test and put on the children's path.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey.port_layout import SLOTS_BY_NAME, default_port
from osprey.services.model_solver import (
    COMPOSE_SERVICE,
    HEALTH_PATH,
    RESPONSE_MATRIX_PATH,
    SERVICE_KEY,
    model_solver_endpoints,
    solver_port,
)
from osprey.services.model_solver.server import RequestError, bind_server, parse_request
from osprey_connectors.simulation import engine_runtime

pytest.importorskip("at")

from tests.apps.test_sdk_model import RING, _ring_render

CORRECTOR = "COR_1:X:SP"

#: The fixture engine: answers one row per request after sleeping, and leaves
#: a file named for its pid so a test can find the child it ran in.
SLOW_ENGINE = """
import os, subprocess, sys, time, types

def response_matrix(deck, wiring, settings, correctors, step):
    spawned = os.environ.get("SLOW_ENGINE_GRANDCHILD")
    if spawned:
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        with open(f"{spawned}.{sleeper.pid}", "w") as handle:
            handle.write(str(sleeper.pid))
    marker = os.environ.get("SLOW_ENGINE_MARKER")
    if marker:
        with open(f"{marker}.{os.getpid()}", "w") as handle:
            handle.write(str(os.getpid()))
    time.sleep(float(os.environ.get("SLOW_ENGINE_SLEEP", "30")))
    return types.SimpleNamespace(
        rows=["BPM_1:X"], columns=list(correctors),
        matrix=[[1.0] * len(correctors)], unsolved={},
    )
"""


@pytest.fixture(scope="module")
def ring(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _ring_render(tmp_path_factory.mktemp("model-solver") / "render")


class _Running:
    def __init__(self, server: Any) -> None:
        self.server = server
        self.port = server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"


@pytest.fixture
def serve() -> Iterator[Any]:
    """Start a solver over a render; every one started is stopped at teardown."""
    started: list[Any] = []

    def start(render_root: Path, *, max_children: int = 2, **options: Any) -> _Running:
        server = bind_server(
            "127.0.0.1", 0, render_root=render_root, max_children=max_children, **options
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append(server)
        return _Running(server)

    yield start
    for server in started:
        server.shutdown()
        server.server_close()


@pytest.fixture
def slow_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Map the ring's engine onto the sleeping fixture; returns the marker prefix."""
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "slow_engine.py").write_text(SLOW_ENGINE, encoding="utf-8")
    path = os.pathsep.join(filter(None, [str(modules), os.environ.get("PYTHONPATH")]))
    monkeypatch.setenv("PYTHONPATH", path)
    marker = tmp_path / "started"
    monkeypatch.setenv("SLOW_ENGINE_MARKER", str(marker))
    monkeypatch.setattr(
        engine_runtime, "engine_module_name", lambda name: "slow_engine" if name == "pyat" else None
    )
    return marker


def _body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": RING,
        "correctors": [CORRECTOR],
        "steps": {CORRECTOR: 1e-4},
        "kind": "orbit",
        "deadline_s": 60.0,
    }
    body.update(overrides)
    return body


def _post(url: str, body: Any, *, timeout: float = 120.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url + RESPONSE_MATRIX_PATH, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _started_pids(marker: Path, *, count: int = 1, within: float = 30.0) -> list[int]:
    """The pids of the fixture engine's started processes, one marker file each.

    Read from the marker's name, which carries the pid from the moment the file
    exists; its content arrives a write later, so a reader that sees the file
    first would find it empty.
    """
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        found = sorted(marker.parent.glob(marker.name + ".*"))
        if len(found) >= count:
            return [int(path.name.rpartition(".")[2]) for path in found]
        time.sleep(0.05)
    raise AssertionError(f"no fixture engine child started within {within}s")


def _gone(pid: int, *, within: float = 10.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


# ---------------------------------------------------------------------------
# The HTTP contract
# ---------------------------------------------------------------------------


class TestContract:
    def test_health_answers_200(self, ring: Path, serve: Any) -> None:
        running = serve(ring)
        with urllib.request.urlopen(running.url + HEALTH_PATH, timeout=10) as response:
            assert response.status == 200

    def test_an_unknown_path_is_404(self, ring: Path, serve: Any) -> None:
        running = serve(ring)
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(running.url + "/v1/nothing", timeout=10)
        assert caught.value.code == 404

    def test_a_solve_through_the_registry_answers_the_ring_matrix(
        self, ring: Path, serve: Any
    ) -> None:
        """The real engine the render names, resolved by the server alone."""
        running = serve(ring)

        status, reply = _post(running.url, _body())

        assert status == 200
        assert reply["timed_out"] is False
        line = reply["line"]
        assert line is not None, reply["stderr_tail"]
        assert line["columns"] == [CORRECTOR]
        assert len(line["matrix"]) == len(line["rows"]) > 0

    @pytest.mark.usefixtures("slow_engine")
    def test_the_request_names_no_module_and_a_module_it_names_is_ignored(
        self, ring: Path, serve: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SLOW_ENGINE_SLEEP", "0")
        running = serve(ring)

        status, reply = _post(running.url, _body(engine_module="os", render_root="/etc"))

        assert status == 200
        assert reply["line"]["rows"] == ["BPM_1:X"]

    def test_an_engine_this_image_does_not_register_is_a_request_refusal(
        self, ring: Path, serve: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_runtime, "engine_module_name", lambda name: None)
        running = serve(ring)

        status, reply = _post(running.url, _body())

        assert status == 200
        assert reply["line"]["cause"] == "request"
        assert "pyat" in reply["line"]["refused"]
        assert reply["timed_out"] is False

    def test_a_model_the_render_does_not_serve_is_a_request_refusal(
        self, ring: Path, serve: Any
    ) -> None:
        running = serve(ring)

        status, reply = _post(running.url, _body(model="NOPE"))

        assert status == 200
        assert reply["line"]["cause"] == "request"
        assert "NOPE" in reply["line"]["refused"]

    def test_a_render_without_a_view_is_a_facility_refusal(
        self, tmp_path: Path, serve: Any
    ) -> None:
        running = serve(tmp_path)

        status, reply = _post(running.url, _body())

        assert status == 200
        assert reply["line"]["cause"] == "facility"

    @pytest.mark.parametrize(
        "body",
        [
            [],
            _body(model=""),
            _body(correctors="COR"),
            _body(steps={CORRECTOR: "big"}),
            _body(steps={CORRECTOR: float("nan")}),
            _body(steps={CORRECTOR: float("inf")}),
            _body(steps={CORRECTOR: 10**400}),
            _body(deadline_s=0),
            _body(deadline_s=True),
            _body(deadline_s=1e9),
            {key: value for key, value in _body().items() if key != "deadline_s"},
        ],
        ids=[
            "not-object",
            "model",
            "correctors",
            "steps",
            "steps-nan",
            "steps-infinity",
            "steps-overflow",
            "deadline-zero",
            "deadline-bool",
            "deadline-over-ceiling",
            "no-deadline",
        ],
    )
    def test_a_malformed_body_is_400_naming_the_defect(
        self, ring: Path, serve: Any, body: Any
    ) -> None:
        running = serve(ring)

        status, reply = _post(running.url, body)

        assert status == 400
        assert reply["error"]

    @pytest.mark.parametrize("kind", ["trajectory", "tune"])
    def test_a_kind_a_pyorbit_model_does_not_serve_is_a_request_refusal(
        self, ring: Path, serve: Any, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        """The engine decides which kinds its model serves; the solver passes the kind on."""
        pytest.importorskip("osprey_pyorbit.engine")
        monkeypatch.setattr(
            engine_runtime,
            "engine_module_name",
            lambda name: "osprey_pyorbit.engine" if name == "pyat" else None,
        )
        running = serve(ring)

        status, reply = _post(running.url, _body(kind=kind))

        assert status == 200
        assert reply["timed_out"] is False
        line = reply["line"]
        assert line is not None, reply["stderr_tail"]
        assert line["cause"] == "request"
        assert repr(kind) in line["refused"]

    def test_the_kind_defaults_to_orbit(self) -> None:
        body = _body()
        del body["kind"]
        assert parse_request(body)["kind"] == "orbit"
        with pytest.raises(RequestError):
            parse_request(_body(deadline_s=float("inf")))

    def test_a_deadline_above_the_ceiling_is_refused_naming_it(self) -> None:
        assert parse_request(_body(deadline_s=30), max_deadline_s=30)["deadline_s"] == 30
        with pytest.raises(RequestError, match="at most 30 seconds"):
            parse_request(_body(deadline_s=30.5), max_deadline_s=30)

    def test_a_server_ceiling_is_applied_to_its_requests(self, ring: Path, serve: Any) -> None:
        running = serve(ring, max_deadline_s=5)

        status, reply = _post(running.url, _body(deadline_s=6))

        assert status == 400
        assert "at most 5 seconds" in reply["error"]

    def test_a_fault_in_the_solver_itself_is_a_500_naming_it(self, ring: Path, serve: Any) -> None:
        running = serve(ring, python=str(ring / "no-such-interpreter"))

        status, reply = _post(running.url, _body())

        assert status == 500
        assert "the model solver failed" in reply["error"]


# ---------------------------------------------------------------------------
# The children
# ---------------------------------------------------------------------------


class TestChildren:
    def test_a_solve_past_its_deadline_is_killed_and_answers_timed_out(
        self, ring: Path, serve: Any, slow_engine: Path
    ) -> None:
        running = serve(ring)
        started = time.monotonic()

        status, reply = _post(running.url, _body(deadline_s=1.5))

        assert status == 200
        assert reply["timed_out"] is True
        assert reply["line"] is None
        assert time.monotonic() - started < 20
        (pid,) = _started_pids(slow_engine)
        assert _gone(pid)

    def test_a_caller_hanging_up_kills_its_child(
        self, ring: Path, serve: Any, slow_engine: Path
    ) -> None:
        running = serve(ring)
        data = json.dumps(_body(deadline_s=120)).encode("utf-8")
        head = (
            f"POST {RESPONSE_MATRIX_PATH} HTTP/1.0\r\nHost: 127.0.0.1\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
        ).encode("ascii")
        with socket.create_connection(("127.0.0.1", running.port), timeout=10) as client:
            client.sendall(head + data)
            (pid,) = _started_pids(slow_engine)

        assert _gone(pid), "the child of a caller that hung up is still running"

    def test_children_are_bounded_and_a_waiting_request_spends_its_own_deadline(
        self, ring: Path, serve: Any, slow_engine: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SLOW_ENGINE_SLEEP", "3")
        running = serve(ring, max_children=1)
        first: dict[str, Any] = {}

        def solve_first() -> None:
            first["reply"] = _post(running.url, _body(deadline_s=60))

        thread = threading.Thread(target=solve_first)
        thread.start()
        _started_pids(slow_engine)

        started = time.monotonic()
        status, reply = _post(running.url, _body(deadline_s=0.5))
        waited = time.monotonic() - started
        thread.join(timeout=60)

        assert status == 200
        assert reply == {"line": None, "stderr_tail": "", "timed_out": True}
        assert waited < 2.5
        assert len(_started_pids(slow_engine)) == 1, "a second child ran beside the first"
        assert first["reply"][1]["line"]["rows"] == ["BPM_1:X"]

    @pytest.mark.parametrize("deadline_s", [1.5, 60.0], ids=["deadline", "normal-exit"])
    def test_a_process_the_child_started_dies_with_its_solve(
        self,
        ring: Path,
        serve: Any,
        slow_engine: Path,
        monkeypatch: pytest.MonkeyPatch,
        deadline_s: float,
    ) -> None:
        grandchild = slow_engine.parent / "grandchild"
        monkeypatch.setenv("SLOW_ENGINE_GRANDCHILD", str(grandchild))
        monkeypatch.setenv("SLOW_ENGINE_SLEEP", "3")
        running = serve(ring)

        status, reply = _post(running.url, _body(deadline_s=deadline_s))

        assert status == 200
        assert reply["timed_out"] is (deadline_s < 3)
        (sleeper,) = _started_pids(grandchild)
        assert _gone(sleeper), "a process the solve's child started outlived the solve"

    @pytest.mark.usefixtures("slow_engine")
    def test_a_child_that_crashes_answers_no_line_and_its_stderr_tail(
        self, ring: Path, serve: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SLOW_ENGINE_SLEEP", "not-a-number")
        running = serve(ring)

        status, reply = _post(running.url, _body())

        assert status == 200
        assert reply["line"] is None
        assert reply["timed_out"] is False
        assert "ValueError" in reply["stderr_tail"]


# ---------------------------------------------------------------------------
# The process entry point
# ---------------------------------------------------------------------------


def test_python_m_serves_and_prints_its_url(ring: Path) -> None:
    import subprocess

    process = subprocess.Popen(
        [
            sys.executable, "-m", "osprey.services.model_solver",
            "--port", "0", "--render-root", str(ring),
        ],
        stderr=subprocess.PIPE,
        text=True,
    )  # fmt: skip
    try:
        assert process.stderr is not None
        line = process.stderr.readline()
        assert line.startswith("model_solver listening on http://127.0.0.1:"), line
        url = line.split(" on ", 1)[1].strip()
        with urllib.request.urlopen(url + HEALTH_PATH, timeout=10) as response:
            assert response.status == 200
    finally:
        process.terminate()
        process.wait(timeout=10)
    assert process.returncode == 0


#: The entry point with the ring's engine mapped onto the sleeping fixture, as
#: the ``slow_engine`` fixture maps it in this process.
_MAIN_ON_SLOW_ENGINE = (
    "import sys\n"
    "from osprey_connectors.simulation import engine_runtime\n"
    "engine_runtime.engine_module_name = "
    "lambda name: 'slow_engine' if name == 'pyat' else None\n"
    "from osprey.services.model_solver.__main__ import main\n"
    "main(sys.argv[1:])\n"
)


def test_stopping_the_solver_mid_solve_kills_the_child(ring: Path, slow_engine: Path) -> None:
    import subprocess

    process = subprocess.Popen(
        [
            sys.executable, "-c", _MAIN_ON_SLOW_ENGINE,
            "--port", "0", "--render-root", str(ring),
        ],
        stderr=subprocess.PIPE,
        text=True,
    )  # fmt: skip
    try:
        assert process.stderr is not None
        url = process.stderr.readline().split(" on ", 1)[1].strip()
        threading.Thread(
            target=lambda: _quiet_post(url, _body(deadline_s=120)), daemon=True
        ).start()
        (pid,) = _started_pids(slow_engine)
    finally:
        process.terminate()
        process.wait(timeout=10)

    assert process.returncode == 0
    assert _gone(pid), "the child of a stopped solver is still running"


def _quiet_post(url: str, body: Any) -> None:
    with contextlib.suppress(OSError):
        _post(url, body, timeout=130)


# ---------------------------------------------------------------------------
# Endpoints, the render record and the port slot
# ---------------------------------------------------------------------------


class TestEndpoints:
    def test_the_slot_is_a_services_slot_moved_by_its_own_key(self) -> None:
        slot = SLOTS_BY_NAME[SERVICE_KEY]
        assert slot.tier == "services"
        assert slot.config_key == "services.model_solver.port"
        assert default_port(SERVICE_KEY) == 10085

    def test_nothing_is_reached_while_the_solver_is_not_deployed(self) -> None:
        assert model_solver_endpoints({"deployed_services": ["virtual_accelerator"]}) is None
        assert model_solver_endpoints({}) is None

    def test_a_deployed_solver_is_reached_by_compose_name_and_on_loopback(self) -> None:
        config = {"deployed_services": ["virtual_accelerator", SERVICE_KEY]}
        assert model_solver_endpoints(config) == {
            "docker_url": f"http://{COMPOSE_SERVICE}:10085",
            "host_url": "http://127.0.0.1:10085",
        }

    def test_the_port_follows_the_base_and_an_authored_port_wins(self) -> None:
        assert solver_port({"deployment": {"port_base": 20000}}) == 20085
        config = {
            "deployed_services": [SERVICE_KEY],
            "services": {SERVICE_KEY: {"port": 18123}},
        }
        assert model_solver_endpoints(config) == {
            "docker_url": "http://model-solver:18123",
            "host_url": "http://127.0.0.1:18123",
        }

    def test_the_render_record_names_the_solver_of_its_config(self, tmp_path: Path) -> None:
        from osprey.deployment import engine_image
        from osprey.deployment.engine_image import EngineImage, write_engine_record
        from osprey_connectors.simulation.engine_runtime import parse_inventory
        from osprey_facility.engine_packages import read_declaration
        from tests.cli.test_engine_build_wiring import _declaring_root
        from tests.deployment.test_engine_image import _inventory

        _, roots = _declaring_root(tmp_path)
        declaration = read_declaration(roots.machine)
        assert declaration is not None
        digest = engine_image._declared(declaration).digest
        image = EngineImage(
            "proj-va:latest", "prebuilt", parse_inventory(_inventory(digest=digest)), "docker"
        )
        deployed = {"deployed_services": ["virtual_accelerator", SERVICE_KEY]}

        write_engine_record(tmp_path, image, declaration, deployed)
        solver = json.loads((tmp_path / "engine-packages.json").read_text())["solver"]
        write_engine_record(tmp_path, image, declaration, {"deployed_services": []})
        absent = json.loads((tmp_path / "engine-packages.json").read_text())["solver"]

        assert solver == model_solver_endpoints(deployed)
        assert absent is None


# ---------------------------------------------------------------------------
# The build's injection
# ---------------------------------------------------------------------------


class TestInjection:
    @staticmethod
    def _project(tmp_path: Path, config: dict[str, Any]) -> Path:
        project = tmp_path / "project"
        project.mkdir()
        (project / "config.yml").write_text(json.dumps(config), encoding="utf-8")
        return project

    @staticmethod
    def _config(project: Path) -> dict[str, Any]:
        import yaml

        loaded: dict[str, Any] = yaml.safe_load((project / "config.yml").read_text())
        return loaded

    def test_a_declaring_deployment_serving_the_va_gets_the_solver(self, tmp_path: Path) -> None:
        from osprey.cli.build_injectors import _inject_model_solver

        project = self._project(tmp_path, {"deployed_services": ["virtual_accelerator"]})

        assert _inject_model_solver(project, declares_engines=True)

        config = self._config(project)
        assert config["deployed_services"] == ["virtual_accelerator", SERVICE_KEY]
        assert config["services"][SERVICE_KEY] == {
            "path": f"./services/{SERVICE_KEY}",
            "port": 10085,
        }
        assert (project / "services" / SERVICE_KEY / "docker-compose.yml.j2").is_file()

    def test_an_authored_port_is_kept(self, tmp_path: Path) -> None:
        from osprey.cli.build_injectors import _inject_model_solver

        project = self._project(
            tmp_path,
            {
                "deployed_services": ["virtual_accelerator"],
                "services": {SERVICE_KEY: {"port": 18123}},
            },
        )

        assert _inject_model_solver(project, declares_engines=True)
        assert self._config(project)["services"][SERVICE_KEY]["port"] == 18123

    @pytest.mark.parametrize(
        ("declares", "deployed"),
        [(False, ["virtual_accelerator"]), (True, []), (True, ["archive"])],
        ids=["nothing-declared", "nothing-deployed", "no-va"],
    )
    def test_otherwise_nothing_is_written(
        self, tmp_path: Path, declares: bool, deployed: list[str]
    ) -> None:
        from osprey.cli.build_injectors import _inject_model_solver

        project = self._project(tmp_path, {"deployed_services": deployed})
        before = (project / "config.yml").read_bytes()

        assert not _inject_model_solver(project, declares_engines=declares)
        assert (project / "config.yml").read_bytes() == before
        assert not (project / "services").exists()


# ---------------------------------------------------------------------------
# The compose template
# ---------------------------------------------------------------------------


class TestTemplate:
    @staticmethod
    def _render(**va: Any) -> str:
        from tests.templates.test_render_defaults_golden import (
            _default_context,
            _image_axes_unset,
            _probe_repo,
            _render_templates,
        )

        with _image_axes_unset(), _probe_repo() as repo_root:
            context = _default_context(repo_root)
            context["services"]["virtual_accelerator"] = dict(va)
            rendered = _render_templates(context, ["services/model_solver/docker-compose.yml.j2"])
        return rendered["model_solver.yml"]

    def test_it_runs_the_va_image_with_no_build_and_its_own_command(self) -> None:
        import yaml

        service = yaml.safe_load(self._render())["services"][COMPOSE_SERVICE]

        assert "build" not in service
        assert service["image"] == "${OSPREY_VA_IMAGE:-golden-project-va:local}"
        assert service["command"][:4] == ["python", "-u", "-m", "osprey.services.model_solver"]
        assert service["ports"] == ["127.0.0.1:10085:10085/tcp"]
        assert service["volumes"] == ["./build/data:/data:ro"]
        assert HEALTH_PATH in service["healthcheck"]["test"][1]

    def test_an_override_image_on_the_va_is_inherited(self) -> None:
        """The override render is the default golden with the image line alone changed."""
        golden_path = Path(__file__).parents[1] / "templates/render_defaults/model_solver.yml"
        golden = golden_path.read_text(encoding="utf-8")

        rendered = self._render(image="registry.example/site-va:7")

        expected = golden.replace(
            "image: ${OSPREY_VA_IMAGE:-golden-project-va:local}",
            "image: ${OSPREY_VA_IMAGE:-registry.example/site-va:7}",
        )
        assert expected != golden
        assert rendered == expected
