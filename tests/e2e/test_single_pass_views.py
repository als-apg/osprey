"""A deployment that mounts a single-pass machine shows what its simulator serves.

The machine is ``tests/fixtures/pyorbit_machine``, a short line on the declared
``pyorbit`` engine. The module lays it out as a machine repository the way a
deployment outside this repository carries one: PyORBIT3 fetched at the commit
the engine's package test image pins, checked against its sha256 and made a
git repository of its own at the release tag, and the engine wheel the
fixture's ``simulation/engines.yaml`` names, built from this checkout's
``packages/osprey-pyorbit``. A deployment of its own mounts that machine at
``vendor/machine`` through ``machine: vendor/machine/facility``, enables the
Lattice application, and is built and served by this checkout's ``osprey`` CLI.
Against the served stack:

* the Lattice backend's state lists the served single-pass model with exactly
  the two analyses a single-pass model offers, ``beam_profile`` and
  ``bpm_readings``, and both read ``ready``;
* each analysis's result answers within the 45 s a result request waits;
* the beam profile's abscissa is the model's served ``s`` waveform, read over
  the control-system connector, and its ends lie within 1e-6 m of the path's
  ends as the engine prepares the deck;
* each BPM row sits at the ``s`` of the device its channels are on;
* a BPM's phase advance is NaN exactly where its pair straddles — no upstream
  BPM on the path, an upstream BPM no monitor wires, or two BPMs reading at
  different frequencies — and finite everywhere else;
* no texture channel (a channel no model wires) is among the served
  quantities;
* the rendered guidance names every served channel, and the agent's
  ``CLAUDE.md`` names the model and the Lattice tools that read it;
* with the virtual accelerator stopped, both analyses answer ``unavailable``.

Every fact asserted is read from the mounted machine, its build or what the
stack serves. The module never skips: a missing container runtime, ``uv`` or
PyORBIT3 archive is a failure. It runs in the Deploy E2E job, which builds
images and so runs on same-repository pull requests only. The host-wide e2e
lock is the runner's to hold; this module takes only its own lock for the
fixed port block it serves on. Everything the module stood up -- containers,
the project's images and volumes -- is removed at its end, never by wildcard
or prune.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER
from osprey.interfaces.web_auth import OPERATOR_SECRET_ENV
from tests.e2e._deploy_support import (
    RUNTIME,
    env_value,
    find_osprey_console_script,
    format_failure,
    host_stack_lock,
    runtime_cli,
    wait_for_container_health,
)
from tests.e2e._volumes import remove_project_volumes

# The deployment holds placeholder keys and calls no model.
pytestmark = [pytest.mark.slow]

#: The deployment's project: containers, images and volumes are named by it;
#: deploy-e2e's cleanup step names it too.
PROJECT_NAME = "osprey-single-pass-views"
#: Where the deployment mounts the machine repository.
MOUNT = "vendor/machine"
#: A port block of its own: far from the demo's 5064, the engine lane's 22600
#: and the facility harness's 23600.
PORT_BASE = 24600
VA_PORT = PORT_BASE + 64
#: The archive the deployment names and never stands up: seeding it would
#: solve the model on the host, where the engine runtime is not installed.
ARCHIVER_PORT = PORT_BASE + 95
#: This module's own lock, for the fixed project name and port block.
LOCK = Path(tempfile.gettempdir()) / "osprey-single-pass-views.lock"

PLACEHOLDER_ENV = (
    "ALS_APG_API_KEY=placeholder-single-pass-views-no-model\n"
    "ANTHROPIC_API_KEY=placeholder-single-pass-views-no-model\n"
    "CBORG_API_KEY=placeholder-single-pass-views-no-model\n"
)

#: A cold build compiles the engine runtime inside the image.
BUILD_TIMEOUT_S = 3 * 3600
UP_TIMEOUT_S = 1800
SERVE_TIMEOUT_S = 600.0
APP_HEALTH_TIMEOUT_S = 300.0
READ_TIMEOUT_S = 30.0
FETCH_TIMEOUT_S = 300.0
WHEEL_TIMEOUT_S = 900
#: The longest a result request waits for a running analysis.
RESULT_BOUND_S = 45.0
#: How long the backend may take to see the stopped simulator.
UNAVAILABLE_TIMEOUT_S = 60.0

#: The analyses a single-pass model offers, and only those.
SINGLE_PASS_ANALYSES = ("beam_profile", "bpm_readings")
#: How close the profile's ends lie to the path's ends, in m.
PATH_END_TOLERANCE_M = 1e-6

ENGINE_GROUP = "osprey_connectors.simulation.engines"

_REPO_ROOT = Path(__file__).resolve().parents[2]
#: The machine the deployment mounts.
FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "pyorbit_machine"
#: The Lattice application OSPREY ships; ``osprey init --set 'apps.lattice={}'``
#: copies it into a deployment's ``apps/lattice/``, and so does this module.
LATTICE_APP = _REPO_ROOT / "src" / "osprey" / "profiles" / "presets" / "apps" / "lattice"
#: The one source of the PyORBIT3 pin: commit, archive sha256 and release tag.
PYORBIT_IMAGE_FILE = (
    _REPO_ROOT / "packages" / "osprey-pyorbit" / "tests" / "image" / "Containerfile"
)
#: Where the fixture's engines.yaml expects PyORBIT3's source and the engine wheel.
PYORBIT3_DIR = "engines/pyorbit3"
WHEELS_DIR = "wheels"
#: The engine wheel's version, as the fixture's engines.yaml names it.
ENGINE_WHEEL_VERSION = "0.0.0"

IDENTITY = """\
code: sp
name: Single-Pass Views Machine
description: A short line on the declared PyORBIT3 engine, mounted by the single-pass views lane.
"""


# -- the machine ---------------------------------------------------------------------------


def _git(*args: str, cwd: Path | None = None) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def _commit(repository: Path, message: str) -> None:
    _git("add", "-A", cwd=repository)
    _git(
        "-c",
        "user.email=e2e@example.invalid",
        "-c",
        "user.name=e2e",
        "commit",
        "-qm",
        message,
        cwd=repository,
    )


def _pyorbit_pin(name: str) -> str:
    prefix = f"ARG {name}="
    for line in PYORBIT_IMAGE_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            return line.removeprefix(prefix).strip()
    raise AssertionError(f"{PYORBIT_IMAGE_FILE} pins no {name}")


def _fetch_pyorbit3(into: Path, scratch: Path) -> None:
    """PyORBIT3 at the pinned commit into *into*, a repository of its own at the release tag.

    The build reads PyORBIT3's version from that repository's own describe, as
    it would from a submodule.
    """
    commit = _pyorbit_pin("PYORBIT_COMMIT")
    url = f"https://github.com/PyORBIT-Collaboration/PyORBIT3/archive/{commit}.tar.gz"
    archive = scratch / f"pyorbit3-{commit}.tar.gz"
    failures: list[str] = []
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response:
                archive.write_bytes(response.read())
            break
        except OSError as error:
            failures.append(str(error))
    else:
        raise AssertionError(f"PyORBIT3 {commit} could not be fetched from {url}: {failures}")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    pinned = _pyorbit_pin("PYORBIT_SHA256")
    assert digest == pinned, f"the PyORBIT3 archive's sha256 is {digest}, pinned {pinned}"
    unpacked = scratch / "pyorbit3-src"
    with tarfile.open(archive) as tar:
        tar.extractall(unpacked, filter="data")
    into.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(unpacked / f"PyORBIT3-{commit}"), into)
    _git("init", "-q", cwd=into)
    _commit(into, f"PyORBIT3 {commit}")
    _git("tag", _pyorbit_pin("PYORBIT_VERSION"), cwd=into)


def _build_engine_wheel(into: Path, scratch: Path) -> None:
    """The engine wheel the fixture's engines.yaml names, built from this checkout."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.fail("building the engine wheel needs uv on PATH")
    log = scratch / "engine-wheel.log"
    with log.open("w", encoding="utf-8") as sink:
        done = subprocess.run(
            [uv, "build", "--package", "osprey-pyorbit", "--wheel", "-o", str(into)],
            cwd=_REPO_ROOT,
            stdout=sink,
            stderr=subprocess.STDOUT,
            timeout=WHEEL_TIMEOUT_S,
            check=False,
            env={**os.environ, "SETUPTOOLS_SCM_PRETEND_VERSION": ENGINE_WHEEL_VERSION},
        )
    tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
    assert done.returncode == 0, f"the engine wheel did not build:\n{tail}"
    wheel = into / f"osprey_pyorbit-{ENGINE_WHEEL_VERSION}-py3-none-any.whl"
    assert wheel.is_file(), f"no {wheel.name} among {sorted(p.name for p in into.iterdir())}"


def _lay_out_machine(machine: Path, scratch: Path) -> None:
    """The fixture as a machine repository, with PyORBIT3 and the engine wheel in place."""
    facility = machine / "facility"
    shutil.copytree(FIXTURE, facility)
    (facility / "identity.yaml").write_text(IDENTITY, encoding="utf-8")
    _fetch_pyorbit3(facility / PYORBIT3_DIR, scratch)
    _build_engine_wheel(facility / WHEELS_DIR, scratch)
    _git("init", "-q", cwd=machine)
    # PyORBIT3 enters the machine as a nested repository, the way a submodule does.
    _commit(machine, "the single-pass machine")
    _git("tag", "v1.0.0", cwd=machine)


# -- the stack ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stack:
    """The served deployment and what its build rendered."""

    path: Path
    machine: Path

    @property
    def build(self) -> Path:
        return self.path / "build"

    @property
    def va_container(self) -> str:
        return f"{PROJECT_NAME}-virtual-accelerator"

    @property
    def app_container(self) -> str:
        return f"{PROJECT_NAME}-lattice"


def _profile() -> dict[str, Any]:
    return {
        "extends": "hello-world",
        "name": "Single-pass views",
        "project_name": PROJECT_NAME,
        "port_base": PORT_BASE,
        "machine": f"{MOUNT}/facility",
        "virtual_accelerator": {"port": VA_PORT},
        "config": {
            "control_system.connector.virtual_accelerator.serving": "container",
            "archiver.type": "epics_archiver",
            "archiver.settings.url": f"http://localhost:{ARCHIVER_PORT}",
        },
        "apps": {"lattice": {}},
    }


def _osprey(cli: Path, path: Path, log: str, *args: str, timeout: int) -> None:
    spool = path / "var" / "e2e"
    spool.mkdir(parents=True, exist_ok=True)
    out = spool / log
    with out.open("w", encoding="utf-8") as sink:
        done = subprocess.run(
            [str(cli), *args],
            cwd=path,
            stdout=sink,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
            env={**os.environ, "CLAUDECODE": "", "CONTAINER_RUNTIME": RUNTIME},
        )
    if done.returncode != 0:
        tail = "\n".join(out.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
        raise AssertionError(f"osprey {' '.join(args)} exited {done.returncode}:\n{tail}")


def _teardown(cli: Path, path: Path) -> None:
    subprocess.run(
        [str(cli), "down"],
        cwd=path,
        capture_output=True,
        timeout=600,
        check=False,
        env={**os.environ, "CLAUDECODE": "", "CONTAINER_RUNTIME": RUNTIME},
    )
    listed = runtime_cli("images", "--format", "{{.Repository}}:{{.Tag}}").stdout.split()
    images = [
        image
        for image in listed
        if (repository := image.rsplit(":", 1)[0]) == PROJECT_NAME
        or repository.startswith(f"{PROJECT_NAME}-")
    ]
    if images:
        runtime_cli("image", "rm", "-f", *images, timeout=300)
    remove_project_volumes(PROJECT_NAME, runtime=RUNTIME)


def _va_state(stack: Stack) -> str:
    done = runtime_cli("exec", stack.va_container, "cat", "/run/osprey-va/health.json")
    if done.returncode != 0:
        return ""
    try:
        return str(json.loads(done.stdout).get("state", ""))
    except json.JSONDecodeError:
        return ""


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    """The mounting deployment, built and served; torn down at the module's end."""
    if shutil.which(RUNTIME) is None or runtime_cli("info", timeout=60).returncode != 0:
        pytest.fail(f"the container runtime {RUNTIME!r} is not answering")
    cli = find_osprey_console_script()
    scratch = tmp_path_factory.mktemp("single-pass")
    path = scratch / PROJECT_NAME
    (path / "facility").mkdir(parents=True)
    (path / "facility" / ".gitkeep").write_text("", encoding="utf-8")
    shutil.copytree(
        LATTICE_APP,
        path / "apps" / "lattice",
        ignore=shutil.ignore_patterns("__pycache__", "*.py[co]", "node_modules"),
    )
    (path / "profile.yml").write_text(yaml.safe_dump(_profile(), sort_keys=False), encoding="utf-8")
    (path / ".gitignore").write_text(f"{MOUNT}/\nvar/\n", encoding="utf-8")
    _git("init", "-q", cwd=path)
    _git("add", "-A", cwd=path)
    _git(
        "-c",
        "user.email=e2e@example.invalid",
        "-c",
        "user.name=e2e",
        "commit",
        "-qm",
        "the deployment",
        cwd=path,
    )
    _lay_out_machine(path / MOUNT, scratch)
    (path / ".env").write_text(PLACEHOLDER_ENV, encoding="utf-8")
    stood = Stack(path=path, machine=path / MOUNT)
    with host_stack_lock(LOCK):
        try:
            _osprey(
                cli,
                path,
                "build.log",
                "build",
                "--repo",
                str(path),
                "--skip-deps",
                "--skip-lifecycle",
                "--dev",
                timeout=BUILD_TIMEOUT_S,
            )
            _osprey(cli, path, "up.log", "up", "-d", "--dev", timeout=UP_TIMEOUT_S)
            deadline = time.monotonic() + SERVE_TIMEOUT_S
            while (state := _va_state(stood)) not in ("serving", "degraded"):
                if time.monotonic() > deadline:
                    logs = runtime_cli("logs", "--tail", "40", stood.va_container)
                    raise AssertionError(
                        f"{stood.va_container} did not serve within {SERVE_TIMEOUT_S:.0f} s "
                        f"(health {state!r}):\n{logs.stdout}{logs.stderr}"
                    )
                time.sleep(2.0)
            wait_for_container_health(stood.app_container, APP_HEALTH_TIMEOUT_S)
            yield stood
        finally:
            _teardown(cli, path)


# -- reads -------------------------------------------------------------------------------------

_BACKEND_GET = """
import json, os, sys, time, urllib.error, urllib.parse, urllib.request
route, params = sys.argv[1], json.loads(sys.argv[2])
port = os.environ["OSPREY_APP_PORT"]
url = f"http://127.0.0.1:{port}{route}?{urllib.parse.urlencode(params)}"
request = urllib.request.Request(
    url, headers={sys.argv[4]: os.environ[sys.argv[3]]}
)
start = time.monotonic()
try:
    with urllib.request.urlopen(request, timeout=120) as response:
        status, body = response.status, response.read().decode()
except urllib.error.HTTPError as error:
    status, body = error.code, error.read().decode()
print(json.dumps({"status": status, "elapsed": time.monotonic() - start, "body": body}))
"""


def _backend(stack: Stack, route: str, **params: Any) -> tuple[dict[str, Any], float]:
    """GET one Lattice backend route inside its container: the answer and its seconds.

    The call presents the operator secret ``osprey up`` minted into the
    deployment's ``.env``, handed to the call through its environment.
    """
    done = subprocess.run(
        [
            RUNTIME,
            "exec",
            "-e",
            OPERATOR_SECRET_ENV,
            stack.app_container,
            "python",
            "-c",
            _BACKEND_GET,
            route,
            json.dumps({key: value for key, value in params.items() if value is not None}),
            OPERATOR_SECRET_ENV,
            OPERATOR_SECRET_HEADER,
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env={**os.environ, OPERATOR_SECRET_ENV: env_value(stack.path, OPERATOR_SECRET_ENV)},
    )
    assert done.returncode == 0, format_failure(f"GET {route}", done)
    reply = json.loads(done.stdout.strip().splitlines()[-1])
    assert reply["status"] == 200, (
        f"GET {route} {params} answered {reply['status']}: {reply['body']}"
    )
    return json.loads(reply["body"]), float(reply["elapsed"])


_CONNECTOR_READ = """
import asyncio, json, os, sys
from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors

async def read(payload):
    register_builtin_connectors()
    connector = await ConnectorFactory.create_control_system_connector(
        payload["section"], control_target="va"
    )
    try:
        reading = await connector.read_channel(payload["address"], timeout=payload["timeout"])
        value = reading.value
        return value.tolist() if hasattr(value, "tolist") else value
    finally:
        await connector.disconnect()

value = asyncio.run(read(json.load(sys.stdin)))
sys.stdout.write("\\nE2E_READ " + json.dumps(value) + "\\n")
sys.stdout.flush()
os._exit(0)
"""


def _read_channel(address: str) -> Any:
    """Read one served channel from the host, through the control-system connector."""
    gateway = {"address": "127.0.0.1", "port": VA_PORT, "use_name_server": True}
    section = {
        "type": "virtual_accelerator",
        "connector": {
            "virtual_accelerator": {"gateways": {"read_only": gateway, "write_access": gateway}}
        },
    }
    done = subprocess.run(
        [sys.executable, "-P", "-c", _CONNECTOR_READ],
        input=json.dumps({"section": section, "address": address, "timeout": READ_TIMEOUT_S}),
        capture_output=True,
        text=True,
        timeout=READ_TIMEOUT_S * 4,
        check=False,
    )
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("E2E_READ "):
            return json.loads(line.removeprefix("E2E_READ "))
    raise AssertionError(
        f"the connector read of {address} failed: {(done.stdout + done.stderr)[-800:]}"
    )


def _not_a_number(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


# -- facts of the mounted machine ----------------------------------------------------------------


@dataclass(frozen=True)
class Machine:
    """What the build says about the served single-pass model."""

    name: str
    record: Mapping[str, Any]
    served: list[Mapping[str, Any]]
    channels: frozenset[str]

    @property
    def wired(self) -> dict[str, str | None]:
        """Each address the model wires, with the deck element it names."""
        from osprey_connectors.simulation.engines import record_addresses

        return {
            address: record.get("element")
            for record in self.record.get("wiring") or ()
            for address in record_addresses(record)
        }

    def addresses(self, *quantities: str) -> dict[str, Mapping[str, Any]]:
        return {
            str(entry["address"]): entry for entry in self.served if entry["quantity"] in quantities
        }


def _machine(stack: Stack) -> Machine:
    from osprey_facility import FACILITY_FILE
    from osprey_facility.records import FacilityRecords

    facts = json.loads((stack.build / "data" / "facility_facts.json").read_text(encoding="utf-8"))
    single_pass = [
        model["name"]
        for model in facts["models"]
        if model["simulated"] and model["periodic"] is False
    ]
    assert len(single_pass) == 1, f"the build serves single-pass models {single_pass}, not one"
    name = single_pass[0]
    records = FacilityRecords.from_file(stack.build / FACILITY_FILE)
    record = next(model for model in records.of_kind("model") if model["name"] == name)
    channels = frozenset(str(channel["id"]) for channel in records.of_kind("channel"))
    served = facts["served_quantities"].get(name) or []
    assert served, f"the build's facts serve no quantity of {name}"
    return Machine(name=name, record=record, served=served, channels=channels)


def _path_ends(stack: Stack, machine: Machine) -> tuple[float, float]:
    """The path's first and last deck s, as the model's engine prepares its deck."""
    engine = entry_points(group=ENGINE_GROUP)[str(machine.record["engine"])].load()
    deck = stack.machine / "facility" / str(machine.record["deck"])
    prepared = engine.prepare(deck, machine.record.get("settings") or {}, model=machine.name)
    return float(prepared.s_start), float(prepared.length_m)


def _straddling(stack: Stack, machine: Machine) -> dict[str, bool]:
    """For each monitored BPM element: whether its pair with the BPM upstream straddles.

    A pair straddles when the BPM is the path's first, when the BPM upstream of
    it is wired by no monitor, or when the two read at different frequencies
    (or either at none).
    """
    from osprey_pyorbit.deck import read_deck

    engine = entry_points(group=ENGINE_GROUP)[str(machine.record["engine"])].load()
    deck_path = stack.machine / "facility" / str(machine.record["deck"])
    prepared = engine.prepare(deck_path, machine.record.get("settings") or {}, model=machine.name)
    deck = read_deck(deck_path)
    path = sorted(deck.resolve_path(prepared.path), key=lambda element: element.s)
    bpms = [element for element in path if element.kind == "bpm"]
    frequency = {element.id: float(element.frequency or 0.0) for element in bpms}
    wired = machine.wired
    monitored = {
        wired[address]
        for address in machine.addresses("bpm_x", "bpm_y", "bpm_phase", "bpm_phase_advance")
    }
    order = [element.id for element in bpms]
    straddles: dict[str, bool] = {}
    for element in monitored:
        position = order.index(element)
        upstream = order[position - 1] if position > 0 else None
        straddles[element] = (
            upstream is None
            or upstream not in monitored
            or not frequency[element]
            or frequency[upstream] != frequency[element]
        )
    return straddles


# -- the checks --------------------------------------------------------------------------------


def test_a_mounted_single_pass_machine_shows_what_it_serves(stack: Stack) -> None:
    machine = _machine(stack)

    # The state: the model and its two analyses, both ready.
    state, _ = _backend(stack, "/api/state", model=machine.name)
    assert state.get("error") is None, state
    described = next((m for m in state["models"] if m["name"] == machine.name), None)
    assert described is not None, f"the state lists no {machine.name}: {state['models']}"
    assert sorted(described["analyses"]) == sorted(SINGLE_PASS_ANALYSES), described
    assert described["served"] is True, described
    for analysis in SINGLE_PASS_ANALYSES:
        assert state["results"][analysis]["status"] == "ready", state["results"][analysis]

    # Each result answers within the bound.
    results = {}
    for analysis in SINGLE_PASS_ANALYSES:
        result, elapsed = _backend(
            stack, "/api/result", analysis=analysis, model=machine.name, wait_s=RESULT_BOUND_S
        )
        assert elapsed <= RESULT_BOUND_S, f"{analysis} answered in {elapsed:.1f} s"
        assert result["status"] == "ready", result
        results[analysis] = result

    # The profile's abscissa is the served s, its ends the path's ends.
    s_address = next(iter(machine.addresses("s")))
    served_s = [float(value) for value in _read_channel(s_address)]
    profile = results["beam_profile"]["tables"]["profile"]["columns"]
    assert profile["s"] == pytest.approx(served_s, rel=0, abs=1e-12)
    start, end = _path_ends(stack, machine)
    assert abs(profile["s"][0] - start) <= PATH_END_TOLERANCE_M, (profile["s"][0], start)
    assert abs(profile["s"][-1] - end) <= PATH_END_TOLERANCE_M, (profile["s"][-1], end)
    lengths = {column: len(values) for column, values in profile.items()}
    assert len(set(lengths.values())) == 1, lengths

    # Each BPM sits at its device's s.
    bpms = results["bpm_readings"]["tables"]["bpms"]["columns"]
    wired = machine.wired
    device_s: dict[str, float] = {}
    for address, entry in machine.addresses("bpm_x", "bpm_y", "bpm_phase_advance").items():
        device_s.setdefault(str(wired[address]), float(entry["s"]))
    assert sorted(bpms["bpm"]) == sorted(device_s), (bpms["bpm"], sorted(device_s))
    for bpm, s in zip(bpms["bpm"], bpms["s"], strict=True):
        assert s == pytest.approx(device_s[bpm], rel=0, abs=1e-9), (bpm, s, device_s[bpm])
    assert bpms["s"] == sorted(bpms["s"]), "the BPM rows are not in path order"

    # Straddling pairs are NaN, every other pair finite.
    straddles = _straddling(stack, machine)
    advances = dict(zip(bpms["bpm"], bpms["phase_advance_deg"], strict=True))
    nan_rows = sorted(bpm for bpm, value in advances.items() if _not_a_number(value))
    expected = sorted(bpm for bpm in advances if straddles[bpm])
    assert nan_rows == expected, f"NaN at {nan_rows}, straddling pairs at {expected}"
    assert len(expected) > 1, f"only {expected} straddle: the frequency change is not exercised"
    for bpm, value in advances.items():
        if not straddles[bpm]:
            assert isinstance(value, float) and math.isfinite(value), (bpm, value)
    for column in ("x_m", "y_m"):
        assert all(isinstance(v, float) and math.isfinite(v) for v in bpms[column]), column

    # No texture channel is among the served quantities.
    texture = machine.channels - set(wired)
    assert texture, "the facility serves no texture channel: the check is vacuous"
    served_addresses = {str(entry["address"]) for entry in machine.served}
    assert served_addresses <= set(wired), sorted(served_addresses - set(wired))
    assert not served_addresses & texture, sorted(served_addresses & texture)

    # The rendered guidance names every served channel.
    page = next(stack.build.rglob("facility_facts.md")).read_text(encoding="utf-8")
    assert f"### Served quantities of `{machine.name}`" in page
    for entry in machine.served:
        row = f"| {entry['quantity']} | `{entry['address']}` |"
        assert row in page, f"the facts page has no row {row!r}"
    for address in texture:
        assert f"`{address}` |" not in page.split(f"### Served quantities of `{machine.name}`")[1]
    manifest = yaml.safe_load((LATTICE_APP / "app.yml").read_text(encoding="utf-8"))
    lattice_tools = [f"mcp__{manifest['name']}__{tool}" for tool in manifest["tools"]["read"]]
    guides = [
        text
        for found in stack.build.rglob("CLAUDE.md")
        if "what a served single-pass model serves" in (text := found.read_text(encoding="utf-8"))
    ]
    assert guides, "no rendered CLAUDE.md carries the served single-pass models rule"
    for guide in guides:
        assert f"`{machine.name}`" in guide
        assert "data/facility_facts.md" in guide
        for tool in lattice_tools:
            assert f"`{tool}`" in guide, f"the guidance does not name the Lattice tool {tool}"

    # With the simulator stopped, both analyses answer unavailable.
    stopped = runtime_cli("stop", stack.va_container, timeout=120)
    assert stopped.returncode == 0, format_failure("stopping the simulator", stopped)
    deadline = time.monotonic() + UNAVAILABLE_TIMEOUT_S
    while True:
        state, _ = _backend(stack, "/api/state", model=machine.name)
        statuses = {a: state["results"][a]["status"] for a in SINGLE_PASS_ANALYSES}
        if set(statuses.values()) == {"unavailable"}:
            break
        assert time.monotonic() < deadline, f"with the simulator stopped: {statuses}"
        time.sleep(2.0)
    for analysis in SINGLE_PASS_ANALYSES:
        result, elapsed = _backend(
            stack, "/api/result", analysis=analysis, model=machine.name, wait_s=RESULT_BOUND_S
        )
        assert result["status"] == "unavailable", result
        assert result.get("reason"), result
        assert elapsed <= RESULT_BOUND_S, f"{analysis} answered in {elapsed:.1f} s"
