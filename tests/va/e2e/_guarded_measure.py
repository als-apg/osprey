"""A built deployment whose measurements reach a served machine the way a session's do.

Three live lanes drive ``pyaml_measure`` against a container: the guarded-run
cases, check B and the chain. Each needs the same pieces, kept here once:

* **The deployment.** A real ``osprey init`` and ``osprey build`` of a repo
  whose only control target is the virtual accelerator on loopback, whose
  write tier is stated (``asked`` for a deployment whose governed tools ask,
  ``allowed`` for one that asks nobody), whose default set -- the built-in
  ``still`` scenario -- is activated in its state directory as ``osprey up`` activates it. The connector table is
  stated whole, so no block of the preset's that names another machine
  survives into the render: every target the render configures resolves to the
  simulator (:func:`only_simulated_targets`).
* **The container.** One per deployment, over the build's own data root and
  the deployment's state directory, published on the Channel Access and pvAccess ports the build was given.
* **A session's environment.** The rendered config, an agent-data root and a
  posture session, set the way a session child carries them; the hook, the
  tool and the sandbox the tool spawns all resolve from them.
* **The approval hook.** The build's own rendered ``osprey_approval.py`` run as
  the harness runs it, on a PreToolUse payload, for every governed call: at
  ``asked`` it answers ``ask`` and a person's yes is assumed; at ``allowed`` it
  answers ``allow`` and files a ``write_switch`` stamp itself. Either way the
  tool is handed the input the hook rewrote, under the same tool-use id, which
  is how the executor finds the stamp the hook left.

Every Channel Access read here runs in a subprocess that leaves through
``os._exit``, for the reasons the directory conftest gives; this process
never becomes a Channel Access client. The executor sandbox is a subprocess
too, so the tool can be called in this process.
"""

from __future__ import annotations

import asyncio
import json
import os
import select
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml

from osprey import repo_layout
from osprey.audit.posture import OSPREY_AGENT_DATA_ROOT
from tests.va.e2e import conftest as e2e_conftest

REPO_ROOT = Path(__file__).resolve().parents[3]

#: The source trees a sandbox imports, stated rather than inherited.
REPO_PATHS = (str(REPO_ROOT / "src"), str(REPO_ROOT / "packages" / "osprey-connectors" / "src"))

#: The image every container here serves from.
IMAGE = e2e_conftest.IMAGE

#: A local run on Apple Silicon is emulated.
BOOT_TIMEOUT_S = 240.0

#: Bound on one Channel Access subprocess.
CA_CHILD_TIMEOUT_S = 120.0

#: The sandbox deadline every measurement runs under: a facility-scale orbit
#: response on an emulated container reads every monitor at every step.
EXECUTION_TIMEOUT_S = 900

#: The prefix of the one line a Channel Access child reports on.
REPORT_MARK = "REPORT "

#: The guarded-run directory of the deployment's one target.
VA_TARGET = "va"

#: The approval hook the build renders, relative to the render root.
APPROVAL_HOOK = Path(".claude") / "hooks" / "osprey_approval.py"

#: The scenario every deployment here starts in.
STILL = "still"

#: A write position: the tier a build states, and the switch a session sets.
#: ``asked`` puts every governed call to a person; ``allowed`` asks nobody.
Position = Literal["asked", "allowed"]


# ---------------------------------------------------------------------------
# The deployment
# ---------------------------------------------------------------------------


#: Where a build's port is drawn from: below every common ephemeral range
#: (Linux from 32768, macOS from 49152), so an outgoing connection the host
#: opens while the build runs does not take the port the build named.
PORT_RANGE = (20000, 30000)

#: How many ports a deployment tries before giving up on publishing one.
PUBLISH_ATTEMPTS = 3


def reserve_port() -> int:
    """A host port free at reservation time, for the build to name before the boot."""
    import random

    for _ in range(200):
        port = random.randrange(*PORT_RANGE)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port in {PORT_RANGE}")


def isolation_settings(port: int, pva_port: int, probe: str, *, approval: bool) -> list[str]:
    """The ``osprey set`` arguments of a deployment whose one machine is the simulator.

    The connector table is stated whole, so every block the preset carried is
    replaced by one ``virtual_accelerator`` block on ``127.0.0.1:<port>``,
    and the stand-in is switched off. The write tier is not among them:
    ``osprey set`` cannot raise it, so :func:`build` states it in the profile. The build names both of
    instance 1's protocol ports, Channel Access ``port`` and pvAccess
    ``pva_port``, which sit outside the deployment's port block, so two
    deployments on one host collide on neither. The approval block is
    stated, never left to a default, for the tools the write switch does not
    govern: ``approval`` false asks nobody about them, true asks about every
    one. Whether a governed tool (``pyaml_measure``, ``execute``) asks is not
    the approval block's to say -- it is the write position, which the build
    states as the tier (:func:`build`) and a session sets as its switch
    (:func:`acting_in`).

    The preset's server fleet is switched off (``channel_directory.fleet``
    nulled): nothing here reads it, and its refresh period must be at least
    twice the longest read bound of a target it refreshes, which this
    connector's ``timeout_s`` raises past the preset's period.
    """
    gateway = {"address": "127.0.0.1", "port": port, "use_name_server": True}
    connector = {
        "virtual_accelerator": {
            "gateways": {"read_only": gateway, "write_access": gateway},
            "probe_channel": probe,
            "timeout_s": 30.0,
        }
    }
    return [
        "connector=virtual_accelerator",
        f"config.control_system.connector={json.dumps(connector)}",
        f"virtual_accelerator.port={port}",
        f"virtual_accelerator.pva_port={pva_port}",
        "virtual_accelerator.live_standin=null",
        "config.channel_directory.fleet=null",
        f"config.simulation.default_scenarios=[{STILL}]",
        f"config.approval.enabled={'true' if approval else 'false'}",
        "config.approval.default_policy=always",
        f"config.python_executor.execution_timeout_seconds={EXECUTION_TIMEOUT_S}",
    ]


def osprey(*args: str) -> str:
    """Run one ``osprey`` verb in this process and insist it succeeded; its output."""
    from click.testing import CliRunner

    from osprey.cli.main import cli

    result = CliRunner().invoke(cli, list(args), catch_exceptions=False)
    assert result.exit_code == 0, f"osprey {' '.join(args)} failed:\n{result.output}"
    return result.output


def set_measurement(repo: Path, model: str, **changes: Any) -> None:
    """Edit one model's measurement file in the deployment, as an operator does."""
    path = (
        repo / repo_layout.entry("facility").path / "simulation" / "measurement" / f"{model}.yaml"
    )
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    document.update(changes)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def state_tier(repo: Path, tier: Position) -> None:
    """State ``control_system.writes: <tier>`` in the repo's profile, as a deployer does.

    ``osprey set`` only ever lowers the write ceiling, so raising it is an edit to
    the profile's ``config:`` block, which the build then renders. Any other
    spelling of the leaf already there is removed, so the profile states it once.
    """
    from osprey_connectors.types import WRITES_KEY

    path = repo / "profile.yml"
    profile = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config = profile.get("config")
    if not isinstance(config, dict):
        config = {}
    section, leaf = WRITES_KEY.split(".", 1)
    nested = config.get(section)
    if isinstance(nested, dict):
        nested.pop(leaf, None)
        if not nested:
            del config[section]
    config[WRITES_KEY] = tier
    profile["config"] = config
    path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")


def build(repo: Path, settings: Sequence[str], *, writes: Position = "asked") -> None:
    """Apply ``settings`` to ``repo``, state its write tier ``writes``, and build it."""
    osprey("set", "--repo", str(repo), *settings)
    state_tier(repo, writes)
    osprey("build", "--repo", str(repo), "--skip-deps", "--skip-lifecycle")


@dataclass(frozen=True)
class Deployment:
    """One built repo and the ports its machine is served on.

    Attributes:
        repo: The deployment repo.
        port: The host port the container publishes and the build names.
        pva_port: The pvAccess port the container publishes, which serves the
            model RPC; ``None`` for a deployment served without one here.
    """

    repo: Path
    port: int
    pva_port: int | None = None

    @property
    def build_dir(self) -> Path:
        """The render root: the directory the agent runs in."""
        return self.repo / "build"

    @property
    def config_path(self) -> Path:
        """The rendered ``config.yml``."""
        return self.build_dir / "config.yml"

    @property
    def data_root(self) -> Path:
        """The render's data root, which the container mounts."""
        return self.build_dir / "data"

    @property
    def config(self) -> dict[str, Any]:
        """The rendered config, parsed."""
        document: dict[str, Any] = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        return document

    def lock(self, target: str = VA_TARGET) -> Path:
        """The run lock of ``target``: deployment-wide, under the repo's state zone."""
        from osprey_connectors.run_lock import GUARDED_RUN_DIR, LOCK_FILE_NAME

        return self.repo / "var" / GUARDED_RUN_DIR / target / LOCK_FILE_NAME

    def view(self) -> Any:
        """The simulator view the container serves."""
        from osprey_connectors.simulation.view import VIEW_RELPATH, SimulatorView

        return SimulatorView.open(self.data_root / VIEW_RELPATH.name)

    def pyaml_view(self, model: str) -> Path:
        """The pyAML configuration the build wrote for ``model``."""
        return self.data_root / "pyaml" / model / "configuration.yaml"

    @property
    def state_dir(self) -> Path:
        """The simulation state directory: the active set the container serves."""
        from osprey_connectors.workspace import resolve_simulation_state_dir

        return resolve_simulation_state_dir(self.config, self.repo)

    def active_scenarios(self) -> list[str]:
        """The scenarios the container serves, as the state directory records them."""
        from osprey_connectors.simulation.state import read_active_state

        names, _anchor = read_active_state(self.state_dir)
        return [str(name) for name in names]

    def activate_default_scenarios(self) -> None:
        """Activate the profile's default set, as ``osprey up`` does on a first start."""
        from osprey.simulation.apply import activate_default_scenarios

        activate_default_scenarios(self.config, self.repo)
        assert self.active_scenarios(), "the build activated no scenario"
        readable_by_anyone(self.state_dir)


def readable_by_anyone(root: Path) -> None:
    """Open ``root``'s tree to the container's user, which is not this process's."""
    for directory, _subdirs, files in os.walk(root):
        Path(directory).chmod(0o755)
        for name in files:
            (Path(directory) / name).chmod(0o644)


def only_simulated_targets(config: Mapping[str, Any]) -> list[str]:
    """Every target the render configures that is not the simulator; empty when none is.

    A write reaches hardware only through a target that resolves to a real
    control system, so a render with none of them records zero hardware writes
    by construction.
    """
    from osprey_connectors.types import configured_targets, resolve_target

    section = config.get("control_system") or {}
    found: list[str] = []
    for target in configured_targets(section):
        kind = resolve_target(section, target)
        if kind != "virtual_accelerator":
            found.append(f"{target} -> {kind}")
    return found


# ---------------------------------------------------------------------------
# The container
# ---------------------------------------------------------------------------


class PortTaken(RuntimeError):
    """The port a build named was taken before its container could publish it."""


@contextmanager
def deployed(
    repo: Path, settings: Any, *, prefix: str, probe: str, writes: Position = "asked"
) -> Iterator[Deployment]:
    """Build ``repo`` on a fresh port and serve it; the deployment, while it is served.

    ``settings`` maps the Channel Access and pvAccess ports to the ``osprey set``
    arguments of the build; ``writes`` is the tier the build states. A port taken between the build and the boot is
    replaced, both re-reserved, and the repo rebuilt, since the ports are part
    of the render.
    """
    for _ in range(PUBLISH_ATTEMPTS):
        port = reserve_port()
        pva_port = reserve_port()
        while pva_port == port:
            pva_port = reserve_port()
        build(repo, settings(port, pva_port), writes=writes)
        deployment = Deployment(repo=repo, port=port, pva_port=pva_port)
        deployment.activate_default_scenarios()
        try:
            with serving(deployment, pva_port=pva_port, prefix=prefix, probe=probe):
                yield deployment
            return
        except PortTaken:
            continue
    raise RuntimeError(f"no port could be published in {PUBLISH_ATTEMPTS} attempts")


@contextmanager
def serving(deployment: Deployment, *, pva_port: int, prefix: str, probe: str) -> Iterator[None]:
    """Boot one container over ``deployment``'s data root on its port; wait until it serves.

    The published ports and the servers' own are the same numbers; the Channel
    Access port also names the container, so a concurrent run cannot remove it.
    """
    e2e_conftest.require_image()
    port = deployment.port
    name = f"{prefix}-{port}-{uuid.uuid4().hex[:8]}"
    started = e2e_conftest.docker(
        "run",
        "-d",
        "--name",
        name,
        "-e",
        f"EPICS_CA_SERVER_PORT={port}",
        "-e",
        f"EPICS_PVAS_SERVER_PORT={pva_port}",
        *e2e_conftest.DEMO_NAMESPACE_RUN_ARGS,
        *e2e_conftest.data_root_run_args(deployment.data_root),
        # The active set is a separate mount, read-only: the state is the
        # deployment's, written on the host.
        "-v",
        f"{deployment.state_dir}:/state/simulation:ro",
        "-e",
        "VA_STATE_DIR=/state/simulation",
        "-p",
        f"127.0.0.1:{port}:{port}/tcp",
        "-p",
        f"127.0.0.1:{pva_port}:{pva_port}/tcp",
        IMAGE,
    )
    if started.returncode != 0:
        e2e_conftest.docker("rm", "-f", name, timeout=60)
        if "address already in use" in started.stderr:
            raise PortTaken(port)
        raise RuntimeError(f"docker run failed: {started.stdout}\n{started.stderr}")
    try:
        deadline = time.monotonic() + BOOT_TIMEOUT_S
        last = "no read completed"
        while time.monotonic() < deadline:
            try:
                if ca_read(port, [probe], timeout=2.0)[probe] is not None:
                    break
                last = f"{probe} read back as None"
            except (subprocess.TimeoutExpired, AssertionError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(1.0)
        else:
            logs = e2e_conftest.docker("logs", "--tail", "60", name, timeout=60)
            raise AssertionError(
                f"{name} never served {probe} within {BOOT_TIMEOUT_S}s ({last}).\n"
                f"{logs.stdout}\n{logs.stderr}"
            )
        yield
    finally:
        e2e_conftest.docker("rm", "-f", name, timeout=60)


def ca_read(port: int, addresses: Sequence[str], *, timeout: float = 10.0) -> dict[str, Any]:
    """Each address's value on the container serving ``port``, read out of process.

    An address that does not answer reads ``None``; a waveform reads as a list.
    """
    code = (
        "import asyncio, json, os, sys, aioca\n"
        f"names = {list(addresses)!r}\n"
        f"values = asyncio.run(aioca.caget(names, timeout={timeout}, throw=False))\n"
        "def plain(v):\n"
        "    if isinstance(v, aioca.CANothing): return None\n"
        "    try: return float(v)\n"
        "    except TypeError: return [float(x) for x in v]\n"
        "out = {n: plain(v) for n, v in zip(names, values)}\n"
        f"sys.stdout.write('\\n' + {REPORT_MARK!r} + json.dumps(out) + '\\n')\n"
        "sys.stdout.flush()\n"
        "os._exit(0)\n"
    )
    environment = e2e_conftest.ca_client_environment(port)
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=CA_CHILD_TIMEOUT_S,
        env=environment,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith(REPORT_MARK)]
    assert lines, f"the Channel Access child reported nothing:\n{run.stdout}\n{run.stderr}"
    report: dict[str, Any] = json.loads(lines[-1][len(REPORT_MARK) :])
    return report


class CAReader:
    """One Channel Access child that answers reads, its channels kept connected.

    :func:`ca_read` starts a child and connects its channels per read, which
    takes from a fifth of a second to several seconds on a loaded host, longer
    than a measurement's settle time. A wait that polls the machine through one
    reader sees a change within about :data:`POLL_S` of it landing.
    """

    _CODE = (
        "import asyncio, json, os, sys, aioca\n"
        "def plain(v):\n"
        "    if isinstance(v, aioca.CANothing): return None\n"
        "    try: return float(v)\n"
        "    except TypeError: return [float(x) for x in v]\n"
        "async def serve():\n"
        "    loop = asyncio.get_running_loop()\n"
        "    while True:\n"
        "        line = await loop.run_in_executor(None, sys.stdin.readline)\n"
        "        if not line: return\n"
        "        names, timeout = json.loads(line)\n"
        "        values = await aioca.caget(names, timeout=timeout, throw=False)\n"
        "        out = {n: plain(v) for n, v in zip(names, values)}\n"
        "        sys.stdout.write('\\n' + MARK + json.dumps(out) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "asyncio.run(serve())\n"
        "os._exit(0)\n"
    )

    def __init__(self, port: int) -> None:
        self._child = subprocess.Popen(
            [sys.executable, "-c", f"MARK = {REPORT_MARK!r}\n" + self._CODE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            env=e2e_conftest.ca_client_environment(port),
        )
        self._pending = b""

    def read(self, addresses: Sequence[str], *, timeout: float = 10.0) -> dict[str, Any]:
        """Each address's value, as :func:`ca_read` reports it."""
        assert self._child.stdin is not None and self._child.stdout is not None
        request = json.dumps([list(addresses), timeout]) + "\n"
        self._child.stdin.write(request.encode())
        deadline = time.monotonic() + CA_CHILD_TIMEOUT_S
        mark = REPORT_MARK.encode()
        while True:
            while b"\n" in self._pending:
                line, self._pending = self._pending.split(b"\n", 1)
                if line.startswith(mark):
                    report: dict[str, Any] = json.loads(line[len(mark) :])
                    return report
            remaining = deadline - time.monotonic()
            ready, _, _ = select.select([self._child.stdout], [], [], max(remaining, 0))
            assert ready, f"the Channel Access reader answered nothing within {CA_CHILD_TIMEOUT_S}s"
            chunk = os.read(self._child.stdout.fileno(), 65536)
            assert chunk, "the Channel Access reader exited"
            self._pending += chunk

    def close(self) -> None:
        """End the child."""
        if self._child.stdin is not None:
            self._child.stdin.close()
        try:
            self._child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._child.kill()
            self._child.wait()


@contextmanager
def ca_reader(port: int) -> Iterator[CAReader]:
    """A :class:`CAReader` on ``port``, ended on the way out."""
    reader = CAReader(port)
    try:
        yield reader
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# A session's environment
# ---------------------------------------------------------------------------


@contextmanager
def acting_in(
    deployment: Deployment,
    agent_data: Path,
    *,
    position: Position = "asked",
    environment: Mapping[str, str] | None = None,
) -> Iterator[None]:
    """Run the block as a session of ``deployment`` whose agent-data root is ``agent_data``.

    Two sessions with different roots are two containers of one deployment:
    they share the repo's guarded-run directory and nothing else. Every stamp
    a session child must not inherit from this process is removed.

    The session's switch is at ``position`` for the simulator: a write needs
    the login tier (``control_system.writes``, which :func:`build` states) AND
    the switch armed for its machine, and a fresh session's switch is off; the
    lower of the two decides whether a governed call asks. The record is
    written once per root, ownerless at generation 0 on the simulator, the way
    a controls server's claim would start it; a root that already holds one
    keeps it.
    """
    from osprey.audit.posture import POSTURE_SESSION_ENV_VAR
    from osprey.runtime import ENV_CONTROL_TARGET, ENV_CONTROL_TARGET_GENERATION
    from osprey_connectors import control_context, posture_store
    from osprey_connectors.workspace import reset_config_cache
    from osprey_connectors_tests._harness import write_control_context

    agent_data.mkdir(parents=True, exist_ok=True)
    values = {
        "OSPREY_CONFIG": str(deployment.config_path),
        # The sandbox wrapper initialises its registry from this name.
        "CONFIG_FILE": str(deployment.config_path),
        OSPREY_AGENT_DATA_ROOT: str(agent_data),
        POSTURE_SESSION_ENV_VAR: str(uuid.uuid5(uuid.NAMESPACE_URL, str(agent_data))),
        "PYTHONPATH": os.pathsep.join(REPO_PATHS),
        **dict(environment or {}),
    }
    removed = (
        "OSPREY_EXECUTION_MODE",
        "OSPREY_DISPATCH_RUN",
        posture_store.LAUNCH_POSTURE_ENV_VAR,
        ENV_CONTROL_TARGET,
        ENV_CONTROL_TARGET_GENERATION,
    )
    with pytest.MonkeyPatch.context() as patch:
        for name in removed:
            if name not in values:
                patch.delenv(name, raising=False)
        for name, value in values.items():
            patch.setenv(name, value)
        reset_config_cache()
        control_context.invalidate_cache()
        if not control_context._record_path_under(agent_data).exists():
            write_control_context(
                agent_data,
                target=VA_TARGET,
                generation=0,
                owned_by=None,
                switch={VA_TARGET: position},
            )
        try:
            yield
        finally:
            reset_config_cache()
            control_context.invalidate_cache()


# ---------------------------------------------------------------------------
# The approval hook and the tool
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Asked:
    """What the approval hook answered for one call.

    Attributes:
        decision: ``ask``, ``deny``, ``allow`` or ``None`` when it decided nothing.
        reason: The prompt text, or the refusal.
        updated_input: The input an approved call runs with.
        tool_use_id: The call's id, under which the hook left its stamp.
    """

    decision: str | None
    reason: str
    updated_input: dict[str, Any]
    tool_use_id: str


def ask(
    deployment: Deployment,
    tool: str,
    tool_input: Mapping[str, Any],
    *,
    environment: Mapping[str, str] | None = None,
) -> Asked:
    """Run the build's approval hook on one PreToolUse call of ``tool``.

    Called inside :func:`acting_in`, whose environment the hook inherits; the
    harness runs the hook with the render as its project directory.
    """
    tool_use_id = f"toolu_{uuid.uuid4().hex[:20]}"
    payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": f"mcp__python__{tool}",
        "tool_input": dict(tool_input),
        "tool_use_id": tool_use_id,
        "cwd": str(deployment.build_dir),
    }
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(deployment.build_dir), **(environment or {})}
    done = subprocess.run(
        [sys.executable, str(deployment.build_dir / APPROVAL_HOOK)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        cwd=str(deployment.build_dir),
        timeout=120,
    )
    assert done.returncode == 0, f"the approval hook failed:\n{done.stdout}\n{done.stderr}"
    output: dict[str, Any] = {}
    for line in reversed(done.stdout.strip().splitlines()):
        if line.strip().startswith("{"):
            output = json.loads(line)
            break
    specific = output.get("hookSpecificOutput") or {}
    return Asked(
        decision=specific.get("permissionDecision"),
        reason=str(specific.get("permissionDecisionReason") or ""),
        updated_input=dict(specific.get("updatedInput") or tool_input),
        tool_use_id=tool_use_id,
    )


@dataclass(frozen=True)
class Answer:
    """What a tool call returned or raised.

    Attributes:
        result: The parsed response of a call that returned, else ``None``.
        error: The parsed error envelope of a call that raised, else ``None``.
    """

    result: dict[str, Any] | None
    error: dict[str, Any] | None

    @property
    def text(self) -> str:
        """Everything the answer says, for a refusal's words."""
        return json.dumps(self.result if self.error is None else self.error)


async def _answer(call: Any) -> Answer:
    from fastmcp.exceptions import ToolError

    try:
        returned = await call
    except ToolError as exc:
        try:
            envelope = json.loads(str(exc))
        except ValueError:
            envelope = {"error_message": str(exc)}
        return Answer(result=None, error=envelope)
    if isinstance(returned, str):
        try:
            return Answer(result=json.loads(returned), error=None)
        except ValueError:
            return Answer(result={"text": returned}, error=None)
    return Answer(result={"text": str(returned)}, error=None)


def _tool(name: str) -> Any:
    if name == "pyaml_measure":
        from osprey.mcp_server.python_executor.tools.pyaml_measure import pyaml_measure

        return pyaml_measure
    if name == "pyaml_correct":
        from osprey.mcp_server.python_executor.tools.pyaml_correct import pyaml_correct

        return pyaml_correct
    if name == "pyaml_apply":
        from osprey.mcp_server.python_executor.tools.pyaml_apply import pyaml_apply

        return pyaml_apply
    from osprey.mcp_server.python_executor.tools import python_execute
    from tests.mcp_server.conftest import get_tool_fn

    return get_tool_fn(python_execute.execute)


async def call(tool: str, arguments: Mapping[str, Any], tool_use_id: str | None = None) -> Answer:
    """Call ``tool`` as the server does, under ``tool_use_id``; what it answered.

    An approved call is made with the hook's ``updated_input`` and the
    ``tool_use_id`` the hook stamped; a call no hook saw has none.
    """
    from osprey.audit.call import call_scope

    with call_scope(tool_use_id, None):
        return await _answer(_tool(tool)(**dict(arguments)))


#: The fields the hook binds into every guarded ``pyaml_measure`` call it lets through.
MEASURE_BOUND_FIELDS = ("approved_target", "approved_view_sha256")


async def decided(
    deployment: Deployment,
    tool: str,
    tool_input: Mapping[str, Any],
    *,
    expect: Literal["ask", "allow"],
) -> tuple[Asked, Answer]:
    """Run the hook on one call, insist it decided ``expect``, and run the call it let through.

    ``ask`` is the ``asked`` position: the hook prompts, and the person's yes
    is assumed. ``allow`` is the ``allowed`` position: the hook asks nobody,
    binds the call (the target, and for ``pyaml_measure`` the view digest)
    into its rewritten input, and files a ``write_switch`` stamp under the
    call's id, which is the record the executor reads. Either way the tool
    runs with the hook's input under the hook's tool-use id.
    """
    from osprey.mcp_server.approval_record import APPROVER_WRITE_SWITCH, approval_ask_stamp

    asked = ask(deployment, tool, tool_input)
    assert asked.decision == expect, (
        f"the hook answered {asked.decision}, not {expect}: {asked.reason}"
    )
    if expect == "allow":
        viewed = tool in ("pyaml_measure", "pyaml_apply")
        bound = MEASURE_BOUND_FIELDS if viewed else MEASURE_BOUND_FIELDS[:1]
        missing = [field for field in bound if not asked.updated_input.get(field)]
        assert not missing, f"the hook let the call through unbound ({missing}): {asked}"
        stamp = approval_ask_stamp(asked.tool_use_id)
        assert stamp is not None, f"the hook allowed {asked.tool_use_id} and filed no stamp"
        assert stamp.get("approver") == APPROVER_WRITE_SWITCH, stamp
    return asked, await call(tool, asked.updated_input, asked.tool_use_id)


async def approved(
    deployment: Deployment, tool: str, tool_input: Mapping[str, Any]
) -> tuple[Asked, Answer]:
    """Ask the hook at ``asked``, insist it asked, and run the call it approved."""
    return await decided(deployment, tool, tool_input, expect="ask")


# ---------------------------------------------------------------------------
# A run stopped after its first write
# ---------------------------------------------------------------------------

#: How often the lock and the machine are read while a run is waited on.
POLL_S = 0.2

#: The settle time the deployments here give every measurement step, in
#: seconds: long enough, against :data:`POLL_S`, that a signal sent once the
#: stepped setpoints read displaced and still lands before the next step. The
#: members of one group write are sent back to back, with no settle between
#: them.
SETTLE_S = 2.0

#: Bound on a run reaching its first write.
FIRST_WRITE_TIMEOUT_S = 300.0


def holder(deployment: Deployment, target: str = VA_TARGET) -> dict[str, Any] | None:
    """The lock file's ``{pid, started}`` while a live process holds it, else ``None``.

    Read without touching the lock: a probe that took it, however briefly,
    could refuse the run it is waiting for. A record naming a process that is
    gone is a killed holder's, and the lock is free.
    """
    path = deployment.lock(target)
    try:
        record = json.loads(path.read_text(encoding="utf-8") or "null")
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or not isinstance(record.get("pid"), int):
        return None
    try:
        os.kill(record["pid"], 0)
    except ProcessLookupError:
        return None
    return record


async def signalled_after_first_write(
    deployment: Deployment,
    tool: str,
    arguments: Mapping[str, Any],
    tool_use_id: str | None,
    watched: Sequence[str],
    signum: int,
) -> tuple[Answer, dict[str, Any]]:
    """Start a call, signal its sandbox once a watched setpoint reads displaced; the outcome.

    The sandbox holds the target's run lock, so its pid is the lock's holder.
    The signal is sent once that holder is known and the watched setpoints
    read, over Channel Access, displaced from where they were before the call
    and unchanged across two consecutive polls. A step may write several
    setpoints at once (a whole group), so the first displaced reading only
    says the step has begun; readings that hold still say every write of the
    step has landed and the measurement is in its settle time
    (:data:`SETTLE_S`), so the signal lands after the first step and before
    the next. The setpoints are read through one :class:`CAReader`, whose
    channels stay connected, so a reading is not delayed past the settle time
    by starting a Channel Access client. A put the sandbox sent before the
    signal is still applied by the server, so the run loop is drained
    (:func:`drain_run_loop`) before the setpoints are read.

    Returns:
        What the call answered, and the watched setpoints' readings once every
        put the sandbox sent has been applied.
    """
    from osprey.audit.call import call_scope

    assert holder(deployment) is None, "the target is held before the run starts"
    with ca_reader(deployment.port) as reader:
        home = reader.read(watched)
        with call_scope(tool_use_id, None):
            task = asyncio.ensure_future(_answer(_tool(tool)(**dict(arguments))))
        deadline = time.monotonic() + FIRST_WRITE_TIMEOUT_S
        held: dict[str, Any] | None = None
        displaced: dict[str, Any] = {}
        previous: dict[str, Any] | None = None
        while time.monotonic() < deadline and not task.done():
            held = holder(deployment)
            if held is not None:
                readings = reader.read(watched)
                displaced = {a: v for a, v in readings.items() if v != home[a]}
                if displaced and readings == previous:
                    break
                previous = readings if displaced else None
            await asyncio.sleep(POLL_S)
        assert not task.done(), f"the run ended before its first write: {(await task).text}"
        assert held is not None and displaced, f"no setpoint moved within {FIRST_WRITE_TIMEOUT_S}s"
        os.kill(int(held["pid"]), signum)
        answer = await task
        drain_run_loop(deployment)
        return answer, reader.read(watched)


def _status(pva_port: int) -> dict[str, Any]:
    """The model RPC's ``status`` reply, asked over pvAccess at the container alone."""
    from p4p.client.thread import Context

    from osprey.services.virtual_accelerator.serving.model_rpc import (
        RPC_PV,
        RPC_TIMEOUT_S,
        build_request,
        parse_reply,
    )

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EPICS_PVA_NAME_SERVERS", f"127.0.0.1:{pva_port}")
        patch.setenv("EPICS_PVA_AUTO_ADDR_LIST", "NO")
        patch.setenv("EPICS_PVA_ADDR_LIST", "")
        ctx = Context("pva")
        try:
            reply: dict[str, Any] = parse_reply(
                ctx.rpc(RPC_PV, build_request("status"), timeout=RPC_TIMEOUT_S)
            )
        finally:
            ctx.close()
    return reply


def drain_run_loop(deployment: Deployment) -> None:
    """Return once the server has applied every put it had received before this call.

    A Channel Access put is queued for the server's run loop and reads back
    only after the pass that applies it. A ``status`` call is a job on that
    same first-in, first-out loop, and a cycle runs its jobs before its pass,
    so the first reply can come from the cycle whose pass still applies an
    earlier put. A second call is queued after that reply, so it is answered
    in a later cycle, after that pass has published. The queue depth the
    replies report is no barrier: the periodic pass keeps one tick queued
    whenever a pass runs longer than the tick period.
    """
    assert deployment.pva_port is not None, "the deployment serves no model RPC"
    _status(deployment.pva_port)
    _status(deployment.pva_port)
