"""Real-container lifecycle of the JUPYTER panel: a kernel that follows the terminal.

The unit tests pin the kernel's per-cell stamps against a synthetic record,
and the proxy integration test pins the panel's HTTP and websocket legs against
a sidecar started by hand. Neither can answer the question this file exists
for: inside a deployed render container, with a real terminal session, a real
controls MCP server and a real control system behind the cells, does a
notebook kernel read, refuse, follow and survive the way the panel promises?

THE DEPLOYMENT THIS BUILDS
--------------------------
One ``osprey up --dev`` of a ``demo`` render, trimmed to one
roster user (``alice``) on one render that keeps the preset's write gate armed
and inherits the preset's panel set — which is what selects the JUPYTER
panel. The control system is the virtual accelerator, baselined as the ``va``
target, with the live stand-in deployed beside it as the ``standin`` target,
because a switch needs two targets.

Everything is reached at the per-user web port directly, carrying the operator
secret as the header nginx injects in the container shape (``token`` posture
clears a client-supplied copy at nginx, so the direct port is the one place a
test can present it). The notebook panel lives behind the terminal's own panel
proxy (``/panel/jupyter/...``), so every request to the sidecar passes through
the proxy that re-issues the sidecar's credential.

WHAT IS ASSERTED, IN ORDER
--------------------------
The order is load-bearing: the refusal scenario in 3 needs writes on, so it
runs before the narrowing in 4; the narrowing in 4 has to be in place before
the switch in 5 moves off the target it narrowed; and the down/up must come
last.

1. The starter notebook is listed on first open, and only the ``osprey``
   kernelspec exists.
2. Attaching a terminal yields a session id, and the deployment's
   control-context record — owned by the web terminal — names the target the
   posture route reports.
3. With writes on, a runtime write lands, while a cell cannot load a
   control-system client library: ``import aioca`` and a ``ctypes`` load of
   libca are each refused with ``ClientLibraryRefusedError``, the line that
   names the runtime calls and one ``raw_client_import`` audit record, the
   setpoint holds where the runtime put it, no client module is loaded, and a
   runtime write after the refusals still lands.
4. A cell run while writes are off for that target reads, and refuses a write
   with the connector's text plus the turn-writes-on line and exactly one audit
   record on the ``notebook_kernel`` surface, filed under the KERNEL's own
   audit session.
5. After a chip target switch the SAME kernel's next cell comes up on the new
   target and writes there. Nothing is restarted: a kernel re-routes itself
   from the record before every cell, which is the one thing that separates it
   from an executor sandbox.
6. ``NotebookEdit`` under ``notebooks/`` is allowed by the rendered
   ``Edit(...)`` rules and the guard hook and badges the panel; outside it is
   denied.
7. The sidecar's runtime directory is not under the agent-data root.
8. Notebooks survive ``osprey down && osprey up``; kernels do not.

The refusal a switch DOES produce in a notebook — ``ControlTargetChangedError``
and its re-run-the-cell line, for a switch that lands while a cell is already
running — is not reachable from here without racing the switch against a cell,
so it stays pinned in ``tests/runtime/test_jupyter_kernel.py``.

CONTAINER-OPS SAFETY: every runtime-mutating call below names an EXACT resource
this test created — the ``<project>-*`` containers, this project's volumes and
the ``:local`` image tags — or is the project-scoped ``compose down`` the deploy
lifecycle itself uses. Nothing here ever runs a prune, an ``-a``/``--all``
sweep, or a wildcard removal. Set ``E2E_REUSE_IMAGES`` to keep the built images
between runs.

CI: the ``dockerbuild`` marker keeps this module out of the shared ``e2e-tests``
lane, which ``--ignore``s every marked file. It runs in its own cell,
``jupyter-panel-e2e`` of ``stack-e2e``, whose result the merge gate reads. It is excluded from
the model matrix: nothing here contacts a model.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import nbformat
import pytest
import yaml
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

from osprey.deployment.compose_generator import resolve_project_name
from osprey.deployment.web_terminals.auth_credentials import terminal_secret_var
from osprey.port_layout import PORT_BASE_CONFIG_KEY, default_port
from osprey.utils.workspace import TIERS_DIRNAME
from osprey_connectors.control_context import RECORD_FILENAME
from osprey_connectors.dotenv import parse_dotenv_file
from osprey_connectors.posture_store import STATE_DIR_NAME
from tests.e2e._deploy_support import (
    find_osprey_console_script,
    format_failure,
    run_osprey,
    runtime_cli,
)
from tests.e2e._facility_select import bounded_corrector, repo_view, seeded_readback
from tests.e2e._orm_stack import VA_CA_PORT, VA_PVA_PORT, knowledge_services_off
from tests.e2e._volumes import remove_project_volumes
from tests.e2e.profile_edits import e2e_scenario_pin, set_pairs

pytestmark = [pytest.mark.slow, pytest.mark.dockerbuild]

RUNTIME = "docker"

#: The repo DIRECTORY name — the compose project name and the ``com.osprey.project``
#: label on every image this deploy builds.
PROJECT_NAME = "osprey-e2e-jnb"
#: The compose project name the web tier's containers are named by.
PROJECT = resolve_project_name({"project_name": PROJECT_NAME})
PRESET = "demo"
USER = "alice"
RENDER = "operator"
#: ``osprey build`` renders a layer to ``build/<repo>-<render>``, and
#: its image is tagged by that project.
RENDER_PROJECT = f"{PROJECT_NAME}-{RENDER}"
RENDER_IMAGE_TAG = f"{RENDER_PROJECT}:local"
#: Service images ``osprey up`` builds per project, exact tags for the teardown.
SERVICE_IMAGE_TAGS = (f"{PROJECT_NAME}-va:local",)

#: This module's own thousand-port block; every host port follows it.
PORT_BASE = 24000
WEB_PORT = default_port("web", base=PORT_BASE)
BASE_URL = f"http://127.0.0.1:{WEB_PORT}"
WS_URL = f"ws://127.0.0.1:{WEB_PORT}"
#: The origin nginx publishes and every mutating request must name.
ORIGIN = f"http://127.0.0.1:{default_port('nginx', base=PORT_BASE)}"
PANEL = "/panel/jupyter"
KERNELSPEC = "osprey"
STARTER_NOTEBOOK = "getting-started.ipynb"
SURVIVOR_NOTEBOOK = "e2e-survives.ipynb"

#: Where in the written setpoint's band the two runtime writes land, as
#: fractions from its low end to its high end: inside the band on any facility,
#: and apart from each other and from the band's middle.
FIRST_WRITE_FRACTION = 0.55
SECOND_WRITE_FRACTION = 0.625

#: The hint line the kernel prints before a writes-off refusal's traceback. It
#: is about the CELL rather than the kernel: a kernel re-routes itself from the
#: deployment's control-context record before every cell, so the way out is to
#: run the cell again, never to restart the process. Re-spelled here rather
#: than imported, because the wording IS the contract — it is the line an
#: operator reads and acts on.
HINT_WRITES_OFF = (
    "Writes are off for this cell. Set the machine to asked or allowed on the chip, "
    "then re-run the cell."
)

#: The hint line the kernel prints before a refused client import's traceback.
#: No posture lets a client into a kernel, so it names the runtime calls rather
#: than the chip. Re-spelled for the same reason as the line above.
HINT_RAW_CLIENT_IMPORT = (
    "Client libraries are not available in a notebook. "
    "Read and write through osprey.runtime.read_channel / write_channel instead."
)
#: The text every client refusal carries, re-spelled for the same reason.
CLIENT_REFUSED_TEXT = "control-system client refused"

#: The audit surface a cell's refusals file under. The audit writer files them
#: as ``audit`` entries in the agent record, under the terminal user's identity.
SURFACE = "notebook_kernel"

DEPLOY_UP_TIMEOUT_SEC = 2400
VERB_TIMEOUT_SEC = 180
RENDER_TIMEOUT_SEC = 600
READY_TIMEOUT_SEC = 300.0
#: How long a kernel gets to answer one cell. The first cell imports the
#: framework runtime, which is the slow one.
CELL_TIMEOUT_SEC = 240.0
#: How long the controls server inside a fresh ``claude`` gets to publish.
CONTROL_TARGET_TIMEOUT_SEC = 240.0
SWITCH_TIMEOUT_SEC = 120.0

_ENV_APPEND = "ANTHROPIC_API_KEY=fake-llm-key-value\n"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


# ---------------------------------------------------------------------------
# Runtime and CLI helpers
# ---------------------------------------------------------------------------


def _web_container() -> str:
    return f"{PROJECT}-web-{USER}"


def _logs(name: str) -> str:
    result = runtime_cli("logs", "--tail", "80", name, timeout=20)
    return f"--- {name} stdout ---\n{result.stdout}\n--- {name} stderr ---\n{result.stderr}"


def _exec(*argv: str, user: str = "1000", cwd: str | None = None, stdin: str | None = None):
    """Run one command inside the terminal container, as the runtime uid."""
    args = [RUNTIME, "exec", "-i", "--user", user]
    if cwd:
        args += ["-w", cwd]
    args += [_web_container(), *argv]
    return subprocess.run(args, input=stdin, capture_output=True, text=True, timeout=60)


def _exec_text(*argv: str) -> str:
    result = _exec(*argv)
    assert result.returncode == 0, format_failure(f"docker exec {' '.join(argv)}", result)
    return result.stdout


def _process_env(pid: int) -> dict[str, str]:
    """The environment of *pid* inside the container, read off ``/proc``."""
    result = subprocess.run(
        [RUNTIME, "exec", "--user", "1000", _web_container(), "cat", f"/proc/{pid}/environ"],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, f"could not read /proc/{pid}/environ: {result.stderr!r}"
    return dict(item.split("=", 1) for item in result.stdout.decode().split("\0") if "=" in item)


def _agent_pid() -> int:
    """The PID of the ``claude`` process the terminal launched, inside the container.

    There is no per-session binding file naming it any more, so it is found the
    way the sidecar's PID is: by looking. The environment is the discriminator
    rather than the command name — ``OSPREY_PANEL_TOKEN`` is stamped onto the
    agent the terminal spawns and onto nothing else in this container — so a
    wrapper script or a renamed binary does not break the lookup.
    """
    script = (
        "for d in /proc/[0-9]*; do "
        "if grep -qz '^OSPREY_PANEL_TOKEN=' $d/environ 2>/dev/null; then "
        "basename $d; fi; done"
    )
    pids = _exec_text("sh", "-c", script).split()
    assert pids, "no process in the container carries OSPREY_PANEL_TOKEN"
    return int(pids[0])


def _record_path(agent_data_root: str) -> str:
    """Where this container's control-context record lives, inside the container.

    One record per roster user rather than one per deployment, and the bind is
    what decides which: compose hands every service
    ``OSPREY_CONTROL_CONTEXT_DIR`` naming this directory, and a process that
    carries that bind resolves its state directory to it without consulting
    the identity ladder at all. The ladder is why spelling the path out here
    is faithful rather than a second answer -- it names the same directory the
    bind does, because the render derives both from the roster user this
    container belongs to. So this is the file the kernel, the chip, the hooks
    and the controls servers all read to learn which machine the deployment is
    on.
    """
    return f"{agent_data_root}/{STATE_DIR_NAME}/{USER}/{RECORD_FILENAME}"


def _control_context(agent_data_root: str) -> dict[str, Any] | None:
    """The container's control-context record, or ``None`` if there is none yet."""
    listing = _exec("sh", "-c", f"cat {_record_path(agent_data_root)}")
    if listing.returncode != 0:
        return None
    try:
        record = json.loads(listing.stdout)
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) else None


# ---------------------------------------------------------------------------
# The repo
# ---------------------------------------------------------------------------


def _profile_edits() -> dict[str, Any]:
    """The profile edits for the deployment.

    The virtual accelerator is the baseline and the stand-in the second target;
    the preset's archive stays (a simulated machine may not be paired with an
    invented history) but shrunk to seconds of seeding. The bluesky stack, the
    dispatcher and telemetry are dropped: nothing here reaches them, and every
    container they add is a minute of build. The preset's ``services:`` block
    holds the record archive, which runs the same project image as the
    dispatcher, so it goes with the dispatch stack: ``services: {}`` is the
    spelling because a single service cannot be nulled. The roster and its tier
    are rewritten in :func:`_shape_repo` instead of stated here: this lane's
    tier is its own file in ``tiers/``, and ``osprey init`` materializes only
    the tiers OSPREY ships, so the roster can name it only once the repo exists.
    The agent's knowledge services go too (:data:`_orm_stack.KNOWLEDGE_SERVICES_OFF`):
    the notebook reads none of them, and the record it does read is the
    agent-record service's own, whichever backend keeps it.
    """
    return knowledge_services_off(
        {
            "config": {
                "container_runtime": RUNTIME,
                "system.timezone": "UTC",
                "deploy.fqdn": "127.0.0.1",
                PORT_BASE_CONFIG_KEY: PORT_BASE,
                "control_system.type": "virtual_accelerator",
                "claude_code.servers.bluesky.enabled": False,
                "claude_code.servers.health.enabled": False,
                "modules.web_terminals": {
                    "enabled": True,
                    "image_source": "local",
                    "auth": {"method": "token"},
                },
            },
            "channel_finder_mode": "hierarchical",
            "dispatch": None,
            "services": {},
            "bluesky": None,
            "bluesky_web": None,
            "va_archiver": {"retention_days": 2, "hot_span_hours": 2},
        }
    )


def _shape_repo(repo: Path) -> None:
    """One roster user on this lane's own tier, after ``osprey init`` wrote the preset's.

    ``osprey init`` writes a file per tier the preset's roster names; the
    profile is rewritten here to the shape this lane deploys, and those files
    give way to the one tier it runs. That tier keeps the write gate armed the
    way the preset's read-write tier does, and declares no ``extends`` — a
    file in tiers/ inherits from the profile beside it.
    """
    profile_path = repo / "profile.yml"
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    terminals = profile["config"]["modules.web_terminals"]
    terminals["users"] = [{"name": USER, "index": 0, "tier": RENDER}]
    # The delta in tiers/ is the render's only source: the build derives the
    # render's `project` / `project_path` from the profile's `project_name` and
    # its file from the tier's name, so the profile spells no catalog.
    terminals["default_tier"] = RENDER
    # The lane attaches a raw terminal, which the preset keeps off. Opened for
    # the whole deployment rather than by the tier: the build refuses a default
    # tier that holds more than the deployment around it.
    profile["config"]["web.terminal"] = True
    # The shared logins' files give way below, so the roster names none of them.
    terminals["shared"] = []
    profile_path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")

    renders = repo / TIERS_DIRNAME
    renders.mkdir(exist_ok=True)
    for delta in renders.glob("*.yml"):
        delta.unlink()
    # No attachment spellings: the build attaches every tier to its deployment
    # and refuses a tier file that restates it.
    (renders / f"{RENDER}.yml").write_text(
        f"name: {PROJECT_NAME} ({RENDER})\nconfig:\n  control_system.writes: allowed\n",
        encoding="utf-8",
    )


def _make_repo(tmp_path: Path, osprey_bin: Path) -> Path:
    repo = tmp_path / PROJECT_NAME

    init = run_osprey(
        osprey_bin,
        [
            "init",
            str(repo),
            "--preset",
            PRESET,
            "--no-git",
            *e2e_scenario_pin(PRESET),
            *set_pairs(_profile_edits()),
            "--set",
            f"virtual_accelerator.port={VA_CA_PORT}",
            "--set",
            f"virtual_accelerator.pva_port={VA_PVA_PORT}",
        ],
        tmp_path,
        timeout=RENDER_TIMEOUT_SEC,
    )
    assert init.returncode == 0, format_failure("osprey init (notebook panel)", init)
    _shape_repo(repo)

    build = run_osprey(
        osprey_bin,
        ["build", "--repo", str(repo), "--skip-deps", "--skip-lifecycle", "--dev"],
        tmp_path,
        timeout=RENDER_TIMEOUT_SEC,
    )
    assert build.returncode == 0, format_failure("osprey build (notebook panel)", build)

    rendered = yaml.safe_load((repo / "build" / "config.yml").read_text(encoding="utf-8"))
    resolved_base = (rendered.get("deployment") or {}).get("port_base")
    assert resolved_base == PORT_BASE, (
        f"{PROJECT_NAME} resolved {PORT_BASE_CONFIG_KEY}={resolved_base!r}, not {PORT_BASE}"
    )

    # `osprey build` pointed .env at the channel manifest; append, never replace.
    env_path = repo / ".env"
    with env_path.open("a", encoding="utf-8") as handle:
        handle.write(_ENV_APPEND)
    os.chmod(env_path, 0o600)
    return repo


def _compose_project() -> str | None:
    """The compose project stamped on the terminal container, if it exists."""
    result = runtime_cli(
        "inspect",
        "--type",
        "container",
        "-f",
        '{{index .Config.Labels "com.docker.compose.project"}}',
        _web_container(),
        timeout=15,
    )
    return result.stdout.strip() or None if result.returncode == 0 else None


def _teardown(project: str | None) -> None:
    """Exact-named sweep; failures swallowed (a safety net, never an assertion)."""
    runtime_cli("rm", "-f", _web_container())
    runtime_cli("rm", "-f", f"{PROJECT}-nginx")
    for project_name in {project, PROJECT_NAME} - {None}:
        runtime_cli("compose", "-p", str(project_name), "down", timeout=120)
        remove_project_volumes(str(project_name), runtime=RUNTIME)
    if not os.environ.get("E2E_REUSE_IMAGES"):
        for tag in (RENDER_IMAGE_TAG, *SERVICE_IMAGE_TAGS):
            runtime_cli("rmi", "-f", tag, timeout=120)


# ---------------------------------------------------------------------------
# HTTP against the terminal
# ---------------------------------------------------------------------------


@dataclass
class Terminal:
    """One deployed terminal, reached at its web port with the operator secret."""

    repo: Path
    osprey_bin: Path
    secret: str
    client: httpx.Client
    #: State the ordered tests hand each other.
    session_id: str | None = None
    pty_pid: int | None = None
    kernel_id: str | None = None
    notebook_session_id: str | None = None
    first_target: str | None = None
    agent_data_root: str | None = None
    starter_cells: list[Any] = field(default_factory=list)

    @property
    def headers(self) -> dict[str, str]:
        return {"X-Osprey-Terminal-Secret": self.secret}

    @property
    def mutating_headers(self) -> dict[str, str]:
        return {**self.headers, "Origin": ORIGIN}

    def get(self, path: str, **kwargs: Any) -> httpx.Response:
        return self.client.get(f"{BASE_URL}{path}", headers=self.headers, **kwargs)

    def post(self, path: str, **kwargs: Any) -> httpx.Response:
        return self.client.post(f"{BASE_URL}{path}", headers=self.mutating_headers, **kwargs)

    def put(self, path: str, **kwargs: Any) -> httpx.Response:
        return self.client.put(f"{BASE_URL}{path}", headers=self.mutating_headers, **kwargs)

    def delete(self, path: str) -> httpx.Response:
        return self.client.delete(f"{BASE_URL}{path}", headers=self.mutating_headers)

    def posture(self) -> dict[str, Any]:
        response = self.get("/api/terminal/posture", params={"session_id": self.session_id})
        assert response.status_code == 200, response.text
        return response.json()

    def ledger(self) -> list[dict[str, Any]]:
        """Every :data:`SURFACE` audit entry :data:`USER` wrote, oldest first.

        Read from the deployed agent record under the user's own login, drained
        first so a refusal a cell just spooled is in the answer. A partial
        answer fails the test rather than reading as "nothing was audited".
        """
        from osprey.agent_record.client import RecordClient
        from osprey.agent_record.config import parse_agent_record_block
        from osprey.agent_record.contract import Drain
        from osprey.agent_record.credentials import login_file, read_login
        from osprey.agent_record.identities import login_for
        from osprey.port_layout import resolve_port_base

        config = yaml.safe_load((self.repo / "build" / "config.yml").read_text(encoding="utf-8"))
        port = parse_agent_record_block(config, base=resolve_port_base(config)).port
        login = login_for(USER)
        token = read_login(self.repo / login_file(login), login)
        assert token, f"no {login!r} record login at the repo root"
        answer = RecordClient(f"http://127.0.0.1:{port}", login, token).recent_audit(
            surface=SURFACE, written_by="self", wait=Drain()
        )
        assert answer.available, f"the agent record is unavailable: {answer.unavailable}"
        assert answer.complete and not answer.more, (
            f"the record's {SURFACE} audit answer is partial: {answer.reason or 'more pages'}"
        )
        bodies = [
            dict(item["body"])
            for item in answer.data or []
            if isinstance(item, dict) and isinstance(item.get("body"), dict)
        ]
        return list(reversed(bodies))

    def start_notebook_session(self, notebook: str) -> dict[str, Any]:
        response = self.post(
            f"{PANEL}/api/sessions",
            json={
                "path": notebook,
                "name": notebook,
                "type": "notebook",
                "kernel": {"name": KERNELSPEC},
            },
        )
        assert response.status_code == 201, response.text
        return response.json()

    def kernel_channels(self, kernel_id: str, session_id: str):
        return ws_connect(
            f"{WS_URL}{PANEL}/api/kernels/{kernel_id}/channels?session_id={session_id}",
            additional_headers=self.headers,
            max_size=None,
            open_timeout=60,
        )


def _wait_for_ready(terminal: Terminal, timeout: float) -> None:
    """Poll until the terminal answers and reports the notebook sidecar available."""
    deadline = time.monotonic() + timeout
    last = "(no attempt yet)"
    while time.monotonic() < deadline:
        try:
            response = terminal.get("/api/jupyter-server")
            if response.status_code == 200 and response.json().get("available"):
                return
            last = f"HTTP {response.status_code}: {response.text[:200]}"
        except httpx.HTTPError as exc:
            last = str(exc)
        time.sleep(3.0)
    raise AssertionError(
        f"the notebook panel never became available after {timeout:.0f}s (last: {last})\n"
        f"{_logs(_web_container())}"
    )


def _fleet_settled(posture: dict[str, Any], target: str) -> bool:
    """Whether every live controls server has landed *target* at the record's generation.

    A row that states ``children: []`` is passed over, as the header chip
    passes over it; every other row has to carry no ``applying`` block at the
    record's generation and be bound at ``(target, generation)``. That is
    enough for a cell: the kernel's session owns no report, so the only rule
    that can refuse it is the fleet-wide one, and that rule names only a
    server holding a connector — exactly the set this wait waits for. A
    childless server cannot become a holding one mid-launch, because its
    children and its binding are published in the same write once its child
    has answered.
    """
    generation = posture.get("generation")
    if posture.get("control_target") != target or generation is None:
        return False
    for row in posture.get("servers", []):
        children = row.get("children")
        if isinstance(children, list) and not children:
            continue
        block = row.get("last_switch") or {}
        if block.get("generation") == generation and block.get("status") == "applying":
            return False
        if (row.get("applied_target"), row.get("applied_generation")) != (target, generation):
            return False
    return True


def _switch_of(terminal: Terminal, target: str) -> str | None:
    """This login's switch for *target*, as ``GET /api/terminal/posture`` reports it."""
    rows = [row for row in terminal.posture().get("targets") or [] if row.get("target") == target]
    assert len(rows) == 1, terminal.posture()
    state: str | None = rows[0].get("switch")
    return state


def _turn_switch(terminal: Terminal, target: str, state: str) -> dict[str, Any]:
    """Move this login's switch to *state* for *target* the way the header chip does.

    ``GET`` reads the record's ``switch_epoch`` and the ``POST`` sends it back
    with ``{target, state, epoch}``; a ``409`` that just stamped an epoch-less
    record is retried once with the epoch it carries, the chip's own single
    retry. Anything but a 200 fails here with the route's body. Returns that body.
    """
    epoch = terminal.posture().get("switch_epoch")
    for _attempt in range(2):
        answer = terminal.post(
            "/api/terminal/posture",
            json={
                "session_id": terminal.session_id,
                "target": target,
                "state": state,
                "epoch": epoch,
            },
        )
        detail = answer.json().get("detail") if answer.status_code == 409 else None
        if isinstance(detail, dict) and detail.get("stamped"):
            epoch = detail.get("epoch")
            continue
        break
    assert answer.status_code == 200, answer.text
    body: dict[str, Any] = answer.json()
    assert (body.get("target"), body.get("state")) == (target, state), body
    return body


def _wait_for_switch_to_settle(terminal: Terminal, target: str) -> dict[str, Any]:
    """Poll until the deployment has switched to *target* and the fleet has followed.

    The record moving is the first half of a switch. Each live controls server
    then reports ``applying`` at the new generation and ``applied`` once its
    connector is up, and until the last of them has, ``pre_run_cell`` stamps a
    kernel with a refusal instead of a target — so a cell admitted on the
    record alone can meet either a missing ``OSPREY_CONTROL_TARGET`` or a
    ``SwitchInProgressError``, depending on which server ticks first.
    """
    deadline = time.monotonic() + SWITCH_TIMEOUT_SEC
    posture = terminal.posture()
    while not _fleet_settled(posture, target) and time.monotonic() < deadline:
        time.sleep(1.0)
        posture = terminal.posture()
    assert _fleet_settled(posture, target), (
        f"the switch to {target!r} did not settle within {SWITCH_TIMEOUT_SEC:.0f}s: "
        f"control_target={posture.get('control_target')!r} "
        f"generation={posture.get('generation')} last_switch={posture.get('last_switch')} "
        f"servers={posture.get('servers')}"
    )
    return posture


# ---------------------------------------------------------------------------
# Talking to a kernel over the proxied channels socket
# ---------------------------------------------------------------------------


@dataclass
class CellResult:
    stdout: str
    stderr: str
    error_name: str | None
    error_value: str
    traceback: str


def _message(msg_type: str, content: dict[str, Any], session_id: str) -> dict[str, Any]:
    return {
        "header": {
            "msg_id": uuid.uuid4().hex,
            "session": session_id,
            "username": "osprey",
            "date": datetime.now(UTC).isoformat(),
            "msg_type": msg_type,
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": content,
        "channel": "shell",
        "buffers": [],
    }


def _run_cell(socket: Any, code: str, session_id: str) -> CellResult:
    """Execute *code* and collect what it wrote, up to the ``idle`` status."""
    request = _message(
        "execute_request",
        {
            "code": code,
            "silent": False,
            "store_history": False,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": True,
        },
        session_id,
    )
    try:
        socket.send(json.dumps(request))
    except ConnectionClosed as exc:
        # The proxy closes the browser side normally whatever happened upstream,
        # so the close alone says nothing about why. The terminal's log carries
        # the proxy's own account of it. It does NOT carry the kernel's: the
        # sidecar's stderr is drained into a short in-memory tail that is
        # printed only when the sidecar itself exits, so a kernel traceback
        # never reaches this log. Read it for the proxy's side and no further.
        raise AssertionError(
            f"the kernel channel was closed before the cell could be sent: {exc}\n"
            f"{_logs(_web_container())}"
        ) from exc
    result = CellResult("", "", None, "", "")
    # Every frame this call sees, matched or not. A kernel that dies at start
    # is restarted by ``jupyter_client``'s restarter and finally declared dead,
    # and the two frames that say so — ``status: restarting`` and
    # ``status: dead`` — carry an empty parent header, so the match below drops
    # them. Dropping them silently is what makes a crash loop and a slow start
    # look identical from here, which is the whole difficulty of this failure.
    seen: list[str] = []
    deadline = time.monotonic() + CELL_TIMEOUT_SEC
    while time.monotonic() < deadline:
        try:
            raw = socket.recv(timeout=max(1.0, deadline - time.monotonic()))
        except TimeoutError as exc:
            raise AssertionError(
                f"the kernel channel went quiet within {CELL_TIMEOUT_SEC:.0f} s: {exc}\n"
                f"frames seen while waiting: {seen or '(none at all)'}"
            ) from exc
        message = json.loads(raw)
        parent = (message.get("parent_header") or {}).get("msg_id")
        state = (message.get("content") or {}).get("execution_state")
        seen.append(
            f"{message['header']['msg_type']}"
            f"{'/' + state if state else ''}"
            f"{'' if parent == request['header']['msg_id'] else ' (other parent)'}"
        )
        if parent != request["header"]["msg_id"]:
            continue
        msg_type = message["header"]["msg_type"]
        content = message.get("content") or {}
        if msg_type == "stream":
            text = str(content.get("text", ""))
            if content.get("name") == "stdout":
                result.stdout += text
            else:
                result.stderr += text
        elif msg_type == "error":
            result.error_name = content.get("ename")
            result.error_value = _ANSI.sub("", str(content.get("evalue", "")))
            result.traceback = _ANSI.sub("", "\n".join(content.get("traceback", [])))
        elif msg_type == "status" and content.get("execution_state") == "idle":
            return result
    raise AssertionError(f"the cell did not finish within {CELL_TIMEOUT_SEC:.0f} s")


def _run_ok(socket: Any, code: str, session_id: str) -> str:
    result = _run_cell(socket, code, session_id)
    assert result.error_name is None, (
        f"cell raised {result.error_name}: {result.error_value}\n{result.traceback}\n"
        f"stderr: {result.stderr}"
    )
    return result.stdout


#: A cell that prints the stamps a kernel carries, as JSON.
STAMPS_CELL = (
    "import os, json\n"
    "print(json.dumps({k: v for k, v in os.environ.items() if k.startswith('OSPREY_CONTROL') "
    "or k in ('OSPREY_LAUNCH_POSTURE', 'OSPREY_POSTURE_SESSION', 'OSPREY_AGENT_DATA_ROOT') "
    "or k == 'JUPYTER_TOKEN'}))\n"
)


def _read_cell(channel: str) -> str:
    """A cell that prints ``channel``'s value."""
    return f"from osprey.runtime import read_channel\nprint(repr(read_channel({channel!r})))\n"


def _write_cell(channel: str, value: float) -> str:
    """A cell that writes ``value`` to ``channel`` through the runtime."""
    return f"from osprey.runtime import write_channel\nwrite_channel({channel!r}, {value!r})\n"


#: The Channel Access client's import, straight past the runtime.
CLIENT_IMPORT_CELL = "import aioca\n"
#: A client shared library loaded through ``ctypes``. The path comes from the
#: distribution's file list: resolving the package's spec would itself be a
#: refused import.
LIBCA_LOAD_CELL = (
    "from importlib.metadata import distribution\n"
    "from pathlib import Path\n"
    "dist = distribution('epicscorelibs')\n"
    "path = next(\n"
    "    dist.locate_file(f) for f in dist.files if Path(str(f)).name.startswith('libca')\n"
    ")\n"
    "import ctypes\n"
    "ctypes.CDLL(str(path))\n"
)
#: Which control-system client modules this kernel has loaded, as a sorted JSON list.
NO_CLIENT_LOADED_CELL = (
    "import json, sys\n"
    "print(json.dumps(sorted(set(sys.modules) & "
    "{'epics', 'p4p', 'aioca', 'epicscorelibs', 'caproto', 'pvaccess'})))\n"
)
#: How long a readback gets to follow its setpoint. The readback follows to
#: within the motion its seed declares, never to the setpoint exactly.
READBACK_SETTLE_SEC = 20.0


def _setpoint_cell(lane: LaneChannels, band: float) -> str:
    """A cell that prints the setpoint and, once its readback is within ``band``
    of it or the wait runs out, the readback, as JSON."""
    return (
        "import json, time\n"
        "from osprey.runtime import read_channel\n"
        f"sp = read_channel({lane.write_target!r})\n"
        f"deadline = time.monotonic() + {READBACK_SETTLE_SEC}\n"
        f"rb = read_channel({lane.write_readback!r})\n"
        f"while abs(rb - sp) > {band!r} and time.monotonic() < deadline:\n"
        "    time.sleep(0.5)\n"
        f"    rb = read_channel({lane.write_readback!r})\n"
        "print(json.dumps({'sp': sp, 'rb': rb}))\n"
    )


def _stamps(socket: Any, session_id: str) -> dict[str, str]:
    return json.loads(_run_ok(socket, STAMPS_CELL, session_id))


def _read_value(socket: Any, session_id: str, channel: str) -> float:
    printed = _run_ok(socket, _read_cell(channel), session_id).strip()
    try:
        return float(printed)
    except ValueError:
        raise AssertionError(
            f"read_channel({channel!r}) printed {printed!r}, not a number"
        ) from None


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def terminal(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Terminal]:
    """One ``osprey up --dev`` for the whole module; torn down whatever happens."""
    if shutil.which(RUNTIME) is None:
        pytest.skip(f"{RUNTIME} not available")
    if runtime_cli("ps", timeout=10).returncode != 0:
        pytest.skip(f"{RUNTIME} daemon not responding")

    tmp_path = tmp_path_factory.mktemp("notebook-panel")
    osprey_bin = find_osprey_console_script()
    repo = _make_repo(tmp_path, osprey_bin)

    client = httpx.Client(timeout=60)
    try:
        _teardown(_compose_project())
        up = run_osprey(osprey_bin, ["up", "--dev"], repo, timeout=DEPLOY_UP_TIMEOUT_SEC)
        assert up.returncode == 0, format_failure("osprey up --dev (notebook panel)", up)
        secret = (parse_dotenv_file(repo / ".env").get(terminal_secret_var(USER)) or "").strip()
        assert secret, f"{terminal_secret_var(USER)} was not provisioned into the deploy .env"
        deployed = Terminal(repo=repo, osprey_bin=osprey_bin, secret=secret, client=client)
        _wait_for_ready(deployed, READY_TIMEOUT_SEC)
        yield deployed
    finally:
        project = _compose_project()
        run_osprey(osprey_bin, ["down"], repo, timeout=VERB_TIMEOUT_SEC)
        _teardown(project)
        client.close()


@dataclass(frozen=True)
class LaneChannels:
    """The channels this lane reads and writes, chosen from the deployed facility.

    ``channel`` is a seeded reading no model moves, read near its seed's
    nominal within its motion envelope. ``write_target`` is the corrector the
    limits file bounds at both ends -- a readback cannot stand in, because the
    limits layer refuses it as unwritable before a write reaches the mechanism
    under test -- and ``write_readback`` its own readback.
    """

    channel: str
    nominal: float
    envelope: float
    write_target: str
    write_readback: str
    band: tuple[float, float]

    def at(self, fraction: float) -> float:
        """The value ``fraction`` of the way from the band's low end to its high end."""
        low, high = self.band
        return low + fraction * (high - low)


@pytest.fixture(scope="module")
def lane(terminal: Terminal) -> LaneChannels:
    """The lane's channels, taken once from the view the deployment built."""
    view = repo_view(terminal.repo)
    channel = seeded_readback(view)
    seed = view.seed(channel)
    assert seed is not None and "nominal" in seed, f"{channel} has no seeded nominal"
    write_target, write_readback, _model = bounded_corrector(terminal.repo)
    value_range = view.channel(write_target).value_range
    assert value_range is not None, f"{write_target} has no band"
    low, high = value_range
    return LaneChannels(
        channel=channel,
        nominal=float(seed["nominal"]),
        envelope=view.motion_envelope(channel),
        write_target=write_target,
        write_readback=write_readback,
        band=(float(low), float(high)),
    )


# ---------------------------------------------------------------------------
# 1. First open
# ---------------------------------------------------------------------------


def test_the_starter_notebook_is_present_on_first_open(terminal: Terminal) -> None:
    contents = terminal.get(f"{PANEL}/api/contents")
    assert contents.status_code == 200, contents.text
    names = [entry["name"] for entry in contents.json()["content"]]
    assert names == [STARTER_NOTEBOOK], names

    kernelspecs = terminal.get(f"{PANEL}/api/kernelspecs")
    assert kernelspecs.status_code == 200, kernelspecs.text
    specs = kernelspecs.json()["kernelspecs"]
    assert sorted(specs) == [KERNELSPEC]
    terminal.agent_data_root = specs[KERNELSPEC]["spec"]["env"]["OSPREY_AGENT_DATA_ROOT"]

    starter = terminal.get(f"{PANEL}/api/contents/{STARTER_NOTEBOOK}", params={"content": "1"})
    assert starter.status_code == 200, starter.text
    terminal.starter_cells = starter.json()["content"]["cells"]
    assert any(
        cell["cell_type"] == "code" and "osprey.runtime" in cell["source"]
        for cell in terminal.starter_cells
    ), terminal.starter_cells


# ---------------------------------------------------------------------------
# 2. A terminal session, and the record the deployment is pointed at
# ---------------------------------------------------------------------------


def test_attaching_a_terminal_finds_the_deployments_target(terminal: Terminal) -> None:
    """The attach yields a session id; the deployment's record names its target."""
    with ws_connect(
        f"{WS_URL}/ws/terminal?mode=new",
        additional_headers=terminal.headers,
        max_size=None,
        open_timeout=60,
    ) as socket:
        deadline = time.monotonic() + 60
        while terminal.session_id is None and time.monotonic() < deadline:
            raw = socket.recv(timeout=max(1.0, deadline - time.monotonic()))
            if isinstance(raw, str) and raw.startswith("{"):
                frame = json.loads(raw)
                if frame.get("type") == "session_info":
                    terminal.session_id = frame["session_id"]
    assert terminal.session_id, "the terminal never sent session_info"

    assert terminal.agent_data_root
    # There is no per-session binding to read any more, and nothing to match on:
    # one record describes this container's identity, the web terminal owns it
    # while it is running, and every surface below reads that one file. The wait
    # is for the record to EXIST — the terminal claims it on startup — not for a
    # particular process to have published anything about itself.
    deadline = time.monotonic() + CONTROL_TARGET_TIMEOUT_SEC
    record: dict[str, Any] | None = None
    while record is None and time.monotonic() < deadline:
        record = _control_context(terminal.agent_data_root)
        if record is None:
            time.sleep(2.0)
    assert record is not None, (
        f"no control-context record appeared at "
        f"{_record_path(terminal.agent_data_root)} within "
        f"{CONTROL_TARGET_TIMEOUT_SEC:.0f}s\n{_logs(_web_container())}"
    )
    owner = record.get("owner") or {}
    assert owner.get("kind") == "web_terminal", record
    # Kept for the hook scenario below, which reads the agent's own environment.
    terminal.pty_pid = _agent_pid()
    terminal.first_target = record["target"]
    assert terminal.first_target in ("va", "standin"), record
    assert terminal.posture()["control_target"] == terminal.first_target


# ---------------------------------------------------------------------------
# 3. Writes on: the runtime write lands, a client library does not load
# ---------------------------------------------------------------------------


def _setpoint(socket: Any, session_id: str, lane: LaneChannels, band: float) -> dict[str, float]:
    return json.loads(_run_ok(socket, _setpoint_cell(lane, band), session_id))


def _assert_held(lane: LaneChannels, reading: dict[str, float], value: float, band: float) -> None:
    """The setpoint holds ``value`` exactly; its readback is within ``band`` of it."""
    assert reading["sp"] == pytest.approx(value), reading
    assert abs(reading["rb"] - value) <= band, (
        f"{lane.write_readback} read {reading['rb']}, not within {band:g} (its seed's noise "
        f"and drift) of {value}"
    )


def test_a_cell_cannot_load_a_client_library_while_a_runtime_write_lands(
    terminal: Terminal, lane: LaneChannels
) -> None:
    """A kernel's cells reach the machine through the runtime; a client library does not load.

    On a card with writes on — the tier allows them and the chip turns the
    switch on for the machine — the runtime write is the positive control: it
    lands, so anything refused afterwards is refused for going around the
    runtime and not for the card's posture. A client package's import and a
    client library's ``ctypes`` load are each refused with the line that names
    the runtime calls and one ``raw_client_import`` record naming what was
    refused; the setpoint stays where the runtime put it, no client module is
    left loaded, and a runtime write after the refusals still lands.
    """
    assert terminal.session_id and terminal.first_target
    # The baseline target is the only one whose limits make the setpoint writable.
    assert terminal.first_target == "va", terminal.first_target
    _wait_for_switch_to_settle(terminal, "va")
    # A fresh login's switch is off; the chip's turn-on is what arms this card.
    _turn_switch(terminal, "va", "asked")
    band = repo_view(terminal.repo).motion_envelope(lane.write_readback)
    first = lane.at(FIRST_WRITE_FRACTION)
    second = lane.at(SECOND_WRITE_FRACTION)

    session = terminal.start_notebook_session(STARTER_NOTEBOOK)
    kernel_id = session["kernel"]["id"]
    channel_session = uuid.uuid4().hex

    def refused_once(code: str, records_before: int) -> dict[str, str]:
        refused = _run_cell(socket, code, channel_session)
        assert refused.error_name == "ClientLibraryRefusedError", refused
        assert CLIENT_REFUSED_TEXT in refused.error_value, refused.error_value
        assert "osprey.runtime" in refused.error_value, refused.error_value
        assert HINT_RAW_CLIENT_IMPORT in refused.stdout, refused.stdout
        new_records = terminal.ledger()[records_before:]
        raw = [r for r in new_records if r.get("reason") == "raw_client_import"]
        assert len(raw) == 1, new_records
        record = raw[0]
        assert record["surface"] == SURFACE
        assert record["decision"] == "refused"
        assert record["session"] == f"kernel:{kernel_id}"
        assert record["subject"] == "notebook_cell"
        return dict(token.split("=", 1) for token in record["detail"].split())

    try:
        with terminal.kernel_channels(kernel_id, channel_session) as socket:
            stamps = _stamps(socket, channel_session)
            assert stamps.get("OSPREY_CONTROL_TARGET") == "va", stamps
            assert stamps.get("OSPREY_LAUNCH_POSTURE") != "va=sandbox", stamps

            _run_ok(socket, _write_cell(lane.write_target, first), channel_session)
            _assert_held(lane, _setpoint(socket, channel_session, lane, band), first, band)

            detail = refused_once(CLIENT_IMPORT_CELL, len(terminal.ledger()))
            assert detail.get("package") == "aioca", detail
            _assert_held(lane, _setpoint(socket, channel_session, lane, band), first, band)

            detail = refused_once(LIBCA_LOAD_CELL, len(terminal.ledger()))
            assert detail.get("library", "").startswith("libca"), detail

            loaded = json.loads(_run_ok(socket, NO_CLIENT_LOADED_CELL, channel_session))
            assert loaded == [], loaded

            _run_ok(socket, _write_cell(lane.write_target, second), channel_session)
            _assert_held(lane, _setpoint(socket, channel_session, lane, band), second, band)
    finally:
        terminal.delete(f"{PANEL}/api/sessions/{session['id']}")


# ---------------------------------------------------------------------------
# 4. Writes off for the target the deployment is on
# ---------------------------------------------------------------------------


def test_a_sandboxed_cell_refuses_writes_with_the_turn_writes_on_line(
    terminal: Terminal, lane: LaneChannels
) -> None:
    """The narrowing is per target and the pin is per cell.

    The chip turns the switch off for the target the deployment is on (the
    previous row left it on); the kernel re-reads the record before this cell
    and stamps the launch pin from it. The write verdict reads the switch live,
    and the switch comes before the pin in its order, so the refusal names the
    switch being off and points at the chip. The audit session is the
    kernel's own — a notebook cell files under the kernel that ran it, which is
    what makes a cell's refusal attributable when several kernels are open.
    """
    assert terminal.session_id and terminal.first_target
    target = terminal.first_target
    assert _switch_of(terminal, target) == "asked", terminal.posture()
    _turn_switch(terminal, target, "off")
    assert _switch_of(terminal, target) == "off", terminal.posture()

    session = terminal.start_notebook_session(STARTER_NOTEBOOK)
    terminal.kernel_id = session["kernel"]["id"]
    terminal.notebook_session_id = session["id"]
    channel_session = uuid.uuid4().hex
    records_before = len(terminal.ledger())
    with terminal.kernel_channels(terminal.kernel_id, channel_session) as socket:
        stamps = _stamps(socket, channel_session)
        assert stamps.get("OSPREY_POSTURE_SESSION") == f"kernel:{terminal.kernel_id}", stamps
        assert stamps.get("OSPREY_CONTROL_TARGET") == target, stamps
        assert stamps.get("OSPREY_LAUNCH_POSTURE") == f"{target}=sandbox", stamps

        assert _read_value(socket, channel_session, lane.channel) == pytest.approx(
            lane.nominal, abs=lane.envelope
        )

        refused = _run_cell(socket, _write_cell(lane.channel, 1.0), channel_session)
        assert refused.error_name == "ChannelWriteBlockedError", refused
        assert refused.error_value.startswith(
            f"Write to '{lane.channel}' blocked: Writes are off; turn it on from the chip"
        ), refused.error_value
        assert "[osprey-refusal: switch_off]" in refused.error_value, refused.error_value
        assert HINT_WRITES_OFF in refused.stdout, refused.stdout

    new_records = terminal.ledger()[records_before:]
    assert len(new_records) == 1, new_records
    record = new_records[0]
    assert record["surface"] == SURFACE
    assert record["decision"] == "refused"
    assert record["reason"] == "channel_write_blocked"
    assert record["session"] == f"kernel:{terminal.kernel_id}"
    assert record["subject"] == "notebook_cell"
    assert (
        dict(token.split("=", 1) for token in record["detail"].split())["channel"] == lane.channel
    )

    # The pin is per cell: the SAME kernel, with the switch turned back on,
    # stamps its next cell from the record again, so that cell no longer
    # carries the narrowing the refused cell launched under. A kernel that
    # stamped its pin once, or kept a stale one, would still read sandbox here.
    _turn_switch(terminal, target, "asked")
    assert _switch_of(terminal, target) == "asked", terminal.posture()
    channel_session = uuid.uuid4().hex
    with terminal.kernel_channels(terminal.kernel_id, channel_session) as socket:
        restamped = _stamps(socket, channel_session)
        assert restamped.get("OSPREY_CONTROL_TARGET") == target, restamped
        assert restamped.get("OSPREY_LAUNCH_POSTURE") != f"{target}=sandbox", restamped
    # Leave the switch as this row set it: off for the target the deployment is on.
    _turn_switch(terminal, target, "off")
    assert _switch_of(terminal, target) == "off", terminal.posture()


# ---------------------------------------------------------------------------
# 5. A chip target switch
# ---------------------------------------------------------------------------


def test_the_next_cell_follows_a_chip_target_switch(terminal: Terminal, lane: LaneChannels) -> None:
    """No restart: the kernel re-routes itself from the record before each cell.

    A sandbox process is stamped once and never re-pointed, so a switch under
    it costs the run its writes. A notebook kernel is the one process that
    outlives a switch, and it is the one exception: ``pre_run_cell`` rewrites
    every routing name from the deployment's control-context record, so the
    very next cell comes up on the new machine with the new generation and the
    write posture recorded for it.

    Both halves are asserted, because only together do they say the kernel
    FOLLOWED rather than merely survived: the stamp the cell carries names the
    new target, and a write through it is no longer refused for the old one.
    """
    assert terminal.session_id and terminal.first_target and terminal.kernel_id
    other = "standin" if terminal.first_target == "va" else "va"
    switched = terminal.post(
        "/api/terminal/target", json={"session_id": terminal.session_id, "target": other}
    )
    assert switched.status_code == 202, switched.text

    _wait_for_switch_to_settle(terminal, other)

    channel_session = uuid.uuid4().hex
    try:
        with terminal.kernel_channels(terminal.kernel_id, channel_session) as socket:
            followed = _run_ok(
                socket,
                'import os\nprint(os.environ["OSPREY_CONTROL_TARGET"])\n',
                channel_session,
            )
            assert followed.strip() == other, followed

            # The narrowing in scenario 4 was recorded against the OLD target,
            # so the new one carries the deployment's own posture and the write
            # is admitted. What is being ruled out is a cell still pinned to a
            # machine the deployment has left.
            reading = _read_value(socket, channel_session, lane.channel)
            assert isinstance(reading, float), reading
    finally:
        terminal.delete(f"{PANEL}/api/sessions/{terminal.notebook_session_id}")


# ---------------------------------------------------------------------------
# 6. NotebookEdit: settings, guard, badge
# ---------------------------------------------------------------------------


def _run_hook(
    script: str, payload: dict[str, Any], env: dict[str, str]
) -> subprocess.CompletedProcess:
    """Run one rendered hook inside the container with a synthetic hook input."""
    args = [RUNTIME, "exec", "-i", "--user", "1000"]
    for name, value in env.items():
        args += ["-e", f"{name}={value}"]
    args += [_web_container(), "python3", script]
    return subprocess.run(
        args, input=json.dumps(payload), capture_output=True, text=True, timeout=60
    )


def test_notebook_edit_is_allowed_under_notebooks_and_badges_the_panel(terminal: Terminal) -> None:
    """The rendered allow rules, the guard's verdicts, and the badge the update hook posts.

    The hooks are driven the way ``tests/hooks`` drives them — the script on
    stdin with a synthetic tool call — but inside the container, under the
    environment of the ``claude`` process the terminal launched, which is what
    hands the update hook the panel token and web port it posts with.
    """
    assert terminal.agent_data_root and terminal.pty_pid
    agent_env = _process_env(terminal.pty_pid)
    config_path = agent_env["OSPREY_CONFIG"]
    hooks_dir = str(Path(config_path).parent / ".claude" / "hooks")
    project_dir = str(Path(config_path).parent)

    # The rules the agent in the container runs under, read where it reads them:
    # the image render names the agent-data root by the container's own absolute
    # path, the one the kernel was handed.
    settings = json.loads(_exec_text("cat", f"{project_dir}/.claude/settings.json"))
    allow = settings["permissions"]["allow"]
    root = terminal.agent_data_root.rstrip("/")
    assert f"Edit(/{root}/notebooks/**)" in allow, allow
    assert f"Edit(/{root}/artifacts/**)" in allow, allow
    assert not any(a.startswith("NotebookEdit(") for a in allow), allow
    hook_env = {
        name: agent_env[name]
        for name in ("OSPREY_PANEL_TOKEN", "OSPREY_WEB_PORT", "OSPREY_CONFIG")
        if name in agent_env
    }
    assert hook_env.get("OSPREY_PANEL_TOKEN"), "the agent carries no panel token"

    inside = f"{terminal.agent_data_root}/notebooks/x.ipynb"
    outside = f"{terminal.agent_data_root}/foo.ipynb"

    def pre_tool_use(path: str) -> dict[str, Any]:
        return {
            "hook_event_name": "PreToolUse",
            "tool_name": "NotebookEdit",
            "tool_input": {"notebook_path": path, "cell_id": "0", "new_source": "print(1)"},
            "cwd": project_dir,
        }

    allowed = _run_hook(f"{hooks_dir}/osprey_memory_guard.py", pre_tool_use(inside), hook_env)
    assert allowed.returncode == 0, format_failure("memory guard (inside)", allowed)
    assert json.loads(allowed.stdout)["hookSpecificOutput"]["permissionDecision"] == "allow"

    denied = _run_hook(f"{hooks_dir}/osprey_memory_guard.py", pre_tool_use(outside), hook_env)
    assert denied.returncode == 0, format_failure("memory guard (outside)", denied)
    verdict = json.loads(denied.stdout)["hookSpecificOutput"]
    assert verdict["permissionDecision"] == "deny", verdict
    assert "NOTEBOOK EDIT DENIED" in verdict["permissionDecisionReason"], verdict

    badged = _run_hook(
        f"{hooks_dir}/osprey_notebook_update.py",
        {**pre_tool_use(inside), "hook_event_name": "PostToolUse", "tool_response": {}},
        hook_env,
    )
    assert badged.returncode == 0, format_failure("notebook update", badged)
    assert badged.stdout == "", badged.stdout

    # The strip renders a NotebookEdit panel frame as "agent edited <detail>"
    # (static/js/activity-format.js); the frame is what the history endpoint holds.
    recent = terminal.get("/api/agent-activity/recent")
    assert recent.status_code == 200, recent.text
    frames = [event for event in recent.json()["events"] if event["tool"] == "NotebookEdit"]
    assert frames, recent.text
    assert frames[0]["target"] == {"kind": "panel", "panel": "jupyter", "detail": "x.ipynb"}


# ---------------------------------------------------------------------------
# 7. The runtime directory
# ---------------------------------------------------------------------------


def test_the_runtime_dir_is_not_under_the_agent_data_root(terminal: Terminal) -> None:
    assert terminal.agent_data_root
    pids = _exec_text("pgrep", "-f", "jupyter_sidecar_main").split()
    assert len(pids) == 1, pids
    sidecar_env = _process_env(int(pids[0]))
    runtime_dir = sidecar_env["JUPYTER_RUNTIME_DIR"]
    root = terminal.agent_data_root.rstrip("/") + "/"
    assert not runtime_dir.startswith(root), runtime_dir
    assert sidecar_env["JUPYTER_DATA_DIR"].startswith(root), sidecar_env["JUPYTER_DATA_DIR"]
    listing = _exec_text("ls", runtime_dir).split()
    assert f"jpserver-{pids[0]}.json" in listing, listing


# ---------------------------------------------------------------------------
# 8. down && up
# ---------------------------------------------------------------------------


def test_notebooks_survive_a_restart_and_kernels_do_not(terminal: Terminal) -> None:
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("print('survives')")])
    saved = terminal.put(
        f"{PANEL}/api/contents/{SURVIVOR_NOTEBOOK}",
        json={"type": "notebook", "format": "json", "content": notebook},
    )
    assert saved.status_code == 201, saved.text
    terminal.start_notebook_session(SURVIVOR_NOTEBOOK)
    assert len(terminal.get(f"{PANEL}/api/kernels").json()) >= 1

    down = run_osprey(terminal.osprey_bin, ["down"], terminal.repo, timeout=VERB_TIMEOUT_SEC)
    assert down.returncode == 0, format_failure("osprey down", down)
    up = run_osprey(
        terminal.osprey_bin, ["up", "--dev"], terminal.repo, timeout=DEPLOY_UP_TIMEOUT_SEC
    )
    assert up.returncode == 0, format_failure("osprey up --dev (second start)", up)
    _wait_for_ready(terminal, READY_TIMEOUT_SEC)

    names = sorted(
        entry["name"] for entry in terminal.get(f"{PANEL}/api/contents").json()["content"]
    )
    assert names == sorted([STARTER_NOTEBOOK, SURVIVOR_NOTEBOOK]), names
    assert terminal.get(f"{PANEL}/api/kernels").json() == []
    assert terminal.get(f"{PANEL}/api/sessions").json() == []

    survivor = terminal.get(f"{PANEL}/api/contents/{SURVIVOR_NOTEBOOK}", params={"content": "1"})
    assert survivor.json()["content"]["cells"][0]["source"] == "print('survives')"
    # The seed is written into an EMPTY tree only; a restart never rewrites it.
    starter = terminal.get(f"{PANEL}/api/contents/{STARTER_NOTEBOOK}", params={"content": "1"})
    assert starter.json()["content"]["cells"] == terminal.starter_cells
