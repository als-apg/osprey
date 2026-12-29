"""A deployment of the application on this host: machine, archive, backend and terminals.

The machine is soft IOCs and the archive an HTTP server, all on 127.0.0.1. The backend
is the application's own process, started as its container starts it. Each login has a
real web terminal, and every request goes through its proxy.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import yaml
from machine_state_app import APP_NAME
from machine_state_app.store import STATE_DIRS_ENV

import osprey
from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER
from osprey.interfaces.web_auth import (
    ROSTER_ACCEPT_ENV,
    ROSTER_OWNERS_ENV,
    ROSTER_SECRET_ENV_PREFIX,
    WebCredentials,
)
from osprey.interfaces.web_terminal.app import _load_panel_config
from osprey_connectors.posture_store import CONTROL_CONTEXT_TREE_ENV_VAR, CONTROL_TREE_MARKER_NAME
from osprey_connectors.workspace import reset_config_cache
from osprey_connectors_tests._harness._ports import reserved_port
from osprey_connectors_tests._soft_ioc import RecordSpec, SoftIOC
from tests._facility_file import write_facility_file
from tests._live import wait_until
from tests.apps.machine_state._backend import record
from tests.interfaces._hub import hub_server

LOGINS = ("alice", "bob")
_APP_ROOT = Path(osprey.__file__).parent / "profiles" / "presets" / "apps" / APP_NAME
#: Long enough for a loaded host; it only bounds a hang.
_PATIENCE_S = 120.0
#: The backend as its container starts it.
_AS_SHIPPED = ("-m", "machine_state_app.server")
#: The same with room for the reader's child to start on a loaded host. It is still
#: below the panel's own 60 s, so the backend is the one that answers.
_PATIENT = (
    "-c",
    "from machine_state_app import live, server; "
    "live.DEADLINE_S, live._START_TIMEOUT_S = 55.0, 40.0; server.main()",
)


@dataclass
class Archive:
    """An Archiver Appliance that answers the two requests of a read at one moment.

    ``samples`` holds the samples of each archived channel: when each was taken, and what
    the channel was from then on. Before the first it has no value. ``asked`` holds the
    channels of every request.
    """

    samples: dict[str, list[tuple[datetime, float | int]]] = field(default_factory=dict)
    asked: list[list[str]] = field(default_factory=list)
    url: str = ""

    def reply(self, path: str, query: dict[str, list[str]], names: list[str]) -> object:
        self.asked.append(names)
        held = {name: self.samples[name] for name in names if name in self.samples}
        if path == "/retrieval/bpl/filterArchivedPVs":
            return list(held)
        assert path == "/retrieval/data/getDataAtTime", path
        at = datetime.fromisoformat(query["at"][0])
        answer = {}
        for name, samples in held.items():
            until = [sample for sample in samples if sample[0] <= at]
            if until:
                taken, value = max(until)
                answer[name] = {
                    "secs": int(taken.timestamp()),
                    "nanos": 0,
                    "val": value,
                    "severity": 0,
                    "status": 0,
                }
        return answer


@contextmanager
def _served(archive: Archive) -> Iterator[None]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            names = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            url = urlsplit(self.path)
            body = json.dumps(archive.reply(url.path, parse_qs(url.query), names)).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    archive.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class Backend:
    """The application's own process, always on the same port."""

    def __init__(self, port: int, env: dict[str, str], log: Path, *, as_shipped: bool) -> None:
        self.url = f"http://127.0.0.1:{port}"
        self._env = {**env, "OSPREY_APP_PORT": str(port)}
        self._log = log
        self._program = _AS_SHIPPED if as_shipped else _PATIENT
        self._process: subprocess.Popen[bytes] | None = None

    @property
    def pid(self) -> int:
        assert self._process is not None
        return self._process.pid

    def start(self) -> None:
        with self._log.open("ab") as log:
            self._process = subprocess.Popen(
                [sys.executable, *self._program],
                env=self._env,
                cwd=self._log.parent,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        wait_until(self._healthy, timeout=_PATIENCE_S, what="a healthy backend")

    def _healthy(self) -> bool:
        assert self._process is not None
        assert self._process.poll() is None, self._log.read_text()
        with contextlib.suppress(httpx.TransportError):
            return httpx.get(f"{self.url}/health", timeout=5.0).is_success
        return False

    def stop(self) -> None:
        """Stop it as a container is stopped, and whatever it left behind."""
        process, self._process = self._process, None
        if process is None:
            return
        process.terminate()
        try:
            process.wait(timeout=30)
        finally:
            # Its own session, so the group holds nothing but what it started.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)


@dataclass(frozen=True)
class Terminal:
    """One login's web terminal, as the Channels tab and the agent reach it."""

    url: str
    operator_secret: str
    panel_token: str

    def ask(self, method: str, route: str, **request: Any) -> httpx.Response:
        """The backend's answer to the person at the page."""
        return httpx.request(
            method,
            f"{self.url}/panel/{APP_NAME}{route}",
            headers={OPERATOR_SECRET_HEADER: self.operator_secret},
            timeout=75.0,
            **request,
        )

    def get(self, route: str, **params: Any) -> Any:
        return self._json(self.ask("GET", route, params=params))

    def post(self, route: str, **body: Any) -> Any:
        return self._json(self.ask("POST", route, json=body))

    @staticmethod
    def _json(answer: httpx.Response) -> Any:
        assert answer.is_success, (answer.status_code, answer.text)
        return answer.json() if answer.content else None


@dataclass(frozen=True)
class Deployment:
    """What a test does something to."""

    config: Path
    states: Path
    control_tree: Path
    archive: Archive
    iocs: tuple[SoftIOC, ...]
    backend: Backend
    terminals: dict[str, Terminal]


def _terminal_panel(projected: dict[str, Any], url: str) -> dict[str, Any]:
    """The application's panel as a terminal reads it from its config."""
    panel = {**projected["web"]["panels"][APP_NAME], "url": url}
    config = {"web": {"panels": {APP_NAME: panel}}}
    with patch("osprey_connectors.workspace.load_osprey_config", return_value=config):
        _, (loaded,), _ = _load_panel_config()
    return loaded


@contextmanager
def deployed(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    projected: dict[str, Any],
    servers: Sequence[Sequence[RecordSpec]],
    listed: Sequence[dict[str, Any]],
    archive: Archive,
    writes: str = "allowed",
    as_shipped: bool = False,
) -> Iterator[Deployment]:
    """Run the whole deployment for the block; both logins are on the real machine.

    Args:
        root: An empty directory for its files.
        monkeypatch: Sets what the terminals, which are in this process, read.
        projected: What the build writes for a login that shows the application.
        servers: The records of each server of the machine.
        listed: The facility's machine-state list.
        archive: Its archive, with what that holds.
        writes: The logins' write tier. The page saves only where it allows writes.
        as_shipped: Keep the application's own time limits, for a test that times it.
    """
    with ExitStack() as running:
        iocs = tuple(
            running.enter_context(SoftIOC(records, workdir=root / f"ioc-{index}"))
            for index, records in enumerate(servers)
        )
        running.enter_context(_served(archive))
        config = root / "config.yml"
        config.write_text(
            yaml.safe_dump(
                {
                    "control_system": _control_system(
                        iocs, unserved=running.enter_context(reserved_port()), writes=writes
                    ),
                    "archiver": {"type": "epics_archiver", "settings": {"url": archive.url}},
                    "apps": projected["apps"],
                }
            )
        )
        write_facility_file(
            root,
            {
                "records/channels.yaml": [{"id": entry["channel"]} for entry in listed],
                "machine_state.yaml": list(listed),
            },
        )
        states, control_tree = root / "states", root / "control-tree"
        states.mkdir()
        control_tree.mkdir()
        (control_tree / CONTROL_TREE_MARKER_NAME).write_text("provisioned\n")
        for login in LOGINS:
            record(control_tree, "live", login)
        secrets = {login: f"{login}-secret-" + "s" * 32 for login in LOGINS}

        backend = Backend(
            running.enter_context(reserved_port()),
            {
                **_plain_environment(),
                "PYTHONPATH": str(_APP_ROOT),
                "OSPREY_CONFIG": str(config),
                "CONFIG_FILE": str(config),
                "OSPREY_APP_NAME": APP_NAME,
                "OSPREY_AGENT_DATA_ROOT": str(root / "backend-data"),
                STATE_DIRS_ENV: str(states),
                CONTROL_CONTEXT_TREE_ENV_VAR: str(control_tree),
                ROSTER_ACCEPT_ENV: "1",
                ROSTER_OWNERS_ENV: ",".join(f"{login.upper()}={login}" for login in LOGINS),
                **{
                    f"{ROSTER_SECRET_ENV_PREFIX}{login.upper()}": secret
                    for login, secret in secrets.items()
                },
            },
            root / "backend.log",
            as_shipped=as_shipped,
        )
        running.callback(backend.stop)
        backend.start()

        # The terminals run in this process, which holds no login's control target.
        monkeypatch.setenv("OSPREY_CONFIG", str(config))
        reset_config_cache()
        running.callback(reset_config_cache)
        monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root / "terminal-data"))
        monkeypatch.delenv(CONTROL_CONTEXT_TREE_ENV_VAR, raising=False)
        terminals = {}
        for login in LOGINS:
            watched = root / f"terminal-{login}"
            watched.mkdir()
            url, hub = running.enter_context(
                hub_server(watched, custom_panels=[_terminal_panel(projected, backend.url)])
            )
            terminal = Terminal(url, secrets[login], f"{login}-panel-token-" + "p" * 32)
            hub.state.config_path = config
            hub.state.web_credentials = WebCredentials(
                operator_secret=terminal.operator_secret, panel_token=terminal.panel_token
            )
            terminals[login] = terminal
        yield Deployment(config, states, control_tree, archive, iocs, backend, terminals)


def _plain_environment() -> dict[str, str]:
    """This process's environment without what names a deployment or a control system."""
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("EPICS_", "OSPREY_")) and key != "CONFIG_FILE"
    }


def _control_system(iocs: Sequence[SoftIOC], *, unserved: int, writes: str) -> dict[str, Any]:
    """The section whose real machine is *iocs*, with a stand-in nobody serves."""

    def gateways(address: str, port: int) -> dict[str, Any]:
        return {"read_only": {"address": address, "port": port, "use_name_server": False}}

    # Searches go to these addresses alone: the connector turns the broadcast off.
    machine = gateways(" ".join(ioc.ca_address for ioc in iocs), iocs[0].ports.ca_server)
    return {
        "type": "epics",
        "writes": writes,
        "connector": {
            "epics": {"timeout_s": 5.0, "gateways": machine},
            "standin": {"timeout_s": 5.0, "gateways": gateways("127.0.0.1", unserved)},
        },
    }


#: A past moment some days ago, as the side of a comparison.
PAST = "at:2026-12-20T08:00:00+00:00"
#: A moment before it and one after it, at which every archived channel was something else.
EARLIER = "at:2026-12-20T05:00:00+00:00"
LATER = "at:2026-12-20T10:00:00+00:00"


def archived(values: dict[str, float | int]) -> Archive:
    """An archive in which the channels had *values* at :data:`PAST`, and only around it.

    A read at another moment, now included, gives other values.
    """
    day = datetime(2026, 12, 20, tzinfo=UTC)

    def samples(value: float | int) -> list[tuple[datetime, float | int]]:
        # A switch goes to its other position.
        other = 1 - value if isinstance(value, int) else value + 10
        return [
            (day.replace(hour=4), other),
            (day.replace(hour=6), value),
            (day.replace(hour=9), other),
        ]

    return Archive({channel: samples(value) for channel, value in values.items()})
