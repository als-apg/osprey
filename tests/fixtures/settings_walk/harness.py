"""The walk deployment's terminals, in process: one per login over one store root.

Each login's terminal is a bare app mounting the settings page and the
settings-changes routes over that login's render, behind the deployment's real
gate (:func:`~osprey.interfaces._app_setup.configure_interface_app`) holding
that terminal's own operator secret and panel token. A request carrying the
operator secret is the person's; one carrying the panel token as a bearer is
the assistant's, which is how the draft tool reaches the tray.

When the admin render declares the change-proposals service, the admin's
terminal reaches the real service app, holding a :class:`FakeForge` whose base
branch is the deployment's repository at build time, through its own panel
resolution and credential injection: the declared entry is moved to loopback,
the shared proxy client carries the call in process, and the service admits the
terminal by the operator secret the proxy injects. The store root and the admin
list are process-wide environment variables, as they are in a terminal's
container, set for the life of :func:`open_walk`.

The admin's live switches are kept the way a deployment keeps them: the
live-switches service owns one store with a directory per admin login, the
admin's terminal reads only its own login directory (``OSPREY_LIVE_SWITCHES_DIR``)
and moves a switch by relaying it to the service through the same proxy client,
and no other login has a store. Each login also has its own state directory
(``OSPREY_STATE_DIR``) and Claude config directory, holding its memory directory,
as each login's container has. The shared login is opened by two people
(:data:`SHARED_PEOPLE`): their requests carry the person as the forwarded opener,
as the front door sends them.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final
from unittest.mock import MagicMock

import httpx
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.agent_runner.project_paths import CLAUDE_CONFIG_DIR_ENV, encode_claude_project_path
from osprey.deployment.web_terminals.roster import (
    CHANGE_PROPOSALS_PANEL_ID,
    LIVE_SWITCHES_PANEL_ID,
)
from osprey.interfaces._app_setup import configure_interface_app
from osprey.interfaces.change_proposals import app as service
from osprey.interfaces.common_middleware import AUDIT_ACCOUNT_HEADER, AUDIT_SUBJECT_HEADER
from osprey.interfaces.live_switches import STORE_ROOT_ENV as SWITCH_STORE_ENV
from osprey.interfaces.live_switches import app as switch_service
from osprey.interfaces.web_auth import WebCredentials
from osprey.interfaces.web_terminal.routes import (
    live_switches,
    safety_switches,
    settings_changes,
    settings_page,
)
from osprey.interfaces.web_terminal.safety_switches import SafetySwitches, store_from_env
from osprey.services.auth_sidecar.revocation import STATE_DIR_ENV
from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV
from tests.fixtures.settings_walk import ADMIN, LOGINS, REGULAR, SHARED, Walk
from tests.fixtures.settings_walk.terminal import register_walk_switches
from tests.interfaces.change_proposals.fakes import FakeForge

__all__ = [
    "SERVICE_URL",
    "SHARED_PEOPLE",
    "SWITCH_SERVICE_URL",
    "WalkTerminals",
    "declares",
    "declares_service",
    "login_environment",
    "open_walk",
    "operator_secret",
    "panel_token",
    "provision_switch_store",
    "service_app",
    "switch_service_app",
]

#: Where the in-process admin terminal finds the service: loopback, so the
#: proxy hands it the terminal's credentials.
SERVICE_URL: Final = "http://127.0.0.1:8291"
#: Where the in-process admin terminal finds the live-switches service.
SWITCH_SERVICE_URL: Final = "http://127.0.0.1:8292"
#: The two people on the roster who open the shared login in the walk.
SHARED_PEOPLE: Final = (REGULAR, "bob")
#: The terminal app's static assets, which the gate's mounts serve.
_STATIC = Path(settings_page.__file__).resolve().parents[1] / "static"


def operator_secret(login: str) -> str:
    """The operator secret of ``login``'s terminal: what its person's browser holds."""
    return f"walk-operator-{login}-" + "s" * 32


def panel_token(login: str) -> str:
    """The panel token of ``login``'s terminal: what its assistant's tools hold."""
    return f"walk-panel-{login}-" + "p" * 32


def declares(render: Path, panel_id: str) -> bool:
    """Whether ``render``'s config declares the panel entry ``panel_id``."""
    config = yaml.safe_load((render / "config.yml").read_text(encoding="utf-8")) or {}
    panels = (config.get("web") or {}).get("panels") or {}
    return panel_id in panels


def declares_service(render: Path) -> bool:
    """Whether ``render``'s config declares the change-proposals service's entry."""
    return declares(render, CHANGE_PROPOSALS_PANEL_ID)


def provision_switch_store(switch_root: Path) -> Path:
    """Create the live-switch store with the admin's login directory, as the build does.

    Returns:
        The admin's login directory: what its terminal reads.
    """
    login_dir = switch_root / ADMIN
    login_dir.mkdir(parents=True, exist_ok=True)
    (login_dir / ".lock").touch()
    return login_dir


def login_environment(walk: Walk, login: str, root: Path) -> dict[str, str]:
    """The directories ``login``'s terminal is handed, created under ``root``.

    Every login gets its own state directory and Claude config directory, with
    the memory directory of its render inside; only the admin gets its own
    directory of the live-switch store under ``root / "live_switches"``.
    """
    home = root / "logins" / login
    state, claude = home / "state", home / "claude"
    memory = claude / "projects" / encode_claude_project_path(walk.render(login)) / "memory"
    state.mkdir(parents=True, exist_ok=True)
    memory.mkdir(parents=True, exist_ok=True)
    environment = {STATE_DIR_ENV: str(state), CLAUDE_CONFIG_DIR_ENV: str(claude)}
    if login == ADMIN:
        environment[SWITCH_STORE_ENV] = str(provision_switch_store(root / "live_switches"))
    return environment


def service_app(store_root: Path, forge: FakeForge | None) -> FastAPI:
    """The change-proposals service over ``store_root``, admitting the admin terminal.

    ``forge`` is the fake forge it holds; ``None`` names none, so it answers
    that pull requests are not set up.
    """
    environment = {STORE_ROOT_ENV: str(store_root), ADMINS_ENV: ADMIN}
    app = service.create_app(env=environment, forge=(lambda: forge) if forge else None)
    app.state.web_credentials = WebCredentials(
        operator_secret="walk-service-" + "o" * 32,
        panel_token="walk-service-panel-" + "p" * 32,
        roster_secrets=(operator_secret(ADMIN),),
        roster_owners=(ADMIN,),
    )
    return app


def switch_service_app(switch_root: Path) -> FastAPI:
    """The live-switches service over ``switch_root``, admitting the admin terminal."""
    app = switch_service.create_app(env={SWITCH_STORE_ENV: str(switch_root), ADMINS_ENV: ADMIN})
    app.state.web_credentials = WebCredentials(
        operator_secret="walk-switches-" + "o" * 32,
        panel_token="walk-switches-panel-" + "p" * 32,
        roster_secrets=(operator_secret(ADMIN),),
        roster_owners=(ADMIN,),
    )
    return app


class _Recorder:
    """Every call that reached the service, in order, with the status and body it answered."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.paths: list[str] = []
        self.answers: list[tuple[str, int, bytes]] = []

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        self.paths.append(path)
        status = [0]
        body: list[bytes] = []

        async def recording(message: dict) -> None:
            if message["type"] == "http.response.start":
                status[0] = message["status"]
            elif message["type"] == "http.response.body":
                body.append(message.get("body", b""))
            await send(message)

        await self.app(scope, receive, recording)
        self.answers.append((path, status[0], b"".join(body)))


@dataclass
class WalkTerminals:
    """The walk's terminals, one client per login, over one store root.

    Attributes:
        walk: The deployment the terminals serve.
        store_root: The request store every terminal shares.
        forge: The fake forge the service holds; ``None`` without the service.
        clients: Each login's terminal.
        switch_root: The live-switch store the live-switches service owns.
        environments: The directories each login's terminal is handed.
        service_paths: Every path the admin terminal called on the service.
        service_answers: Each call's path, status and body, in order.
        switch_paths: Every path the admin terminal called on the live-switches service.
    """

    walk: Walk
    store_root: Path
    forge: FakeForge | None
    clients: dict[str, TestClient]
    switch_root: Path
    environments: dict[str, dict[str, str]] = field(default_factory=dict)
    service_paths: list[str] = field(default_factory=list)
    service_answers: list[tuple[str, int, bytes]] = field(default_factory=list)
    switch_paths: list[str] = field(default_factory=list)

    def person(self, login: str, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """A request from ``login``'s person: the operator secret."""
        headers = {**kwargs.pop("headers", {}), "x-osprey-terminal-secret": operator_secret(login)}
        return self.clients[login].request(method, path, headers=headers, **kwargs)

    def opener(self, person: str, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """A request from ``person`` on the shared login, as the front door forwards it."""
        headers = {
            **kwargs.pop("headers", {}),
            AUDIT_SUBJECT_HEADER: person,
            AUDIT_ACCOUNT_HEADER: SHARED,
        }
        return self.person(SHARED, method, path, headers=headers, **kwargs)

    def assistant(self, login: str, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """A request from ``login``'s assistant: the panel token, as the draft tool sends it."""
        headers = {**kwargs.pop("headers", {}), "authorization": f"Bearer {panel_token(login)}"}
        return self.clients[login].request(method, path, headers=headers, **kwargs)


def _terminal(
    walk: Walk,
    login: str,
    doors: Mapping[str, tuple[str, httpx.AsyncBaseTransport]],
    environment: Mapping[str, str],
) -> TestClient:
    """``login``'s terminal, reaching each door service its render declares.

    ``doors`` holds each door service the walk runs, by panel id: its loopback
    URL and the transport that carries a call to it in process.
    """
    render = walk.render(login)
    switches = SafetySwitches(store_from_env(environment))
    register_walk_switches(switches)
    state: dict[str, Any] = {
        "web_credentials": WebCredentials(
            operator_secret=operator_secret(login),
            panel_token=panel_token(login),
            roster_secrets=(),
            roster_owners=(),
        ),
        "safety_switches": switches,
    }
    declared = {panel: door for panel, door in doors.items() if declares(render, panel)}
    if declared:
        state["custom_panels"] = [
            {"id": panel, "url": url, "configDefined": True} for panel, (url, _) in declared.items()
        ]
        state["proxy_client"] = httpx.AsyncClient(mounts=dict(declared.values()), trust_env=False)
    app = FastAPI()
    app.include_router(settings_changes.router)
    app.include_router(settings_page.router)
    app.include_router(safety_switches.router)
    app.include_router(live_switches.router)
    app.state.broadcaster = MagicMock()
    app.state.project_cwd = str(render)
    app.state.terminal_user = login
    app.state.config_panel_enabled = login == ADMIN
    for name, value in state.items():
        setattr(app.state, name, value)
    configure_interface_app(app, static_dir=_STATIC)
    return TestClient(app, base_url="http://127.0.0.1")


@contextmanager
def _environment(values: Mapping[str, str]) -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def open_walk(walk: Walk, store_root: Path) -> Iterator[WalkTerminals]:
    """Start every login's terminal over ``store_root``, and the services.

    The change-proposals service runs when declared, holding a fake forge with
    the deployment's repository as its base branch; without it the admin's
    terminal reaches none. The live-switches service always runs, over a store
    beside ``store_root``; a terminal reaches it only when its render declares
    it, which the admin's does. Each login's directories are created beside
    ``store_root`` too.
    """
    store_root.mkdir(parents=True, exist_ok=True)
    root = store_root.parent
    environments = {login: login_environment(walk, login, root) for login in LOGINS}
    switch_root = root / "live_switches"
    forge = FakeForge(walk.repository) if walk.service else None
    recorder = _Recorder(service_app(store_root, forge)) if forge is not None else None
    switch_recorder = _Recorder(switch_service_app(switch_root))
    doors: dict[str, tuple[str, httpx.AsyncBaseTransport]] = {
        LIVE_SWITCHES_PANEL_ID: (SWITCH_SERVICE_URL, httpx.ASGITransport(app=switch_recorder))
    }
    if recorder is not None:
        doors[CHANGE_PROPOSALS_PANEL_ID] = (SERVICE_URL, httpx.ASGITransport(app=recorder))
    with _environment({STORE_ROOT_ENV: str(store_root), ADMINS_ENV: ADMIN}):
        clients = {login: _terminal(walk, login, doors, environments[login]) for login in LOGINS}
        terminals = WalkTerminals(
            walk=walk,
            store_root=store_root,
            forge=forge,
            clients=clients,
            switch_root=switch_root,
            environments=environments,
            service_paths=recorder.paths if recorder is not None else [],
            service_answers=recorder.answers if recorder is not None else [],
            switch_paths=switch_recorder.paths,
        )
        try:
            yield terminals
        finally:
            for client in clients.values():
                client.close()
