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

from osprey.deployment.web_terminals.roster import CHANGE_PROPOSALS_PANEL_ID
from osprey.interfaces._app_setup import configure_interface_app
from osprey.interfaces.change_proposals import app as service
from osprey.interfaces.web_auth import WebCredentials
from osprey.interfaces.web_terminal.routes import settings_changes, settings_page
from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV
from tests.fixtures.settings_walk import ADMIN, LOGINS, Walk
from tests.interfaces.change_proposals.fakes import FakeForge

__all__ = [
    "SERVICE_URL",
    "WalkTerminals",
    "declares_service",
    "open_walk",
    "operator_secret",
    "panel_token",
    "service_app",
]

#: Where the in-process admin terminal finds the service: loopback, so the
#: proxy hands it the terminal's credentials.
SERVICE_URL: Final = "http://127.0.0.1:8291"
#: The terminal app's static assets, which the gate's mounts serve.
_STATIC = Path(settings_page.__file__).resolve().parents[1] / "static"


def operator_secret(login: str) -> str:
    """The operator secret of ``login``'s terminal: what its person's browser holds."""
    return f"walk-operator-{login}-" + "s" * 32


def panel_token(login: str) -> str:
    """The panel token of ``login``'s terminal: what its assistant's tools hold."""
    return f"walk-panel-{login}-" + "p" * 32


def declares_service(render: Path) -> bool:
    """Whether ``render``'s config declares the change-proposals service's entry."""
    config = yaml.safe_load((render / "config.yml").read_text(encoding="utf-8")) or {}
    panels = (config.get("web") or {}).get("panels") or {}
    return CHANGE_PROPOSALS_PANEL_ID in panels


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
        service_paths: Every path the admin terminal called on the service.
        service_answers: Each call's path, status and body, in order.
    """

    walk: Walk
    store_root: Path
    forge: FakeForge | None
    clients: dict[str, TestClient]
    service_paths: list[str] = field(default_factory=list)
    service_answers: list[tuple[str, int, bytes]] = field(default_factory=list)

    def person(self, login: str, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """A request from ``login``'s person: the operator secret."""
        headers = {**kwargs.pop("headers", {}), "x-osprey-terminal-secret": operator_secret(login)}
        return self.clients[login].request(method, path, headers=headers, **kwargs)

    def assistant(self, login: str, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """A request from ``login``'s assistant: the panel token, as the draft tool sends it."""
        headers = {**kwargs.pop("headers", {}), "authorization": f"Bearer {panel_token(login)}"}
        return self.clients[login].request(method, path, headers=headers, **kwargs)


def _terminal(walk: Walk, login: str, proxy: httpx.AsyncBaseTransport | None) -> TestClient:
    render = walk.render(login)
    state: dict[str, Any] = {
        "web_credentials": WebCredentials(
            operator_secret=operator_secret(login),
            panel_token=panel_token(login),
            roster_secrets=(),
            roster_owners=(),
        )
    }
    if proxy is not None and declares_service(render):
        state["custom_panels"] = [
            {"id": CHANGE_PROPOSALS_PANEL_ID, "url": SERVICE_URL, "configDefined": True}
        ]
        state["proxy_client"] = httpx.AsyncClient(transport=proxy, trust_env=False)
    app = FastAPI()
    app.include_router(settings_changes.router)
    app.include_router(settings_page.router)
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
    """Start every login's terminal over ``store_root``, and the service when declared.

    The service holds a fake forge with the deployment's repository as its base
    branch. Without a declared service no service runs, and the admin's
    terminal reaches none.
    """
    store_root.mkdir(parents=True, exist_ok=True)
    forge = FakeForge(walk.repository) if walk.service else None
    recorder = _Recorder(service_app(store_root, forge)) if forge is not None else None
    proxy = httpx.ASGITransport(app=recorder) if recorder is not None else None
    with _environment({STORE_ROOT_ENV: str(store_root), ADMINS_ENV: ADMIN}):
        clients = {login: _terminal(walk, login, proxy) for login in LOGINS}
        terminals = WalkTerminals(
            walk=walk,
            store_root=store_root,
            forge=forge,
            clients=clients,
            service_paths=recorder.paths if recorder is not None else [],
            service_answers=recorder.answers if recorder is not None else [],
        )
        try:
            yield terminals
        finally:
            for client in clients.values():
                client.close()
