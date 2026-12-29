"""App factories for the multi-user pages the screenshot registry captures.

Each factory takes no argument and returns an ASGI app a
``standalone_interface`` recipe boots: the page a deployment serves, built by
the code that serves it, on state that never changes between runs.

* :func:`landing_app` and :func:`sign_in_app` — the landing page and the
  password sign-in page of the ``demo`` preset. Both come from one throwaway
  ``osprey init`` + ``osprey build`` (:func:`demo_web_tier`): the landing page
  is the one the build renders, and the sign-in service runs on the environment
  the build gives it. No container starts.
* :func:`history_app` — the history page on a canned agent record, behind a
  stand-in for the web tier that signs the request in as ``alice``.

Two context managers serve ``hermetic_hub`` recipes:

* :func:`activity_hub` — the web terminal with one recorded session behind its
  Activity page.
* :func:`settings_hub` — the admin's web terminal on a built ``demo``
  deployment with change proposals, another login's request waiting and a
  change of the admin's own proposed. Settings has no URL of its own, so the
  ``settings_*`` drivers below take a loaded page into each view of it.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

from docs.screenshots.recipes import ACTIVITY_SESSION, HISTORY_SESSION, SETTINGS_ADMIN

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from docs.screenshots.contact_sheet import HermeticHub
    from fastapi import FastAPI

# The demo pins the light theme; a theme family lets both pages follow the
# browser's colour scheme, so one build serves the light and the dark capture.
_THEME_FAMILY = "main"
_PROJECT_NAME = "docshots-pages"


@dataclass(frozen=True)
class WebTier:
    """What the demo build renders for its web tier."""

    landing_html: str
    auth_env: Mapping[str, str]
    """The sign-in service's environment, as its compose entry carries it."""


@cache
def demo_web_tier() -> WebTier:
    """Render the demo preset's web tier once per run, in a throwaway repo.

    Raises :class:`~docs.screenshots.capture.ScreenshotSkip` when the
    ``osprey`` CLI is missing or a step fails.
    """
    import yaml
    from docs.screenshots.capture import ScreenshotSkip, _run_stack_step

    from osprey.deployment.web_terminals.artifacts import resolve_render_inputs
    from osprey.deployment.web_terminals.render import render_web_terminals

    build_root = Path(tempfile.mkdtemp(prefix="osprey-docshot-pages-"))
    project_dir = build_root / _PROJECT_NAME
    try:
        _run_stack_step(
            [
                "osprey",
                "init",
                str(project_dir),
                "--preset",
                "demo",
                "--no-git",
                "--set",
                f"config.web.theme={_THEME_FAMILY}",
            ],
            cwd=None,
            what="create the demo repo",
        )
        _run_stack_step(
            ["osprey", "build", "--skip-deps", "--dev"], cwd=project_dir, what="build the demo"
        )
        config = yaml.safe_load((project_dir / "build" / "config.yml").read_text(encoding="utf-8"))
        rendered = render_web_terminals(config, **resolve_render_inputs(config, project_dir))
    finally:
        shutil.rmtree(build_root, ignore_errors=True)

    compose = yaml.safe_load(rendered["docker-compose.web.yml"]) or {}
    auth = (compose.get("services") or {}).get("auth") or {}
    auth_env = dict(pair.split("=", 1) for pair in auth.get("environment") or [] if "=" in pair)
    if not auth_env:
        raise ScreenshotSkip("the demo build rendered no sign-in service")
    return WebTier(landing_html=rendered["nginx/landing.html"], auth_env=auth_env)


def landing_app() -> FastAPI:
    """Serve the landing page the demo build renders, at ``/``."""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    html = demo_web_tier().landing_html
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def landing() -> str:
        return html

    return app


def sign_in_app() -> FastAPI:
    """The sign-in service on the demo build's environment.

    The build leaves the signing secret to the deployment's ``.env.auth``; the
    page needs one to be served, and no capture signs in with it.
    """
    from osprey.interfaces.web_auth import mint_secret
    from osprey.services.auth_sidecar.app import ENV_SESSION_SECRET, create_app

    return create_app({**demo_web_tier().auth_env, ENV_SESSION_SECRET: mint_secret()})


# ---------------------------------------------------------------------------
# The history page, on a canned record
# ---------------------------------------------------------------------------

_PERSON = "alice"
_PROMPT = "BPM 5 reads high in x. Is it the orbit or the monitor? Fix it if it is the orbit."
_ANSWER = (
    "BPM 5 reads 0.41 mm in x while BPM 4 and BPM 6 read 0.02 mm and 0.03 mm, so the offset "
    "is local to BPM 5. The 14 A corrector step that would cancel it is outside the "
    "channel's limits (-12 A to 12 A) and was refused. Nothing was written."
)


def _node(kind: str, second: int, body: Any, **extra: Any) -> dict[str, Any]:
    ts = f"2026-01-15T10:15:{second:02d}+00:00"
    return {
        "key": f"{kind}-{second:02d}-{extra.pop('suffix', '')}",
        "kind": kind,
        "ts": ts,
        "person": _PERSON,
        "identity": _PERSON,
        "session_id": HISTORY_SESSION,
        "body": body,
        "incomplete": False,
        "decision": None,
        "result": None,
        "subagent": None,
        **extra,
    }


def _call(
    second: int,
    name: str,
    tool_input: dict[str, Any],
    result: str,
    *,
    decision: str = "accept",
    source: str = "config",
) -> dict[str, Any]:
    return _node(
        "tool_call",
        second,
        {"id": f"toolu-{second:02d}", "name": name, "input": tool_input},
        decision=_node("decision", second, {"decision": decision, "source": source}),
        result=_node(
            "tool_result",
            second,
            {"tool_use_id": f"toolu-{second:02d}", "content": [{"type": "text", "text": result}]},
        ),
    )


def _read(second: int, channel: str, value: str) -> dict[str, Any]:
    return _call(second, "mcp__controls__channel_read", {"channel": channel}, value)


def _timeline() -> list[dict[str, Any]]:
    return [
        _node("prompt", 0, {"text": _PROMPT}),
        _node(
            "thinking",
            2,
            {
                "text": "Read BPM 5 first, then its neighbours. A bump shows on several "
                "monitors; one monitor reading alone points at the monitor."
            },
        ),
        _read(4, "SR:DIAG:BPM:05:POSITION:X", "0.41 mm"),
        _node(
            "tool_call",
            5,
            {
                "id": "toolu-05",
                "name": "Agent",
                "input": {"description": "Read the neighbouring BPMs"},
            },
            decision=_node("decision", 5, {"decision": "accept", "source": "config"}),
            result=_node("subagent", 9, {"agent_id": "a-1", "status": "completed"}),
            subagent={
                "agent_id": "a-1",
                "timeline": [
                    _node("thinking", 6, {"text": "BPM 4 and BPM 6 bracket BPM 5."}, suffix="a"),
                    _read(7, "SR:DIAG:BPM:04:POSITION:X", "0.02 mm"),
                    _read(8, "SR:DIAG:BPM:06:POSITION:X", "0.03 mm"),
                ],
            },
        ),
        _call(
            10,
            "mcp__controls__channel_write",
            {"channel": "SR:MAG:HCM:05:CURRENT:SP", "value": 14.0},
            "refused: 14.0 A is outside the limits [-12.0, 12.0] A",
            decision="reject",
        ),
        _node("answer", 12, {"text": _ANSWER}),
    ]


class _CannedRecord:
    """The record reads the history page makes, answered from :func:`_timeline`."""

    def list_sessions(self, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        nodes = _timeline()
        row = {
            "session_id": HISTORY_SESSION,
            "persons": [_PERSON],
            "identities": [_PERSON],
            "first_ts": nodes[0]["ts"],
            "last_ts": nodes[-1]["ts"],
            "entries": len(nodes),
            "prompt": _PROMPT,
            "run_ids": [],
            "terminal_session": "",
        }
        return ClientAnswer(data=[row], complete=True)

    def session_users(self, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        user = {"person": _PERSON, "sessions": 1, "last_ts": _timeline()[-1]["ts"]}
        return ClientAnswer(data=[user], complete=True)

    def timeline(self, session_id: str, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        nodes = _timeline() if session_id == HISTORY_SESSION else []
        return ClientAnswer(data=nodes, complete=True)


def history_app() -> Any:
    """The history page under ``/history``, signed in as ``alice`` (own sessions).

    The wrapper does what the web tier does in a deployment: strips the
    ``/history`` prefix and adds the sign-in service's answer as headers.
    """
    from osprey.history import viewer
    from osprey.history.app import create_app

    app = create_app(env={}, client_for=lambda _viewer: _CannedRecord())
    prefix = viewer.ROOT_PATH
    signed_in = {
        viewer.PERSON_HEADER: _PERSON,
        viewer.SCOPE_HEADER: "own",
        viewer.VIEW_HEADER: f"own:{_PERSON}",
        viewer.ENTRY_HEADER: _PERSON,
        viewer.CHOICES_HEADER: f"{_PERSON}={_PERSON}",
    }
    headers = [(name.lower().encode(), value.encode()) for name, value in signed_in.items()]

    async def web_tier(scope: Any, receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        if scope["type"] == "http" and (path == prefix or path.startswith(f"{prefix}/")):
            kept = [
                h for h in scope["headers"] if not h[0].lower().startswith(b"x-osprey-history-")
            ]
            scope = dict(scope, path=path[len(prefix) :] or "/", headers=kept + headers)
        await app(scope, receive, send)

    return web_tier


# ---------------------------------------------------------------------------
# The Activity page, on one recorded session
# ---------------------------------------------------------------------------

ACTIVITY_FIXTURE = Path(__file__).parent / "activity_session.json"
"""One session of the ``demo`` preset as its agent record answered it: a
Bluesky grid scan on the virtual accelerator, with one operator approval, one
failed call and a plotting subagent. ``timeline`` is the record's joined
timeline without its debug entries; a result longer than the Activity route
keeps is cut one character past that cap, so the route still marks it cut.
A usage entry's key ends in a counter where the record has a hash.
``artifacts`` are the index rows of what the session saved, without the files."""


@cache
def activity_fixture() -> dict[str, Any]:
    """The recorded session: ``{session, artifacts, timeline}``."""
    fixture = json.loads(ACTIVITY_FIXTURE.read_text(encoding="utf-8"))
    if fixture["session"]["id"] != ACTIVITY_SESSION:
        raise ValueError(f"{ACTIVITY_FIXTURE.name} is not the session the recipe opens")
    return fixture


class _ActivityRecord:
    """The record reads the Activity page causes, answered from the fixture."""

    def list_sessions(self, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        fixture = activity_fixture()
        nodes = fixture["timeline"]
        person = fixture["session"]["identity"]
        asked = next(n for n in nodes if n["kind"] == "prompt")
        row = {
            "session_id": ACTIVITY_SESSION,
            "persons": [person],
            "identities": [person],
            "first_ts": nodes[0]["ts"],
            "last_ts": nodes[-1]["ts"],
            "message_count": len(nodes),
            "prompt": asked["body"]["text"],
            "run_ids": [],
            "terminal_session": "",
            "truncated": False,
        }
        return ClientAnswer(data=[row], complete=True)

    def timeline(self, session_id: str, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        nodes = activity_fixture()["timeline"] if session_id == ACTIVITY_SESSION else []
        return ClientAnswer(data=nodes, complete=True)


def seed_activity(project_dir: Path, session_dir: Path) -> None:  # noqa: ARG001 - the hub's seed signature
    """Give the hub what it keeps beside the record: ledger row, title, artifacts.

    The two artifacts are saved through the store under the ids, times and
    saving calls the session's own had; the files are stand-ins, since the page
    lists artifacts and never opens one.
    """
    from osprey.interfaces.web_terminal import session_meta
    from osprey.stores import session_ledger
    from osprey.stores.artifact_store import ArtifactStore

    fixture = activity_fixture()
    started = datetime.fromisoformat(fixture["timeline"][0]["ts"])
    state_dir = session_meta.ledger_state_dir()
    meta_path = session_meta.store_path()
    if state_dir is None or meta_path is None:
        raise RuntimeError("the hub's agent-data root is not stamped")
    state_dir.mkdir(parents=True, exist_ok=True)
    session_ledger.append(state_dir, ACTIVITY_SESSION, ACTIVITY_SESSION, started)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    titled = {"title": fixture["session"]["title"], "title_source": "auto"}
    meta_path.write_text(
        json.dumps(
            {
                "sessions": {ACTIVITY_SESSION: titled},
                "last_active": None,
                "naming_since": started.isoformat(),
            }
        ),
        encoding="utf-8",
    )

    store = ArtifactStore(workspace_root=project_dir, auto_launch=False)
    for row in fixture["artifacts"]:
        store.save_file(
            b"{}",
            row["filename"],
            row["artifact_type"],
            row["title"],
            mime_type=row["mime_type"],
            tool_source=row["tool_source"],
            metadata={"call_id": row["call_id"]},
            session_id=ACTIVITY_SESSION,
            at=datetime.fromisoformat(row["timestamp"]),
            entry_id=row["id"],
        )


@contextmanager
def activity_hub() -> Iterator[HermeticHub]:
    """The hermetic web terminal with the recorded session behind its Activity page.

    The hub runs as the session's operator, and its session routes read
    :class:`_ActivityRecord` in place of the hub's own embedded record: the
    route, its reading of the timeline and the page are the product's.
    """
    from docs.screenshots.contact_sheet import hermetic_hub

    from osprey_connectors.identity import AUDIT_IDENTITY_ENV

    person = activity_fixture()["session"]["identity"]
    record = _ActivityRecord()
    with (
        mock.patch.dict(os.environ, {AUDIT_IDENTITY_ENV: person}),
        hermetic_hub(seed=seed_activity) as hub,
        mock.patch(
            "osprey.interfaces.web_terminal.routes.session.record_client", new=lambda: record
        ),
    ):
        yield hub


# ---------------------------------------------------------------------------
# Settings, on a deployment with a request waiting and a change proposed
# ---------------------------------------------------------------------------

#: The login whose request waits in the admin's incoming list.
SETTINGS_REQUESTER = "alice"
#: The access level whose render each settings login's terminal serves.
_SETTINGS_RENDERS = {SETTINGS_ADMIN: "admin", SETTINGS_REQUESTER: "readwrite"}
#: What declares the change-proposals service in a profile.
_SERVICE_ENTRY = "\nchange_proposals: {}\n"
#: Where the settings-changes routes answer.
_CHANGES = "/api/settings-changes"
#: The text whose part the settings views open, and that part.
SETTINGS_HELPER = "channel-finder"
SETTINGS_PART = "helper-channel-finder-guidelines"
#: The part the requester's waiting request changes, and the sentence it adds.
_REQUESTED_PART = "safety"
_REQUESTED = "Read every value back after a write."
#: The admin's proposed change to :data:`SETTINGS_PART`: one guideline reworded,
#: so the tray's diff marks the words that changed.
_PROPOSED = (
    "Present results clearly to the user for confirmation",
    "Present results clearly to the user, address by address, for confirmation",
)


@dataclass(frozen=True)
class SettingsHub:
    """A served settings deployment: the admin's terminal, under its login's mount."""

    base_url: str
    """The server's origin; a recipe's ``path`` names the login's mount."""


def _build_settings_renders(root: Path) -> dict[str, Path]:
    """Build the demo deployment with change proposals; each settings login's render.

    A render with no repository above it is its own repository root, as in a
    container, so each keeps the repository's copy of the deployment's texts.
    """
    from docs.screenshots.capture import _run_stack_step

    repo = root / "repo" / _PROJECT_NAME
    _run_stack_step(
        [
            "osprey",
            "init",
            str(repo),
            "--preset",
            "demo",
            "--no-git",
            "--set",
            f"config.web.theme={_THEME_FAMILY}",
        ],
        cwd=None,
        what="create the demo repo",
    )
    profile = repo / "profile.yml"
    profile.write_text(profile.read_text(encoding="utf-8") + _SERVICE_ENTRY, encoding="utf-8")
    _run_stack_step(["osprey", "build", "--skip-deps", "--dev"], cwd=repo, what="build the demo")
    renders: dict[str, Path] = {}
    for login, level in _SETTINGS_RENDERS.items():
        render = root / "renders" / login
        shutil.copytree(
            repo / "build" / f"{_PROJECT_NAME}-{level}",
            render,
            ignore=shutil.ignore_patterns(".image"),
            symlinks=True,
        )
        shutil.copytree(repo / "agent", render / "agent")
        renders[login] = render
    shutil.rmtree(root / "repo", ignore_errors=True)
    return renders


def _login_env(login: str, render: Path, root: Path) -> dict[str, str]:
    """What one login's terminal is handed: its login, the request store, its directories.

    The first-visit tour never invites: its card would cover the page.
    """
    from docs.screenshots.capture import WEB_TOUR_ENV

    from osprey.agent_runner.project_paths import CLAUDE_CONFIG_DIR_ENV
    from osprey.interfaces.common_middleware import TERMINAL_USER_ENV
    from osprey.services.auth_sidecar.revocation import STATE_DIR_ENV
    from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV

    home = root / "logins" / login
    (home / "state").mkdir(parents=True, exist_ok=True)
    (home / "claude").mkdir(parents=True, exist_ok=True)
    return {
        TERMINAL_USER_ENV: login,
        STORE_ROOT_ENV: str(root / "store"),
        ADMINS_ENV: SETTINGS_ADMIN,
        "CONFIG_FILE": str(render / "config.yml"),
        "OSPREY_CONFIG": str(render / "config.yml"),
        STATE_DIR_ENV: str(home / "state"),
        CLAUDE_CONFIG_DIR_ENV: str(home / "claude"),
        WEB_TOUR_ENV: "never",
    }


class _CookieJar:
    """The slice of a browser context :func:`authorize_browser_context` uses."""

    def __init__(self, cookies: Any) -> None:
        self.cookies = cookies

    def add_cookies(self, cookies: list[dict[str, Any]]) -> None:
        for cookie in cookies:
            self.cookies.set(cookie["name"], cookie["value"])


def _signed_in(client: Any) -> Any:
    """``client`` holding the operator session a capture's browser holds."""
    from osprey.interfaces._serving import authorize_browser_context

    authorize_browser_context(_CookieJar(client.cookies))
    return client


def _propose(client: Any, origin: str, part: str, change: Callable[[str], str]) -> None:
    """Put ``change`` of ``part``'s current source in the login's tray.

    The terminal takes writes from its own ``origin`` only, as a browser sends them.
    """
    handle = f"text:{part}"
    rows = client.get(f"{_CHANGES}/draftable")
    rows.raise_for_status()
    current = next(row["current"] for row in rows.json()["rows"] if row["handle"] == handle)
    staged = client.post(
        f"{_CHANGES}/draft-line",
        json={"handle": handle, "new": change(current)},
        headers={"Origin": origin},
    )
    staged.raise_for_status()


def _added(sentence: str) -> Callable[[str], str]:
    return lambda current: current.rstrip("\n") + f"\n\n{sentence}\n"


def _reworded(old: str, new: str) -> Callable[[str], str]:
    def change(current: str) -> str:
        if old not in current:
            raise RuntimeError(f"{SETTINGS_PART} no longer holds {old!r}")
        return current.replace(old, new, 1)

    return change


@contextmanager
def _no_panels() -> Iterator[None]:
    """Start no panel server and no sidecar: Settings reads the render, not the panels."""

    async def no_sidecars(*_args: Any) -> None:
        return None

    app_mod = "osprey.interfaces.web_terminal.app"
    with (
        mock.patch(f"{app_mod}._launch_panel_server", new=lambda *_args: None),
        mock.patch(f"{app_mod}._launch_enabled_sidecars", new=no_sidecars),
    ):
        yield


def _file_request(render: Path, root: Path) -> None:
    """The requester sends a change to the safety text, through her own terminal."""
    from fastapi.testclient import TestClient

    from osprey.interfaces.web_terminal.app import create_app

    with mock.patch.dict(os.environ, _login_env(SETTINGS_REQUESTER, render, root)), _no_panels():
        app = create_app(project_dir=str(render), shell_command=["/bin/sh"])
        with TestClient(app) as client:
            origin = str(client.base_url)
            _propose(_signed_in(client), origin, _REQUESTED_PART, _added(_REQUESTED))
            client.post(f"{_CHANGES}/send", headers={"Origin": origin}).raise_for_status()


def _under_mount(app: Any, mount: str) -> Any:
    """``app`` with ``mount`` stripped from every path, as the front door forwards it."""

    async def asgi(scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            path = scope["path"]
            if path == mount or path.startswith(mount + "/"):
                bare = path[len(mount) :] or "/"
                scope = {**scope, "path": bare, "raw_path": bare.encode("utf-8")}
        await app(scope, receive, send)

    return asgi


@contextmanager
def settings_hub() -> Iterator[SettingsHub]:
    """The admin's web terminal on the demo deployment, with requests in both directions.

    The deployment declares change proposals. Before the admin's terminal
    starts, the requester sends a change to the safety text through her own
    terminal, so it waits in the admin's incoming list; once it answers, the
    admin proposes a change to :data:`SETTINGS_PART`, so the tray holds a marked
    line. Both go through the routes the page itself calls.

    Raises :class:`~docs.screenshots.capture.ScreenshotSkip` when the
    ``osprey`` CLI is missing or the build fails.
    """
    import httpx

    from osprey.interfaces._serving import run_app_server
    from osprey.interfaces.common_middleware import url_mount_prefix
    from osprey.interfaces.web_terminal.app import create_app

    root = Path(tempfile.mkdtemp(prefix="osprey-docshot-settings-")).resolve()
    try:
        (root / "store").mkdir()
        with mock.patch.dict(os.environ, {"OSPREY_CANOPY_PAYLOAD_CHECK": "0"}):
            renders = _build_settings_renders(root)
        _file_request(renders[SETTINGS_REQUESTER], root)
        render = renders[SETTINGS_ADMIN]
        with mock.patch.dict(os.environ, _login_env(SETTINGS_ADMIN, render, root)), _no_panels():
            app = create_app(project_dir=str(render), shell_command=["/bin/sh"])
            mount = url_mount_prefix(SETTINGS_ADMIN)
            with run_app_server(_under_mount(app, mount)) as url:
                with httpx.Client(base_url=f"{url}{mount}", timeout=60) as client:
                    _propose(_signed_in(client), url, SETTINGS_PART, _reworded(*_PROPOSED))
                yield SettingsHub(base_url=url)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Drivers: each takes the loaded page to one settings view
# ---------------------------------------------------------------------------

_DRAWER = "#settings-drawer"
_PANE = "#settings-page .settings-pane"
_TREE = "#settings-page .settings-tree"
_TEXT = f"{_PANE} .settings-text"


def _settings_open(page: Any) -> None:
    """Open Settings from the More menu and wait until the overview has settled."""
    from playwright.sync_api import expect

    expect(page.locator("#more-btn")).to_be_enabled(timeout=15_000)
    page.click("#more-btn")
    page.click("#more-settings")
    drawer = page.locator(_DRAWER)
    expect(drawer).to_have_attribute("open", "", timeout=5_000)
    expect(drawer).to_have_css("transform", "matrix(1, 0, 0, 1, 0, 0)", timeout=5_000)
    expect(page.locator(f"{_PANE} .settings-rows button.row[data-section]").first).to_be_visible(
        timeout=10_000
    )
    expect(page.locator(f"{_TREE} .tr").first).to_be_attached(timeout=10_000)


def _tree_row(page: Any, node: str) -> Any:
    return page.locator(f"{_TREE} .tr[data-node='{node}']")


def _unfold(page: Any, *nodes: str) -> None:
    from playwright.sync_api import expect

    for node in nodes:
        row = _tree_row(page, node)
        expect(row).to_be_visible(timeout=10_000)
        if row.get_attribute("aria-expanded") == "false":
            row.locator(".dis").click()
        expect(row).to_have_attribute("aria-expanded", "true")


def _settings_text(page: Any) -> Any:
    """Open Settings on :data:`SETTINGS_HELPER`'s text; its column once drawn."""
    from playwright.sync_api import expect

    _settings_open(page)
    _unfold(page, "s:assistant", "a:helpers")
    _tree_row(page, f"t:helper:{SETTINGS_HELPER}").locator(".tt").click()
    column = page.locator(f"{_TEXT}[data-text='helper:{SETTINGS_HELPER}']")
    expect(column).to_be_visible(timeout=10_000)
    expect(column.locator("[data-part]").first).to_be_visible(timeout=10_000)
    return column


def _text_view(page: Any, view: str) -> None:
    from playwright.sync_api import expect

    button = page.locator(f"{_PANE} .text-view button[data-view='{view}']")
    button.click()
    expect(button).to_have_attribute("aria-pressed", "true")


def _rest(page: Any) -> None:
    """Move the pointer off the drawer, so no hover state or tooltip is in the shot."""
    page.mouse.move(0, 0)
    page.wait_for_timeout(300)


def settings_overview(page: Any) -> None:
    """The overview Settings opens on."""
    _settings_open(page)
    _rest(page)


def settings_tree(page: Any) -> None:
    """The tree unfolded down to a part of :data:`SETTINGS_HELPER`'s text, chosen."""
    from playwright.sync_api import expect

    _settings_text(page)
    node = f"t:helper:{SETTINGS_HELPER}|p:{SETTINGS_PART}"
    _unfold(page, f"t:helper:{SETTINGS_HELPER}")
    _tree_row(page, node).locator(".tt").click()
    expect(page.locator(f"{_TREE} .tr[aria-selected='true']")).to_have_attribute("data-node", node)
    _rest(page)


def settings_text_formatted(page: Any) -> None:
    """:data:`SETTINGS_HELPER`'s text, Formatted."""
    _settings_text(page)
    _text_view(page, "formatted")
    _rest(page)


def settings_text_markdown(page: Any) -> None:
    """:data:`SETTINGS_HELPER`'s text, as its Markdown."""
    _settings_text(page)
    _text_view(page, "markdown")
    _rest(page)


def settings_editor(page: Any) -> None:
    """The text's opening part open in its editor, in place in the text."""
    from playwright.sync_api import expect

    column = _settings_text(page)
    section = column.locator(".text-part[data-part]").first
    section.scroll_into_view_if_needed()
    section.hover()
    section.locator(".text-open").click()
    area = section.locator("textarea.text-edit")
    expect(area).to_be_visible(timeout=10_000)
    area.evaluate("area => { area.scrollTop = 0; }")
    _rest(page)


def settings_tray(page: Any) -> None:
    """The tray, holding the admin's proposed line with its marked diff."""
    from playwright.sync_api import expect

    _settings_open(page)
    page.locator(f"{_DRAWER} .tray-bar button").last.click()
    line = page.locator(f"{_PANE} .tray-view .sl[data-handle='text:{SETTINGS_PART}']")
    expect(line).to_be_visible(timeout=10_000)
    expect(line.locator(".settings-diff mark").first).to_be_visible(timeout=10_000)
    _rest(page)


def settings_incoming(page: Any) -> None:
    """Incoming, with the requester's line waiting for the admin."""
    from playwright.sync_api import expect

    _settings_open(page)
    page.click(f"{_PANE} .settings-rows button.row[data-section='incoming']")
    detail = page.locator(f"{_PANE} .settings-detail[data-section='incoming']")
    expect(detail.locator(f".sl[data-handle='text:{_REQUESTED_PART}']")).to_be_visible(
        timeout=10_000
    )
    _rest(page)
