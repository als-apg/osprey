"""The settings-draft tool, driven against the real settings-changes routes.

The tool's one transport (:func:`settings_draft._request`) is routed into a bare
app mounting the terminal's settings-changes router over a real person render,
behind a shim that stamps the gate's panel-token admission on every request, as
the terminal's gate does for the panel token the tool carries. So every line the
tool stages is judged, marked and stored by the shipped route, in a request
store under ``tmp_path``.

Both halves of the owner's ruling on drafting live here: a setting the agent may
not change directly is still draftable, and ``setup_patch`` still refuses it as a
direct write on a host.
"""

# ruff: noqa: F811
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from osprey.interfaces.common_middleware import PANEL_ADMISSION_STATE_KEY
from osprey.interfaces.web_terminal.routes import settings_changes as routes
from osprey.interfaces.web_terminal.settings_page.payload import change_words
from osprey.mcp_server.workspace.tools import settings_draft
from osprey.settings_changes.model import DraftedBy
from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV, RequestStore
from osprey.settings_registry import registry
from tests.interfaces.web_terminal.conftest import bare_route_app
from tests.interfaces.web_terminal.settings_page.conftest import (  # noqa: F401
    PERSON,
    FixtureRenders,
    fixture_renders,
)
from tests.mcp_server.conftest import assert_raises_error

pytestmark = pytest.mark.slow

ADMIN = "carol"

#: A per-login approval choice alice may propose; its family is not one the
#: agent may change directly.
TOOL = "approval.tools.channel_read"


class _PanelAdmission:
    """Stamps the gate's panel-token admission mark on every request."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            scope.setdefault("state", {})[PANEL_ADMISSION_STATE_KEY] = True
        await self.app(scope, receive, send)


@pytest.fixture
def store_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setenv(STORE_ROOT_ENV, str(root))
    monkeypatch.setenv(ADMINS_ENV, ADMIN)
    return root


def _wire(monkeypatch: pytest.MonkeyPatch, render: Path, login: str) -> TestClient:
    """Route the tool's transport into the settings-changes routes of ``render``."""
    app = bare_route_app(routes.router, project_cwd=str(render), terminal_user=login)
    app.add_middleware(_PanelAdmission)
    client = TestClient(app)
    calls: list[tuple[str, str, Any]] = []

    def _request(method: str, path: str, payload: dict | None = None) -> tuple[int, Any]:
        calls.append((method, path, payload))
        response = client.request(method, path, json=payload)
        return response.status_code, response.json()

    monkeypatch.setattr(settings_draft, "_request", _request)
    client.calls = calls  # type: ignore[attr-defined]
    return client


@pytest.fixture
def person(fixture_renders: FixtureRenders, store_root: Path, monkeypatch) -> TestClient:
    assert store_root.is_dir()
    return _wire(monkeypatch, fixture_renders.person, PERSON)


@pytest.fixture
def admin(fixture_renders: FixtureRenders, store_root: Path, monkeypatch) -> TestClient:
    assert store_root.is_dir()
    return _wire(monkeypatch, fixture_renders.admin, ADMIN)


async def _draft(**kwargs: Any) -> dict:
    return json.loads(await settings_draft.draft_setting_change(**kwargs))


def _tray(root: Path, login: str) -> dict[str, Any]:
    tray = RequestStore(root, login).draft(login)
    return {} if tray is None else {line.id: line for line in tray.lines}


# ---------------------------------------------------------------------------
# Drafting


@pytest.mark.asyncio
async def test_a_draft_lands_in_the_tray_as_the_assistants_and_is_never_sent(person, store_root):
    found = await _draft(handle=TOOL, value="always")
    line = found["line"]
    assert line["old"] == "skip" and line["new"] == "always"
    assert line["drafted_by"] == "assistant"
    assert line["state"] == "draft"
    assert found["removed"] is False and found["next"]
    assert _tray(store_root, PERSON)[TOOL].drafted_by is DraftedBy.ASSISTANT
    # Nothing was sent: no admin sees an incoming request.
    assert RequestStore(store_root, ADMIN, admin=True).incoming() == ()
    # The tool reached only the draft-line route.
    assert [path for _, path, _ in person.calls] == [settings_draft.DRAFT_LINE_ROUTE]


@pytest.mark.asyncio
@pytest.mark.usefixtures("person")
async def test_the_value_the_person_has_removes_the_line(store_root):
    await _draft(handle=TOOL, value="always")
    found = await _draft(handle=TOOL, value="skip")
    assert found["line"] is None and found["removed"] is True
    assert TOOL not in _tray(store_root, PERSON)


@pytest.mark.asyncio
@pytest.mark.usefixtures("person")
async def test_a_skill_add_is_drafted(store_root):
    rows = (await _draft())["rows"]
    skill = next(
        row
        for row in rows
        if row["handle"].startswith(("person-skill:", "skills:")) and row["current"] is not True
    )
    line = (await _draft(handle=skill["handle"], value=True))["line"]
    assert line["new"] is True and line["drafted_by"] == "assistant"
    assert skill["handle"] in _tray(store_root, PERSON)


@pytest.mark.asyncio
async def test_a_limits_row_add_is_drafted(admin, store_root):
    facts = routes.read_render(Path(admin.app.state.project_cwd))
    listed = {entry.address for entry in facts.limits.entries}
    channel = next(c.address for c in facts.channels.channels if c.address not in listed)
    entry = {"min_value": 0.0, "max_value": 5.0, "writable": True}
    handle = f"limits:{channel}"
    line = (await _draft(handle=handle, value=entry))["line"]
    assert line["old"] is None and line["new"] == entry
    assert line["drafted_by"] == "assistant"
    assert handle in _tray(store_root, ADMIN)


# ---------------------------------------------------------------------------
# Refusals


@pytest.mark.asyncio
@pytest.mark.usefixtures("person")
async def test_a_row_the_login_cannot_propose_is_refused(store_root):
    with assert_raises_error(error_type="validation_error") as ctx:
        await _draft(handle="web.port", value=1)
    assert ctx["envelope"]["error_message"] == change_words()["faults"]["not_proposable"]
    assert _tray(store_root, PERSON) == {}


@pytest.mark.asyncio
@pytest.mark.usefixtures("person")
async def test_a_value_outside_the_domain_is_refused(store_root):
    with assert_raises_error(error_type="validation_error") as ctx:
        await _draft(handle=TOOL, value="sometimes")
    assert ctx["envelope"]["error_message"] in change_words()["faults"].values()
    assert _tray(store_root, PERSON) == {}


@pytest.mark.asyncio
@pytest.mark.usefixtures("admin")
async def test_a_forbidden_value_is_refused(store_root):
    """A bulk limits line is forbidden whatever the row offers."""
    with assert_raises_error(error_type="validation_error") as ctx:
        await _draft(handle="limits:BR:*", value={"writable": False})
    assert ctx["envelope"]["error_message"] in change_words()["faults"].values()
    assert _tray(store_root, ADMIN) == {}


@pytest.mark.asyncio
@pytest.mark.usefixtures("person")
async def test_an_illegal_per_login_value_is_refused(store_root):
    """A per-login line is an approval choice of always or skip, nothing else."""
    with assert_raises_error(error_type="validation_error") as ctx:
        await _draft(handle=TOOL, value="selective")
    assert ctx["envelope"]["error_message"] in change_words()["faults"].values()
    assert _tray(store_root, PERSON) == {}


@pytest.mark.asyncio
async def test_an_unreachable_terminal_is_a_connection_error(monkeypatch):
    import urllib.error

    def _down(*_call: Any):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(settings_draft, "_request", _down)
    with assert_raises_error(error_type="connection_error"):
        await _draft(handle=TOOL, value="always")


# ---------------------------------------------------------------------------
# Discovery


@pytest.mark.asyncio
async def test_discovery_lists_only_proposable_rows(person, store_root):
    rows = {row["handle"]: row for row in (await _draft())["rows"]}
    assert rows[TOOL]["current"] == "skip"
    assert rows[TOOL]["values"] == ["always", "skip"]
    assert "web.port" not in rows
    # Exactly the page's proposable rows, as the route builds them.
    assert list(rows.values()) == person.get(f"{routes.PREFIX}/draftable").json()["rows"]
    assert all(row["label"] for row in rows.values())
    assert person.calls[0][:2] == ("GET", settings_draft.DRAFTABLE_ROUTE)
    assert _tray(store_root, PERSON) == {}


# ---------------------------------------------------------------------------
# The owner's ruling: drafting is not writing


@pytest.mark.asyncio
@pytest.mark.usefixtures("person")
async def test_a_setting_the_agent_may_not_change_is_draftable_in_a_container(monkeypatch):
    monkeypatch.setenv("OSPREY_RENDER_ZONE_READONLY", "1")
    assert registry().agent_may_change(TOOL.split(".")) is False
    line = (await _draft(handle=TOOL, value="always"))["line"]
    assert line["drafted_by"] == "assistant"


@pytest.mark.asyncio
async def test_setup_patch_still_refuses_that_setting_as_a_direct_write_on_a_host(
    tmp_path, monkeypatch
):
    from osprey.mcp_server.workspace.tools.setup import setup_patch
    from tests.mcp_server.conftest import get_tool_fn

    monkeypatch.delenv("OSPREY_RENDER_ZONE_READONLY", raising=False)
    render = tmp_path / "repo" / "build"
    render.mkdir(parents=True)
    (tmp_path / "repo" / "profile.yml").write_text("name: Draft Fixture\n")
    config = render / "config.yml"
    config.write_text("approval:\n  tools:\n    channel_read: skip\n")
    before = config.read_bytes()
    with (
        patch(
            "osprey.mcp_server.workspace.tools.setup.resolve_config_path",
            return_value=config,
        ),
        assert_raises_error(error_type="protected_key"),
    ):
        await get_tool_fn(setup_patch)(file="config.yml", key_path=TOOL, value="always")
    assert config.read_bytes() == before


# ---------------------------------------------------------------------------
# Runtime registration


class _Server:
    def __init__(self) -> None:
        self.names: list[str] = []

    def tool(self, _fn: Any, name: str) -> None:
        self.names.append(name)


@pytest.mark.parametrize(
    ("store", "login", "registered"),
    [
        (True, "alice", True),
        (False, "alice", False),  # a host run: no request store
        (True, "", False),  # a dispatch worker: no terminal login
        (False, "", False),
    ],
    ids=["tray", "no-store", "no-login", "neither"],
)
def test_the_tool_is_registered_only_where_a_tray_exists(tmp_path, store, login, registered):
    from osprey.mcp_server.workspace.server import register_optional_tools

    environ = {"OSPREY_TERMINAL_USER": login} if login else {}
    if store:
        environ[STORE_ROOT_ENV] = str(tmp_path)
    server = _Server()
    register_optional_tools(server, environ)
    assert server.names == ([settings_draft.TOOL_NAME] if registered else [])


def test_a_store_variable_naming_no_directory_registers_nothing(tmp_path):
    from osprey.mcp_server.workspace.server import register_optional_tools

    server = _Server()
    register_optional_tools(
        server, {"OSPREY_TERMINAL_USER": "alice", STORE_ROOT_ENV: str(tmp_path / "missing")}
    )
    assert server.names == []
