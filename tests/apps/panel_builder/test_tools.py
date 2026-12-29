"""The tool server: the draft it reads, what it hands the backend, what the manifest binds.

Each tool's HTTP call goes through :class:`Door`, which stands in for the
terminal's proxy: it strips the ``/panel/panel-builder`` prefix, presents the login's
credential as the proxy does, and hands the request to the real backend.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any

import httpx
import panel_builder_app
import pytest
import yaml
from fastmcp.exceptions import ToolError
from panel_builder_app import (
    APP_NAME,
    APPROVED_FIELD,
    BOUND_ARGUMENTS,
    PROPOSALS_ROUTE,
    PROPOSE_TOOL,
    server,
    tools,
)

from osprey.apps.sdk import ApprovalRefused, CanopyDraft, CanopyDraftUnavailable
from osprey.apps.sdk.forge import OpenRequest
from tests.apps.panel_builder.fakes import PNG, FakeForge, screen
from tests.apps.panel_builder.test_server import HEADERS, OWNER, client

pytestmark = pytest.mark.no_auth_seam

MANIFEST = yaml.safe_load(
    (Path(panel_builder_app.__file__).resolve().parents[1] / "app.yml").read_text()
)
PREFIX = f"/panel/{APP_NAME}"


class Door:
    """The terminal's proxy as a tool meets it: one panel prefix in front of the backend."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            assert scope["path"].startswith(PREFIX + "/"), scope["path"]
            path = scope["path"][len(PREFIX) :]
            self.calls.append((scope["method"], path))
            headers = [(k.lower().encode(), v.encode()) for k, v in HEADERS.items()]
            scope = {
                **scope,
                "path": path,
                "raw_path": path.encode(),
                "headers": [*scope["headers"], *headers],
            }
        await self.app(scope, receive, send)


@pytest.fixture
def door(project: FakeForge, monkeypatch: pytest.MonkeyPatch) -> Door:
    door = Door(client(project).app)
    monkeypatch.setattr(tools, "TRANSPORT", httpx.ASGITransport(app=door))
    monkeypatch.setattr(tools, "web_terminal_url", lambda: "http://terminal")
    monkeypatch.setattr(tools, "agent_panel_headers", lambda: {})
    return door


@pytest.fixture
def approved(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    """Every call is approved; the list holds what the check was asked."""
    asked: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(tools, "check_approved_call", lambda tool, args: asked.append((tool, args)))
    return asked


def draft(doc: dict[str, Any] | None = None, **fields: Any) -> CanopyDraft:
    values = {
        "draft_id": "ada/rf-overview",
        "path": "ada/rf-overview.screen.json",
        "screen": json.dumps(doc or screen()).encode(),
    }
    return CanopyDraft(**(values | fields))


def propose(**kw: Any) -> dict[str, Any]:
    args = {"draft_id": "ada/rf-overview", "area": "rf", "title": "RF overview"} | kw
    return asyncio.run(tools.propose_panel(**args))


# ── the manifest ─────────────────────────────────────────────────────────────


def test_every_tool_is_declared_and_the_acting_one_is_a_confirm_tool() -> None:
    declared = MANIFEST["tools"]
    [confirm] = declared["confirm"]
    assert [tool.__name__ for tool in tools.TOOLS] == [*declared["read"], confirm["tool"]]
    assert confirm["tool"] == PROPOSE_TOOL
    assert "approval" not in declared
    assert confirm["route"] == ["POST", PROPOSALS_ROUTE]
    assert confirm["route"] not in MANIFEST["panel"]["agent_routes"]


def test_the_person_confirms_every_argument_the_proposal_is_made_from() -> None:
    [confirm] = MANIFEST["tools"]["confirm"]
    [digest] = confirm["bind"]["input_digests"]
    assert digest["field"] == APPROVED_FIELD
    assert tuple(digest["over"]) == BOUND_ARGUMENTS
    parameters = list(inspect.signature(tools.propose_panel).parameters)
    assert parameters == [*BOUND_ARGUMENTS, APPROVED_FIELD]


def test_the_backend_holds_the_forge_token_and_the_terminal_does_not() -> None:
    """The deployment hands the forge's variables to the backend's container by name."""
    assert server.PROFILE_ENV_KEY == f"apps.{APP_NAME}.services.{APP_NAME}.env"
    assert list(MANIFEST["containers"]) == [APP_NAME]
    source = (Path(tools.__file__)).read_text()
    assert "PANEL_BUILDER_TOKEN" not in source and "os.environ" not in source


# ── proposing ────────────────────────────────────────────────────────────────


def test_a_proposal_checks_the_approval_then_reads_the_draft_then_calls_the_route(
    door: Door,
    project: FakeForge,
    approved: list[tuple[str, dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    monkeypatch.setattr(
        tools,
        "check_approved_call",
        lambda tool, args: (order.append("check"), approved.append((tool, args))),
    )
    monkeypatch.setattr(
        tools, "read_canopy_draft", lambda draft_id: (order.append("read"), draft())[1]
    )
    result = propose(note="Reads only.", approved_request="digest")

    assert order == ["check", "read"]
    assert approved == [
        (
            PROPOSE_TOOL,
            {
                "draft_id": "ada/rf-overview",
                "area": "rf",
                "title": "RF overview",
                "note": "Reads only.",
                APPROVED_FIELD: "digest",
            },
        )
    ]
    assert door.calls == [("POST", PROPOSALS_ROUTE)]
    assert result["web_url"] == "https://forge.example/mr/7"
    # The author is the login the gate named, not the name in the draft's id.
    assert result["author"] == OWNER
    assert project.commits_created[0]["actions"][0]["content"] == json.dumps(screen())


def test_an_unapproved_call_reads_no_draft_and_reaches_no_backend(
    door: Door, project: FakeForge, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_tool: str, _args: dict[str, Any]) -> None:
        raise ApprovalRefused("approval_missing", "not approved")

    monkeypatch.setattr(tools, "check_approved_call", refuse)
    monkeypatch.setattr(tools, "read_canopy_draft", lambda draft_id: pytest.fail("read"))
    with pytest.raises(ApprovalRefused):
        propose()
    assert door.calls == [] and project.commits_created == []


@pytest.mark.usefixtures("approved")
def test_a_draft_the_login_does_not_hold_is_a_refusal(
    door: Door, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(draft_id: str) -> CanopyDraft:
        raise CanopyDraftUnavailable("draft_not_found", f"this login has no draft {draft_id!r}")

    monkeypatch.setattr(tools, "read_canopy_draft", missing)
    with pytest.raises(ApprovalRefused) as raised:
        propose()
    assert raised.value.reason == "draft_not_found"
    assert door.calls == []


@pytest.mark.usefixtures("door", "project", "approved")
def test_the_drafts_images_ride_along_and_the_missing_ones_are_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = screen(
        [
            {"id": "a", "type": "image-view", "props": {"src": "img/pump.png"}},
            {"id": "b", "type": "image-view", "props": {"src": "gone.png"}},
        ]
    )
    held = draft(doc, images={"ada/img/pump.png": PNG}, missing=("ada/gone.png",))
    monkeypatch.setattr(tools, "read_canopy_draft", lambda draft_id: held)
    result = propose()
    assert [path.rsplit("/", 1)[-1] for path in result["files"]] == [
        "rf-overview.screen.json",
        "pump.png",
    ]
    assert result["images_not_committed"] == ["gone.png"]
    assert result["images_missing_from_the_draft"] == ["ada/gone.png"]


@pytest.mark.usefixtures("door", "approved")
def test_a_backend_refusal_is_a_refusal_with_its_reason(
    project: FakeForge, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "read_canopy_draft", lambda draft_id: draft())
    with pytest.raises(ApprovalRefused) as raised:
        propose(area="../ops")
    assert raised.value.reason == "backend_refused"
    assert "area" in raised.value.message
    assert project.commits_created == []


@pytest.mark.usefixtures("door", "approved")
def test_a_silent_backend_or_forge_is_unreachable(
    project: FakeForge, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "read_canopy_draft", lambda draft_id: draft())
    project.fail_request = True

    def down(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(tools, "TRANSPORT", httpx.MockTransport(down))
    with pytest.raises(ToolError) as raised:
        propose()
    assert json.loads(str(raised.value))["error_type"] == "unreachable"

    def bad_gateway(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"detail": "GitHub refused the proposal: 500"})

    monkeypatch.setattr(tools, "TRANSPORT", httpx.MockTransport(bad_gateway))
    with pytest.raises(ToolError) as raised:
        propose()
    assert "GitHub refused" in json.loads(str(raised.value))["error_message"]


@pytest.mark.usefixtures("approved")
def test_without_a_forge_both_tools_are_refused_with_the_variables_to_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Door(client(None, env={}).app)
    monkeypatch.setattr(tools, "TRANSPORT", httpx.ASGITransport(app=backend))
    monkeypatch.setattr(tools, "web_terminal_url", lambda: "http://terminal")
    monkeypatch.setattr(tools, "agent_panel_headers", lambda: {})
    monkeypatch.setattr(tools, "read_canopy_draft", lambda draft_id: draft())
    for call in (propose, lambda: asyncio.run(tools.panel_proposals())):
        with pytest.raises(ApprovalRefused) as raised:
            call()
        assert raised.value.reason == "sharing_not_set_up"
        message = raised.value.message
        assert message.startswith("sharing a screen is not set up on this deployment: ")
        assert "PANEL_BUILDER_FORGE, PANEL_BUILDER_PROJECT, PANEL_BUILDER_TOKEN are not set" in (
            message
        )
        assert message.endswith("Nothing was proposed.")


def test_the_manifest_declares_no_variable_a_deployment_may_leave_unset() -> None:
    """A declared name that is unset is reported at every start; sharing is optional."""
    assert all("env" not in container for container in MANIFEST["containers"].values())
    assert "not set up" in MANIFEST["tools"]["errors"]["refused"]


# ── reading ──────────────────────────────────────────────────────────────────


def test_the_open_proposals_are_read_over_the_declared_route(
    door: Door, project: FakeForge
) -> None:
    project.open_rows = [OpenRequest("Panel rf/x: X", "https://f/1", "panels/ada/x", None)]
    answer = asyncio.run(tools.panel_proposals())
    assert [row["branch"] for row in answer["proposals"]] == ["panels/ada/x"]
    assert [list(call) for call in door.calls] == MANIFEST["panel"]["agent_routes"]


# ── the drafts a screen refers to ────────────────────────────────────────────


@pytest.mark.usefixtures("door", "project", "approved")
def test_the_drafts_it_embeds_are_read_and_go_with_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def embed(file: str) -> dict[str, Any]:
        return {"id": file, "type": "embedded-display", "props": {"file": file}}

    cell = screen([{"id": "i", "type": "image-view", "props": {"src": "logo.png"}}])
    store = {
        "ada/rf-overview": draft(
            screen([embed("parts/cell.screen.json"), embed("in-library.screen.json")])
        ),
        "ada/parts/cell": draft(
            cell,
            draft_id="ada/parts/cell",
            path="ada/parts/cell.screen.json",
            images={"ada/parts/logo.png": PNG},
        ),
    }
    read: list[str] = []

    def reader(draft_id: str) -> CanopyDraft:
        read.append(draft_id)
        if draft_id not in store:
            raise CanopyDraftUnavailable("draft_not_found", f"no draft {draft_id!r}")
        return store[draft_id]

    monkeypatch.setattr(tools, "read_canopy_draft", reader)
    result = propose()

    assert read == ["ada/rf-overview", "ada/parts/cell", "ada/in-library"]
    assert [path.split("/rf/", 1)[1] for path in result["files"]] == [
        "rf-overview.screen.json",
        "parts/cell.screen.json",
        "parts/logo.png",
    ]
    assert result["references_that_lead_nowhere"] == ["in-library.screen.json"]


@pytest.mark.usefixtures("approved")
def test_a_referred_draft_that_cannot_be_read_refuses_the_proposal(
    door: Door, project: FakeForge, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = draft(
        screen([{"id": "e", "type": "embedded-display", "props": {"file": "big.screen.json"}}])
    )

    def reader(draft_id: str) -> CanopyDraft:
        if draft_id == "ada/rf-overview":
            return main
        raise CanopyDraftUnavailable("draft_too_large", "the draft is too large")

    monkeypatch.setattr(tools, "read_canopy_draft", reader)
    with pytest.raises(ApprovalRefused) as raised:
        propose()
    assert raised.value.reason == "draft_too_large"
    assert door.calls == [] and project.commits_created == []
