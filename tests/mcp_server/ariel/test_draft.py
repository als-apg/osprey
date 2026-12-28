"""Tests for ARIEL draft file store and API routes."""

import json
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

import osprey.interfaces.ariel.api.drafts as drafts_mod
import osprey.interfaces.web_terminal.routes.proxy as proxy_mod
import osprey.mcp_server.ariel.tools.entry as entry_mod
from osprey.interfaces.ariel.api.drafts import (
    DRAFT_TTL_SECONDS,
    FROM_SCREEN_KEY,
    OWNER_KEY,
    draft_router,
    read_draft,
    write_draft,
)
from osprey.interfaces.common_middleware import OWNER_STATE_KEY
from osprey.services.ariel_search.screen_record import MAX_RECORDS
from osprey.utils.owner_header import OWNER_HEADER
from osprey_connectors.identity import IDENTITY_ENV_LADDER
from tests.fixtures.ariel_entry_fields import (  # noqa: F401 - fixtures used by name
    example_entry_fields_fixture,
)
from tests.mcp_server.ariel.conftest import get_tool_fn
from tests.mcp_server.conftest import assert_raises_error
from tests.services.ariel_search.test_screen_record import _bytes, _record, _tool_record

# ---------------------------------------------------------------------------
# Draft file store tests
# ---------------------------------------------------------------------------


def test_create_and_read_draft(tmp_path, monkeypatch):
    """Write a draft file and read it back."""
    import osprey.interfaces.ariel.api.drafts as drafts_mod

    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: tmp_path / "drafts")

    draft_id = "draft-abc123abc123"
    data = {
        "draft_id": draft_id,
        "subject": "Test subject",
        "details": "Test details",
        "author": "Alice",
        "logbook": "Operations",
        "shift": "Day",
        "tags": ["test"],
    }
    write_draft(draft_id, data)

    result = read_draft(draft_id)
    assert result is not None
    assert result["subject"] == "Test subject"
    assert result["author"] == "Alice"
    assert result["tags"] == ["test"]


def test_get_nonexistent_returns_none(tmp_path, monkeypatch):
    """Reading a nonexistent draft returns None."""
    import osprey.interfaces.ariel.api.drafts as drafts_mod

    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: tmp_path / "drafts")

    result = read_draft("draft-00000000dead")
    assert result is None


def test_expired_drafts_cleaned_up(tmp_path, monkeypatch):
    """Drafts older than TTL are deleted on cleanup."""
    import osprey.interfaces.ariel.api.drafts as drafts_mod

    drafts_dir = tmp_path / "drafts"
    drafts_dir.mkdir()
    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: drafts_dir)

    # Write a draft file and backdate its mtime
    draft_id = "draft-e0e0e0e0e0e1"
    filepath = drafts_dir / f"{draft_id}.json"
    filepath.write_text(json.dumps({"draft_id": draft_id, "subject": "Old"}))
    old_time = time.time() - DRAFT_TTL_SECONDS - 60
    os.utime(filepath, (old_time, old_time))

    # Write a fresh draft
    fresh_id = "draft-f0f0f0f0f0f1"
    fresh_path = drafts_dir / f"{fresh_id}.json"
    fresh_path.write_text(json.dumps({"draft_id": fresh_id, "subject": "New"}))

    # Trigger cleanup
    drafts_mod._cleanup_expired_drafts()

    assert not filepath.exists(), "Expired draft should be deleted"
    assert fresh_path.exists(), "Fresh draft should survive"


# ---------------------------------------------------------------------------
# Draft API route tests
# ---------------------------------------------------------------------------


@pytest.fixture
def draft_app(tmp_path, monkeypatch):
    """Create a minimal FastAPI app with the draft router."""
    import osprey.interfaces.ariel.api.drafts as drafts_mod

    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: tmp_path / "drafts")

    app = FastAPI()
    app.include_router(draft_router)
    return app


async def test_api_create_and_get_draft(draft_app):
    """POST /api/drafts then GET /api/drafts/{id} returns the draft."""
    transport = ASGITransport(app=draft_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Create
        resp = await client.post(
            "/api/drafts",
            json={"subject": "Test", "details": "Details", "author": "Bob"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["draft_id"].startswith("draft-")

        # Get
        resp2 = await client.get(f"/api/drafts/{body['draft_id']}")
        assert resp2.status_code == 200
        draft = resp2.json()
        assert draft["subject"] == "Test"
        assert draft["details"] == "Details"
        assert draft["author"] == "Bob"


async def test_api_get_bad_id_returns_422(draft_app):
    """GET /api/drafts/{bad_id} is refused: the id breaks C-DRAFT-ID."""
    transport = ASGITransport(app=draft_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/drafts/draft-doesnotexist")
        assert resp.status_code == 422


async def test_api_get_absent_draft_returns_404(draft_app):
    """GET /api/drafts/{id} for a well-formed id with no draft returns 404."""
    transport = ASGITransport(app=draft_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/drafts/draft-00000000dead")
        assert resp.status_code == 404


def test_read_draft_resolves_dir_without_dict_injection(tmp_path, monkeypatch):
    """Regression: production has no `DRAFTS_DIR` in module.__dict__.

    A module-level PEP-562 `__getattr__` does NOT intercept bare-name global
    references inside the module — only external attribute access — so it
    cannot lazily resolve `DRAFTS_DIR` for the module's own code. Writing to
    `module.__dict__` via `monkeypatch.setattr(drafts_mod, "DRAFTS_DIR", ...)`
    hides that by making the bare-name lookup succeed *only under test*. This
    test patches the underlying resolver instead, exercising the exact code
    path production runs through.
    """
    import osprey_connectors.workspace as ws_mod

    monkeypatch.setattr(ws_mod, "resolve_shared_data_root", lambda: tmp_path)

    # No NameError, no crash — just a clean "not found".
    assert read_draft("draft-0000000dead0") is None


@pytest.mark.usefixtures("example_entry_fields")
async def test_mcp_draft_fields_read_back_through_api(tmp_path, monkeypatch):
    """A draft written by entry_create with fields serves them from GET /api/drafts/{id}."""
    import osprey.interfaces.ariel.api.drafts as drafts_mod
    import osprey.mcp_server.ariel.tools.entry as entry_mod
    from osprey.mcp_server.ariel.server_context import initialize_ariel_context
    from osprey.mcp_server.ariel.tools.entry import entry_create
    from tests.mcp_server.ariel.conftest import get_tool_fn

    monkeypatch.chdir(tmp_path)
    ariel = {
        "database": {"uri": "postgresql://localhost/test"},
        "ingestion": {"adapter": "generic_json", "source_url": str(tmp_path / "x.json")},
    }
    (tmp_path / "config.yml").write_text(json.dumps({"ariel": ariel}))
    initialize_ariel_context()

    drafts_dir = tmp_path / "drafts"
    monkeypatch.setattr(entry_mod, "_get_drafts_dir", lambda: drafts_dir)
    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: drafts_dir)

    result = await get_tool_fn(entry_create)(
        subject="Scan notes", details="Body", fields={"book": "physics", "day": "2026-10-01"}
    )
    draft_id = json.loads(result)["draft_id"]

    app = FastAPI()
    app.include_router(draft_router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(f"/api/drafts/{draft_id}")

    assert resp.status_code == 200
    assert resp.json()["fields"] == {"book": "physics", "day": "2026-10-01"}


def test_write_draft_is_atomic_and_round_trips(tmp_path, monkeypatch):
    """write_draft goes through the services-level atomic writer."""
    import osprey.interfaces.ariel.api.drafts as drafts_mod
    import osprey.services.ariel_search.atomic_json as atomic_json

    drafts_dir = tmp_path / "drafts"
    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: drafts_dir)
    calls: list = []
    real = atomic_json.atomic_write_json

    def spy(path, obj):
        calls.append(path)
        real(path, obj)

    monkeypatch.setattr(drafts_mod, "atomic_write_json", spy)

    draft_id = "draft-abc123abc124"
    write_draft(draft_id, {"draft_id": draft_id, "subject": "S", "details": "D"})

    assert calls == [drafts_dir / f"{draft_id}.json"]
    assert read_draft(draft_id)["subject"] == "S"


def test_atomic_write_json_replaces_whole(tmp_path):
    from osprey.services.ariel_search.atomic_json import atomic_write_json

    target = tmp_path / "x.json"
    atomic_write_json(target, {"a": 1})
    atomic_write_json(target, {"b": [1, 2]})

    assert json.loads(target.read_text()) == {"b": [1, 2]}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


async def test_an_agent_follow_up_draft_reaches_the_compose_sheet_with_its_parent(
    tmp_path, monkeypatch
):
    """Through the API: GET /api/drafts/{id} serves the agent's ``metadata.follows_up``,
    which the compose sheet forwards on submit, as its own Follow up does."""
    from unittest.mock import AsyncMock, patch

    import osprey.interfaces.ariel.api.drafts as drafts_mod
    import osprey.mcp_server.ariel.tools.entry as entry_mod
    from osprey.mcp_server.ariel.server_context import initialize_ariel_context
    from osprey.mcp_server.ariel.tools.entry import entry_create
    from tests.mcp_server.ariel.conftest import get_tool_fn

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text(
        json.dumps({"ariel": {"database": {"uri": "postgresql://localhost/test"}}})
    )
    initialize_ariel_context()
    drafts_dir = tmp_path / "drafts"
    monkeypatch.setattr(entry_mod, "_get_drafts_dir", lambda: drafts_dir)
    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: drafts_dir)
    service = AsyncMock()
    service.repository.get_entry.return_value = {"entry_id": "DEMO-025"}

    with patch(
        "osprey.mcp_server.ariel.server_context.ARIELContext.service",
        new=AsyncMock(return_value=service),
    ):
        result = await get_tool_fn(entry_create)(
            subject="Cathode check", details="Stable", follows_up="DEMO-025"
        )
    draft_id = json.loads(result)["draft_id"]

    app = FastAPI()
    app.include_router(draft_router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(f"/api/drafts/{draft_id}")

    assert resp.status_code == 200
    assert resp.json()["metadata"]["follows_up"] == "DEMO-025"


# ---------------------------------------------------------------------------
# The open draft, shared by the viewer and entry_create
# ---------------------------------------------------------------------------

PICTURE = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
RECORDS = {"screen": _bytes(_record()), "tool": _bytes(_tool_record())}


@pytest.fixture
def drafts(tmp_path, monkeypatch) -> Path:
    """One store for the agent's process and the web process, both running for alice."""
    store = tmp_path / "drafts"
    monkeypatch.setattr(entry_mod, "_get_drafts_dir", lambda: store)
    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: store)
    monkeypatch.setattr(entry_mod, "_focus_ariel_panel", AsyncMock())
    monkeypatch.setattr(proxy_mod, "_backend_earns_credentials", lambda *_args: True)
    monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
    return store


@pytest.fixture
def viewer(drafts) -> TestClient:
    """The draft routes as the viewer reaches them: the terminal's proxy names the caller."""
    assert not drafts.exists()
    app = FastAPI()

    @app.middleware("http")
    async def name_the_caller(request, call_next):
        owner = proxy_mod._owner_header(request, "ariel", "http://127.0.0.1").get(OWNER_HEADER)
        setattr(request.state, OWNER_STATE_KEY, owner)
        return await call_next(request)

    app.include_router(draft_router)
    return TestClient(app)


def _log_in_viewer(viewer: TestClient, records: int = 1) -> str:
    """The operator logs a view; the new draft."""
    response = viewer.post(
        "/api/drafts/screen",
        data={"subject": "RF overview", "details": "Typed by the operator", "logbook": "Ops"},
        files=[("files", ("shot.png", PICTURE))]
        + [("records", ("record.json", RECORDS["screen"]))] * records,
    )
    assert response.status_code == 200, response.text
    return response.json()["draft_id"]


def _capture(directory: Path, record: bytes) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "record.json").write_bytes(record)
    (directory / "screen.png").write_bytes(PICTURE)
    return [str(directory / "record.json"), str(directory / "screen.png")]


async def _create(**arguments) -> dict:
    return json.loads(await get_tool_fn(entry_mod.entry_create)(**arguments))


async def _refused(**arguments) -> dict:
    with assert_raises_error(error_type="validation_error") as raised:
        await _create(**arguments)
    return raised["envelope"]


@pytest.mark.parametrize("kind", ["screen", "tool"])
async def test_a_record_is_added_to_the_operators_draft(tmp_path, viewer, kind):
    draft_id = _log_in_viewer(viewer)
    before = viewer.get(f"/api/drafts/{draft_id}").json()

    result = await _create(
        subject="Ignored",
        details="Ignored",
        file_paths=_capture(tmp_path / "capture", RECORDS[kind]),
        add_to_open_draft=True,
    )

    url = entry_mod.ariel_panel_url(f"create?draft={draft_id}")
    assert (result["draft_id"], result["url"]) == (draft_id, url)
    entry_mod._focus_ariel_panel.assert_awaited_once_with(url)
    after = viewer.get(f"/api/drafts/{draft_id}").json()
    names = [Path(path).name for path in after.pop("attachment_paths")]
    assert names == ["shot.png", "record.json", "record-2.json", "screen.png"]
    before.pop("attachment_paths")
    assert after == before
    served = viewer.get(f"/api/drafts/{draft_id}/attachments/record-2.json")
    assert served.content == RECORDS[kind]
    assert [row["draft_id"] for row in viewer.get("/api/drafts").json()["drafts"]] == [draft_id]


async def test_without_an_open_draft_the_addition_is_refused(tmp_path, viewer, drafts):
    paths = _capture(tmp_path / "capture", RECORDS["tool"])
    # A draft typed by hand, and one the agent made without a record, are not it.
    viewer.post("/api/drafts", json={"subject": "typed", "details": "by hand"})
    plain = await _create(subject="S", details="D", file_paths=paths[1:])
    kept = sorted(path.name for path in drafts.iterdir())
    assert not {OWNER_KEY, FROM_SCREEN_KEY} & read_draft(plain["draft_id"]).keys()
    entry_mod._focus_ariel_panel.reset_mock()

    envelope = await _refused(file_paths=paths, add_to_open_draft=True)

    assert envelope["details"] == {"code": "no_open_draft"}
    assert sorted(path.name for path in drafts.iterdir()) == kept
    entry_mod._focus_ariel_panel.assert_not_awaited()


async def test_a_ninth_record_is_not_added(tmp_path, viewer):
    draft_id = _log_in_viewer(viewer, records=MAX_RECORDS)
    before = viewer.get(f"/api/drafts/{draft_id}").json()

    envelope = await _refused(
        file_paths=_capture(tmp_path / "capture", RECORDS["tool"]), add_to_open_draft=True
    )

    assert envelope["details"] == {"code": "too_many"}
    assert viewer.get(f"/api/drafts/{draft_id}").json() == before
    entry_mod._focus_ariel_panel.assert_not_awaited()


async def test_a_draft_sent_during_the_addition_is_no_open_draft(tmp_path, viewer, monkeypatch):
    draft_id = _log_in_viewer(viewer)
    look_up = drafts_mod.open_draft

    def then_sent(*args, **kwargs):
        found = look_up(*args, **kwargs)
        assert viewer.delete(f"/api/drafts/{draft_id}").status_code == 204
        return found

    monkeypatch.setattr(drafts_mod, "open_draft", then_sent)
    envelope = await _refused(
        file_paths=_capture(tmp_path / "capture", RECORDS["tool"]), add_to_open_draft=True
    )
    assert envelope["details"] == {"code": "no_open_draft"}


async def test_another_accounts_draft_is_never_found(tmp_path, viewer, monkeypatch):
    paths = _capture(tmp_path / "capture", RECORDS["tool"])
    monkeypatch.setenv("OSPREY_TERMINAL_USER", "bob")
    bobs = [_log_in_viewer(viewer)]
    bobs.append((await _create(subject="S", details="D", file_paths=paths))["draft_id"])
    before = [read_draft(draft_id) for draft_id in bobs]

    monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
    assert viewer.get("/api/drafts/screen").json() == {"draft": None}
    envelope = await _refused(file_paths=paths, add_to_open_draft=True)

    assert envelope["details"] == {"code": "no_open_draft"}
    assert [read_draft(draft_id) for draft_id in bobs] == before


@pytest.mark.parametrize("kind", ["screen", "tool"])
@pytest.mark.parametrize("terminal_user", ["alice", None])
async def test_viewer_and_agent_find_each_others_draft(
    tmp_path, viewer, drafts, monkeypatch, terminal_user, kind
):
    if terminal_user is None:
        for name in IDENTITY_ENV_LADDER:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr("getpass.getuser", lambda: "operator")
    paths = _capture(tmp_path / "capture", RECORDS[kind])

    agents = (await _create(subject="Orbit", details="Drift", file_paths=paths))["draft_id"]
    assert read_draft(agents)[OWNER_KEY] == (terminal_user or "operator")
    assert viewer.get("/api/drafts/screen").json() == {"draft": agents}
    added = viewer.post(
        "/api/drafts/files",
        data={"draft_id": agents},
        files=[("records", ("r.json", RECORDS["screen"]))],
    )
    assert added.status_code == 200, added.text
    # The store's own marks reach no response, so they are not submitted either.
    assert not {OWNER_KEY, FROM_SCREEN_KEY} & viewer.get(f"/api/drafts/{agents}").json().keys()

    then = time.time() - 60
    os.utime(drafts / f"{agents}.json", (then, then))
    operators = _log_in_viewer(viewer)
    result = await _create(file_paths=paths, add_to_open_draft=True)
    assert result["draft_id"] == operators


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        ({"draft": False}, "draft=False"),
        ({"file_paths": None}, "needs file_paths or artifact_ids"),
        ({"logbook": "Ops", "tags": ["rf"]}, "logbook, tags"),
        ({"follows_up": "DEMO-1"}, "follows_up"),
    ],
)
async def test_what_an_addition_cannot_carry_is_refused(tmp_path, viewer, arguments, said):
    draft_id = _log_in_viewer(viewer)
    before = read_draft(draft_id)
    paths = _capture(tmp_path / "capture", RECORDS["tool"])

    envelope = await _refused(**{"file_paths": paths, "add_to_open_draft": True} | arguments)

    assert said in envelope["error_message"]
    assert read_draft(draft_id) == before


async def test_a_failed_addition_leaves_the_draft_as_it_was(tmp_path, viewer, drafts, monkeypatch):
    draft_id = _log_in_viewer(viewer)
    before = read_draft(draft_id)

    def full(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(drafts_mod, "write_draft", full)
    with assert_raises_error(error_type="internal_error"):
        await _create(
            file_paths=_capture(tmp_path / "capture", RECORDS["tool"]), add_to_open_draft=True
        )
    assert read_draft(draft_id) == before
    assert len(list((drafts / draft_id).iterdir())) == 2
