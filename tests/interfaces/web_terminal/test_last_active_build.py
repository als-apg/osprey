"""A session that outlives ``osprey build`` is resumed, marked rebuilt, and its agent told once.

The session meta sits in the operator's state directory, outside the render,
so it outlives a rebuild. Page load asks ``GET /api/sessions/last-active``
which session to open and resumes the key it is given, whatever build the
session's earlier turns ran under.

Pinned here:

* a session is stamped with the hub's build at its spawn; a restart of the
  same build answers the recorded key, not rebuilt;
* a hub over a different build answers the same key and says ``rebuilt``, in
  the last-active answer and on the session's row;
* ``POST /api/agent-build``, the agent's turn start, answers ``rebuilt`` once,
  stamps the session with the hub's build, and sends ``session_rebuilt``;
* a session with no stamp is not rebuilt, and is stamped at its next spawn;
* the route takes the panel token.

A build is told apart by ``creation.preset_hash`` in the render's
``.osprey-manifest.json``, the fingerprint ``osprey build`` stamps.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.agent_record.client import ClientAnswer
from osprey.audit.posture import OSPREY_AGENT_DATA_ROOT
from osprey.interfaces import web_auth
from osprey.interfaces.web_terminal import session_handoff, session_meta
from osprey.interfaces.web_terminal.routes import agent_turn as agent_turn_routes
from osprey.interfaces.web_terminal.routes import session as session_routes
from osprey_connectors import control_context, posture_store
from tests.agent_record.fakes import FakeRecordClient

ME = "alice"


class RecordingBroadcaster:
    def __init__(self) -> None:
        self.frames: list[dict] = []

    def broadcast(self, data: dict, *, reliable: bool = False) -> None:  # noqa: ARG002
        self.frames.append(data)


@pytest.fixture
def state_root(tmp_path, monkeypatch):
    root = tmp_path / "shared_agent_data"
    root.mkdir()
    monkeypatch.delenv(posture_store.CONTROL_CONTEXT_DIR_ENV_VAR, raising=False)
    monkeypatch.setenv(OSPREY_AGENT_DATA_ROOT, str(root))
    control_context.invalidate_cache()
    yield root
    control_context.invalidate_cache()


@pytest.fixture
def record(monkeypatch):
    fake = FakeRecordClient()
    monkeypatch.setattr(session_routes, "record_client", lambda: fake)
    return fake


@pytest.fixture
def render(tmp_path):
    return tmp_path / "build"


def _build(render: Path, fingerprint: str) -> None:
    """``osprey build``: the render's manifest carries *fingerprint* from now on."""
    render.mkdir(parents=True, exist_ok=True)
    manifest = {"creation": {"preset_hash": fingerprint}}
    (render / ".osprey-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _hub(render: Path) -> TestClient:
    """A started hub serving *render*, over the operator's one state directory."""
    app = FastAPI()
    app.include_router(session_routes.router)
    app.include_router(agent_turn_routes.router)
    app.state.terminal_user = ME
    app.state.project_cwd = str(render)
    app.state.broadcaster = RecordingBroadcaster()
    return TestClient(app)


def _session(hub: TestClient) -> str:
    """A session spawned fresh on *hub* and left as its last-active one; its key."""
    key = str(uuid.uuid4())
    session_handoff._record_spawn(hub.app, key, None)
    assert hub.put("/api/sessions/last-active", json={"session_key": key}).is_success
    return key


def _last_active(hub: TestClient) -> dict:
    return hub.get("/api/sessions/last-active").json()


def _turn_starts(hub: TestClient, transcript: str) -> bool:
    answer = hub.post("/api/agent-build", json={"session_id": transcript})
    assert answer.status_code == 200
    return answer.json()["rebuilt"]


def _rebuilt_frames(hub: TestClient) -> list[dict]:
    frames = hub.app.state.broadcaster.frames
    return [f for f in frames if f["type"] == session_meta.SESSION_REBUILT_FRAME]


def _row(hub: TestClient, record, transcript: str) -> dict:
    row = {
        "session_id": transcript,
        "persons": [ME],
        "identities": [ME],
        "first_ts": "2026-11-01T09:00:00+00:00",
        "last_ts": "2026-11-01T10:00:00+00:00",
        "message_count": 4,
        "prompt": "hello",
        "truncated": False,
        "run_ids": [],
        "terminal_session": "",
    }
    record.answers["list_sessions"] = ClientAnswer(data=[row], complete=True)
    return hub.get("/api/sessions").json()["sessions"][0]


@pytest.mark.usefixtures("state_root")
class TestASessionAcrossBuilds:
    def test_a_restart_of_the_same_build_answers_the_key_not_rebuilt(self, render):
        _build(render, "sha256:one")
        key = _session(_hub(render))

        answer = _last_active(_hub(render))

        assert (answer["session_key"], answer["rebuilt"]) == (key, False)

    def test_a_different_build_answers_the_key_and_says_rebuilt(self, render, record):
        _build(render, "sha256:one")
        key = _session(_hub(render))

        _build(render, "sha256:two")  # another variant, same directory
        hub = _hub(render)
        answer = _last_active(hub)

        assert (answer["session_key"], answer["rebuilt"]) == (key, True)
        assert _row(hub, record, key)["rebuilt"] is True

    def test_a_spawn_under_the_new_build_leaves_the_session_rebuilt(self, render):
        """The page resumes the session at load; only the agent's turn takes the notice."""
        _build(render, "sha256:one")
        key = _session(_hub(render))
        _build(render, "sha256:two")
        hub = _hub(render)

        session_handoff._record_spawn(hub.app, key, key)

        assert _last_active(hub)["rebuilt"] is True

    def test_the_agents_turn_start_is_told_once_and_clears_the_mark(self, render, record):
        _build(render, "sha256:one")
        key = _session(_hub(render))
        _build(render, "sha256:two")
        hub = _hub(render)

        assert _turn_starts(hub, key) is True

        told = [{"type": session_meta.SESSION_REBUILT_FRAME, "transcript_id": key}]
        assert _rebuilt_frames(hub) == told
        assert _turn_starts(hub, key) is False
        assert _last_active(hub)["rebuilt"] is False
        assert _row(hub, record, key)["rebuilt"] is False
        assert _last_active(_hub(render))["rebuilt"] is False  # the stamp is on disk
        assert _rebuilt_frames(hub) == told

    def test_a_second_rebuild_is_told_again(self, render):
        _build(render, "sha256:one")
        key = _session(_hub(render))
        _build(render, "sha256:two")
        assert _turn_starts(_hub(render), key) is True

        _build(render, "sha256:three")

        assert _turn_starts(_hub(render), key) is True

    def test_a_turn_under_the_build_of_the_spawn_is_not_a_rebuild(self, render):
        _build(render, "sha256:one")
        hub = _hub(render)
        key = _session(hub)

        assert _turn_starts(hub, key) is False
        assert _rebuilt_frames(hub) == []


@pytest.mark.usefixtures("state_root")
class TestASessionWithNoStamp:
    def test_it_is_not_rebuilt_and_its_turn_is_told_nothing(self, render):
        _build(render, "sha256:two")
        hub = _hub(render)
        key = str(uuid.uuid4())
        assert hub.put("/api/sessions/last-active", json={"session_key": key}).is_success

        assert _last_active(hub)["rebuilt"] is False
        assert _turn_starts(hub, key) is False

    def test_its_next_spawn_stamps_it(self, render):
        _build(render, "sha256:two")
        hub = _hub(render)
        key = str(uuid.uuid4())

        session_handoff._record_spawn(hub.app, key, key)

        assert session_meta.get(hub.app, key)["build"] == "sha256:two"

    def test_a_render_with_no_manifest_stamps_nothing(self, render):
        render.mkdir()
        hub = _hub(render)
        key = _session(hub)

        assert session_meta.get(hub.app, key)["build"] is None
        assert _turn_starts(hub, key) is False

    def test_an_id_that_is_no_session_uuid_stamps_nothing(self, render):
        _build(render, "sha256:two")
        hub = _hub(render)

        assert _turn_starts(hub, "not-a-uuid") is False
        assert session_meta.get(hub.app, "not-a-uuid")["build"] is None


def test_the_turn_start_report_takes_the_panel_token():
    assert ("POST", "/api/agent-build") in web_auth.PANEL_TIER_ROUTES
