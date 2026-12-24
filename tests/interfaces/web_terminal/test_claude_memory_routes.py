"""Tests for the note routes under /api/claude-memory."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from osprey.agent_runner.project_paths import claude_project_dir
from osprey.interfaces import common_middleware
from osprey.interfaces.common_middleware import (
    AUDIT_ACCOUNT_HEADER,
    AUDIT_SUBJECT_HEADER,
    OWNER_STATE_KEY,
)
from osprey.interfaces.web_terminal.claude_memory_service import MEMORY_TRUNCATION_LIMIT
from osprey.interfaces.web_terminal.routes.memory import (
    AUDIT_SUBJECT_NOTE_ADD,
    AUDIT_SUBJECT_NOTE_DELETE,
    AUDIT_SUBJECT_NOTE_EDIT,
)
from tests.interfaces.web_terminal._started_app import terminal_client

#: The terminal's login, the writer word when nothing more specific is known.
LOGIN = "carol"

#: A subject as a sign-in provider forwards it: opaque, never a person's word.
OIDC_SUBJECT = "auth0-7f3a9c2e5b1d4e8f"

#: A handle in the right form that names no note.
STALE_HANDLE = "0" * 64 + ":0"

_NOTE_SUBJECTS = {AUDIT_SUBJECT_NOTE_ADD, AUDIT_SUBJECT_NOTE_EDIT, AUDIT_SUBJECT_NOTE_DELETE}

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def fake_home(tmp_path, monkeypatch):
    """Redirect ``Path.home()`` to a temp directory and unset ``CLAUDE_CONFIG_DIR``.

    The notebook lives under ``$CLAUDE_CONFIG_DIR`` when it is set, so a
    developer or container shell exporting it would otherwise aim these tests at
    a real Claude Code state root.
    """
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    return tmp_path


@pytest.fixture()
def gate_client(workspace_dir, fake_home):  # noqa: ARG001
    """The app behind its real gate, whose operator credential names an account."""
    with terminal_client(workspace_dir) as c:
        c.app.state.terminal_user = LOGIN
        yield c


@pytest.fixture()
def client(monkeypatch, gate_client):
    """The app behind a gate whose credential admits without naming anyone."""
    stamp = common_middleware._stamp_owner
    monkeypatch.setattr(
        common_middleware, "_stamp_owner", lambda scope, _account: stamp(scope, None)
    )
    return gate_client


@pytest.fixture()
def audit(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every note audit line filed in this process, as the fields handed to the writer."""
    lines: list[dict[str, Any]] = []

    def record(**fields: Any) -> str:
        lines.append(fields)
        return "entry"

    monkeypatch.setattr("osprey.audit.writer.record", record)
    return lines


def _project_dir(client) -> Path:
    return claude_project_dir(client.app.state.project_cwd)


def _notebook(client) -> str:
    path = _project_dir(client) / "memory" / "MEMORY.md"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _sidecar(client) -> str:
    path = _project_dir(client) / "notes_meta.json"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _seed(client, text: str) -> None:
    memory = _project_dir(client) / "memory"
    memory.mkdir(parents=True, exist_ok=True)
    (memory / "MEMORY.md").write_text(text, encoding="utf-8")


def _items(client, **headers: str) -> list[dict]:
    response = client.get("/api/claude-memory", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()["items"]


def _add(client, text: str, headers: dict[str, str] | None = None) -> dict:
    response = client.post("/api/claude-memory", json={"text": text}, headers=headers or {})
    assert response.status_code == 200, response.text
    return response.json()


def _note_lines(audit: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line for line in audit if line.get("subject") in _NOTE_SUBJECTS]


# ---------------------------------------------------------------------------
# List
# ---------------------------------------------------------------------------


class TestList:
    def test_an_empty_notebook_lists_no_notes(self, client):
        body = client.get("/api/claude-memory").json()
        assert body["items"] == []
        assert body["past_load_limit"] is False
        assert body["line_limit"] == MEMORY_TRUNCATION_LIMIT

    def test_lists_the_notebook_entries_in_file_order(self, client):
        _seed(client, "- first note\n- second note\n")
        assert [item["text"] for item in _items(client)] == ["first note", "second note"]

    def test_a_hand_written_entry_shows_no_writer(self, client):
        _seed(client, "- written by hand\n")
        (item,) = _items(client)
        assert item["writer"] is None

    def test_the_answer_names_no_file_or_path(self, client):
        _seed(client, "## Beam\n- a note\n")
        _add(client, "another note")
        served = json.dumps(client.get("/api/claude-memory").json())
        assert "MEMORY.md" not in served
        assert "notes_meta" not in served
        assert str(_project_dir(client)) not in served
        assert not re.search(r"\b[\w-]+\.md\b", served)


# ---------------------------------------------------------------------------
# Add
# ---------------------------------------------------------------------------


class TestAdd:
    def test_a_page_added_note_is_in_the_notebook(self, client):
        item = _add(client, "Kicker 3 drifts after a cold start")
        assert "Kicker 3 drifts after a cold start" in _notebook(client)
        assert item["text"].endswith("Kicker 3 drifts after a cold start")
        assert [i["handle"] for i in _items(client)] == [item["handle"]]

    def test_the_writer_is_the_terminal_login(self, client):
        item = _add(client, "a note")
        assert item["writer"] == LOGIN
        assert _items(client)[0]["writer"] == LOGIN

    def test_the_writer_is_the_gate_minted_account_first(self, gate_client):
        captured: list[str] = []
        original = common_middleware._stamp_owner

        def spy(scope, account):
            original(scope, account)
            captured.append(scope["state"].get(OWNER_STATE_KEY))

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(common_middleware, "_stamp_owner", spy)
            item = _add(gate_client, "a note", {AUDIT_ACCOUNT_HEADER: "ops"})
        assert captured and captured[-1]
        assert item["writer"] == captured[-1]

    def test_the_writer_is_the_forwarded_roster_account_when_known(self, client):
        item = _add(client, "a note", {AUDIT_ACCOUNT_HEADER: "ops"})
        assert item["writer"] == "ops"

    def test_the_writer_is_never_a_raw_oidc_subject(self, client):
        item = _add(client, "a note", {AUDIT_SUBJECT_HEADER: OIDC_SUBJECT})
        assert item["writer"] == LOGIN
        assert OIDC_SUBJECT not in json.dumps(_items(client))
        assert LOGIN in _sidecar(client)
        assert OIDC_SUBJECT not in _sidecar(client)
        assert OIDC_SUBJECT not in _notebook(client)

    def test_an_oidc_subject_beside_an_account_records_the_account(self, client):
        headers = {AUDIT_SUBJECT_HEADER: OIDC_SUBJECT, AUDIT_ACCOUNT_HEADER: "ops"}
        item = _add(client, "a note", headers)
        assert item["writer"] == "ops"
        assert OIDC_SUBJECT not in _sidecar(client)

    def test_an_unrecordable_account_falls_back_to_the_login(self, client):
        item = _add(client, "a note", {AUDIT_ACCOUNT_HEADER: "not a roster word"})
        assert item["writer"] == LOGIN

    def test_a_forwarded_assistant_word_is_never_the_writer(self, client):
        item = _add(client, "a note", {AUDIT_ACCOUNT_HEADER: "assistant"})
        assert item["writer"] == LOGIN

    def test_empty_text_is_refused(self, client):
        response = client.post("/api/claude-memory", json={"text": "   "})
        assert response.status_code == 422
        assert _notebook(client) == ""

    def test_a_body_without_text_is_refused(self, client):
        response = client.post("/api/claude-memory", json={"filename": "x.md", "content": "x"})
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Edit
# ---------------------------------------------------------------------------


class TestEdit:
    def test_an_edit_replaces_the_note_and_answers_its_new_handle(self, client):
        item = _add(client, "old words")
        response = client.put(f"/api/claude-memory/{item['handle']}", json={"text": "new words"})
        assert response.status_code == 200, response.text
        edited = response.json()
        assert edited["handle"] != item["handle"]
        assert "new words" in _notebook(client)
        assert "old words" not in _notebook(client)
        assert [i["handle"] for i in _items(client)] == [edited["handle"]]

    def test_a_stale_handle_answers_409(self, client):
        _add(client, "a note")
        response = client.put(f"/api/claude-memory/{STALE_HANDLE}", json={"text": "x"})
        assert response.status_code == 409

    def test_an_edit_with_the_handle_it_replaced_answers_409(self, client):
        item = _add(client, "old words")
        client.put(f"/api/claude-memory/{item['handle']}", json={"text": "new words"})
        response = client.put(f"/api/claude-memory/{item['handle']}", json={"text": "again"})
        assert response.status_code == 409

    def test_a_malformed_handle_answers_422(self, client):
        response = client.put("/api/claude-memory/CLAUDE.md", json={"text": "x"})
        assert response.status_code == 422

    def test_empty_text_answers_422(self, client):
        item = _add(client, "a note")
        response = client.put(f"/api/claude-memory/{item['handle']}", json={"text": ""})
        assert response.status_code == 422
        assert "a note" in _notebook(client)


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


class TestDelete:
    def test_a_deleted_note_is_not_in_the_notebook(self, client):
        keep = _add(client, "keep this")
        gone = _add(client, "delete this")
        response = client.delete(f"/api/claude-memory/{gone['handle']}")
        assert response.status_code == 200, response.text
        assert response.json() == {"handle": gone["handle"], "deleted": True}
        assert "delete this" not in _notebook(client)
        assert "keep this" in _notebook(client)
        assert [i["handle"] for i in _items(client)] == [keep["handle"]]

    def test_a_stale_handle_answers_409(self, client):
        response = client.delete(f"/api/claude-memory/{STALE_HANDLE}")
        assert response.status_code == 409

    def test_deleting_twice_answers_409(self, client):
        item = _add(client, "a note")
        client.delete(f"/api/claude-memory/{item['handle']}")
        assert client.delete(f"/api/claude-memory/{item['handle']}").status_code == 409

    def test_a_malformed_handle_answers_422(self, client):
        assert client.delete("/api/claude-memory/CLAUDE.md").status_code == 422


# ---------------------------------------------------------------------------
# One shared login
# ---------------------------------------------------------------------------


class TestSharedLogin:
    def test_two_people_on_one_shared_login_share_the_notebook(self, client):
        alice = {AUDIT_ACCOUNT_HEADER: "ops", AUDIT_SUBJECT_HEADER: "alice"}
        bob = {AUDIT_ACCOUNT_HEADER: "ops", AUDIT_SUBJECT_HEADER: "bob"}
        first = _add(client, "from the first person", alice)
        second = _add(client, "from the second person", bob)

        assert [i["handle"] for i in _items(client, **alice)] == [
            first["handle"],
            second["handle"],
        ]
        assert _items(client, **alice) == _items(client, **bob)

        edited = client.put(
            f"/api/claude-memory/{first['handle']}",
            json={"text": "changed by the second"},
            headers=bob,
        )
        assert edited.status_code == 200, edited.text
        assert (
            client.delete(f"/api/claude-memory/{second['handle']}", headers=alice).status_code
            == 200
        )
        assert [i["text"] for i in _items(client, **alice)] == [edited.json()["text"]]
        assert {i["writer"] for i in _items(client, **bob)} == {"ops"}


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


class TestAudit:
    def test_each_change_files_one_audit_line(self, client, audit):
        item = _add(client, "secret words")
        edited = client.put(f"/api/claude-memory/{item['handle']}", json={"text": "other"}).json()
        client.delete(f"/api/claude-memory/{edited['handle']}")

        lines = _note_lines(audit)
        assert [line["subject"] for line in lines] == [
            AUDIT_SUBJECT_NOTE_ADD,
            AUDIT_SUBJECT_NOTE_EDIT,
            AUDIT_SUBJECT_NOTE_DELETE,
        ]
        assert all(line["decision"] == "allowed" for line in lines)
        assert f"handle={item['handle']}" in lines[0]["detail"]
        assert f"handle={edited['handle']}" in lines[1]["detail"]
        assert f"was={item['handle']}" in lines[1]["detail"]
        assert f"handle={edited['handle']}" in lines[2]["detail"]
        assert all(f"writer={LOGIN}" in line["detail"] for line in lines)

    def test_the_note_text_is_never_in_the_audit_line(self, client, audit):
        _add(client, "secret words")
        (line,) = _note_lines(audit)
        assert "secret" not in json.dumps(line)

    def test_the_audit_line_names_the_account_never_a_raw_subject_as_writer(self, client, audit):
        _add(client, "a note", {AUDIT_SUBJECT_HEADER: OIDC_SUBJECT, AUDIT_ACCOUNT_HEADER: "ops"})
        (line,) = _note_lines(audit)
        assert "writer=ops" in line["detail"]
        assert "account=ops" in line["detail"]
        assert OIDC_SUBJECT not in line["detail"]

    def test_a_refused_change_is_audited_as_refused(self, client, audit):
        client.delete(f"/api/claude-memory/{STALE_HANDLE}")
        (line,) = _note_lines(audit)
        assert line["subject"] == AUDIT_SUBJECT_NOTE_DELETE
        assert line["decision"] == "refused"
        assert "status=409" in line["detail"]

    def test_a_failing_audit_writer_never_fails_the_change(self, client, monkeypatch):
        def broken(**_fields: Any) -> str:
            raise OSError("audit store is gone")

        monkeypatch.setattr("osprey.audit.writer.record", broken)
        _add(client, "still saved")
        assert "still saved" in _notebook(client)
