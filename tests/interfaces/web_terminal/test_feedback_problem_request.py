"""A Feedback submission is a Problem request when Requests are on and a person sent it.

The Feedback route writes one ``feedback`` entry per submission, as it always
has. When ``requests.enabled`` is on in the app's render and the record says
the caller is a person, that entry carries ``request_kind: "problem"`` and is
written through the app instance's spool, like the request routes write; the
fold then reads it as the filing of a Problem request, and the answer names
that request. Otherwise the entry carries no stamp and is no request.

The record is the folding fake of :mod:`tests.requests.test_submit`: each
login's app reads the spools under one root, folded, so a receiver's app sees
what a person's Feedback form wrote.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.agent_record import contract as c
from osprey.agent_record import writer
from osprey.interfaces.web_terminal.config_view import TerminalConfigView
from osprey.interfaces.web_terminal.routes import feedback as module
from osprey.requests import state as st
from osprey.requests import submit
from tests.agent_record.fakes import FakeRecordClient
from tests.requests.test_submit import ALICE, CARD, CAROL, FoldRecord, spool_lines


@pytest.fixture(autouse=True)
def _record_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)


@pytest.fixture(autouse=True)
def _off_the_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """No session context is read: the composer's record and stores are fakes."""
    store = MagicMock()
    store.list_entries.return_value = []
    store.run_groups.return_value = {}
    monkeypatch.setattr(module, "record_client", lambda: FakeRecordClient())
    monkeypatch.setattr("osprey.stores.artifact_store.ArtifactStore", lambda *a, **k: store)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "spool"


def _config(tmp_path: Path, enabled: bool | None) -> Path:
    path = tmp_path / f"config-{enabled}.yml"
    config: dict[str, Any] = {"project_name": "feedback-problem"}
    if enabled is not None:
        config["requests"] = {"enabled": enabled}
    path.write_text(yaml.safe_dump(config))
    return path


def _app(
    root: Path,
    login: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    config: Path,
    record: Any = "fold",
    spool: Any = "own",
) -> TestClient:
    """One terminal app for *login*: its record client, its spool, its render."""
    app = FastAPI()
    app.include_router(module.router)
    app.state.terminal_user = login
    app.state.app_name = "OSPREY Test Rig"
    app.state.transcript_map = {}
    app.state.transcript_map_provisional = False
    app.state.terminal_config = TerminalConfigView(config)
    app.state.record_client = FoldRecord(root, login) if record == "fold" else record
    app.state.request_spool_dir = root / login if spool == "own" else spool
    # The process's own spool is the login's too: an unstamped entry lands
    # where the fold reads it, so "not a request" is a fold result, not a miss.
    monkeypatch.setenv(c.SPOOL_DIR_ENV, str(root / login))
    return TestClient(app)


def _send(client: TestClient, text: str = "the ORM panel froze on open") -> dict[str, Any]:
    response = client.post(
        "/api/feedback",
        json={"text": text, "channel": "local", "include_context": False},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _feedback_lines(root: Path, login: str) -> list[dict[str, Any]]:
    return [line for line in spool_lines(root / login) if line["kind"] == c.KIND_FEEDBACK]


def _receiver_sees(root: Path) -> list[dict[str, Any]]:
    answer = FoldRecord(root, CAROL).requests_list(wait=c.Drain())
    return list(answer.data["requests"])


# -- stamped -------------------------------------------------------------------


def test_a_persons_feedback_is_one_entry_stamped_as_a_problem(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, True))

    answer = _send(client)

    (line,) = _feedback_lines(root, ALICE)
    assert spool_lines(root / ALICE) == [line]  # nothing else is written
    assert line["entry_id"] == answer["id"]
    assert line["body"][c.FEEDBACK_REQUEST_KIND_FIELD] == st.KIND_PROBLEM
    assert line["body"]["text"] == "the ORM panel froze on open"
    assert answer["request_id"] == c.spool_key(ALICE, answer["id"])


def test_a_stamped_entry_appears_as_a_problem_for_a_receiver(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, True))

    answer = _send(client)

    (request,) = _receiver_sees(root)
    assert request["id"] == answer["request_id"]
    assert request["kind"] == st.KIND_PROBLEM
    assert request["origin"] == st.ORIGIN_FEEDBACK
    assert request["sender"] == ALICE
    assert request["title"] == "the ORM panel froze on open"
    assert request["state"] == st.STATE_WAITING


def test_the_answer_carries_the_filed_problem_as_the_record_reads_it_back(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, True))

    answer = _send(client)

    assert answer["request"]["id"] == answer["request_id"]
    assert answer["request"]["kind"] == st.KIND_PROBLEM
    assert answer["request"]["state"] == st.STATE_WAITING


def test_a_problem_that_does_not_read_back_in_time_is_still_filed(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = FoldRecord(root, ALICE)
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, True), record=record)
    record.hidden.add(c.spool_key(ALICE, "pending"))
    monkeypatch.setattr(module, "_new_entry_id", lambda: "pending")

    answer = _send(client)

    assert answer["request_id"] == c.spool_key(ALICE, "pending")
    assert answer["request"] is None
    assert len(_feedback_lines(root, ALICE)) == 1


def test_a_problem_from_the_requests_form_is_the_same_single_entry(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Requests form sends a Problem as its title, a blank line and its
    text, with the context the person ticked: one entry, titled by the title."""
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, True))

    response = client.post(
        "/api/feedback",
        json={
            "text": "ORM panel freezes\n\nIt hangs on open since this morning.",
            "channel": "local",
            "include_metadata": True,
            "include_context": True,
            "scrollback": "$ osprey orm\nTraceback ...",
        },
    )

    assert response.status_code == 200, response.text
    answer = response.json()
    (line,) = _feedback_lines(root, ALICE)
    assert spool_lines(root / ALICE) == [line]
    assert line["body"]["include_context"] is True
    assert line["body"]["scrollback"] == "$ osprey orm\nTraceback ..."
    (request,) = _receiver_sees(root)
    assert request["id"] == answer["request_id"] == answer["request"]["id"]
    assert request["title"] == "ORM panel freezes"
    assert request["text"] == "ORM panel freezes\n\nIt hangs on open since this morning."
    assert request["origin"] == st.ORIGIN_FEEDBACK


def test_requests_on_by_default_stamps_too(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, None))

    answer = _send(client)

    assert answer["request_id"] == c.spool_key(ALICE, answer["id"])


def test_each_submission_is_its_own_entry_and_its_own_problem(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, True))

    first = _send(client, "first report")
    second = _send(client, "second report")

    assert len(_feedback_lines(root, ALICE)) == 2
    assert {r["id"] for r in _receiver_sees(root)} == {first["request_id"], second["request_id"]}


def test_a_stamped_entry_not_stored_is_a_500(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, True))
    monkeypatch.setattr(writer, "write_batch", lambda *_a, **_k: None)

    response = client.post(
        "/api/feedback", json={"text": "lost", "channel": "local", "include_context": False}
    )

    assert response.status_code == 500
    assert _feedback_lines(root, ALICE) == []


def test_the_record_off_switch_refuses_a_stamped_entry_as_it_refuses_any(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, True))
    monkeypatch.setenv(c.RECORD_OFF_ENV, c.RECORD_OFF_VALUE)

    response = client.post(
        "/api/feedback", json={"text": "off", "channel": "local", "include_context": False}
    )

    assert response.status_code == 500
    assert _feedback_lines(root, ALICE) == []


# -- not stamped ---------------------------------------------------------------


def _unstamped(root: Path, login: str, answer: dict[str, Any]) -> None:
    (line,) = _feedback_lines(root, login)
    assert line["entry_id"] == answer["id"]
    assert c.FEEDBACK_REQUEST_KIND_FIELD not in line["body"]
    assert answer["request_id"] is None
    assert answer["request"] is None
    assert _receiver_sees(root) == []


def test_with_requests_off_feedback_is_no_request(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, False))

    _unstamped(root, ALICE, _send(client))


def test_with_no_person_behind_the_login_feedback_is_no_request(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _app(root, CARD, monkeypatch, config=_config(tmp_path, True))

    _unstamped(root, CARD, _send(client))


def test_with_the_record_unavailable_feedback_is_still_delivered_unstamped(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = FoldRecord(root, ALICE)
    record.unavailable = "connection refused"
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, True), record=record)

    _unstamped(root, ALICE, _send(client))


def test_with_no_record_client_or_no_spool_feedback_is_no_request(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, True)
    _unstamped(root, ALICE, _send(_app(root, ALICE, monkeypatch, config=config, record=None)))
    for path in (root / ALICE).iterdir():
        path.unlink()
    _unstamped(root, ALICE, _send(_app(root, ALICE, monkeypatch, config=config, spool=None)))


def test_with_requests_off_the_record_is_not_asked(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = FoldRecord(root, ALICE)
    client = _app(root, ALICE, monkeypatch, config=_config(tmp_path, False), record=record)

    _send(client)

    assert record.calls_to("requests_list") == []


def test_a_feedback_entry_written_before_this_change_is_not_a_request(root: Path) -> None:
    """An entry shaped as the route wrote it before: every field, no stamp."""
    (root / ALICE).mkdir(parents=True)
    line = c.SpoolLine(
        entry_id="a" * 32,
        kind=c.KIND_FEEDBACK,
        ts="2026-10-25T09:00:00+00:00",
        body={
            "id": "a" * 32,
            "identity": ALICE,
            "created_at": "2026-10-25T09:00:00+00:00",
            "channel": "local",
            "session_id": None,
            "excerpt": "an old report",
            "context_status": "no_session",
            "text": "an old report",
            "context": "",
            "scrollback": "",
            "refs": [],
        },
    )
    assert writer.write_batch(root / ALICE, [line])

    assert _receiver_sees(root) == []
