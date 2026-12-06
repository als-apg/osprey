"""The request routes under ``/api/terminal/requests``.

Each app instance carries its own record client and spool (``app.state``), so
the tests run several logins' apps in one process against one folding fake
record (:class:`tests.requests.test_submit.FoldRecord`): what one login writes
to its spool, another login's app reads back folded. :class:`RoutesRecord`
adds the record's session and duplicates reads and its tracker flag.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.agent_record import contract as c
from osprey.agent_record.client import ClientAnswer, RecordClient
from osprey.agent_record.reader import _request_json
from osprey.interfaces.web_terminal import app as app_module
from osprey.interfaces.web_terminal.config_view import TerminalConfigView
from osprey.interfaces.web_terminal.routes import requests as routes
from osprey.interfaces.web_terminal.routes import router as composite_router
from osprey.requests import filing, submit
from osprey.requests import state as st
from osprey.requests.access import visible
from tests.fixtures.web_terminal_render import terminal_render
from tests.requests.test_submit import ALICE, BOB, CARD, CAROL, STANDINGS, FoldRecord, spool_lines

BASE = "/api/terminal/requests"
DAVE = "dave"  # a second receiver

TURN_KEY = "cc:alice:3f2504e0-4f89-41d3-9a0c-0305e82c3301:u1:0"

#: A browser's session key and the transcripts a ``/clear`` moved it between.
SESSION_KEY = "3f2504e0-4f89-41d3-9a0c-0305e82c3301"  # gitleaks:allow - a test session id
AFTER_CLEAR = "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
SOMEONE_ELSES = "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed"

DUPLICATES = [{"title": "RF trips", "url": "https://tracker/1", "state": "open"}]


class RoutesRecord(FoldRecord):
    """:class:`FoldRecord` with the tracker flag and the session and duplicates reads.

    ``request_session`` answers the sender and a receiver, and only for a
    request with a session attached; ``request_duplicates`` a receiver only.
    """

    def __init__(self, root: Path, login: str, standings: dict[str, str | None]) -> None:
        super().__init__(root, login, standings)
        self.tracker = False

    def requests_list(self, *, wait: Any = None) -> ClientAnswer:
        answer = super().requests_list(wait=wait)
        if answer.available:
            answer.data["tracker_configured"] = self.tracker
        return answer

    def _receiver(self) -> bool:
        return self.standings.get(self.login) == st.STANDING_RECEIVER

    def _found(self, request_id: str) -> st.Request | None:
        return next((r for r in self._visible(c.Drain()) if r.id == request_id), None)

    def request_session(self, request_id: str, *, wait: Any = None) -> ClientAnswer:
        self.calls.append(("request_session", {"request_id": request_id, "wait": wait}))
        if self.unavailable:
            return ClientAnswer.failed(self.unavailable)
        found = self._found(request_id)
        if found is None or found.session_id is None:
            return ClientAnswer(data=None, complete=True)
        assert visible(found, self.login, receiver=self._receiver())
        if found.sender != self.login and not self._receiver():
            return ClientAnswer(data=None, complete=True)
        turns = [
            {"role": "user", "text": "set it", "at": _request_json(found, unread=False)["filed_at"]}
        ]
        return ClientAnswer(data={"turns": turns, "truncated": False, "steps": 0}, complete=True)

    def request_duplicates(self, request_id: str, *, wait: Any = None) -> ClientAnswer:
        self.calls.append(("request_duplicates", {"request_id": request_id, "wait": wait}))
        if self.unavailable:
            return ClientAnswer.failed(self.unavailable)
        if self._found(request_id) is None or not self._receiver():
            return ClientAnswer(data=None, complete=True)
        return ClientAnswer(data={"duplicates": DUPLICATES if self.tracker else []}, complete=True)


@pytest.fixture(autouse=True)
def _record_on(monkeypatch):
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "spool"


def _config(tmp_path: Path, enabled: bool | None = True) -> Path:
    path = tmp_path / f"config-{enabled}.yml"
    config: dict[str, Any] = {"project_name": "requests-routes"}
    if enabled is not None:
        config["requests"] = {"enabled": enabled}
    path.write_text(yaml.safe_dump(config))
    return path


def terminal(
    root: Path,
    login: str,
    *,
    config: Path | None,
    record: Any = None,
    spool: Path | None | str = "own",
) -> tuple[TestClient, FoldRecord]:
    """One terminal app instance for *login*: its own record client and spool."""
    standings = {**STANDINGS, DAVE: st.STANDING_RECEIVER}
    record = record if record is not None else RoutesRecord(root, login, standings)
    app = FastAPI()
    app.include_router(routes.router)
    app.state.terminal_config = TerminalConfigView(config)
    app.state.record_client = record
    app.state.request_spool_dir = root / login if spool == "own" else spool
    return TestClient(app), record


@pytest.fixture
def config(tmp_path) -> Path:
    return _config(tmp_path)


def _file(client: TestClient, **overrides: Any):
    body: dict[str, Any] = {
        "kind": st.KIND_ACCESS,
        "title": "Write the RF setpoint",
        "text": "for the conditioning run",
        "origin": "chip",
        "facts": {"tool": "channel_write", "reason": "tier"},
        "subject_key": "channel_write:tier",
        "client_token": "tok-1",
    }
    body.update(overrides)
    return client.post(BASE, json=body)


def _filed(client: TestClient, **overrides: Any) -> dict[str, Any]:
    response = _file(client, **overrides)
    assert response.status_code == 200, response.text
    return response.json()["request"]


# -- mounting and the app's seams ----------------------------------------------


def test_the_routes_are_mounted_in_the_terminal_router(root, config):
    client, _ = terminal(root, CAROL, config=config)
    app = FastAPI()
    app.include_router(composite_router)
    app.state.__dict__.update(client.app.state.__dict__)
    mounted = TestClient(app)
    assert mounted.get(BASE).status_code == 200
    filed = _filed(mounted, kind=st.KIND_NOTICE, subject_key=None, origin="form")
    assert mounted.get(f"{BASE}/{filed['id']}").status_code == 200
    assert mounted.post(f"{BASE}/{filed['id']}/withdraw").status_code == 200


def test_the_app_reads_its_record_client_and_spool_once(monkeypatch, tmp_path):
    monkeypatch.setenv(c.SPOOL_DIR_ENV, str(tmp_path / "spool" / ALICE))
    client, spool = app_module._request_seams()
    assert isinstance(client, RecordClient)
    assert spool == tmp_path / "spool" / ALICE


def test_an_unresolvable_spool_is_none_not_a_crash(monkeypatch):
    monkeypatch.delenv(c.SPOOL_DIR_ENV, raising=False)

    def boom() -> Path:
        raise RuntimeError("no project root")

    monkeypatch.setattr("osprey.agent_record.writer.spool_dir", boom)
    _, spool = app_module._request_seams()
    assert spool is None


# -- 404, 503 ------------------------------------------------------------------

ROUTES = [
    ("GET", BASE, None),
    ("GET", BASE + "/sp:alice:e1", None),
    ("POST", BASE, {"kind": "access", "title": "t", "origin": "form"}),
    ("POST", BASE + "/sp:alice:e1/reply", {"text": "hi"}),
    ("GET", BASE + "/sp:alice:e1/session", None),
    ("GET", BASE + "/sp:alice:e1/duplicates", None),
    ("POST", BASE + "/sp:alice:e1/close", {"cause": "closed", "text": "done"}),
    ("POST", BASE + "/sp:alice:e1/issue", {"title": "t"}),
    ("POST", BASE + "/sp:alice:e1/withdraw", None),
    ("POST", BASE + "/sp:alice:e1/seen", {"upto": "e1"}),
]


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_every_route_is_404_when_requests_are_off(root, tmp_path, method, path, body):
    client, record = terminal(root, ALICE, config=_config(tmp_path, enabled=False))
    response = client.request(method, path, json=body)
    assert response.status_code == 404
    assert record.calls == []


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_every_route_is_404_when_the_record_says_no_person(root, config, method, path, body):
    client, _ = terminal(root, CARD, config=config)
    assert client.request(method, path, json=body).status_code == 404
    assert spool_lines(root / CARD) == []


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_every_route_is_503_when_the_record_cannot_be_asked(root, config, method, path, body):
    client, record = terminal(root, ALICE, config=config)
    record.unavailable = "agent-record is unreachable"
    response = client.request(method, path, json=body)
    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "record_unavailable"


def test_a_terminal_without_a_record_client_answers_503(root, config):
    client, _ = terminal(root, ALICE, config=config)
    client.app.state.record_client = None
    assert client.get(BASE).status_code == 503


@pytest.mark.parametrize(("method", "path", "body"), [*ROUTES, ("GET", BASE + "/count", None)])
def test_every_route_is_404_when_the_record_client_was_never_configured(
    root, config, method, path, body
):
    client, _ = terminal(root, ALICE, config=config)
    client.app.state.record_client = RecordClient.from_env({})
    assert client.request(method, path, json=body).status_code == 404


def test_requests_are_on_by_default(root, tmp_path):
    client, _ = terminal(root, ALICE, config=_config(tmp_path, enabled=None))
    assert client.get(BASE).status_code == 200


def test_an_unreadable_render_closes_the_routes(root, tmp_path):
    broken = tmp_path / "broken.yml"
    broken.write_text("requests: [unclosed")
    client, _ = terminal(root, ALICE, config=broken)
    assert client.get(BASE).status_code == 404


# -- reading -------------------------------------------------------------------


def test_the_list_is_the_records_answer_with_the_callers_standing(root, config):
    client, _ = terminal(root, CAROL, config=config)
    body = client.get(BASE).json()
    assert body["caller_is_person"] is True
    assert body["caller_is_receiver"] is True
    assert body["receiver_posture"] == "present"
    assert body["requests"] == []


def test_a_request_is_read_by_its_sender_and_a_receiver_and_nobody_else(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    filed = _filed(alice)
    carol, _ = terminal(root, CAROL, config=config)
    bob, _ = terminal(root, BOB, config=config)

    assert alice.get(f"{BASE}/{filed['id']}").json()["id"] == filed["id"]
    assert carol.get(f"{BASE}/{filed['id']}").status_code == 200
    assert bob.get(f"{BASE}/{filed['id']}").status_code == 404
    assert [r["id"] for r in carol.get(BASE).json()["requests"]] == [filed["id"]]
    assert bob.get(BASE).json()["requests"] == []


# -- filing --------------------------------------------------------------------


def test_filing_writes_to_this_apps_spool_and_answers_the_request(root, config):
    client, _ = terminal(root, ALICE, config=config)
    filed = _filed(client)
    assert filed["sender"] == ALICE
    assert filed["state"] == st.STATE_OPEN
    assert filed["session_attached"] is False
    assert filed["origin"] == "chip"
    assert filed["client_token"] == "tok-1"
    [line] = spool_lines(root / ALICE)
    assert filed["id"] == c.spool_key(ALICE, line["entry_id"])


def test_a_duplicate_answers_200_with_the_waiting_request(root, config):
    client, _ = terminal(root, ALICE, config=config)
    first = _filed(client)
    again = _file(client, client_token="tok-2", title="again")
    assert again.status_code == 200
    assert again.json()["duplicate"] is True
    assert again.json()["request"]["id"] == first["id"]
    assert len(spool_lines(root / ALICE)) == 1


def test_a_retry_with_the_same_token_answers_the_request_that_landed(root, config):
    client, _ = terminal(root, ALICE, config=config)
    first = _filed(client, subject_key=None, origin="form")
    retry = _file(client, subject_key=None, origin="form")
    assert retry.json()["duplicate"] is False
    assert retry.json()["request"]["id"] == first["id"]
    assert len(spool_lines(root / ALICE)) == 1


def test_a_retry_after_not_confirmed_files_nothing_twice_while_ingest_lags(root, config):
    client, record = terminal(root, ALICE, config=config)
    original = record.request_get
    record.request_get = lambda request_id, *, wait=None: ClientAnswer(data=None, complete=True)
    lost = _file(client, subject_key=None, origin="form", client_token="tok-lag")
    assert lost.status_code == 504
    landed = lost.json()["detail"]["request_id"]

    # Ingest is still behind: only a drained read sees the landed request.
    record.request_get = original  # type: ignore[method-assign]
    record.lagging.add(landed)
    retry = _file(client, subject_key=None, origin="form", client_token="tok-lag")
    assert retry.status_code == 200, retry.text
    assert retry.json()["request"]["id"] == landed
    assert len(spool_lines(root / ALICE)) == 1


def test_a_duplicate_sent_while_ingest_lags_is_still_a_duplicate(root, config):
    client, record = terminal(root, ALICE, config=config)
    first = _filed(client)
    record.lagging.add(first["id"])
    again = _file(client, client_token="tok-2", title="again")
    assert again.json()["duplicate"] is True
    assert len(spool_lines(root / ALICE)) == 1


def test_a_send_that_does_not_show_answers_an_error_naming_it(root, config):
    client, record = terminal(root, ALICE, config=config)
    record.request_get = lambda request_id, *, wait=None: ClientAnswer(data=None, complete=True)
    response = _file(client)
    assert response.status_code == 504
    detail = response.json()["detail"]
    assert detail["reason"] == "not_confirmed"
    assert detail["request_id"] == c.spool_key(ALICE, spool_lines(root / ALICE)[0]["entry_id"])


def test_a_write_the_spool_refused_is_500(root, config, monkeypatch):
    client, _ = terminal(root, ALICE, config=config)
    monkeypatch.setenv(c.RECORD_OFF_ENV, c.RECORD_OFF_VALUE)
    response = _file(client)
    assert response.status_code == 500
    assert response.json()["detail"]["reason"] == "not_written"


def test_a_terminal_without_a_spool_cannot_file(root, config):
    client, _ = terminal(root, ALICE, config=config, spool=None)
    assert _file(client).status_code == 503


def test_an_unknown_kind_is_409(root, config):
    client, _ = terminal(root, ALICE, config=config)
    response = _file(client, kind="coffee")
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "unknown_kind"


def test_a_notice_from_a_non_receiver_is_409(root, config):
    client, _ = terminal(root, ALICE, config=config)
    response = _file(client, kind=st.KIND_NOTICE, subject_key=None, origin="form")
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "not_receiver"


def test_a_receiver_posts_a_notice_every_person_reads(root, config):
    carol, _ = terminal(root, CAROL, config=config)
    notice = _filed(carol, kind=st.KIND_NOTICE, subject_key=None, origin="form")
    bob, _ = terminal(root, BOB, config=config)
    assert [r["id"] for r in bob.get(BASE).json()["requests"]] == [notice["id"]]


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("close", {"cause": "declined", "text": "no"}),
        ("close", {"cause": "closed", "text": "done"}),
        ("reply", {"text": "seen"}),
        ("issue", {"title": "Beam off"}),
    ],
)
def test_a_notice_is_not_answered_409(root, config, path, body):
    carol, record = terminal(root, CAROL, config=config)
    record.tracker = True
    notice = _filed(carol, kind=st.KIND_NOTICE, subject_key=None, origin="form")
    before = len(spool_lines(root / CAROL))
    response = carol.post(f"{BASE}/{notice['id']}/{path}", json=body)
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "notice_not_answered"
    assert len(spool_lines(root / CAROL)) == before


@pytest.mark.parametrize("origin", ["agent", "scenario", "feedback", "nowhere"])
def test_a_browser_cannot_claim_another_paths_origin(root, config, origin):
    client, _ = terminal(root, ALICE, config=config)
    response = _file(client, origin=origin)
    assert response.status_code == 422
    assert spool_lines(root / ALICE) == []


def test_an_empty_title_is_refused(root, config):
    client, _ = terminal(root, ALICE, config=config)
    assert _file(client, title="").status_code == 422


# -- an Agent request ----------------------------------------------------------


def test_an_agent_request_carries_the_turn_read_from_the_record(root, config):
    client, record = terminal(root, ALICE, config=config)
    record.turns[TURN_KEY] = {
        "key": TURN_KEY,
        "kind": c.KIND_ANSWER,
        "ts": "2026-12-01T09:00:00+00:00",
        "body": {"text": "The RF setpoint is 3.2 MV."},
    }
    filed = _filed(
        client,
        kind=st.KIND_AGENT,
        origin="turn",
        facts={"text": "forged by the browser"},
        subject_key="ignored",
        turn_key=TURN_KEY,
    )
    turn = filed["facts"]["turn"]
    assert turn == {
        "key": TURN_KEY,
        "at": "2026-12-01T09:00:00+00:00",
        "text": "The RF setpoint is 3.2 MV.",
    }
    assert filed["subject_key"] == TURN_KEY
    assert [call["key"] for call in record.calls_to("full_entry")] == [TURN_KEY]


def test_a_turn_the_tailer_has_not_committed_yet_is_read_drained(root, config):
    client, record = terminal(root, ALICE, config=config)
    record.turns[TURN_KEY] = {"key": TURN_KEY, "ts": None, "body": {"text": "just now"}}
    record.lagging.add(TURN_KEY)
    filed = _filed(client, kind=st.KIND_AGENT, origin="turn", turn_key=TURN_KEY)
    assert filed["facts"]["turn"]["text"] == "just now"
    [call] = record.calls_to("full_entry")
    assert call["wait"] == c.Drain(session_id=TURN_KEY.split(":")[2])


def test_a_turn_key_without_a_session_drains_the_callers_scope(root, config):
    client, record = terminal(root, ALICE, config=config)
    key = c.spool_key(ALICE, "e1")
    record.turns[key] = {"key": key, "ts": None, "body": {"text": "x"}}
    _filed(client, kind=st.KIND_AGENT, origin="turn", turn_key=key)
    [call] = record.calls_to("full_entry")
    assert call["wait"] == c.Drain()


def test_an_agent_request_naming_a_tool_call_carries_the_call(root, config):
    client, record = terminal(root, ALICE, config=config)
    record.turns[TURN_KEY] = {
        "key": TURN_KEY,
        "ts": "2026-12-01T09:00:00+00:00",
        "body": {"id": "toolu_1", "name": "channel_write", "input": {"channel": "SR:RF"}},
    }
    filed = _filed(client, kind=st.KIND_AGENT, origin="turn", turn_key=TURN_KEY)
    assert filed["facts"]["turn"]["tool_call"] == {
        "name": "channel_write",
        "input": {"channel": "SR:RF"},
    }


def test_a_second_report_of_the_same_turn_is_a_duplicate(root, config):
    client, record = terminal(root, ALICE, config=config)
    record.turns[TURN_KEY] = {"key": TURN_KEY, "ts": None, "body": {"text": "x"}}
    first = _filed(client, kind=st.KIND_AGENT, origin="turn", turn_key=TURN_KEY)
    again = _file(client, kind=st.KIND_AGENT, origin="turn", turn_key=TURN_KEY, client_token="t2")
    assert again.json()["duplicate"] is True
    assert again.json()["request"]["id"] == first["id"]


def test_an_agent_request_without_a_turn_is_422(root, config):
    client, _ = terminal(root, ALICE, config=config)
    response = _file(client, kind=st.KIND_AGENT, origin="turn")
    assert response.status_code == 422
    assert response.json()["detail"]["reason"] == "turn_required"


def test_a_turn_the_caller_cannot_read_is_422(root, config):
    client, _ = terminal(root, ALICE, config=config)
    response = _file(client, kind=st.KIND_AGENT, origin="turn", turn_key=TURN_KEY)
    assert response.status_code == 422
    assert response.json()["detail"]["reason"] == "unknown_turn"
    assert spool_lines(root / ALICE) == []


def test_a_turn_read_the_record_cannot_answer_is_503(root, config):
    client, record = terminal(root, ALICE, config=config)
    record.full_entry = lambda key, **_: ClientAnswer.failed("down")
    response = _file(client, kind=st.KIND_AGENT, origin="turn", turn_key=TURN_KEY)
    assert response.status_code == 503


# -- attaching the session (D17) -----------------------------------------------


@pytest.fixture
def own_sessions(monkeypatch) -> set[str]:
    """The transcripts this operator holds; ``_session_is_mine`` answers from it."""
    mine: set[str] = {SESSION_KEY, AFTER_CLEAR}
    monkeypatch.setattr(routes, "_session_is_mine", lambda app, tid: tid in mine)
    return mine


def _attached(root: Path, login: str) -> list[Any]:
    return [line["body"].get(c.REQUEST_SESSION_FIELD) for line in spool_lines(root / login)]


@pytest.mark.usefixtures("own_sessions")
def test_an_attached_session_files_the_callers_transcript(root, config):
    client, _ = terminal(root, ALICE, config=config)
    filed = _filed(client, attach_session=True, session_key=SESSION_KEY)
    assert filed["session_attached"] is True
    assert _attached(root, ALICE) == [SESSION_KEY]


@pytest.mark.usefixtures("own_sessions")
def test_after_clear_the_stored_id_is_the_transcript_the_user_was_in(root, config):
    client, _ = terminal(root, ALICE, config=config)
    client.app.state.transcript_map = {SESSION_KEY: AFTER_CLEAR}
    _filed(client, attach_session=True, session_key=SESSION_KEY)
    assert _attached(root, ALICE) == [AFTER_CLEAR]


@pytest.mark.usefixtures("own_sessions")
def test_a_session_that_is_not_the_callers_is_refused(root, config):
    client, _ = terminal(root, ALICE, config=config)
    response = _file(client, attach_session=True, session_key=SOMEONE_ELSES)
    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == routes.SESSION_NOT_YOURS
    assert spool_lines(root / ALICE) == []


@pytest.mark.usefixtures("own_sessions")
def test_a_key_mapped_to_someone_elses_transcript_is_refused(root, config):
    client, _ = terminal(root, ALICE, config=config)
    client.app.state.transcript_map = {SESSION_KEY: SOMEONE_ELSES}
    response = _file(client, attach_session=True, session_key=SESSION_KEY)
    assert response.status_code == 403
    assert spool_lines(root / ALICE) == []


@pytest.mark.usefixtures("own_sessions")
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"session_key": None}, routes.SESSION_REQUIRED),
        ({"session_key": SESSION_KEY.upper()}, routes.INVALID_SESSION),
        ({"session_key": "../../etc/passwd"}, routes.INVALID_SESSION),
        (
            {"session_key": SESSION_KEY, "kind": st.KIND_NOTICE, "subject_key": None},
            routes.NOTICE_ATTACHES_NONE,
        ),
    ],
)
def test_an_attach_that_cannot_be_honoured_is_422(root, config, overrides, reason):
    client, _ = terminal(root, CAROL, config=config)
    response = _file(client, attach_session=True, origin="form", **overrides)
    assert response.status_code == 422
    assert response.json()["detail"]["reason"] == reason
    assert spool_lines(root / CAROL) == []


@pytest.mark.usefixtures("own_sessions")
def test_a_session_key_without_the_switch_attaches_nothing(root, config):
    client, _ = terminal(root, ALICE, config=config)
    filed = _filed(client, attach_session=False, session_key=SESSION_KEY)
    assert filed["session_attached"] is False
    assert _attached(root, ALICE) == [None]


@pytest.mark.usefixtures("own_sessions")
def test_a_problem_files_here_with_the_same_switch(root, config):
    client, _ = terminal(root, ALICE, config=config)
    filed = _filed(
        client,
        kind=st.KIND_PROBLEM,
        origin="form",
        subject_key=None,
        attach_session=True,
        session_key=SESSION_KEY,
    )
    assert filed["kind"] == st.KIND_PROBLEM
    assert filed["session_attached"] is True


# -- whether a key attaches a session (the form's switch) -----------------------


def _attachable(client: TestClient, key: str) -> Any:
    response = client.get(f"{BASE}/attachable", params={"session_key": key})
    assert response.status_code == 200, response.text
    return response.json()["attachable"]


@pytest.mark.usefixtures("own_sessions")
def test_a_key_on_the_callers_transcript_is_attachable(root, config):
    client, _ = terminal(root, ALICE, config=config)
    assert _attachable(client, SESSION_KEY) is True
    client.app.state.transcript_map = {SESSION_KEY: AFTER_CLEAR}
    assert _attachable(client, SESSION_KEY) is True


@pytest.mark.usefixtures("own_sessions")
@pytest.mark.parametrize("key", [SOMEONE_ELSES, SESSION_KEY.upper(), "../../etc/passwd", ""])
def test_a_key_with_nothing_of_the_callers_to_attach_is_not_attachable(root, config, key):
    client, _ = terminal(root, ALICE, config=config)
    assert _attachable(client, key) is False


@pytest.mark.usefixtures("own_sessions")
def test_a_key_mapped_to_someone_elses_transcript_is_not_attachable(root, config):
    client, _ = terminal(root, ALICE, config=config)
    client.app.state.transcript_map = {SESSION_KEY: SOMEONE_ELSES}
    assert _attachable(client, SESSION_KEY) is False


def test_a_key_whose_conversation_has_not_started_is_not_attachable(
    root, config, tmp_path, monkeypatch
):
    """The ownership check itself, unpatched: a fresh key has no transcript."""
    from osprey.interfaces.web_terminal import session_meta

    monkeypatch.setattr(session_meta, "ledger_state_dir", lambda: tmp_path / "state")
    client, _ = terminal(root, ALICE, config=config)
    assert _attachable(client, SESSION_KEY) is False


def test_attachable_is_404_where_requests_are_off(root, config, monkeypatch):
    client, _ = terminal(root, ALICE, config=config)
    monkeypatch.setattr(routes, "requests_offered", lambda app: False)
    response = client.get(f"{BASE}/attachable", params={"session_key": SESSION_KEY})
    assert response.status_code == 404


# -- reading the attached session and duplicates --------------------------------


@pytest.fixture
def attached(root, config, own_sessions) -> dict[str, Any]:
    assert SESSION_KEY in own_sessions
    alice, _ = terminal(root, ALICE, config=config)
    return _filed(alice, attach_session=True, session_key=SESSION_KEY)


def test_the_sender_and_a_receiver_read_the_attached_session(root, config, attached):
    for login in (ALICE, CAROL):
        client, record = terminal(root, login, config=config)
        response = client.get(f"{BASE}/{attached['id']}/session")
        assert response.status_code == 200, response.text
        assert response.json()["turns"][0]["text"] == "set it"
        assert record.calls_to("request_session") == [{"request_id": attached["id"], "wait": None}]


def test_a_login_neither_sender_nor_receiver_gets_404_on_the_session(root, config, attached):
    bob, _ = terminal(root, BOB, config=config)
    assert bob.get(f"{BASE}/{attached['id']}/session").status_code == 404


def test_a_request_with_no_session_attached_is_404_on_the_session(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    assert carol.get(f"{BASE}/{filed['id']}/session").status_code == 404


def test_a_session_read_the_record_cannot_answer_is_503(root, config, attached):
    carol, record = terminal(root, CAROL, config=config)
    record.request_session = lambda request_id, **_: ClientAnswer.failed("down")
    assert carol.get(f"{BASE}/{attached['id']}/session").status_code == 503


def test_a_receiver_reads_the_duplicates_and_a_sender_does_not(root, config, filed):
    carol, record = terminal(root, CAROL, config=config)
    record.tracker = True
    response = carol.get(f"{BASE}/{filed['id']}/duplicates")
    assert response.status_code == 200
    assert response.json() == {"duplicates": DUPLICATES}
    alice, _ = terminal(root, ALICE, config=config)
    assert alice.get(f"{BASE}/{filed['id']}/duplicates").status_code == 404


def test_the_duplicates_are_empty_without_a_tracker(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    assert carol.get(f"{BASE}/{filed['id']}/duplicates").json() == {"duplicates": []}


# -- Machine data is classified at filing (D8) ----------------------------------

CHANNEL = "SR:HCM1:SP"


def _limits_config(tmp_path: Path, limits: dict[str, Any] | None) -> Path:
    path = tmp_path / "limits-config.yml"
    config: dict[str, Any] = {"project_name": "requests-routes", "requests": {"enabled": True}}
    if limits is not None:
        database = tmp_path / "channel_limits.json"
        database.write_text(json.dumps(limits))
        config["control_system"] = {"limits_checking": {"database_path": str(database)}}
    path.write_text(yaml.safe_dump(config))
    return path


LIMITS = {CHANNEL: {"writable": True, "min_value": -12.0, "max_value": 12.0}}


def _machine_data(client: TestClient, value: Any, **facts: Any) -> dict[str, Any]:
    return _filed(
        client,
        kind=st.KIND_MACHINE_DATA,
        title=f"Widen the {CHANNEL} limit",
        origin="form",
        facts={"channel": CHANNEL, "attempted_value": value, **facts},
        subject_key=f"limits:{CHANNEL}",
    )


def test_an_out_of_limits_machine_data_filing_is_start_checkable(root, tmp_path):
    client, _ = terminal(root, ALICE, config=_limits_config(tmp_path, LIMITS))
    filed = _machine_data(client, 14.0)
    assert filed["facts"]["violation_type"] == "MAX_EXCEEDED"
    assert filed["checkable"] == "start"


@pytest.mark.parametrize(
    ("limits", "value", "expected"),
    [
        (LIMITS, -13.0, "MIN_EXCEEDED"),
        ({}, 1.0, "UNLISTED_CHANNEL"),
        ({CHANNEL: {"writable": False}}, 1.0, "READ_ONLY_CHANNEL"),
    ],
)
def test_each_liftable_refusal_is_classified(root, tmp_path, limits, value, expected):
    client, _ = terminal(root, ALICE, config=_limits_config(tmp_path, limits))
    filed = _machine_data(client, value)
    assert filed["facts"]["violation_type"] == expected
    assert filed["checkable"] == "start"


def test_a_value_the_limits_admit_is_not_checkable_whatever_the_browser_says(root, tmp_path):
    client, _ = terminal(root, ALICE, config=_limits_config(tmp_path, LIMITS))
    filed = _machine_data(client, 10.0, violation_type="MAX_EXCEEDED")
    assert "violation_type" not in filed["facts"]
    assert filed["checkable"] is None


def test_without_a_limits_database_machine_data_is_not_checkable(root, tmp_path):
    client, _ = terminal(root, ALICE, config=_limits_config(tmp_path, None))
    filed = _machine_data(client, 14.0, violation_type="MAX_EXCEEDED")
    assert "violation_type" not in filed["facts"]
    assert filed["checkable"] is None


def test_a_step_refusal_is_kept_and_not_checkable(root, tmp_path):
    client, _ = terminal(root, ALICE, config=_limits_config(tmp_path, LIMITS))
    filed = _machine_data(client, 10.0, violation_type="MAX_STEP_EXCEEDED")
    assert filed["facts"]["violation_type"] == "MAX_STEP_EXCEEDED"
    assert filed["checkable"] is None


def test_machine_data_with_no_asked_value_is_not_classified(root, tmp_path):
    client, _ = terminal(root, ALICE, config=_limits_config(tmp_path, LIMITS))
    filed = _filed(
        client,
        kind=st.KIND_MACHINE_DATA,
        origin="form",
        facts={"channel": CHANNEL},
        subject_key=None,
    )
    assert filed["facts"] == {"channel": CHANNEL}
    assert filed["checkable"] is None


# -- answering -----------------------------------------------------------------


@pytest.fixture
def filed(root, config) -> dict[str, Any]:
    """A request nothing checks: a receiver closes it with a note."""
    alice, _ = terminal(root, ALICE, config=config)
    return _filed(alice)


@pytest.fixture
def checked(root, config) -> dict[str, Any]:
    """A request a start checks (write access on the login): a receiver declines it."""
    alice, _ = terminal(root, ALICE, config=config)
    request = _filed(
        alice,
        facts={},
        subject_key=st.SUBJECT_WRITE_ACCESS,
        client_token="tok-checked",
    )
    assert request["checkable"] == "start"
    return request


@pytest.mark.parametrize("origin", ["form", "chip"])
def test_write_access_filed_from_the_form_is_start_checkable(root, config, origin):
    """The form files the request a refused write offers: one subject, no facts."""
    alice, _ = terminal(root, ALICE, config=config)
    request = _filed(
        alice,
        origin=origin,
        title=f"Write access for login {ALICE}",
        text="Orbit response measurement on the Monday shift",
        facts={"tool": "mcp__controls__channel_write", "reason": st.ACCESS_TIER_NEVER},
        subject_key=st.SUBJECT_WRITE_ACCESS,
    )
    assert request["checkable"] == "start"
    assert request["origin"] == origin
    assert request["facts"] == {}
    shown = f"{request['title']} {request['facts']}"
    assert "mcp__" not in shown
    assert st.ACCESS_TIER_NEVER not in shown


def _tiers_config(tmp_path: Path, tiers: dict[str, str]) -> Path:
    path = tmp_path / "tiers-config.yml"
    config = {
        "project_name": "requests-routes",
        "requests": {"enabled": True},
        "control_system": {"login_tiers": tiers},
    }
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize("tier", ["asked", "allowed"])
def test_write_access_is_refused_for_a_login_that_already_writes(root, tmp_path, tier):
    """A start would close it at once: 409 with its line, nothing in the spool."""
    alice, _ = terminal(root, ALICE, config=_tiers_config(tmp_path, {ALICE: tier}))
    response = _file(alice, facts={}, subject_key=st.SUBJECT_WRITE_ACCESS)
    assert response.status_code == 409, response.text
    assert response.json()["detail"] == {
        "reason": "already_writes",
        "detail": "This login already writes.",
    }
    assert spool_lines(root / ALICE) == []


def _render_config(tmp_path: Path, writes: str) -> Path:
    path = tmp_path / "terminal-render.yml"
    path.write_text(yaml.safe_dump(terminal_render(writes)))
    return path


@pytest.mark.parametrize("tier", ["asked", "allowed"])
def test_write_access_is_refused_on_a_terminal_whose_own_tier_writes(root, tmp_path, tier):
    """A terminal's render carries no roster map: its own tier is its login's."""
    alice, _ = terminal(root, ALICE, config=_render_config(tmp_path, tier))
    response = _file(alice, facts={}, subject_key=st.SUBJECT_WRITE_ACCESS)
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["reason"] == "already_writes"
    assert spool_lines(root / ALICE) == []


def test_write_access_files_on_a_terminal_that_writes_nothing(root, tmp_path):
    alice, _ = terminal(root, ALICE, config=_render_config(tmp_path, "never"))
    request = _filed(alice, title="anything", facts={}, subject_key=st.SUBJECT_WRITE_ACCESS)
    assert request["checkable"] == "start"
    assert request["title"] == f"Write access for login {ALICE}"


def test_write_access_files_for_a_login_whose_tier_a_sign_in_decides(root, tmp_path):
    alice, _ = terminal(root, ALICE, config=_tiers_config(tmp_path, {CAROL: "allowed"}))
    request = _filed(alice, facts={}, subject_key=st.SUBJECT_WRITE_ACCESS)
    assert request["checkable"] == "start"


def test_a_reply_lands_on_the_thread(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/reply", json={"text": "Which run?"})
    assert response.status_code == 200, response.text
    assert [(m["author"], m["text"]) for m in response.json()["thread"]] == [(CAROL, "Which run?")]
    alice, _ = terminal(root, ALICE, config=config)
    again = alice.post(f"{BASE}/{filed['id']}/reply", json={"text": "Run 12"})
    assert [m["author"] for m in again.json()["thread"]] == [CAROL, ALICE]


def test_a_receiver_closes_a_thread_nothing_checks_with_a_note(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(
        f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "Granted by hand"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["state"], body["cause"], body["closed_by"]) == (st.STATE_CLOSED, "closed", CAROL)
    assert body["close_text"] == "Granted by hand"


def test_a_receiver_declines_a_checked_thread_with_a_reason(root, config, checked):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(
        f"{BASE}/{checked['id']}/close", json={"cause": "declined", "text": "not in a run"}
    )
    assert response.status_code == 200, response.text
    assert (response.json()["cause"], response.json()["close_text"]) == ("declined", "not in a run")


@pytest.mark.parametrize(
    ("which", "body", "reason"),
    [
        ("filed", {"cause": "declined", "text": "no"}, "not_checkable"),
        ("checked", {"cause": "closed", "text": "done"}, "checkable"),
        ("filed", {"cause": "closed", "text": "  "}, "note_required"),
        ("checked", {"cause": "declined"}, "reason_required"),
    ],
)
def test_the_route_refuses_what_filing_refuses(root, config, request, which, body, reason):
    target = request.getfixturevalue(which)
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{target['id']}/close", json=body)
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == reason
    assert spool_lines(root / CAROL) == []


@pytest.mark.parametrize("cause", ["accepted", "live", "withdrawn", "lifted"])
def test_a_close_names_a_persons_cause_only(root, config, filed, cause):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/close", json={"cause": cause, "text": "x"})
    assert response.status_code == 422
    assert spool_lines(root / CAROL) == []


@pytest.mark.parametrize("path", ["decision", "live"])
def test_accept_and_live_are_gone(root, config, filed, path):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/{path}", json={"outcome": "accepted"})
    assert response.status_code in (404, 405)
    assert spool_lines(root / CAROL) == []


def test_receiver_standing_is_the_records_not_the_terminals(root, config, filed):
    alice, _ = terminal(root, ALICE, config=config)
    response = alice.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "x"})
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "not_receiver"
    assert len(spool_lines(root / ALICE)) == 1


def test_a_close_on_a_closed_thread_is_already_answered(root, config, filed):
    dave, _ = terminal(root, DAVE, config=config)
    assert (
        dave.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "done"})
    ).status_code == 200
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "me"})
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["reason"] == "already_answered"
    assert detail["request"]["closed_by"] == DAVE
    assert not spool_lines(root / CAROL)


def test_a_retried_close_the_caller_won_answers_the_standing_request(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    body = {"cause": "closed", "text": "done"}
    assert carol.post(f"{BASE}/{filed['id']}/close", json=body).status_code == 200
    retry = carol.post(f"{BASE}/{filed['id']}/close", json=body)
    assert retry.status_code == 200, retry.text
    assert retry.json()["closed_by"] == CAROL
    assert len(spool_lines(root / CAROL)) == 1


def test_a_concurrent_second_close_is_already_answered(root, config, filed, monkeypatch):
    real_close = filing.close
    request = submit.request_from_json(filed)

    def racing(folded, cause, text, **kwargs):
        # Dave's close lands first, between carol's read and her write.
        early = datetime.now(UTC) - timedelta(seconds=5)
        real_close(
            request,
            "closed",
            "dave was first",
            caller_is_receiver=True,
            caller=DAVE,
            target=filing.Target(spool_dir=root / DAVE, ts=early),
        )
        real_close(folded, cause, text, **kwargs)

    monkeypatch.setattr(routes.filing, "close", racing)
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "me"})
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["reason"] == "already_answered"
    assert detail["request"]["state"] == st.STATE_CLOSED
    assert detail["request"]["closed_by"] == DAVE


def test_a_reply_to_a_closed_thread_is_refused(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    carol.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "done"})
    alice, _ = terminal(root, ALICE, config=config)
    response = alice.post(f"{BASE}/{filed['id']}/reply", json={"text": "but"})
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "closed"


def test_every_write_starts_from_a_drained_list(root, config, filed):
    carol, record = terminal(root, CAROL, config=config)
    record.tracker = True
    carol.post(f"{BASE}/{filed['id']}/reply", json={"text": "Which run?"})
    carol.post(f"{BASE}/{filed['id']}/issue", json={"title": "RF trips"})
    carol.post(f"{BASE}/{filed['id']}/seen", json={"upto": filed["id"]})
    carol.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "done"})
    lists = record.calls_to("requests_list")
    assert len(lists) == 4
    assert all(isinstance(call["wait"], c.Drain) for call in lists)


def test_the_sender_withdraws_an_open_request(root, config, filed):
    alice, _ = terminal(root, ALICE, config=config)
    response = alice.post(f"{BASE}/{filed['id']}/withdraw")
    assert response.status_code == 200, response.text
    assert (response.json()["state"], response.json()["cause"]) == (st.STATE_CLOSED, "withdrawn")


def test_a_receiver_cannot_withdraw_someone_elses_request(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/withdraw")
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "not_sender"


def test_withdrawing_a_thread_a_receiver_closed_is_already_answered(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    carol.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "done"})
    alice, _ = terminal(root, ALICE, config=config)
    response = alice.post(f"{BASE}/{filed['id']}/withdraw")
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "already_answered"
    assert len(spool_lines(root / ALICE)) == 1


def test_answering_a_request_the_caller_cannot_read_is_404(root, config, filed):
    bob, _ = terminal(root, BOB, config=config)
    assert bob.post(f"{BASE}/{filed['id']}/reply", json={"text": "me too"}).status_code == 404
    assert spool_lines(root / BOB) == []


def test_seen_writes_a_seen_event_to_the_callers_spool(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/seen", json={"upto": "e1"})
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    [line] = spool_lines(root / CAROL)
    assert line["body"]["event"] == c.REQUEST_SEEN
    assert line["body"]["request_id"] == filed["id"]
    assert line["body"][filing.SEEN_UPTO_FIELD] == "e1"


# -- the tracker issue (D15) ---------------------------------------------------


def _issue(client: TestClient, request_id: str, **overrides: Any):
    body: dict[str, Any] = {"title": "RF trips at 3 MV", "body": "Seen twice", "labels": ["rf"]}
    body.update(overrides)
    return client.post(f"{BASE}/{request_id}/issue", json=body)


def test_a_receiver_confirms_an_issue_the_record_service_posts(root, config, filed):
    carol, record = terminal(root, CAROL, config=config)
    record.tracker = True
    response = _issue(carol, filed["id"], labels=["rf", " ", "beam"])
    assert response.status_code == 200, response.text
    issue = response.json()["issue"]
    assert (issue["title"], issue["body"], issue["labels"], issue["by"]) == (
        "RF trips at 3 MV",
        "Seen twice",
        ["rf", "beam"],
        CAROL,
    )
    assert response.json()["state"] == st.STATE_OPEN
    [line] = spool_lines(root / CAROL)
    assert line["body"]["event"] == c.REQUEST_ISSUE


def test_with_no_tracker_an_issue_is_409(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    response = _issue(carol, filed["id"])
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == routes.NO_TRACKER
    assert spool_lines(root / CAROL) == []


def test_a_sender_cannot_confirm_an_issue(root, config, filed):
    alice, record = terminal(root, ALICE, config=config)
    record.tracker = True
    response = _issue(alice, filed["id"])
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "not_receiver"


def test_an_issue_on_a_closed_thread_is_refused(root, config, filed):
    carol, record = terminal(root, CAROL, config=config)
    record.tracker = True
    carol.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "done"})
    response = _issue(carol, filed["id"])
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "closed"


def test_a_blank_issue_title_is_422(root, config, filed):
    carol, record = terminal(root, CAROL, config=config)
    record.tracker = True
    assert _issue(carol, filed["id"], title="   ").status_code == 422
    assert spool_lines(root / CAROL) == []


def test_a_second_issue_on_a_live_one_is_already_answered(root, config, filed):
    dave, dave_record = terminal(root, DAVE, config=config)
    dave_record.tracker = True
    assert _issue(dave, filed["id"]).status_code == 200
    carol, record = terminal(root, CAROL, config=config)
    record.tracker = True
    response = _issue(carol, filed["id"])
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["reason"] == "already_answered"
    assert detail["request"]["issue"]["by"] == DAVE
    assert spool_lines(root / CAROL) == []


def test_a_retried_issue_the_caller_confirmed_answers_the_standing_request(root, config, filed):
    carol, record = terminal(root, CAROL, config=config)
    record.tracker = True
    assert _issue(carol, filed["id"]).status_code == 200
    retry = _issue(carol, filed["id"])
    assert retry.status_code == 200, retry.text
    assert retry.json()["issue"]["by"] == CAROL
    assert len(spool_lines(root / CAROL)) == 1


def test_a_concurrent_second_issue_is_already_answered(root, config, filed, monkeypatch):
    real_confirm = filing.confirm_issue
    request = submit.request_from_json(filed)

    def racing(folded, title, body, labels=(), **kwargs):
        early = datetime.now(UTC) - timedelta(seconds=5)
        real_confirm(
            request,
            "Dave's draft",
            "",
            caller_is_receiver=True,
            target=filing.Target(spool_dir=root / DAVE, ts=early),
        )
        real_confirm(folded, title, body, labels, **kwargs)

    monkeypatch.setattr(routes.filing, "confirm_issue", racing)
    carol, record = terminal(root, CAROL, config=config)
    record.tracker = True
    response = _issue(carol, filed["id"])
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["reason"] == "already_answered"
    assert detail["request"]["issue"]["by"] == DAVE


def test_after_a_permanent_failure_a_new_issue_is_accepted(root, config, filed, appended):
    dave = _with_change(root, DAVE, config, appended)
    dave.app.state.record_client.tracker = True
    assert _issue(dave, filed["id"], title="first").status_code == 200
    key = dave.get(f"{BASE}/{filed['id']}").json()["issue"]["key"]
    appended.append(
        c.Entry(
            key=c.record_service_key("posted-1"),
            kind=c.KIND_REQUEST,
            ts=datetime.now(UTC),
            identity=c.RECORD_SERVICE_IDENTITY,
            body={
                c.REQUEST_EVENT_FIELD: c.REQUEST_POSTED,
                c.REQUEST_ID_FIELD: filed["id"],
                c.REQUEST_ISSUE_FIELD: key,
                "error": "422 Validation Failed",
                "permanent": True,
            },
        )
    )
    carol = _with_change(root, CAROL, config, appended)
    carol.app.state.record_client.tracker = True
    assert carol.get(f"{BASE}/{filed['id']}").json()["posted"]["permanent"] is True
    response = _issue(carol, filed["id"], title="second")
    assert response.status_code == 200, response.text
    assert (response.json()["issue"]["by"], response.json()["issue"]["title"]) == (CAROL, "second")


# -- several logins in one process ---------------------------------------------


def test_two_terminal_apps_in_one_process_keep_their_own_logins(root, config):
    alice, alice_record = terminal(root, ALICE, config=config)
    carol, carol_record = terminal(root, CAROL, config=config)
    filed = _filed(alice)
    carol.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "done"})

    assert alice.get(f"{BASE}/{filed['id']}").json()["state"] == st.STATE_CLOSED
    assert alice_record.calls_to("requests_list")
    assert carol_record.calls_to("requests_list")
    assert [line["body"]["event"] for line in spool_lines(root / ALICE)] == [c.REQUEST_FILED]
    assert [line["body"]["event"] for line in spool_lines(root / CAROL)] == [c.REQUEST_CLOSED]


# -- a prepared change ---------------------------------------------------------


class ChangeRecord(RoutesRecord):
    """A :class:`RoutesRecord` that also folds entries the record service appended."""

    def __init__(self, root: Path, login: str, appended: list[c.Entry]) -> None:
        super().__init__(root, login, {**STANDINGS, DAVE: st.STANDING_RECEIVER})
        self.appended = appended

    def entries(self):
        yield from super().entries()
        yield from self.appended


@pytest.fixture
def appended() -> list[c.Entry]:
    return []


def _with_change(root: Path, login: str, config: Path, appended: list[c.Entry]) -> TestClient:
    client, _ = terminal(root, login, config=config, record=ChangeRecord(root, login, appended))
    return client


def _append(appended: list[c.Entry], request_id: str, identity: str, body: dict) -> None:
    appended.append(
        c.Entry(
            key=c.record_service_key(f"e{len(appended)}"),
            kind=c.KIND_REQUEST,
            ts=datetime.now(UTC) - timedelta(seconds=30),
            identity=identity,
            body={c.REQUEST_EVENT_FIELD: c.REQUEST_CHANGE, c.REQUEST_ID_FIELD: request_id, **body},
        )
    )


PREPARED = {
    "prepared": "https://github.com/acme/machine/pull/1",
    "field": "max_value",
    "old": 12.0,
    "new": 14.0,
}


@pytest.fixture
def prepared(root, config, appended) -> dict[str, Any]:
    alice = _with_change(root, ALICE, config, appended)
    request = _filed(alice, kind=st.KIND_MACHINE_DATA, subject_key="SR:HCM1:SP", origin="limits")
    _append(appended, request["id"], c.RECORD_SERVICE_IDENTITY, PREPARED)
    return request


def test_the_list_and_the_detail_carry_the_change(root, config, appended, prepared):
    expected = {**PREPARED, "skipped": None, "held_by": None, "closed": None, "error": None}
    for login in (ALICE, CAROL):
        client = _with_change(root, login, config, appended)
        [listed] = client.get(BASE).json()["requests"]
        assert listed["change"] == expected
        assert client.get(f"{BASE}/{prepared['id']}").json()["change"] == expected


def test_a_request_without_a_change_event_carries_none(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    assert carol.get(f"{BASE}/{filed['id']}").json()["change"] is None


def test_a_change_event_from_a_login_is_not_shown(root, config, appended):
    alice = _with_change(root, ALICE, config, appended)
    request = _filed(alice, kind=st.KIND_MACHINE_DATA, subject_key="SR:HCM1:SP", origin="limits")
    _append(appended, request["id"], CAROL, PREPARED)
    carol = _with_change(root, CAROL, config, appended)
    assert carol.get(f"{BASE}/{request['id']}").json()["change"] is None


def test_a_prepared_change_gates_no_close(root, config, appended, prepared):
    carol = _with_change(root, CAROL, config, appended)
    response = carol.post(
        f"{BASE}/{prepared['id']}/close",
        json={"cause": "closed", "text": "The old limit protects the supply"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["state"] == st.STATE_CLOSED


def test_ownership_is_the_session_routes_check(monkeypatch):
    from osprey.interfaces.web_terminal.routes import session as session_routes

    asked: list[str] = []
    monkeypatch.setattr(session_routes, "_is_mine", lambda app, tid: asked.append(tid) or False)
    assert routes._session_is_mine(object(), AFTER_CLEAR) is False
    assert asked == [AFTER_CLEAR]
