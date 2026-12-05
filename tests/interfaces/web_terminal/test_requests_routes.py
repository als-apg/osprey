"""The request routes under ``/api/terminal/requests``.

Each app instance carries its own record client and spool (``app.state``), so
the tests run several logins' apps in one process against one folding fake
record (:class:`tests.requests.test_submit.FoldRecord`): what one login writes
to its spool, another login's app reads back folded.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.agent_record import contract as c
from osprey.agent_record.client import ClientAnswer, RecordClient
from osprey.interfaces.web_terminal import app as app_module
from osprey.interfaces.web_terminal.config_view import TerminalConfigView
from osprey.interfaces.web_terminal.routes import requests as routes
from osprey.interfaces.web_terminal.routes import router as composite_router
from osprey.requests import filing, submit
from osprey.requests import state as st
from tests.requests.test_submit import ALICE, BOB, CARD, CAROL, STANDINGS, FoldRecord, spool_lines

BASE = "/api/terminal/requests"
DAVE = "dave"  # a second receiver

TURN_KEY = "cc:alice:3f2504e0-4f89-41d3-9a0c-0305e82c3301:u1:0"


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
    record = record if record is not None else FoldRecord(root, login, standings)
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
    ("POST", BASE + "/sp:alice:e1/decision", {"outcome": "accepted"}),
    ("POST", BASE + "/sp:alice:e1/live", None),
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
    assert filed["state"] == st.STATE_WAITING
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
        ("decision", {"outcome": "accepted"}),
        ("decision", {"outcome": "declined", "reason": "no"}),
        ("live", None),
    ],
)
def test_a_notice_is_not_answered_409(root, config, path, body):
    carol, _ = terminal(root, CAROL, config=config)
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


# -- answering -----------------------------------------------------------------


@pytest.fixture
def filed(root, config) -> dict[str, Any]:
    alice, _ = terminal(root, ALICE, config=config)
    return _filed(alice)


def test_a_reply_lands_on_the_thread(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/reply", json={"text": "Which run?"})
    assert response.status_code == 200, response.text
    assert [(m["author"], m["text"]) for m in response.json()["thread"]] == [(CAROL, "Which run?")]
    alice, _ = terminal(root, ALICE, config=config)
    again = alice.post(f"{BASE}/{filed['id']}/reply", json={"text": "Run 12"})
    assert [m["author"] for m in again.json()["thread"]] == [CAROL, ALICE]


def test_a_receiver_accepts_then_marks_live(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    accepted = carol.post(f"{BASE}/{filed['id']}/decision", json={"outcome": "accepted"})
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["state"] == st.STATE_ACCEPTED
    assert accepted.json()["decided_by"] == CAROL
    live = carol.post(f"{BASE}/{filed['id']}/live")
    assert live.status_code == 200
    assert live.json()["state"] == st.STATE_LIVE


def test_receiver_standing_is_the_records_not_the_terminals(root, config, filed):
    alice, _ = terminal(root, ALICE, config=config)
    response = alice.post(f"{BASE}/{filed['id']}/decision", json={"outcome": "accepted"})
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "not_receiver"
    assert len(spool_lines(root / ALICE)) == 1


def test_a_decline_needs_a_reason(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(
        f"{BASE}/{filed['id']}/decision", json={"outcome": "declined", "reason": "  "}
    )
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "reason_required"
    ok = carol.post(
        f"{BASE}/{filed['id']}/decision", json={"outcome": "declined", "reason": "not in a run"}
    )
    assert ok.json()["state"] == st.STATE_DECLINED
    assert ok.json()["reason"] == "not in a run"


def test_live_before_acceptance_is_409(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/live")
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "not_accepted"


def test_a_decision_on_an_answered_request_is_already_answered(root, config, filed):
    dave, _ = terminal(root, DAVE, config=config)
    dave.post(f"{BASE}/{filed['id']}/decision", json={"outcome": "accepted"})
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(
        f"{BASE}/{filed['id']}/decision", json={"outcome": "declined", "reason": "no"}
    )
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["reason"] == "already_answered"
    assert detail["request"]["decided_by"] == DAVE
    assert not spool_lines(root / CAROL)


def test_a_retried_decision_the_caller_won_answers_the_standing_request(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    first = carol.post(f"{BASE}/{filed['id']}/decision", json={"outcome": "accepted"})
    assert first.status_code == 200
    retry = carol.post(f"{BASE}/{filed['id']}/decision", json={"outcome": "accepted"})
    assert retry.status_code == 200, retry.text
    assert retry.json()["decided_by"] == CAROL
    assert retry.json()["state"] == st.STATE_ACCEPTED
    assert len(spool_lines(root / CAROL)) == 1


def test_every_write_starts_from_a_drained_list(root, config, filed):
    carol, record = terminal(root, CAROL, config=config)
    carol.post(f"{BASE}/{filed['id']}/reply", json={"text": "Which run?"})
    carol.post(f"{BASE}/{filed['id']}/decision", json={"outcome": "accepted"})
    carol.post(f"{BASE}/{filed['id']}/live")
    carol.post(f"{BASE}/{filed['id']}/seen", json={"upto": filed["id"]})
    lists = record.calls_to("requests_list")
    assert len(lists) == 4
    assert all(isinstance(call["wait"], c.Drain) for call in lists)


def test_a_decision_that_lost_the_race_is_already_answered(root, config, filed, monkeypatch):
    real_decide = filing.decide
    request = submit.request_from_json(filed)

    def racing(folded, outcome, reason, **kwargs):
        # Dave's acceptance lands first, between carol's read and her write.
        early = datetime.now(UTC) - timedelta(seconds=5)
        real_decide(
            request,
            "accepted",
            None,
            caller_is_receiver=True,
            target=filing.Target(spool_dir=root / DAVE, ts=early),
        )
        real_decide(folded, outcome, reason, **kwargs)

    monkeypatch.setattr(routes.filing, "decide", racing)
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(
        f"{BASE}/{filed['id']}/decision", json={"outcome": "declined", "reason": "no"}
    )
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["reason"] == "already_answered"
    assert detail["request"]["state"] == st.STATE_ACCEPTED
    assert detail["request"]["decided_by"] == DAVE


def test_the_sender_withdraws_a_waiting_request(root, config, filed):
    alice, _ = terminal(root, ALICE, config=config)
    response = alice.post(f"{BASE}/{filed['id']}/withdraw")
    assert response.status_code == 200
    assert response.json()["state"] == st.STATE_WITHDRAWN


def test_a_receiver_cannot_withdraw_someone_elses_request(root, config, filed):
    carol, _ = terminal(root, CAROL, config=config)
    response = carol.post(f"{BASE}/{filed['id']}/withdraw")
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "not_sender"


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


# -- several logins in one process ---------------------------------------------


def test_two_terminal_apps_in_one_process_keep_their_own_logins(root, config):
    alice, alice_record = terminal(root, ALICE, config=config)
    carol, carol_record = terminal(root, CAROL, config=config)
    filed = _filed(alice)
    carol.post(f"{BASE}/{filed['id']}/decision", json={"outcome": "accepted"})

    assert alice.get(f"{BASE}/{filed['id']}").json()["state"] == st.STATE_ACCEPTED
    assert alice_record.calls_to("requests_list")
    assert carol_record.calls_to("requests_list")
    assert [line["body"]["event"] for line in spool_lines(root / ALICE)] == [c.REQUEST_FILED]
    assert [line["body"]["event"] for line in spool_lines(root / CAROL)] == [c.REQUEST_ACCEPTED]


# -- a prepared change (D35) ---------------------------------------------------


class ChangeRecord(FoldRecord):
    """A :class:`FoldRecord` that also folds entries the record service appended."""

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
    accepted = carol.post(f"{BASE}/{request['id']}/decision", json={"outcome": "accepted"})
    assert accepted.status_code == 200


def test_accepting_a_request_with_a_prepared_change_is_refused(root, config, appended, prepared):
    carol = _with_change(root, CAROL, config, appended)
    response = carol.post(f"{BASE}/{prepared['id']}/decision", json={"outcome": "accepted"})
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["reason"] == "change_prepared"
    assert detail["detail"] == "this request is answered by merging its prepared change"
    assert detail["change"]["prepared"] == PREPARED["prepared"]
    assert spool_lines(root / CAROL) == []
    assert carol.get(f"{BASE}/{prepared['id']}").json()["state"] == st.STATE_WAITING


def test_declining_a_request_with_a_prepared_change_is_allowed(root, config, appended, prepared):
    carol = _with_change(root, CAROL, config, appended)
    response = carol.post(
        f"{BASE}/{prepared['id']}/decision",
        json={"outcome": "declined", "reason": "The old limit protects the supply"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["state"] == st.STATE_DECLINED


def test_marking_live_a_request_with_a_prepared_change_is_refused(root, config, appended, prepared):
    """The host accepted it; a terminal still cannot mark it live."""
    appended.append(
        c.Entry(
            key=c.spool_key("host", "accept-1"),
            kind=c.KIND_REQUEST,
            ts=datetime.now(UTC) - timedelta(seconds=20),
            identity="host",
            body={
                c.REQUEST_EVENT_FIELD: c.REQUEST_ACCEPTED,
                c.REQUEST_ID_FIELD: prepared["id"],
                c.REQUEST_VIA_FIELD: "host",
                c.STANDING_FIELD: st.STANDING_HOST,
            },
        )
    )
    carol = _with_change(root, CAROL, config, appended)
    assert carol.get(f"{BASE}/{prepared['id']}").json()["state"] == st.STATE_ACCEPTED
    response = carol.post(f"{BASE}/{prepared['id']}/live")
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "change_prepared"
    assert spool_lines(root / CAROL) == []


def test_a_skipped_change_leaves_accept_open(root, config, appended):
    alice = _with_change(root, ALICE, config, appended)
    request = _filed(alice, kind=st.KIND_MACHINE_DATA, subject_key="SR:HCM1:SP", origin="limits")
    _append(appended, request["id"], c.RECORD_SERVICE_IDENTITY, {"skipped": "not listed"})
    carol = _with_change(root, CAROL, config, appended)
    accepted = carol.post(f"{BASE}/{request['id']}/decision", json={"outcome": "accepted"})
    assert accepted.status_code == 200
    assert carol.post(f"{BASE}/{request['id']}/live").status_code == 200


def test_a_sender_accepting_a_prepared_request_is_still_not_a_receiver(
    root, config, appended, prepared
):
    alice = _with_change(root, ALICE, config, appended)
    response = alice.post(f"{BASE}/{prepared['id']}/decision", json={"outcome": "accepted"})
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "not_receiver"
