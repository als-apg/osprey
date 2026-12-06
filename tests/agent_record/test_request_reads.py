"""The record service's request reads over HTTP, on every backend (D5, D6, D16, D17).

``GET /v1/read/<name>`` for each of :data:`~osprey.agent_record.service.REQUEST_READS`
answers for the caller's grant as it is now: ``caller_is_person`` and
``caller_is_receiver`` from the grant (an ``All`` caller reads as a receiver),
``receiver_posture`` from whether any grant receives requests, and
``tracker_configured``. Pinned: a person reads her own requests and Notices; a
receiver and the operator read everything; a login whose flag the build took
away reads only its own; a prepared change is read with its request, by
exactly the readers of that request; a Problem is a plain request with no
feedback context; a login that reads by source is refused.

``request_session`` (D17): the sender and a receiver read the attached session
up to ``filed_at`` and no later entry, only the entries attributed to the
sender, bounded to a fixed turn count; a login that is neither gets nothing
(the terminal answers 404); a request with no session attached answers
nothing. ``request_duplicates`` (D16): a receiver reads at most five tracker
items matching the request, from the injected tracker; no tracker answers an
empty list; anyone else gets nothing. The client calls every request read.
"""

from __future__ import annotations

import base64
import copy
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from osprey.agent_record import contract as c
from osprey.agent_record import credentials as creds
from osprey.agent_record import identities as ids
from osprey.agent_record import reader as rd
from osprey.agent_record import service
from osprey.agent_record.backends.embedded import EmbeddedBackend
from osprey.agent_record.client import REQUEST_READ_NAMES, RecordClient
from osprey.requests.state import STANDING_PERSON, STANDING_RECEIVER
from osprey.requests.tracker import TrackerError
from tests.agent_record.contract_suite.conftest import (  # noqa: F401 -- fixture re-used
    _DOCKER_BACKENDS,
    OPENERS,
    clickhouse_store,
)
from tests.agent_record.test_identities import _config

SECRET = "s3cr3t-token-value-0123456789"
NOW = datetime.now(UTC).replace(microsecond=0)

ALICE, BOB, CAROL = "alice", "bob", "carol"
A1 = c.spool_key(ALICE, "r1")
P1 = c.spool_key(ALICE, "p1")
B1 = c.spool_key(BOB, "r2")
N1 = c.spool_key(CAROL, "n1")
S_ALICE = "11111111-2222-3333-4444-555555555555"
TRACKER_URL = "https://github.com/acme/requests"
TOKEN_ENV = "REQUESTS_TRACKER_TOKEN"
PULL = "https://github.com/acme/machine/pull/1"


# -- backends and the service ------------------------------------------------------


@pytest.fixture(
    params=[
        pytest.param(name, marks=pytest.mark.xdist_group("docker"))
        if name in _DOCKER_BACKENDS
        else name
        for name in sorted(OPENERS)
    ],
    ids=sorted(OPENERS),
)
def backend(request, tmp_path: Path) -> Iterator[object]:
    with OPENERS[request.param](request, tmp_path) as opened:
        opened.backend.append(_seed())
        opened.settle()
        yield opened.backend


def _deployment(tmp_path: Path, *, carol_receives: bool = True, tracker: bool = True) -> dict:
    """Terminals alice, bob and carol (receiver unless *carol_receives* is false)."""
    config = copy.deepcopy(_config(workers=1))
    config["modules"]["web_terminals"]["users"] = [ALICE, BOB, CAROL]
    config["deployment"]["request_standing"] = {
        ALICE: {"person": True, "request_receiver": False},
        BOB: {"person": True, "request_receiver": False},
        CAROL: {"person": True, "request_receiver": carol_receives},
    }
    if tracker:
        config["requests"] = {"tracker": {"url": TRACKER_URL, "token_env": TOKEN_ENV}}
    config["project_root"] = str(tmp_path)
    return config


def _token(login: str) -> str:
    return f"token-of-{login}-0123456789"


def _b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


def _env(tmp_path: Path, config: dict) -> dict[str, str]:
    lines = "".join(
        creds.verifier_line(login, _token(login)) + "\n" for login in ids.credential_table(config)
    )
    return {
        creds.VERIFIER_ENV: _b64(lines),
        creds.SECRETS_ENV: _b64(json.dumps([SECRET])),
        service.SPOOL_ROOT_ENV: str(tmp_path / "spool"),
        service.RECORD_DIR_ENV: str(tmp_path / "record"),
        service.TRANSCRIPTS_DIR_ENV: str(tmp_path / "transcripts"),
        TOKEN_ENV: "tracker-token-0123456789",
    }


def _auth(login: str) -> dict[str, str]:
    return {"Authorization": "Basic " + _b64(f"{login}:{_token(login)}")}


class FakeTracker:
    """The tracker the service builds: records each search, answers *items*."""

    def __init__(self, items: list[dict[str, str]] | None = None, *, fails: bool = False):
        self.items = items if items is not None else []
        self.fails = fails
        self.searches: list[tuple[str, int]] = []
        self.built: list[tuple[object, str]] = []
        self.closed = 0

    def __call__(self, tracker, token: str) -> FakeTracker:
        self.built.append((tracker, token))
        return self

    def search(self, text: str, limit: int = 5) -> list[dict[str, str]]:
        self.searches.append((text, limit))
        if self.fails:
            raise TrackerError("the tracker did not answer")
        return self.items[:limit]

    def open_item(self, *_args, **_kwargs) -> str:  # the issue pass
        raise AssertionError("nothing is posted by a read")

    def close(self) -> None:
        self.closed += 1


@asynccontextmanager
async def _serving(
    tmp_path: Path, backend, *, tracker_factory: FakeTracker | None = None, **deployment
) -> AsyncIterator[httpx.AsyncClient]:
    config = _deployment(tmp_path, **deployment)
    extra = {} if tracker_factory is None else {"tracker_factory": tracker_factory}
    app = service.create_app(config=config, backend=backend, env=_env(tmp_path, config), **extra)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://record") as client:
            yield client


# -- entries -------------------------------------------------------------------------


def _at(minutes: float) -> datetime:
    return NOW - timedelta(minutes=60 - minutes)


def _entry(identity: str, key: str, kind: str, minutes: float, body: dict, **fields) -> c.Entry:
    when = _at(minutes)
    return c.Entry(
        key=key, kind=kind, ts=when, identity=identity, body=body, inserted_at=when, **fields
    )


def _filed(identity: str, name: str, minutes: float, kind: str, standing: str, **extra):
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": kind,
        "title": f"{kind} by {identity}",
        "text": "please",
        "origin": "form",
        "facts": {},
        c.STANDING_FIELD: standing,
        **extra,
    }
    return _entry(identity, c.spool_key(identity, name), c.KIND_REQUEST, minutes, body)


def _turn(identity: str, n: int, kind: str, minutes: float, body: dict, **fields) -> c.Entry:
    """A transcript entry of S_ALICE, keyed as the parser keys line ``u<n>`` block 0."""
    key = f"cc:{identity}:{S_ALICE}:u{n}:0"
    return _entry(identity, key, kind, minutes, body, session_id=S_ALICE, **fields)


#: When alice filed A1 (and P1): the session read stops here.
FILED = 10


def _session() -> list[c.Entry]:
    return [
        _turn(ALICE, 1, c.KIND_PROMPT, 1, {"text": "raise the RF limit please"}),
        _turn(ALICE, 2, c.KIND_TOOL_CALL, 2, {"name": "channel_write", "input": {}}),
        _turn(ALICE, 3, c.KIND_ANSWER, 3, {"text": "the write was refused"}),
        _turn(ALICE, 4, c.KIND_PROMPT, 4, {"text": "<system-reminder>not hers</system-reminder>"}),
        _turn(ALICE, 5, c.KIND_THINKING, 5, {"text": "thinking about it"}),
        _turn(
            ALICE, 6, c.KIND_ANSWER, 6, {"text": "subagent words"}, agent_id="sub-1"
        ),  # a subagent's own stream
        _turn(BOB, 7, c.KIND_PROMPT, 7, {"text": "bob typed this"}),  # not the sender's
        _turn(ALICE, 8, c.KIND_ANSWER, FILED, {"text": "file a request"}),  # at filed_at
        _turn(ALICE, 9, c.KIND_PROMPT, 30, {"text": "after the filing"}),  # later
    ]


def _seed() -> list[c.Entry]:
    prepared = _entry(
        c.RECORD_SERVICE_IDENTITY,
        c.record_service_key("change-1"),
        c.KIND_REQUEST,
        6,
        {
            c.REQUEST_EVENT_FIELD: c.REQUEST_CHANGE,
            c.REQUEST_ID_FIELD: B1,
            "prepared": PULL,
            "field": "max_value",
            "old": 12.0,
            "new": 14.0,
        },
    )
    closed = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_CLOSED,
        c.REQUEST_ID_FIELD: A1,
        c.REQUEST_CAUSE_FIELD: "closed",
        "note": "granted for a week",
        c.STANDING_FIELD: STANDING_RECEIVER,
        # A receiver's own word that the host wrote it: never honoured.
        c.REQUEST_VIA_FIELD: "host",
    }
    reply = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_REPLY,
        c.REQUEST_ID_FIELD: A1,
        "text": "looking at it",
        c.STANDING_FIELD: STANDING_RECEIVER,
        c.REQUEST_VIA_FIELD: "host",
    }
    feedback = {
        "excerpt": "the orbit plot is blank",
        "text": "the orbit plot is blank since noon",
        "request_kind": "problem",
        c.STANDING_FIELD: STANDING_PERSON,
        "context": "rendered session context",
        "scrollback": "the scrollback",
    }
    return [
        *_session(),
        prepared,
        _filed(ALICE, "r1", FILED, "access", STANDING_PERSON, session_id=S_ALICE),
        _filed(ALICE, "p1", FILED, "problem", STANDING_PERSON),
        _entry(ALICE, c.spool_key(ALICE, "fb1"), c.KIND_FEEDBACK, 11, feedback),
        _filed(BOB, "r2", 12, "machine_data", STANDING_PERSON),
        _filed(CAROL, "n1", 13, "notice", STANDING_RECEIVER),
        _entry(CAROL, c.spool_key(CAROL, "m1"), c.KIND_REQUEST, 15, reply),
        _entry(CAROL, c.spool_key(CAROL, "d1"), c.KIND_REQUEST, 20, closed),
    ]


async def _read(client: httpx.AsyncClient, login: str, name: str, **params) -> object:
    response = await client.get(f"/v1/read/{name}", params=params, headers=_auth(login))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok" and body["complete"], body
    return body["data"]


async def _list(client: httpx.AsyncClient, login: str) -> dict:
    return await _read(client, login, "requests_list")


def _ids(data: dict) -> set[str]:
    return {r["id"] for r in data["requests"]}


# -- requests_list ---------------------------------------------------------------------


async def test_a_person_reads_her_own_requests_and_the_notices(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        data = await _list(client, ALICE)
    assert _ids(data) == {A1, P1, N1}
    assert data["caller_is_person"] is True and data["caller_is_receiver"] is False
    assert data["receiver_posture"] == "present"
    assert data["tracker_configured"] is True
    closed = next(r for r in data["requests"] if r["id"] == A1)
    assert closed["state"] == "closed" and closed["unread"] is True


async def test_a_receiver_writing_via_host_is_not_read_as_the_host(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        data = await _read(client, ALICE, "request_get", id=A1)
    assert data["closed_by"] == CAROL and data["closed_via"] is None
    assert [(m["author"], m["via"]) for m in data["thread"]] == [(CAROL, None)]


async def test_a_receiver_and_the_operator_read_every_request(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        carol = await _list(client, CAROL)
        operator = await _list(client, "operator")
    assert _ids(carol) == _ids(operator) == {A1, P1, B1, N1}
    assert carol["caller_is_person"] is True and carol["caller_is_receiver"] is True
    assert operator["caller_is_person"] is False and operator["caller_is_receiver"] is True


async def test_a_login_that_lost_the_flag_reads_its_own(tmp_path, backend):
    async with _serving(tmp_path, backend, carol_receives=False) as client:
        carol = await _list(client, CAROL)
    assert _ids(carol) == {N1}
    assert carol["caller_is_receiver"] is False and carol["receiver_posture"] == "none"


async def test_the_history_login_reads_for_its_viewer(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        answers = {}
        for viewer in ("all", f"own:{CAROL}", f"own:{BOB}"):
            headers = {**_auth(ids.HISTORY_IDENTITY), ids.VIEWER_HEADER: viewer}
            response = await client.get("/v1/read/requests_list", headers=headers)
            assert response.status_code == 200, response.text
            answers[viewer] = response.json()["data"]
    assert _ids(answers["all"]) == _ids(answers[f"own:{CAROL}"]) == {A1, P1, B1, N1}
    assert answers[f"own:{CAROL}"]["caller_is_receiver"] is True
    assert _ids(answers[f"own:{BOB}"]) == {B1, N1}
    assert answers[f"own:{BOB}"]["caller_is_receiver"] is False


async def test_no_tracker_reads_as_not_configured(tmp_path, backend):
    async with _serving(tmp_path, backend, tracker=False) as client:
        assert (await _list(client, ALICE))["tracker_configured"] is False


async def test_a_login_that_reads_by_source_is_refused(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        for name in REQUEST_READ_NAMES:
            params = {} if name == "requests_list" else {"id": A1}
            response = await client.get(
                f"/v1/read/{name}", params=params, headers=_auth("dispatch-worker-1")
            )
            assert response.status_code == 403, (name, response.text)


# -- request_get -------------------------------------------------------------------------


async def test_a_problem_is_a_plain_request_with_no_feedback_context(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        carol = await _read(client, CAROL, "request_get", id=P1)
        feedback = await _read(client, CAROL, "request_get", id=c.spool_key(ALICE, "fb1"))
    assert carol is not None and carol["kind"] == "problem"
    assert "context" not in carol
    assert "rendered session context" not in json.dumps(carol)
    assert feedback is None  # a stamped feedback entry is never a request


def test_the_request_reads_load_no_feedback_fields():
    """The fold reads only ``request`` entries: a feedback body costs the list nothing."""
    assert not hasattr(rd, "FEEDBACK_LIGHT_FIELDS")


CHANGE = {
    "prepared": PULL,
    "field": "max_value",
    "old": 12.0,
    "new": 14.0,
    "skipped": None,
    "held_by": None,
    "closed": None,
    "error": None,
}


async def test_a_prepared_change_is_read_with_its_request_and_by_nobody_else(tmp_path, backend):
    logins = (ALICE, BOB, CAROL, "operator")
    async with _serving(tmp_path, backend) as client:
        listed = {login: await _list(client, login) for login in logins}
        got = {login: await _read(client, login, "request_get", id=B1) for login in logins}
    for login in (BOB, CAROL, "operator"):
        [request] = [r for r in listed[login]["requests"] if r["id"] == B1]
        assert request["change"] == CHANGE
        assert got[login] is not None and got[login]["change"] == CHANGE
    assert B1 not in _ids(listed[ALICE])
    assert got[ALICE] is None
    assert PULL not in json.dumps(listed[ALICE])


async def test_every_read_but_the_list_needs_an_id(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        for name in ("request_get", "request_session", "request_duplicates"):
            response = await client.get(f"/v1/read/{name}", headers=_auth(ALICE))
            assert response.status_code == 400, (name, response.text)


# -- request_session ---------------------------------------------------------------------


async def test_sender_and_receiver_read_the_session_up_to_filed_at(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        answers = {
            login: await _read(client, login, "request_session", id=A1)
            for login in (ALICE, CAROL, "operator")
        }
    for login, data in answers.items():
        assert data is not None, login
        assert [(t["role"], t["text"]) for t in data["turns"]] == [
            ("user", "raise the RF limit please"),
            ("assistant", "the write was refused"),
            ("assistant", "file a request"),
        ], login
        assert data["steps"] == 1
        assert data["truncated"] is False
        assert datetime.fromisoformat(data["turns"][0]["at"]) == _at(1)
        text = json.dumps(data)
        assert "after the filing" not in text
        assert "bob typed this" not in text
        assert "subagent words" not in text
        assert S_ALICE not in text


async def test_a_login_neither_sender_nor_receiver_reads_no_session(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        assert await _read(client, BOB, "request_session", id=A1) is None
    async with _serving(tmp_path, backend, carol_receives=False) as client:
        assert await _read(client, CAROL, "request_session", id=A1) is None


async def test_no_session_attached_reads_nothing(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        assert await _read(client, ALICE, "request_session", id=P1) is None
        assert await _read(client, CAROL, "request_session", id=N1) is None
        assert await _read(client, CAROL, "request_session", id=c.spool_key(ALICE, "x")) is None


def test_the_session_read_is_bounded_to_its_newest_turns(tmp_path):
    turns = [
        _turn(ALICE, n, c.KIND_PROMPT, n * 0.01, {"text": f"turn {n}"})
        for n in range(1, rd.REQUEST_SESSION_TURNS + 6)
    ]
    filed = _filed(ALICE, "r1", FILED, "access", STANDING_PERSON, session_id=S_ALICE)
    with EmbeddedBackend(tmp_path / "record.duckdb") as backend:
        backend.append([*turns, filed])
        reader = rd.RecordReader(backend, _deployment(tmp_path), now=lambda: NOW)
        data = reader.request_session(c.Own(ALICE), A1).data
    assert data["truncated"] is True
    assert len(data["turns"]) == rd.REQUEST_SESSION_TURNS
    assert data["turns"][-1]["text"] == f"turn {rd.REQUEST_SESSION_TURNS + 5}"
    assert data["turns"][0]["text"] == "turn 6"


# -- request_duplicates -------------------------------------------------------------------

ITEMS = [
    {
        "title": f"RF limit {n}",
        "url": f"https://github.com/acme/requests/issues/{n}",
        "state": "open",
    }
    for n in range(1, 8)
]


async def test_a_receiver_reads_at_most_five_duplicates_from_the_tracker(tmp_path, backend):
    tracker = FakeTracker(ITEMS)
    async with _serving(tmp_path, backend, tracker_factory=tracker) as client:
        carol = await _read(client, CAROL, "request_duplicates", id=A1)
        operator = await _read(client, "operator", "request_duplicates", id=A1)
    assert carol == operator == {"duplicates": ITEMS[:5]}
    assert ("access by alice", 5) in tracker.searches
    assert all(token == "tracker-token-0123456789" for _, token in tracker.built)
    assert tracker.closed >= 2


async def test_duplicates_are_empty_without_a_tracker(tmp_path, backend):
    tracker = FakeTracker(ITEMS)
    async with _serving(tmp_path, backend, tracker=False, tracker_factory=tracker) as client:
        assert await _read(client, CAROL, "request_duplicates", id=A1) == {"duplicates": []}
    assert tracker.searches == [] and tracker.built == []


async def test_only_a_receiver_reads_duplicates(tmp_path, backend):
    tracker = FakeTracker(ITEMS)
    async with _serving(tmp_path, backend, tracker_factory=tracker) as client:
        assert await _read(client, ALICE, "request_duplicates", id=A1) is None  # the sender
        assert await _read(client, BOB, "request_duplicates", id=A1) is None
        assert await _read(client, CAROL, "request_duplicates", id=c.spool_key(BOB, "x")) is None
    assert tracker.searches == []


async def test_a_failed_tracker_search_answers_unavailable(tmp_path, backend):
    tracker = FakeTracker(fails=True)
    async with _serving(tmp_path, backend, tracker_factory=tracker) as client:
        response = await client.get(
            "/v1/read/request_duplicates", params={"id": A1}, headers=_auth(CAROL)
        )
    assert response.status_code == 503, response.text
    assert response.json()["status"] == "unavailable"
    assert "tracker-token" not in response.text


# -- the client ------------------------------------------------------------------------------


def test_the_client_names_every_request_read():
    assert set(REQUEST_READ_NAMES) == {
        "requests_list",
        "request_get",
        "request_session",
        "request_duplicates",
    }
    assert set(REQUEST_READ_NAMES) == set(service.REQUEST_READS)
    for name in REQUEST_READ_NAMES:
        assert callable(getattr(RecordClient, name))


def test_the_client_sends_every_read_to_its_route(monkeypatch):
    seen: list[tuple[str, dict]] = []

    def request(_method, url, *, params, **_kwargs):
        seen.append((httpx.URL(url).path, dict(params)))
        return httpx.Response(
            200, json={"status": "ok", "complete": True, "more": False, "data": None}
        )

    monkeypatch.setattr(httpx, "request", request)
    client = RecordClient("http://record", ALICE, "pw")
    assert client.requests_list().complete
    assert client.request_get(A1).complete
    assert client.request_session(A1).complete
    assert client.request_duplicates(A1).complete
    assert seen == [
        ("/v1/read/requests_list", {}),
        ("/v1/read/request_get", {"id": A1}),
        ("/v1/read/request_session", {"id": A1}),
        ("/v1/read/request_duplicates", {"id": A1}),
    ]
