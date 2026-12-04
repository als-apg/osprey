"""The record service's request reads over HTTP, on every backend (D5, D6).

``GET /v1/read/requests_list`` and ``GET /v1/read/request_get?id=`` answer
for the caller's grant as it is now: ``caller_is_person`` and
``caller_is_receiver`` from the grant (an ``All`` caller reads as a receiver),
``receiver_posture`` from whether any grant receives requests, and the mirror
tracker's display name. Pinned: a person reads her own requests and Notices; a
receiver and the operator read everything; a login whose flag the build took
away reads only its own requests and Notices after a restart, while the
answers it gave before still stand; a receiver reads a Problem's context and
a non-receiver gets no request; a prepared change is read with its request,
by exactly the readers of that request; a login that reads by source is
refused; the client calls both reads.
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
from osprey.agent_record import service
from osprey.agent_record.client import REQUEST_READ_NAMES, RecordClient
from osprey.requests.state import STANDING_PERSON, STANDING_RECEIVER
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
P1 = c.spool_key(ALICE, "fb1")
B1 = c.spool_key(BOB, "r2")
N1 = c.spool_key(CAROL, "n1")
TRACKER = "als-apg/requests"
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
        config["requests"] = {"mirror": {"tracker": TRACKER}}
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
    }


def _auth(login: str) -> dict[str, str]:
    return {"Authorization": "Basic " + _b64(f"{login}:{_token(login)}")}


@asynccontextmanager
async def _serving(tmp_path: Path, backend, **deployment) -> AsyncIterator[httpx.AsyncClient]:
    config = _deployment(tmp_path, **deployment)
    app = service.create_app(config=config, backend=backend, env=_env(tmp_path, config))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://record") as client:
            yield client


# -- entries -------------------------------------------------------------------------


def _entry(identity: str, name: str, kind: str, minutes: int, body: dict) -> c.Entry:
    when = NOW - timedelta(minutes=60 - minutes)
    return c.Entry(
        key=c.spool_key(identity, name),
        kind=kind,
        ts=when,
        identity=identity,
        body=body,
        inserted_at=when,
    )


def _filed(identity: str, name: str, minutes: int, kind: str, standing: str) -> c.Entry:
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": kind,
        "title": f"{kind} by {identity}",
        "text": "please",
        "origin": "form",
        "facts": {},
        c.STANDING_FIELD: standing,
    }
    return _entry(identity, name, c.KIND_REQUEST, minutes, body)


def _seed() -> list[c.Entry]:
    problem = {
        "excerpt": "the orbit plot is blank",
        "text": "the orbit plot is blank since noon",
        c.FEEDBACK_REQUEST_KIND_FIELD: "problem",
        c.STANDING_FIELD: STANDING_PERSON,
        "context": "rendered session context",
        "scrollback": "the scrollback",
    }
    accepted = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_ACCEPTED,
        c.REQUEST_ID_FIELD: A1,
        "reason": "granted for a week",
        c.STANDING_FIELD: STANDING_RECEIVER,
    }
    prepared_at = NOW - timedelta(minutes=54)
    prepared = c.Entry(
        key=c.record_service_key("change-1"),
        kind=c.KIND_REQUEST,
        ts=prepared_at,
        identity=c.RECORD_SERVICE_IDENTITY,
        body={
            c.REQUEST_EVENT_FIELD: c.REQUEST_CHANGE,
            c.REQUEST_ID_FIELD: B1,
            "prepared": PULL,
            "field": "max_value",
            "old": 12.0,
            "new": 14.0,
        },
        inserted_at=prepared_at,
    )
    return [
        prepared,
        _filed(ALICE, "r1", 1, "access", STANDING_PERSON),
        _entry(ALICE, "fb1", c.KIND_FEEDBACK, 2, problem),
        _filed(BOB, "r2", 3, "machine_data", STANDING_PERSON),
        _filed(CAROL, "n1", 4, "notice", STANDING_RECEIVER),
        _entry(CAROL, "d1", c.KIND_REQUEST, 5, accepted),
    ]


async def _list(client: httpx.AsyncClient, login: str) -> dict:
    response = await client.get("/v1/read/requests_list", headers=_auth(login))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok" and body["complete"], body
    return body["data"]


def _ids(data: dict) -> set[str]:
    return {r["id"] for r in data["requests"]}


# -- requests_list ---------------------------------------------------------------------


async def test_a_person_reads_her_own_requests_and_the_notices(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        data = await _list(client, ALICE)
    assert _ids(data) == {A1, P1, N1}
    assert data["caller_is_person"] is True and data["caller_is_receiver"] is False
    assert data["receiver_posture"] == "present"
    assert data["mirror_tracker"] == TRACKER
    accepted = next(r for r in data["requests"] if r["id"] == A1)
    assert accepted["state"] == "accepted" and accepted["unread"] is True


async def test_a_receiver_and_the_operator_read_every_request(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        carol = await _list(client, CAROL)
        operator = await _list(client, "operator")
    assert _ids(carol) == _ids(operator) == {A1, P1, B1, N1}
    assert carol["caller_is_person"] is True and carol["caller_is_receiver"] is True
    assert operator["caller_is_person"] is False and operator["caller_is_receiver"] is True


async def test_a_login_that_lost_the_flag_reads_its_own_and_its_answers_stand(tmp_path, backend):
    async with _serving(tmp_path, backend, carol_receives=False) as client:
        carol = await _list(client, CAROL)
        alice = await _list(client, ALICE)
    assert _ids(carol) == {N1}
    assert carol["caller_is_receiver"] is False and carol["receiver_posture"] == "none"
    accepted = next(r for r in alice["requests"] if r["id"] == A1)
    assert accepted["state"] == "accepted" and accepted["decided_by"] == CAROL
    assert accepted["reason"] == "granted for a week"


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


async def test_no_mirror_tracker_reads_as_none(tmp_path, backend):
    async with _serving(tmp_path, backend, tracker=False) as client:
        assert (await _list(client, ALICE))["mirror_tracker"] is None


async def test_a_login_that_reads_by_source_is_refused(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        for path, params in (("requests_list", {}), ("request_get", {"id": A1})):
            response = await client.get(
                f"/v1/read/{path}", params=params, headers=_auth("dispatch-worker-1")
            )
            assert response.status_code == 403, response.text


# -- request_get -------------------------------------------------------------------------


async def _get(client: httpx.AsyncClient, login: str, request_id: str) -> dict | None:
    response = await client.get(
        "/v1/read/request_get", params={"id": request_id}, headers=_auth(login)
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok" and body["complete"], body
    return body["data"]


async def test_a_receiver_reads_a_problems_context_and_a_non_receiver_cannot(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        carol = await _get(client, CAROL, P1)
        bob = await _get(client, BOB, P1)
    assert carol is not None and carol["kind"] == "problem"
    (context,) = carol["context"]
    assert context["key"] == P1
    assert context["body"]["context"] == "rendered session context"
    assert context["body"]["scrollback"] == "the scrollback"
    assert bob is None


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
    async with _serving(tmp_path, backend) as client:
        listed = {login: await _list(client, login) for login in (ALICE, BOB, CAROL, "operator")}
        got = {login: await _get(client, login, B1) for login in (ALICE, BOB, CAROL, "operator")}
    for login in (BOB, CAROL, "operator"):
        [request] = [r for r in listed[login]["requests"] if r["id"] == B1]
        assert request["change"] == CHANGE
        assert got[login] is not None and got[login]["change"] == CHANGE
    assert B1 not in _ids(listed[ALICE])
    assert got[ALICE] is None
    assert PULL not in json.dumps(listed[ALICE])
    assert all(r["change"] is None for r in listed[ALICE]["requests"])


async def test_request_get_needs_an_id(tmp_path, backend):
    async with _serving(tmp_path, backend) as client:
        response = await client.get("/v1/read/request_get", headers=_auth(ALICE))
    assert response.status_code == 400, response.text


# -- the client ------------------------------------------------------------------------------


def test_the_client_names_both_request_reads():
    assert set(REQUEST_READ_NAMES) == {"requests_list", "request_get"}
    assert set(REQUEST_READ_NAMES) == set(service.REQUEST_READS)
    for name in REQUEST_READ_NAMES:
        assert callable(getattr(RecordClient, name))


def test_the_client_sends_both_reads_to_their_routes(monkeypatch):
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
    assert seen == [("/v1/read/requests_list", {}), ("/v1/read/request_get", {"id": A1})]
