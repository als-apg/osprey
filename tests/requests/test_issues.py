"""The issue pass (D15): the record service posts a receiver's confirmed draft.

A pass folds the record's ``request`` entries and posts each thread's standing
``issue`` that no successful ``posted`` answers and no permanent failure has
stopped, appending one ``posted`` event (naming the issue's key) under the
record service's own identity. Pinned: it is off unless a tracker and a
non-empty token are both set; only the confirmed title, body and labels are
sent, never the session, the request text or a link back; a thread with no
``issue`` posts nothing, so filing posts nothing; a 5xx, 429 or unanswered call
is retried on the next pass and recorded once per distinct failure; any other
4xx (a 422) is permanent and stops the retries; only the standing issue is
posted, and a new one after a permanent failure is posted under its own key; a
pass never raises. The record service starts the pass only with a tracker and
a token, builds the client from an injectable factory, and answers
``tracker_configured`` in the listing.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from osprey.agent_record import contract as c
from osprey.agent_record import credentials as creds
from osprey.agent_record import identities as ids
from osprey.agent_record import service
from osprey.agent_record.backends.embedded import EmbeddedBackend
from osprey.requests import issues
from osprey.requests.config import RequestsSettings, Tracker
from osprey.requests.state import STANDING_PERSON, STANDING_RECEIVER, fold, has_live_issue
from osprey.requests.tracker import TrackerClient, TrackerError
from tests.agent_record.test_identities import _config

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
NOW = T0 + timedelta(hours=1)
ALICE = "alice"
CAROL = "carol"
TOKEN_ENV = "OSPREY_TRACKER_TOKEN"  # a variable name, not a token
ENV = {TOKEN_ENV: "tok"}
TRACKER = Tracker(kind="github", target="facility/requests")
SETTINGS = RequestsSettings(tracker=TRACKER, token_env=TOKEN_ENV)
SESSION = "5f0c2a8e-1111-2222-3333-444455556666"
REQUEST_TEXT = "I need the RF archive for the cavity study."


class FakeTracker:
    """Records every call; raises ``error`` while it is set."""

    def __init__(self) -> None:
        self.opened: list[tuple[str, str, tuple[str, ...]]] = []
        self.error: Exception | None = None
        self.built = 0
        self.closed = 0

    def factory(self, tracker: Tracker, token: str) -> FakeTracker:
        assert tracker == TRACKER
        assert token == "tok"
        self.built += 1
        return self

    def open_item(self, title: str, body: str, labels=()) -> str:
        if self.error is not None:
            raise self.error
        self.opened.append((title, body, tuple(labels)))
        return f"https://github.com/facility/requests/issues/{len(self.opened)}"

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def record(tmp_path):
    with EmbeddedBackend(tmp_path / "record.duckdb") as backend:
        yield backend


@pytest.fixture
def tracker() -> FakeTracker:
    return FakeTracker()


def _entry(identity: str, name: str, minutes: int, body: dict) -> c.Entry:
    return c.Entry(
        key=c.spool_key(identity, name),
        kind=c.KIND_REQUEST,
        ts=T0 + timedelta(minutes=minutes),
        identity=identity,
        body=body,
    )


def _file(record, name: str = "r1", *, minutes: int = 0, **extra) -> str:
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": "access",
        "title": "Read the RF archive",
        "text": REQUEST_TEXT,
        "origin": "form",
        "facts": {"tool": "archiver_read"},
        c.REQUEST_SESSION_FIELD: SESSION,
        c.STANDING_FIELD: STANDING_PERSON,
        **extra,
    }
    record.append([_entry(ALICE, name, minutes, body)])
    return c.spool_key(ALICE, name)


def _issue(
    record,
    request_id: str,
    name: str = "i1",
    *,
    minutes: int = 5,
    title: str = "RF archive access for the cavity study",
    body: str = "Grant alice read access to the RF archive.",
    labels: tuple[str, ...] = ("access", "rf"),
    identity: str = CAROL,
    standing: str = STANDING_RECEIVER,
) -> str:
    entry = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_ISSUE,
        c.REQUEST_ID_FIELD: request_id,
        "title": title,
        "body": body,
        "labels": list(labels),
        c.STANDING_FIELD: standing,
    }
    record.append([_entry(identity, name, minutes, entry)])
    return c.spool_key(identity, name)


def _rows(record) -> list[c.Entry]:
    return record.select(c.ScopeFilter(kinds=frozenset({c.KIND_REQUEST})), c.Query())


def _posted(record) -> list[c.Entry]:
    return [r for r in _rows(record) if r.body.get(c.REQUEST_EVENT_FIELD) == c.REQUEST_POSTED]


def _request(record, request_id: str):
    return fold(_rows(record), now=NOW)[request_id]


def _pass(record, factory, *, settings=SETTINGS, env=ENV) -> int:
    return issues.run_pass(record, settings, env, now=NOW, tracker_factory=factory)


def _http_factory(handler, seen: list[httpx.Request] | None = None):
    """A factory building the real client over a mock transport answering *handler*."""

    def answer(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return handler(request)

    def factory(tracker: Tracker, token: str) -> TrackerClient:
        return TrackerClient(
            tracker, token, client=httpx.Client(transport=httpx.MockTransport(answer))
        )

    return factory


def _created(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(201, json={"html_url": "https://github.com/facility/requests/issues/7"})


# ---------------------------------------------------------------------------
# Off by default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("settings", "env"),
    [
        (RequestsSettings(), ENV),
        (RequestsSettings(tracker=TRACKER), ENV),
        (SETTINGS, {}),
        (SETTINGS, {TOKEN_ENV: ""}),
        (RequestsSettings(token_env=TOKEN_ENV), ENV),
    ],
    ids=["nothing", "no-token-variable", "token-unset", "token-empty", "no-tracker"],
)
def test_the_pass_is_off_without_a_tracker_and_a_token(record, tracker, settings, env):
    _issue(record, _file(record))
    assert issues.issues_on(settings, env) is False
    assert _pass(record, tracker.factory, settings=settings, env=env) == 0
    assert tracker.built == 0 and _posted(record) == []


def test_the_pass_is_on_with_a_tracker_and_a_token():
    assert issues.issues_on(SETTINGS, ENV) is True
    assert issues.tracker_token(SETTINGS, ENV) == "tok"


# ---------------------------------------------------------------------------
# What is posted
# ---------------------------------------------------------------------------


def test_filing_posts_nothing(record, tracker):
    _file(record)
    _file(record, "r2", minutes=1, kind="machine_data")
    assert _pass(record, tracker.factory) == 0
    assert tracker.built == 0 and tracker.opened == [] and _posted(record) == []


def test_only_the_confirmed_title_body_and_labels_are_posted(record, tracker):
    request_id = _file(record)
    issue_key = _issue(record, request_id)
    assert _pass(record, tracker.factory) == 1
    assert tracker.opened == [
        (
            "RF archive access for the cavity study",
            "Grant alice read access to the RF archive.",
            ("access", "rf"),
        )
    ]
    assert tracker.closed == 1
    (posted,) = _posted(record)
    assert posted.identity == c.RECORD_SERVICE_IDENTITY
    assert posted.key.startswith(f"{c.RECORD_SERVICE_KEY_PREFIX}:")
    assert posted.ts == NOW
    assert dict(posted.body) == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_POSTED,
        c.REQUEST_ID_FIELD: request_id,
        c.REQUEST_ISSUE_FIELD: issue_key,
        "url": "https://github.com/facility/requests/issues/1",
    }
    folded = _request(record, request_id)
    assert folded.posted["url"] == "https://github.com/facility/requests/issues/1"
    assert has_live_issue(folded)


def test_the_tracker_receives_no_session_request_text_or_link(record):
    request_id = _file(record)
    _issue(record, request_id)
    seen: list[httpx.Request] = []
    assert _pass(record, _http_factory(_created, seen)) == 1
    (sent,) = seen
    assert sent.method == "POST" and sent.url.path == "/repos/facility/requests/issues"
    payload = json.loads(sent.content)
    assert payload == {
        "title": "RF archive access for the cavity study",
        "body": "Grant alice read access to the RF archive.",
        "labels": ["access", "rf"],
    }
    raw = sent.content.decode()
    for leaked in (SESSION, REQUEST_TEXT, request_id):
        assert leaked not in raw
    (posted,) = _posted(record)
    assert posted.body["url"] == "https://github.com/facility/requests/issues/7"


def test_a_posted_issue_is_not_posted_again(record, tracker):
    _issue(record, _file(record))
    assert _pass(record, tracker.factory) == 1
    assert _pass(record, tracker.factory) == 0
    assert len(tracker.opened) == 1 and len(_posted(record)) == 1


def test_an_issue_from_a_person_is_not_posted(record, tracker):
    request_id = _file(record)
    _issue(record, request_id, identity=ALICE, standing=STANDING_PERSON)
    assert _pass(record, tracker.factory) == 0
    assert tracker.opened == [] and _posted(record) == []


def test_every_thread_with_an_issue_is_posted_oldest_issue_first(record, tracker):
    first, second, bare = _file(record), _file(record, "r2", minutes=1), _file(record, "r3")
    _issue(record, second, "i2", minutes=6, title="second")
    _issue(record, first, "i1", minutes=7, title="first")
    assert _pass(record, tracker.factory) == 2
    assert [t for t, _, _ in tracker.opened] == ["second", "first"]
    assert {p.body[c.REQUEST_ID_FIELD] for p in _posted(record)} == {first, second}
    assert _request(record, bare).posted is None


# ---------------------------------------------------------------------------
# Which issue
# ---------------------------------------------------------------------------


def test_only_the_standing_issue_is_posted(record, tracker):
    """A second draft while the first is unanswered is not a thread's issue (D15)."""
    request_id = _file(record)
    standing = _issue(record, request_id, "i1", minutes=5, title="standing")
    _issue(record, request_id, "i2", minutes=6, title="ignored")
    assert _pass(record, tracker.factory) == 1
    assert [t for t, _, _ in tracker.opened] == ["standing"]
    (posted,) = _posted(record)
    assert posted.body[c.REQUEST_ISSUE_FIELD] == standing


def test_a_new_issue_after_a_permanent_failure_is_posted_under_its_own_key(record, tracker):
    request_id = _file(record)
    first = _issue(record, request_id, "i1", minutes=5, title="refused")
    tracker.error = TrackerError("the tracker refused the item (422)", status=422)
    assert _pass(record, tracker.factory) == 1
    assert not has_live_issue(_request(record, request_id))

    tracker.error = None
    second = _issue(record, request_id, "i2", minutes=90, title="again")
    later = NOW + timedelta(hours=1)
    assert issues.run_pass(record, SETTINGS, ENV, now=later, tracker_factory=tracker.factory) == 1
    assert [t for t, _, _ in tracker.opened] == ["again"]
    keys = [p.body[c.REQUEST_ISSUE_FIELD] for p in _posted(record)]
    assert sorted(keys) == sorted([first, second])
    folded = fold(_rows(record), now=later)[request_id]
    assert folded.issue["key"] == second and "url" in folded.posted


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


def test_a_422_is_permanent_and_stops_the_retries(record):
    request_id = _file(record)
    issue_key = _issue(record, request_id)
    seen: list[httpx.Request] = []
    factory = _http_factory(lambda r: httpx.Response(422, json={"message": "bad"}), seen)
    assert _pass(record, factory) == 1
    (posted,) = _posted(record)
    assert posted.body[c.REQUEST_ISSUE_FIELD] == issue_key
    assert posted.body["permanent"] is True and posted.body["error"]
    assert "url" not in posted.body
    assert _pass(record, factory) == 0
    assert len(seen) == 1 and len(_posted(record)) == 1
    folded = _request(record, request_id)
    assert folded.posted["permanent"] is True and not has_live_issue(folded)


def test_a_503_is_retried_on_the_next_pass(record):
    request_id = _file(record)
    _issue(record, request_id)
    seen: list[httpx.Request] = []
    down = _http_factory(lambda r: httpx.Response(503), seen)
    assert _pass(record, down) == 1
    (failed,) = _posted(record)
    assert failed.body["permanent"] is False and failed.body["error"]
    assert has_live_issue(_request(record, request_id))

    # The same failure again is tried but not recorded a second time.
    assert _pass(record, down) == 0
    assert len(seen) == 2 and len(_posted(record)) == 1

    assert _pass(record, _http_factory(_created)) == 1
    assert _request(record, request_id).posted == {
        "url": "https://github.com/facility/requests/issues/7"
    }
    assert _pass(record, _http_factory(_created)) == 0


@pytest.mark.parametrize("status", [429, 408, None])
def test_a_rate_limit_timeout_or_no_answer_is_retried(record, tracker, status):
    request_id = _file(record)
    _issue(record, request_id)
    tracker.error = TrackerError("the tracker did not answer", status=status)
    assert _pass(record, tracker.factory) == 1
    (failed,) = _posted(record)
    assert failed.body["permanent"] is False
    tracker.error = None
    assert _pass(record, tracker.factory) == 1
    assert len(tracker.opened) == 1


def test_an_unexpected_error_is_recorded_without_its_message_and_retried(record, tracker):
    request_id = _file(record)
    _issue(record, request_id)
    tracker.error = RuntimeError("secret detail tok")
    assert _pass(record, tracker.factory) == 1
    (failed,) = _posted(record)
    assert failed.body["permanent"] is False
    assert "tok" not in failed.body["error"] and "RuntimeError" in failed.body["error"]
    assert tracker.closed == 1


def test_a_pass_never_raises(record, tracker):
    _issue(record, _file(record))

    def broken_factory(_tracker, _token):
        raise TrackerError("the tracker value is not a tracker")

    assert _pass(record, broken_factory) == 0

    class BrokenBackend:
        def select(self, *args, **kwargs):
            raise OSError("the backend is gone")

    assert _pass(BrokenBackend(), tracker.factory) == 0


# ---------------------------------------------------------------------------
# The entries and the loop
# ---------------------------------------------------------------------------


def test_the_issue_pass_reads_the_filed_requests(record):
    request_id = _file(record)
    assert [e.key for e in issues.request_entries(record)] == [request_id]


async def test_run_posts_and_stops_on_cancel(record, tracker):
    _issue(record, _file(record))
    task = asyncio.create_task(
        issues.run(record, SETTINGS, ENV, interval=0.01, tracker_factory=tracker.factory)
    )
    for _ in range(200):
        if _posted(record):
            break
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(tracker.opened) == 1 and len(_posted(record)) == 1


# ---------------------------------------------------------------------------
# The record service
# ---------------------------------------------------------------------------


SECRET = "s3cr3t-token-value-0123456789"


def _deployment(tmp_path: Path, *, tracker: bool) -> dict:
    config = copy.deepcopy(_config(workers=1))
    config["modules"]["web_terminals"]["users"] = [ALICE, CAROL]
    config["deployment"]["request_standing"] = {
        ALICE: {"person": True, "request_receiver": False},
        CAROL: {"person": True, "request_receiver": True},
    }
    if tracker:
        config["requests"] = {"tracker": {"url": TRACKER.target, "token_env": TOKEN_ENV}}
    config["project_root"] = str(tmp_path)
    return config


def _b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


def _token(login: str) -> str:
    return f"token-of-{login}-0123456789"


def _service_env(tmp_path: Path, config: dict, extra: dict[str, str]) -> dict[str, str]:
    lines = "".join(
        creds.verifier_line(login, _token(login)) + "\n" for login in ids.credential_table(config)
    )
    return {
        creds.VERIFIER_ENV: _b64(lines),
        creds.SECRETS_ENV: _b64(json.dumps([SECRET])),
        service.SPOOL_ROOT_ENV: str(tmp_path / "spool"),
        service.RECORD_DIR_ENV: str(tmp_path / "record"),
        service.TRANSCRIPTS_DIR_ENV: str(tmp_path / "transcripts"),
        **extra,
    }


async def _serve_and_list(tmp_path, record, tracker, *, configured: bool, token: dict):
    config = _deployment(tmp_path, tracker=configured)
    app = service.create_app(
        config=config,
        backend=record,
        env=_service_env(tmp_path, config, token),
        tracker_factory=tracker.factory,
    )
    assert app.state.tracker_factory == tracker.factory
    async with app.router.lifespan_context(app):
        for _ in range(300):
            if app.state.ready and (_posted(record) or not (configured and token)):
                break
            await asyncio.sleep(0.01)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://record") as client:
            response = await client.get(
                "/v1/read/requests_list",
                headers={"Authorization": "Basic " + _b64(f"{CAROL}:{_token(CAROL)}")},
            )
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert not [key for key in data if "mirror" in key]
    return data


async def test_the_service_posts_with_its_factory_and_says_a_tracker_is_configured(
    tmp_path, record, tracker
):
    _issue(record, _file(record))
    data = await _serve_and_list(tmp_path, record, tracker, configured=True, token=ENV)
    assert data["tracker_configured"] is True
    assert len(tracker.opened) == 1 and len(_posted(record)) == 1


@pytest.mark.parametrize(
    ("configured", "token"),
    [(False, ENV), (True, {}), (True, {TOKEN_ENV: ""})],
    ids=["no-tracker", "token-unset", "token-empty"],
)
async def test_the_service_starts_no_pass_without_a_tracker_and_a_token(
    tmp_path, record, tracker, configured, token
):
    _issue(record, _file(record))
    data = await _serve_and_list(tmp_path, record, tracker, configured=configured, token=token)
    assert data["tracker_configured"] is False
    assert tracker.built == 0 and _posted(record) == []
