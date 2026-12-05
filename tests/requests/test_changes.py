# ruff: noqa: F811 - the forge tests' stub fixture is imported, then requested by name
"""The limit change pass (D31, D34).

A pass reads the record's ``request`` entries and, for each open Machine data
request a start can check whose channel the limits file holds and whose asked
value lies outside its bounds, makes one branch, one commit and one pull or
merge request on the limits repository, then appends a ``change`` event under
the record service's own identity. A request the limits file cannot serve gets
one ``skipped`` event; one a start cannot check gets nothing; a failure is
recorded once per distinct reason and retried; a change is closed once its
thread closes, with one note per cause (D11). The forge is the stateful stub of
``tests/requests/test_forge.py``, for GitLab and GitHub.
"""

from __future__ import annotations

import asyncio
import difflib
import re
from datetime import UTC, datetime, timedelta

import pytest

from osprey.agent_record import contract as c
from osprey.agent_record.backends.embedded import EmbeddedBackend
from osprey.requests import changes
from osprey.requests.config import (
    TRACKER_GITHUB,
    TRACKER_GITLAB,
    ChangesSettings,
    RequestsSettings,
    Tracker,
)
from osprey.requests.forge import ForgeClient
from osprey.requests.state import (
    STANDING_HOST,
    STANDING_PERSON,
    STANDING_RECEIVER,
    fold,
)
from tests.requests.test_forge import (  # noqa: F401 - the stub server fixture and its proxy guard
    FORGES,
    PATH,
    TOKEN,
    Stub,
    _no_proxy,
    stub,
)

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
NOW = T0 + timedelta(hours=1)
ALICE = "alice"
BOB = "bob"
CAROL = "carol"
TOKEN_ENV = "OSPREY_LIMITS_TOKEN"  # a variable name, not a token
ENV = {TOKEN_ENV: TOKEN}
CHANNEL = "SR:MAG:HCM:01:CURRENT:SP"

LIMITS = """\
# Facility write limits.
records:
# The corrector current stays within [-12, 12].
- address: SR:MAG:HCM:01:CURRENT:SP
  min_value: -12.0   # supply floor
  max_value: 12.0    # supply ceiling
  max_step: 0.5
- address: SR:RF:TAP:01:SP
  min_value: 0
  max_value: 12
"""


def _settings(stub: Stub, forge: str) -> RequestsSettings:
    stub.kind = forge
    if forge == "gitlab":
        repository = Tracker(kind=TRACKER_GITLAB, target=f"{stub.url}/group/machine")
    else:
        repository = Tracker(kind=TRACKER_GITHUB, target="acme/machine")
    return RequestsSettings(changes=ChangesSettings(repository=repository, token_env=TOKEN_ENV))


@pytest.fixture(params=FORGES)
def forge(request, stub: Stub) -> str:
    stub.kind = request.param
    stub.repo.branches["main"] = stub.repo.commit({PATH: LIMITS, "README.md": "machine\n"})
    return request.param


@pytest.fixture
def record(tmp_path):
    with EmbeddedBackend(tmp_path / "record.duckdb") as backend:
        yield backend


def _factory(stub: Stub):
    def build(repository: Tracker, token: str) -> ForgeClient:
        assert token == TOKEN
        return ForgeClient(repository, token, github_api=stub.url, timeout=2.0)

    return build


def _pass(record, stub: Stub, forge: str, *, settings=None, env=ENV) -> int:
    settings = settings if settings is not None else _settings(stub, forge)
    return changes.run_pass(record, settings, env, now=NOW, forge_factory=_factory(stub))


def _entry(identity: str, name: str, minutes: int, body: dict) -> c.Entry:
    return c.Entry(
        key=c.spool_key(identity, name),
        kind=c.KIND_REQUEST,
        ts=T0 + timedelta(minutes=minutes),
        identity=identity,
        body=body,
    )


def _file(
    record,
    name: str = "r1",
    *,
    sender: str = ALICE,
    minutes: int = 0,
    channel: str | None = CHANNEL,
    value: object = 14.0,
    violation: str | None = "MAX_EXCEEDED",
    **extra,
) -> str:
    facts: dict = {"channel": channel} if channel else {}
    if value is not None:
        facts["attempted_value"] = value
    if violation is not None:
        facts["violation_type"] = violation
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": "machine_data",
        "title": "Raise the corrector limit",
        "text": "The orbit bump needs 14 A on HCM1.",
        "origin": "limits",
        "facts": facts,
        c.STANDING_FIELD: STANDING_PERSON,
        **extra,
    }
    if channel:
        body[c.REQUEST_SUBJECT_KEY_FIELD] = channel
    record.append([_entry(sender, name, minutes, body)])
    return c.spool_key(sender, name)


def _event(
    record, request_id: str, event: str, name: str, minutes: int, *, by: str, standing: str, **extra
) -> None:
    body = {
        c.REQUEST_EVENT_FIELD: event,
        c.REQUEST_ID_FIELD: request_id,
        c.STANDING_FIELD: standing,
        **extra,
    }
    record.append([_entry(by, name, minutes, body)])


def _decline(record, request_id: str, name: str, minutes: int, reason: str) -> None:
    _event(
        record,
        request_id,
        c.REQUEST_CLOSED,
        name,
        minutes,
        by=CAROL,
        standing=STANDING_RECEIVER,
        **{c.REQUEST_CAUSE_FIELD: "declined", "reason": reason},
    )


def _withdraw(record, request_id: str, name: str = "w1", sender: str = ALICE) -> None:
    _event(
        record,
        request_id,
        c.REQUEST_CLOSED,
        name,
        5,
        by=sender,
        standing=STANDING_PERSON,
        **{c.REQUEST_CAUSE_FIELD: "withdrawn"},
    )


def _lift(record, request_id: str, name: str = "l1", minutes: int = 6) -> None:
    """The host's close after a start found the built limits admit the value."""
    _event(
        record,
        request_id,
        c.REQUEST_CLOSED,
        name,
        minutes,
        by="host",
        standing=STANDING_HOST,
        **{c.REQUEST_CAUSE_FIELD: "lifted"},
    )


def _stale(record, request_id: str, name: str = "st1", minutes: int = 4) -> None:
    _event(
        record,
        request_id,
        c.REQUEST_STALE,
        name,
        minutes,
        by="host",
        standing=STANDING_HOST,
        reason="the sender left the roster",
    )


def _close(record, request_id: str, note: str, name: str = "c1", minutes: int = 5) -> None:
    _event(
        record,
        request_id,
        c.REQUEST_CLOSED,
        name,
        minutes,
        by=CAROL,
        standing=STANDING_RECEIVER,
        **{c.REQUEST_CAUSE_FIELD: "closed", "note": note},
    )


def _reply(record, request_id: str, name: str = "rp1", minutes: int = 5) -> None:
    _event(
        record,
        request_id,
        c.REQUEST_REPLY,
        name,
        minutes,
        by=CAROL,
        standing=STANDING_RECEIVER,
        text="Looking at it.",
    )


def _events(record) -> list[c.Entry]:
    rows = record.select(c.ScopeFilter(kinds=frozenset({c.KIND_REQUEST})), c.Query())
    return [r for r in rows if r.body.get(c.REQUEST_EVENT_FIELD) == c.REQUEST_CHANGE]


def _request(record, request_id: str):
    rows = record.select(c.ScopeFilter(kinds=frozenset({c.KIND_REQUEST})), c.Query())
    return fold(rows, now=NOW)[request_id]


# ---------------------------------------------------------------------------
# Off unless repository and token are set
# ---------------------------------------------------------------------------

REPO = Tracker(kind=TRACKER_GITHUB, target="acme/machine")


@pytest.mark.parametrize(
    ("settings", "env"),
    [
        (RequestsSettings(), ENV),
        (RequestsSettings(changes=ChangesSettings(repository=REPO)), ENV),
        (RequestsSettings(changes=ChangesSettings(token_env=TOKEN_ENV)), ENV),
        (RequestsSettings(changes=ChangesSettings(repository=REPO, token_env=TOKEN_ENV)), {}),
        (
            RequestsSettings(changes=ChangesSettings(repository=REPO, token_env=TOKEN_ENV)),
            {TOKEN_ENV: ""},
        ),
        (
            RequestsSettings(
                changes=ChangesSettings(repository=REPO, token_env=TOKEN_ENV, limits_path=None)
            ),
            ENV,
        ),
    ],
    ids=["nothing", "no-token-env", "no-repository", "token-unset", "token-empty", "no-path"],
)
def test_a_pass_does_nothing_unless_repository_and_token_are_set(
    record, stub, forge, settings, env
):
    _file(record)
    assert not changes.changes_on(settings, env)
    assert _pass(record, stub, forge, settings=settings, env=env) == 0
    assert stub.seen == []
    assert _events(record) == []


def test_changes_are_on_with_repository_and_token(stub, forge):
    assert changes.changes_on(_settings(stub, forge), ENV)


def test_nothing_to_do_makes_no_forge_call(record, stub, forge):
    assert _pass(record, stub, forge) == 0
    assert stub.seen == []


# ---------------------------------------------------------------------------
# Preparing
# ---------------------------------------------------------------------------


def test_a_preparable_request_gets_one_branch_commit_and_request(record, stub, forge):
    r1 = _file(record)
    main_before = stub.repo.branches["main"]
    assert _pass(record, stub, forge) == 1

    branch = changes.branch_for(r1)
    assert branch.startswith("requests/r-") and ":" not in branch
    edited = stub.repo.resolve(branch)[PATH]
    diff = [
        line
        for line in difflib.unified_diff(LIMITS.splitlines(), edited.splitlines(), lineterm="")
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    ]
    assert diff == [
        "-  max_value: 12.0    # supply ceiling",
        "+  max_value: 14.0    # supply ceiling",
    ]
    assert stub.repo.branches["main"] == main_before
    assert stub.repo.resolve("main")[PATH] == LIMITS

    [opened] = stub.repo.requests
    assert opened["branch"] == branch
    body = opened["description"] if forge == "gitlab" else opened["body"]
    assert opened["title"] == f"Set max_value of {CHANNEL} to 14.0"
    for part in (CHANNEL, "max_value", "12.0 -> 14.0", ALICE, r1, "Raise the corrector limit"):
        assert part in body
    assert "The orbit bump needs 14 A on HCM1." in body
    assert "attempted_value" not in body  # only what requirement 13 lists

    [event] = _events(record)
    assert event.identity == c.RECORD_SERVICE_IDENTITY
    assert event.key.startswith(f"{c.RECORD_SERVICE_KEY_PREFIX}:{c.RECORD_SERVICE_IDENTITY}:")
    assert event.body == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_CHANGE,
        c.REQUEST_ID_FIELD: r1,
        "prepared": opened["url"],
        "field": "max_value",
        "old": 12.0,
        "new": 14.0,
    }
    assert _request(record, r1).change == {
        "prepared": opened["url"],
        "field": "max_value",
        "old": 12.0,
        "new": 14.0,
        "skipped": None,
        "held_by": None,
        "closed": None,
        "error": None,
    }


def test_a_second_pass_does_nothing(record, stub, forge):
    _file(record)
    _pass(record, stub, forge)
    seen = len(stub.seen)
    assert _pass(record, stub, forge) == 0
    assert len(stub.seen) == seen
    assert len(stub.repo.requests) == 1
    assert len(_events(record)) == 1


def test_a_value_below_an_integer_bound(record, stub, forge):
    r1 = _file(record, channel="SR:RF:TAP:01:SP", value=-3, violation="MIN_EXCEEDED")
    assert _pass(record, stub, forge) == 1
    change = _request(record, r1).change
    assert (change["field"], change["old"], change["new"]) == ("min_value", 0, -3)
    assert "  min_value: -3\n" in stub.repo.resolve(changes.branch_for(r1))[PATH]


def test_a_pass_stopped_after_the_forge_is_finished_without_a_second_request(record, stub, forge):
    """The record write was lost: the next pass finds the branch and the open request."""
    r1 = _file(record)
    settings = _settings(stub, forge)
    with ForgeClient(settings.changes.repository, TOKEN, github_api=stub.url) as client:
        base = client.read_file(PATH)
        edited = LIMITS.replace("max_value: 12.0 ", "max_value: 14.0 ")
        branch = changes.branch_for(r1)
        client.commit_file(branch, base, edited, "earlier attempt")
        url = client.open_change(branch, "earlier", "earlier")
    assert _pass(record, stub, forge) == 1
    assert len(stub.repo.requests) == 1
    assert _request(record, r1).change["prepared"] == url


# ---------------------------------------------------------------------------
# Not preparable: one skipped event
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filing", "reason"),
    [
        (
            {"channel": "SR:UNKNOWN:SP", "violation": "UNLISTED_CHANNEL"},
            "no record for SR:UNKNOWN:SP",
        ),
        ({"value": 11.0}, "already admit"),
    ],
    ids=["unlisted-channel", "inside-bounds"],
)
def test_a_request_that_is_not_preparable_is_skipped_once(record, stub, forge, filing, reason):
    r1 = _file(record, **filing)
    assert _pass(record, stub, forge) == 1
    assert _pass(record, stub, forge) == 0
    [event] = _events(record)
    assert set(event.body) == {c.REQUEST_EVENT_FIELD, c.REQUEST_ID_FIELD, "skipped"}
    assert reason in event.body["skipped"]
    change = _request(record, r1).change
    assert change["skipped"] == event.body["skipped"]
    assert change["prepared"] is None
    assert stub.writes == []
    assert _request(record, r1).state == "open"


def test_a_value_admitted_at_filing_gets_no_change(record, stub, forge):
    """Filing found the limits admit the value: no liftable refusal, so no pull request."""
    r1 = _file(record, value=11.0, violation=None)
    assert _pass(record, stub, forge) == 0
    assert stub.seen == []
    assert _events(record) == []
    assert _request(record, r1).change is None


@pytest.mark.parametrize(
    "filing",
    [
        {"violation": None},
        {"violation": "MAX_STEP_EXCEEDED"},
        {"value": "14"},
        {"value": "fourteen"},
        {"value": True},
        {"value": None},
        {"channel": None},
    ],
    ids=[
        "no-refusal",
        "step-refusal",
        "string-value",
        "text-value",
        "bool-value",
        "no-value",
        "no-channel",
    ],
)
def test_a_request_a_start_cannot_check_gets_nothing(record, stub, forge, filing):
    _file(record, **filing)
    assert _pass(record, stub, forge) == 0
    assert stub.seen == []
    assert _events(record) == []


def test_a_stale_request_gets_no_change(record, stub, forge):
    r1 = _file(record)
    _stale(record, r1)
    assert _pass(record, stub, forge) == 0
    assert stub.seen == []


def test_other_kinds_closed_and_seeded_requests_are_left_alone(record, stub, forge):
    _file(record, "a1", kind="access")
    answered = _file(record, "r2", minutes=1)
    _decline(record, answered, "d1", 2, "not this week")
    _file(record, "s1", minutes=3, **{c.REQUEST_SEEDED_FIELD: True})
    assert _pass(record, stub, forge) == 0
    assert stub.seen == []
    assert _events(record) == []


def test_a_second_request_for_the_same_channel_opens_no_second_change(record, stub, forge):
    r1 = _file(record, "r1")
    r2 = _file(record, "r2", sender=BOB, minutes=1, value=15.0)
    assert _pass(record, stub, forge) == 2
    assert len(stub.repo.requests) == 1
    assert _request(record, r1).change["prepared"] == stub.repo.requests[0]["url"]
    change = _request(record, r2).change
    assert f"already prepared by request {r1}" in change["skipped"] and CHANNEL in change["skipped"]
    assert change["held_by"] == r1

    r3 = _file(record, "r3", sender=BOB, minutes=2, value=16.0)
    assert _pass(record, stub, forge) == 1
    assert "already prepared" in _request(record, r3).change["skipped"]
    assert len(stub.repo.requests) == 1
    assert _pass(record, stub, forge) == 0  # held still: the skips stand


@pytest.mark.parametrize("release", ["declined", "withdrawn", "lifted"])
def test_a_request_skipped_for_a_held_channel_is_prepared_once_the_holder_lets_go(
    record, stub, forge, release
):
    r1 = _file(record, "r1")
    r2 = _file(record, "r2", sender=BOB, minutes=1, value=15.0)
    r3 = _file(record, "r3", sender=BOB, minutes=2, value=16.0)
    assert _pass(record, stub, forge) == 3
    if release == "declined":
        _decline(record, r1, "d1", 5, "not this week")
    elif release == "withdrawn":
        _withdraw(record, r1)
    else:
        _lift(record, r1)

    # r1's change is closed; r2, the earlier of the two, takes the channel; r3 waits on r2.
    assert _pass(record, stub, forge) == 3
    assert _request(record, r1).change["closed"] == "closed"
    change = _request(record, r2).change
    assert change["prepared"] == stub.repo.requests[1]["url"]
    assert (change["field"], change["new"]) == ("max_value", 15.0)
    assert _request(record, r3).change["held_by"] == r2
    assert f"already prepared by request {r2}" in _request(record, r3).change["skipped"]
    assert len(stub.repo.requests) == 2
    assert _pass(record, stub, forge) == 0


def test_a_skip_for_a_held_channel_reports_the_new_reason_when_retried(record, stub, forge):
    """The holder's change was merged: the retried request is admitted already."""
    r1 = _file(record, "r1")
    r2 = _file(record, "r2", sender=BOB, minutes=1, value=13.0)
    _pass(record, stub, forge)
    stub.repo.branches["main"] = stub.repo.commit(
        {PATH: LIMITS.replace("max_value: 12.0 ", "max_value: 14.0 ")}
    )
    stub.repo.requests[0]["state"] = "merged"
    _lift(record, r1)
    assert _pass(record, stub, forge) == 2
    assert _request(record, r1).change["closed"] == "was_merged"
    change = _request(record, r2).change
    assert "already admit" in change["skipped"] and change["held_by"] is None
    assert change["prepared"] is None
    assert _pass(record, stub, forge) == 0


def test_a_channel_is_free_again_once_its_change_is_closed(record, stub, forge):
    r1 = _file(record, "r1")
    _pass(record, stub, forge)
    _decline(record, r1, "d1", 2, "not this week")
    _pass(record, stub, forge)
    r2 = _file(record, "r2", sender=BOB, minutes=3)
    assert _pass(record, stub, forge) == 1
    assert _request(record, r2).change["prepared"] is not None
    assert len(stub.repo.requests) == 2


# ---------------------------------------------------------------------------
# Failures: recorded once per reason, retried
# ---------------------------------------------------------------------------


def test_an_unreachable_forge_leaves_the_request_and_is_retried(record, stub, forge):
    r1 = _file(record)
    stub.status = 503
    assert _pass(record, stub, forge) == 1
    request = _request(record, r1)
    assert request.state == "open"
    assert request.change["prepared"] is None and request.change["skipped"] is None
    assert "HTTP 503" in request.change["error"]
    assert TOKEN not in request.change["error"]

    for _ in range(5):
        assert _pass(record, stub, forge) == 0
    assert len(_events(record)) == 1

    stub.status = None
    assert _pass(record, stub, forge) == 1
    change = _request(record, r1).change
    assert change["prepared"] == stub.repo.requests[0]["url"]
    assert change["error"] is None


def test_an_unreachable_forge_with_no_answer_is_recorded(record):
    r1 = _file(record)
    settings = RequestsSettings(
        changes=ChangesSettings(
            repository=Tracker(kind=TRACKER_GITLAB, target="http://127.0.0.1:9/g/m"),
            token_env=TOKEN_ENV,
        )
    )

    def factory(repository, token):
        return ForgeClient(repository, token, timeout=1.0)

    assert changes.run_pass(record, settings, ENV, now=NOW, forge_factory=factory) == 1
    assert "cannot reach" in _request(record, r1).change["error"]


@pytest.mark.parametrize(
    ("broken", "reason"),
    [
        ("records: [\n", "not valid YAML"),
        ("other: {}\n", "no list of records"),
        (None, "is not on main"),
    ],
    ids=["invalid-yaml", "no-records", "file-missing"],
)
def test_a_broken_limits_file_is_retried_until_it_is_fixed(record, stub, forge, broken, reason):
    files = {"README.md": "machine\n"} if broken is None else {PATH: broken}
    stub.repo.branches["main"] = stub.repo.commit(files)
    r1 = _file(record)
    r2 = _file(record, "r2", sender=BOB, minutes=1, channel="SR:RF:TAP:01:SP", value=20)
    assert _pass(record, stub, forge) == 2
    for request_id in (r1, r2):
        change = _request(record, request_id).change
        assert reason in change["error"]
        assert change["skipped"] is None and change["prepared"] is None
    assert _pass(record, stub, forge) == 0  # the same failure is recorded once
    assert stub.writes == []

    stub.repo.branches["main"] = stub.repo.commit({PATH: LIMITS})
    assert _pass(record, stub, forge) == 2
    for request_id in (r1, r2):
        change = _request(record, request_id).change
        assert change["prepared"] is not None and change["error"] is None
    assert len(stub.repo.requests) == 2


def test_a_changed_failure_is_recorded_again(record, stub, forge):
    r1 = _file(record)
    stub.status = 503
    _pass(record, stub, forge)
    stub.status = 401
    assert _pass(record, stub, forge) == 1
    assert "HTTP 401" in _request(record, r1).change["error"]
    assert len(_events(record)) == 2


def test_a_pass_never_raises(record, stub, forge, monkeypatch):
    _file(record)

    def broken(*_args, **_kwargs):
        raise RuntimeError("backend gone")

    monkeypatch.setattr(record, "select", broken)
    assert _pass(record, stub, forge) == 0


def test_an_unexpected_error_is_recorded_without_its_text(record, stub, forge, monkeypatch):
    r1 = _file(record)

    def odd(*_args, **_kwargs):
        raise ValueError(f"odd {TOKEN}")

    monkeypatch.setattr(changes, "prepare_limit_change", odd)
    assert _pass(record, stub, forge) == 1
    assert _request(record, r1).change["error"] == "the limit change pass failed (ValueError)"


# ---------------------------------------------------------------------------
# Closing with the thread (D11)
# ---------------------------------------------------------------------------


def _notes(stub: Stub) -> list[str]:
    return stub.repo.requests[0].get("notes", [])


def test_a_decline_closes_the_change_with_the_reason(record, stub, forge):
    r1 = _file(record)
    _pass(record, stub, forge)
    _decline(record, r1, "d1", 5, "Beam studies need the old limit")
    assert _pass(record, stub, forge) == 1
    opened = stub.repo.requests[0]
    assert opened["state"] == "closed"
    [note] = _notes(stub)
    assert note == f"declined: Beam studies need the old limit\n\nRequest: {r1}"
    assert changes.branch_for(r1) in stub.repo.branches  # the branch stays
    assert _request(record, r1).change["closed"] == "closed"
    request = _request(record, r1)
    assert (request.state, request.cause) == ("closed", "declined")

    assert _pass(record, stub, forge) == 0
    assert len(_notes(stub)) == 1


def test_a_withdrawal_closes_the_change(record, stub, forge):
    r1 = _file(record)
    _pass(record, stub, forge)
    _withdraw(record, r1)
    assert _pass(record, stub, forge) == 1
    [note] = _notes(stub)
    assert note == f"withdrawn by its sender\n\nRequest: {r1}"
    assert _request(record, r1).change["closed"] == "closed"


def test_a_change_already_merged_is_recorded_as_merged(record, stub, forge):
    r1 = _file(record)
    _pass(record, stub, forge)
    stub.repo.requests[0]["state"] = "merged"
    _decline(record, r1, "d1", 5, "late")
    assert _pass(record, stub, forge) == 1
    assert _request(record, r1).change["closed"] == "was_merged"
    assert _notes(stub) == []


def test_a_change_already_closed_is_recorded_as_closed_before(record, stub, forge):
    r1 = _file(record)
    _pass(record, stub, forge)
    stub.repo.requests[0]["state"] = "closed"
    _withdraw(record, r1)
    assert _pass(record, stub, forge) == 1
    assert _request(record, r1).change["closed"] == "was_closed"


def test_a_failed_close_is_recorded_and_retried(record, stub, forge):
    r1 = _file(record)
    _pass(record, stub, forge)
    _withdraw(record, r1)
    stub.status = 502
    assert _pass(record, stub, forge) == 1
    change = _request(record, r1).change
    assert change["closed"] is None and "HTTP 502" in change["error"]
    stub.status = None
    assert _pass(record, stub, forge) == 1
    change = _request(record, r1).change
    assert change["closed"] == "closed" and change["error"] is None


def test_a_closed_note_closes_the_change_with_the_note(record, stub, forge):
    """A stale thread is closed by a receiver with a note; the change follows."""
    r1 = _file(record)
    _pass(record, stub, forge)
    _stale(record, r1)
    _close(record, r1, "Handled through the vendor instead.")
    assert _pass(record, stub, forge) == 1
    assert stub.repo.requests[0]["state"] == "closed"
    [note] = _notes(stub)
    assert note == f"closed: Handled through the vendor instead.\n\nRequest: {r1}"
    assert _request(record, r1).change["closed"] == "closed"


def test_a_lifted_request_notes_the_built_limits_on_a_change_still_open(record, stub, forge):
    r1 = _file(record)
    _pass(record, stub, forge)
    _lift(record, r1)
    assert _pass(record, stub, forge) == 1
    [note] = _notes(stub)
    assert note == f"the built limits admit 14.0\n\nRequest: {r1}"
    assert _request(record, r1).change["closed"] == "closed"
    assert _pass(record, stub, forge) == 0
    assert len(_notes(stub)) == 1


def test_a_lifted_request_whose_change_was_merged_posts_nothing(record, stub, forge):
    r1 = _file(record)
    _pass(record, stub, forge)
    stub.repo.requests[0]["state"] = "merged"
    _lift(record, r1)
    assert _pass(record, stub, forge) == 1
    assert _request(record, r1).change["closed"] == "was_merged"
    assert _notes(stub) == []
    assert _pass(record, stub, forge) == 0


def test_an_open_thread_keeps_its_change_open(record, stub, forge):
    r1 = _file(record)
    _pass(record, stub, forge)
    _reply(record, r1)
    assert _pass(record, stub, forge) == 0
    assert stub.repo.requests[0]["state"] != "closed"
    assert _notes(stub) == []


def test_no_note_speaks_of_a_live_request(record, stub, forge):
    for cause in ("declined", "withdrawn", "lifted"):
        name = f"r-{cause}"
        request_id = _file(record, name)
        _pass(record, stub, forge)
        if cause == "declined":
            _decline(record, request_id, f"d-{name}", 5, "no")
        elif cause == "withdrawn":
            _withdraw(record, request_id, f"w-{name}")
        else:
            _lift(record, request_id, f"l-{name}")
        _pass(record, stub, forge)
    notes = [n for r in stub.repo.requests for n in r.get("notes", [])]
    assert len(notes) == 3
    assert not any(re.search(r"\blive\b", note) for note in notes)


# ---------------------------------------------------------------------------
# The service loop
# ---------------------------------------------------------------------------


def test_run_passes_on_an_interval_until_cancelled(record, stub, forge):
    _file(record)
    calls: list[int] = []
    build = _factory(stub)

    def counting(repository, token):
        calls.append(1)
        return build(repository, token)

    r2 = _file(record, "r2", minutes=1, channel="SR:RF:TAP:01:SP", value=20)

    async def drive() -> None:
        task = asyncio.create_task(
            changes.run(record, _settings(stub, forge), ENV, interval=0.01, forge_factory=counting)
        )
        for _ in range(300):
            await asyncio.sleep(0.01)
            if len(calls) >= 1 and len(_events(record)) >= 2:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(drive())
    assert len(calls) >= 1
    assert len(stub.repo.requests) == 2
    assert r2 in {e.body[c.REQUEST_ID_FIELD] for e in _events(record)}
