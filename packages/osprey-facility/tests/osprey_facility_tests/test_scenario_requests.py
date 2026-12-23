"""A scenario's requests, read from its source file and checked at build time.

A ``requests`` block is a list of ``{kind, title, text, sender, when, facts?,
origin?, thread?, outcome?}``. The build refuses an unknown kind, a decline
without a reason, an accepted, live or declined notice, and a time before the
request's own; each refusal is one ``value-invalid`` line naming the scenario
file and the path.
"""

from __future__ import annotations

import copy
from datetime import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.relative_time import RelativeTimestamp
from osprey_facility.scenario_requests import (
    OUTCOME_STATES,
    RequestMessage,
    RequestOutcome,
    parse_requests,
)
from osprey_facility.scenarios import REQUEST_KINDS, check_scenario_events
from osprey_facility.sources import load_sources

_REQUEST: dict[str, Any] = {
    "kind": "access",
    "title": "Write access to the RF setpoints",
    "text": "I need to scan the RF voltage during the study shift.",
    "sender": "alice",
    "when": {"days_ago": 2, "time": "09:15:00"},
    "facts": {"channel": "SR:RF:VOLT", "limit": 2.5, "urgent": False},
    "origin": "chip",
    "thread": [
        {"author": "bob", "when": {"days_ago": 2, "time": "10:00:00"}, "text": "Which shift?"},
        {"author": "alice", "when": {"days_ago": 1, "time": "08:00:00"}, "text": "Tuesday."},
    ],
    "outcome": {"state": "accepted", "by": "bob", "when": {"days_ago": 1, "time": "09:00:00"}},
}

_FILE = "simulation/scenarios/warm.yaml"


def _request(**changes: Any) -> dict[str, Any]:
    request = copy.deepcopy(_REQUEST)
    for key, value in changes.items():
        if value is None:
            request.pop(key, None)
        else:
            request[key] = value
    return request


def _line(*requests: Any) -> str:
    document = {"scenarios": [{"name": "warm", "requests": list(requests)}]}
    (error,) = check_scenario_events(document)
    assert error.kind == "value-invalid"
    return error.format_message()


def test_the_kinds_are_the_seven_request_kinds() -> None:
    assert REQUEST_KINDS == (
        "publish",
        "access",
        "machine_data",
        "environment",
        "problem",
        "agent",
        "notice",
    )
    assert OUTCOME_STATES == ("accepted", "live", "declined", "withdrawn")


def test_a_full_request_parses_with_its_thread_and_outcome() -> None:
    (request,) = parse_requests([_REQUEST])

    assert (request.kind, request.sender, request.origin) == ("access", "alice", "chip")
    assert request.when == RelativeTimestamp(days_ago=2, time=time(9, 15))
    assert request.facts == {"channel": "SR:RF:VOLT", "limit": 2.5, "urgent": False}
    assert request.thread[1] == RequestMessage(
        author="alice", when=RelativeTimestamp(days_ago=1, time=time(8, 0)), text="Tuesday."
    )
    assert request.outcome == RequestOutcome(
        state="accepted", by="bob", when=RelativeTimestamp(days_ago=1, time=time(9, 0))
    )


def test_a_bare_request_waits_with_nothing_optional() -> None:
    (request,) = parse_requests([_request(facts=None, origin=None, thread=None, outcome=None)])
    assert (request.facts, request.origin, request.thread, request.outcome) == ({}, None, (), None)


@pytest.mark.parametrize("kind", REQUEST_KINDS)
def test_every_kind_is_accepted(kind: str) -> None:
    outcome = {"state": "withdrawn", "by": "alice"}
    assert (
        check_scenario_events(
            {"scenarios": [{"name": "warm", "requests": [_request(kind=kind, outcome=outcome)]}]}
        )
        == []
    )


@pytest.mark.parametrize("state", ["live", "withdrawn"])
def test_an_outcome_without_a_time_or_reason_is_accepted(state: str) -> None:
    (request,) = parse_requests([_request(outcome={"state": state, "by": "bob"})])
    assert request.outcome == RequestOutcome(state=state, by="bob")


def test_a_declined_request_carries_its_reason() -> None:
    outcome = {"state": "declined", "by": "bob", "reason": "The study shift is full."}
    (request,) = parse_requests([_request(outcome=outcome)])
    assert request.outcome is not None and request.outcome.reason == "The study shift is full."


def test_an_unknown_kind_is_refused() -> None:
    line = _line(_request(kind="favour"))
    assert line.startswith(
        f"facility: value-invalid: scenario warm — {_FILE} `requests`[0].kind: must be one of"
    )
    assert "'favour'" in line


def test_a_decline_without_a_reason_is_refused() -> None:
    line = _line(_REQUEST, _request(outcome={"state": "declined", "by": "bob"}))
    assert f"{_FILE} `requests`[1].outcome.reason: a declined request states why" in line


@pytest.mark.parametrize("state", ["accepted", "live", "declined"])
def test_a_decided_notice_is_refused(state: str) -> None:
    outcome = {"state": state, "by": "bob", "reason": "Not now."}
    line = _line(_request(kind="notice", outcome=outcome))
    assert f"`requests`[0].outcome.state: a notice is never {state}" in line


def test_a_withdrawn_notice_is_accepted() -> None:
    (notice,) = parse_requests(
        [_request(kind="notice", outcome={"state": "withdrawn", "by": "bob"})]
    )
    assert notice.outcome is not None and notice.outcome.state == "withdrawn"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sender": None}, "`requests`[0]: missing keys ['sender']"),
        ({"subject": "x"}, "`requests`[0]: unknown keys ['subject']"),
        ({"title": "  "}, "`requests`[0].title: must be a non-empty string"),
        ({"when": {"days_ago": -1, "time": "09:00"}}, "`requests`[0].when.days_ago"),
        ({"when": {"days_ago": 1, "time": "25:00"}}, "`requests`[0].when.time"),
        ({"when": {"days_ago": 1, "time": "09:00+02:00"}}, "must not carry a timezone offset"),
        ({"facts": {"nested": {"a": 1}}}, "`requests`[0].facts.nested: must be a string"),
        ({"thread": [{"author": "bob", "text": "hi"}]}, "`requests`[0].thread[0]: missing keys"),
        pytest.param(
            {"outcome": {"state": "closed", "by": "bob"}},
            "`requests`[0].outcome.state: must be one of",
            id="an_unknown_outcome",
        ),
        pytest.param(
            {"outcome": {"state": "accepted"}},
            "`requests`[0].outcome: missing keys ['by']",
            id="an_outcome_without_its_login",
        ),
        pytest.param(
            {
                "thread": [
                    {
                        "author": "bob",
                        "when": {"days_ago": 2, "time": "09:00:00"},
                        "text": "Early.",
                    }
                ]
            },
            "`requests`[0].thread[0].when: lies before the request was filed",
            id="a_reply_before_the_filing",
        ),
        pytest.param(
            {
                "outcome": {
                    "state": "accepted",
                    "by": "bob",
                    "when": {"days_ago": 3, "time": "12:00:00"},
                }
            },
            "`requests`[0].outcome.when: lies before the request was filed",
            id="an_outcome_before_the_filing",
        ),
    ],
)
def test_a_malformed_item_is_refused(changes: dict[str, Any], message: str) -> None:
    assert message in _line(_request(**changes))


def test_a_block_that_is_not_a_list_is_refused() -> None:
    document = {"scenarios": [{"name": "warm", "requests": {"kind": "access"}}]}
    (error,) = check_scenario_events(document)
    assert "`requests`: must be a list of requests" in error.format_message()


def test_a_scenario_source_with_requests_loads(tmp_path: Path) -> None:
    """The source reader takes ``requests`` as a scenario key, not an unknown one."""
    path = tmp_path / _FILE
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump({"requests": [_REQUEST]}, sort_keys=False), encoding="utf-8")

    loaded = load_sources(tmp_path)

    assert [e.format_message() for e in loaded.errors] == []
    (scenario,) = loaded.sources.scenarios
    assert scenario["requests"] == [_REQUEST]
