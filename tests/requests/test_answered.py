"""Which Machine data requests the built limits now admit (``osprey.requests.answered``)."""

from __future__ import annotations

from typing import Any

import pytest

from osprey.requests.answered import admitted_requests
from osprey.requests.state import Request
from osprey.requests.submit import request_from_json
from osprey_connectors.control_system import ChannelLimitsConfig

CHANNEL = "SR:C01:QF:SP"
OTHER = "SR:C02:QF:SP"


def _entry(channel: str, low: float | None, high: float | None, *, writable: bool = True) -> Any:
    return ChannelLimitsConfig(
        channel_address=channel, min_value=low, max_value=high, writable=writable
    )


LIMITS = {
    CHANNEL: _entry(CHANNEL, -5, 10),
    OTHER: _entry(OTHER, 0.0, 2.5),
    "SR:ONLY:MAX": _entry("SR:ONLY:MAX", None, 3),
    "SR:ONLY:MIN": _entry("SR:ONLY:MIN", 0, None),
    "SR:LOCKED": _entry("SR:LOCKED", 0, 100, writable=False),
}


def _request(value: Any = 10, **fields: Any) -> Request:
    data: dict[str, Any] = {
        "id": f"sp:alice:{fields.pop('entry', 'e1')}",
        "kind": "machine_data",
        "title": "Raise the quadrupole limit",
        "sender": "alice",
        "filed_at": "2026-12-01T09:00:00+00:00",
        "origin": "agent",
        "facts": {"attempted_value": value},
        "subject_key": CHANNEL,
        "state": "waiting",
        "seeded": False,
    }
    data.update(fields)
    return request_from_json(data)


def _ids(limits: Any, *requests: Request) -> list[str]:
    return [a.request.id for a in admitted_requests(limits, requests)]


def test_a_value_inside_the_bounds_is_admitted_with_its_channel_and_value() -> None:
    (admitted,) = admitted_requests(LIMITS, [_request(7)])
    assert admitted.channel == CHANNEL
    assert admitted.value == 7
    assert admitted.request.id == "sp:alice:e1"


@pytest.mark.parametrize("value", [-5, 10, 10.0, "10", " -5 "])
def test_the_bounds_are_inclusive(value: Any) -> None:
    assert _ids(LIMITS, _request(value)) == ["sp:alice:e1"]


@pytest.mark.parametrize("value", [10.5, 11, -5.01, "12"])
def test_a_value_outside_the_bounds_is_not_admitted(value: Any) -> None:
    assert _ids(LIMITS, _request(value)) == []


def test_a_float_bound_is_read() -> None:
    assert _ids(LIMITS, _request(2.5, subject_key=OTHER)) == ["sp:alice:e1"]


@pytest.mark.parametrize(
    ("state", "admitted"),
    [
        ("waiting", True),
        ("accepted", True),
        ("live", False),
        ("declined", False),
        ("withdrawn", False),
        ("closed", False),
    ],
)
def test_only_waiting_and_accepted_requests_are_answered(state: str, admitted: bool) -> None:
    assert bool(_ids(LIMITS, _request(5, state=state))) is admitted


def test_a_seeded_request_is_left_alone() -> None:
    assert _ids(LIMITS, _request(5, seeded=True)) == []


@pytest.mark.parametrize("kind", ["access", "problem", "environment", "notice"])
def test_only_machine_data_requests_are_answered(kind: str) -> None:
    assert _ids(LIMITS, _request(5, kind=kind)) == []


def test_a_request_without_a_channel_is_left_alone() -> None:
    assert _ids(LIMITS, _request(5, subject_key=None)) == []


@pytest.mark.parametrize("value", ["high", None, True, float("nan"), "inf", [5]])
def test_a_request_without_a_numeric_value_is_left_alone(value: Any) -> None:
    assert _ids(LIMITS, _request(value)) == []


def test_a_request_without_the_fact_is_left_alone() -> None:
    assert _ids(LIMITS, _request(5, facts={})) == []


@pytest.mark.parametrize(
    "channel",
    ["SR:ONLY:MAX", "SR:ONLY:MIN", "SR:LOCKED", "SR:NOT:LISTED"],
    ids=["max-only", "min-only", "not-writable", "unlisted"],
)
def test_an_entry_that_does_not_state_admitting_bounds_admits_nothing(channel: str) -> None:
    assert _ids(LIMITS, _request(1, subject_key=channel)) == []


def test_several_requests_keep_their_order() -> None:
    requests = [
        _request(9, entry="e1"),
        _request(99, entry="e2"),
        _request(1.0, entry="e3", subject_key=OTHER, state="accepted"),
    ]
    assert _ids(LIMITS, *requests) == ["sp:alice:e1", "sp:alice:e3"]


def test_no_limits_admit_nothing() -> None:
    assert _ids({}, _request(5)) == []
