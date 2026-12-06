"""What a start finds about the requests it checks (``osprey.requests.answered``)."""

from __future__ import annotations

from typing import Any

import pytest

from osprey.requests.answered import (
    FINDING_LIFTED,
    FINDING_STALE,
    Roster,
    start_findings,
)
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
    "SR:LOCKED": _entry("SR:LOCKED", 0, 100, writable=False),
}

ROSTER = Roster(
    tiers={"alice": "never", "bob": "allowed", "dana": "asked"},
    people=frozenset({"alice", "bob", "dana", "erin", "frank"}),
    signed_in=frozenset({"frank"}),
)


def _limit(value: Any = 7, violation: Any = "MAX_EXCEEDED", **fields: Any) -> Request:
    facts = {
        "channel": fields.pop("channel", CHANNEL),
        "attempted_value": value,
        "violation_type": violation,
    }
    data: dict[str, Any] = {
        "id": f"sp:alice:{fields.pop('entry', 'e1')}",
        "kind": "machine_data",
        "title": "Raise the quadrupole limit",
        "sender": "alice",
        "filed_at": "2026-12-01T09:00:00+00:00",
        "origin": "limits",
        "facts": facts,
        "subject_key": facts["channel"],
        "state": "open",
        "seeded": False,
    }
    data.update(fields)
    return request_from_json(data)


def _access(sender: str = "bob", subject: str = "write_access", **fields: Any) -> Request:
    data: dict[str, Any] = {
        "id": f"sp:{sender}:{fields.pop('entry', 'a1')}",
        "kind": "access",
        "title": "Write access",
        "sender": sender,
        "filed_at": "2026-12-01T09:00:00+00:00",
        "origin": "chip",
        "facts": {},
        "subject_key": subject,
        "state": "open",
        "seeded": False,
    }
    data.update(fields)
    return request_from_json(data)


def _found(*requests: Request, limits: Any = LIMITS, roster: Any = ROSTER) -> list[tuple]:
    return [
        (f.request.id, f.outcome, f.text)
        for f in start_findings(requests, limits=limits, roster=roster)
    ]


# ---------------------------------------------------------------------------
# Machine data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "violation", ["MIN_EXCEEDED", "MAX_EXCEEDED", "UNLISTED_CHANNEL", "READ_ONLY_CHANNEL"]
)
def test_a_limit_refusal_closes_lifted_once_the_built_limits_admit_the_value(
    violation: str,
) -> None:
    assert _found(_limit(7, violation)) == [
        ("sp:alice:e1", FINDING_LIFTED, f"the limits now admit 7 on {CHANNEL}")
    ]


@pytest.mark.parametrize("value", [-5, 10, 10.0])
def test_the_bounds_are_inclusive(value: Any) -> None:
    assert [outcome for _, outcome, _ in _found(_limit(value))] == [FINDING_LIFTED]


@pytest.mark.parametrize("value", [10.5, 11, -5.01])
def test_a_value_outside_the_bounds_stays_open(value: Any) -> None:
    assert _found(_limit(value)) == []


def test_a_float_bound_is_read() -> None:
    assert len(_found(_limit(2.5, channel=OTHER))) == 1


def test_a_missing_bound_does_not_exclude_the_value() -> None:
    assert len(_found(_limit(-1000, channel="SR:ONLY:MAX"))) == 1


def test_a_channel_still_read_only_stays_open() -> None:
    assert _found(_limit(5, "READ_ONLY_CHANNEL", channel="SR:LOCKED")) == []


def test_an_unlisted_channel_stays_open_and_is_never_stale_while_absent() -> None:
    # Absent until its change is built: still checkable, nothing written.
    assert _found(_limit(5, "UNLISTED_CHANNEL", channel="SR:NOT:LISTED")) == []


@pytest.mark.parametrize(
    "violation",
    ["MAX_STEP_EXCEEDED", "STEP_CHECK_FAILED", "LIMITS_DATABASE_UNAVAILABLE", "NEW", None],
)
def test_a_refusal_the_bounds_did_not_cause_stays_open_when_the_value_is_admitted(
    violation: Any,
) -> None:
    assert _found(_limit(7, violation)) == []


def test_a_value_admitted_at_filing_never_closes_lifted() -> None:
    # Filing classified it with nothing liftable, so it carries no violation.
    request = _limit(7, None)
    assert _found(request) == []


@pytest.mark.parametrize("value", ["7", None, True, float("nan"), [7]])
def test_a_request_without_a_numeric_value_stays_open(value: Any) -> None:
    assert _found(_limit(value)) == []


def test_no_limits_file_leaves_every_limit_thread_open() -> None:
    assert _found(_limit(7), limits=None) == []


def test_several_requests_keep_their_order() -> None:
    requests = [_limit(9, entry="e1"), _limit(99, entry="e2"), _limit(1.0, entry="e3")]
    assert [rid for rid, _, _ in _found(*requests)] == ["sp:alice:e1", "sp:alice:e3"]


# ---------------------------------------------------------------------------
# Access
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sender", ["bob", "dana"])
def test_a_tier_never_thread_closes_lifted_once_the_built_tier_writes(sender: str) -> None:
    assert _found(_access(sender)) == [
        (f"sp:{sender}:a1", FINDING_LIFTED, f"login {sender} may now write")
    ]


def test_a_tier_never_thread_closes_without_a_limits_file() -> None:
    assert [outcome for _, outcome, _ in _found(_access("bob"), limits=None)] == [FINDING_LIFTED]


def test_a_sender_still_at_never_stays_open() -> None:
    assert _found(_access("alice")) == []


def test_a_sender_off_the_roster_is_marked_stale() -> None:
    assert _found(_access("gina")) == [("sp:gina:a1", FINDING_STALE, "gina is not on the roster")]


def test_a_sender_whose_tier_a_sign_in_decides_is_marked_stale() -> None:
    assert _found(_access("frank")) == [
        ("sp:frank:a1", FINDING_STALE, "the tier of frank is decided at sign-in")
    ]


def test_a_sender_on_the_roster_whose_render_could_not_be_read_stays_checkable() -> None:
    # erin is on the roster but absent from the tier map: no guess, no stale.
    assert _found(_access("erin")) == []


def test_a_login_the_build_tiers_but_the_roster_does_not_name_is_never_stale() -> None:
    roster = Roster(tiers={"builder": "never"}, people=frozenset(), signed_in=frozenset())
    assert _found(_access("builder"), roster=roster) == []


def test_an_unreadable_roster_leaves_access_threads_open() -> None:
    assert _found(_access("gina"), roster=None) == []


def test_a_readonly_run_access_thread_stays_open() -> None:
    assert _found(_access("bob", subject="mcp__python__execute:readonly_run")) == []


# ---------------------------------------------------------------------------
# What is never checked
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "request_",
    [
        _limit(7, state="closed", cause="declined"),
        _access("bob", state="closed", cause="withdrawn"),
        _limit(7, seeded=True, state="closed", cause="closed"),
        _limit(7, stale="the channel left the facility"),
        _access("gina", stale="gina is not on the roster"),
    ],
    ids=["closed-limit", "closed-access", "closed-seeded", "stale", "stale-access"],
)
def test_a_closed_or_stale_thread_is_left_alone(request_: Request) -> None:
    assert _found(request_) == []


def test_an_open_seeded_thread_is_checked_as_a_filed_one() -> None:
    assert _found(_limit(7, seeded=True), _access("bob", seeded=True)) == [
        ("sp:alice:e1", FINDING_LIFTED, f"the limits now admit 7 on {CHANNEL}"),
        ("sp:bob:a1", FINDING_LIFTED, "login bob may now write"),
    ]


@pytest.mark.parametrize("kind", ["problem", "environment", "publish", "agent"])
def test_other_kinds_are_left_alone(kind: str) -> None:
    assert _found(_limit(7, kind=kind)) == []
