"""The one table of which refusal offers which request (D13).

Pinned: every reason in the connectors' closed list is in the table, mapped to a
kind or explicitly to nothing; every reason whose phrase tells the person to retry,
and every write-authorization reason, offers nothing; the terminal-side limits
reason offers Machine data; and the facts and subject key each offered kind takes
from a refusal (D10).
"""

from __future__ import annotations

import pytest

from osprey.interfaces.web_terminal import tool_preview
from osprey.requests import origins
from osprey.requests import state as rs
from osprey_connectors.refusals import REASONS, refusal_phrase

# -- the table ------------------------------------------------------------------


@pytest.mark.parametrize("reason", REASONS)
def test_every_connectors_reason_is_in_the_table(reason):
    assert reason in origins.ORIGINS, f"{reason!r} is neither mapped nor marked as offering nothing"


def test_table_holds_no_reason_outside_the_closed_list_and_limits():
    assert set(origins.ORIGINS) == set(REASONS) | {origins.LIMITS_REASON}


def test_limits_reason_matches_the_terminal_spelling():
    assert origins.LIMITS_REASON == tool_preview.LIMITS_REASON


def test_every_mapped_kind_is_a_request_kind():
    for kind in origins.ORIGINS.values():
        assert kind is None or kind in rs.KINDS


@pytest.mark.parametrize("reason", [r for r in REASONS if "retry" in refusal_phrase(r).lower()])
def test_a_reason_that_says_retry_offers_nothing(reason):
    assert origins.ORIGINS[reason] is None
    assert origins.offer({"reason": reason, "phrase": refusal_phrase(reason)}, tool="t") is None


def test_the_retry_reasons_exist():
    # Guards the parametrize above from going vacuously green.
    retry = {r for r in REASONS if "retry" in refusal_phrase(r).lower()}
    assert {"target_unknown", "record_unavailable", "switching", "auth_unreadable"} <= retry


@pytest.mark.parametrize("reason", [r for r in REASONS if r.startswith("auth_")])
def test_write_authorization_reasons_offer_nothing(reason):
    assert origins.ORIGINS[reason] is None


@pytest.mark.parametrize(
    ("reason", "kind"),
    [
        ("readonly_run", rs.KIND_ACCESS),
        ("tier_never", rs.KIND_ACCESS),
        ("owner_unknown", rs.KIND_ACCESS),
        ("owner_unscheduled", None),
        ("limits_violation", rs.KIND_MACHINE_DATA),
    ],
)
def test_named_reasons(reason, kind):
    assert origins.ORIGINS[reason] == kind


# -- offers ---------------------------------------------------------------------


def test_a_tier_never_refusal_offers_write_access_on_the_login():
    """The same request the form and the agent file: the subject alone, no facts.

    The refused tool is no part of it: any write refused for the tier is lifted
    by the same change, and its id is no word a person reads.
    """
    refusal = {"reason": "tier_never", "phrase": refusal_phrase("tier_never")}
    for tool in ("mcp__controls__channel_write", "mcp__python__execute", None):
        assert origins.offer(refusal, tool=tool) == {
            "kind": rs.KIND_ACCESS,
            "facts": {},
            "subject_key": rs.SUBJECT_WRITE_ACCESS,
        }


def test_access_offer_takes_tool_and_reason():
    offer = origins.offer({"reason": "owner_unknown"}, tool="mcp__controls__channel_write")
    assert offer == {
        "kind": rs.KIND_ACCESS,
        "facts": {"tool": "mcp__controls__channel_write", "reason": "owner_unknown"},
        "subject_key": "mcp__controls__channel_write:owner_unknown",
    }


def test_access_offer_keys_differ_by_tool_and_by_reason():
    a = origins.offer({"reason": "owner_unknown"}, tool="a")
    b = origins.offer({"reason": "owner_unknown"}, tool="b")
    c = origins.offer({"reason": "readonly_run"}, tool="a")
    assert len({a["subject_key"], b["subject_key"], c["subject_key"]}) == 3


def test_access_offer_without_a_tool_keys_on_the_reason():
    offer = origins.offer({"reason": "readonly_run"}, tool=None)
    assert offer["kind"] == rs.KIND_ACCESS
    assert offer["facts"] == {"tool": None, "reason": "readonly_run"}
    assert offer["subject_key"] == "readonly_run"


def test_machine_data_offer_takes_channel_and_value():
    refusal = {
        "reason": "limits_violation",
        "phrase": "The channel limits refused ...",
        "violations": [
            {"channel": "SR:Q1", "attempted_value": 12.5, "violation_type": "MAX_EXCEEDED"},
        ],
    }
    offer = origins.offer(refusal, tool="mcp__controls__channel_write")
    assert offer == {
        "kind": rs.KIND_MACHINE_DATA,
        "facts": {
            "channel": "SR:Q1",
            "attempted_value": 12.5,
            "violation_type": "MAX_EXCEEDED",
        },
        "subject_key": "SR:Q1",
    }


def test_machine_data_offer_names_the_first_refused_channel():
    refusal = {
        "reason": "limits_violation",
        "violations": [
            {"channel": "A", "attempted_value": 1, "violation_type": "MAX_EXCEEDED"},
            {"channel": "B", "attempted_value": 2, "violation_type": "MIN_EXCEEDED"},
        ],
    }
    assert origins.offer(refusal, tool=None)["subject_key"] == "A"


@pytest.mark.parametrize("violations", [None, [], [{"channel": None}], "x", [["SR:Q1"]]])
def test_limits_refusal_without_a_channel_offers_nothing(violations):
    refusal = {"reason": "limits_violation", "phrase": "p"}
    if violations is not None:
        refusal["violations"] = violations
    assert origins.offer(refusal, tool="t") is None


@pytest.mark.parametrize("reason", [r for r in REASONS if origins.ORIGINS.get(r) is None])
def test_reasons_mapped_to_nothing_offer_none(reason):
    assert origins.offer({"reason": reason, "phrase": "p"}, tool="t") is None


@pytest.mark.parametrize("refusal", [{}, {"reason": "no_such_reason"}, {"reason": None}, None])
def test_unknown_or_missing_reason_offers_nothing(refusal):
    assert origins.offer(refusal, tool="t") is None


def test_offer_kind_reads_the_table():
    assert origins.offer_kind("tier_never") == rs.KIND_ACCESS
    assert origins.offer_kind("switching") is None
    assert origins.offer_kind("no_such_reason") is None


# -- an offer feeds checkability -------------------------------------------------


def _offered_request(offered: dict) -> rs.Request:
    """The open request a person files from *offered*, as the record folds it."""
    from datetime import UTC, datetime

    return rs.Request(
        id="sp:alice:e1",
        kind=offered["kind"],
        title="t",
        text="",
        sender="alice",
        filed_at=datetime(2026, 12, 1, tzinfo=UTC),
        origin="refusal",
        facts=offered["facts"],
        subject_key=offered["subject_key"],
        client_token=None,
        state=rs.STATE_OPEN,
        cause=None,
        closed_by=None,
        closed_at=None,
        close_text=None,
        thread=(),
        seeded=False,
    )


def test_offered_facts_are_named_as_checkable_reads_them():
    assert origins._VIOLATION_FIELDS == (
        rs.FACT_CHANNEL,
        rs.FACT_ASKED_VALUE,
        rs.FACT_VIOLATION,
    )
    offered = origins.offer({"reason": rs.ACCESS_TIER_NEVER}, tool="t")
    assert offered["subject_key"] == rs.SUBJECT_WRITE_ACCESS


@pytest.mark.parametrize("violation", sorted(rs.LIFTABLE_VIOLATIONS))
def test_a_liftable_limit_refusal_offers_a_start_checkable_request(violation):
    refusal = {
        "reason": origins.LIMITS_REASON,
        "violations": [{"channel": "SR:Q1", "attempted_value": 12.5, "violation_type": violation}],
    }
    offered = origins.offer(refusal, tool="mcp__controls__channel_write")
    assert rs.checkable(_offered_request(offered)) == rs.CHECK_START


@pytest.mark.parametrize(
    "item",
    [
        {"channel": "SR:Q1", "attempted_value": 12.5, "violation_type": "MAX_STEP_EXCEEDED"},
        {"channel": "SR:Q1", "attempted_value": 12.5, "violation_type": None},
        {"channel": "SR:Q1", "attempted_value": "12.5", "violation_type": "MAX_EXCEEDED"},
        {"channel": "SR:Q1", "violation_type": "MAX_EXCEEDED"},
    ],
    ids=["step-size", "no-violation-type", "text-value", "no-value"],
)
def test_a_limit_refusal_a_start_cannot_lift_offers_a_request_a_receiver_closes(item):
    refusal = {"reason": origins.LIMITS_REASON, "violations": [item]}
    offered = origins.offer(refusal, tool=None)
    assert offered is not None
    assert rs.checkable(_offered_request(offered)) is None


@pytest.mark.parametrize(
    ("reason", "expected"),
    [(rs.ACCESS_TIER_NEVER, rs.CHECK_START), ("readonly_run", None), ("owner_unknown", None)],
)
def test_only_a_tier_never_access_offer_is_start_checkable(reason, expected):
    offered = origins.offer({"reason": reason}, tool="mcp__controls__channel_write")
    assert offered["kind"] == rs.KIND_ACCESS
    assert rs.checkable(_offered_request(offered)) == expected
