"""A screen's plan press, judged by the terminal: who may, and on which lane."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from osprey.integrations.canopy import AUDIT_SURFACE, plan_queue
from osprey.integrations.canopy.plan_queue import PressRefused
from osprey.runtime import session
from osprey.runtime.session_outcomes import (
    REASON_APPROVAL_MISSING,
    REASON_AUDIT_UNAVAILABLE,
    REASON_CONTEXT_UNAVAILABLE,
    REASON_SWITCHING,
)
from osprey_connectors.posture_store import WriteVerdict

PRESS = {
    "plan": "scan",
    "args": {"n": 3},
    "origin": {"screen": "s", "rev": "r1"},
    "binding": "va@4",
}


@pytest.fixture
def deployment(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A deployment on ``va@4`` with writes allowed and one lane serving it."""
    now: dict[str, Any] = {
        "record": SimpleNamespace(target="va", generation=4),
        "verdict": WriteVerdict(
            allowed=True, reason=None, target="va", kind=None, position="allowed"
        ),
        "blocking": (),
        "bridges": {"bluesky": "http://bridge:8000"},
        "keys": [],
    }
    monkeypatch.setattr(session, "_read_record", lambda: now["record"])

    def verdict(target: str, session_keys=None) -> WriteVerdict:  # noqa: ARG001
        now["keys"] = list(session_keys()) if session_keys is not None else None
        return now["verdict"]

    monkeypatch.setattr(session, "_verdict", verdict)
    monkeypatch.setattr(
        "osprey_connectors.control_context.blocking_pids", lambda *a, **k: now["blocking"]
    )
    monkeypatch.setattr("osprey_connectors.control_context.live_reports", lambda: ())
    monkeypatch.setattr(plan_queue, "bridges_for_target", lambda target: dict(now["bridges"]))
    monkeypatch.setattr(plan_queue, "resolve_launch_token", lambda lane: f"token-of-{lane}")
    return now


def _admit(**overrides: Any) -> plan_queue.Admitted:
    return plan_queue.admit(plan_queue.parse_press({**PRESS, **overrides}), lambda: ["key-1"])


def test_a_press_on_the_current_binding_goes_to_the_lane_of_its_target(deployment) -> None:
    admitted = _admit()

    assert admitted.target == "va"
    assert admitted.lane == "bluesky"
    assert admitted.bridge_url == "http://bridge:8000"
    assert admitted.launch_token == "token-of-bluesky"
    assert admitted.position == "allowed"
    # Judged under the sessions the terminal runs.
    assert deployment["keys"] == ["key-1"]


@pytest.mark.parametrize("binding", ["va@3", "live@4", "fallback"])
def test_a_press_composed_against_another_binding_is_refused(deployment, binding: str) -> None:
    with pytest.raises(PressRefused) as refused:
        _admit(binding=binding)

    assert refused.value.status == 409
    assert refused.value.reason == REASON_SWITCHING
    # Refused before the write state was read at all.
    assert deployment["keys"] == []


def test_a_terminal_without_a_record_queues_nothing(deployment) -> None:
    deployment["record"] = None

    with pytest.raises(PressRefused) as refused:
        _admit()

    assert refused.value.status == 503
    assert refused.value.reason == REASON_CONTEXT_UNAVAILABLE


def test_a_write_state_that_refuses_writes_refuses_the_press_in_its_words(deployment) -> None:
    deployment["verdict"] = WriteVerdict(
        allowed=False, reason="switch_off", target="va", kind="simulator"
    )

    with pytest.raises(PressRefused) as refused:
        _admit(confirmed=True)

    assert refused.value.status == 403
    assert refused.value.reason == "switch_off"
    assert "Writes are off" in refused.value.detail
    assert "Nothing was queued" in refused.value.detail


def test_at_asked_a_press_needs_a_confirmation(deployment) -> None:
    deployment["verdict"] = WriteVerdict(
        allowed=True, reason=None, target="va", kind=None, position="asked"
    )

    with pytest.raises(PressRefused) as refused:
        _admit()

    assert refused.value.status == 409
    assert refused.value.reason == REASON_APPROVAL_MISSING
    assert "confirmation" in refused.value.detail
    assert _admit(confirmed=True).position == "asked"


def test_a_switch_still_under_way_refuses_the_press(deployment) -> None:
    deployment["blocking"] = (4242,)

    with pytest.raises(PressRefused) as refused:
        _admit()

    assert refused.value.status == 409
    assert refused.value.reason == REASON_SWITCHING


@pytest.mark.parametrize(
    "bridges",
    [
        pytest.param({}, id="no-lane"),
        pytest.param({"bluesky_va": "http://a", "bluesky_live": "http://b"}, id="two-lanes"),
    ],
)
def test_a_press_never_chooses_between_queues(deployment, bridges: dict[str, str]) -> None:
    deployment["bridges"] = bridges

    with pytest.raises(PressRefused) as refused:
        _admit()

    assert refused.value.status == 409
    assert refused.value.reason == plan_queue.REASON_NO_LANE
    assert plan_queue.serving_lane("va") is None


def test_lanes_that_cannot_be_read_serve_no_press(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable(target: str):  # noqa: ARG001
        raise OSError("no config")

    monkeypatch.setattr(plan_queue, "bridges_for_target", unreadable)

    assert plan_queue.serving_lane("va") is None


@pytest.mark.parametrize(
    "body",
    [
        pytest.param([], id="not-an-object"),
        pytest.param({**PRESS, "plan": ""}, id="no-plan"),
        pytest.param({**PRESS, "plan": 7}, id="plan-not-text"),
        pytest.param({**PRESS, "args": [1, 2]}, id="args-not-named"),
        pytest.param({**PRESS, "origin": "screen"}, id="origin-not-an-object"),
        pytest.param({k: v for k, v in PRESS.items() if k != "binding"}, id="no-binding"),
        pytest.param({**PRESS, "confirmed": "true"}, id="confirmed-as-text"),
        pytest.param({**PRESS, "confirmed": 1}, id="confirmed-as-number"),
        pytest.param({**PRESS, "confirm": True}, id="a-field-it-does-not-know"),
    ],
)
def test_a_body_that_is_no_press_is_refused(body: object) -> None:
    with pytest.raises(PressRefused) as refused:
        plan_queue.parse_press(body)

    assert refused.value.status == 422
    assert refused.value.reason == plan_queue.REASON_BAD_REQUEST


def test_a_press_without_arguments_or_screen_is_a_press() -> None:
    press = plan_queue.parse_press({"plan": "scan", "binding": "va@4"})

    assert press.args == {}
    assert press.origin is None
    assert press.confirmed is False


def test_the_record_names_the_press_and_never_its_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    filed: list[dict[str, Any]] = []

    def record(**fields: Any) -> str:
        filed.append(fields)
        return "entry-1"

    monkeypatch.setattr("osprey.audit.writer.record", record)
    press = plan_queue.parse_press(
        {**PRESS, "args": {"secret_looking": "do not record me"}, "confirmed": True}
    )

    stored = plan_queue.file_record(
        plan_queue.DECISION_ALLOWED,
        plan_queue.REASON_PLAN_QUEUED,
        press,
        owner="alice-b",
        sessions=["key-2", "key-1"],
        lane="bluesky",
        position="asked",
        run_id="abc123",
    )

    assert stored is True
    (fields,) = filed
    assert fields["surface"] == AUDIT_SURFACE
    assert fields["subject"] == plan_queue.SUBJECT
    assert fields["decision"] == "allowed"
    assert fields["reason"] == plan_queue.REASON_PLAN_QUEUED
    assert fields["on_behalf_of"] == "alice-b"
    assert fields["detail"] == (
        "plan=scan screen=s rev=r1 lane=bluesky position=asked confirmed=yes "
        "sessions=key-2,key-1 run=abc123"
    )
    assert "do not record me" not in str(fields)


def test_a_press_that_cannot_be_recorded_is_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("osprey.audit.writer.record", lambda **fields: None)

    with pytest.raises(PressRefused) as refused:
        plan_queue.attempt_record(plan_queue.parse_press(PRESS), owner=None)

    assert refused.value.status == 503
    assert refused.value.reason == REASON_AUDIT_UNAVAILABLE


def test_a_record_that_raises_is_a_record_not_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(**fields: Any):
        raise RuntimeError("ledger gone")

    monkeypatch.setattr("osprey.audit.writer.record", broken)

    assert (
        plan_queue.file_record("refused", "switch_off", plan_queue.parse_press(PRESS), owner=None)
        is False
    )
