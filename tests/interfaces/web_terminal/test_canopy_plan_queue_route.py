"""A screen's press that queues a plan, answered by the terminal hosting the viewer.

The terminal judges the press (`tests/integrations/canopy/test_plan_queue.py`
pins the judgement), sends it to the bridge of the lane serving its control
target, relays the bridge's answer and records the press. These tests pin the
route: what leaves the terminal, what comes back, and what is recorded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from osprey.integrations.canopy import plan_queue, value_sets
from osprey.integrations.canopy.plan_queue import Admitted, PressRefused
from osprey.interfaces.web_terminal.routes import proxy
from osprey.interfaces.web_terminal.routes.proxy import _PANEL_STATE_MAP
from osprey.profiles.sidecar_panels import CANOPY_PANEL_ID

from ._proxy_fakes import panel_app

VIEWER = "http://127.0.0.1:9999"
BRIDGE = "http://bridge:8000"
ROUTE = "/panel/canopy/plans/queue"

PRESS = {
    "plan": "scan",
    "args": {"n": 3},
    "origin": {"screen": "s", "rev": "r1"},
    "binding": "va@4",
}

QUEUED = {"run_id": "abc123", "item": {"item_uid": "u1"}, "armed": False}


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What the terminal decides and records, settable by a test."""
    now: dict[str, Any] = {
        "admit": Admitted(
            target="va", lane="bluesky", bridge_url=BRIDGE, launch_token="tok", position="allowed"
        ),
        "records": [],
        "stored": True,
        "lane": ("bluesky", BRIDGE),
    }

    def admit(press, session_keys):  # noqa: ARG001
        now["keys"] = list(session_keys())
        if isinstance(now["admit"], Exception):
            raise now["admit"]
        return now["admit"]

    def file_record(decision, reason, press, **facts):  # noqa: ARG001
        now["records"].append((decision, reason, facts))
        return now["stored"]

    monkeypatch.setattr(plan_queue, "admit", admit)
    monkeypatch.setattr(plan_queue, "file_record", file_record)
    monkeypatch.setattr(plan_queue, "serving_lane", lambda target: now["lane"])
    monkeypatch.setattr(proxy, "acting_identity", lambda: "alice-b")
    monkeypatch.setattr(proxy, "served_target", lambda: "va")
    return now


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host):  # noqa: ARG001
    monkeypatch.setattr(value_sets, "_repo_root", lambda: tmp_path)
    workspace = tmp_path / "_agent_data"
    workspace.mkdir()
    for app, test_client in panel_app(workspace, []):
        setattr(app.state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], VIEWER)
        test_client.upstream = _upstream(app)
        yield test_client


def _upstream(app):
    """The bridge and the viewer's server behind one client, every request recorded."""

    async def fake_request(*, method, url, headers, content, follow_redirects=True, timeout=None):  # noqa: ARG001
        if isinstance(mock.reply, Exception):
            raise mock.reply
        if url.startswith(BRIDGE):
            return mock.reply or httpx.Response(200, json=QUEUED)
        return httpx.Response(200, json={"apiUrl": "api"})

    mock = AsyncMock(side_effect=fake_request)
    mock.reply = None
    app.state.proxy_client.request = mock
    return mock


def _bridge_calls(client) -> list[dict[str, Any]]:
    return [
        call.kwargs
        for call in client.upstream.await_args_list
        if call.kwargs["url"].startswith(BRIDGE)
    ]


def test_an_admitted_press_is_queued_on_the_lanes_bridge(client) -> None:
    resp = client.post(ROUTE, json={**PRESS, "confirmed": True})

    assert resp.status_code == 200, resp.text
    assert resp.json() == QUEUED
    (call,) = _bridge_calls(client)
    assert call["method"] == "POST"
    assert call["url"] == f"{BRIDGE}/queue/plans"
    # The bridge is sent the plan, its arguments and the confirmation: never
    # the screen's own fields.
    assert json.loads(call["content"]) == {"plan": "scan", "args": {"n": 3}, "confirmed": True}
    sent = {name.lower(): value for name, value in call["headers"].items()}
    assert sent["x-launch-token"] == "tok"
    assert sent["x-osprey-owner"] == "alice-b"
    assert call["follow_redirects"] is False


def test_the_attempt_is_recorded_before_the_press_leaves_and_the_outcome_after(
    client, host
) -> None:
    client.post(ROUTE, json=PRESS)

    reasons = [(decision, reason) for decision, reason, _ in host["records"]]
    assert reasons == [
        ("allowed", plan_queue.REASON_PLAN_QUEUE_ATTEMPT),
        ("allowed", plan_queue.REASON_PLAN_QUEUED),
    ]
    facts = host["records"][-1][2]
    assert facts["owner"] == "alice-b"
    assert facts["lane"] == "bluesky"
    assert facts["position"] == "allowed"
    assert facts["run_id"] == "abc123"


def test_a_press_that_cannot_be_recorded_is_not_sent(client, host) -> None:
    host["stored"] = False

    resp = client.post(ROUTE, json=PRESS)

    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "audit_unavailable"
    assert _bridge_calls(client) == []


def test_a_refused_press_never_reaches_a_bridge_and_is_recorded(client, host) -> None:
    host["admit"] = PressRefused(403, "switch_off", "Nothing was queued. Writes are off.")

    resp = client.post(ROUTE, json=PRESS)

    assert resp.status_code == 403
    assert resp.json() == {
        "detail": {"code": "switch_off", "detail": "Nothing was queued. Writes are off."}
    }
    assert _bridge_calls(client) == []
    assert [(d, r) for d, r, _ in host["records"]] == [("refused", "switch_off")]


def test_a_refusal_of_the_bridge_is_relayed_as_it_came_and_recorded(client, host) -> None:
    refusal = {
        "detail": {
            "code": "confirmation_required",
            "detail": "The queue is running. Confirm the request to add it.",
            "retryable": False,
            "manager_state": "executing_queue",
        }
    }
    client.upstream.reply = httpx.Response(409, json=refusal)

    resp = client.post(ROUTE, json=PRESS)

    assert resp.status_code == 409
    assert resp.json() == refusal
    assert [(d, r) for d, r, _ in host["records"]] == [
        ("allowed", plan_queue.REASON_PLAN_QUEUE_ATTEMPT),
        ("refused", "confirmation_required"),
    ]


def test_an_answer_with_no_sentence_is_given_one(client, host) -> None:  # noqa: ARG001
    client.upstream.reply = httpx.Response(422, json={"detail": [{"loc": ["body", "plan"]}]})

    resp = client.post(ROUTE, json=PRESS)

    assert resp.status_code == 422
    assert resp.json()["detail"]["detail"].strip()


def test_a_bridge_that_does_not_answer_says_the_outcome_is_not_known(client, host) -> None:
    client.upstream.reply = httpx.ConnectError("refused")

    resp = client.post(ROUTE, json=PRESS)

    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert detail["code"] == plan_queue.REASON_BRIDGE_UNREACHABLE
    assert "may or may not" in detail["detail"]
    assert host["records"][-1][:2] == ("refused", plan_queue.REASON_BRIDGE_UNREACHABLE)


def test_a_terminal_without_a_launch_token_sends_none(client, host) -> None:
    host["admit"] = Admitted(
        target="va", lane="bluesky", bridge_url=BRIDGE, launch_token=None, position="allowed"
    )

    client.post(ROUTE, json=PRESS)

    (call,) = _bridge_calls(client)
    assert "x-launch-token" not in {name.lower() for name in call["headers"]}


def test_a_launch_token_the_browser_sends_is_never_forwarded(client, host) -> None:
    host["admit"] = Admitted(
        target="va", lane="bluesky", bridge_url=BRIDGE, launch_token=None, position="allowed"
    )

    client.post(
        ROUTE, json=PRESS, headers={"X-Launch-Token": "forged", "X-Osprey-Owner": "mallory"}
    )

    (call,) = _bridge_calls(client)
    sent = [(name.lower(), value) for name, value in call["headers"].items()]
    assert "x-launch-token" not in dict(sent)
    assert [value for name, value in sent if name == "x-osprey-owner"] == ["alice-b"]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"not json", id="not-json"),
        pytest.param(b'{"plan": "scan", "binding": "va@4", "confirmed": "true"}', id="text-true"),
        pytest.param(b'{"plan": "scan", "binding": "va@4", "args": {"x": NaN}}', id="nan"),
    ],
)
def test_a_body_that_is_no_press_is_refused_unjudged(client, host, body: bytes) -> None:
    resp = client.post(ROUTE, content=body, headers={"content-type": "application/json"})

    assert resp.status_code == 422
    assert isinstance(resp.json()["detail"]["detail"], str)
    assert "keys" not in host
    assert _bridge_calls(client) == []


def test_an_oversized_press_is_refused_unread(client, host) -> None:
    big = json.dumps({**PRESS, "args": {"blob": "x" * proxy.PLAN_PRESS_MAX_BODY_BYTES}})

    resp = client.post(ROUTE, content=big, headers={"content-type": "application/json"})

    assert resp.status_code == 413
    assert "keys" not in host


def test_a_terminal_without_the_viewer_queues_nothing(client, host) -> None:
    setattr(client.app.state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], None)

    resp = client.post(ROUTE, json=PRESS)

    assert resp.status_code == 404
    assert "keys" not in host
    assert _bridge_calls(client) == []


def test_the_viewers_config_names_the_route_while_a_lane_serves_the_target(client, host) -> None:
    assert client.get("/panel/canopy/config.json").json()["plans"] == {"path": "plans/queue"}

    host["lane"] = None

    assert "plans" not in client.get("/panel/canopy/config.json").json()
