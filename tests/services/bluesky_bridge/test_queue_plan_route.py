"""`POST /queue/plans`: a named plan and its arguments, queued without the draft.

The route shares the enqueue of `POST /queue/items` (`test_queue_routes.py`
pins that one in depth), so these tests pin what differs: the request names
the plan itself, the shared draft is neither read nor changed, a name the lane
does not hold is refused, and an add into a queue that runs by itself needs
the caller's stated confirmation besides the launch token.
"""

from __future__ import annotations

from typing import Any

import pytest
from bluesky_queueserver_api.comm_base import RequestFailedError, RequestTimeoutError
from fastapi.testclient import TestClient

from osprey.services.bluesky_bridge import app as app_module
from osprey.services.bluesky_bridge import draft
from osprey.services.bluesky_bridge import queue_backend as qb
from osprey.services.bluesky_bridge.app import app
from osprey.services.bluesky_bridge.queue_backend import QueueBackend
from tests._control_system import IN_PROCESS
from tests.services.bluesky_bridge._queue_fakes import FakeManager, install_backend, status_doc

_TOKEN_ENV = "BLUESKY_LAUNCH_TOKEN"
_TOKEN = "s3cr3t"
_ARMED = {"X-Launch-Token": _TOKEN}

_GRID_SCAN_ARGS: dict[str, Any] = {
    "readbacks": ["BPM1"],
    "axes": [{"setpoint": "COR1", "start": 0.0, "stop": 1.0, "num_points": 3}],
}
_GRID_SCAN_RESOLVED: dict[str, Any] = {**_GRID_SCAN_ARGS, "snake_axes": False}

_ADDED = {"success": True, "item": {"item_uid": "u1"}}


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _press(client: TestClient, **overrides: Any):
    body = {"plan": "grid_scan", "args": _GRID_SCAN_ARGS, **overrides.pop("body", {})}
    return client.post("/queue/plans", json=body, **overrides)


def test_a_named_plan_is_queued_with_its_resolved_arguments(client: TestClient, connector) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), item_add=_ADDED)
    install_backend(manager)

    resp = _press(client)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["item"] == {"item_uid": "u1"}
    assert body["armed"] is False
    (add_kwargs,) = manager.kwargs_for("item_add")
    assert add_kwargs["item"]["name"] == "grid_scan"
    assert add_kwargs["item"]["kwargs"] == _GRID_SCAN_RESOLVED
    assert add_kwargs["item"]["meta"][qb.RUN_ID_META_KEY] == body["run_id"]
    # Never the queue's start: the item waits for one.
    assert "queue_start" not in manager.method_names()


def test_the_shared_draft_is_neither_read_nor_changed(client: TestClient, connector) -> None:
    connector("virtual_accelerator")
    install_backend(FakeManager(status=status_doc(), item_add=_ADDED))
    revision = client.patch(
        "/draft",
        json={
            "plan_name": "grid_scan",
            "plan_args_patch": {**_GRID_SCAN_ARGS, "snake_axes": True},
            "client_id": "someone-else",
        },
    ).json()["revision"]
    before = client.get("/draft").json()

    resp = _press(client)

    assert resp.status_code == 200, resp.text
    assert client.get("/draft").json() == before
    assert draft._launching == set()
    assert draft._last_launched_revision == 0
    # The draft still queues at its own revision afterwards.
    assert client.post("/queue/items", json={"draft_revision": revision}).status_code == 200


def test_a_plan_the_lane_does_not_hold_is_refused(client: TestClient, connector) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), item_add=_ADDED)
    install_backend(manager)

    resp = _press(client, body={"plan": "no_such_plan"})

    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_INVALID_ITEM
    assert "no_such_plan" in detail["detail"]
    assert "item_add" not in manager.method_names()


def test_an_external_worker_lane_leaves_the_name_to_its_manager(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), item_add=_ADDED)
    app_module.set_queue_backend(QueueBackend(manager, external_worker=True))

    resp = _press(client, body={"plan": "a_plan_of_that_manager", "args": {"n": 3}})

    assert resp.status_code == 200, resp.text
    (add_kwargs,) = manager.kwargs_for("item_add")
    assert add_kwargs["item"]["name"] == "a_plan_of_that_manager"
    assert add_kwargs["item"]["kwargs"] == {"n": 3}


def test_arguments_the_plan_refuses_are_refused(client: TestClient, connector) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), item_add=_ADDED)
    install_backend(manager)

    resp = _press(client, body={"args": {"readbacks": ["BPM1"], "axes": "not-a-list"}})

    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == qb.REASON_INVALID_ITEM
    assert "item_add" not in manager.method_names()


@pytest.mark.parametrize(
    "status",
    [
        pytest.param(status_doc(manager_state="executing_queue"), id="running"),
        pytest.param(status_doc(queue_autostart_enabled=True), id="autostart"),
    ],
)
def test_a_queue_that_runs_by_itself_takes_no_unconfirmed_press(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch, status: dict[str, Any]
) -> None:
    """The launch token alone is not the operator's word: the press says it."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(status=status, item_add=_ADDED)
    install_backend(manager)

    resp = _press(client, headers=_ARMED)

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_CONFIRMATION_REQUIRED
    assert detail["retryable"] is False
    assert detail["manager_state"] == status["manager_state"]
    assert "item_add" not in manager.method_names()


def test_a_confirmed_press_with_the_launch_token_joins_a_running_queue(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(manager_state="executing_queue"), item_add=_ADDED)
    install_backend(manager)

    resp = _press(client, body={"confirmed": True}, headers=_ARMED)

    assert resp.status_code == 200, resp.text
    assert resp.json()["armed"] is True
    assert len(manager.kwargs_for("item_add")) == 1
    # Token and confirmation both given: no re-check after the add.
    assert manager.kwargs_for("status") == [{"reload": False}, {"reload": True}]


def test_confirmation_does_not_stand_in_for_the_launch_token(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(manager_state="executing_queue"), item_add=_ADDED)
    install_backend(manager)

    resp = _press(client, body={"confirmed": True})

    assert resp.status_code == 403
    assert resp.json()["detail"]["code"] == "launch_token_invalid"
    assert "item_add" not in manager.method_names()


@pytest.mark.parametrize("confirmed", ["true", 1, "yes", None])
def test_only_the_boolean_true_confirms(client: TestClient, connector, confirmed: Any) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), item_add=_ADDED)
    install_backend(manager)

    resp = _press(client, body={"confirmed": confirmed})

    assert resp.status_code == 422
    assert manager.calls == []


def test_a_field_the_route_does_not_know_is_refused(client: TestClient, connector) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), item_add=_ADDED)
    install_backend(manager)

    resp = _press(client, body={"confirm": True})

    assert resp.status_code == 422
    assert manager.calls == []


def test_a_queue_that_starts_under_an_unconfirmed_press_gives_the_item_back(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start the bridge's own lock cannot see lands between the check and the
    add: the item is withdrawn and the press refused, token or no token."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=[
            status_doc(),  # capability probe
            status_doc(),  # the check under the lock: idle
            status_doc(manager_state="starting_queue"),  # after the add
        ],
        item_add=_ADDED,
    )
    install_backend(manager)

    resp = _press(client, headers=_ARMED)

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_CONFIRMATION_REQUIRED
    assert "item_left_behind" not in detail
    assert manager.kwargs_for("item_remove") == [{"uid": "u1"}]
    assert manager.kwargs_for("status")[-1] == {"reload": True}


def test_an_item_that_could_not_be_given_back_is_named(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=[status_doc(), status_doc(), status_doc(manager_state="starting_queue")],
        item_add=_ADDED,
        item_remove=RequestFailedError({}, {"msg": "cannot remove a running item"}),
    )
    install_backend(manager)

    resp = _press(client, headers=_ARMED)

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_CONFIRMATION_REQUIRED
    assert detail["item_left_behind"] is True
    assert detail["item_uid"] == "u1"


def test_an_unanswered_add_on_an_unreadable_queue_says_to_look_first(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        item_add=RequestTimeoutError("no answer within timeout_recv", {}),
        queue_get=RequestTimeoutError("no answer either", {}),
    )
    install_backend(manager)

    resp = _press(client)

    assert resp.status_code == 504
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_ENQUEUE_OUTCOME_UNKNOWN
    assert "check the queue" in detail["detail"].lower()
    # The advice of the draft route is about a draft revision; this one has none.
    assert "draft" not in detail["detail"].lower()


def test_a_deployment_that_cannot_run_plans_queues_nothing(client: TestClient, connector) -> None:
    connector(IN_PROCESS)
    manager = FakeManager(status=status_doc(), item_add=_ADDED)
    install_backend(manager)

    resp = _press(client)

    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == qb.REASON_BROWSE_ONLY_CONNECTOR
    assert "item_add" not in manager.method_names()


def test_the_owner_and_the_call_ride_the_item(client: TestClient, connector) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), item_add=_ADDED)
    install_backend(manager)

    resp = _press(client, headers={"X-Osprey-Owner": "alice-b"})

    assert resp.status_code == 200, resp.text
    (add_kwargs,) = manager.kwargs_for("item_add")
    assert add_kwargs["item"]["kwargs"][qb.RESERVED_OWNER_KWARG] == "alice-b"
