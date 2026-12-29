"""Coverage for the bridge's queue surface (`queue.py`): REST routes, the FR4
arming policy (token-gated start, token-gated enqueue-while-active, one asyncio
lock + post-add re-check), and the `GET /queue/events` SSE stream.

Everything runs against the real `QueueBackend` over a scripted `FakeManager`
stand-in (same shape as `test_queue_backend.py`'s) — these tests pin the ROUTE
layer's policy: which manager calls each route makes, which HTTP refusal each
typed backend failure becomes, and that the arming lock + re-check make the
enqueue gate race-free. The race tests drive the route coroutines directly on
one event loop with event-gated fake-manager calls, so the interleavings are
deterministic, not sleep-and-hope.

Draft-side state is real too (`draft.py`'s module singletons): enqueue consumes
`check_launchable`'s once-per-revision reservation exactly like the launch flow
it replaces, and these tests assert the reservation is released on every
refusal path and consumed on success.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from typing import Any

import pytest
from bluesky_queueserver_api.comm_base import RequestFailedError, RequestTimeoutError
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, model_validator

from osprey.services.bluesky_bridge import app as app_module
from osprey.services.bluesky_bridge import (
    draft,
    history_removals,
    plan_loader,
    queue,
)
from osprey.services.bluesky_bridge import queue_backend as qb
from osprey.services.bluesky_bridge.app import app
from osprey.services.bluesky_bridge.plan_fields import (
    MovableChannel,
    MovableChannels,
    ReadableChannels,
    TriggeredChannels,
    channel_roles,
)
from osprey.services.bluesky_bridge.plan_types import PlanSpec
from osprey.services.bluesky_bridge.queue_backend import QueueBackend
from osprey.services.bluesky_bridge.session_upload import SessionPlanNotReadyError
from osprey.services.bluesky_bridge.validation_record import validation_records
from tests._control_system import IN_PROCESS
from tests.services.bluesky_bridge._queue_fakes import (
    FakeManager,
    install_abort_backend,
    install_backend,
    status_doc,
)

_TOKEN_ENV = "BLUESKY_LAUNCH_TOKEN"
_TOKEN = "s3cr3t"

# A valid draft for the always-registered shipped `grid_scan` plan
# (mirrors `test_draft.py`).
_GRID_SCAN_ARGS: dict[str, Any] = {
    "readbacks": ["BPM1"],
    "axes": [{"setpoint": "COR1", "start": 0.0, "stop": 1.0, "num_points": 3}],
}

# The complete set that draft is queued with: every field `grid_scan` declares.
_GRID_SCAN_RESOLVED: dict[str, Any] = {**_GRID_SCAN_ARGS, "snake_axes": False}


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _make_draft(client: TestClient) -> int:
    resp = client.patch(
        "/draft",
        json={"plan_name": "grid_scan", "plan_args_patch": _GRID_SCAN_ARGS, "client_id": "test"},
    )
    assert resp.status_code == 200
    return resp.json()["revision"]


async def _make_draft_direct() -> int:
    result = await draft.patch_draft(
        draft.PatchDraftRequest(
            plan_name="grid_scan", plan_args_patch=_GRID_SCAN_ARGS, client_id="test"
        )
    )
    return result["revision"]


# ---------------------------------------------------------------------------
# GET /queue
# ---------------------------------------------------------------------------


def test_get_queue_reports_items_running_item_and_status_summary(client: TestClient) -> None:
    install_backend(
        FakeManager(
            status=status_doc(items_in_queue=1),
            queue_get={"success": True, "items": [{"item_uid": "a"}], "running_item": {}},
        )
    )

    resp = client.get("/queue")

    assert resp.status_code == 200
    body = resp.json()
    assert body["items"] == [{"item_uid": "a"}]
    # qserver reports "no running item" as {} — the wire shape is null.
    assert body["running_item"] is None
    assert body["status"]["available"] is True
    assert body["status"]["manager_state"] == "idle"
    assert body["status"]["items_in_queue"] == 1
    # Autostart is observed on the wire, never assumed off.
    assert body["status"]["queue_autostart_enabled"] is False


def test_get_queue_maps_manager_silence_to_503(client: TestClient) -> None:
    install_backend(FakeManager(status=RequestTimeoutError("no answer", {})))

    resp = client.get("/queue")

    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == qb.REASON_MANAGER_UNREACHABLE
    assert resp.json()["detail"]["retryable"] is True


@pytest.mark.parametrize(
    ("method", "route"),
    [("get", "/queue"), ("post", "/queue/stop"), ("get", "/runs")],
)
def test_a_bridge_with_no_queue_server_refuses_every_route_as_not_retryable(
    client: TestClient, method: str, route: str
) -> None:
    app_module.set_queue_backend(QueueBackend(None))

    resp = getattr(client, method)(route)

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_MANAGER_NOT_CONFIGURED
    assert detail["retryable"] is False
    assert detail["detail"] == qb.MANAGER_NOT_CONFIGURED_DETAIL


# ---------------------------------------------------------------------------
# POST /queue/items — enqueue-from-pinned-draft
# ---------------------------------------------------------------------------


def test_enqueue_on_an_idle_queue_is_ungated_and_threads_the_run_id(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}}
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200
    body = resp.json()
    assert body["revision"] == revision
    assert body["item"] == {"item_uid": "u1"}

    (add_kwargs,) = manager.kwargs_for("item_add")
    assert add_kwargs["item"]["item_type"] == "plan"
    assert add_kwargs["item"]["name"] == "grid_scan"
    assert add_kwargs["item"]["kwargs"] == _GRID_SCAN_RESOLVED
    # The OSPREY run id and the plan's identity ride the item metadata into
    # start docs.
    assert add_kwargs["item"]["meta"] == {
        qb.RUN_ID_META_KEY: body["run_id"],
        qb.PLAN_META_KEY: {"name": "grid_scan", "kwargs": _GRID_SCAN_RESOLVED},
    }

    # Arming checks bypass the client's status cache: the capability probe is
    # a plain read, but the arming pre-check and the unarmed post-add re-check
    # MUST both reload. The device pre-check reads no status of its own — it
    # takes its `devices_allowed_uid` off the arming pre-check's document.
    assert manager.kwargs_for("status") == [
        {"reload": False},
        {"reload": True},
        {"reload": True},
    ]


def test_enqueue_consumes_the_draft_revision_exactly_once(client: TestClient, connector) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}}
    )
    install_backend(manager)
    revision = _make_draft(client)

    assert client.post("/queue/items", json={"draft_revision": revision}).status_code == 200
    second = client.post("/queue/items", json={"draft_revision": revision})

    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "draft_revision_already_launched"
    assert len(manager.kwargs_for("item_add")) == 1


def test_enqueue_with_a_stale_revision_409s_without_touching_the_queue(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc())
    install_backend(manager)
    _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": 99})

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == "stale_draft_revision"
    assert detail["revision"] == 1
    assert "item_add" not in manager.method_names()


def test_an_item_the_backend_refuses_as_malformed_is_a_400_with_its_own_code(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed item is the caller's to correct, so it earns a 400 and a
    code of its own rather than the 409 that tells a caller to re-read the
    queue's state. The reservation is released: the revision was never
    launched."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc())
    install_backend(manager)
    revision = _make_draft(client)

    async def _refuse(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise qb.QueueItemInvalidError("Plan arguments must be a mapping of argument names.")

    monkeypatch.setattr(QueueBackend, "add_item", _refuse)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_item"
    assert "item_add" not in manager.method_names()
    assert draft._launching == set()


@pytest.mark.parametrize("state", sorted(qb.QUEUE_ACTIVE_MANAGER_STATES))
def test_unarmed_enqueue_is_refused_while_the_manager_is_active(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """FR4: enqueue-while-running requires the token — 403, no item, nothing consumed."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(manager_state=state))
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 403
    detail = resp.json()["detail"]
    assert detail["code"] == "launch_token_invalid"
    assert detail["manager_state"] == state
    assert "item_add" not in manager.method_names()
    # The reservation was released, so the same revision stays enqueueable.
    assert draft._launching == set()
    assert draft._last_launched_revision == 0


def test_unarmed_enqueue_on_an_unarmed_bridge_is_503_while_active(
    client: TestClient, connector
) -> None:
    """No token configured at all: enqueue-while-active refuses 503, not 403."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(manager_state="executing_queue"))
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "launch_token_required"
    assert "item_add" not in manager.method_names()


def test_armed_enqueue_while_active_succeeds(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(manager_state="executing_queue"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post(
        "/queue/items",
        json={"draft_revision": revision},
        headers={"X-Launch-Token": _TOKEN},
    )

    assert resp.status_code == 200
    assert len(manager.kwargs_for("item_add")) == 1
    assert "item_remove" not in manager.method_names()
    # An armed caller needs no post-add re-check: the capability probe, then
    # the arming pre-check, whose document also feeds the device pre-check.
    assert manager.kwargs_for("status") == [{"reload": False}, {"reload": True}]


def test_post_add_recheck_removes_the_item_and_refuses(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manager transitions between the pre-check and the re-check: the
    item is withdrawn and the caller refused — the FR4 defense-in-depth path
    against out-of-band starts the arming lock cannot see."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=[
            status_doc(),  # capability probe
            status_doc(),  # arming pre-check: idle, unarmed add allowed
            status_doc(manager_state="starting_queue"),  # post-add re-check
        ],
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 403
    detail = resp.json()["detail"]
    assert detail["code"] == "launch_token_invalid"
    # The withdrawal succeeded, so the refusal reports no stranded item.
    assert "item_left_behind" not in detail
    assert manager.kwargs_for("item_remove") == [{"uid": "u1"}]
    # The re-check bypassed the status cache — a stale read here would defeat it.
    assert manager.kwargs_for("status")[-1] == {"reload": True}
    # The revision was not consumed: a failed enqueue never burns the draft.
    assert draft._launching == set()
    assert draft._last_launched_revision == 0


def test_recheck_refusal_reports_a_stranded_item_when_removal_fails(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the withdrawal itself fails, the refusal must say so on the wire —
    an unarmed item left in a draining queue cannot have a container log as
    its only witness."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=[
            status_doc(),  # capability probe
            status_doc(),  # arming pre-check
            status_doc(manager_state="starting_queue"),  # post-add re-check
        ],
        item_add={"success": True, "item": {"item_uid": "u1"}},
        item_remove=RequestFailedError({}, {"msg": "cannot remove a running item"}),
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 403
    detail = resp.json()["detail"]
    assert detail["code"] == "launch_token_invalid"
    assert detail["item_left_behind"] is True
    assert detail["item_uid"] == "u1"
    assert draft._launching == set()


def test_unarmed_enqueue_is_refused_when_autostart_is_enabled(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Autostart-on means even an idle queue drains a new item without further
    human action — the pre-check observes the flag and demands the token."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(queue_autostart_enabled=True))
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 403
    assert resp.json()["detail"]["code"] == "launch_token_invalid"
    assert "item_add" not in manager.method_names()
    assert draft._launching == set()


def test_post_enqueue_bookkeeping_failure_releases_the_reservation(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after the item is enqueued must not strand the revision in
    the in-flight reservation set forever."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}}
    )
    install_backend(manager)
    revision = _make_draft(client)

    async def _boom(*, run_id: str, revision: int) -> None:  # noqa: ARG001 - the record_and_broadcast_launch signature
        raise RuntimeError("bookkeeping exploded")

    monkeypatch.setattr(queue.draft, "record_and_broadcast_launch", _boom)
    with pytest.raises(RuntimeError, match="bookkeeping exploded"):
        client.post("/queue/items", json={"draft_revision": revision})

    assert draft._launching == set()


def test_recheck_failure_fails_closed_by_withdrawing_the_item(
    client: TestClient, connector
) -> None:
    """If the manager goes silent right after an unarmed add, the state is
    unknowable — the item is withdrawn rather than left behind."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=[
            status_doc(),  # capability probe
            status_doc(),  # arming pre-check
            RequestTimeoutError("no answer", {}),  # post-add re-check
        ],
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 503
    assert manager.kwargs_for("item_remove") == [{"uid": "u1"}]
    assert "item_left_behind" not in resp.json()["detail"]
    assert draft._launching == set()


def test_recheck_failure_reports_a_stranded_item_when_withdrawal_also_fails(
    client: TestClient, connector
) -> None:
    """The failure-of-the-failure-path, on the outage branch too: silent
    manager plus a refused withdrawal leaves an unarmed item behind, and the
    503 body says which one."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=[
            status_doc(),  # capability probe
            status_doc(),  # arming pre-check
            RequestTimeoutError("no answer", {}),  # post-add re-check
        ],
        item_add={"success": True, "item": {"item_uid": "u1"}},
        item_remove=RequestTimeoutError("no answer either", {}),
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_MANAGER_UNREACHABLE
    assert detail["item_left_behind"] is True
    assert detail["item_uid"] == "u1"
    assert draft._launching == set()


class _LateAnswerManager(FakeManager):
    """A manager whose answer to the first add arrives too late.

    The client stops waiting and raises `RequestTimeoutError`. A manager that
    *applied_late_add* keeps the item queued anyway; `queue_get` reports every
    item the manager holds.
    """

    def __init__(self, *, applied_late_add: bool = True) -> None:
        super().__init__(status=status_doc())
        self.queue: list[dict[str, Any]] = []
        self.applied_late_add = applied_late_add

    async def item_add(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("item_add", kwargs))
        first = len(self.kwargs_for("item_add")) == 1
        stored = {**kwargs["item"], "item_uid": f"u{len(self.queue) + 1}"}
        if not first or self.applied_late_add:
            self.queue.append(stored)
        if first:
            raise RequestTimeoutError("no answer within timeout_recv", {})
        return {"success": True, "item": dict(stored)}

    async def queue_get(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("queue_get", kwargs))
        return {"success": True, "items": [dict(item) for item in self.queue], "running_item": {}}


def test_an_unanswered_add_whose_item_is_queued_counts_as_the_launch(
    client: TestClient, connector
) -> None:
    """No answer to `item_add` is not proof of no item: the queue is read for
    the run id, the add counts, and the revision cannot queue a second item."""
    connector("virtual_accelerator")
    manager = _LateAnswerManager()
    install_backend(manager)
    revision = _make_draft(client)

    first = client.post("/queue/items", json={"draft_revision": revision})

    assert first.status_code == 200, first.text
    body = first.json()
    assert body["revision"] == revision
    assert body["item"]["item_uid"] == "u1"
    (queued,) = manager.queue
    assert queued["meta"][qb.RUN_ID_META_KEY] == body["run_id"]
    # The look-up bypasses the client's caches.
    assert manager.kwargs_for("queue_get") == [{"reload": True}]
    assert manager.kwargs_for("history_get") == [{"reload": True}]
    assert draft._launching == set()
    assert draft._last_launched_revision == revision

    second = client.post("/queue/items", json={"draft_revision": revision})

    assert second.status_code == 409
    assert second.json()["detail"]["code"] == qb.REASON_DRAFT_REVISION_ALREADY_LAUNCHED
    assert len(manager.kwargs_for("item_add")) == 1
    assert len(manager.queue) == 1


def test_an_unanswered_add_whose_item_already_ran_counts_as_the_launch(
    client: TestClient, connector
) -> None:
    """An item can leave the queue before it is looked for; history holds it."""
    connector("virtual_accelerator")
    run_id_seen: list[str] = []

    class _RanAlready(FakeManager):
        async def item_add(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(("item_add", kwargs))
            run_id_seen.append(kwargs["item"]["meta"][qb.RUN_ID_META_KEY])
            raise RequestTimeoutError("no answer within timeout_recv", {})

        async def history_get(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(("history_get", kwargs))
            return {
                "success": True,
                "items": [{"item_uid": "u1", "meta": {qb.RUN_ID_META_KEY: run_id_seen[0]}}],
            }

    manager = _RanAlready(
        status=status_doc(), queue_get={"success": True, "items": [], "running_item": {}}
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200, resp.text
    assert resp.json()["run_id"] == run_id_seen[0]
    assert draft._last_launched_revision == revision


def test_an_unanswered_add_on_an_unreadable_queue_keeps_the_revision_reserved(
    client: TestClient, connector
) -> None:
    """With neither the add nor the queue answering, the item may be queued:
    the refusal says the outcome is unknown, is not retryable, and a second
    add of the same revision is refused without reaching the manager."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        item_add=RequestTimeoutError("no answer within timeout_recv", {}),
        queue_get=RequestTimeoutError("no answer either", {}),
    )
    install_backend(manager)
    revision = _make_draft(client)

    first = client.post("/queue/items", json={"draft_revision": revision})

    assert first.status_code == 504
    detail = first.json()["detail"]
    assert detail["code"] == qb.REASON_ENQUEUE_OUTCOME_UNKNOWN
    assert detail["retryable"] is False
    (add_kwargs,) = manager.kwargs_for("item_add")
    assert detail["run_id"] == add_kwargs["item"]["meta"][qb.RUN_ID_META_KEY]
    assert "check the queue" in detail["detail"].lower()
    assert draft._launching == {revision}

    second = client.post("/queue/items", json={"draft_revision": revision})

    assert second.status_code == 409
    assert second.json()["detail"]["code"] == qb.REASON_DRAFT_REVISION_ALREADY_LAUNCHED
    assert len(manager.kwargs_for("item_add")) == 1


def test_an_unanswered_add_absent_from_a_readable_queue_releases_the_revision(
    client: TestClient, connector
) -> None:
    """The queue was read and holds no item with the run id: nothing was
    added, so the refusal stays retryable and the revision stays usable."""
    connector("virtual_accelerator")
    manager = _LateAnswerManager(applied_late_add=False)
    install_backend(manager)
    revision = _make_draft(client)

    first = client.post("/queue/items", json={"draft_revision": revision})

    assert first.status_code == 503
    assert first.json()["detail"]["code"] == qb.REASON_MANAGER_UNREACHABLE
    assert first.json()["detail"]["retryable"] is True
    assert draft._launching == set()

    second = client.post("/queue/items", json={"draft_revision": revision})

    assert second.status_code == 200, second.text
    assert len(manager.queue) == 1


def test_enqueue_is_refused_on_a_browse_only_deployment(client: TestClient, connector) -> None:
    connector(IN_PROCESS)
    manager = FakeManager(status=status_doc())
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_BROWSE_ONLY_CONNECTOR
    assert qb.FLIP_COMMAND in detail["capability"]["detail"]
    # The connector answer wins before anything reaches the manager, and the
    # draft revision is never consumed or even reserved.
    assert manager.calls == []
    assert draft._launching == set()


def test_enqueue_without_a_configured_manager_is_409_and_not_retryable(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    app_module.set_queue_backend(QueueBackend(None))
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_MANAGER_NOT_CONFIGURED
    assert detail["retryable"] is False
    assert detail["capability"]["can_execute"] is False
    assert detail["capability"]["retryable"] is False


def test_validation_gate_refusal_releases_the_reservation(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unchanged launch validation gate runs before anything reaches the
    manager; its refusal must not burn the draft revision."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}}
    )
    install_backend(manager)
    revision = _make_draft(client)

    def _reject(_request: Any, _plans: Any) -> None:
        raise HTTPException(status_code=409, detail="session plan has no passing record")

    monkeypatch.setattr(queue, "_validate_launchable_request", _reject)
    refused = client.post("/queue/items", json={"draft_revision": revision})

    assert refused.status_code == 409
    assert "item_add" not in manager.method_names()
    assert draft._launching == set()

    # Same revision enqueues fine once the gate passes again.
    monkeypatch.undo()
    connector("virtual_accelerator")
    assert client.post("/queue/items", json={"draft_revision": revision}).status_code == 200


def test_enqueue_refuses_a_non_admissible_session_plan(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session-plan re-check runs inside the arming lock, before the add:
    a session plan with no current passing record never reaches the manager,
    and the refused enqueue never burns the draft revision."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc())
    install_backend(manager)
    revision = _make_draft(client)

    async def _reject(name: str) -> None:
        raise SessionPlanNotReadyError("no passing record for its current content", plan=name)

    monkeypatch.setattr(queue, "check_session_plan_ready", _reject)
    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == "session_plan_unvalidated"
    # The error's native key rides along; "code" is the canonical duplicate.
    assert detail["reason"] == detail["code"]
    assert detail["plan"] == "grid_scan"
    assert "item_add" not in manager.method_names()
    assert draft._launching == set()
    assert draft._last_launched_revision == 0


# ---------------------------------------------------------------------------
# POST /queue/items — the item states every argument the plan runs with
# ---------------------------------------------------------------------------

_DEFAULTS_PLAN = "defaults_probe"


class _DefaultedParams(BaseModel):
    """One required field, one channel list only a factory default names, one
    scalar default, and a rule that judges two fields together."""

    span: float = Field(..., gt=0)
    correctors: MovableChannels = Field(default_factory=lambda: ["COR_DEFAULT"])
    limit: float = 10.0

    @model_validator(mode="after")
    def _span_within_limit(self) -> _DefaultedParams:
        if self.span > self.limit:
            raise ValueError("span must not exceed limit")
        return self


#: The complete set a draft stating ``span`` alone resolves to, in the
#: order the plan declares its fields.
_DEFAULTED_RESOLVED: dict[str, Any] = {"span": 1.0, "correctors": ["COR_DEFAULT"], "limit": 10.0}


def _register(monkeypatch: pytest.MonkeyPatch, spec: PlanSpec[Any]) -> list[int]:
    """Serve *spec* from the plan registry beside the shipped plans.

    Returns a list that grows by one entry per registry read, so a test can
    count the readings a request takes.
    """
    real = plan_loader.get_facility_plans
    reads: list[int] = []

    def _with_spec() -> plan_loader.FacilityPlans:
        reads.append(1)
        found = real()
        return dataclasses.replace(found, plans={**found.plans, spec.name: spec})

    monkeypatch.setattr(plan_loader, "get_facility_plans", _with_spec)
    return reads


def _defaulted_draft(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, args: dict[str, Any]
) -> tuple[int, list[int]]:
    """Register the defaults probe plan and stage *args* for it in the draft."""
    reads = _register(monkeypatch, _probe_spec(_DefaultedParams, name=_DEFAULTS_PLAN))
    resp = client.patch(
        "/draft",
        json={"plan_name": _DEFAULTS_PLAN, "plan_args_patch": args, "client_id": "test"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["revision"], reads


def test_enqueue_refuses_a_device_only_a_default_names(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A channel the plan's own default supplies is judged at enqueue like a
    typed one, so a worker lacking it refuses the add instead of the run."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices("COR1"))
    install_backend(manager)
    revision, _ = _defaulted_draft(client, monkeypatch, {"span": 1.0})

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == "unknown_device"
    assert detail["devices"] == ["COR_DEFAULT"]
    assert "item_add" not in manager.method_names()
    assert draft._launching == set()


def test_the_queued_item_states_every_parameter(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The item, and the identity stamp its run's start document carries, hold
    the complete resolved set, defaults included."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices("COR_DEFAULT"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision, _ = _defaulted_draft(client, monkeypatch, {"span": 1.0})

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200, resp.text
    (add_kwargs,) = manager.kwargs_for("item_add")
    item = add_kwargs["item"]
    assert item["kwargs"] == _DEFAULTED_RESOLVED
    assert list(item["kwargs"]) == list(_DEFAULTED_RESOLVED)
    assert item["meta"][qb.PLAN_META_KEY]["kwargs"] == _DEFAULTED_RESOLVED


@pytest.mark.parametrize(
    ("args", "field"),
    [
        pytest.param({}, "span", id="required-field-missing"),
        pytest.param({"span": 20.0}, None, id="cross-field-rule-broken"),
    ],
)
def test_enqueue_refuses_arguments_the_plan_does_not_accept(
    client: TestClient,
    connector,
    monkeypatch: pytest.MonkeyPatch,
    args: dict[str, Any],
    field: str | None,
) -> None:
    """A set the plan's own model refuses is refused at enqueue, never queued
    to fail when the run starts; the pinned revision stays usable."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices("COR_DEFAULT"))
    install_backend(manager)
    revision, _ = _defaulted_draft(client, monkeypatch, args)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_INVALID_ITEM
    assert detail["retryable"] is False
    assert detail["plan"] == _DEFAULTS_PLAN
    assert detail["field"] == field
    assert detail["detail"].startswith(f"plan {_DEFAULTS_PLAN!r} arguments are not valid: ")
    assert "item_add" not in manager.method_names()
    assert draft._launching == set()
    assert draft._last_launched_revision == 0


def test_a_typed_value_wins_over_the_default(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices("COR1"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision, _ = _defaulted_draft(client, monkeypatch, {"span": 1.0, "correctors": ["COR1"]})

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200, resp.text
    (add_kwargs,) = manager.kwargs_for("item_add")
    assert add_kwargs["item"]["kwargs"] == {**_DEFAULTED_RESOLVED, "correctors": ["COR1"]}


@pytest.mark.parametrize(
    "args",
    [
        pytest.param({"span": 1.0}, id="defaults-left-out"),
        pytest.param({"span": 20.0}, id="a-set-the-model-refuses"),
    ],
)
def test_an_external_worker_lane_queues_the_arguments_as_typed(
    client: TestClient,
    connector,
    monkeypatch: pytest.MonkeyPatch,
    args: dict[str, Any],
) -> None:
    """On that lane the facility's manager binds the item against its own plan
    signature: the bridge's model fills nothing and refuses nothing."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices("COR_DEFAULT"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    app_module.set_queue_backend(QueueBackend(manager, external_worker=True))
    revision, _ = _defaulted_draft(client, monkeypatch, args)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200, resp.text
    (add_kwargs,) = manager.kwargs_for("item_add")
    assert add_kwargs["item"]["kwargs"] == args


def test_a_refused_resolution_releases_the_revision(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal consumes nothing: once the plan accepts the staged set, the
    very same revision is queued."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices("COR_DEFAULT"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision, _ = _defaulted_draft(client, monkeypatch, {"span": 20.0})

    refused = client.post("/queue/items", json={"draft_revision": revision})
    assert refused.status_code == 400, refused.text
    assert draft._launching == set()

    spec = plan_loader.get_facility_plans().plans[_DEFAULTS_PLAN]

    class _Wider(_DefaultedParams):
        limit: float = 100.0

    monkeypatch.setattr(spec, "schema", _Wider)
    added = client.post("/queue/items", json={"draft_revision": revision})

    assert added.status_code == 200, added.text
    assert draft._last_launched_revision == revision


def test_a_factory_that_raises_refuses_the_enqueue(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A default factory that raises is refused like any set the plan does not
    accept: a 400, never a 500, and the revision stays usable."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices("COR_DEFAULT"))
    install_backend(manager)
    revision, _ = _defaulted_draft(client, monkeypatch, {"span": 1.0})
    spec = plan_loader.get_facility_plans().plans[_DEFAULTS_PLAN]

    def _broken() -> list[str]:
        raise RuntimeError("no default today")

    class _Broken(_DefaultedParams):
        correctors: MovableChannels = Field(default_factory=_broken)

    monkeypatch.setattr(spec, "schema", _Broken)
    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_INVALID_ITEM
    assert detail["retryable"] is False
    assert detail["plan"] == _DEFAULTS_PLAN
    assert detail["detail"].startswith(f"plan {_DEFAULTS_PLAN!r} arguments are not valid: ")
    assert "RuntimeError: no default today" in detail["detail"]
    assert "item_add" not in manager.method_names()
    assert draft._launching == set()
    assert draft._last_launched_revision == 0


def test_the_registry_is_read_once_per_enqueue(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One enqueue judges one reading of the plan registry: the session-plan
    check, the resolution and the device check all read the same one."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices("COR_DEFAULT"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision, reads = _defaulted_draft(client, monkeypatch, {"span": 1.0})
    reads.clear()

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200, resp.text
    assert len(reads) == 1


@pytest.mark.parametrize("session_refusal", [False, True], ids=["catalog", "session-check-409"])
def test_an_unreadable_plan_registry_refuses_the_enqueue(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch, session_refusal: bool
) -> None:
    """A set the bridge could not resolve is never queued. The refusal is the
    first answer of the enqueue, ahead of the session-plan check's 409, and
    says a retry can succeed."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}}
    )
    install_backend(manager)
    revision = _make_draft(client)

    def _unreadable() -> Any:
        raise OSError("plan directory is not readable")

    def _session_reject(*_args: Any) -> None:
        raise HTTPException(status_code=409, detail="session plan has no passing record")

    monkeypatch.setattr(plan_loader, "get_facility_plans", _unreadable)
    if session_refusal:
        monkeypatch.setattr(queue, "_validate_launchable_request", _session_reject)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 503, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_PLAN_REGISTRY_UNREADABLE
    assert detail["retryable"] is True
    assert "item_add" not in manager.method_names()
    assert manager.kwargs_for("status") == [{"reload": False}]
    assert draft._launching == set()
    assert draft._last_launched_revision == 0


def test_the_owner_kwarg_is_added_after_resolution(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner rides beside the resolved set, never through the plan's model:
    the identity stamp holds the plan's arguments alone."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices("COR_DEFAULT"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision, _ = _defaulted_draft(client, monkeypatch, {"span": 1.0})

    resp = client.post(
        "/queue/items", json={"draft_revision": revision}, headers={"X-Osprey-Owner": _OWNER}
    )

    assert resp.status_code == 200, resp.text
    (add_kwargs,) = manager.kwargs_for("item_add")
    item = add_kwargs["item"]
    assert item["kwargs"] == {**_DEFAULTED_RESOLVED, qb.RESERVED_OWNER_KWARG: _OWNER}
    assert item["meta"][qb.PLAN_META_KEY]["kwargs"] == _DEFAULTED_RESOLVED


# ---------------------------------------------------------------------------
# POST /queue/items — add-time device pre-check
# ---------------------------------------------------------------------------


def _devices(*names: str, uid: str | None = None) -> dict[str, Any]:
    """A manager ``devices_allowed`` reply naming exactly ``names``.

    ``uid`` stamps the reply with the manager's ``devices_allowed_uid``, which
    is what the pre-check's device-name cache keys on; omitting it models a
    manager that states no uid, which is never cached.
    """
    reply: dict[str, Any] = {
        "success": True,
        "devices_allowed": {name: {"is_movable": True} for name in names},
    }
    if uid is not None:
        reply["devices_allowed_uid"] = uid
    return reply


def _probe_spec(schema: type[BaseModel], *, name: str = "probe") -> PlanSpec[Any]:
    """A `PlanSpec` around *schema*, with the roles the loader would record."""
    return PlanSpec(
        name=name,
        plan=lambda devices, params: None,
        schema=schema,
        roles=tuple(channel_roles(schema)),
    )


def _grid_scan_spec() -> PlanSpec[Any]:
    """The shipped `grid_scan` spec, as the registry serves it."""
    return plan_loader.get_facility_plans().plans["grid_scan"]


class _NestedTarget(BaseModel):
    """One movable channel carried alongside a plain string parameter."""

    device: MovableChannel
    mode: str = "fast"


class _NestedParams(BaseModel):
    targets: list[_NestedTarget]


class _SingularParams(BaseModel):
    """A schema whose movable field is named in the SINGULAR."""

    corrector: MovableChannel


class _SplitParams(BaseModel):
    """One field per role, so the two collections can be told apart."""

    correctors: MovableChannels
    readbacks: ReadableChannels


class _AbsentFieldParams(BaseModel):
    """A declaration for a field no enqueued params in this file carry."""

    telescopes: MovableChannels


# Representative params for every shipped plan, keyed by plan name, with the
# channel names the pre-check must find under each role. Asserted below to
# cover the whole shipped catalog, so a newly shipped plan fails here until its
# shape is stated — the collection is per-shape, and an unlisted shape is an
# untested one.
_SHIPPED_PLAN_ARGS: dict[str, tuple[dict[str, Any], set[str], set[str]]] = {
    "grid_scan": (_GRID_SCAN_ARGS, {"COR1"}, {"BPM1"}),
    "orm": (
        {
            "correctors": ["COR1"],
            "readbacks": ["BPM1"],
            "span": 1.0,
            "num": 3,
            "sweep": "bidirectional",
        },
        {"COR1"},
        {"BPM1"},
    ),
    "orbit_bump_sweep": (
        {
            "correctors": ["COR1", "COR2", "COR3"],
            "targets": [{"readback": "BPM1", "value": 0.3}],
            "closure_readbacks": ["BPM2", "BPM3"],
            "readbacks": ["BPM4"],
            "num": 5,
            "probe_amplitude": 0.05,
            "tolerance": 0.001,
            "max_trim_iterations": 3,
            "settle_s": 0.2,
            "beam_current_readback": "DCCT1",
            "min_beam_current": 50.0,
        },
        {"COR1", "COR2", "COR3"},
        {"BPM1", "BPM2", "BPM3", "BPM4", "DCCT1"},
    ),
}


def test_the_walk_ignores_a_plain_string_beside_a_channel_name() -> None:
    """The nearest ENCLOSING field decides, never an ancestor.

    A role-typed field nested in an object — ``{"targets": [{"device": ...,
    "mode": "fast"}]}`` — must not have ``"fast"`` read as a channel name. A
    walk that stays "inside" a matched field once it enters one collects it and
    refuses the enqueue over a mode string: a false refusal, and one no agent
    can fix, because nothing it does to the channel name makes ``"fast"`` a
    device. Rebinding the key at each dict level collects the declared field's
    value alone, which is what this check has to do.
    """
    params = {"targets": [{"device": "COR1", "mode": "fast"}]}

    movable, readable = queue._referenced_channel_names(_probe_spec(_NestedParams), params)

    assert movable == {"COR1"}
    assert readable == set()


def test_the_walk_matches_a_field_name_exactly() -> None:
    """No singular/plural fuzz: the declared name is the name that matches.

    A schema declaring ``corrector`` collects from ``corrector`` and from
    nothing else — params spelling the field ``correctors`` supply no channel
    name at all, and the enqueue passes through to the worker. Matching a
    near-spelling would mean this check refuses on a name the plan never asked
    for, which is the one direction it must not be wrong in.
    """
    spec = _probe_spec(_SingularParams)

    assert queue._referenced_channel_names(spec, {"corrector": "COR1"}) == ({"COR1"}, set())
    assert queue._referenced_channel_names(spec, {"correctors": ["COR1"]}) == (set(), set())


def test_the_walk_keeps_the_two_roles_apart() -> None:
    """Movable and readable names come back separately, because they are not
    the same mistake: the refusal leads with a movable name when there is one."""
    params = {"correctors": ["COR1", "COR2"], "readbacks": ["BPM1"]}

    movable, readable = queue._referenced_channel_names(_probe_spec(_SplitParams), params)

    assert movable == {"COR1", "COR2"}
    assert readable == {"BPM1"}


@pytest.mark.parametrize("plan_name", sorted(_SHIPPED_PLAN_ARGS))
def test_the_walk_reads_every_shipped_plans_declaration(plan_name: str) -> None:
    """Each shipped plan's own declaration, read through the loaded spec.

    This is the same `plan_fields.collect_channels` call the dry run makes when
    it mints a mock per channel, so a name this pre-check would refuse on is by
    construction a name a dry run would have exercised — one declaration, one
    reader, no second walk to drift from it.
    """
    params, expected_movable, expected_readable = _SHIPPED_PLAN_ARGS[plan_name]
    spec = plan_loader.get_facility_plans().plans[plan_name]

    assert queue._referenced_channel_names(spec, params) == (expected_movable, expected_readable)


def test_every_shipped_plan_has_its_param_shape_covered() -> None:
    """Keeps the cross-check above honest as the catalog grows."""
    shipped = {
        name
        for name, spec in plan_loader.get_facility_plans().plans.items()
        if spec.provenance == "shipped"
    }

    assert shipped == set(_SHIPPED_PLAN_ARGS), (
        "a shipped plan's param shape is missing from _SHIPPED_PLAN_ARGS — the "
        "pre-check's channel collection is only tested against the shapes listed there"
    )


def test_enqueue_refuses_a_device_the_worker_did_not_build(client: TestClient, connector) -> None:
    """The one mistake no schema catches: a device name is just a string, and
    it is resolved in the worker on the run's FIRST iteration — so without this
    check the caller learns of it only after an enqueue, a start, and a failed
    run. `COR1` here sits under `grid_scan`'s nested `axes[].setpoint`, the
    field the plan declares movable."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices("BPM1"))
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail["code"] == "unknown_device"
    # The worker's own sentence, word for word, so both layers describe the
    # same event the same way.
    assert detail["detail"] == (
        "plan 'grid_scan' referenced device 'COR1', which this worker did not "
        "build; available devices: ['BPM1']"
    )
    assert detail["devices"] == ["COR1"]
    assert detail["available_devices"] == ["BPM1"]
    assert "item_add" not in manager.method_names()
    # A refused enqueue never burns the draft revision.
    assert draft._launching == set()
    assert draft._last_launched_revision == 0


def test_a_session_tier_plan_is_refused_in_the_session_plans_own_words(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`session_upload.py`'s wrapper opens with "session plan {name}" where the
    catalog wrapper opens with "plan {name}". Whichever would have raised at
    run time, this refusal reads the same — otherwise the earlier, friendlier
    refusal is the one that sounds like a different problem."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices("BPM1"))
    install_backend(manager)
    revision = _make_draft(client)
    monkeypatch.setattr(
        plan_loader.get_facility_plans().plans["grid_scan"], "provenance", "session"
    )

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 400
    assert resp.json()["detail"]["detail"].startswith(
        "session plan 'grid_scan' referenced device 'COR1'"
    )


def test_the_refusal_sentence_caps_a_long_device_list(client: TestClient, connector) -> None:
    """A real worker builds hundreds of devices. The sentence is prose someone
    reads, so it summarizes past a cap — while `available_devices` still
    carries every name, which is what a caller picks a correction from."""
    connector("virtual_accelerator")
    built = [f"BPM{n}" for n in range(50)]
    manager = FakeManager(status=status_doc(), devices_allowed=_devices(*built))
    install_backend(manager)
    revision = _make_draft(client)

    detail = client.post("/queue/items", json={"draft_revision": revision}).json()["detail"]

    assert "(+30 more; full list in available_devices)" in detail["detail"]
    assert len(detail["available_devices"]) == 50
    # Truncation is a rendering choice, never a claim that the set is smaller.
    assert "BPM49" in detail["available_devices"]


def test_unknown_device_refusal_reports_available_count_above_cap(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A namespace larger than one device page does not ride in the refusal
    body. The caller gets the size and the route that pages the names, which
    is the same bound `GET /devices` serves — a refusal never hands over more
    in one response than the route would."""
    monkeypatch.setenv("BLUESKY_DEVICE_PAGE_SIZE", "3")
    connector("virtual_accelerator")
    built = [f"BPM{n}" for n in range(5)]
    manager = FakeManager(status=status_doc(), devices_allowed=_devices(*built))
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail["code"] == "unknown_device"
    assert detail["devices"] == ["COR1"]
    assert detail["available_count"] == 5
    assert detail["available_devices_url"] == "/devices"
    assert "available_devices" not in detail
    # The sentence points at the surface that actually carries the names.
    assert detail["detail"].endswith("more; full list via GET /devices)")


def test_the_refusal_inlines_the_device_list_at_exactly_the_page_size(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The boundary is inclusive: a namespace that exactly fills one page is
    still small enough to hand over whole, so the body reads as it always has
    and no caller has to make a second request to correct one name."""
    monkeypatch.setenv("BLUESKY_DEVICE_PAGE_SIZE", "5")
    connector("virtual_accelerator")
    built = [f"BPM{n}" for n in range(5)]
    manager = FakeManager(status=status_doc(), devices_allowed=_devices(*built))
    install_backend(manager)
    revision = _make_draft(client)

    detail = client.post("/queue/items", json={"draft_revision": revision}).json()["detail"]

    assert detail["available_devices"] == sorted(built)
    assert "available_count" not in detail
    assert "available_devices_url" not in detail
    assert "GET /devices" not in detail["detail"]


def test_the_sentence_points_at_the_inline_list_at_exactly_the_page_size(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the boundary the sentence can still summarize — it is capped for
    readability well before the page size matters — and when it does, it must
    point at the inline list rather than at the route."""
    monkeypatch.setenv("BLUESKY_DEVICE_PAGE_SIZE", "25")
    connector("virtual_accelerator")
    built = [f"BPM{n}" for n in range(25)]
    manager = FakeManager(status=status_doc(), devices_allowed=_devices(*built))
    install_backend(manager)
    revision = _make_draft(client)

    detail = client.post("/queue/items", json={"draft_revision": revision}).json()["detail"]

    assert "(+5 more; full list in available_devices)" in detail["detail"]
    assert len(detail["available_devices"]) == 25
    assert "available_count" not in detail


async def test_a_declared_field_absent_from_the_params_is_not_checked() -> None:
    """A declared field the params do not carry yields no channel names to
    check, and the manager is never asked. Fail-open: params that supply
    nothing under a role-typed field are params this check has nothing to say
    about, never grounds to refuse an enqueue whose names may be perfectly
    good."""
    manager = FakeManager(devices_allowed=_devices("BPM1"))

    await queue._check_devices_exist(
        QueueBackend(manager), _probe_spec(_AbsentFieldParams), _GRID_SCAN_ARGS, status_doc()
    )

    assert manager.method_names() == []


def test_enqueue_passes_when_the_worker_holds_every_named_device(
    client: TestClient, connector
) -> None:
    """The check must never refuse a name the worker actually has — and asking
    the manager at all is what makes the refusal above non-vacuous."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices("BPM1", "COR1"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200
    assert "devices_allowed" in manager.method_names()
    assert len(manager.kwargs_for("item_add")) == 1


def test_the_precheck_reads_only_the_role_typed_fields(client: TestClient, connector) -> None:
    """`orm` carries a plain string parameter (`sweep`) alongside its channel
    fields. Only the role-typed fields hold channel names; treating every
    string as one would refuse a perfectly good enqueue over `bidirectional`."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices("BPM1", "COR1"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    orm_args, _, _ = _SHIPPED_PLAN_ARGS["orm"]
    resp = client.patch(
        "/draft",
        json={"plan_name": "orm", "plan_args_patch": orm_args, "client_id": "test"},
    )
    assert resp.status_code == 200

    added = client.post("/queue/items", json={"draft_revision": resp.json()["revision"]})

    assert added.status_code == 200
    # The check did run — this is a pass-through, not a skipped pre-check.
    assert "devices_allowed" in manager.method_names()


def test_a_plan_declaring_no_channel_roles_is_never_pre_checked(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan's own declaration is what says which params are channel names;
    a schema declaring no role leaves nothing to check, and inventing a rule
    for those plans would refuse enqueues on a guess. The manager is never even
    asked."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices("BPM1"),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision = _make_draft(client)
    monkeypatch.setattr(plan_loader.get_facility_plans().plans["grid_scan"], "roles", ())

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200
    assert "devices_allowed" not in manager.method_names()


def test_a_readable_channel_the_worker_lacks_is_refused_too(client: TestClient, connector) -> None:
    """The posture this check has always had for the channels a plan only
    reads, now stated in role terms rather than inherited from a field-name
    list: the worker would raise on the run's very first read, so the mistake
    is just as certain as a movable one and earns the same 400. Nothing is
    loosened and nothing is tightened by the move to declared roles."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices("COR1"))
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail["code"] == "unknown_device"
    assert detail["devices"] == ["BPM1"]
    assert "referenced device 'BPM1'" in detail["detail"]
    assert "item_add" not in manager.method_names()


def test_the_refusal_sentence_leads_with_a_movable_channel(client: TestClient, connector) -> None:
    """When both roles name something the worker lacks, the sentence quotes the
    movable one: that is the reading under which a start would have driven
    hardware toward a channel that does not exist. Every unknown name is on the
    wire either way, under `devices`."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices("SOMETHING_ELSE"))
    install_backend(manager)
    revision = _make_draft(client)

    detail = client.post("/queue/items", json={"draft_revision": revision}).json()["detail"]

    assert "referenced device 'COR1'" in detail["detail"]
    assert detail["devices"] == ["BPM1", "COR1"]


class _TriggeringParams(BaseModel):
    """A plan that triggers one list of channels and records another."""

    detectors: TriggeredChannels
    monitors: ReadableChannels


def test_an_unknown_triggered_device_is_refused_at_enqueue_and_leads_the_sentence(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A triggered channel is written, so a worker lacking it is refused like a
    movable one, and the sentence quotes it ahead of an unknown readable name
    that sorts first."""
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices("SOMETHING_ELSE"))
    install_backend(manager)
    _register(monkeypatch, _probe_spec(_TriggeringParams, name="shots"))
    resp = client.patch(
        "/draft",
        json={
            "plan_name": "shots",
            "plan_args_patch": {"detectors": ["MCA9"], "monitors": ["AAA1"]},
            "client_id": "test",
        },
    )
    assert resp.status_code == 200, resp.text

    resp = client.post("/queue/items", json={"draft_revision": resp.json()["revision"]})

    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == "unknown_device"
    assert "plan 'shots' referenced device 'MCA9'" in detail["detail"]
    assert detail["devices"] == ["AAA1", "MCA9"]
    assert "item_add" not in manager.method_names()


def test_an_unreadable_device_list_does_not_block_the_enqueue(
    client: TestClient, connector
) -> None:
    """Fail-open, deliberately: the worker is still the enforcement point, and
    a convenience gate must never be what costs an operator an enqueue that
    would have run. A manager that is genuinely gone is reported by the add
    itself, not by this check."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=RequestTimeoutError("no answer", {}),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200
    assert len(manager.kwargs_for("item_add")) == 1


def test_a_worker_reporting_no_devices_at_all_does_not_block_the_enqueue(
    client: TestClient, connector
) -> None:
    """An empty device list reads as an environment that is not up yet, not as
    a worker on which every name is wrong."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices(),
        item_add={"success": True, "item": {"item_uid": "u1"}},
    )
    install_backend(manager)
    revision = _make_draft(client)

    assert client.post("/queue/items", json={"draft_revision": revision}).status_code == 200


# ---------------------------------------------------------------------------
# POST /plans/validate holds a pass to the same device check
# ---------------------------------------------------------------------------

_SWEEP_PLAN = "device_check_sweep"

_SWEEP_BODY = """\
from bluesky import plan_stubs as bps
from bluesky import preprocessors as bpp
from pydantic import BaseModel, Field

from osprey.services.bluesky_bridge.plan_fields import (
    MovableChannels,
    ReadableChannels,
    scan_metadata,
)


class PARAMS(BaseModel):
    correctors: MovableChannels = Field(..., min_length=1)
    monitors: ReadableChannels = Field(..., min_length=1)


def build_plan(devices, params):
    corrector = devices[params.correctors[0]]
    monitor = devices[params.monitors[0]]

    @bpp.stage_decorator([corrector, monitor])
    @bpp.run_decorator(
        md=scan_metadata(movable=params.correctors, readable=params.monitors, points=1)
    )
    def _sweep():
        yield from bps.mv(corrector, 1.0)
        yield from bps.trigger_and_read([corrector, monitor])

    return _sweep()
"""

_WORKER_DEVICES = ("BPM1", "COR1")


def _write_sweep(client: TestClient) -> str:
    resp = client.post(
        "/plans/session",
        json={"name": _SWEEP_PLAN, "writes": True, "body": _SWEEP_BODY},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["content_hash"]


def test_validation_refuses_sample_args_naming_a_device_the_worker_lacks(
    client: TestClient,
) -> None:
    """A pass the queue would later refuse is not a pass: the sample arguments
    are held to the worker's devices, and a refusal records and uploads nothing."""
    pytest.importorskip("bluesky")
    pytest.importorskip("ophyd_async")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices(*_WORKER_DEVICES))
    install_backend(manager)
    content_hash = _write_sweep(client)
    missing = "COR9"
    assert missing not in _WORKER_DEVICES

    resp = client.post(
        "/plans/validate",
        json={
            "name": _SWEEP_PLAN,
            "sample_args": {"correctors": [missing], "monitors": [_WORKER_DEVICES[0]]},
        },
    )

    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == "unknown_device"
    assert detail["devices"] == [missing]
    assert detail["available_devices"] == sorted(_WORKER_DEVICES)
    assert detail["detail"].startswith(f"session plan {_SWEEP_PLAN!r}")
    assert validation_records.has_passing_record(content_hash) is False
    assert "script_upload" not in manager.method_names()


def test_validation_passes_sample_args_drawn_from_the_workers_devices(client: TestClient) -> None:
    pytest.importorskip("bluesky")
    pytest.importorskip("ophyd_async")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices(*_WORKER_DEVICES))
    install_backend(manager)
    content_hash = _write_sweep(client)

    resp = client.post(
        "/plans/validate",
        json={
            "name": _SWEEP_PLAN,
            "sample_args": {"correctors": [_WORKER_DEVICES[1]], "monitors": [_WORKER_DEVICES[0]]},
        },
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["passed"] is True, resp.json()["reasons"]
    assert validation_records.has_passing_record(content_hash) is True


def test_validation_rehearses_with_what_the_worker_describes(client: TestClient) -> None:
    """The route asks the worker to describe every name the sample arguments
    hold, and a pass whose channels it described names no stand-in."""
    pytest.importorskip("bluesky")
    pytest.importorskip("ophyd_async")
    from osprey.services.bluesky_bridge import qserver_startup

    number = {"source": "connector:X", "dtype": "number", "shape": []}
    described = {
        "COR1": {"kind": "settable", "data_keys": {"COR1": number}},
        "BPM1": {"kind": "readable", "data_keys": {"BPM1": number}},
    }
    manager = FakeManager(
        status=status_doc(),
        devices_allowed=_devices(*_WORKER_DEVICES),
        function_execute={"success": True, "task_uid": "t-1"},
        task_result={
            "success": True,
            "status": "completed",
            "result": {"success": True, "return_value": described},
        },
    )
    install_backend(manager)
    _write_sweep(client)

    resp = client.post(
        "/plans/validate",
        json={"name": _SWEEP_PLAN, "sample_args": {"correctors": ["COR1"], "monitors": ["BPM1"]}},
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["passed"] is True, resp.json()["reasons"]
    assert resp.json()["stand_ins"] == []
    (call,) = manager.kwargs_for("function_execute")
    assert call["item"]["name"] == qserver_startup.describe_devices.__name__
    assert call["item"]["args"] == [["COR1", "BPM1"]]


def test_a_validation_no_worker_describes_names_its_stand_ins(client: TestClient) -> None:
    pytest.importorskip("bluesky")
    pytest.importorskip("ophyd_async")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices(*_WORKER_DEVICES))
    install_backend(manager)
    _write_sweep(client)

    resp = client.post(
        "/plans/validate",
        json={"name": _SWEEP_PLAN, "sample_args": {"correctors": ["COR1"], "monitors": ["BPM1"]}},
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["passed"] is True, resp.json()["reasons"]
    assert resp.json()["stand_ins"] == ["BPM1", "COR1"]


def test_validation_stands_when_the_worker_cannot_list_its_devices(client: TestClient) -> None:
    """Fail-open, as at enqueue: a worker that cannot answer leaves the pass as it was."""
    pytest.importorskip("bluesky")
    pytest.importorskip("ophyd_async")
    manager = FakeManager(status=status_doc(), devices_allowed=RequestTimeoutError("no answer", {}))
    install_backend(manager)
    content_hash = _write_sweep(client)

    resp = client.post(
        "/plans/validate",
        json={"name": _SWEEP_PLAN, "sample_args": {"correctors": ["COR9"], "monitors": ["BPM9"]}},
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["passed"] is True, resp.json()["reasons"]
    assert validation_records.has_passing_record(content_hash) is True


def test_validation_refusal_is_the_body_the_enqueue_builds(client: TestClient) -> None:
    """Whichever point catches the name, the caller reads one body."""
    pytest.importorskip("bluesky")
    pytest.importorskip("ophyd_async")
    manager = FakeManager(status=status_doc(), devices_allowed=_devices(*_WORKER_DEVICES))
    install_backend(manager)
    _write_sweep(client)
    movable, readable = {"COR9"}, {"BPM9"}

    resp = client.post(
        "/plans/validate",
        json={
            "name": _SWEEP_PLAN,
            "sample_args": {"correctors": sorted(movable), "monitors": sorted(readable)},
        },
    )

    with pytest.raises(HTTPException) as raised:
        queue._refuse_unknown_devices(
            _SWEEP_PLAN, movable, readable, frozenset(_WORKER_DEVICES), session_tier=True
        )
    assert resp.status_code == raised.value.status_code
    assert resp.json()["detail"] == raised.value.detail


async def test_an_unchanged_devices_allowed_uid_fetches_the_device_tree_once() -> None:
    """The device tree is per-worker-namespace and runs to thousands of entries
    on a facility whose roster comes from its channel authority; refetching it
    on every enqueue would be a large redundant round trip in the add path. The
    manager versions it with ``devices_allowed_uid``, so an unchanged uid means
    the cached names are still the worker's.

    Driven directly rather than through the route, with the status document
    the route reads under its arming lock handed in. The check makes no status
    read of its own — the route's one ``reload=True`` read is where the uid
    comes from — so the only manager traffic here is the tree fetch, and the
    pin is that an unchanged uid never repeats it.
    """
    manager = FakeManager(devices_allowed=_devices("BPM1", "COR1", uid="d-1"))
    backend = QueueBackend(manager)
    status = status_doc(devices_allowed_uid="d-1")

    await queue._check_devices_exist(backend, _grid_scan_spec(), _GRID_SCAN_ARGS, status)
    await queue._check_devices_exist(backend, _grid_scan_spec(), _GRID_SCAN_ARGS, status)

    assert manager.method_names() == ["devices_allowed"]


async def test_a_moved_devices_allowed_uid_refetches_the_device_tree() -> None:
    """An environment cycle that rebuilds the namespace moves the uid, and the
    names must be refetched — a cache that outlived the worker's tree would
    pass a name the new namespace lacks, or refuse one it just gained."""
    manager = FakeManager(
        devices_allowed=[
            _devices("BPM1", "COR1", uid="d-1"),
            _devices("COR1", uid="d-2"),
        ],
    )
    backend = QueueBackend(manager)

    await queue._check_devices_exist(
        backend, _grid_scan_spec(), _GRID_SCAN_ARGS, status_doc(devices_allowed_uid="d-1")
    )
    with pytest.raises(HTTPException) as excinfo:
        await queue._check_devices_exist(
            backend, _grid_scan_spec(), _GRID_SCAN_ARGS, status_doc(devices_allowed_uid="d-2")
        )

    assert manager.method_names().count("devices_allowed") == 2
    assert excinfo.value.status_code == 400
    assert excinfo.value.detail["devices"] == ["BPM1"]


async def test_a_manager_stating_no_devices_allowed_uid_is_never_cached() -> None:
    """With no uid there is nothing to tell a stale set from a current one, so
    every enqueue refetches — exactly the behaviour that shipped before this
    cache existed. The cache is an optimization the manager has to opt into by
    versioning its own tree, never an assumption about it."""
    manager = FakeManager(devices_allowed=_devices("BPM1", "COR1"))
    backend = QueueBackend(manager)

    await queue._check_devices_exist(backend, _grid_scan_spec(), _GRID_SCAN_ARGS, status_doc())
    await queue._check_devices_exist(backend, _grid_scan_spec(), _GRID_SCAN_ARGS, status_doc())

    assert manager.method_names().count("devices_allowed") == 2


def test_enqueue_records_no_progress_denominator(client: TestClient, connector) -> None:
    """A queued item carries no progress denominator, deliberately.

    How many points a run will produce is the run's own declaration, read off
    its start document when it begins — so an item that has not started has
    nothing to report, and this route infers nothing from the enqueued
    parameters. `GET /queue` reports that as a null fraction, never a guess.
    """
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}}
    )
    install_backend(manager)
    revision = _make_draft(client)

    body = client.post("/queue/items", json={"draft_revision": revision}).json()

    assert queue.document_plane.get_expected_points(body["run_id"]) is None


def test_get_queue_attaches_progress_to_the_running_item(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    running = {"item_uid": "r1", "name": "grid_scan", "meta": {qb.RUN_ID_META_KEY: "rid-1"}}
    manager = FakeManager(
        status=status_doc(running_item_uid="r1"),
        queue_get={"success": True, "items": [], "running_item": running},
    )
    install_backend(manager)
    progress = {"rows_seen": 5, "expected_points": 9, "fraction": 5 / 9, "complete": False}
    monkeypatch.setattr(
        queue.document_plane, "progress", lambda run_id: progress if run_id == "rid-1" else None
    )

    body = client.get("/queue").json()

    assert body["running_item"]["item_uid"] == "r1"
    assert body["running_item"]["progress"] == progress


# ---------------------------------------------------------------------------
# Move / remove
# ---------------------------------------------------------------------------


def test_move_forwards_the_single_destination(client: TestClient) -> None:
    manager = FakeManager(item_move={"success": True, "item": {"item_uid": "u1"}})
    install_backend(manager)

    resp = client.post("/queue/items/u1/move", json={"before_uid": "u2"})

    assert resp.status_code == 200
    assert resp.json()["moved"] is True
    assert manager.kwargs_for("item_move") == [{"uid": "u1", "before_uid": "u2"}]


def test_move_with_no_destination_is_409(client: TestClient) -> None:
    manager = FakeManager()
    install_backend(manager)

    resp = client.post("/queue/items/u1/move", json={})

    assert resp.status_code == 409
    assert manager.calls == []


def test_remove_forwards_and_maps_an_unknown_uid_to_409(client: TestClient) -> None:
    manager = FakeManager(item_remove={"success": True, "item": {"item_uid": "u1"}})
    install_backend(manager)

    resp = client.delete("/queue/items/u1")
    assert resp.status_code == 200
    assert resp.json()["removed"] is True
    assert manager.kwargs_for("item_remove") == [{"uid": "u1"}]

    manager.responses["item_remove"] = RequestFailedError({}, {"msg": "unknown uid"})
    missing = client.delete("/queue/items/nope")
    assert missing.status_code == 409
    assert missing.json()["detail"]["code"] == "queue_request_rejected"


# ---------------------------------------------------------------------------
# POST /queue/start / POST /queue/stop
# ---------------------------------------------------------------------------


def test_start_requires_the_launch_token(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = FakeManager(status=status_doc())
    install_backend(manager)

    # Unarmed bridge (no token configured): 503, in the queue surface's
    # refusal shape — the arming refusal is exactly the one panels and MCP
    # tools branch on, so a bare-string detail here would break them.
    unarmed = client.post("/queue/start")
    assert unarmed.status_code == 503
    assert unarmed.json()["detail"]["code"] == "launch_token_required"

    # Armed bridge, wrong header: 403, same shape.
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    resp = client.post("/queue/start", headers={"X-Launch-Token": "wrong"})
    assert resp.status_code == 403
    assert resp.json()["detail"]["code"] == "launch_token_invalid"

    # The manager was never touched by a refused start.
    assert manager.calls == []


def test_start_ensures_the_environment_then_starts(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(status=status_doc())
    install_backend(manager)

    resp = client.post("/queue/start", headers={"X-Launch-Token": _TOKEN})

    assert resp.status_code == 200
    assert resp.json() == {"started": True, "armed": True, "msg": ""}
    names = manager.method_names()
    # Start ARMS the queue: autostart on, so whatever arrives drains. An empty
    # queue gets no `queue_start` — the manager refuses one ("Queue is empty.")
    # and an empty stopped queue is a legitimate thing to arm.
    assert manager.kwargs_for("queue_autostart") == [{"enable": True}]
    assert "queue_start" not in names
    # Environment already open: verified, never re-opened.
    assert "environment_open" not in names


def test_start_on_a_browse_only_deployment_carries_the_capability(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector(IN_PROCESS)
    manager = FakeManager(status=status_doc())
    install_backend(manager)

    resp = client.post("/queue/start", headers={"X-Launch-Token": _TOKEN})

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_BROWSE_ONLY_CONNECTOR
    assert qb.FLIP_COMMAND in detail["capability"]["detail"]
    assert "queue_start" not in manager.method_names()


def test_start_gates_every_item_the_start_would_drain(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The queue-start session gate sees the whole drain set, in queue order.

    The drain set is every PENDING item: a start that found something already
    running never reaches this gate (see the idle check below), so the pending
    queue is the complete set of work the start would put on hardware.
    """
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        queue_get={
            "success": True,
            "items": [{"name": "grid_scan"}, {"name": "session_sweep"}, {"name": "orm"}],
            "running_item": {},
        },
    )
    install_backend(manager)

    seen: list[list[str]] = []

    async def _record(names: Any) -> None:
        seen.append(list(names))

    monkeypatch.setattr(queue, "check_session_plans_ready", _record)
    resp = client.post("/queue/start", headers={"X-Launch-Token": _TOKEN})

    assert resp.status_code == 200
    assert seen == [["grid_scan", "session_sweep", "orm"]]


def test_start_is_refused_when_a_queued_session_plan_is_stale(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One stale session plan refuses the whole start — all-or-nothing."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        queue_get={"success": True, "items": [{"name": "session_sweep"}], "running_item": {}},
    )
    install_backend(manager)

    async def _reject(_names: Any) -> None:
        raise SessionPlanNotReadyError("record died with a bridge restart", plan="session_sweep")

    monkeypatch.setattr(queue, "check_session_plans_ready", _reject)
    resp = client.post("/queue/start", headers={"X-Launch-Token": _TOKEN})

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == "session_plan_unvalidated"
    assert detail["plan"] == "session_sweep"
    assert "queue_start" not in manager.method_names()


# ---------------------------------------------------------------------------
# The interrupted-item start gate.
#
# Upstream does not discard a plan the worker interrupted: it records the run
# in history AND pushes a copy back to the FRONT of the queue with its
# `result`. So the queue an operator leaves behind after an emergency abort has
# the aborted plan at its head, and an armed start would put it straight back
# on the hardware. Found against a real manager by
# tests/e2e/test_bluesky_queue_e2e.py.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exit_status", ["aborted", "halted", "failed"])
def test_start_refuses_while_an_interrupted_item_sits_in_the_queue(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch, exit_status: str
) -> None:
    """An emergency-aborted plan never re-runs without a fresh human decision."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        queue_get={
            "success": True,
            "items": [
                {
                    "name": "grid_scan",
                    "item_uid": "requeued-uid",
                    "result": {"exit_status": exit_status, "run_uids": ["re-uid"]},
                }
            ],
            "running_item": {},
        },
    )
    install_backend(manager)

    resp = client.post("/queue/start", headers={"X-Launch-Token": _TOKEN})

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == "interrupted_item_in_queue"
    assert detail["item_uid"] == "requeued-uid"
    assert detail["plan"] == "grid_scan"
    assert detail["exit_status"] == exit_status
    # The refusal must name REMOVAL as the only way on -- this gate is
    # stateless and refuses every start while the copy is queued, so "leave it
    # and start again" is not an exit that exists. Re-running is a step taken
    # AFTER the removal, and the sentence has to read in that order.
    sentence = detail["detail"]
    assert "DELETE /queue/items/requeued-uid" in sentence
    assert "every start is refused" in sentence.lower()
    assert "draft" in sentence
    assert sentence.index("DELETE /queue/items/requeued-uid") < sentence.index("draft"), (
        f"the refusal offers the re-run before the removal it depends on: {sentence}"
    )
    # The load-bearing half: the manager was never asked to start.
    assert "queue_start" not in manager.method_names()


def test_start_is_not_blocked_by_an_ordinary_pending_item(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: a queue of normal pending work still starts.

    Without this, the gate above could quietly become "never start", which
    would look identical from the refusal test's point of view.
    """
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        queue_get={
            "success": True,
            "items": [{"name": "grid_scan", "item_uid": "u-1"}, {"name": "orm", "item_uid": "u-2"}],
            "running_item": {},
        },
    )
    install_backend(manager)

    resp = client.post("/queue/start", headers={"X-Launch-Token": _TOKEN})

    assert resp.status_code == 200
    assert "queue_start" in manager.method_names()


# ---------------------------------------------------------------------------
# The idle gate: no start while a plan is in motion.
#
# The manager refuses a start from any non-idle state anyway, so this is
# behaviour-preserving on the wire (409 either way). It exists because it is
# what makes the interrupted-item gate above EXHAUSTIVE: a running item carries
# no `result` yet, so a snapshot holding one used to pass that check, and a
# plan that aborted in the gap before `queue_start` would be requeued to the
# front and drained by the very start the gate exists to refuse.
# ---------------------------------------------------------------------------


def test_start_refuses_while_a_plan_is_already_running(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A snapshot with a running item never reaches the manager's start."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(manager_state="executing_queue", running_item_uid="running-uid"),
        queue_get={
            "success": True,
            "items": [{"name": "orm", "item_uid": "pending-uid"}],
            "running_item": {"name": "grid_scan", "item_uid": "running-uid"},
        },
    )
    install_backend(manager)

    resp = client.post("/queue/start", headers={"X-Launch-Token": _TOKEN})

    detail = resp.json()["detail"]
    assert detail["code"] == qb.REASON_MANAGER_NOT_IDLE
    assert resp.status_code == qb.REFUSAL_REASONS[detail["code"]].status
    assert detail["retryable"] is qb.REFUSAL_REASONS[detail["code"]].retryable
    assert detail["plan"] == "grid_scan"
    assert detail["item_uid"] == "running-uid"
    # The load-bearing half: the manager was never asked to start.
    assert "queue_start" not in manager.method_names()


def test_start_still_starts_when_nothing_is_running(
    client: TestClient, connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control for the idle gate: an idle snapshot still starts.

    Pairs with the refusal above so the gate cannot quietly become "never
    start" -- the failure mode that would look identical from the refusal
    test's point of view.
    """
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(),
        queue_get={
            "success": True,
            "items": [{"name": "grid_scan", "item_uid": "pending-uid"}],
            "running_item": {},
        },
    )
    install_backend(manager)

    resp = client.post("/queue/start", headers={"X-Launch-Token": _TOKEN})

    assert resp.status_code == 200
    assert resp.json()["started"] is True
    names = manager.method_names()
    # The pending item is kicked off FIRST, then the queue is armed: the start
    # is what runs it now, the arm is what keeps the queue running past it.
    # The order matters on a real manager -- it begins draining the moment
    # autostart flips on, and a queue_start sent after that is refused busy.
    assert names.index("queue_start") < names.index("queue_autostart")
    assert manager.kwargs_for("queue_autostart") == [{"enable": True}]


def test_stop_is_ungated_but_cancelling_a_stop_requires_the_token(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Halting is always allowed; UN-halting re-arms a draining queue and is
    token-gated — an unarmed caller must not be able to reverse a human's stop."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    manager = FakeManager()
    install_backend(manager)

    resp = client.post("/queue/stop")
    assert resp.status_code == 200
    assert resp.json()["stop_pending"] is True
    assert resp.json()["armed"] is False

    unarmed = client.post("/queue/stop", json={"cancel": True})
    assert unarmed.status_code == 403
    assert unarmed.json()["detail"]["code"] == "launch_token_invalid"
    # The withdrawal never reached the manager. The plain stop DISARMED first
    # (autostart off), so nothing added meanwhile could start a fresh drain.
    assert manager.method_names() == ["queue_autostart", "queue_stop"]
    assert manager.kwargs_for("queue_autostart") == [{"enable": False}]

    armed = client.post("/queue/stop", json={"cancel": True}, headers={"X-Launch-Token": _TOKEN})
    assert armed.status_code == 200
    assert armed.json()["stop_pending"] is False
    assert armed.json()["armed"] is True
    # Withdrawal, then re-arm — the reverse of the plain stop's order.
    assert manager.method_names() == [
        "queue_autostart",
        "queue_stop",
        "queue_stop_cancel",
        "queue_autostart",
    ]
    assert manager.kwargs_for("queue_autostart") == [{"enable": False}, {"enable": True}]


def test_stop_on_a_queue_that_is_not_running_is_the_disarm(client: TestClient) -> None:
    """The manager refuses `queue_stop` on an idle queue; that is not a failed
    halt. The disarm already happened, and the response says nothing is
    pending rather than dressing the refusal up as a stop."""

    manager = FakeManager(
        queue_stop=RequestFailedError({}, {"msg": "Queue is not running."}),
    )
    install_backend(manager)

    resp = client.post("/queue/stop")

    assert resp.status_code == 200
    assert resp.json()["stop_pending"] is False
    assert resp.json()["armed"] is False
    assert manager.kwargs_for("queue_autostart") == [{"enable": False}]


def test_clear_drops_every_pending_item_ungated(client: TestClient) -> None:
    manager = FakeManager(queue_clear={"success": True, "msg": "cleared"})
    install_backend(manager)

    resp = client.delete("/queue/items")

    assert resp.status_code == 200
    assert resp.json() == {"cleared": True, "msg": "cleared"}
    # The read is the removal log's: the manager's reply to a clear names
    # nothing it dropped, so the items are listed inside the lock first.
    assert manager.method_names() == ["queue_get", "queue_clear"]


def test_clear_relays_a_manager_refusal_as_409(client: TestClient) -> None:

    manager = FakeManager(queue_clear=RequestFailedError({}, {"msg": "nope"}))
    install_backend(manager)

    resp = client.delete("/queue/items")

    assert resp.status_code == 409


# ---------------------------------------------------------------------------
# DELETE /history — the History card's Clear, ungated
# ---------------------------------------------------------------------------


def test_clear_history_drops_the_managers_history_ungated(client: TestClient) -> None:
    manager = FakeManager(history_clear={"success": True, "msg": "history cleared"})
    install_backend(manager)

    resp = client.delete("/history")

    assert resp.status_code == 200
    assert resp.json() == {"cleared": True, "msg": "history cleared"}
    assert manager.method_names() == ["history_clear"]


def test_clear_history_forgets_the_osprey_side_removals_too(client: TestClient) -> None:
    """The entries the removals masked are gone with the history, so the
    removed set must not linger and mask the NEXT run to reuse an id."""
    manager = FakeManager(history_clear={"success": True, "msg": ""})
    install_backend(manager)
    history_removals.removed_runs().add("run-old")
    assert len(history_removals.removed_runs()) == 1

    assert client.delete("/history").status_code == 200

    assert len(history_removals.removed_runs()) == 0


def test_clear_history_relays_a_manager_refusal_as_409(client: TestClient) -> None:
    manager = FakeManager(history_clear=RequestFailedError({}, {"msg": "nope"}))
    install_backend(manager)

    resp = client.delete("/history")

    assert resp.status_code == 409


def test_status_summary_carries_the_removed_count(client: TestClient) -> None:
    """The one bridge-owned summary key: a removal moves it, so SSE subscribers
    re-read history even though none of the manager's uids moved."""
    manager = FakeManager(
        status=status_doc(), queue_get={"success": True, "items": [], "running_item": {}}
    )
    install_backend(manager)

    assert client.get("/queue").json()["status"]["runs_removed"] == 0
    history_removals.removed_runs().add("run-1")
    assert client.get("/queue").json()["status"]["runs_removed"] == 1


# ---------------------------------------------------------------------------
# POST /queue/abort — the emergency halt, ungated on every axis
# ---------------------------------------------------------------------------


def test_abort_needs_no_token_even_on_an_armed_bridge(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole point of the route. A bridge that HAS a token configured is
    the case that would expose an accidental gate: if the route ever grew one,
    this bare call would 403 instead of aborting."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    manager = FakeManager(
        status=[
            status_doc(manager_state="executing_queue"),
            status_doc(manager_state="paused"),
            status_doc(manager_state="idle"),
        ],
        re_abort={"success": True, "msg": "aborted"},
    )
    install_abort_backend(manager)

    resp = client.post("/queue/abort")

    assert resp.status_code == 200
    body = resp.json()
    assert body["aborted"] is True
    assert body["abort_pending"] is False
    assert body["paused_first"] is True
    assert body["msg"] == "aborted"
    assert "re_abort" in manager.method_names()


@pytest.mark.usefixtures("client")
def test_abort_declares_no_launch_token_header() -> None:
    """Structural, not behavioural: the route takes no token parameter at all,
    so there is nothing for a later "make it consistent with start" edit to
    gate. Read off the OpenAPI schema rather than the source so a header added
    by any means fails this."""
    from osprey.services.bluesky_bridge.app import app as bridge_app

    operation = bridge_app.openapi()["paths"]["/queue/abort"]["post"]
    header_names = {
        param.get("name", "").lower()
        for param in operation.get("parameters", [])
        if param.get("in") == "header"
    }
    assert "x-launch-token" not in header_names, (
        "the emergency abort must not accept a launch token — a halt that can be "
        "refused for a policy reason is a halt with a failure mode"
    )
    # Non-vacuity: the sibling arming route DOES declare one, so this assertion
    # is reading a real distinction rather than an empty parameter list.
    start = bridge_app.openapi()["paths"]["/queue/start"]["post"]
    start_headers = {
        param.get("name", "").lower()
        for param in start.get("parameters", [])
        if param.get("in") == "header"
    }
    assert "x-launch-token" in start_headers


def test_abort_is_not_capability_gated(client: TestClient, connector) -> None:
    """A deployment that somehow has a plan running must be able to stop it,
    whatever its capability record says. `queue_add` refuses on a mock
    connector; the abort deliberately does not."""
    connector(IN_PROCESS)
    manager = FakeManager(
        status=[status_doc(manager_state="paused"), status_doc(manager_state="idle")]
    )
    install_abort_backend(manager)

    resp = client.post("/queue/abort")

    assert resp.status_code == 200
    assert resp.json()["aborted"] is True


def test_abort_with_nothing_running_is_a_409_nothing_running(client: TestClient) -> None:
    manager = FakeManager(status=status_doc(manager_state="idle"))
    install_abort_backend(manager)

    resp = client.post("/queue/abort")

    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "nothing_running"
    # Nothing is issued at all: not the pause, not the abort, and not the read
    # that names what was stopped — there is nothing to name.
    assert manager.method_names() == ["status"]


def test_abort_that_never_pauses_is_a_503_that_says_nothing_stopped(
    client: TestClient,
) -> None:
    """The refusal an operator reads while a machine may still be running. It
    must carry its own code and say plainly that nothing was aborted."""
    manager = FakeManager(status=status_doc(manager_state="executing_queue"))
    install_abort_backend(manager)

    resp = client.post("/queue/abort")

    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail["code"] == "abort_pause_timeout"
    assert "NOTHING WAS ABORTED" in detail["detail"]


def test_abort_on_an_unreachable_manager_is_a_503(client: TestClient) -> None:
    manager = FakeManager(status=RequestTimeoutError("silent", {}))
    install_abort_backend(manager)

    resp = client.post("/queue/abort")

    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "manager_unreachable"


def test_abort_refused_by_the_manager_is_a_409(client: TestClient) -> None:
    manager = FakeManager(
        status=status_doc(manager_state="paused"),
        re_abort=RequestFailedError("cannot abort", {}),
    )
    install_abort_backend(manager)

    resp = client.post("/queue/abort")

    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "queue_request_rejected"


def test_an_abort_whose_first_disarm_was_skipped_still_disarms(client: TestClient) -> None:
    """The read ahead of the first disarm got no answer, so that disarm was not
    sent. The aborted plan is back in the queue: the route turns autostart off."""
    manager = FakeManager(
        status=[status_doc(manager_state="paused"), status_doc(manager_state="idle")],
        queue_get=RequestTimeoutError("silent", {}),
    )
    install_abort_backend(manager)

    resp = client.post("/queue/abort")

    assert resp.status_code == 200
    assert manager.kwargs_for("queue_autostart") == [{"enable": False}]
    names = manager.method_names()
    assert names.index("re_abort") < names.index("queue_autostart")


async def test_abort_pushes_the_state_change_to_sse_subscribers() -> None:
    """The panel learns what happened from the stream, not from the response.

    An abort moves `manager_state` and `running_item_uid`, both in the poller's
    diffed summary, so no extra broadcast plumbing is needed -- and
    `_notify_change` means the frame does not wait a full ~1s tick. Follows the
    white-box `_subscribe()` precedent (`test_draft_launch_state.py`): one
    event loop, no streaming client to deadlock against.
    """
    manager = FakeManager(
        status=[
            status_doc(manager_state="executing_queue", running_item_uid="u1"),  # hello
            status_doc(manager_state="executing_queue", running_item_uid="u1"),  # abort: first
            status_doc(manager_state="paused", running_item_uid="u1"),  # abort: pause poll
            status_doc(  # abort: final read, and every poll after
                manager_state="idle", running_item_uid=None, plan_history_uid="h-2"
            ),
        ],
        queue_get={"success": True, "items": [], "running_item": {}},
    )
    install_abort_backend(manager)

    subscriber, hello = await queue._subscribe()
    try:
        assert hello["status"]["manager_state"] == "executing_queue"

        result = await queue.abort_running_plan()
        assert result["aborted"] is True

        frame = await asyncio.wait_for(subscriber.get(), timeout=5)
    finally:
        await queue._unsubscribe(subscriber)

    assert frame["type"] == "queue"
    assert frame["status"]["manager_state"] == "idle"
    assert frame["status"]["running_item_uid"] is None


def test_stop_cancel_on_an_unarmed_bridge_is_503(client: TestClient) -> None:
    manager = FakeManager()
    install_backend(manager)

    resp = client.post("/queue/stop", json={"cancel": True})

    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "launch_token_required"
    assert manager.calls == []


# ---------------------------------------------------------------------------
# Lifespan backend ownership
# ---------------------------------------------------------------------------


def test_lifespan_leaves_a_pre_injected_backend_to_its_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend set before startup belongs to whoever set it: the lifespan
    neither opens its environment nor closes it on shutdown. Closing another
    owner's handle would break a test (or bespoke deploy wiring) that is still
    using it after the app comes down."""
    monkeypatch.delenv(qb.QSERVER_CONTROL_ADDRESS_ENV, raising=False)
    manager = FakeManager(status=status_doc())
    backend = install_backend(manager)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    assert manager.closed is False
    assert "environment_open" not in manager.method_names()
    assert app_module.get_queue_backend() is backend


def test_lifespan_closes_the_backend_it_built_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """The converse: with nothing injected, the backend the lifespan lazily
    built while serving is the lifespan's to close — and the singleton is
    cleared so the next startup builds fresh."""
    monkeypatch.delenv(qb.QSERVER_CONTROL_ADDRESS_ENV, raising=False)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert app_module.get_queue_backend() is not None

    assert app_module._queue_backend is None


# ---------------------------------------------------------------------------
# Race tests — the FR4 lock, driven deterministically on one event loop
# ---------------------------------------------------------------------------


class GatedManager:
    """A manager whose armed-path calls block on test-controlled events.

    ``queue_autostart`` — the arming call a start makes first, and the only
    one it makes on an empty queue — signals ``start_entered`` and then waits
    for ``release_start`` while the caller holds the arming lock — the window
    the race tests interleave an unarmed add into. ``item_add`` optionally
    waits for ``release_add`` the same way. The status document reports the
    autostart flag once the arm completes, exactly like a real manager.
    """

    def __init__(self, *, gate_add: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.manager_state = "idle"
        self.autostart_enabled = False
        self.start_entered = asyncio.Event()
        self.release_start = asyncio.Event()
        self.add_entered = asyncio.Event()
        self.release_add = asyncio.Event()
        self._gate_add = gate_add

    async def status(self, *, reload: bool = False) -> dict[str, Any]:
        self.calls.append(("status", {"reload": reload}))
        return status_doc(
            manager_state=self.manager_state, queue_autostart_enabled=self.autostart_enabled
        )

    async def queue_autostart(self, *, enable: bool) -> dict[str, Any]:
        self.calls.append(("queue_autostart", {"enable": enable}))
        self.start_entered.set()
        await self.release_start.wait()
        self.autostart_enabled = enable
        return {"success": True, "msg": ""}

    async def queue_start(self) -> dict[str, Any]:
        self.calls.append(("queue_start", {}))
        self.manager_state = "starting_queue"
        return {"success": True, "msg": ""}

    async def item_add(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("item_add", kwargs))
        self.add_entered.set()
        if self._gate_add:
            await self.release_add.wait()
        return {"success": True, "item": {"item_uid": "u1"}}

    async def item_remove(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("item_remove", kwargs))
        return {"success": True}

    async def queue_get(self) -> dict[str, Any]:
        self.calls.append(("queue_get", {}))
        return {"success": True, "items": [], "running_item": {}}

    async def plans_allowed(self) -> dict[str, Any]:
        self.calls.append(("plans_allowed", {}))
        return {"success": True, "plans_allowed": {}}

    async def close(self) -> None:
        pass

    def method_names(self) -> list[str]:
        return [name for name, _ in self.calls]


async def test_race_unarmed_add_loses_to_an_in_flight_armed_start(
    connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An armed start holds the arming lock; a concurrent unarmed add must
    wait for it and then be refused — 403, no item ever added, revision not
    consumed. The FR4 acceptance race, deterministic via event gates."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = GatedManager()
    app_module.set_queue_backend(QueueBackend(manager))
    revision = await _make_draft_direct()

    start_task = asyncio.create_task(queue.start_queue(x_launch_token=_TOKEN))
    await asyncio.wait_for(manager.start_entered.wait(), timeout=2)
    # The start now holds the arming lock, blocked inside queue_start.

    add_task = asyncio.create_task(
        queue.add_queue_item(queue.QueueAddRequest(draft_revision=revision), x_launch_token="")
    )
    # Give the add every chance to run: it must park on the lock, never reach
    # the manager while the start is in flight.
    for _ in range(10):
        await asyncio.sleep(0)
    assert "item_add" not in manager.method_names()

    manager.release_start.set()
    assert (await start_task)["started"] is True

    with pytest.raises(HTTPException) as excinfo:
        await add_task
    assert excinfo.value.status_code == 403
    assert excinfo.value.detail["code"] == "launch_token_invalid"
    # Idle but ARMED: the arm alone makes the unarmed add an execution.
    assert excinfo.value.detail["manager_state"] == "idle"
    assert manager.autostart_enabled is True

    assert "item_add" not in manager.method_names()
    assert draft._launching == set()
    assert draft._last_launched_revision == 0


async def test_race_pending_start_waits_for_the_unarmed_add_critical_section(
    connector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reverse interleaving: an unarmed add on an idle queue holds the
    lock; an armed start queues up behind it. The add completes — including
    its post-add re-check — strictly before the start begins, so the add is
    legitimately pre-start (idle at both checks) and both succeed."""
    monkeypatch.setenv(_TOKEN_ENV, _TOKEN)
    connector("virtual_accelerator")
    manager = GatedManager(gate_add=True)
    app_module.set_queue_backend(QueueBackend(manager))
    revision = await _make_draft_direct()

    add_task = asyncio.create_task(
        queue.add_queue_item(queue.QueueAddRequest(draft_revision=revision), x_launch_token="")
    )
    await asyncio.wait_for(manager.add_entered.wait(), timeout=2)
    # The add now holds the arming lock, blocked inside item_add.

    start_task = asyncio.create_task(queue.start_queue(x_launch_token=_TOKEN))

    # Let the start run all the way to the arming lock: its pre-lock
    # environment probing stops issuing manager calls once it parks there.
    async def _settled() -> None:
        while True:
            count = len(manager.calls)
            for _ in range(20):
                await asyncio.sleep(0)
            if len(manager.calls) == count:
                return

    await asyncio.wait_for(_settled(), timeout=2)
    assert "queue_start" not in manager.method_names()
    calls_before_release = len(manager.calls)

    manager.release_add.set()
    manager.release_start.set()

    add_result = await add_task
    start_result = await asyncio.wait_for(start_task, timeout=2)

    assert add_result["item"] == {"item_uid": "u1"}
    assert start_result["started"] is True
    assert "item_remove" not in manager.method_names()

    # Serialization on the wire, exactly: everything after the release point
    # is the add's post-add re-check (a reloaded status read), then the
    # start's in-lock section, ending in the arm (this manager's queue_get
    # reports nothing pending, so no queue_start follows it) — nothing
    # interleaves. Deleting the re-check makes this fail (the tail would begin
    # with queue_get).
    tail = manager.calls[calls_before_release:]
    assert [name for name, _ in tail] == ["status", "queue_get", "plans_allowed", "queue_autostart"]
    assert tail[0] == ("status", {"reload": True})

    # The revision was consumed exactly once.
    assert draft._last_launched_revision == revision
    assert draft._launching == set()


async def test_race_concurrent_enqueues_of_one_revision_yield_one_item(connector) -> None:
    """Two unarmed enqueues pinning the same revision race: the reservation
    taken inside `check_launchable`'s critical section admits exactly one."""
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}}
    )
    app_module.set_queue_backend(QueueBackend(manager))
    revision = await _make_draft_direct()

    async def _try() -> Any:
        try:
            return await queue.add_queue_item(
                queue.QueueAddRequest(draft_revision=revision), x_launch_token=""
            )
        except HTTPException as exc:
            return exc

    first, second = await asyncio.gather(_try(), _try())
    outcomes = {type(first).__name__, type(second).__name__}

    assert outcomes == {"dict", "HTTPException"}
    refusal = first if isinstance(first, HTTPException) else second
    assert refusal.status_code == 409
    assert refusal.detail["code"] == "draft_revision_already_launched"
    assert len(manager.kwargs_for("item_add")) == 1


# ---------------------------------------------------------------------------
# GET /queue/events — SSE
# ---------------------------------------------------------------------------


def _parse_frame(raw: str) -> dict[str, Any]:
    assert raw.startswith("data: ")
    return json.loads(raw[len("data: ") :])


async def test_sse_hello_then_change_frame_on_status_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(queue, "_POLL_INTERVAL_S", 0.01)
    manager = FakeManager(
        status=status_doc(),
        queue_get={"success": True, "items": [], "running_item": {}},
    )
    app_module.set_queue_backend(QueueBackend(manager))

    resp = await queue.queue_events()
    gen = resp.body_iterator
    try:
        hello = _parse_frame(await gen.__anext__())
        assert hello["type"] == "hello"
        assert hello["status"]["available"] is True
        assert hello["items"] == []

        # The queue changes out-of-band (an item appears, the queue uid moves):
        # the poller must notice within a tick and push a full snapshot frame.
        manager.responses["status"] = status_doc(items_in_queue=1, plan_queue_uid="q-2")
        manager.responses["queue_get"] = {
            "success": True,
            "items": [{"item_uid": "a"}],
            "running_item": {},
        }

        frame = _parse_frame(await asyncio.wait_for(gen.__anext__(), timeout=2))
        assert frame["type"] == "queue"
        assert frame["status"]["items_in_queue"] == 1
        assert frame["items"] == [{"item_uid": "a"}]
    finally:
        await gen.aclose()

    # Last subscriber gone: the poller is stopped and the registry empty.
    assert queue._subscribers == set()
    assert queue._poller_task is None


async def test_sse_poller_diffs_on_the_status_summary() -> None:
    """White-box: an unchanged summary broadcasts nothing; a changed one
    broadcasts exactly one full-snapshot frame."""
    manager = FakeManager(
        status=status_doc(), queue_get={"success": True, "items": [], "running_item": {}}
    )
    app_module.set_queue_backend(QueueBackend(manager))
    subscriber: asyncio.Queue[Any] = asyncio.Queue()
    queue._subscribers.add(subscriber)

    await queue._poll_once()
    assert subscriber.qsize() == 1  # first poll always differs from the empty cache
    subscriber.get_nowait()

    await queue._poll_once()
    assert subscriber.qsize() == 0  # nothing changed, nothing broadcast

    manager.responses["status"] = status_doc(manager_state="executing_queue")
    await queue._poll_once()
    assert subscriber.qsize() == 1
    frame = subscriber.get_nowait()
    assert frame["status"]["manager_state"] == "executing_queue"


async def test_sse_reports_manager_outage_as_unavailable() -> None:
    manager = FakeManager(status=RequestTimeoutError("no answer", {}))
    app_module.set_queue_backend(QueueBackend(manager))
    subscriber: asyncio.Queue[Any] = asyncio.Queue()
    queue._subscribers.add(subscriber)

    await queue._poll_once()

    frame = subscriber.get_nowait()
    assert frame["status"]["available"] is False
    assert frame["status"]["reason"] == qb.REASON_MANAGER_UNREACHABLE
    assert frame["items"] == []


def _queue_doc(uid: str, *names: str) -> dict[str, Any]:
    """The manager's answer to `queue_get`: the list, and the uid of that list."""
    return {
        "success": True,
        "items": [{"name": name, "item_uid": f"u-{name}"} for name in names],
        "running_item": {},
        "plan_queue_uid": uid,
    }


def _subscribed(manager: FakeManager) -> asyncio.Queue[Any]:
    app_module.set_queue_backend(QueueBackend(manager))
    subscriber: asyncio.Queue[Any] = asyncio.Queue()
    queue._subscribers.add(subscriber)
    return subscriber


def _assert_unknown(frame: dict[str, Any], reason: str) -> None:
    """The frame claims nothing about the queue, and names none to start."""
    assert frame["status"]["available"] is False
    assert frame["status"]["reason"] == reason
    assert frame["status"]["retryable"] is True
    assert frame["status"]["plan_queue_uid"] is None
    assert frame["items"] == []
    assert frame["running_item"] is None


async def test_sse_reports_an_unread_list_as_unknown_until_it_is_read() -> None:
    """The status never changes here, so only the frame that went out, and not
    the status behind it, may decide whether the list is still owed."""
    unanswered = RequestTimeoutError("no answer", {})
    manager = FakeManager(
        status=status_doc(items_in_queue=2, plan_queue_uid="q-7"),
        queue_get=[unanswered, unanswered, _queue_doc("q-7", "grid_scan", "orm")],
    )
    subscriber = _subscribed(manager)

    for _ in range(4):
        await queue._poll_once()

    frames = [subscriber.get_nowait() for _ in range(subscriber.qsize())]
    # The outage is said once, the list once, and then nothing changed.
    assert len(frames) == 2
    _assert_unknown(frames[0], qb.REASON_MANAGER_UNREACHABLE)
    assert "queue_get" in frames[0]["status"]["detail"]
    assert frames[1]["status"]["available"] is True
    assert frames[1]["status"]["plan_queue_uid"] == "q-7"
    assert [item["name"] for item in frames[1]["items"]] == ["grid_scan", "orm"]


async def test_sse_hello_reports_an_unread_list_as_unknown() -> None:
    manager = FakeManager(
        status=status_doc(items_in_queue=2, plan_queue_uid="q-7"),
        queue_get=RequestTimeoutError("no answer", {}),
    )
    app_module.set_queue_backend(QueueBackend(manager))

    resp = await queue.queue_events()
    gen = resp.body_iterator
    try:
        hello = _parse_frame(await gen.__anext__())
    finally:
        await gen.aclose()

    assert hello["type"] == "hello"
    _assert_unknown(hello, qb.REASON_MANAGER_UNREACHABLE)


async def test_sse_never_pairs_a_list_with_the_uid_of_another_queue() -> None:
    manager = FakeManager(
        status=status_doc(items_in_queue=1, plan_queue_uid="q-7"),
        queue_get=_queue_doc("q-8", "grid_scan", "orm"),
    )
    subscriber = _subscribed(manager)

    await queue._poll_once()

    _assert_unknown(subscriber.get_nowait(), qb.REASON_QUEUE_CHANGED_WHILE_READ)

    # The status names the queue that was listed: the list goes out.
    manager.responses["status"] = status_doc(items_in_queue=2, plan_queue_uid="q-8")
    await queue._poll_once()

    frame = subscriber.get_nowait()
    assert frame["status"]["plan_queue_uid"] == "q-8"
    assert [item["name"] for item in frame["items"]] == ["grid_scan", "orm"]


async def test_sse_a_queue_that_moved_between_the_two_reads_is_read_again_at_once() -> None:
    """An ordinary change can land between the status read and the list read.
    The panel gets the new queue in that same tick, not a second of unknown."""
    manager = FakeManager(
        status=[
            status_doc(items_in_queue=1, plan_queue_uid="q-7"),
            status_doc(items_in_queue=2, plan_queue_uid="q-8"),
        ],
        queue_get=_queue_doc("q-8", "grid_scan", "orm"),
    )
    subscriber = _subscribed(manager)

    await queue._poll_once()
    await queue._poll_once()

    assert subscriber.qsize() == 1
    frame = subscriber.get_nowait()
    assert frame["status"]["plan_queue_uid"] == "q-8"
    assert frame["status"]["items_in_queue"] == 2
    assert len(frame["items"]) == 2


async def test_sse_an_empty_queue_is_known_and_names_its_uid() -> None:
    subscriber = _subscribed(
        FakeManager(status=status_doc(plan_queue_uid="q-7"), queue_get=_queue_doc("q-7"))
    )

    await queue._poll_once()

    frame = subscriber.get_nowait()
    assert frame["status"]["available"] is True
    assert frame["status"]["plan_queue_uid"] == "q-7"
    assert frame["items"] == []


async def test_sse_reports_a_bridge_with_no_queue_server_as_not_retryable() -> None:
    app_module.set_queue_backend(QueueBackend(None))
    subscriber: asyncio.Queue[Any] = asyncio.Queue()
    queue._subscribers.add(subscriber)

    await queue._poll_once()

    status = subscriber.get_nowait()["status"]
    assert status["available"] is False
    assert status["reason"] == qb.REASON_MANAGER_NOT_CONFIGURED
    assert status["retryable"] is False
    assert status["detail"] == qb.MANAGER_NOT_CONFIGURED_DETAIL


def test_bridge_mutations_nudge_the_sse_poller(client: TestClient) -> None:
    manager = FakeManager(item_remove={"success": True})
    install_backend(manager)
    queue._change_event.clear()

    assert client.delete("/queue/items/u1").status_code == 200

    assert queue._change_event.is_set()


# ---------------------------------------------------------------------------
# The owner on a relayed item
# ---------------------------------------------------------------------------

_OWNER = "alice-b"


def _owned_item(uid: str = "u1") -> dict[str, Any]:
    """A queued item as a lane this deployment deploys holds it.

    The owner is the reserved kwarg, because those kwargs are the ``plan_kwargs``
    the worker hands the plan wrapper — the only path by which a run learns whose
    it is. The item carries it all the way to the worker; what the bridge relays
    is what `queue._public_item` makes of it.
    """
    return {
        "item_uid": uid,
        "item_type": "plan",
        "name": "grid_scan",
        "kwargs": {**_GRID_SCAN_ARGS, qb.RESERVED_OWNER_KWARG: _OWNER},
        "meta": {qb.RUN_ID_META_KEY: "run-1"},
    }


def test_public_item_lifts_the_owner_kwarg_and_never_relays_it() -> None:
    public = queue._public_item(_owned_item())

    assert public["owner"] == _OWNER
    # The reserved key is not a plan argument: a client that replayed one would
    # be claiming to be somebody.
    assert public["kwargs"] == _GRID_SCAN_ARGS


def test_public_item_lifts_the_owner_an_external_worker_lane_stamped_on_the_meta() -> None:
    """A facility RE Manager validates every add against the plan's own
    signature, so an external-worker lane carries no reserved kwarg to lift —
    the owner is on the item's metadata, and the relayed shape is the same."""
    item = {
        "item_uid": "u1",
        "name": "count",
        "kwargs": {"num": 3},
        "meta": {qb.RUN_ID_META_KEY: "run-1", qb.OWNER_META_KEY: _OWNER},
    }

    public = queue._public_item(item)

    assert public["owner"] == _OWNER
    assert public["kwargs"] == {"num": 3}


def test_public_item_names_no_owner_for_a_plan_that_reached_the_queue_unnamed() -> None:
    """The queue port is the facility's, so a plan can reach the manager from
    outside OSPREY. Such an item is attributed to nobody, and gets no ``owner``
    key to be attributed with."""
    unowned = {"item_uid": "u9", "name": "count", "kwargs": {"num": 3}}

    assert "owner" not in queue._public_item(unowned)
    # Nothing to project: the manager's own object is what goes on the wire.
    assert queue._public_item(unowned) is unowned


def test_public_item_does_not_mutate_the_owned_item_it_was_given() -> None:
    """The projection is for the wire. The item itself still has to reach the
    worker carrying the kwarg the plan wrapper binds."""
    item = _owned_item()

    queue._public_item(item)

    assert item["kwargs"][qb.RESERVED_OWNER_KWARG] == _OWNER


def test_public_item_lifts_the_owner_on_a_history_entry() -> None:
    """A finished item takes the same projection as a pending one, so a history
    reader is told who ran the plan and is still never handed the reserved key."""
    finished = {**_owned_item("u3"), "result": {"exit_status": "completed", "run_uids": ["r-1"]}}

    public = queue._public_item(finished)

    assert public["owner"] == _OWNER
    assert public["kwargs"] == _GRID_SCAN_ARGS
    assert public["result"]["exit_status"] == "completed"


def test_get_queue_shows_the_owner_and_never_the_reserved_kwarg(client: TestClient) -> None:
    install_backend(
        FakeManager(
            status=status_doc(items_in_queue=1, running_item_uid="u2"),
            queue_get={
                "success": True,
                "items": [_owned_item("u1")],
                "running_item": _owned_item("u2"),
            },
        )
    )

    resp = client.get("/queue")

    assert resp.status_code == 200
    body = resp.json()
    (relayed,) = body["items"]
    assert relayed["owner"] == _OWNER
    assert relayed["kwargs"] == _GRID_SCAN_ARGS
    assert body["running_item"]["owner"] == _OWNER
    assert qb.RESERVED_OWNER_KWARG not in resp.text


async def test_an_sse_frame_shows_the_owner_and_never_the_reserved_kwarg() -> None:
    manager = FakeManager(
        status=status_doc(items_in_queue=1),
        queue_get={"success": True, "items": [_owned_item("u1")], "running_item": {}},
    )
    app_module.set_queue_backend(QueueBackend(manager))
    subscriber: asyncio.Queue[Any] = asyncio.Queue()
    queue._subscribers.add(subscriber)

    await queue._poll_once()

    frame = subscriber.get_nowait()
    (streamed,) = frame["items"]
    assert streamed["owner"] == _OWNER
    assert streamed["kwargs"] == _GRID_SCAN_ARGS
    assert qb.RESERVED_OWNER_KWARG not in json.dumps(frame)


def test_the_add_response_shows_the_owner_and_never_the_reserved_kwarg(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    install_backend(
        FakeManager(status=status_doc(), item_add={"success": True, "item": _owned_item("u1")})
    )
    revision = _make_draft(client)

    resp = client.post("/queue/items", json={"draft_revision": revision})

    assert resp.status_code == 200, resp.text
    assert resp.json()["item"]["owner"] == _OWNER
    assert qb.RESERVED_OWNER_KWARG not in resp.text


def test_the_move_and_remove_responses_show_the_owner(client: TestClient) -> None:
    """The two mutation echoes are the same relay: a panel that renders the
    returned item renders it exactly as it renders a queue row."""
    install_backend(
        FakeManager(
            item_move={"success": True, "item": _owned_item("u1")},
            item_remove={"success": True, "item": _owned_item("u1")},
        )
    )

    moved = client.post("/queue/items/u1/move", json={"before_uid": "u2"})
    removed = client.delete("/queue/items/u1")

    assert moved.json()["item"]["owner"] == _OWNER
    assert removed.json()["item"]["owner"] == _OWNER
    assert qb.RESERVED_OWNER_KWARG not in moved.text
    assert qb.RESERVED_OWNER_KWARG not in removed.text


# ---------------------------------------------------------------------------
# The tool call that queued an item
# ---------------------------------------------------------------------------


def test_the_add_route_passes_the_call_headers(client: TestClient, connector) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}}
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post(
        "/queue/items",
        json={"draft_revision": revision},
        headers={"X-Osprey-Conversation": "conv-7", "X-Osprey-Tool-Use-Id": "toolu_7"},
    )

    assert resp.status_code == 200, resp.text
    (add_kwargs,) = manager.kwargs_for("item_add")
    meta = add_kwargs["item"]["meta"]
    assert meta[qb.SESSION_META_KEY] == "conv-7"
    assert meta[qb.TOOL_USE_META_KEY] == "toolu_7"


def test_a_malformed_call_header_costs_the_attribution_not_the_add(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    manager = FakeManager(
        status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}}
    )
    install_backend(manager)
    revision = _make_draft(client)

    resp = client.post(
        "/queue/items",
        json={"draft_revision": revision},
        headers={"X-Osprey-Conversation": "conv-7", "X-Osprey-Tool-Use-Id": "bad id/../x"},
    )

    assert resp.status_code == 200, resp.text
    (add_kwargs,) = manager.kwargs_for("item_add")
    meta = add_kwargs["item"]["meta"]
    assert meta[qb.SESSION_META_KEY] == "conv-7"
    assert qb.TOOL_USE_META_KEY not in meta


# ---------------------------------------------------------------------------
# Re-adding a draft revision after an abort
#
# A revision is consumed once. An abort gives it back: the plan the operator
# stopped can go on the queue again from the unchanged draft, with no edit.
# Only once its interrupted copy has left the queue, and only once per abort.
# ---------------------------------------------------------------------------


def _add_and_abort(client: TestClient, *, stopped_run_id: str | None = None) -> tuple[int, str]:
    """Add the draft, then abort the run it launched; return its revision and run id."""
    install_backend(
        FakeManager(status=status_doc(), item_add={"success": True, "item": {"item_uid": "u1"}})
    )
    revision = _make_draft(client)
    added = client.post("/queue/items", json={"draft_revision": revision})
    assert added.status_code == 200
    run_id = added.json()["run_id"]

    running = {"item_uid": "u1", "meta": {qb.RUN_ID_META_KEY: stopped_run_id or run_id}}
    install_abort_backend(
        FakeManager(
            status=[
                status_doc(manager_state="executing_queue", running_item_uid="u1"),
                status_doc(manager_state="paused", running_item_uid="u1"),
                status_doc(manager_state="idle"),
            ],
            queue_get={"success": True, "items": [], "running_item": running},
            re_abort={"success": True, "msg": "aborted"},
        )
    )
    assert client.post("/queue/abort").status_code == 200
    return revision, run_id


def _queue_holding(*items: dict[str, Any], running: dict[str, Any] | None = None) -> FakeManager:
    manager = FakeManager(
        status=status_doc(items_in_queue=len(items)),
        queue_get={"success": True, "items": list(items), "running_item": running or {}},
        item_add={"success": True, "item": {"item_uid": "u2"}},
    )
    install_backend(manager)
    return manager


def test_after_an_abort_the_unchanged_draft_revision_can_be_added_again(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    revision, run_id = _add_and_abort(client)
    manager = _queue_holding()

    again = client.post("/queue/items", json={"draft_revision": revision})

    assert again.status_code == 200, again.json()
    body = again.json()
    assert body["revision"] == revision
    assert body["run_id"] != run_id
    assert len(manager.kwargs_for("item_add")) == 1


def test_a_revision_re_added_after_an_abort_is_consumed_again(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    revision, _ = _add_and_abort(client)
    _queue_holding()
    assert client.post("/queue/items", json={"draft_revision": revision}).status_code == 200

    third = client.post("/queue/items", json={"draft_revision": revision})

    assert third.status_code == 409
    assert third.json()["detail"]["code"] == "draft_revision_already_launched"


def test_after_an_abort_the_revision_is_refused_while_its_interrupted_copy_is_queued(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    revision, run_id = _add_and_abort(client)
    requeued = {
        "item_uid": "u1-copy",
        "meta": {qb.RUN_ID_META_KEY: run_id},
        "result": {"exit_status": "aborted"},
    }
    manager = _queue_holding(requeued)

    again = client.post("/queue/items", json={"draft_revision": revision})

    assert again.status_code == 409
    detail = again.json()["detail"]
    assert detail["code"] == "draft_revision_already_launched"
    assert "u1-copy" in detail["detail"]
    assert manager.kwargs_for("item_add") == []
    # Refused before anything reached the queue, so the revision is still
    # free once the copy is removed.
    _queue_holding()
    assert client.post("/queue/items", json={"draft_revision": revision}).status_code == 200


def test_after_an_abort_the_revision_is_refused_while_its_run_is_still_running(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    revision, run_id = _add_and_abort(client)
    manager = _queue_holding(running={"item_uid": "u1", "meta": {qb.RUN_ID_META_KEY: run_id}})

    again = client.post("/queue/items", json={"draft_revision": revision})

    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "draft_revision_already_launched"
    assert manager.kwargs_for("item_add") == []


def test_an_abort_of_another_run_does_not_give_the_revision_back(
    client: TestClient, connector
) -> None:
    connector("virtual_accelerator")
    revision, _ = _add_and_abort(client, stopped_run_id="some-other-run")
    _queue_holding()

    again = client.post("/queue/items", json={"draft_revision": revision})

    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "draft_revision_already_launched"
