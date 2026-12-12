"""The switch mover: ``POST /api/safety-switches/{name}`` on both backends.

The route validates a move once, before any backend sees it, then hands it to
the live-switches service through the door-service relay (a terminal whose
switch store is the service's read-only record) or to the memory store (a bare
launch). The service here is the real one, mounted in-process behind the
terminal's shared client, over a store under ``tmp_path`` provisioned the way
the deployment provisions it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from osprey.interfaces.common_middleware import PANEL_ADMISSION_STATE_KEY
from osprey.interfaces.live_switches import (
    CODE_REVIEW_SWITCH,
    RECORD_NAME,
    SERVICE_NAME,
    STORE_ROOT_ENV,
    WATCHDOG_SWITCH,
)
from osprey.interfaces.live_switches import app as service
from osprey.interfaces.live_switches.store import UNREADABLE, read_record
from osprey.interfaces.web_auth import PANEL_TIER_ROUTES, WebCredentials
from osprey.interfaces.web_terminal.routes.safety_switches import (
    AUDIT_SUBJECT_SAFETY_SWITCH,
    SAFETY_SWITCH_FRAME,
)
from osprey.interfaces.web_terminal.routes.safety_switches import router as switch_router
from osprey.interfaces.web_terminal.safety_switches import (
    MemoryStore,
    SafetySwitches,
    ServiceStore,
)

from .conftest import bare_route_app

pytestmark = pytest.mark.slow

ADMIN = "carol"
SECRET = "terminal-secret-" + "s" * 32
SERVICE_URL = "http://127.0.0.1:8297"
URL = f"/api/safety-switches/{WATCHDOG_SWITCH}"
UNREACHABLE = "The live switches could not be reached, so nothing was changed."


@pytest.fixture(autouse=True)
def _no_env_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(STORE_ROOT_ENV, raising=False)


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every audit line filed in this process, as the fields handed to the writer."""
    lines: list[dict[str, Any]] = []

    def record(**fields: Any) -> str:
        lines.append(fields)
        return "entry"

    monkeypatch.setattr("osprey.audit.writer.record", record)
    return lines


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """The service's store: one directory per admin login."""
    root = tmp_path / "store"
    (root / ADMIN).mkdir(parents=True)
    return root


class _Owner:
    """Stamp the owner the gate would mint, as ``WebAuthMiddleware`` does."""

    def __init__(self, app: Any, owner: str) -> None:
        self.app, self.owner = app, owner

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            scope.setdefault("state", {})["osprey_owner"] = self.owner
        await self.app(scope, receive, send)


class _PanelAdmission:
    """Stamp the gate's panel-token admission mark on requests carrying ``x-panel``."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and (b"x-panel", b"1") in scope.get("headers", []):
            scope.setdefault("state", {})[PANEL_ADMISSION_STATE_KEY] = True
        await self.app(scope, receive, send)


class Calls:
    """An ASGI app in front of the service that counts the calls reaching it."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.bodies: list[Any] = []

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        chunks: list[bytes] = []
        more = True
        while more:
            message = await receive()
            chunks.append(message.get("body", b""))
            more = message.get("more_body", False)
        raw = b"".join(chunks)
        self.bodies.append(json.loads(raw) if raw else None)
        sent = False

        async def replay() -> dict:
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": raw, "more_body": False}

        await self.app(scope, replay, send)


def service_app(store: Path) -> Any:
    app = service.create_app(env={STORE_ROOT_ENV: str(store)})
    app.state.web_credentials = WebCredentials(
        operator_secret="service-secret-" + "o" * 32,
        panel_token="service-panel-" + "p" * 32,
        roster_secrets=(SECRET,),
        roster_owners=(ADMIN,),
    )
    return app


def _unreachable() -> httpx.MockTransport:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    return httpx.MockTransport(refuse)


def terminal(
    switches: SafetySwitches,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    admin: bool = True,
) -> TestClient:
    """The admin terminal's switch routes; with ``transport``, the service is declared."""
    state: dict[str, Any] = {
        "web_credentials": WebCredentials(
            operator_secret=SECRET,
            panel_token="terminal-panel-" + "p" * 32,
            roster_secrets=(),
            roster_owners=(),
        )
    }
    if transport is not None:
        state["custom_panels"] = [{"id": SERVICE_NAME, "url": SERVICE_URL, "configDefined": True}]
        state["proxy_client"] = httpx.AsyncClient(transport=transport, trust_env=False)
    app = bare_route_app(
        switch_router,
        safety_switches=switches,
        terminal_user=ADMIN,
        config_panel_enabled=admin,
        **state,
    )
    app.add_middleware(_PanelAdmission)
    app.add_middleware(_Owner, owner=ADMIN)
    return TestClient(app)


def _registered(store: ServiceStore | MemoryStore) -> SafetySwitches:
    switches = SafetySwitches(store)
    switches.register(WATCHDOG_SWITCH, "Safety watchdog")
    switches.register(CODE_REVIEW_SWITCH, "Code review")
    return switches


def memory() -> tuple[TestClient, SafetySwitches]:
    switches = _registered(MemoryStore())
    return terminal(switches), switches


def wired(store: Path) -> tuple[TestClient, SafetySwitches, Calls]:
    """The admin terminal over the service's record, with the service declared."""
    switches = _registered(ServiceStore(store / ADMIN))
    calls = Calls(service_app(store))
    return terminal(switches, transport=httpx.ASGITransport(app=calls)), switches, calls


def _raw(client: TestClient, text: str, **headers: str) -> httpx.Response:
    return client.post(
        URL, content=text.encode(), headers={"content-type": "application/json", **headers}
    )


def _switch_lines(audit: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line for line in audit if line.get("subject") == AUDIT_SUBJECT_SAFETY_SWITCH]


def _service_lines(audit: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line for line in audit if line.get("subject") == service.AUDIT_SUBJECT_MOVE]


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != ".lock"
    }


BAD_HOURS = ["Infinity", "-Infinity", "NaN", "0", "-2", "1e12"]


# ---------------------------------------------------------------------------
# Validation comes before any backend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hours", BAD_HOURS)
def test_bad_hours_answer_422_and_reach_no_backend_memory(
    hours: str, audit: list[dict[str, Any]]
) -> None:
    client, switches = memory()
    with client:
        answer = _raw(client, f'{{"state": "off", "hours": {hours}}}')
    assert answer.status_code == 422
    assert isinstance(answer.json()["detail"], str)
    assert switches.is_on(WATCHDOG_SWITCH)
    assert switches.store.history() == []
    [line] = _switch_lines(audit)
    assert line["decision"] == "refused"
    assert line["reason"] == "invalid_move"


@pytest.mark.parametrize("hours", BAD_HOURS)
def test_bad_hours_answer_422_and_reach_no_backend_service(hours: str, store: Path) -> None:
    client, switches, calls = wired(store)
    with client:
        answer = _raw(client, f'{{"state": "off", "hours": {hours}}}')
    assert answer.status_code == 422
    assert calls.bodies == []
    assert _files(store) == {}
    assert switches.is_on(WATCHDOG_SWITCH)


def test_hours_on_a_switch_on_is_refused() -> None:
    client, switches = memory()
    with client:
        answer = client.post(URL, json={"state": "on", "hours": 2})
    assert answer.status_code == 422
    assert switches.store.history() == []


def test_a_bad_state_is_422_with_a_sentence() -> None:
    client, switches = memory()
    with client:
        answer = client.post(URL, json={"state": "sideways"})
    assert answer.status_code == 422
    assert answer.json()["detail"].endswith("nothing was changed.")
    assert switches.store.history() == []


def test_a_body_that_is_not_json_is_422() -> None:
    client, switches = memory()
    with client:
        answer = _raw(client, "not json")
    assert answer.status_code == 422
    assert switches.store.history() == []


def test_an_unregistered_switch_is_404_unknown_switch(audit: list[dict[str, Any]]) -> None:
    switches = SafetySwitches()
    switches.register(WATCHDOG_SWITCH, "Safety watchdog")
    with terminal(switches) as client:
        answer = client.post(f"/api/safety-switches/{CODE_REVIEW_SWITCH}", json={"state": "off"})
    assert answer.status_code == 404
    [line] = _switch_lines(audit)
    assert line["reason"] == "unknown_switch"


# ---------------------------------------------------------------------------
# The memory store
# ---------------------------------------------------------------------------


def test_an_empty_reason_succeeds_and_the_off_is_open_ended(audit: list[dict[str, Any]]) -> None:
    client, switches = memory()
    with client:
        answer = client.post(URL, json={"state": "off", "reason": ""})
    assert answer.status_code == 200
    assert answer.json() == {"name": WATCHDOG_SWITCH, "on": False, "changed": True}
    row = switches.row(WATCHDOG_SWITCH)
    assert row["on"] is False
    assert row["reason"] is None
    assert row["until"] is None
    assert row["off_by"] == ADMIN
    [line] = _switch_lines(audit)
    assert line["decision"] == "allowed"
    assert "until=-" in line["detail"]
    assert "reason=null" in line["detail"]


def test_the_memory_store_files_the_line_with_reason_and_until(
    audit: list[dict[str, Any]],
) -> None:
    client, switches = memory()
    with client:
        answer = client.post(URL, json={"state": "off", "reason": "beam study", "hours": 2})
        frames = [c.args[0] for c in client.app.state.broadcaster.broadcast.call_args_list]
    assert answer.status_code == 200
    row = switches.row(WATCHDOG_SWITCH)
    assert row["reason"] == "beam study"
    assert row["until"] is not None
    [entry] = switches.store.history()
    assert entry["reason"] == "beam study"
    assert entry["until"] == row["until"]
    [line] = _switch_lines(audit)
    assert f"until={row['until']}" in line["detail"]
    assert 'reason="beam study"' in line["detail"]
    assert frames == [{"type": SAFETY_SWITCH_FRAME, "name": WATCHDOG_SWITCH, "on": False}]


def test_turning_back_on_in_memory() -> None:
    client, switches = memory()
    with client:
        client.post(URL, json={"state": "off"})
        answer = client.post(URL, json={"state": "on"})
    assert answer.json() == {"name": WATCHDOG_SWITCH, "on": True, "changed": True}
    assert switches.is_on(WATCHDOG_SWITCH)


# ---------------------------------------------------------------------------
# The service relay
# ---------------------------------------------------------------------------


def test_with_the_service_the_move_arrives_through_the_relay(
    store: Path, audit: list[dict[str, Any]]
) -> None:
    client, switches, calls = wired(store)
    with client:
        answer = client.post(URL, json={"state": "off", "reason": "beam study", "hours": 1.5})
        frames = [c.args[0] for c in client.app.state.broadcaster.broadcast.call_args_list]
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"name": WATCHDOG_SWITCH, "on": False, "changed": True}
    assert calls.bodies == [{"state": "off", "reason": "beam study", "hours": 1.5}]
    record = read_record(store / ADMIN).by_name[WATCHDOG_SWITCH]
    assert record.state == "off"
    assert record.by == ADMIN
    assert record.reason == "beam study"
    # The registry re-read the record the service saved.
    row = switches.row(WATCHDOG_SWITCH)
    assert row["on"] is False
    assert row["reason"] == "beam study"
    assert row["until"] == record.until
    # The service audits its own write; the terminal files no second line.
    assert len(_service_lines(audit)) == 1
    assert _switch_lines(audit) == []
    assert frames == [{"type": SAFETY_SWITCH_FRAME, "name": WATCHDOG_SWITCH, "on": False}]


def test_an_empty_reason_succeeds_through_the_service(store: Path) -> None:
    client, switches, calls = wired(store)
    with client:
        answer = client.post(URL, json={"state": "off", "reason": ""})
    assert answer.status_code == 200, answer.text
    assert not switches.is_on(WATCHDOG_SWITCH)
    record = read_record(store / ADMIN).by_name[WATCHDOG_SWITCH]
    assert record.reason is None
    assert record.until is None


def test_the_unreadable_store_409_is_relayed_and_changes_nothing(
    store: Path, audit: list[dict[str, Any]]
) -> None:
    (store / ADMIN / RECORD_NAME).write_text("{not json")
    client, switches, calls = wired(store)
    before = _files(store)
    with client:
        answer = client.post(URL, json={"state": "off"})
        frames = client.app.state.broadcaster.broadcast.call_args_list
    assert answer.status_code == 409
    assert answer.json()["detail"] == UNREADABLE
    assert len(calls.bodies) == 1
    assert _files(store) == before
    assert switches.is_on(WATCHDOG_SWITCH)
    assert frames == []
    assert _switch_lines(audit) == []
    assert [line["reason"] for line in _service_lines(audit)] == ["unreadable"]


def test_an_unreachable_service_is_503_and_changes_nothing(
    store: Path, audit: list[dict[str, Any]]
) -> None:
    switches = _registered(ServiceStore(store / ADMIN))
    with terminal(switches, transport=_unreachable()) as client:
        answer = client.post(URL, json={"state": "off"})
        frames = client.app.state.broadcaster.broadcast.call_args_list
    assert answer.status_code == 503
    assert answer.json()["detail"] == UNREACHABLE
    assert _files(store) == {}
    assert switches.is_on(WATCHDOG_SWITCH)
    assert frames == []
    [line] = _switch_lines(audit)
    assert line["decision"] == "refused"
    assert line["reason"] == "unreachable"


def test_an_undeclared_service_is_503(store: Path) -> None:
    switches = _registered(ServiceStore(store / ADMIN))
    with terminal(switches) as client:
        answer = client.post(URL, json={"state": "off"})
    assert answer.status_code == 503
    assert answer.json()["detail"] == UNREACHABLE
    assert switches.is_on(WATCHDOG_SWITCH)


# ---------------------------------------------------------------------------
# Who may move a switch
# ---------------------------------------------------------------------------


def test_a_non_admin_tier_is_refused_on_both_backends(store: Path) -> None:
    switches = _registered(MemoryStore())
    with terminal(switches, admin=False) as client:
        assert client.post(URL, json={"state": "off"}).status_code == 403
    assert switches.store.history() == []

    calls = Calls(service_app(store))
    served = _registered(ServiceStore(store / ADMIN))
    with terminal(served, transport=httpx.ASGITransport(app=calls), admin=False) as client:
        assert client.post(URL, json={"state": "off"}).status_code == 403
    assert calls.bodies == []


def test_a_panel_token_request_is_refused_in_memory(audit: list[dict[str, Any]]) -> None:
    client, switches = memory()
    with client:
        answer = client.post(URL, json={"state": "off"}, headers={"x-panel": "1"})
    assert answer.status_code == 403
    assert switches.store.history() == []
    assert switches.is_on(WATCHDOG_SWITCH)
    [line] = _switch_lines(audit)
    assert line["reason"] == "panel_token"


def test_a_panel_token_request_is_never_relayed(store: Path) -> None:
    client, switches, calls = wired(store)
    with client:
        answer = client.post(URL, json={"state": "off"}, headers={"x-panel": "1"})
    assert answer.status_code == 403
    assert calls.bodies == []
    assert _files(store) == {}
    assert switches.is_on(WATCHDOG_SWITCH)


def test_the_switch_route_is_not_a_panel_tier_route() -> None:
    assert not any(path.startswith("/api/safety-switches") for _, path in PANEL_TIER_ROUTES)
