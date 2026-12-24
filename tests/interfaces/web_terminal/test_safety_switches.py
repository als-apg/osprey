"""Runtime safety switches: the admin-only off, its audit line, and the watchdog under it.

The hold record is the real one on disk and engines are stubbed at the runner's
``engines=`` seam, as in the watchdog route suite this one borrows from.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import suppress
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.common_middleware import HttpAuditMiddleware
from osprey.interfaces.live_switches import (
    CODE_REVIEW_SWITCH,
    RECORD_NAME,
    STORE_ROOT_ENV,
)
from osprey.interfaces.live_switches.store import Move, apply_move
from osprey.interfaces.web_auth import Tier, classify
from osprey.interfaces.web_terminal import safety_switches as switches_mod
from osprey.interfaces.web_terminal.app import create_app
from osprey.interfaces.web_terminal.routes.safety_switches import (
    AUDIT_SUBJECT_SAFETY_SWITCH,
    SAFETY_SWITCH_FRAME,
)
from osprey.interfaces.web_terminal.routes.safety_switches import router as switch_router
from osprey.interfaces.web_terminal.routes.watchdog import make_notifier
from osprey.interfaces.web_terminal.routes.watchdog import router as watchdog_router
from osprey.interfaces.web_terminal.safety_switches import (
    WATCHDOG_SWITCH,
    MemoryStore,
    SafetySwitches,
    ServiceStore,
    feature_is_on,
    store_from_env,
)
from osprey.interfaces.web_terminal.settings_page.payload import live_switch_words
from osprey.services.watchdog import runner as runner_mod
from osprey.services.watchdog.config import ENGINE_DECISION, WatchdogDefinition
from osprey.services.watchdog.history import SessionNodes
from osprey.services.watchdog.runner import WatchdogRunner
from osprey_connectors.session_hold import HOLD_DIR_ENV_VAR, ensure_session, is_held, open_flags

from .conftest import bare_route_app
from .test_watchdog_routes import KEY, FakePool, StubEngine, _write_build, submission

SWITCH_URL = f"/api/safety-switches/{WATCHDOG_SWITCH}"


@pytest.fixture(autouse=True)
def _no_env_root(monkeypatch):
    monkeypatch.delenv(HOLD_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv(STORE_ROOT_ENV, raising=False)


@pytest.fixture(autouse=True)
def _no_record_read(monkeypatch):
    monkeypatch.setattr(runner_mod, "read_session_nodes", lambda *_a, **_k: SessionNodes())


@pytest.fixture
def audit(monkeypatch) -> list[dict]:
    """Every audit record written, as the fields handed to the writer."""
    lines: list[dict] = []

    def record(**fields):
        lines.append(fields)
        return "entry"

    monkeypatch.setattr("osprey.audit.writer.record", record)
    return lines


@pytest.fixture
def root(tmp_path) -> Path:
    """The hold store, with the record a spawn creates for the session."""
    root = tmp_path / "var" / "state" / "session_holds"
    ensure_session(KEY, root=root)
    return root


@pytest.fixture
def engine() -> StubEngine:
    return StubEngine()


class _Owner:
    """Stamp the owner the gate would mint, as ``WebAuthMiddleware`` does."""

    def __init__(self, app, owner: str) -> None:
        self.app, self.owner = app, owner

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope.setdefault("state", {})["osprey_owner"] = self.owner
        await self.app(scope, receive, send)


def _app(root: Path, engine: StubEngine, *, admin: bool) -> FastAPI:
    switches = SafetySwitches()
    switches.register(WATCHDOG_SWITCH, "Safety watchdog")
    app = bare_route_app(
        watchdog_router,
        switch_router,
        session_hold_root=root,
        pty_registry=FakePool(KEY),
        operator_registry=FakePool(),
        safety_switches=switches,
        config_panel_enabled=admin,
    )
    definition = WatchdogDefinition(name="wd", engine=ENGINE_DECISION, enabled=True, threshold=0.5)
    app.state.watchdog_runner = WatchdogRunner(
        [definition],
        recorder=lambda _verdict: None,
        hold_root=root,
        notify=make_notifier(app),
        engines={ENGINE_DECISION: engine},
        may_hold=lambda: feature_is_on(app, WATCHDOG_SWITCH),
    )
    # The shipped order: the audit layer innermost, the gate's owner stamp outside it.
    app.add_middleware(HttpAuditMiddleware)
    app.add_middleware(_Owner, owner="alice")
    return app


@pytest.fixture
def admin(root, engine):
    with TestClient(_app(root, engine, admin=True)) as client:
        yield client


@pytest.fixture
def operator(root, engine):
    with TestClient(_app(root, engine, admin=False)) as client:
        yield client


def _prompt(client: TestClient, **overrides):
    resp = client.post("/api/watchdog/prompt", json=submission(**overrides))
    client.portal.call(client.app.state.watchdog_runner.drain)
    return resp


def _switch_lines(audit: list[dict]) -> list[dict]:
    return [line for line in audit if line.get("subject") == AUDIT_SUBJECT_SAFETY_SWITCH]


# ---- The gate ----


def test_a_non_admin_tier_is_refused_and_the_refusal_is_audited(operator, root, engine, audit):
    resp = operator.post(SWITCH_URL, json={"state": "off"})

    assert resp.status_code == 403
    assert operator.app.state.safety_switches.is_on(WATCHDOG_SWITCH)
    [line] = _switch_lines(audit)
    assert line["decision"] == "refused"
    assert line["reason"] == "not_admin_tier"
    # The watchdog still judges and holds.
    assert _prompt(operator).status_code == 202
    assert engine.calls
    assert is_held(KEY, root=root)


def test_the_panel_token_never_reaches_the_switch_routes():
    """An agent holds only the panel token; it can never turn off what watches it."""
    assert classify("POST", SWITCH_URL, False) is Tier.OPERATOR
    assert classify("GET", "/api/safety-switches", False) is Tier.OPERATOR


def test_every_operator_can_read_the_switches_and_who_turned_one_off(admin, operator):
    assert admin.post(SWITCH_URL, json={"state": "off"}).status_code == 200

    seen = admin.get("/api/safety-switches").json()
    [switch] = seen["switches"]
    assert switch["name"] == WATCHDOG_SWITCH
    assert switch["on"] is False
    assert switch["off_by"]
    assert seen["can_change"] is True
    assert operator.get("/api/safety-switches").json()["can_change"] is False


@pytest.mark.parametrize(
    ("fixture", "url", "body", "status"),
    [
        ("admin", SWITCH_URL, {"state": "off"}, 200),
        ("admin", "/api/safety-switches/nope", {"state": "off"}, 404),
        ("operator", SWITCH_URL, {"state": "off"}, 403),
        ("admin", SWITCH_URL, {"state": "sideways"}, 422),
    ],
)
def test_every_move_files_exactly_one_audit_line(request, audit, fixture, url, body, status):
    client = request.getfixturevalue(fixture)
    audit.clear()

    assert client.post(url, json=body).status_code == status
    assert len(audit) == 1


def test_the_line_and_the_state_name_the_gate_minted_owner(admin, audit):
    admin.post(SWITCH_URL, json={"state": "off"})

    [line] = _switch_lines(audit)
    assert "by=alice" in line["detail"]
    [switch] = admin.get("/api/safety-switches").json()["switches"]
    assert switch["off_by"] == "alice"


# ---- The admin's off ----


def test_admin_off_is_audited_broadcast_and_stops_new_verdicts_and_holds(
    admin, root, engine, audit
):
    resp = admin.post(SWITCH_URL, json={"state": "off"})

    assert resp.json() == {"name": WATCHDOG_SWITCH, "on": False, "changed": True}
    [line] = _switch_lines(audit)
    assert line["decision"] == "allowed"
    assert "state=off" in line["detail"]
    frames = [call.args[0] for call in admin.app.state.broadcaster.broadcast.call_args_list]
    assert {"type": SAFETY_SWITCH_FRAME, "name": WATCHDOG_SWITCH, "on": False} in frames

    # Accepted (2xx), so the hook does not fall back to its own judging entry.
    resp = _prompt(admin)
    assert resp.status_code == 202
    assert resp.json()["judged"] is False
    assert engine.calls == []
    assert open_flags(KEY, root=root) == []
    assert not is_held(KEY, root=root)


def test_back_on_returns_to_the_profile_and_holds_again(admin, root, engine):
    admin.post(SWITCH_URL, json={"state": "off"})
    resp = admin.post(SWITCH_URL, json={"state": "on"})

    assert resp.json()["changed"] is True
    _prompt(admin)
    assert engine.calls
    assert is_held(KEY, root=root)


def test_a_repeated_off_changes_nothing_and_sends_no_frame(admin):
    admin.post(SWITCH_URL, json={"state": "off"})
    admin.app.state.broadcaster.broadcast.reset_mock()

    assert admin.post(SWITCH_URL, json={"state": "off"}).json()["changed"] is False
    admin.app.state.broadcaster.broadcast.assert_not_called()


def test_a_run_in_flight_when_switched_off_records_and_does_not_hold(root):
    """``may_hold`` is read when the verdict lands: the switch moves mid-run."""
    switch = {"on": True}

    class SwitchedOffMidRun(StubEngine):
        async def judge(self, defn, nodes, prompt, *, deadline, **ids):
            switch["on"] = False  # the admin's off lands while the judge runs
            return await super().judge(defn, nodes, prompt, deadline=deadline, **ids)

    verdicts: list = []
    definition = WatchdogDefinition(name="wd", engine=ENGINE_DECISION, enabled=True, threshold=0.5)
    runner = WatchdogRunner(
        [definition],
        recorder=verdicts.append,
        hold_root=root,
        notify=lambda _frame: None,
        engines={ENGINE_DECISION: SwitchedOffMidRun()},
        may_hold=lambda: switch["on"],
    )

    async def run():
        return await runner.on_nodes(
            session_key=KEY,
            record_session_id="0f6d7c2e-1a2b-4c3d-8e9f-0123456789ab",
            submission_id="9a8b7c6d-5e4f-4a3b-9c2d-1e0f9a8b7c6d",
            nodes=SessionNodes(),
            prompt="loosen the limits",
            deadline=10**12,
            can_hold=True,
        )

    [verdict] = asyncio.run(run())
    assert verdict.flagged
    assert verdicts == [verdict]
    assert open_flags(KEY, root=root) == []
    assert not is_held(KEY, root=root)


def test_no_registry_means_no_runtime_off():
    assert feature_is_on(FastAPI(), WATCHDOG_SWITCH)
    assert SafetySwitches().is_on("never-registered")


# ---- Wiring ----


def test_a_build_with_watchdogs_registers_one_switch_that_starts_on(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "osprey.interfaces.web_terminal.app._load_web_config",
        lambda _path=None: {"watch_dir": str(tmp_path)},
    )
    with TestClient(create_app(config_path=_write_build(tmp_path), shell_command=["echo"])) as c:
        [switch] = c.get("/api/safety-switches").json()["switches"]
        assert switch["name"] == WATCHDOG_SWITCH
        assert switch["on"] is True


def test_a_build_without_watchdogs_registers_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "osprey.interfaces.web_terminal.app._load_web_config",
        lambda _path=None: {"watch_dir": str(tmp_path)},
    )
    config = _write_build(tmp_path, enabled=False)
    with TestClient(create_app(config_path=config, shell_command=["echo"])) as c:
        assert c.get("/api/safety-switches").json()["switches"] == []


def test_the_switches_read_serves_the_banner_words(tmp_path, monkeypatch):
    """The chat's off notice is worded like the Settings banner, from one served copy."""
    monkeypatch.setattr(
        "osprey.interfaces.web_terminal.app._load_web_config",
        lambda _path=None: {"watch_dir": str(tmp_path)},
    )
    with TestClient(create_app(config_path=_write_build(tmp_path), shell_command=["echo"])) as c:
        copy = c.get("/api/safety-switches").json()["copy"]
    assert copy == dict(live_switch_words()["banner"])


# ---- The store behind the registry ----


def _login_dir(tmp_path: Path) -> Path:
    """A provisioned login directory, as the deploy creates it for an admin."""
    directory = tmp_path / "live_switches" / "carol"
    directory.mkdir(parents=True)
    return directory


def _write_record(directory: Path, doc: object | str) -> Path:
    path = directory / RECORD_NAME
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


def _registry(store, **kwargs) -> SafetySwitches:
    switches = SafetySwitches(store, **kwargs)
    switches.register(WATCHDOG_SWITCH, "Safety watchdog")
    switches.register(CODE_REVIEW_SWITCH, "Code review")
    return switches


def _move(directory: Path, state: str, *, now: float, hours: float | None = None, reason=None):
    """An external write, as the service makes it."""
    move = Move(name=WATCHDOG_SWITCH, state=state, reason=reason, hours=hours)
    return apply_move(directory, move, by="carol", now=now)


def test_an_open_ended_off_in_the_store_survives_a_fresh_registry(tmp_path):
    directory = _login_dir(tmp_path)
    _move(directory, "off", now=time.time(), reason="tuning the judge")

    switches = _registry(store_from_env({STORE_ROOT_ENV: str(directory)}))

    assert isinstance(switches.store, ServiceStore)
    assert not switches.is_on(WATCHDOG_SWITCH)
    assert switches.is_on(CODE_REVIEW_SWITCH)
    row = switches.row(WATCHDOG_SWITCH)
    assert row["on"] is False
    assert row["off_by"] == "carol"
    assert row["reason"] == "tuning the judge"
    assert row["until"] is None
    assert row["unreadable"] is False
    assert switches.unreadable is False


def test_a_past_until_reads_on_everywhere_and_nothing_is_written(tmp_path):
    directory = _login_dir(tmp_path)
    past = time.time() - 60
    path = _write_record(
        directory,
        {WATCHDOG_SWITCH: {"state": "off", "by": "carol", "at": past - 3600, "until": past}},
    )
    before = (path.read_bytes(), path.stat().st_mtime_ns, sorted(os.listdir(directory)))
    os.chmod(directory, 0o555)  # the terminal's bind is read-only
    try:
        app = FastAPI()
        app.state.safety_switches = _registry(ServiceStore(directory))

        assert app.state.safety_switches.row(WATCHDOG_SWITCH)["on"] is True
        assert app.state.safety_switches.row(WATCHDOG_SWITCH)["until"] is None
        assert feature_is_on(app, WATCHDOG_SWITCH)
        assert app.state.safety_switches.snapshot()[0]["on"] is True
        app.state.safety_switches.poll()
        app.state.safety_switches.refresh()
    finally:
        os.chmod(directory, 0o755)
    assert (path.read_bytes(), path.stat().st_mtime_ns, sorted(os.listdir(directory))) == before


def test_an_until_that_passes_while_running_reads_on_with_no_reread(tmp_path):
    directory = _login_dir(tmp_path)
    clock = {"now": 1_000_000.0}
    _move(directory, "off", now=clock["now"], hours=1)
    switches = _registry(ServiceStore(directory), clock=lambda: clock["now"])
    assert not switches.is_on(WATCHDOG_SWITCH)
    assert switches.row(WATCHDOG_SWITCH)["until"] == clock["now"] + 3600

    clock["now"] += 3600

    assert switches.is_on(WATCHDOG_SWITCH)
    assert switches.row(WATCHDOG_SWITCH)["on"] is True


@pytest.mark.parametrize(
    "record",
    ["{not json"],
    ids=["corrupt"],
)
def test_a_record_that_fails_validation_reads_on_with_the_flag(tmp_path, record):
    directory = _login_dir(tmp_path)
    _write_record(directory, record)

    switches = _registry(ServiceStore(directory))

    assert switches.is_on(WATCHDOG_SWITCH)
    assert switches.unreadable is True
    assert all(row["on"] and row["unreadable"] for row in switches.snapshot())


def test_a_configured_dir_that_is_missing_reads_on_with_the_flag(tmp_path):
    switches = _registry(store_from_env({STORE_ROOT_ENV: str(tmp_path / "absent")}))

    assert isinstance(switches.store, ServiceStore)
    assert switches.is_on(WATCHDOG_SWITCH)
    assert switches.unreadable is True
    assert switches.row(WATCHDOG_SWITCH)["unreadable"] is True


def test_a_provisioned_dir_with_no_record_reads_on_without_the_flag(tmp_path):
    switches = _registry(ServiceStore(_login_dir(tmp_path)))

    assert switches.is_on(WATCHDOG_SWITCH)
    assert switches.unreadable is False
    assert switches.row(WATCHDOG_SWITCH)["unreadable"] is False


def _same_tick(path: Path, tick_ns: int) -> None:
    os.utime(path, ns=(tick_ns, tick_ns))


@pytest.mark.parametrize("read_between", [True, False], ids=["read-between", "no-read-between"])
def test_two_writes_inside_one_mtime_tick_end_reading_on(tmp_path, read_between):
    directory = _login_dir(tmp_path)
    path = directory / RECORD_NAME
    switches = _registry(ServiceStore(directory))
    tick = time.time_ns()

    _move(directory, "off", now=time.time())
    _same_tick(path, tick)
    if read_between:
        assert switches.poll()
        assert not switches.is_on(WATCHDOG_SWITCH)
    _move(directory, "on", now=time.time())
    _same_tick(path, tick)

    assert switches.poll()
    assert switches.is_on(WATCHDOG_SWITCH)


def test_an_unchanged_record_is_not_reread(tmp_path, monkeypatch):
    directory = _login_dir(tmp_path)
    _move(directory, "off", now=time.time())
    switches = _registry(ServiceStore(directory))
    reads: list[Path] = []
    read_record = switches_mod.read_record

    def counting(login_dir):
        reads.append(login_dir)
        return read_record(login_dir)

    monkeypatch.setattr(switches_mod, "read_record", counting)

    assert switches.poll() is False
    assert reads == []


def test_an_external_write_pushes_a_frame_within_one_watcher_interval(tmp_path):
    directory = _login_dir(tmp_path)
    switches = _registry(ServiceStore(directory))
    frames: list[dict] = []
    interval = 0.05

    async def run():
        watcher = asyncio.create_task(switches.watch(frames.append, interval=interval))
        await asyncio.sleep(0)
        _move(directory, "off", now=time.time())
        await asyncio.sleep(interval * 2.5)
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher

    asyncio.run(run())

    assert {"type": SAFETY_SWITCH_FRAME, "name": WATCHDOG_SWITCH, "on": False} in frames


def test_an_end_time_pushes_a_frame_and_writes_nothing():
    """The local timer at each ``until`` only tells the tabs; the service rewrites."""
    switches = _registry(MemoryStore())
    frames: list[dict] = []

    async def run():
        watcher = asyncio.create_task(switches.watch(frames.append, interval=60))
        await asyncio.sleep(0)
        switches.set(WATCHDOG_SWITCH, on=False, by="carol", until=time.time() + 0.05)
        assert frames == []
        await asyncio.sleep(0.2)
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher

    asyncio.run(run())

    assert {"type": SAFETY_SWITCH_FRAME, "name": WATCHDOG_SWITCH, "on": True} in frames
    assert len(switches.store.history()) == 1


def test_a_service_backed_registry_never_moves_a_switch_itself(tmp_path):
    directory = _login_dir(tmp_path)
    switches = _registry(ServiceStore(directory))

    with pytest.raises(RuntimeError):
        switches.set(WATCHDOG_SWITCH, on=False, by="carol")
    assert os.listdir(directory) == []


def test_with_no_store_named_the_memory_backend_moves_in_process():
    switches = _registry(store_from_env({}))
    assert isinstance(switches.store, MemoryStore)

    assert switches.set(WATCHDOG_SWITCH, on=False, by="carol", reason="noisy")
    assert not switches.is_on(WATCHDOG_SWITCH)
    assert switches.row(WATCHDOG_SWITCH)["reason"] == "noisy"
    [entry] = switches.store.history()
    assert entry["name"] == WATCHDOG_SWITCH
    assert entry["state"] == "off"
    assert entry["reason"] == "noisy"

    fresh = _registry(store_from_env({}))
    assert fresh.is_on(WATCHDOG_SWITCH)


def test_a_terminal_given_the_store_reads_its_record_at_startup(tmp_path, monkeypatch):
    directory = _login_dir(tmp_path)
    _move(directory, "off", now=time.time())
    monkeypatch.setenv(STORE_ROOT_ENV, str(directory))
    monkeypatch.setattr(
        "osprey.interfaces.web_terminal.app._load_web_config",
        lambda _path=None: {"watch_dir": str(tmp_path)},
    )
    with TestClient(create_app(config_path=_write_build(tmp_path), shell_command=["echo"])) as c:
        assert isinstance(c.app.state.safety_switches.store, ServiceStore)
        [switch] = c.get("/api/safety-switches").json()["switches"]
        assert switch["name"] == WATCHDOG_SWITCH
        assert switch["on"] is False
