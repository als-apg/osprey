"""The live-switches service: who may move a switch, what it writes, and expiry.

Every case calls the routes through the deployment's gate, which stamps the
owner from the per-login secret the terminal's relay presents, on a store
under ``tmp_path`` provisioned the way the deployment provisions it (one
directory per admin login).
"""

from __future__ import annotations

import json
import os
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER
from osprey.interfaces.live_switches import (
    CODE_REVIEW_SWITCH,
    HISTORY_NAME,
    RECORD_NAME,
    STORE_ROOT_ENV,
    WATCHDOG_SWITCH,
)
from osprey.interfaces.live_switches import app as service
from osprey.interfaces.live_switches.store import UNREADABLE, read_history, read_record
from osprey.interfaces.web_auth import BIND_HOST_ENV, WebCredentials
from osprey.settings_changes.store import ADMINS_ENV
from osprey_connectors.identity import AUDIT_IDENTITY_ENV, TERMINAL_USER_ENV, acting_identity

# These tests are about whom the gate names, so they present their own credential.
pytestmark = pytest.mark.no_auth_seam

ADMIN = "carol"
OTHER = "dave"
SECRET = "login-secret-" + "s" * 32
HEADERS = {OPERATOR_SECRET_HEADER: SECRET}
IDENTITY = "live-switches"


@pytest.fixture
def store(tmp_path: Path) -> Path:
    root = tmp_path / "store"
    root.mkdir()
    (root / ADMIN).mkdir()
    (root / OTHER).mkdir()
    return root


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """Every audit line filed, with the actor the writer would fill in."""
    monkeypatch.setenv(AUDIT_IDENTITY_ENV, IDENTITY)
    monkeypatch.delenv(TERMINAL_USER_ENV, raising=False)
    lines: list[dict[str, Any]] = []

    def record(**fields: Any) -> str:
        lines.append({"actor": acting_identity(), **fields})
        return "entry"

    monkeypatch.setattr("osprey.audit.writer.record", record)
    yield lines


def make_app(store: Path, *, owner: str = ADMIN, **env: str) -> Any:
    app = service.create_app(env={STORE_ROOT_ENV: str(store), **env})
    app.state.web_credentials = WebCredentials(
        operator_secret="own-secret-" + "o" * 32,
        panel_token="panel-token-" + "p" * 32,
        roster_secrets=(SECRET,),
        roster_owners=(owner,),
    )
    return app


def move(client: TestClient, name: str, **body: Any) -> Any:
    return client.post(f"/switches/{name}", json=body, headers=HEADERS)


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != ".lock"
    }


def _moves(audit: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line for line in audit if line.get("subject") == service.AUDIT_SUBJECT_MOVE]


def _expiries(audit: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line for line in audit if line.get("subject") == service.AUDIT_SUBJECT_EXPIRY]


# ---------------------------------------------------------------------------
# Admission
# ---------------------------------------------------------------------------


def test_health(store: Path) -> None:
    with TestClient(make_app(store)) as client:
        answer = client.get("/health", headers=HEADERS)
    assert answer.json() == {"status": "ok", "store_available": True}


def test_a_request_without_an_owner_is_refused_and_writes_nothing(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateless = service.create_app(env={STORE_ROOT_ENV: str(store)}, secure=False)
    with TestClient(gateless) as client:
        answer = client.post(f"/switches/{WATCHDOG_SWITCH}", json={"state": "off"})
    assert answer.status_code == 403
    gated = make_app(store)
    # A container behind the deployment's proxy: its own secret names nobody.
    monkeypatch.delenv(TERMINAL_USER_ENV, raising=False)
    monkeypatch.setenv(BIND_HOST_ENV, "0.0.0.0")
    with TestClient(gated) as client:
        no_credential = client.post(f"/switches/{WATCHDOG_SWITCH}", json={"state": "off"})
        panel = client.post(
            f"/switches/{WATCHDOG_SWITCH}",
            json={"state": "off"},
            headers={"Authorization": "Bearer panel-token-" + "p" * 32},
        )
        deployment = client.post(
            f"/switches/{WATCHDOG_SWITCH}",
            json={"state": "off"},
            headers={OPERATOR_SECRET_HEADER: "own-secret-" + "o" * 32},
        )
    assert no_credential.status_code in (401, 403)
    assert panel.status_code in (401, 403)
    assert deployment.status_code in (401, 403)
    assert _files(store) == {}


def test_an_owner_outside_the_admins_is_refused(store: Path) -> None:
    with TestClient(make_app(store, **{ADMINS_ENV: "erin, frank"})) as client:
        answer = move(client, WATCHDOG_SWITCH, state="off")
    assert answer.status_code == 403
    assert _files(store) == {}
    with TestClient(make_app(store, **{ADMINS_ENV: "erin carol"})) as client:
        assert move(client, WATCHDOG_SWITCH, state="off").status_code == 200


def test_an_owner_writes_only_its_own_dir(store: Path) -> None:
    with TestClient(make_app(store)) as client:
        answer = client.post(
            f"/switches/{WATCHDOG_SWITCH}",
            json={"state": "off", "owner": OTHER, "name": WATCHDOG_SWITCH},
            headers=HEADERS | {"X-Osprey-Owner": OTHER},
        )
    assert answer.status_code == 200, answer.text
    assert read_record(store / ADMIN).by_name[WATCHDOG_SWITCH].by == ADMIN
    assert list((store / OTHER).iterdir()) == []


@pytest.mark.parametrize("owner", ["..", "../dave", "carol/../dave", "a/b", "."])
def test_a_crafted_owner_name_is_refused(store: Path, owner: str) -> None:
    with TestClient(make_app(store, owner=owner)) as client:
        answer = move(client, WATCHDOG_SWITCH, state="off")
    assert answer.status_code in (401, 403)
    assert _files(store) == {}
    assert {entry.name for entry in store.parent.iterdir()} <= {"store", "spool-zone"}


@pytest.mark.parametrize("name", ["..%2Fdave", "limits", "CODE_REVIEW"])
def test_only_switchable_names_move(store: Path, name: str) -> None:
    with TestClient(make_app(store)) as client:
        answer = client.post(f"/switches/{name}", json={"state": "off"}, headers=HEADERS)
    assert answer.status_code == 404
    assert _files(store) == {}


def test_a_missing_store_answers_503(tmp_path: Path) -> None:
    with TestClient(make_app(tmp_path / "absent")) as client:
        answer = move(client, WATCHDOG_SWITCH, state="off")
    assert answer.status_code == 503


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hours", ["Infinity", "-Infinity", "NaN", "0", "-2", "1e12"])
def test_bad_hours_answer_422_and_write_nothing(store: Path, hours: str) -> None:
    with TestClient(make_app(store)) as client:
        answer = client.post(
            f"/switches/{CODE_REVIEW_SWITCH}",
            content=f'{{"state": "off", "hours": {hours}}}',
            headers=HEADERS | {"Content-Type": "application/json"},
        )
    assert answer.status_code == 422, answer.text
    assert _files(store) == {}


def test_reason_is_optional(store: Path) -> None:
    with TestClient(make_app(store)) as client:
        bare = move(client, WATCHDOG_SWITCH, state="off")
        why = move(client, CODE_REVIEW_SWITCH, state="off", reason="beam study")
    assert bare.status_code == 200 and bare.json()["reason"] is None
    assert why.json()["reason"] == "beam study"


def test_limits_is_not_switchable(store: Path) -> None:
    with TestClient(make_app(store)) as client:
        assert move(client, "limits", state="off").status_code == 404
    assert _files(store) == {}


# ---------------------------------------------------------------------------
# Persistence and expiry
# ---------------------------------------------------------------------------


def test_an_open_ended_off_is_read_back_by_a_fresh_app(store: Path) -> None:
    with TestClient(make_app(store)) as client:
        answer = move(client, WATCHDOG_SWITCH, state="off")
    assert answer.status_code == 200 and "until" not in answer.json()
    with TestClient(make_app(store)):
        record = read_record(store / ADMIN).by_name[WATCHDOG_SWITCH]
    assert record.state == "off" and record.until is None


def test_a_past_end_is_turned_on_once_across_two_restarts(
    store: Path, audit: list[dict[str, Any]]
) -> None:
    until = time.time() - 60
    (store / ADMIN / RECORD_NAME).write_text(
        json.dumps(
            {WATCHDOG_SWITCH: {"state": "off", "by": ADMIN, "at": until - 3600, "until": until}}
        ),
        encoding="utf-8",
    )
    for _restart in range(2):
        with TestClient(make_app(store)):
            pass
    record = read_record(store / ADMIN).by_name[WATCHDOG_SWITCH]
    assert record.state == "on" and record.by == "expiry" and record.at == until
    history = read_history(store / ADMIN)
    assert [entry["kind"] for entry in history] == ["expiry"]
    [line] = _expiries(audit)
    assert "by=expiry" in line["detail"] and line["actor"] == IDENTITY
    assert len(audit) == 1


def test_a_short_off_comes_back_on_by_itself(store: Path, audit: list[dict[str, Any]]) -> None:
    with TestClient(make_app(store)) as client:
        answer = move(client, WATCHDOG_SWITCH, state="off", hours=0.5 / 3600)
        assert answer.status_code == 200
        deadline = time.time() + 10
        while read_record(store / ADMIN).by_name[WATCHDOG_SWITCH].state == "off":
            assert time.time() < deadline, "the switch never came back on"
            time.sleep(0.05)
    assert [entry["kind"] for entry in read_history(store / ADMIN)] == ["move", "expiry"]
    assert len(_moves(audit)) == 1 and len(_expiries(audit)) == 1


def test_a_re_move_before_expiry_cancels_the_timer(
    store: Path, audit: list[dict[str, Any]]
) -> None:
    app = make_app(store)
    with TestClient(app) as client:
        move(client, WATCHDOG_SWITCH, state="off", hours=1.0 / 3600)
        timers = app.state.live_switch_timers
        [handle] = timers.pending.values()
        move(client, WATCHDOG_SWITCH, state="on")
        assert handle.cancelled() and timers.pending == {}
        time.sleep(1.5)
    assert [entry["kind"] for entry in read_history(store / ADMIN)] == ["move", "move"]
    assert read_record(store / ADMIN).by_name[WATCHDOG_SWITCH].by == ADMIN
    assert _expiries(audit) == []


def test_a_pending_end_is_timed_again_after_a_restart(store: Path) -> None:
    with TestClient(make_app(store)) as client:
        move(client, CODE_REVIEW_SWITCH, state="off", hours=2)
    app = make_app(store)
    with TestClient(app):
        assert set(app.state.live_switch_timers.pending) == {(ADMIN, CODE_REVIEW_SWITCH)}
    assert app.state.live_switch_timers.pending == {}


def test_a_corrupt_record_refuses_with_409_until_repaired(store: Path) -> None:
    path = store / ADMIN / RECORD_NAME
    path.write_bytes(b'{"watchdog": {"state": "of')
    before = path.read_bytes()
    with TestClient(make_app(store)) as client:
        refused = move(client, WATCHDOG_SWITCH, state="off")
        assert refused.status_code == 409
        assert refused.json()["detail"] == UNREADABLE
        assert path.read_bytes() == before
        assert not (store / ADMIN / HISTORY_NAME).exists()
        path.write_text("{}", encoding="utf-8")
        assert move(client, WATCHDOG_SWITCH, state="off").status_code == 200
    assert read_record(store / ADMIN).by_name[WATCHDOG_SWITCH].state == "off"


def test_files_are_0o644_under_umask_077(store: Path) -> None:
    previous = os.umask(0o077)
    try:
        with TestClient(make_app(store)) as client:
            move(client, WATCHDOG_SWITCH, state="off", reason="study")
    finally:
        os.umask(previous)
    for name in (RECORD_NAME, HISTORY_NAME):
        assert stat.S_IMODE((store / ADMIN / name).stat().st_mode) == 0o644


def test_a_provisioned_dir_with_no_record_reads_all_on(store: Path) -> None:
    with TestClient(make_app(store)):
        records = read_record(store / ADMIN)
    assert records.by_name == {} and records.unreadable is False


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def test_every_move_files_exactly_one_audit_line(store: Path, audit: list[dict[str, Any]]) -> None:
    with TestClient(make_app(store)) as client:
        move(client, WATCHDOG_SWITCH, state="off", reason="beam study", hours=1)
        assert len(audit) == 1
        [line] = audit
        assert line["subject"] == service.AUDIT_SUBJECT_MOVE
        assert line["decision"] == "allowed" and line["actor"] == IDENTITY
        assert f"switch={WATCHDOG_SWITCH} state=off by={ADMIN}" in line["detail"]
        assert 'reason="beam study"' in line["detail"]
        audit.clear()
        move(client, WATCHDOG_SWITCH, state="on")
        assert len(audit) == 1 and audit[0]["decision"] == "allowed"
        audit.clear()
        refused = client.post(
            f"/switches/{WATCHDOG_SWITCH}",
            content='{"state": "off", "hours": NaN}',
            headers=HEADERS | {"Content-Type": "application/json"},
        )
        assert refused.status_code == 422
        assert len(audit) == 1 and audit[0]["decision"] == "refused"
