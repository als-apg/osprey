"""The owner-walk fixture: the whole settings-changes flow, end to end.

The walk deployment is the ``demo`` preset built with the change-proposals
service declared (and, for the second variant, without it): a regular login, a
shared login and an admin, one in-process terminal each over one store root,
each behind the deployment's real gate. The person's requests carry the
terminal's operator secret; the draft tool's carry its panel token.

The smoke test opens the regular login on a stageable Permissions row and a
switchable check, stages the Permissions row first (as a request), lets the
assistant draft the check through a panel-token POST, sends, and has the admin
take the same Permissions row straight into accepted from its own tray, accept
the request and prepare one pull request against the fake forge.

The admin's live switches are kept by the live-switches service: a move POSTed
to the admin's terminal is relayed to the service, saved in the admin's own
login directory of the store, and read back by the terminal. The regular login
has no store.
"""

# ruff: noqa: F811
from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from osprey.agent_runner.project_paths import CLAUDE_CONFIG_DIR_ENV
from osprey.interfaces.live_switches import STORE_ROOT_ENV as SWITCH_STORE_ENV
from osprey.interfaces.live_switches.store import read_record
from osprey.interfaces.web_terminal.routes import settings_changes as routes
from osprey.interfaces.web_terminal.safety_switches import (
    MemoryStore,
    SafetySwitches,
    ServiceStore,
    store_from_env,
    switches_of,
)
from osprey.services.auth_sidecar.revocation import STATE_DIR_ENV
from osprey.settings_changes.model import DecisionState, DraftedBy
from osprey.settings_changes.store import RequestStore
from tests.fixtures.settings_walk import (
    ADMIN,
    LOGINS,
    PERMISSION_ROW,
    REGULAR,
    SHARED,
    SWITCHABLE_CHECK,
    Walk,
    walk_rows,
)
from tests.fixtures.settings_walk.harness import (
    SHARED_PEOPLE,
    WalkTerminals,
    open_walk,
)
from tests.interfaces.web_terminal.settings_page.conftest import (  # noqa: F401
    walk,
)

#: The suite's auth seam would hand every client request the operator secret,
#: which would make the draft tool's panel-token writes the person's: the walk's
#: requests carry their own credentials instead.
pytestmark = [pytest.mark.slow, pytest.mark.no_auth_seam]

P = routes.PREFIX
#: The switch the walk moves: code review, off for the admin's own login.
SWITCH = "code_review"


@pytest.fixture
def terminals(walk: Walk, tmp_path: Path):
    with open_walk(walk, tmp_path / "store") as opened:
        yield opened


def _ok(response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    return response.json()


def _draftable(terminals: WalkTerminals, login: str) -> list[str]:
    rows = _ok(terminals.person(login, "GET", f"{P}/draftable"))["rows"]
    return [row["handle"] for row in rows]


def _incoming(terminals: WalkTerminals) -> list[dict[str, Any]]:
    """The admin's incoming lines, each with its request id and sender."""
    requests = _ok(terminals.person(ADMIN, "GET", f"{P}/admin/incoming"))["requests"]
    return [
        {**line, "request_id": request["id"], "sender": request["sender"]}
        for request in requests
        for line in request["lines"]
    ]


def _refs(lines: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"request_id": line["request_id"], "line_id": line["id"]} for line in lines]


def _accept(terminals: WalkTerminals, line: dict[str, Any]) -> dict[str, Any]:
    body = {"request_id": line["request_id"], "line_id": line["id"]}
    if line.get("typed_name"):
        body["typed_name"] = line["typed_name"]
    return _ok(terminals.person(ADMIN, "POST", f"{P}/admin/accept", json=body))


def _request_flow(terminals: WalkTerminals) -> dict[str, dict[str, Any]]:
    """Stage the Permissions row and the drafted check as the regular login, then send."""
    assert _draftable(terminals, REGULAR)[0] == PERMISSION_ROW
    staged = _ok(
        terminals.person(
            REGULAR,
            "POST",
            f"{P}/draft-line",
            json={"handle": PERMISSION_ROW, "new": "always", "reason": "asks before reading"},
        )
    )["line"]
    assert staged["drafted_by"] == "person" and staged["state"] == "draft"

    drafted = _ok(
        terminals.assistant(
            REGULAR,
            "POST",
            f"{P}/draft-line",
            json={"handle": SWITCHABLE_CHECK, "new": True, "reason": "review every edit"},
        )
    )["line"]
    assert drafted["drafted_by"] == "assistant"
    # The panel token reaches no send: only the person sends the tray.
    assert terminals.assistant(REGULAR, "POST", f"{P}/send").status_code in (401, 403)

    tray = _ok(terminals.person(REGULAR, "GET", f"{P}/draft"))["lines"]
    assert [line["id"] for line in tray] == [PERMISSION_ROW, SWITCHABLE_CHECK]
    _ok(terminals.person(REGULAR, "POST", f"{P}/send"))

    incoming = {line["handle"]: line for line in _incoming(terminals)}
    assert {handle: line["drafted_by"] for handle, line in incoming.items()} == {
        PERMISSION_ROW: "person",
        SWITCHABLE_CHECK: "assistant",
    }
    assert {line["sender"] for line in incoming.values()} == {REGULAR}
    return incoming


def _admin_takes_the_row(terminals: WalkTerminals) -> None:
    """The admin changes the same Permissions row on its own page: straight into accepted."""
    _ok(
        terminals.person(
            ADMIN,
            "POST",
            f"{P}/draft-line",
            json={"handle": PERMISSION_ROW, "new": "always", "reason": "asks before reading"},
        )
    )
    taken = _ok(
        terminals.person(
            ADMIN, "POST", f"{P}/admin/send-and-accept", json={"line_id": PERMISSION_ROW}
        )
    )
    request_id = taken["request"]["id"]
    admin = RequestStore(terminals.store_root, ADMIN, admin=True)
    (entry,) = [filed for filed in admin.incoming() if filed.request.id == request_id]
    assert entry.request.sender == ADMIN
    assert entry.state(PERMISSION_ROW) is DecisionState.ACCEPTED


def _decisions(terminals: WalkTerminals) -> dict[tuple[str, str], Any]:
    admin = RequestStore(terminals.store_root, ADMIN, admin=True)
    return {
        (entry.request.sender, line.id): (entry.state(line.id), entry.decision(line.id), line)
        for entry in admin.incoming()
        for line in entry.request.lines
    }


# ---------------------------------------------------------------------------
# The fixture itself


class TestTheFixture:
    def test_the_regular_login_opens_on_a_stageable_permissions_row(self, walk):
        rows = walk_rows(walk)
        assert rows["permission"]["values"] == ["refuse", "always", "skip"]
        assert rows["permission"]["current"] == "skip"

    def test_a_switchable_check_is_shown(self, walk, terminals):
        check = walk_rows(walk)["check"]
        assert check["type"] == "bool" and check["current"] is False
        detail = _ok(terminals.person(REGULAR, "GET", "/api/settings/checks"))
        assert detail["code_review"]["change"]["handle"] == SWITCHABLE_CHECK
        assert detail["code_review"]["change"]["may_propose"] is True

    def test_every_login_has_a_terminal_over_one_store(self, terminals):
        for login in LOGINS:
            first = _ok(terminals.person(login, "GET", "/api/settings"))
            assert first["admin"] is (login == ADMIN)
            assert first["changes"]["can_stage"] is True
            assert first["changes"]["admins"] == [ADMIN]
        assert SWITCHABLE_CHECK in _draftable(terminals, SHARED)

    def test_a_secretless_write_is_refused(self, terminals):
        response = terminals.clients[REGULAR].post(
            f"{P}/draft-line", json={"handle": PERMISSION_ROW, "new": "always"}
        )
        assert response.status_code in (401, 403), response.text
        assert _ok(terminals.person(REGULAR, "GET", f"{P}/draft"))["lines"] == []


# ---------------------------------------------------------------------------
# Live switches, per-login directories and the shared login


def _switch(terminals: WalkTerminals, login: str, name: str) -> dict[str, Any]:
    switches = _ok(terminals.person(login, "GET", "/api/safety-switches"))["switches"]
    (row,) = [row for row in switches if row["name"] == name]
    return row


class TestTheLoginDirectories:
    def test_a_move_to_the_admins_terminal_is_saved_by_the_service_and_read_back(self, terminals):
        assert _switch(terminals, ADMIN, SWITCH)["on"] is True
        moved = _ok(
            terminals.person(
                ADMIN,
                "POST",
                f"/api/safety-switches/{SWITCH}",
                json={"state": "off", "reason": "walk check"},
            )
        )
        assert moved == {"name": SWITCH, "on": False, "changed": True}
        assert terminals.switch_paths == [f"/switches/{SWITCH}"]

        saved = read_record(terminals.switch_root / ADMIN)
        assert not saved.unreadable
        record = saved.by_name[SWITCH]
        assert (record.state, record.by, record.reason, record.until) == (
            "off",
            ADMIN,
            "walk check",
            None,
        )
        assert _switch(terminals, ADMIN, SWITCH)["on"] is False
        # A terminal started afresh on the admin's directory reads the saved off.
        fresh = SafetySwitches(store_from_env(terminals.environments[ADMIN]))
        fresh.register(SWITCH, "Code review")
        assert fresh.is_on(SWITCH) is False

        _ok(terminals.person(ADMIN, "POST", f"/api/safety-switches/{SWITCH}", json={"state": "on"}))
        assert read_record(terminals.switch_root / ADMIN).by_name[SWITCH].state == "on"
        assert _switch(terminals, ADMIN, SWITCH)["on"] is True

    def test_only_the_admin_has_a_store(self, terminals):
        admin = terminals.environments[ADMIN]
        assert admin[SWITCH_STORE_ENV] == str(terminals.switch_root / ADMIN)
        store = switches_of(terminals.clients[ADMIN].app).store
        assert isinstance(store, ServiceStore)
        for login in (REGULAR, SHARED):
            assert SWITCH_STORE_ENV not in terminals.environments[login]
            assert isinstance(switches_of(terminals.clients[login].app).store, MemoryStore)
            assert not (terminals.switch_root / login).exists()
        assert [path.name for path in terminals.switch_root.iterdir()] == [ADMIN]

    def test_the_regular_login_moves_no_switch(self, terminals):
        response = terminals.person(
            REGULAR, "POST", f"/api/safety-switches/{SWITCH}", json={"state": "off"}
        )
        assert response.status_code == 403, response.text
        assert terminals.switch_paths == []
        assert not (terminals.switch_root / ADMIN / "live_switches.json").exists()

    def test_each_login_has_its_own_state_and_memory_directories(self, terminals):
        states = {terminals.environments[login][STATE_DIR_ENV] for login in LOGINS}
        claudes = {terminals.environments[login][CLAUDE_CONFIG_DIR_ENV] for login in LOGINS}
        assert len(states) == len(claudes) == len(LOGINS)
        for login in LOGINS:
            environment = terminals.environments[login]
            assert Path(environment[STATE_DIR_ENV]).is_dir()
            (memory,) = Path(environment[CLAUDE_CONFIG_DIR_ENV]).glob("projects/*/memory")
            assert memory.is_dir()

    def test_two_people_open_the_shared_login(self, terminals):
        assert len(set(SHARED_PEOPLE)) == 2 and ADMIN not in SHARED_PEOPLE
        for person in SHARED_PEOPLE:
            first = _ok(terminals.opener(person, "GET", "/api/settings"))
            assert first["admin"] is False


# ---------------------------------------------------------------------------
# The walk: stage -> send -> accept -> prepare


class TestTheWalk:
    def test_stage_send_accept_prepare(self, terminals):
        incoming = _request_flow(terminals)
        _admin_takes_the_row(terminals)
        for line in incoming.values():
            assert line["state"] == "sent"
            _accept(terminals, line)
        assert "/preview" in terminals.service_paths

        decisions = _decisions(terminals)
        assert {key: state for key, (state, _, _) in decisions.items()} == {
            (REGULAR, PERMISSION_ROW): DecisionState.ACCEPTED,
            (REGULAR, SWITCHABLE_CHECK): DecisionState.ACCEPTED,
            (ADMIN, PERMISSION_ROW): DecisionState.ACCEPTED,
        }
        drafted = decisions[(REGULAR, SWITCHABLE_CHECK)][2]
        assert drafted.drafted_by is DraftedBy.ASSISTANT

        refs = _refs(_incoming(terminals))
        assert len(refs) == 3
        response = terminals.person(ADMIN, "POST", f"{P}/admin/prepare", json={"lines": refs})
        assert response.status_code == 200, terminals.service_answers[-1][2].decode()
        prepared = response.json()
        assert prepared["url"].startswith("https://forge.example/")

        forge = terminals.forge
        assert forge is not None
        assert len(forge.requests_created) == 1
        (commit,) = forge.commits_created
        assert set(commit["files"]) == {"profile.yml", f"users/{REGULAR}.yml", f"users/{ADMIN}.yml"}
        for state, decision, _ in _decisions(terminals).values():
            assert state is DecisionState.IN_PULL_REQUEST
            assert decision.url == prepared["url"]
