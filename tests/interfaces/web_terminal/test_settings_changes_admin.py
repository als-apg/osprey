"""The admin's settings-changes routes, over a real admin render.

The routes are mounted on a bare app whose terminal login is ``carol``, the
admin of a store under ``tmp_path``, over the fixture's admin render. Other
logins' requests are seeded straight into the store, each with the source fact
and verdict its own terminal would have recorded at send. A shim middleware
stands in for the gate's panel-token admission, as in the requester's suite.
"""

# ruff: noqa: F811
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from osprey.interfaces import web_auth
from osprey.interfaces.common_middleware import PANEL_ADMISSION_STATE_KEY
from osprey.interfaces.web_terminal.routes import settings_changes as routes
from osprey.interfaces.web_terminal.settings_page.payload import change_words
from osprey.interfaces.web_terminal.settings_page.render_reader import read_render
from osprey.settings_changes.judge import verdict_of
from osprey.settings_changes.model import DecisionState, DraftedBy, Line, RequesterState
from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV, RequestStore
from osprey.settings_registry import Scope, registry
from tests.interfaces.web_terminal.conftest import bare_route_app
from tests.interfaces.web_terminal.settings_page.conftest import (  # noqa: F401
    FixtureRenders,
    fixture_renders,
)

pytestmark = pytest.mark.slow

ADMIN = "carol"
SECOND_ADMIN = "dave"
SENDER = "alice"
OTHER = "bob"
P = routes.PREFIX

#: A deployment check: off in the admin render, turning it on tightens.
CHECK = "code_review.enabled"
#: A deployment number: 60 in the admin render.
TIME_LIMIT = "code_review.time_limit"
#: A limits row of the admin render; removing it is a strict change.
CHANNEL = "limits:BR:MAG:HCM:01:CURRENT:SP"
#: A tier-scoped leaf: ``optional`` in the admin render.
TIER_LEAF = "control_system.limits_checking.mode"

ADMIN_ROUTES: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
    ("GET", f"{P}/admin/incoming", None),
    ("POST", f"{P}/admin/accept", {"request_id": "0" * 32, "line_id": CHECK}),
    ("POST", f"{P}/admin/decline", {"request_id": "0" * 32, "line_id": CHECK}),
    ("POST", f"{P}/admin/accept-all", None),
    ("POST", f"{P}/admin/send-and-accept", {"line_id": CHECK}),
    ("POST", f"{P}/admin/preview", {"lines": [{"request_id": "0" * 32, "line_id": CHECK}]}),
    ("POST", f"{P}/admin/prepare", {"lines": [{"request_id": "0" * 32, "line_id": CHECK}]}),
)


class _PanelAdmission:
    """Stamps the gate's panel-token admission mark on requests carrying ``x-panel``."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and (b"x-panel", b"1") in scope.get("headers", []):
            scope.setdefault("state", {})[PANEL_ADMISSION_STATE_KEY] = True
        await self.app(scope, receive, send)


@pytest.fixture
def store_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setenv(STORE_ROOT_ENV, str(root))
    monkeypatch.setenv(ADMINS_ENV, f"{ADMIN},{SECOND_ADMIN}")
    return root


def _client(render: Path, login: str, *, panel: bool = True) -> TestClient:
    app = bare_route_app(
        routes.router,
        project_cwd=str(render),
        terminal_user=login,
        config_panel_enabled=panel,
    )
    app.add_middleware(_PanelAdmission)
    return TestClient(app)


@pytest.fixture
def render(fixture_renders: FixtureRenders) -> Path:
    return fixture_renders.admin


@pytest.fixture
def client(render: Path, store_root: Path) -> TestClient:
    assert store_root.is_dir()
    return _client(render, ADMIN)


def _marks(render: Path, handle: str, old: Any, new: Any) -> list[str]:
    row = registry().keys.get(handle)
    values = row.values if row is not None else ()
    return routes._marks(read_render(render), handle, old, new, values)


def _seed(
    root: Path,
    render: Path,
    handle: str,
    old: Any,
    new: Any,
    *,
    sender: str = SENDER,
    by: DraftedBy = DraftedBy.PERSON,
    reason: str = "needed for the run",
    source: Any = None,
) -> str:
    """Send one line from ``sender``, as its terminal would; the request id."""
    store = RequestStore(root, sender)
    line = Line.draft(handle, old, new, marks=_marks(render, handle, old, new), reason=reason)
    store.put_line(sender, line, by=by)
    fact = source if source is not None else {"value": old, "sources": []}
    sent = store.send(sender, facts={handle: (fact, verdict_of(None))})
    return sent.id


def _admin_store(root: Path) -> RequestStore:
    return RequestStore(root, ADMIN, admin=True)


def _state(root: Path, request_id: str, line_id: str):
    entry = next(e for e in _admin_store(root).incoming() if e.request.id == request_id)
    return entry.state(line_id), entry.decision(line_id)


def _accept(client: TestClient, request_id: str, line_id: str, **extra: Any):
    return client.post(
        f"{P}/admin/accept", json={"request_id": request_id, "line_id": line_id, **extra}
    )


def _stage(client: TestClient, handle: str, new: Any, reason: str = "needed for the run") -> None:
    response = client.post(f"{P}/draft-line", json={"handle": handle, "new": new, "reason": reason})
    assert response.status_code == 200, response.text


# ---------------------------------------------------------------------------
# Who may reach the admin routes


class TestAdminOnly:
    @pytest.mark.usefixtures("store_root")
    @pytest.mark.parametrize(("method", "path", "body"), ADMIN_ROUTES)
    def test_a_login_without_the_config_panel_is_refused(self, render, method, path, body):
        response = _client(render, SENDER, panel=False).request(method, path, json=body)
        assert response.status_code == 403, response.text

    @pytest.mark.usefixtures("store_root")
    @pytest.mark.parametrize(("method", "path", "body"), ADMIN_ROUTES)
    def test_a_login_off_the_admin_list_is_refused(self, render, method, path, body):
        response = _client(render, OTHER).request(method, path, json=body)
        assert response.status_code == 403, response.text
        assert response.json()["detail"] == routes._NOT_ADMIN

    @pytest.mark.parametrize(("method", "path", "body"), ADMIN_ROUTES)
    def test_the_panel_token_is_refused_on_every_admin_route(
        self, client, store_root, render, method, path, body
    ):
        _seed(store_root, render, CHECK, False, True)
        response = client.request(method, path, json=body, headers={"x-panel": "1"})
        assert response.status_code == 403, response.text
        assert response.json()["detail"] == routes._ASSISTANT_REFUSED
        assert (method, path) not in web_auth.PANEL_TIER_ROUTES
        assert all(state is RequesterState.SENT for state in _states(store_root))

    def test_every_admin_route_is_listed_here(self):
        served = {
            (method, route.path)
            for route in routes.router.routes
            if route.path.startswith(f"{P}/admin/")
            for method in route.methods
        }
        assert served == {(method, path) for method, path, _ in ADMIN_ROUTES}


def _states(root: Path) -> list:
    return [
        entry.state(line.id)
        for entry in _admin_store(root).incoming()
        for line in entry.request.lines
    ]


# ---------------------------------------------------------------------------
# The incoming list


class TestIncoming:
    def test_a_drafted_line_carries_drafted_by(self, client, store_root, render):
        _seed(store_root, render, CHECK, False, True, by=DraftedBy.ASSISTANT)
        _seed(store_root, render, TIME_LIMIT, 60.0, 30.0, sender=OTHER)
        requests = client.get(f"{P}/admin/incoming").json()["requests"]
        by_sender = {request["sender"]: request["lines"][0] for request in requests}
        assert by_sender[SENDER]["drafted_by"] == "assistant"
        assert by_sender[OTHER]["drafted_by"] == "person"
        assert by_sender[SENDER]["state"] == "sent"
        assert by_sender[SENDER]["refusal"] is None

    def test_an_approval_line_reads_in_the_rows_words(self, client, store_root, render):
        tool = next(
            handle
            for handle, row in _draftable(client).items()
            if handle.startswith("approval.tools.") and row["current"] == "always"
        )
        copy = next(section for section in registry().sections if section.id == "permissions").copy
        _seed(store_root, render, tool, "always", "skip")
        line = client.get(f"{P}/admin/incoming").json()["requests"][0]["lines"][0]
        assert (line["old_word"], line["new_word"]) == (copy["asks"], copy["runs"])

    def test_a_strict_line_names_what_to_type_and_accept_all_skips_it(
        self, client, store_root, render
    ):
        current = _current(client, CHANNEL)
        _seed(store_root, render, CHANNEL, current, None, source={"entry": current})
        line = client.get(f"{P}/admin/incoming").json()["requests"][0]["lines"][0]
        assert line["typed_name"] == CHANNEL.split(":", 1)[1]
        assert line["accept_all_skips"] is True


def _draftable(client: TestClient) -> dict[str, dict[str, Any]]:
    return {row["handle"]: row for row in client.get(f"{P}/draftable").json()["rows"]}


def _current(client: TestClient, handle: str) -> Any:
    return _draftable(client)[handle]["current"]


# ---------------------------------------------------------------------------
# Accept and decline


class TestAccept:
    def test_accept_records_the_base_fact_and_the_marks(self, client, store_root, render):
        request_id = _seed(store_root, render, CHECK, False, True)
        response = _accept(client, request_id, CHECK)
        assert response.status_code == 200, response.text
        state, decision = _state(store_root, request_id, CHECK)
        assert state is DecisionState.ACCEPTED
        assert decision.by == ADMIN
        assert decision.base_fact["value"] is False
        assert decision.marks == frozenset({"tightens"})

    def test_a_moved_base_is_answered_then_accepted_once_confirmed(
        self, client, store_root, render
    ):
        request_id = _seed(store_root, render, TIME_LIMIT, 30.0, 90.0)
        moved = _accept(client, request_id, TIME_LIMIT)
        assert moved.status_code == 409, moved.text
        body = moved.json()
        assert body["moved"] is True
        assert body["detail"] == routes._MOVED
        assert body["base_fact"]["value"] == 60.0
        assert body["marks"] == _marks(render, TIME_LIMIT, 60.0, 90.0)
        assert _state(store_root, request_id, TIME_LIMIT)[0] is RequesterState.SENT
        confirmed = _accept(client, request_id, TIME_LIMIT, base_fact=body["base_fact"])
        assert confirmed.status_code == 200, confirmed.text
        _, decision = _state(store_root, request_id, TIME_LIMIT)
        assert decision.base_fact["value"] == 60.0
        assert sorted(decision.marks) == body["marks"]

    def test_a_stale_confirmation_does_not_accept(self, client, store_root, render):
        request_id = _seed(store_root, render, TIME_LIMIT, 30.0, 90.0)
        response = _accept(client, request_id, TIME_LIMIT, base_fact={"value": 45.0})
        assert response.status_code == 409
        assert response.json()["moved"] is True

    def test_a_strict_line_needs_the_typed_name(self, client, store_root, render):
        current = _current(client, CHANNEL)
        request_id = _seed(store_root, render, CHANNEL, current, None, source={"entry": current})
        refused = _accept(client, request_id, CHANNEL)
        assert refused.status_code == 409
        assert refused.json()["detail"] == routes._TYPE_NAME
        wrong = _accept(client, request_id, CHANNEL, typed_name="something else")
        assert wrong.status_code == 409
        typed = CHANNEL.split(":", 1)[1]
        assert _accept(client, request_id, CHANNEL, typed_name=typed).status_code == 200

    def test_a_loosening_line_without_a_reason_is_accepted(self, client, store_root, render):
        request_id = _seed(store_root, render, TIME_LIMIT, 60.0, 30.0, reason="")
        response = _accept(client, request_id, TIME_LIMIT)
        assert response.status_code == 200, response.text
        state, decision = _state(store_root, request_id, TIME_LIMIT)
        assert state is DecisionState.ACCEPTED
        assert decision.marks == frozenset({"loosens"})

    def test_the_line_is_judged_by_its_send_verdict(self, client, store_root):
        store = RequestStore(store_root, SENDER)
        store.put_line(
            SENDER,
            Line.draft(CHECK, False, True, marks={"tightens"}, reason="r"),
            by=DraftedBy.PERSON,
        )
        refused = {"fault_id": "not_proposable", "params": {}}
        sent = store.send(SENDER, facts={CHECK: ({"value": False}, refused)})
        response = _accept(client, sent.id, CHECK)
        assert response.status_code == 400
        assert response.json()["detail"] == change_words()["faults"]["not_proposable"]

    def test_a_second_accepted_line_on_one_setting_is_refused(self, client, store_root, render):
        first = _seed(store_root, render, CHECK, False, True)
        second = _seed(store_root, render, CHECK, False, True, sender=OTHER)
        assert _accept(client, first, CHECK).status_code == 200
        response = _accept(client, second, CHECK)
        assert response.status_code == 409
        assert response.json()["detail"] == routes._CONFLICT
        assert _state(store_root, second, CHECK)[0] is RequesterState.SENT

    def test_a_double_decision_is_refused(self, client, store_root, render):
        request_id = _seed(store_root, render, CHECK, False, True)
        assert _accept(client, request_id, CHECK).status_code == 200
        again = _accept(client, request_id, CHECK)
        assert again.status_code == 409
        decline = client.post(
            f"{P}/admin/decline", json={"request_id": request_id, "line_id": CHECK}
        )
        assert decline.status_code == 409
        assert _state(store_root, request_id, CHECK)[0] is DecisionState.ACCEPTED

    def test_two_admins_decide_a_line_once(self, client, store_root, render):
        request_id = _seed(store_root, render, CHECK, False, True)
        second = _client(render, SECOND_ADMIN)
        assert second.get(f"{P}/admin/incoming").status_code == 200
        assert _accept(client, request_id, CHECK).status_code == 200
        response = second.post(
            f"{P}/admin/decline",
            json={"request_id": request_id, "line_id": CHECK, "reason": "no"},
        )
        assert response.status_code == 409
        _, decision = _state(store_root, request_id, CHECK)
        assert decision.by == ADMIN

    def test_a_withdrawn_line_is_not_accepted(self, client, store_root, render):
        request_id = _seed(store_root, render, CHECK, False, True)
        RequestStore(store_root, SENDER).withdraw(SENDER, request_id, CHECK)
        assert _accept(client, request_id, CHECK).status_code == 409

    def test_an_unknown_line_is_not_found(self, client):
        assert _accept(client, "0" * 32, CHECK).status_code == 404

    def test_a_tier_scoped_leaf_the_admins_tier_sets_is_not_base_checked(
        self, client, store_root, render, monkeypatch
    ):
        from osprey.settings_changes.model import scope_of

        assert scope_of(TIER_LEAF) is Scope.TIER
        # The sender's render showed `exclusive`; this render shows `optional`.
        request_id = _seed(
            store_root,
            render,
            TIER_LEAF,
            "exclusive",
            "optional",
            source={"value": "exclusive", "sources": ["profile.yml:2"]},
        )
        typed = routes._name_of(TIER_LEAF)
        moved = _accept(client, request_id, TIER_LEAF, typed_name=typed)
        assert moved.status_code == 409 and moved.json()["moved"] is True

        real = routes.change_facts

        def tier_sets_it(facts, login, environ):
            judged = real(facts, login, environ)
            sources = {**judged.sources, TIER_LEAF: ["tiers/admin.yml:4"]}
            return dataclasses.replace(judged, sources=sources)

        monkeypatch.setattr(routes, "change_facts", tier_sets_it)
        response = _accept(client, request_id, TIER_LEAF, typed_name=typed)
        assert response.status_code == 200, response.text
        _, decision = _state(store_root, request_id, TIER_LEAF)
        assert decision.base_fact == routes.UNCHECKED
        assert decision.marks == frozenset({"loosens"})

    def test_decline_records_the_reason(self, client, store_root, render):
        request_id = _seed(store_root, render, CHECK, False, True)
        response = client.post(
            f"{P}/admin/decline",
            json={"request_id": request_id, "line_id": CHECK, "reason": " not now "},
        )
        assert response.status_code == 200, response.text
        state, decision = _state(store_root, request_id, CHECK)
        assert state is DecisionState.DECLINED
        assert decision.reason == "not now"


class TestAcceptAll:
    def test_accept_all_skips_loosening_lines_and_accepts_tightening_ones(
        self, client, store_root, render
    ):
        assert registry().change_rules.accept_all_skips == frozenset({"loosens", "acts_outside"})
        tightening = _seed(store_root, render, CHECK, False, True, reason="")
        loosening = _seed(store_root, render, TIME_LIMIT, 60.0, 30.0, sender=OTHER)
        response = client.post(f"{P}/admin/accept-all")
        assert response.status_code == 200, response.text
        assert response.json() == {
            "accepted": [{"request_id": tightening, "line_id": CHECK}],
            "skipped": [{"request_id": loosening, "line_id": TIME_LIMIT, "marks": ["loosens"]}],
        }
        assert _state(store_root, tightening, CHECK)[0] is DecisionState.ACCEPTED
        assert _state(store_root, loosening, TIME_LIMIT)[0] is RequesterState.SENT

    def test_accept_all_accepts_a_tightening_line_once_per_setting_and_skips_a_moved_base(
        self, client, store_root, render
    ):
        first = _seed(store_root, render, CHECK, False, True)
        second = _seed(store_root, render, CHECK, False, True, sender=OTHER)
        moved = _seed(store_root, render, TIME_LIMIT, 30.0, 90.0)
        body = client.post(f"{P}/admin/accept-all").json()
        assert body["accepted"] == [{"request_id": first, "line_id": CHECK}]
        skipped = {(item["request_id"], item["line_id"]): item for item in body["skipped"]}
        assert set(skipped) == {(second, CHECK), (moved, TIME_LIMIT)}
        assert skipped[(second, CHECK)]["marks"] == ["tightens"]
        assert all(isinstance(item["marks"], list) for item in body["skipped"])
        assert _state(store_root, second, CHECK)[0] is RequesterState.SENT
        assert _state(store_root, moved, TIME_LIMIT)[0] is RequesterState.SENT

    def test_accept_all_names_every_skipped_line_with_the_marks_that_left_it(
        self, client, store_root, render
    ):
        first = _seed(store_root, render, TIME_LIMIT, 60.0, 30.0)
        second = _seed(store_root, render, TIME_LIMIT, 60.0, 20.0, sender=OTHER)
        body = client.post(f"{P}/admin/accept-all").json()
        assert body["accepted"] == []
        assert body["skipped"] == [
            {"request_id": first, "line_id": TIME_LIMIT, "marks": ["loosens"]},
            {"request_id": second, "line_id": TIME_LIMIT, "marks": ["loosens"]},
        ]


# ---------------------------------------------------------------------------
# The admin's own lines


class TestSendAndAccept:
    def _incoming_lines(self, client: TestClient) -> list[dict]:
        return [
            line
            for request in client.get(f"{P}/admin/incoming").json()["requests"]
            for line in request["lines"]
        ]

    def test_an_admin_line_goes_straight_to_accepted(self, client, store_root):
        _stage(client, CHECK, True)
        response = client.post(f"{P}/admin/send-and-accept", json={"line_id": CHECK})
        assert response.status_code == 200, response.text
        (line,) = self._incoming_lines(client)
        assert line["state"] == "accepted"
        assert line["decided_by"] == ADMIN
        assert client.get(f"{P}/draft").json()["lines"] == []
        request_id = response.json()["request"]["id"]
        _, decision = _state(store_root, request_id, CHECK)
        assert decision.base_fact["value"] is False
        assert decision.marks == frozenset({"tightens"})

    def test_it_survives_the_admins_further_staging(self, client):
        _stage(client, CHECK, True)
        assert client.post(f"{P}/admin/send-and-accept", json={"line_id": CHECK}).status_code == 200
        _stage(client, CHECK, True, reason="again")
        assert client.delete(f"{P}/draft/{CHECK}").status_code == 200
        (line,) = self._incoming_lines(client)
        assert line["state"] == "accepted"

    def test_a_second_on_the_same_setting_conflicts(self, client):
        _stage(client, CHECK, True)
        assert client.post(f"{P}/admin/send-and-accept", json={"line_id": CHECK}).status_code == 200
        _stage(client, CHECK, True)
        response = client.post(f"{P}/admin/send-and-accept", json={"line_id": CHECK})
        assert response.status_code == 409
        assert response.json()["detail"] == routes._CONFLICT

    def test_a_marked_line_needs_no_reason(self, client):
        _stage(client, CHECK, True, reason="")
        response = client.post(f"{P}/admin/send-and-accept", json={"line_id": CHECK})
        assert response.status_code == 200, response.text
        (line,) = self._incoming_lines(client)
        assert line["state"] == "accepted" and line["reason"] == ""

    def test_a_strict_line_needs_the_typed_name(self, client):
        _stage(client, CHANNEL, None)
        refused = client.post(f"{P}/admin/send-and-accept", json={"line_id": CHANNEL})
        assert refused.status_code == 409
        assert refused.json()["detail"] == routes._TYPE_NAME
        typed = CHANNEL.split(":", 1)[1]
        response = client.post(
            f"{P}/admin/send-and-accept", json={"line_id": CHANNEL, "typed_name": typed}
        )
        assert response.status_code == 200, response.text

    def test_a_line_the_judge_refuses_is_refused(self, client, monkeypatch):
        _stage(client, CHECK, True)
        from osprey.settings_changes.judge import Fault, Refusal

        monkeypatch.setattr(routes, "judge_change", lambda *a: Refusal(Fault.NOT_PROPOSABLE, {}))
        response = client.post(f"{P}/admin/send-and-accept", json={"line_id": CHECK})
        assert response.status_code == 400
        assert len(client.get(f"{P}/draft").json()["lines"]) == 1

    def test_a_moved_base_is_answered_first(self, client, store_root):
        _stage(client, TIME_LIMIT, 90.0)
        store = RequestStore(store_root, ADMIN)
        # The line was drafted on 30, which this render no longer shows.
        assert store.remove_line(ADMIN, TIME_LIMIT)
        line = Line.draft(TIME_LIMIT, 30.0, 90.0, marks={"loosens"}, reason="longer runs")
        store.put_line(ADMIN, line, by=DraftedBy.PERSON)
        assert store.draft(ADMIN).line(TIME_LIMIT).old == 30.0
        moved = client.post(f"{P}/admin/send-and-accept", json={"line_id": TIME_LIMIT})
        assert moved.status_code == 409, moved.text
        base = moved.json()["base_fact"]
        assert base["value"] == 60.0
        response = client.post(
            f"{P}/admin/send-and-accept", json={"line_id": TIME_LIMIT, "base_fact": base}
        )
        assert response.status_code == 200, response.text
