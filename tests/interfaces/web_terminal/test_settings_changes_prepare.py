"""The admin's preview and prepare routes, and the service branches of accept.

The routes are mounted on a bare app whose terminal login is ``carol``, the
admin of a store under ``tmp_path``, over the fixture's admin render. The pull
request service is the real change-proposals app holding a fake forge, reached
through the terminal's own panel resolution and credential injection: the
admin render's ``change-proposals`` entry is declared on loopback, the shared
proxy client carries the call in-process, and the service admits the terminal
by the operator secret the proxy injects. Other logins' requests are seeded
straight into the store, as their terminals would have sent them.

The last part builds a deployment with the service on and the panel-builder
application given its forge, and reads back which containers are handed either
forge's variables.
"""

# ruff: noqa: F811
from __future__ import annotations

import copy
import dataclasses
import re
import shutil
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from osprey.apps.sdk.forge import ForgeError, OpenRequest
from osprey.interfaces.change_proposals import app as service
from osprey.interfaces.common_middleware import PANEL_ADMISSION_STATE_KEY
from osprey.interfaces.web_auth import WebCredentials
from osprey.interfaces.web_terminal.routes import settings_changes as routes
from osprey.interfaces.web_terminal.settings_page.payload import change_words
from osprey.settings_changes.judge import verdict_of
from osprey.settings_changes.model import DecisionState, DraftedBy, Line, RequesterState
from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV, RequestStore, Side
from tests.interfaces.change_proposals.fakes import FakeForge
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

#: The operator secret the admin terminal holds, which the service's roster names.
SECRET = "terminal-secret-" + "s" * 32
#: Where the admin render declares the service: loopback, so it earns credentials.
SERVICE_URL = "http://127.0.0.1:8291"

#: A deployment check: off in the admin render and unset at base.
CHECK = "code_review.enabled"
#: A second deployment check line, for a second preparation.
TIME_LIMIT = "code_review.time_limit"
#: A per-login choice: it lands in the sender's own person file.
PER_LOGIN = "approval.tools.channel_read"

PROFILE = """\
extends: hello-world
name: Proposals Fixture
project_name: pf
config:
  modules.web_terminals.enabled: true
  modules.web_terminals.image_source: local
  modules.web_terminals.default_tier: readonly
  modules.web_terminals.users:
    - {name: alice, index: 0, tier: readonly}
    - {name: bob, index: 1, tier: readonly}
    - {name: carol, index: 2, tier: readonly}
"""


def deployment(**changes: str | None) -> dict[str, str]:
    """The deployment's repository at base."""
    files: dict[str, str | None] = {
        "profile.yml": PROFILE,
        "tiers/readonly.yml": "name: Read only\n",
    }
    files.update(changes)
    return {path: text for path, text in files.items() if text is not None}


def person_file(value: str) -> str:
    return f"config:\n  {PER_LOGIN}: {value}\n"


class _PanelAdmission:
    """Stamps the gate's panel-token admission mark on requests carrying ``x-panel``."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and (b"x-panel", b"1") in scope.get("headers", []):
            scope.setdefault("state", {})[PANEL_ADMISSION_STATE_KEY] = True
        await self.app(scope, receive, send)


class Calls:
    """Every call that reached the service, with what the store held at that moment."""

    def __init__(self, app: Any, snapshot: Callable[[], Any]) -> None:
        self.app = app
        self.snapshot = snapshot
        self.seen: list[tuple[str, str, Any]] = []

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            self.seen.append((scope["method"], scope["path"], self.snapshot()))
        await self.app(scope, receive, send)

    def paths(self) -> list[str]:
        return [path for _, path, _ in self.seen]


class _AnswerLost(httpx.AsyncBaseTransport):
    """Delivers ``/proposals`` calls, then loses the answer: the terminal stopped waiting."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self.inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        if request.url.path == "/proposals":
            await response.aread()
            raise httpx.ReadTimeout("no answer in time", request=request)
        return response


@pytest.fixture
def store_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setenv(STORE_ROOT_ENV, str(root))
    monkeypatch.setenv(ADMINS_ENV, f"{ADMIN},{SECOND_ADMIN}")
    return root


@pytest.fixture
def render(fixture_renders: FixtureRenders) -> Path:
    return fixture_renders.admin


@pytest.fixture
def no_accept_all_skips(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept all skips no mark, so only the base decides what it leaves.

    Every mark is skipped by default, and every proposable change carries one.
    """
    real = routes.registry()
    rules = dataclasses.replace(real.change_rules, accept_all_skips=frozenset())

    class _Registry:
        change_rules = rules

        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

    monkeypatch.setattr(routes, "registry", _Registry)


def service_app(store_root: Path, forge: FakeForge | None) -> Any:
    """The change-proposals service over ``store_root``; ``None`` names no forge."""
    environment = {STORE_ROOT_ENV: str(store_root), ADMINS_ENV: f"{ADMIN},{SECOND_ADMIN}"}
    app = service.create_app(env=environment, forge=(lambda: forge) if forge else None)
    app.state.web_credentials = WebCredentials(
        operator_secret="service-secret-" + "o" * 32,
        panel_token="service-panel-" + "p" * 32,
        roster_secrets=(SECRET,),
        roster_owners=(ADMIN,),
    )
    return app


def terminal(
    render: Path,
    *,
    login: str = ADMIN,
    transport: httpx.AsyncBaseTransport | None = None,
) -> TestClient:
    """The admin terminal's routes; with ``transport``, the service is declared."""
    state: dict[str, Any] = {
        "web_credentials": WebCredentials(
            operator_secret=SECRET,
            panel_token="terminal-panel-" + "p" * 32,
            roster_secrets=(),
            roster_owners=(),
        )
    }
    if transport is not None:
        state["custom_panels"] = [
            {"id": "change-proposals", "url": SERVICE_URL, "configDefined": True}
        ]
        state["proxy_client"] = httpx.AsyncClient(transport=transport, trust_env=False)
    app = bare_route_app(
        routes.router,
        project_cwd=str(render),
        terminal_user=login,
        config_panel_enabled=True,
        **state,
    )
    app.add_middleware(_PanelAdmission)
    return TestClient(app)


def wired(render: Path, store_root: Path, forge: FakeForge | None) -> tuple[TestClient, Calls]:
    """The admin terminal with the service declared and the calls it receives."""
    calls = Calls(service_app(store_root, forge), lambda: _states(store_root))
    return terminal(render, transport=httpx.ASGITransport(app=calls)), calls


def _admin_store(root: Path) -> RequestStore:
    return RequestStore(root, ADMIN, admin=True)


def _states(root: Path) -> dict[tuple[str, str], Any]:
    return {
        (entry.request.id, line.id): (entry.state(line.id), entry.decision(line.id))
        for entry in _admin_store(root).incoming()
        for line in entry.request.lines
    }


def _state(root: Path, request_id: str, line_id: str) -> tuple[Any, Any]:
    return _states(root)[(request_id, line_id)]


def _seed(
    root: Path,
    handle: str,
    old: Any,
    new: Any,
    *,
    sender: str = SENDER,
    marks: tuple[str, ...] = ("tightens",),
    source: Any = None,
) -> str:
    """Send one line from ``sender``, as its terminal would; the request id."""
    store = RequestStore(root, sender)
    line = Line.draft(handle, old, new, marks=set(marks), reason="needed for the run")
    store.put_line(sender, line, by=DraftedBy.PERSON)
    fact = source if source is not None else {"value": old, "sources": []}
    return store.send(sender, facts={handle: (fact, verdict_of(None))}).id


def _accepted(root: Path, handle: str, old: Any, new: Any, **kwargs: Any) -> str:
    """A line sent and accepted on an unset base; the request id."""
    request_id = _seed(root, handle, old, new, **kwargs)
    _admin_store(root).transition(
        Side.DECISION,
        request_id,
        handle,
        "sent",
        "accepted",
        ADMIN,
        base_fact={"set": False, "value": None},
    )
    return request_id


def _preparing(root: Path, request_id: str, handle: str, branch: str, since: str) -> None:
    _admin_store(root).transition(
        Side.DECISION,
        request_id,
        handle,
        "accepted",
        "preparing",
        ADMIN,
        branch=branch,
        preparing_since=since,
    )


def _ago(seconds: float) -> str:
    return (routes._now() - timedelta(seconds=seconds)).isoformat()


def _accept(client: TestClient, request_id: str, line_id: str, **extra: Any) -> httpx.Response:
    return client.post(
        f"{P}/admin/accept", json={"request_id": request_id, "line_id": line_id, **extra}
    )


def _prepare(client: TestClient, *refs: tuple[str, str]) -> httpx.Response:
    lines = [{"request_id": request_id, "line_id": line_id} for request_id, line_id in refs]
    return client.post(f"{P}/admin/prepare", json={"lines": lines})


def _preview(client: TestClient, *refs: tuple[str, str]) -> httpx.Response:
    lines = [{"request_id": request_id, "line_id": line_id} for request_id, line_id in refs]
    return client.post(f"{P}/admin/preview", json={"lines": lines})


def _unreachable() -> httpx.MockTransport:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    return httpx.MockTransport(refuse)


class _SilentForge(FakeForge):
    """A forge that answers no read."""

    def read(self, path: str, ref: str) -> bytes | None:  # noqa: ARG002
        raise ForgeError(None, "the forge did not answer")


class _RefusingForge(FakeForge):
    """A forge that refuses every commit."""

    def commit(self, **_kwargs: Any) -> None:
        raise ForgeError(403, "pushing is not allowed")


# ---------------------------------------------------------------------------
# Who may reach preview and prepare


class TestAdminOnly:
    @pytest.mark.usefixtures("store_root")
    @pytest.mark.parametrize("route", ["preview", "prepare"])
    def test_the_panel_token_is_refused(self, render, store_root, route):
        client, calls = wired(render, store_root, FakeForge(deployment()))
        response = client.post(
            f"{P}/admin/{route}",
            json={"lines": [{"request_id": "0" * 32, "line_id": CHECK}]},
            headers={"x-panel": "1"},
        )
        assert response.status_code == 403, response.text
        assert response.json()["detail"] == routes._ASSISTANT_REFUSED
        assert calls.seen == []

    @pytest.mark.usefixtures("store_root")
    @pytest.mark.parametrize("route", ["preview", "prepare"])
    def test_a_login_off_the_admin_list_is_refused(self, render, store_root, route):
        calls = Calls(service_app(store_root, FakeForge(deployment())), dict)
        client = terminal(render, login=OTHER, transport=httpx.ASGITransport(app=calls))
        response = client.post(
            f"{P}/admin/{route}", json={"lines": [{"request_id": "0" * 32, "line_id": CHECK}]}
        )
        assert response.status_code == 403
        assert calls.seen == []

    @pytest.mark.parametrize("route", ["preview", "prepare"])
    def test_naming_no_line_is_refused(self, render, store_root, route):
        client, _ = wired(render, store_root, FakeForge(deployment()))
        response = client.post(f"{P}/admin/{route}", json={"lines": []})
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# No service: none declared, or one that is not set up


class TestNoService:
    def test_preview_and_prepare_answer_the_one_sentence_with_none_declared(
        self, render, store_root
    ):
        request_id = _accepted(store_root, CHECK, False, True)
        client = terminal(render)
        no_forge = change_words()["no_forge"]
        for response in (
            _preview(client, (request_id, CHECK)),
            _prepare(client, (request_id, CHECK)),
        ):
            assert response.status_code == 409
            assert response.json()["detail"] == no_forge
        assert _state(store_root, request_id, CHECK)[0] is DecisionState.ACCEPTED

    def test_a_service_that_is_not_set_up_counts_as_none(self, render, store_root):
        request_id = _accepted(store_root, CHECK, False, True)
        client, calls = wired(render, store_root, None)
        no_forge = change_words()["no_forge"]
        assert _preview(client, (request_id, CHECK)).json()["detail"] == no_forge
        assert _prepare(client, (request_id, CHECK)).json()["detail"] == no_forge
        state, decision = _state(store_root, request_id, CHECK)
        assert state is DecisionState.ACCEPTED
        assert decision.branch is None
        assert "/proposals" not in calls.paths()

    def test_accept_against_a_service_that_is_not_set_up_checks_this_render(
        self, render, store_root
    ):
        request_id = _seed(store_root, CHECK, False, True)
        client, calls = wired(render, store_root, None)
        response = _accept(client, request_id, CHECK)
        assert response.status_code == 200, response.text
        state, decision = _state(store_root, request_id, CHECK)
        assert state is DecisionState.ACCEPTED
        assert decision.base_fact["value"] is False
        assert calls.paths() == ["/preview"]


# ---------------------------------------------------------------------------
# Accept with the service: every line against the forge's base


class TestAcceptWithTheService:
    def test_an_unmoved_line_is_accepted_with_the_forge_base(self, render, store_root):
        request_id = _seed(store_root, CHECK, False, True)
        client, calls = wired(render, store_root, FakeForge(deployment()))
        response = _accept(client, request_id, CHECK)
        assert response.status_code == 200, response.text
        state, decision = _state(store_root, request_id, CHECK)
        assert state is DecisionState.ACCEPTED
        assert decision.base_fact == {"set": False, "value": None}
        assert calls.paths() == ["/preview"]

    def test_a_moved_per_login_base_records_nothing_until_confirmed(self, render, store_root):
        """The forge sets the sender's own choice already: the line no longer tightens."""
        request_id = _seed(store_root, PER_LOGIN, "skip", "always")
        forge = FakeForge(deployment(**{"users/alice.yml": person_file("always")}))
        client, _ = wired(render, store_root, forge)

        moved = _accept(client, request_id, PER_LOGIN)
        assert moved.status_code == 409, moved.text
        body = moved.json()
        assert body["moved"] is True
        assert body["base_fact"] == {"set": True, "value": "always"}
        assert body["marks"] == []
        assert _state(store_root, request_id, PER_LOGIN) == (RequesterState.SENT, None)

        stale = _accept(client, request_id, PER_LOGIN, base_fact={"set": True, "value": "ask"})
        assert stale.status_code == 409
        assert _state(store_root, request_id, PER_LOGIN) == (RequesterState.SENT, None)

        confirmed = _accept(client, request_id, PER_LOGIN, base_fact=body["base_fact"])
        assert confirmed.status_code == 200, confirmed.text
        state, decision = _state(store_root, request_id, PER_LOGIN)
        assert state is DecisionState.ACCEPTED
        assert decision.base_fact == {"set": True, "value": "always"}
        assert decision.marks == frozenset()

    def test_a_line_the_base_refuses_is_not_accepted(self, render, store_root, monkeypatch):
        request_id = _seed(store_root, CHECK, False, True)
        client, _ = wired(render, store_root, FakeForge(deployment()))
        from osprey.interfaces.change_proposals import prepare as service_prepare
        from osprey.settings_changes.judge import Fault, Refusal

        monkeypatch.setattr(
            service_prepare, "_base_refusal", lambda *_: Refusal(Fault.NOT_PROPOSABLE, {})
        )
        response = _accept(client, request_id, CHECK)
        assert response.status_code == 400
        assert response.json()["detail"] == change_words()["faults"]["not_proposable"]
        assert _state(store_root, request_id, CHECK) == (RequesterState.SENT, None)

    def test_an_unreachable_forge_refuses_and_records_nothing(self, render, store_root):
        request_id = _seed(store_root, CHECK, False, True)
        client, _ = wired(render, store_root, _SilentForge(deployment()))
        response = _accept(client, request_id, CHECK)
        assert response.status_code == 502
        assert response.json()["detail"] == routes._UNREACHABLE
        assert _state(store_root, request_id, CHECK) == (RequesterState.SENT, None)

    def test_an_unreachable_service_refuses_and_records_nothing(self, render, store_root):
        request_id = _seed(store_root, CHECK, False, True)
        client = terminal(render, transport=_unreachable())
        response = _accept(client, request_id, CHECK)
        assert response.status_code == 502
        assert response.json()["detail"] == routes._UNREACHABLE
        assert _state(store_root, request_id, CHECK) == (RequesterState.SENT, None)

    @pytest.mark.usefixtures("no_accept_all_skips")
    def test_accept_all_skips_a_moved_line_and_accepts_the_rest(self, render, store_root):
        moved = _seed(store_root, PER_LOGIN, "skip", "always")
        steady = _seed(store_root, CHECK, False, True, sender=OTHER)
        forge = FakeForge(deployment(**{"users/alice.yml": person_file("ask")}))
        client, calls = wired(render, store_root, forge)
        response = client.post(f"{P}/admin/accept-all")
        assert response.status_code == 200, response.text
        assert response.json()["accepted"] == [{"request_id": steady, "line_id": CHECK}]
        assert _state(store_root, moved, PER_LOGIN) == (RequesterState.SENT, None)
        assert calls.paths() == ["/preview"]

    @pytest.mark.usefixtures("no_accept_all_skips")
    def test_accept_all_against_an_unreachable_service_records_nothing(self, render, store_root):
        request_id = _seed(store_root, CHECK, False, True)
        client = terminal(render, transport=_unreachable())
        response = client.post(f"{P}/admin/accept-all")
        assert response.status_code == 502
        assert _state(store_root, request_id, CHECK) == (RequesterState.SENT, None)


class TestSendAndAcceptWithTheService:
    def _draft(self, root: Path, handle: str, old: Any, new: Any) -> None:
        store = RequestStore(root, ADMIN)
        line = Line.draft(handle, old, new, marks={"tightens"}, reason="for the run")
        store.put_line(ADMIN, line, by=DraftedBy.PERSON)

    def test_a_moved_base_on_the_admins_own_per_login_line_records_nothing_until_confirmed(
        self, render, store_root
    ):
        self._draft(store_root, PER_LOGIN, "skip", "always")
        forge = FakeForge(deployment(**{"users/carol.yml": person_file("always")}))
        client, calls = wired(render, store_root, forge)

        moved = client.post(f"{P}/admin/send-and-accept", json={"line_id": PER_LOGIN})
        assert moved.status_code == 409, moved.text
        body = moved.json()
        assert body["base_fact"] == {"set": True, "value": "always"}
        assert body["marks"] == []
        assert _states(store_root) == {}
        assert RequestStore(store_root, ADMIN).draft(ADMIN).line(PER_LOGIN) is not None
        assert calls.paths() == ["/preview"]

        confirmed = client.post(
            f"{P}/admin/send-and-accept",
            json={"line_id": PER_LOGIN, "base_fact": body["base_fact"]},
        )
        assert confirmed.status_code == 200, confirmed.text
        request_id = confirmed.json()["request"]["id"]
        state, decision = _state(store_root, request_id, PER_LOGIN)
        assert state is DecisionState.ACCEPTED
        assert decision.base_fact == {"set": True, "value": "always"}
        assert decision.marks == frozenset()

    def test_an_unreachable_service_leaves_the_line_in_the_tray(self, render, store_root):
        self._draft(store_root, CHECK, False, True)
        client = terminal(render, transport=_unreachable())
        response = client.post(f"{P}/admin/send-and-accept", json={"line_id": CHECK})
        assert response.status_code == 502
        assert _states(store_root) == {}
        assert RequestStore(store_root, ADMIN).draft(ADMIN).line(CHECK) is not None


# ---------------------------------------------------------------------------
# Preview


class TestPreview:
    def test_preview_answers_each_line_and_records_nothing(self, render, store_root):
        request_id = _seed(store_root, CHECK, False, True)
        client, _ = wired(render, store_root, FakeForge(deployment()))
        response = _preview(client, (request_id, CHECK))
        assert response.status_code == 200, response.text
        (line,) = response.json()["lines"]
        assert line == {
            "request_id": request_id,
            "label": "Code review",
            "sender": SENDER,
            "state": "sent",
            "file": "profile.yml",
            "change": "replaced",
            "base": {"set": False, "value": None},
            "moved": False,
            "marks": ["tightens"],
            "refusal": None,
        }
        assert _state(store_root, request_id, CHECK) == (RequesterState.SENT, None)

    def test_each_line_is_shown_under_its_row_label(self, render, store_root):
        """Another login's per-login row too, which the admin's own rows do not hold."""
        lines = preview_payload(render, store_root)["lines"]
        assert [line["label"] for line in lines] == ["Code review", "Read channel values"]
        assert all("handle" not in line for line in lines)

    def test_a_handle_with_no_registry_row_is_shown_by_its_name(self):
        assert routes._label_of("limits:SR:BEAM") == "SR:BEAM"
        assert routes._label_of("watchdogs.beam_sweep.enabled") == "Beam sweep"
        assert routes._label_of(None) == ""

    def test_an_unreachable_service_is_one_sentence(self, render, store_root):
        request_id = _seed(store_root, CHECK, False, True)
        response = _preview(terminal(render, transport=_unreachable()), (request_id, CHECK))
        assert response.status_code == 502
        assert response.json()["detail"] == routes._UNREACHABLE


def preview_payload(render: Path, store_root: Path) -> dict[str, Any]:
    """What the admin's preview route answers for one sent line of each file kind."""
    check = _seed(store_root, CHECK, False, True)
    per_login = _seed(store_root, PER_LOGIN, "skip", "always", sender=OTHER)
    forge = FakeForge(deployment(**{"users/bob.yml": person_file("ask")}))
    client, _ = wired(render, store_root, forge)
    response = _preview(client, (check, CHECK), (per_login, PER_LOGIN))
    assert response.status_code == 200, response.text
    return response.json()


# ---------------------------------------------------------------------------
# Prepare


class TestPrepare:
    def test_a_selection_lands_in_one_pull_request(self, render, store_root):
        first = _accepted(store_root, CHECK, False, True)
        second = _accepted(store_root, PER_LOGIN, "skip", "always", sender=OTHER)
        forge = FakeForge(deployment())
        client, _ = wired(render, store_root, forge)
        response = _prepare(client, (first, CHECK), (second, PER_LOGIN))
        assert response.status_code == 200, response.text
        url = response.json()["url"]
        branch = routes.branch_of([(first, CHECK), (second, PER_LOGIN)])
        for request_id, handle in ((first, CHECK), (second, PER_LOGIN)):
            state, decision = _state(store_root, request_id, handle)
            assert state is DecisionState.IN_PULL_REQUEST
            assert decision.url == url
            assert decision.branch == branch
        assert [made["branch"] for made in forge.requests_created] == [branch]

    def test_the_service_is_called_only_after_the_compare_and_set(self, render, store_root):
        request_id = _accepted(store_root, CHECK, False, True)
        client, calls = wired(render, store_root, FakeForge(deployment()))
        assert _prepare(client, (request_id, CHECK)).status_code == 200
        (at_call,) = [snapshot for _, path, snapshot in calls.seen if path == "/proposals"]
        state, decision = at_call[(request_id, CHECK)]
        assert state is DecisionState.PREPARING
        assert decision.branch == routes.branch_of([(request_id, CHECK)])
        assert decision.preparing_since

    def test_a_line_that_is_not_accepted_is_refused_before_any_call(self, render, store_root):
        request_id = _seed(store_root, CHECK, False, True)
        client, calls = wired(render, store_root, FakeForge(deployment()))
        response = _prepare(client, (request_id, CHECK))
        assert response.status_code == 409
        assert response.json()["detail"] == routes._NOT_ACCEPTED
        assert "/proposals" not in calls.paths()

    def test_a_moved_base_voids_the_decision(self, render, store_root):
        moved = _accepted(store_root, PER_LOGIN, "skip", "always")
        steady = _accepted(store_root, CHECK, False, True, sender=OTHER)
        forge = FakeForge(deployment(**{"users/alice.yml": person_file("ask")}))
        client, _ = wired(render, store_root, forge)
        response = _prepare(client, (moved, PER_LOGIN), (steady, CHECK))
        assert response.status_code == 409, response.text
        body = response.json()
        assert body["detail"] == routes._PREPARE_MOVED
        assert [(line["request_id"], line["line_id"]) for line in body["moved"]] == [
            (moved, PER_LOGIN)
        ]
        assert _state(store_root, moved, PER_LOGIN) == (RequesterState.SENT, None)
        state, decision = _state(store_root, steady, CHECK)
        assert state is DecisionState.ACCEPTED
        assert decision.branch is None
        assert forge.requests_created == []

    def test_a_refused_preparation_goes_back_to_accepted(self, render, store_root):
        request_id = _accepted(store_root, CHECK, False, True)
        forge = _RefusingForge(deployment())
        client, _ = wired(render, store_root, forge)
        response = _prepare(client, (request_id, CHECK))
        assert response.status_code == 409
        assert response.json()["detail"] == routes._NOT_PREPARED
        state, decision = _state(store_root, request_id, CHECK)
        assert state is DecisionState.ACCEPTED
        assert decision.branch is None and decision.preparing_since is None

    def test_a_line_the_base_refuses_relays_its_fault(self, render, store_root, monkeypatch):
        request_id = _accepted(store_root, CHECK, False, True)
        forge = FakeForge(deployment())
        client, _ = wired(render, store_root, forge)
        from osprey.interfaces.change_proposals import prepare as service_prepare
        from osprey.settings_changes.judge import Fault, Refusal

        monkeypatch.setattr(
            service_prepare, "_base_refusal", lambda *_: Refusal(Fault.NOT_PROPOSABLE, {})
        )
        response = _prepare(client, (request_id, CHECK))
        assert response.status_code == 409
        assert response.json()["detail"] == change_words()["faults"]["not_proposable"]
        state, decision = _state(store_root, request_id, CHECK)
        assert state is DecisionState.ACCEPTED
        assert decision.branch is None
        assert forge.requests_created == []

    def test_a_build_refusal_relays_its_sentence(self, render, store_root, monkeypatch):
        request_id = _accepted(store_root, CHECK, False, True)
        forge = FakeForge(deployment())
        client, _ = wired(render, store_root, forge)
        from osprey.interfaces.change_proposals import prepare as service_prepare

        monkeypatch.setattr(
            service_prepare, "_bounded_checks", lambda *_: ["profile.yml: osprey build failed"]
        )
        response = _prepare(client, (request_id, CHECK))
        assert response.status_code == 409
        assert response.json()["detail"] == routes._PREPARE_REFUSED["build_refused"]
        assert _state(store_root, request_id, CHECK)[0] is DecisionState.ACCEPTED
        assert forge.requests_created == []

    @pytest.mark.parametrize(
        ("detail", "sentence"),
        [
            ({"code": "machine_limits"}, routes._PREPARE_REFUSED["machine_limits"]),
            ({"code": "build_refused"}, routes._PREPARE_REFUSED["build_refused"]),
            ({"code": "timed_out"}, routes._PREPARE_REFUSED["timed_out"]),
            # A line that cannot be written carries no verdict.
            (
                {"code": "refused", "lines": [{"request_id": "r", "line": CHECK}]},
                routes._PREPARE_REFUSED["refused"],
            ),
            (
                {"code": "refused", "lines": [{"refusal": verdict_of(None)}, "junk"]},
                routes._PREPARE_REFUSED["refused"],
            ),
            ({"code": "state"}, routes._NOT_PREPARED),
            ({"code": 7}, routes._NOT_PREPARED),
            ({}, routes._NOT_PREPARED),
        ],
    )
    def test_each_refusal_kind_has_a_page_sentence(self, detail, sentence):
        assert routes._refusal_sentence(detail) == sentence

    def test_an_unreachable_service_records_nothing(self, render, store_root):
        request_id = _accepted(store_root, CHECK, False, True)
        response = _prepare(terminal(render, transport=_unreachable()), (request_id, CHECK))
        assert response.status_code == 502
        state, decision = _state(store_root, request_id, CHECK)
        assert state is DecisionState.ACCEPTED
        assert decision.branch is None


class TestStalePreparations:
    def test_a_terminal_that_stopped_waiting_is_adopted_once_stale(
        self, render, store_root, monkeypatch
    ):
        """The answer is lost after the pull request opened; the next prepare adopts it."""
        lost = _accepted(store_root, CHECK, False, True)
        forge = FakeForge(deployment())
        inner = httpx.ASGITransport(app=service_app(store_root, forge))
        dying = terminal(render, transport=_AnswerLost(inner))
        response = _prepare(dying, (lost, CHECK))
        assert response.status_code == 504
        assert response.json()["detail"] == routes._STILL_PREPARING
        assert _state(store_root, lost, CHECK)[0] is DecisionState.PREPARING
        (opened,) = forge.requests_created

        later = _accepted(store_root, PER_LOGIN, "skip", "always", sender=OTHER)
        client, _ = wired(render, store_root, forge)
        # Not yet stale: the lost call might still be working.
        assert _prepare(client, (later, PER_LOGIN)).status_code == 200
        assert _state(store_root, lost, CHECK)[0] is DecisionState.PREPARING

        another = _accepted(store_root, TIME_LIMIT, 60.0, 90.0, sender=OTHER)
        future = routes._now() + routes.STALE_AFTER + timedelta(seconds=1)
        monkeypatch.setattr(routes, "_now", lambda: future)
        assert _prepare(client, (another, TIME_LIMIT)).status_code == 200
        state, decision = _state(store_root, lost, CHECK)
        assert state is DecisionState.IN_PULL_REQUEST
        assert decision.url == forge.open_rows[0].web_url
        assert [made["branch"] for made in forge.requests_created].count(opened["branch"]) == 1

    def test_an_in_flight_preparation_is_left_alone(self, render, store_root):
        busy = _accepted(store_root, CHECK, False, True)
        _preparing(store_root, busy, CHECK, "settings-changes/busy", _ago(5))
        fresh = _accepted(store_root, PER_LOGIN, "skip", "always", sender=OTHER)
        forge = FakeForge(deployment())
        client, calls = wired(render, store_root, forge)
        assert _prepare(client, (fresh, PER_LOGIN)).status_code == 200
        state, decision = _state(store_root, busy, CHECK)
        assert state is DecisionState.PREPARING
        assert decision.branch == "settings-changes/busy"
        assert calls.paths().count("/proposals") == 1
        assert [made["branch"] for made in forge.requests_created] == [
            routes.branch_of([(fresh, PER_LOGIN)])
        ]

    def test_a_stale_group_and_a_new_selection_never_share_a_line(self, render, store_root):
        """The stale group adopts its open request; selecting its line again is refused."""
        stale = _accepted(store_root, CHECK, False, True)
        _preparing(store_root, stale, CHECK, "settings-changes/stale", _ago(3600))
        fresh = _accepted(store_root, PER_LOGIN, "skip", "always", sender=OTHER)
        forge = FakeForge(deployment())
        forge.open_rows.append(
            OpenRequest(
                title="t",
                web_url="https://forge.example/mr/7",
                branch="settings-changes/stale",
                created_at=None,
            )
        )
        client, _ = wired(render, store_root, forge)
        response = _prepare(client, (stale, CHECK), (fresh, PER_LOGIN))
        assert response.status_code == 409
        assert response.json()["detail"] == routes._NOT_ACCEPTED
        state, decision = _state(store_root, stale, CHECK)
        assert state is DecisionState.IN_PULL_REQUEST
        assert decision.url == "https://forge.example/mr/7"
        assert _state(store_root, fresh, PER_LOGIN)[0] is DecisionState.ACCEPTED
        assert forge.requests_created == []

    def test_each_stale_group_and_the_selection_open_one_request_each(self, render, store_root):
        """A stale group with nothing open is prepared as its own branch, apart from the rest."""
        stale = _accepted(store_root, CHECK, False, True)
        _preparing(store_root, stale, CHECK, "settings-changes/stale", _ago(3600))
        fresh = _accepted(store_root, PER_LOGIN, "skip", "always", sender=OTHER)
        forge = FakeForge(deployment())
        client, _ = wired(render, store_root, forge)
        response = _prepare(client, (fresh, PER_LOGIN))
        assert response.status_code == 200, response.text
        stale_state, stale_decision = _state(store_root, stale, CHECK)
        fresh_state, fresh_decision = _state(store_root, fresh, PER_LOGIN)
        assert stale_state is fresh_state is DecisionState.IN_PULL_REQUEST
        assert stale_decision.url != fresh_decision.url
        assert sorted(made["branch"] for made in forge.requests_created) == sorted(
            ["settings-changes/stale", routes.branch_of([(fresh, PER_LOGIN)])]
        )
        files = [sorted(commit["files"]) for commit in forge.commits_created]
        assert files == [["profile.yml"], ["users/bob.yml"]]


# ---------------------------------------------------------------------------
# Which containers are handed a forge's variables

#: A forge variable of either service; ``OSPREY_CHANGE_PROPOSALS_IMAGE`` is not one.
_FORGE_VARIABLE = re.compile(r"(?<![A-Z0-9_])(?:CHANGE_PROPOSALS|PANEL_BUILDER)_[A-Z_]+")

#: The containers whose own job is the forge.
_FORGE_HOLDERS = {"change-proposals": "CHANGE_PROPOSALS_", "panel-builder": "PANEL_BUILDER_"}

_PANEL_BUILDER_ENTRY = """\
  panel-builder:
    services:
      panel-builder:
        env: [PANEL_BUILDER_FORGE, PANEL_BUILDER_FORGE_URL,
              PANEL_BUILDER_PROJECT, PANEL_BUILDER_TOKEN]
"""


@pytest.fixture(scope="module")
def forge_deployment(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The demo with the settings service on and the panel builder given its forge."""
    from tests._builds import init_project, run_build

    repo = init_project(tmp_path_factory.mktemp("forge-holders"), "demo", "demo")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    assert "  panel-builder: {}\n" in text
    text = text.replace("  panel-builder: {}\n", _PANEL_BUILDER_ENTRY)
    profile.write_text(text + "\nchange_proposals: {}\n", encoding="utf-8")
    result = run_build(repo)
    assert result.exit_code == 0, result.output
    yield repo
    shutil.rmtree(repo, ignore_errors=True)


def _containers(repo: Path) -> dict[str, dict[str, Any]]:
    """Every container the build renders, the web terminals' included, by name."""
    from osprey.deployment.web_terminals.artifacts import resolve_render_inputs
    from osprey.deployment.web_terminals.render import render_web_terminals

    found: dict[str, dict[str, Any]] = {}
    for path in sorted((repo / "build" / "services").glob("*/docker-compose.yml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        found.update(document.get("services") or {})
    host = yaml.safe_load((repo / "build" / "config.yml").read_text(encoding="utf-8"))
    deployed = copy.deepcopy(host)
    terminals = deployed["modules"]["web_terminals"]
    terminals["external_origin"] = "https://terminals.invalid"
    terminals["history_origin"] = "https://history.invalid"
    artifacts = render_web_terminals(deployed, **resolve_render_inputs(deployed, repo))
    web = yaml.safe_load(artifacts["docker-compose.web.yml"])
    found.update({f"web-terminals/{name}": svc for name, svc in web["services"].items()})
    return found


def _named(container: dict[str, Any]) -> set[str]:
    """The forge variables a container's environment, env files or mounts name."""
    carried = {key: container.get(key) for key in ("environment", "env_file", "volumes")}
    return set(_FORGE_VARIABLE.findall(str(carried)))


def _agent_containers(containers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The web terminals and the dispatch workers: the containers an agent runs in."""
    return {
        name: container
        for name, container in containers.items()
        if name.startswith("web-terminals/web-") or name.startswith("dispatch-worker")
    }


class TestForgeVariables:
    def test_only_the_forge_holders_are_named_its_variables(self, forge_deployment):
        containers = _containers(forge_deployment)
        named = {name: _named(c) for name, c in containers.items() if _named(c)}
        assert set(named) == set(_FORGE_HOLDERS)
        for name, prefix in _FORGE_HOLDERS.items():
            assert all(variable.startswith(prefix) for variable in named[name]), named[name]

    def test_no_terminal_or_agent_container_carries_a_forge_variable(self, forge_deployment):
        agents = _agent_containers(_containers(forge_deployment))
        assert any(name.startswith("web-terminals/web-") for name in agents)
        assert any(name.startswith("dispatch-worker") for name in agents)
        assert {name: _named(c) for name, c in agents.items() if _named(c)} == {}

    def test_no_web_terminal_is_handed_the_deployment_env_file(self, forge_deployment):
        """The deployment's own ``.env`` holds both forges' tokens."""
        terminals = {
            name: c
            for name, c in _agent_containers(_containers(forge_deployment)).items()
            if name.startswith("web-terminals/")
        }
        handed = {name: _env_files(c) & {".env", "./.env"} for name, c in terminals.items()}
        assert {name: files for name, files in handed.items() if files} == {}

    def test_no_dispatch_worker_is_handed_the_deployment_env_file(self, forge_deployment):
        """Each worker reads its generated allow-list, its login and its bus keys; no chain file."""
        from osprey_connectors.dotenv import ENV_CHAIN_FILENAMES

        workers = {
            name: c
            for name, c in _agent_containers(_containers(forge_deployment)).items()
            if name.startswith("dispatch-worker")
        }
        assert workers
        for name, container in workers.items():
            index = name.rsplit("-", 1)[1]
            expected = {".env.dispatch-worker", f".env.agent-record.login.dispatch-worker-{index}"}
            if "DISPATCH_BUS_CONNECT" in (container.get("environment") or {}):
                expected.add(f".env.dispatch-bus.dispatch-worker-{index}")
            files = _env_files(container)
            assert files == expected, name
            assert not {Path(f).name for f in files} & set(ENV_CHAIN_FILENAMES), name
        generated = (forge_deployment / ".env.dispatch-worker").read_text(encoding="utf-8")
        assert not _FORGE_VARIABLE.findall(generated)


def _env_files(container: dict[str, Any]) -> set[str]:
    files = container.get("env_file") or []
    if isinstance(files, str):
        files = [files]
    return {item if isinstance(item, str) else str(item.get("path")) for item in files}
