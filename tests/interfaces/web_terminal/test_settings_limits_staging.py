"""Staging a limits entry for a channel the limits table does not list.

The settings-changes routes are mounted on a bare app over the fixture renders,
with a tray store under ``tmp_path``. Two names are staged through
``/draft-line``: one the channel database has but the table does not list, and
one neither has, which is staged flagged unknown, with or without a channel
database. A name that makes several channels stays not requestable.
"""

# ruff: noqa: F811
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from osprey.interfaces.web_terminal.routes import settings_changes as routes
from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.payload import NOT_LISTED_PAGE, change_words
from osprey.interfaces.web_terminal.settings_page.render_reader import RenderFacts, read_render
from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV
from osprey.settings_registry import registry
from tests.interfaces.web_terminal.conftest import PanelAdmission, bare_route_app
from tests.interfaces.web_terminal.settings_page.conftest import (  # noqa: F401
    FixtureRenders,
    fixture_renders,
)

pytestmark = pytest.mark.slow

LOGIN = "carol"
P = routes.PREFIX
PANEL = {"x-panel": "1"}

#: A channel name no fixture render's table or channel database has.
UNKNOWN = "XX:NOWHERE:01:SP"

#: A new limits entry, as the Add a channel form proposes it.
ENTRY = {"min_value": -1.0, "max_value": 1.0, "max_step": 0.25, "writable": True}


def _copy() -> dict[str, Any]:
    return next(s for s in registry().sections if s.id == "channel-limits").copy


@pytest.fixture
def store_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setenv(STORE_ROOT_ENV, str(root))
    monkeypatch.setenv(ADMINS_ENV, LOGIN)
    return root


def _client(render: Path) -> TestClient:
    app = bare_route_app(routes.router, project_cwd=str(render), terminal_user=LOGIN)
    app.add_middleware(PanelAdmission)
    return TestClient(app)


def _post(client: TestClient, handle: str, new: Any):
    return client.post(f"{P}/draft-line", json={"handle": handle, "new": new}, headers=PANEL)


def _stage(client: TestClient, handle: str, new: Any) -> dict:
    response = _post(client, handle, new)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["removed"] is False
    return body["line"]


def _tray(client: TestClient) -> dict[str, dict]:
    response = client.get(f"{P}/draft", headers=PANEL)
    assert response.status_code == 200, response.text
    return {line["handle"]: line for line in response.json()["lines"]}


def _unlisted(facts: RenderFacts) -> list[str]:
    """The database channels the table does not list, in database order."""
    listed = {entry.address for entry in facts.limits.entries}
    return [c.address for c in facts.channels.channels if c.address not in listed]


@pytest.mark.usefixtures("store_root")
class TestStagingAChannelTheTableDoesNotList:
    def test_a_database_channel_is_staged_as_a_new_entry(self, fixture_renders: FixtureRenders):
        render = fixture_renders.three_limits
        facts = read_render(render)
        unlisted = _unlisted(facts)
        assert len(unlisted) > NOT_LISTED_PAGE, "the last one is past any first page"
        name = unlisted[-1]
        handle = f"limits:{name}"
        row = payload.unlisted_channel(facts, name, login=LOGIN)
        assert row is not None and row["change"]["handle"] == handle
        assert row["change"]["may_propose"] is True

        client = _client(render)
        line = _stage(client, handle, ENTRY)
        assert line["handle"] == handle
        assert line["old"] is None
        assert line["new"] == ENTRY
        assert line["unknown"] is None
        assert _tray(client)[handle]["unknown"] is None

    @pytest.mark.parametrize("render_name", ["three_limits", "no_channels"])
    def test_an_unknown_name_is_staged_with_its_flag(
        self, fixture_renders: FixtureRenders, render_name: str
    ):
        render = getattr(fixture_renders, render_name)
        facts = read_render(render)
        flag = _copy()["unknown_channel"]
        served = payload.not_listed(facts, UNKNOWN, login=LOGIN)["unknown"]
        assert served["unknown"] == flag
        assert served["change"]["may_propose"] is True

        client = _client(render)
        handle = f"limits:{UNKNOWN}"
        line = _stage(client, handle, ENTRY)
        assert line["handle"] == handle
        assert line["old"] is None
        assert line["new"] == ENTRY
        assert line["unknown"] == flag
        assert _tray(client)[handle]["unknown"] == flag

    def test_a_listed_channel_carries_no_flag(self, fixture_renders: FixtureRenders):
        render = fixture_renders.three_limits
        name = read_render(render).limits.entries[0].address
        client = _client(render)
        line = _stage(client, f"limits:{name}", ENTRY)
        assert line["unknown"] is None

    @pytest.mark.parametrize(
        "name", ["BR:MAG:*", "SR:MAG:QF:0?:CURRENT:SP", "SR:A,SR:B", "SR:A SR:B", "SR:[AB]"]
    )
    def test_a_bulk_limits_edit_is_not_requestable(
        self, fixture_renders: FixtureRenders, name: str
    ):
        client = _client(fixture_renders.three_limits)
        response = _post(client, f"limits:{name}", ENTRY)
        assert response.status_code == 400, response.text
        assert response.json()["detail"] == change_words()["faults"]["not_proposable"]
        assert _tray(client) == {}
