"""The settings page routes, through the TestClient over real fixture renders.

Each route answers exactly what the payload functions build from the same
render, so these tests pin the HTTP surface — paths, the admin flag, the notes
count, the 404 for an unknown section, the not-listed paging and the refusal of
a secret value — and leave the values themselves to ``settings_page/test_payload.py``.
"""

# ruff: noqa: F811
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.live_switches import CODE_REVIEW_SWITCH, RECORD_NAME, WATCHDOG_SWITCH
from osprey.interfaces.live_switches.store import Move, apply_move
from osprey.interfaces.web_terminal.routes import settings_page as routes
from osprey.interfaces.web_terminal.safety_switches import SafetySwitches, ServiceStore
from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.payload import (
    NOT_LISTED_PAGE,
    SecretValueRefused,
)
from osprey.interfaces.web_terminal.settings_page.render_reader import read_render

# The session fixture lives in the settings_page subpackage's conftest; importing
# it by its own name makes it visible here (a test naming it then shadows the
# import, which is how pytest fixtures are used).
from tests.interfaces.web_terminal.settings_page.conftest import (  # noqa: F401
    FixtureRenders,
    fixture_renders,
)

_DETAILS = ("channel-limits", "permissions", "checks", "assistant")

#: The first screen's rows for a login without a tray, in page order.
_FIRST_SCREEN_ROWS = ["assistant", "channel-limits", "permissions", "checks", "notes"]


class _Notes:
    """A notes store holding *count* notes."""

    count = 0

    def __init__(self, project_dir: str) -> None:
        self.project_dir = project_dir

    def list_notes(self) -> dict:
        items = [
            {
                "handle": f"{i:08x}:0",
                "kind": "entry",
                "text": f"note {i}",
                "group": None,
                "read_when_relevant": False,
                "past_load_limit": False,
                "writer": "carol",
                "approved_by": None,
                "at": 1765459320 + i,
            }
            for i in range(self.count)
        ]
        return {"items": items, "past_load_limit": False, "line_limit": 200}


@pytest.fixture
def notes(monkeypatch) -> type[_Notes]:
    """The notes store the routes read, with no notes until a test adds some."""

    class Notes(_Notes):
        pass

    monkeypatch.setattr(routes, "ClaudeMemoryService", Notes)
    return Notes


def _client(render: Path, *, admin: bool = False) -> TestClient:
    app = FastAPI()
    app.include_router(routes.router)
    app.state.project_cwd = str(render)
    app.state.config_panel_enabled = admin
    return TestClient(app)


# ── over the fixture renders ────────────────────────────────────────────────


@pytest.mark.slow
class TestOverFixtureRenders:
    @pytest.mark.parametrize("name", ["regular", "admin", "person_login", "no_limits"])
    def test_overview_is_the_payload_with_search_index(
        self, fixture_renders: FixtureRenders, notes, name
    ):
        notes.count = 3
        render = getattr(fixture_renders, name)
        body = _client(render).get("/api/settings").json()
        facts = read_render(render)
        assert body == {
            "admin": False,
            "rows": payload.overview(facts, notes_count=3)["rows"],
            "banner": None,
            "changes": payload.changes(environ=os.environ),
            "search": payload.search_index(facts),
        }
        assert [row["id"] for row in body["rows"]] == _FIRST_SCREEN_ROWS
        assert next(r for r in body["rows"] if r["id"] == "notes")["count"] == 3

    @pytest.mark.parametrize("admin", [True, False])
    @pytest.mark.usefixtures("notes")
    def test_admin_flag_comes_from_the_config_panel_state(
        self, fixture_renders: FixtureRenders, admin
    ):
        body = _client(fixture_renders.admin, admin=admin).get("/api/settings").json()
        assert body["admin"] is admin

    @pytest.mark.parametrize("section", _DETAILS)
    @pytest.mark.parametrize("name", ["regular", "admin", "person_login", "three_limits"])
    @pytest.mark.usefixtures("notes")
    def test_each_detail_is_its_payload(self, fixture_renders: FixtureRenders, name, section):
        render = getattr(fixture_renders, name)
        response = _client(render).get(f"/api/settings/{section}")
        assert response.status_code == 200
        builder = getattr(payload, section.replace("-", "_"))
        assert response.json() == builder(read_render(render))

    @pytest.mark.parametrize("count", [0, 2])
    def test_notes_detail_is_the_notes_payload_over_the_store(
        self, fixture_renders: FixtureRenders, notes, count
    ):
        notes.count = count
        body = _client(fixture_renders.regular).get("/api/settings/notes").json()
        assert body == payload.notes(notes("").list_notes())
        assert body["count"] == count
        assert [item["text"] for item in body["items"]] == [f"note {i}" for i in range(count)]

    @pytest.mark.usefixtures("notes")
    def test_unknown_section_answers_404(self, fixture_renders: FixtureRenders):
        response = _client(fixture_renders.regular).get("/api/settings/behavior")
        assert response.status_code == 404

    def test_not_listed_pages_through_the_matches(self, fixture_renders: FixtureRenders):
        render = fixture_renders.regular
        client = _client(render)
        facts = read_render(render)
        first = client.get("/api/settings/channel-limits/not-listed").json()
        assert first == payload.not_listed(facts)
        assert first["available"] is True
        assert first["total"] > NOT_LISTED_PAGE, "the walk needs more than one page"
        assert len(first["rows"]) == NOT_LISTED_PAGE

        seen = [row["name"] for row in first["rows"]]
        page = first
        while page["next_offset"] is not None:
            assert page["next_offset"] == page["offset"] + NOT_LISTED_PAGE
            page = client.get(
                "/api/settings/channel-limits/not-listed",
                params={"offset": page["next_offset"]},
            ).json()
            assert len(page["rows"]) <= NOT_LISTED_PAGE
            seen += [row["name"] for row in page["rows"]]
        assert len(seen) == first["total"] == len(set(seen))

    def test_not_listed_query_narrows_the_matches(self, fixture_renders: FixtureRenders):
        render = fixture_renders.regular
        facts = read_render(render)
        some = payload.not_listed(facts)["rows"]
        if not some:
            pytest.skip("the regular render lists every database channel")
        needle = some[0]["name"][-6:].lower()
        body = (
            _client(render)
            .get("/api/settings/channel-limits/not-listed", params={"q": needle})
            .json()
        )
        assert body == payload.not_listed(facts, query=needle)
        assert body["rows"] and all(needle in r["name"].lower() for r in body["rows"])

    def test_not_listed_refuses_a_negative_offset(self, fixture_renders: FixtureRenders):
        response = _client(fixture_renders.regular).get(
            "/api/settings/channel-limits/not-listed", params={"offset": -1}
        )
        assert response.status_code == 422

    def test_not_listed_without_a_channel_database(self, fixture_renders: FixtureRenders):
        body = (
            _client(fixture_renders.no_channels)
            .get("/api/settings/channel-limits/not-listed")
            .json()
        )
        assert body["available"] is False
        assert body["rows"] == []


# ── without a fixture render ────────────────────────────────────────────────


@pytest.fixture
def bare_project(tmp_path) -> Path:
    """A project with only a parseable ``config.yml`` and no build output."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "config.yml").write_text(yaml.safe_dump({"project_name": "bare"}))
    return project


@pytest.mark.usefixtures("notes")
def test_overview_reads_a_project_without_a_render(bare_project):
    response = _client(bare_project).get("/api/settings")
    assert response.status_code == 200
    assert [row["id"] for row in response.json()["rows"]] == _FIRST_SCREEN_ROWS


@pytest.mark.usefixtures("notes")
@pytest.mark.parametrize(
    ("panels", "configured"),
    [
        ([{"id": "change-proposals", "url": "http://cp:1", "configDefined": True}], True),
        # A runtime registration squatting the id is not the deployment's entry.
        ([{"id": "change-proposals", "url": "http://cp:1"}], False),
        ([], False),
    ],
    ids=["declared", "runtime-squat", "absent"],
)
def test_the_admin_is_told_pull_requests_are_set_up_by_the_declared_entry(
    bare_project, panels, configured
):
    client = _client(bare_project, admin=True)
    client.app.state.custom_panels = panels
    changes = client.get("/api/settings").json()["changes"]
    assert changes["forge_configured"] is configured
    assert (changes["no_forge"] is None) is configured


@pytest.mark.usefixtures("notes")
def test_a_secret_refusal_answers_500_without_the_value(bare_project, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise SecretValueRefused("the secret value")

    monkeypatch.setattr(payload, "permissions", refuse)
    monkeypatch.setitem(routes._DETAILS, "permissions", refuse)
    client = TestClient(_client(bare_project).app, raise_server_exceptions=False)
    for url in ("/api/settings", "/api/settings/permissions"):
        response = client.get(url)
        assert response.status_code == 500
        assert "the secret value" not in response.text


# ── the admin's own live switches on the first screen ──────────────────────

_CAROL = "carol"
_NOW = 1_800_000_000.0


def _carol_switches(tmp_path: Path, *moves: Move) -> SafetySwitches:
    """carol's live switches over the service's record, after *moves*."""
    directory = tmp_path / "live_switches" / _CAROL
    directory.mkdir(parents=True)
    for move in moves:
        apply_move(directory, move, by=_CAROL, now=_NOW)
    switches = SafetySwitches(ServiceStore(directory), clock=lambda: _NOW)
    switches.register(WATCHDOG_SWITCH, "Safety watchdog")
    switches.register(CODE_REVIEW_SWITCH, "Code review")
    return switches


def _first_screen(project: Path, switches: SafetySwitches, *, admin: bool) -> dict:
    client = _client(project, admin=admin)
    client.app.state.terminal_user = _CAROL if admin else "alice"
    client.app.state.safety_switches = switches
    return client.get("/api/settings").json()


def _ids(body: dict) -> list[str]:
    return [row["id"] for row in body["rows"]]


@pytest.mark.usefixtures("notes")
def test_the_admin_first_screen_serves_the_banner_with_end_time_and_reason(bare_project, tmp_path):
    switches = _carol_switches(
        tmp_path, Move(CODE_REVIEW_SWITCH, "off", reason="long analysis scripts", hours=2)
    )
    body = _first_screen(bare_project, switches, admin=True)
    assert _ids(body)[_ids(body).index("checks") + 1] == "live-switches"
    (entry,) = body["banner"]["off"]
    assert entry["by"] == _CAROL
    assert entry["until"] == _NOW + 2 * 3600
    assert entry["until_word"]
    assert entry["reason"] == "long analysis scripts"
    assert body["banner"]["unreadable"] is None


@pytest.mark.usefixtures("notes")
def test_an_open_ended_off_without_a_reason_has_no_until_and_no_reason(bare_project, tmp_path):
    switches = _carol_switches(tmp_path, Move(WATCHDOG_SWITCH, "off"))
    body = _first_screen(bare_project, switches, admin=True)
    (entry,) = body["banner"]["off"]
    assert entry["by"] == _CAROL
    assert "until" not in entry
    assert "until_word" not in entry
    assert "reason" not in entry
    row = next(r for r in body["rows"] if r["id"] == "live-switches")
    by_name = {s["name"]: s for s in row["switches"]}
    assert by_name[WATCHDOG_SWITCH]["on"] is False
    assert by_name[WATCHDOG_SWITCH]["until"] is None


@pytest.mark.usefixtures("notes")
def test_an_unreadable_store_reads_every_switch_on_and_the_banner_says_so(bare_project, tmp_path):
    switches = _carol_switches(tmp_path, Move(CODE_REVIEW_SWITCH, "off", reason="beam study"))
    (tmp_path / "live_switches" / _CAROL / RECORD_NAME).write_text("{not json", encoding="utf-8")
    switches.refresh()
    body = _first_screen(bare_project, switches, admin=True)
    assert body["banner"]["off"] == []
    assert body["banner"]["unreadable"]
    row = next(r for r in body["rows"] if r["id"] == "live-switches")
    assert all(s["on"] and s["unreadable"] for s in row["switches"])


@pytest.mark.usefixtures("notes")
def test_another_login_never_sees_the_admins_own_switch(bare_project, tmp_path):
    switches = _carol_switches(tmp_path, Move(CODE_REVIEW_SWITCH, "off", reason="beam study"))
    body = _first_screen(bare_project, switches, admin=False)
    assert body["banner"] is None
    assert "live-switches" not in _ids(body)


@pytest.mark.usefixtures("notes")
def test_nothing_off_and_a_readable_store_serve_no_banner(bare_project, tmp_path):
    body = _first_screen(bare_project, _carol_switches(tmp_path), admin=True)
    assert body["banner"] is None
    assert "live-switches" in _ids(body)
