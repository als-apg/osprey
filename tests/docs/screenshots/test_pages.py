"""The app factories behind the multi-user page recipes (``docs.screenshots.pages``).

Hermetic: the demo build is replaced by a canned :class:`~docs.screenshots.pages.WebTier`,
so no ``osprey`` subprocess runs.
"""

from __future__ import annotations

import pytest
from docs.screenshots import pages
from docs.screenshots.recipes import ACTIVITY_SESSION, HISTORY_SESSION, REGISTRY
from fastapi.testclient import TestClient

from osprey.interfaces._serving import authorize_browser_context

_AUTH_ENV = {
    "OSPREY_AUTH_METHOD": "password",
    "OSPREY_AUTH_SESSION_LIFETIME": "43200",
    "OSPREY_AUTH_TLS_ENABLED": "false",
    "OSPREY_AUTH_EXTERNAL_ORIGIN": "http://127.0.0.1:10000",
    "OSPREY_AUTH_USERS": "alice,bob",
    "OSPREY_WEB_THEME": "main",
    "OSPREY_WEB_APP_NAME": "Example Research Facility",
}


@pytest.fixture
def web_tier(monkeypatch) -> pages.WebTier:
    tier = pages.WebTier(landing_html="<html><body>landing</body></html>", auth_env=_AUTH_ENV)
    monkeypatch.setattr(pages, "demo_web_tier", lambda: tier)
    return tier


class _Cookies:
    """The slice of a browser context ``authorize_browser_context`` uses."""

    def __init__(self, client: TestClient) -> None:
        self.client = client

    def add_cookies(self, cookies) -> None:
        for cookie in cookies:
            self.client.cookies.set(cookie["name"], cookie["value"])


def _signed_in(app) -> TestClient:
    """A client holding the operator session a capture's browser holds."""
    client = TestClient(app)
    authorize_browser_context(_Cookies(client))
    return client


def _recipe(name: str):
    return next(shot for shot in REGISTRY if shot.name == name)


def test_landing_app_serves_the_rendered_page(web_tier) -> None:
    response = TestClient(pages.landing_app()).get(_recipe("multi_user_landing").path)

    assert response.status_code == 200
    assert response.text == web_tier.landing_html


def test_sign_in_app_serves_the_password_form(web_tier) -> None:  # noqa: ARG001
    response = TestClient(pages.sign_in_app()).get(_recipe("sign_in").path)

    assert response.status_code == 200
    assert 'id="password"' in response.text
    assert "alice" in response.text


def test_history_app_serves_the_seeded_session() -> None:
    client = _signed_in(pages.history_app())

    session = client.get(_recipe("agent_record").path)
    listing = client.get("/history/")

    assert session.status_code == 200
    assert "SR:DIAG:BPM:05:POSITION:X" in session.text
    assert "Nothing was written." in session.text
    assert listing.status_code == 200
    assert HISTORY_SESSION in listing.text


def test_history_app_ignores_viewer_headers_from_the_browser() -> None:
    client = _signed_in(pages.history_app())

    response = client.get(
        f"/history/session/{HISTORY_SESSION}", headers={"X-Osprey-History-Person": "mallory"}
    )

    assert response.status_code == 200
    assert "mallory" not in response.text


def test_activity_fixture_reads_as_the_recorded_session() -> None:
    """What the Safety view counts comes from the fixture through the product's reading."""
    from osprey.interfaces.web_terminal.routes.session import _calls_by_id
    from osprey.mcp_server.session_activity import session_activity

    fixture = pages.activity_fixture()
    assert fixture["session"]["id"] == ACTIVITY_SESSION
    assert all(node["kind"] != "debug" for node in fixture["timeline"])

    reading = session_activity(fixture["timeline"])
    assert reading["kinds"]["tool_call"] == 34
    assert reading["kinds"]["subagent"] == 1
    assert (reading["target"], reading["posture"]) == ("va", "writes")
    calls = _calls_by_id(reading["nodes"])
    assert len(calls) == 34
    assert sum(call["approval"] is not None for call in calls.values()) == 1
    assert sum(call["error"] for call in calls.values()) == 1
    assert {row["call_id"] for row in fixture["artifacts"]} <= set(calls)


def test_activity_record_answers_only_the_recorded_session() -> None:
    record = pages._ActivityRecord()
    assert record.timeline(ACTIVITY_SESSION).data == pages.activity_fixture()["timeline"]
    assert record.timeline(HISTORY_SESSION).data == []
    (row,) = record.list_sessions().data
    assert row["session_id"] == ACTIVITY_SESSION
    assert row["persons"] == ["alice"]


def test_activity_recipe_opens_the_recorded_session() -> None:
    shot = next(s for s in REGISTRY if s.name == "activity_safety")
    assert shot.hub == "docs.screenshots.pages:activity_hub"
    assert [sv.anchor for sv in shot.subviews] == [f"#{ACTIVITY_SESSION}/safety"]


# ---------------------------------------------------------------------------
# Settings, in its frame
# ---------------------------------------------------------------------------


def test_settings_recipe_drives_every_view_on_the_admins_mount() -> None:
    from docs.screenshots.recipes import SETTINGS_ADMIN, SETTINGS_VIEWS

    from osprey.interfaces.common_middleware import url_mount_prefix

    shot = _recipe("settings_frame")

    assert shot.hub == "docs.screenshots.pages:settings_hub"
    assert shot.path == f"{url_mount_prefix(SETTINGS_ADMIN)}/"
    assert [sv.out for sv in shot.subviews] == list(SETTINGS_VIEWS)
    assert [sv.driver for sv in shot.subviews] == [
        f"docs.screenshots.pages:{view}" for view in SETTINGS_VIEWS
    ]
    assert all(callable(getattr(pages, view)) for view in SETTINGS_VIEWS)
    assert (shot.capture_mode, shot.element_selector) == ("element", "#settings-drawer")
    assert set(SETTINGS_VIEWS) == {
        "settings_overview",
        "settings_tree",
        "settings_text_formatted",
        "settings_text_markdown",
        "settings_editor",
        "settings_tray",
        "settings_incoming",
    }


def test_the_proposed_change_rewords_a_guideline_the_helper_ships() -> None:
    """The tray's marked line rewords a sentence the shipped part still holds."""
    from pathlib import Path

    import osprey

    shipped = (
        Path(osprey.__file__).parent
        / "templates/claude_code/claude/agents/_pieces/channel-finder/guidelines.md"
    ).read_text(encoding="utf-8")
    old, new = pages._PROPOSED

    changed = pages._reworded(old, new)(shipped)

    assert changed.count(new) == 1
    assert old not in changed
    assert changed.replace(new, old) == shipped


def test_a_reworded_change_refuses_a_text_without_its_sentence() -> None:
    with pytest.raises(RuntimeError, match="no longer holds"):
        pages._reworded("a sentence the text lacks", "another")("# A text\n")


def test_an_added_sentence_ends_the_text_after_a_blank_line() -> None:
    assert pages._added("Read it back.")("# Rules\n\nWrite once.\n\n") == (
        "# Rules\n\nWrite once.\n\nRead it back.\n"
    )


class _Answer:
    def __init__(self, body=None) -> None:
        self.body = body

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self.body


class _Client:
    """The two settings-changes routes a proposal goes through, recorded."""

    def __init__(self, rows) -> None:
        self.rows = rows
        self.posted: list[tuple[str, dict, dict]] = []

    def get(self, path: str) -> _Answer:
        assert path == "/api/settings-changes/draftable"
        return _Answer({"rows": self.rows})

    def post(self, path: str, *, json: dict, headers: dict) -> _Answer:
        self.posted.append((path, json, headers))
        return _Answer()


def test_a_proposal_drafts_the_changed_source_from_the_terminals_own_origin() -> None:
    client = _Client(
        [
            {"handle": "text:other", "current": "other\n"},
            {"handle": "text:safety", "current": "# Safety\n"},
        ]
    )

    pages._propose(client, "http://127.0.0.1:9", "safety", pages._added("Read it back."))

    assert client.posted == [
        (
            "/api/settings-changes/draft-line",
            {"handle": "text:safety", "new": "# Safety\n\nRead it back.\n"},
            {"Origin": "http://127.0.0.1:9"},
        )
    ]


@pytest.mark.parametrize(
    ("path", "seen"),
    [
        ("/u/carol/api/settings", "/api/settings"),
        ("/u/carol", "/"),
        ("/api/settings", "/api/settings"),
        ("/u/carolyn/api/settings", "/u/carolyn/api/settings"),
    ],
)
def test_the_mount_is_stripped_as_the_front_door_forwards_it(path, seen) -> None:
    import asyncio

    reached: list[tuple[str, bytes]] = []

    async def app(scope, _receive, _send) -> None:
        reached.append((scope["path"], scope["raw_path"]))

    mounted = pages._under_mount(app, "/u/carol")
    asyncio.run(mounted({"type": "http", "path": path, "raw_path": path.encode()}, None, None))

    assert reached == [(seen, seen.encode())]


def test_the_mount_leaves_the_lifespan_alone() -> None:
    import asyncio

    reached: list[dict] = []

    async def app(scope, _receive, _send) -> None:
        reached.append(scope)

    asyncio.run(pages._under_mount(app, "/u/carol")({"type": "lifespan"}, None, None))

    assert reached == [{"type": "lifespan"}]


def test_each_login_gets_its_own_directories_over_one_store(tmp_path) -> None:
    from pathlib import Path

    from osprey.interfaces.common_middleware import TERMINAL_USER_ENV
    from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV

    admin = pages._login_env("carol", tmp_path / "renders" / "carol", tmp_path)
    requester = pages._login_env("alice", tmp_path / "renders" / "alice", tmp_path)

    assert (admin[TERMINAL_USER_ENV], requester[TERMINAL_USER_ENV]) == ("carol", "alice")
    assert admin[STORE_ROOT_ENV] == requester[STORE_ROOT_ENV] == str(tmp_path / "store")
    assert admin[ADMINS_ENV] == requester[ADMINS_ENV] == "carol"
    assert admin["CONFIG_FILE"] == str(tmp_path / "renders" / "carol" / "config.yml")
    assert admin["OSPREY_WEB_TOUR"] == "never"
    own = [k for k, v in admin.items() if v.startswith(str(tmp_path / "logins"))]
    assert own and all(admin[k] != requester[k] and Path(admin[k]).is_dir() for k in own)
