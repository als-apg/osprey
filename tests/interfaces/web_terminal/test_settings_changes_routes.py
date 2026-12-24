"""The requester's settings-changes routes, over a real person render.

The routes are mounted on a bare app whose terminal login is the person
fixture's ``alice`` and whose tray is a store under ``tmp_path``. A shim
middleware stands in for the gate's panel-token admission, stamping the mark
the gate leaves on a request it admitted on the panel token, so the tests can
send the draft tool's writes beside the person's own.

Every refusal a test receives is run through the page's leak checks, and so
is every sentence a route can refuse with: no route answers with a config key, a file, a tool id or a Claude Code
name.
"""

# ruff: noqa: F811
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from osprey.interfaces import web_auth
from osprey.interfaces.change_proposals import prepare
from osprey.interfaces.web_terminal.routes import settings_changes as routes
from osprey.interfaces.web_terminal.settings_page.payload import change_words
from osprey.settings_changes.model import DraftedBy, Line
from osprey.settings_changes.model import Request as Request_
from osprey.settings_changes.store import (
    ADMINS_ENV,
    STORE_ROOT_ENV,
    RequestStore,
    Side,
)
from osprey.settings_registry import registry
from tests.interfaces.web_terminal.conftest import PanelAdmission, bare_route_app
from tests.interfaces.web_terminal.settings_page.conftest import (  # noqa: F401
    PERSON,
    FixtureRenders,
    fixture_renders,
)
from tests.interfaces.web_terminal.settings_page.test_no_ids_on_page import (
    _CLAUDE_CODE,
    _FILE_EXTENSION,
    _LEADING_SLASH,
    _TOKEN,
    _TOOL_ID,
)

pytestmark = pytest.mark.slow

ADMIN = "carol"
P = routes.PREFIX

#: A login-scoped approval choice alice may propose: ``skip`` today.
TOOL = "approval.tools.channel_read"
#: A deployment check alice may propose: off today, turning it on tightens.
CHECK = "code_review.enabled"
#: A watchdog turn-on line, the one marked change that needs no reason.
WATCHDOG_ON = "watchdogs.sweep.enabled"

_DOTTED_KEYS = frozenset(key for key in registry().keys if "." in key)
#: The served words of a text change's summary.
DIFF_WORDS = change_words()["diff"]


def _assert_no_leak(text: str) -> None:
    """A refusal names no tool id, file, Claude Code name or config key."""
    assert not _TOOL_ID.search(text), text
    assert not (_FILE_EXTENSION.search(text) or _LEADING_SLASH.search(text)), text
    assert not _CLAUDE_CODE.search(text), text
    assert not any(token.rstrip(".") in _DOTTED_KEYS for token in _TOKEN.findall(text)), text


PANEL = {"x-panel": "1"}


@pytest.fixture
def store_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setenv(STORE_ROOT_ENV, str(root))
    monkeypatch.setenv(ADMINS_ENV, ADMIN)
    return root


@pytest.fixture
def app(fixture_renders: FixtureRenders, store_root: Path):
    assert store_root.is_dir()
    built = bare_route_app(
        routes.router, project_cwd=str(fixture_renders.person), terminal_user=PERSON
    )
    built.add_middleware(PanelAdmission)
    return built


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)


def _refused(response, status: int, sentence: str) -> None:
    assert response.status_code == status, response.text
    detail = response.json()["detail"]
    _assert_no_leak(detail)
    assert detail == sentence


def _stage(client: TestClient, handle: str, new: Any, *, reason: str = "", **kw) -> dict:
    response = client.post(
        f"{P}/draft-line", json={"handle": handle, "new": new, "reason": reason}, **kw
    )
    assert response.status_code == 200, response.text
    return response.json()


def _tray(client: TestClient) -> dict[str, dict]:
    return {line["id"]: line for line in client.get(f"{P}/draft").json()["lines"]}


def _incoming(root: Path) -> dict[str, Line]:
    admin = RequestStore(root, ADMIN, admin=True)
    return {line.id: line for entry in admin.incoming() for line in entry.request.lines}


# ---------------------------------------------------------------------------
# Staging


class TestDraftLine:
    def test_a_staged_line_carries_server_marks_and_a_refresh_frame(self, client, app):
        found = _stage(client, TOOL, "always")
        line = found["line"]
        assert line["old"] == "skip" and line["new"] == "always"
        assert line["marks"] == ["tightens"]
        assert line["drafted_by"] == "person" and line["state"] == "draft"
        assert "needs_reason" not in line
        app.state.broadcaster.broadcast.assert_called_with({"type": routes.REFRESH_FRAME})

    def test_the_value_first_seen_removes_the_line(self, client):
        _stage(client, TOOL, "always")
        found = _stage(client, TOOL, "skip")
        assert found == {"line": None, "removed": True}
        assert _tray(client) == {}

    def test_a_row_the_login_cannot_propose_is_refused(self, client):
        response = client.post(f"{P}/draft-line", json={"handle": "web.port", "new": 1})
        _refused(response, 400, change_words()["faults"]["not_proposable"])

    def test_a_value_outside_the_domain_is_refused(self, client):
        response = client.post(f"{P}/draft-line", json={"handle": TOOL, "new": "sometimes"})
        _refused(response, 400, change_words()["faults"]["not_in_domain"])

    @pytest.mark.parametrize(
        ("handle", "new", "section"),
        [
            (TOOL, "always", "permissions"),
            (CHECK, True, "checks"),
            ("control_system.limits_checking.mode", "exclusive", "checks"),
            # A library skill the person render does not carry.
            ("person-skill:writing-bluesky-plans", True, "assistant"),
        ],
    )
    def test_a_staging_post_builds_only_its_own_section(
        self, client, monkeypatch, handle, new, section
    ):
        built: list[str] = []
        for name in ("permissions", "checks", "channel_limits", "assistant"):
            original = getattr(routes.payload, name)

            def counting(*args, _name=name, _original=original, **kwargs):
                built.append(_name)
                return _original(*args, **kwargs)

            monkeypatch.setattr(routes.payload, name, counting)
        staged = _stage(client, handle, new)["line"]
        assert built == [section]
        assert staged["new"] == new
        built.clear()
        assert _stage(client, handle, staged["old"]) == {"line": None, "removed": True}
        assert built == [section]

    def test_the_staged_line_keeps_its_value_words(self, client):
        staged = _stage(client, TOOL, "always")["line"]
        assert staged["old_word"] is not None and staged["new_word"] is not None
        assert staged["old_word"] != staged["new_word"]
        assert _tray(client)[TOOL]["new_word"] == staged["new_word"]

    def test_the_sender_is_the_terminal_login_never_the_body(self, client, store_root):
        client.post(f"{P}/draft-line", json={"handle": TOOL, "new": "always", "sender": "bob"})
        assert (store_root / "changes" / PERSON).is_dir()
        assert not (store_root / "changes" / "bob").exists()


class TestDraftedBy:
    def test_a_panel_token_write_is_the_assistants(self, client):
        line = _stage(client, TOOL, "always", headers=PANEL)["line"]
        assert line["drafted_by"] == "assistant"

    def test_an_operator_write_claiming_the_assistant_is_the_persons(self, client):
        response = client.post(
            f"{P}/draft-line",
            json={"handle": TOOL, "new": "always", "drafted_by": "assistant"},
        )
        assert response.json()["line"]["drafted_by"] == "person"

    def test_an_assistant_merge_into_a_persons_line_reads_assistant(self, client, store_root):
        _stage(client, CHECK, True, reason="review every edit")
        assert _tray(client)[CHECK]["drafted_by"] == "person"
        _stage(client, TOOL, "always", reason="asks first")
        merged = _stage(client, CHECK, True, headers=PANEL)["line"]
        assert merged["drafted_by"] == "assistant"
        assert merged["reason"] == "review every edit"
        sent = client.post(f"{P}/send").json()["request"]
        by_id = {line["id"]: line for line in sent["lines"]}
        assert by_id[CHECK]["drafted_by"] == "assistant"
        assert by_id[TOOL]["drafted_by"] == "person"
        assert _incoming(store_root)[CHECK].drafted_by is DraftedBy.ASSISTANT


# ---------------------------------------------------------------------------
# Discovery, listing and removing


class TestTray:
    def test_draftable_rows_are_the_proposable_ones(self, client):
        rows = {row["handle"]: row for row in client.get(f"{P}/draftable").json()["rows"]}
        assert rows[TOOL]["current"] == "skip"
        assert rows[TOOL]["values"] == ["refuse", "always", "skip"]
        assert rows[TOOL]["label"]
        assert rows[CHECK]["type"] == "bool"
        assert "web.port" not in rows

    def test_an_always_to_skip_line_reads_in_the_rows_words(self, client):
        rows = client.get(f"{P}/draftable").json()["rows"]
        asking = next(
            row["handle"]
            for row in rows
            if row["handle"].startswith("approval.tools.") and row["current"] == "always"
        )
        copy = next(section for section in registry().sections if section.id == "permissions").copy
        line = _stage(client, asking, "skip")["line"]
        assert (line["old_word"], line["new_word"]) == (copy["asks"], copy["runs"])
        assert (_tray(client)[asking]["old_word"], _tray(client)[asking]["new_word"]) == (
            copy["asks"],
            copy["runs"],
        )

    def test_never_runs_lines_read_each_policy_in_its_own_words(self, client):
        rows = client.get(f"{P}/draftable").json()["rows"]
        asking = next(
            row["handle"]
            for row in rows
            if row["handle"].startswith("approval.tools.") and row["current"] == "always"
        )
        copy = next(section for section in registry().sections if section.id == "permissions").copy
        to_never = _stage(client, asking, "refuse")["line"]
        assert (to_never["old_word"], to_never["new_word"]) == (copy["asks"], copy["never"])
        # A second row moving to "Never runs" reads its own old word, not the first row's.
        away = _stage(client, TOOL, "refuse")["line"]
        assert (away["old_word"], away["new_word"]) == (copy["runs"], copy["never"])
        tray = _tray(client)
        assert (tray[asking]["old_word"], tray[asking]["new_word"]) == (copy["asks"], copy["never"])
        assert (tray[TOOL]["old_word"], tray[TOOL]["new_word"]) == (copy["runs"], copy["never"])

    def test_a_check_line_reads_the_word_its_row_shows(self, client):
        copy = next(section for section in registry().sections if section.id == "checks").copy
        line = _stage(client, CHECK, True)["line"]
        assert (line["old_word"], line["new_word"]) == (copy["code_review_off"], None)

    def test_a_sent_line_keeps_its_words_in_my_requests(self, client):
        copy = next(section for section in registry().sections if section.id == "permissions").copy
        _stage(client, TOOL, "always")
        assert client.post(f"{P}/send", json={}).status_code == 200
        (entry,) = client.get(f"{P}/mine").json()["requests"]
        (line,) = entry["lines"]
        assert (line["old_word"], line["new_word"]) == (copy["runs"], copy["asks"])

    def test_draftable_is_open_to_the_panel_token(self, client):
        assert client.get(f"{P}/draftable", headers=PANEL).status_code == 200

    def test_a_line_is_removed_once(self, client, app):
        _stage(client, TOOL, "always")
        app.state.broadcaster.broadcast.reset_mock()
        assert client.delete(f"{P}/draft/{TOOL}").json() == {"removed": True}
        app.state.broadcaster.broadcast.assert_called_once()
        _refused(client.delete(f"{P}/draft/{TOOL}"), 404, routes._STORE_SENTENCES["not_found"])


# ---------------------------------------------------------------------------
# Sending, withdrawing, clearing


class TestSend:
    def test_a_loosening_line_without_a_reason_is_sent(self, client, store_root):
        store = RequestStore(store_root, PERSON)
        store.put_line(
            PERSON, Line.draft(TOOL, "always", "skip", marks={"loosens"}), by=DraftedBy.PERSON
        )
        response = client.post(f"{P}/send")
        assert response.status_code == 200, response.text
        (sent,) = response.json()["request"]["lines"]
        assert sent["marks"] == ["loosens"]
        assert sent["reason"] == "" and sent["state"] == "sent"

    def test_a_drafted_line_without_a_reason_is_sent(self, client):
        _stage(client, TOOL, "always", headers=PANEL)
        response = client.post(f"{P}/send")
        assert response.status_code == 200, response.text
        (sent,) = response.json()["request"]["lines"]
        assert sent["reason"] == "" and sent["drafted_by"] == "assistant"

    def test_a_sent_line_records_its_source_fact_and_verdict(self, client):
        _stage(client, TOOL, "always", reason="asks first")
        _stage(client, CHECK, True, reason="review")
        sent = {line["id"]: line for line in client.post(f"{P}/send").json()["request"]["lines"]}
        assert sent[TOOL]["state"] == "sent"
        assert sent[TOOL]["source_fact"]["value"] == "skip"
        assert isinstance(sent[TOOL]["source_fact"]["sources"], list)
        assert sent[TOOL]["send_verdict"] == {"fault_id": None}
        assert sent[CHECK]["source_fact"]["value"] is False
        assert _tray(client) == {}

    def test_a_watchdog_turned_on_sends_without_a_reason(self, client, store_root):
        store = RequestStore(store_root, PERSON)
        line = Line.draft(WATCHDOG_ON, False, True, marks={"tightens"})
        store.put_line(PERSON, line, by=DraftedBy.PERSON)
        response = client.post(f"{P}/send")
        assert response.status_code == 200, response.text
        (sent,) = response.json()["request"]["lines"]
        assert sent["reason"] == "" and sent["state"] == "sent"
        assert sent["source_fact"] == {"on": False}
        # This render declares no such watchdog: the line is sent, with that verdict on it.
        assert sent["send_verdict"]["fault_id"] == "not_proposable"

    def test_nothing_staged_is_refused(self, client):
        _refused(client.post(f"{P}/send"), 409, routes._STORE_SENTENCES["empty"])

    def test_no_admin_is_refused(self, client, monkeypatch):
        monkeypatch.delenv(ADMINS_ENV)
        _stage(client, TOOL, "always", reason="r")
        _refused(client.post(f"{P}/send"), 409, change_words()["no_admin"])


class TestAfterSend:
    def _sent(self, client) -> str:
        _stage(client, TOOL, "always", reason="asks first")
        return client.post(f"{P}/send").json()["request"]["id"]

    def test_withdraw_then_clear_finished(self, client):
        request_id = self._sent(client)
        (entry,) = client.get(f"{P}/mine").json()["requests"]
        assert entry["id"] == request_id and entry["lines"][0]["state"] == "sent"
        response = client.post(f"{P}/withdraw", json={"request_id": request_id, "line_id": TOOL})
        assert response.status_code == 200, response.text
        (entry,) = client.get(f"{P}/mine").json()["requests"]
        assert entry["lines"][0]["state"] == "withdrawn"
        assert client.post(f"{P}/clear-finished").json() == {"removed": 1}
        assert client.post(f"{P}/clear-finished").json() == {"removed": 0}

    def test_a_decided_line_cannot_be_withdrawn(self, client, store_root):
        request_id = self._sent(client)
        admin = RequestStore(store_root, ADMIN, admin=True)
        admin.transition(Side.DECISION, request_id, TOOL, "sent", "accepted", ADMIN, sender=PERSON)
        response = client.post(f"{P}/withdraw", json={"request_id": request_id, "line_id": TOOL})
        _refused(response, 409, routes._STORE_SENTENCES["decided"])

    def test_an_unknown_request_is_refused(self, client):
        self._sent(client)
        response = client.post(f"{P}/withdraw", json={"request_id": "nope", "line_id": TOOL})
        _refused(response, 404, routes._STORE_SENTENCES["not_found"])


class TestMineDecisions:
    """``GET /mine`` serves each line's decision: who decided, why, and the pull request."""

    PR_URL = "https://forge.example/pulls/7"

    def _sent(self, client) -> str:
        _stage(client, TOOL, "always", reason="asks first")
        return client.post(f"{P}/send").json()["request"]["id"]

    def _mine_line(self, client) -> dict:
        (entry,) = client.get(f"{P}/mine").json()["requests"]
        (line,) = entry["lines"]
        return line

    def test_mine_serves_null_decision_fields_on_an_undecided_line(self, client):
        self._sent(client)
        line = self._mine_line(client)
        assert line["state"] == "sent"
        assert (line["decided_by"], line["decision_reason"], line["url"]) == (None, None, None)

    def test_mine_serves_the_decliner_and_reason(self, client, store_root):
        request_id = self._sent(client)
        admin = RequestStore(store_root, ADMIN, admin=True)
        admin.transition(
            Side.DECISION, request_id, TOOL, "sent", "declined", ADMIN,
            sender=PERSON, reason="not on this shift",
        )  # fmt: skip
        line = self._mine_line(client)
        assert line["state"] == "declined"
        assert line["decided_by"] == ADMIN
        assert line["decision_reason"] == "not on this shift"
        assert line["url"] is None

    def test_mine_serves_null_for_an_empty_decision_reason(self, client, store_root):
        request_id = self._sent(client)
        admin = RequestStore(store_root, ADMIN, admin=True)
        admin.transition(Side.DECISION, request_id, TOOL, "sent", "accepted", ADMIN, sender=PERSON)
        line = self._mine_line(client)
        assert (line["state"], line["decided_by"]) == ("accepted", ADMIN)
        assert line["decision_reason"] is None and line["url"] is None

    def test_mine_serves_the_pull_request_url(self, client, store_root):
        request_id = self._sent(client)
        admin = RequestStore(store_root, ADMIN, admin=True)
        move = {"sender": PERSON}
        admin.transition(Side.DECISION, request_id, TOOL, "sent", "accepted", ADMIN, **move)
        admin.transition(
            Side.DECISION, request_id, TOOL, "accepted", "preparing", ADMIN,
            branch="settings/alice-1", preparing_since="2026-12-11T10:00:00+00:00", **move,
        )  # fmt: skip
        admin.transition(
            Side.DECISION, request_id, TOOL, "preparing", "in_pull_request", ADMIN,
            url=self.PR_URL, **move,
        )  # fmt: skip
        line = self._mine_line(client)
        assert line["state"] == "in_pull_request"
        assert (line["decided_by"], line["url"]) == (ADMIN, self.PR_URL)

    def test_mine_serves_null_once_a_decision_is_void(self, client, store_root):
        request_id = self._sent(client)
        admin = RequestStore(store_root, ADMIN, admin=True)
        move = {"sender": PERSON}
        admin.transition(Side.DECISION, request_id, TOOL, "sent", "accepted", ADMIN, **move)
        admin.transition(
            Side.DECISION, request_id, TOOL, "accepted", "preparing", ADMIN,
            branch="settings/alice-1", preparing_since="2026-12-11T10:00:00+00:00", **move,
        )  # fmt: skip
        admin.transition(Side.DECISION, request_id, TOOL, "preparing", "sent", ADMIN, **move)
        line = self._mine_line(client)
        assert line["state"] == "sent"
        assert (line["decided_by"], line["decision_reason"], line["url"]) == (None, None, None)


# ---------------------------------------------------------------------------
# Instruction text: one column, line by line, never the two whole texts

#: An instruction piece alice may ask to change, and its text before and after.
TEXT = "text:safety"
BEFORE = "# Safety\n\nStop the beam when unsure.\nAsk the operator.\n"
AFTER = "# Safety\n\nStop the beam when in doubt.\nAsk the operator.\nLog it.\n"


def _text_line(old: str | None = BEFORE, new: str = AFTER) -> Line:
    return Line.draft(TEXT, old, new)


def _kinds(diff: dict) -> list[str]:
    return [row["kind"] for row in diff["lines"]]


def _marked(row: dict) -> list[str]:
    return [span["text"] for span in row["spans"] if span["changed"]]


class TestTextDiff:
    def test_a_changed_line_marks_only_its_changed_words(self):
        rows = routes._lines_view(
            Request_(id="r1", sender=PERSON, created="2026-12-13", lines=(_text_line(),)), {}
        )[0]["diff"]["lines"]
        removed, added = rows[2], rows[3]
        assert (removed["old_number"], removed["new_number"]) == (3, None)
        assert (added["old_number"], added["new_number"]) == (None, 3)
        assert _marked(removed) == ["unsure."] and _marked(added) == ["in doubt."]
        assert "".join(span["text"] for span in added["spans"]) == "Stop the beam when in doubt."
        # An added line with no removed partner is shown whole, no word marked.
        assert _marked(rows[5]) == [] and rows[5]["new_number"] == 5

    def test_long_unchanged_runs_fold_to_one_gap(self):
        body = "".join(f"line {n}\n" for n in range(1, 21))
        diff = prepare.text_diff(body, body.replace("line 10\n", "line ten\n"), DIFF_WORDS)
        assert _kinds(diff) == [
            "gap",
            *["context"] * 2,
            "removed",
            "added",
            *["context"] * 2,
            "gap",
        ]
        assert [row.get("old_number") for row in diff["lines"][1:-1]] == [8, 9, 10, None, 11, 12]

    def test_a_new_persons_text_is_all_added(self):
        diff = prepare.text_diff(None, "One.\nTwo.\n", DIFF_WORDS)
        assert _kinds(diff) == ["added", "added"]
        assert diff["summary"] == "2 lines added, 0 removed · 0 → 2 words"

    def test_one_line_reads_singular(self):
        summary = prepare.text_diff("a\n", "b\n", DIFF_WORDS)["summary"]
        assert summary == "1 line added, 1 removed · 1 → 1 words"

    def test_the_summary_words_are_served_copy(self):
        words = {"line": {"one": "Zeile", "many": "Zeilen"}, "added": "neu",
                 "removed": "weg", "words": "Wörter"}  # fmt: skip
        assert prepare.text_diff("a\n", "b\nc\n", words)["summary"] == (
            "2 Zeilen neu, 1 weg · 1 → 2 Wörter"
        )
        assert prepare.text_diff("a\n", "b\n", words)["summary"].startswith("1 Zeile neu")

    def test_the_diff_shape_is_unchanged(self):
        diff = prepare.text_diff("a\n", "b\n", DIFF_WORDS)
        assert set(diff) == {"lines", "added", "removed", "words_before", "words_after", "summary"}

    def test_the_tray_and_my_requests_serve_the_diff(self, client, store_root):
        requester = RequestStore(store_root, PERSON)
        requester.put_line(PERSON, _text_line(), by=DraftedBy.PERSON)
        [tray] = _tray(client).values()
        assert tray["old"] is None and tray["new"] is None and tray["diff"]["added"] == 2
        assert not {BEFORE, AFTER} & {v for v in tray.values() if isinstance(v, str)}
        requester.send(PERSON, facts={TEXT: ({"text": None}, {"fault_id": None})})
        [entry] = client.get(f"{P}/mine").json()["requests"]
        [line] = entry["lines"]
        assert line["state"] == "sent" and line["old"] is None and line["new"] is None
        assert not {BEFORE, AFTER} & {v for v in line.values() if isinstance(v, str)}
        assert line["diff"]["summary"].startswith("2 lines added, 1 removed")


# ---------------------------------------------------------------------------
# No tray, tiers, leaks

_ROUTES = [
    ("GET", f"{P}/draftable", None),
    ("POST", f"{P}/draft-line", {"handle": TOOL, "new": "always"}),
    ("GET", f"{P}/draft", None),
    ("DELETE", f"{P}/draft/{TOOL}", None),
    ("POST", f"{P}/send", None),
    ("POST", f"{P}/withdraw", {"request_id": "r", "line_id": TOOL}),
    ("GET", f"{P}/mine", None),
    ("POST", f"{P}/clear-finished", None),
]


@pytest.mark.parametrize(("method", "path", "body"), _ROUTES)
def test_every_route_refuses_without_a_tray(client, monkeypatch, method, path, body):
    monkeypatch.delenv(STORE_ROOT_ENV)
    response = client.request(method, path, json=body)
    _refused(response, 409, change_words()["no_tray"])


def test_every_route_is_served():
    # The admin routes are listed by test_settings_changes_admin.
    served = {
        (method, route.path)
        for route in routes.router.routes
        for method in route.methods
        if not route.path.startswith(f"{P}/admin/")
    }
    expected = {
        (method, path.replace(f"/{TOOL}", "/{line_id:path}")) for method, path, _ in _ROUTES
    }
    assert expected == served


def test_the_panel_token_opens_only_draft_line_and_draftable():
    panel = {(method, path) for method, path in web_auth.PANEL_TIER_ROUTES if path.startswith(P)}
    assert panel == {("POST", f"{P}/draft-line"), ("GET", f"{P}/draftable")}
    for method, path, _ in _ROUTES:
        expected = web_auth.Tier.PANEL if (method, path) in panel else web_auth.Tier.OPERATOR
        assert web_auth.classify(method, path, False) is expected, (method, path)


def test_every_sentence_a_route_can_refuse_with_passes_the_leak_checks():
    words = change_words()
    sentences = [
        *words["faults"].values(),
        words["no_tray"],
        words["no_admin"],
        words["no_forge"],
        words["incoming"]["confirm_again"],
        words["review"]["nothing_changes"],
        *routes._STORE_SENTENCES.values(),
        routes._NOT_YOURS,
        routes._UNREADABLE,
        routes._HIDDEN_VALUE,
        routes._NOT_ADMIN,
        routes._ASSISTANT_REFUSED,
        routes._TYPE_NAME,
        routes._CONFLICT,
        routes._MOVED,
        routes._UNREACHABLE,
        routes._UNCHECKABLE,
        routes._NOTHING_NAMED,
        routes._NOT_ACCEPTED,
        routes._NOT_PREPARED,
        routes._BAD_LINK,
        routes._STILL_PREPARING,
        routes._PREPARE_MOVED,
        *routes._PREPARE_REFUSED.values(),
    ]
    for sentence in sentences:
        _assert_no_leak(sentence)
