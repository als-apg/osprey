"""R2: no tool id, config key, file path or Claude Code name in what the page writes.

Every string of every section payload and of the search index is walked, over
every fixture render and over renders carrying an action and a helper server
the registry has no words for, as a login with a tray and an admin sees them
(change objects, request rows and the first screen's change facts included).
Render data quoted as written is excluded by field: names (channels, helpers,
skills, watchdogs, instruction pieces), descriptions, bodies and units; so is a
change object's ``handle``, the target the page sends back and never displays.
The admin's pull request preview is walked the same way, its ``file`` field
(the file each line lands in, which the admin is shown) excluded for that
route alone. So is every other settings-changes route's answer over one
session that stages, sends, withdraws, decides and clears lines: a line's id,
the target the page sends back, and the fact its old value was read from are
excluded there, each exemption shown to be needed. So are the prepare route's
answers: the pull request it opens, a moved base, and the refusal when no
change-proposals service is declared or the declared one is not set up, with
the lines prepared or moved excluded. Every value an id exemption hides is
checked to be a registry handle or a request id, never displayed text.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.render_reader import RenderFacts, read_render
from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV
from osprey.settings_registry import registry

from .conftest import FixtureRenders

pytestmark = pytest.mark.slow

#: Fields that quote render data as written, and the change target never displayed.
QUOTED_FIELDS = frozenset({"name", "description", "body", "unit", "handle"})

#: The login the payloads are built for, and the deployment's admin.
LOGIN = "alice"
ADMIN = "admin"

#: Names the agent runtime uses that the page must never write.
CLAUDE_CODE_NAMES = (
    "PreToolUse",
    "PostToolUse",
    "UserPromptSubmit",
    "settings.json",
    "CLAUDE.md",
    "mcpServers",
    "subagent",
    "hook_config",
    "Bash",
    "WebFetch",
    "MultiEdit",
    "NotebookEdit",
    "TodoWrite",
)

_TOOL_ID = re.compile(r"mcp__")
_FILE_EXTENSION = re.compile(r"\.(ya?ml|md|json|py|sh|txt|toml|cfg)\b")
_LEADING_SLASH = re.compile(r"(?:^|\s)/[\w.-]")
_CLAUDE_CODE = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in CLAUDE_CODE_NAMES) + r")\b")
_TOKEN = re.compile(r"[\w.<>*-]+")


#: The admin's preview also quotes the file each line lands in.
PREVIEW_QUOTED_FIELDS = QUOTED_FIELDS | {"file"}


def _strings(
    value: Any, field: str = "", quoted: frozenset[str] = QUOTED_FIELDS
) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in quoted:
                yield from _strings(item, key, quoted)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item, field, quoted)
    elif isinstance(value, str):
        yield field, value


def _environ(store: Path) -> dict[str, str]:
    store.mkdir(parents=True, exist_ok=True)
    return {STORE_ROOT_ENV: str(store), ADMINS_ENV: ADMIN}


def _payloads(facts: RenderFacts, store: Path) -> dict[str, Any]:
    viewer = {"login": LOGIN, "environ": _environ(store)}
    admin = {"login": ADMIN, "environ": _environ(store)}
    return {
        "overview": payload.overview(facts, notes_count=0, **viewer),
        "overview-admin": payload.overview(facts, notes_count=0, **admin, admin=True),
        "changes": payload.changes(**viewer),
        "changes-no-tray": payload.changes(login=LOGIN),
        "channel-limits": payload.channel_limits(facts, **viewer),
        "not-listed": payload.not_listed(facts, "", 0, **viewer),
        "permissions": payload.permissions(facts, **viewer),
        "permissions-admin": payload.permissions(facts, **admin),
        "checks": payload.checks(facts, **viewer),
        "assistant": payload.assistant(facts, **viewer),
        "assistant-admin": payload.assistant(facts, **admin),
        "search": payload.search_index(facts),
    }


def _leaks(facts: RenderFacts, store: Path) -> list[str]:
    found = []
    for part, served in _payloads(facts, store).items():
        found.extend(_leaks_in(part, served))
    return found


def _leaks_in(part: str, served: Any, quoted: frozenset[str] = QUOTED_FIELDS) -> list[str]:
    dotted_keys = {key for key in registry().keys if "." in key}
    found = []
    for field, text in _strings(served, quoted=quoted):
        reasons = []
        if _TOOL_ID.search(text):
            reasons.append("tool id")
        if _FILE_EXTENSION.search(text) or _LEADING_SLASH.search(text):
            reasons.append("file path")
        if _CLAUDE_CODE.search(text):
            reasons.append("Claude Code name")
        if any(token.rstrip(".") in dotted_keys for token in _TOKEN.findall(text)):
            reasons.append("config key")
        if reasons:
            found.append(f"{part}.{field}: {text!r} ({', '.join(reasons)})")
    return found


@pytest.mark.parametrize(
    "name", ["regular", "admin", "person", "person_login", "three_limits", "no_limits"]
)
def test_no_ids_on_any_fixture_render(
    name: str, fixture_renders: FixtureRenders, tmp_path: Path
) -> None:
    facts = read_render(getattr(fixture_renders, name))
    assert _leaks(facts, tmp_path / "store") == []


def test_no_ids_for_an_action_and_a_server_the_registry_has_no_words_for(
    fixture_renders: FixtureRenders, tmp_path: Path
) -> None:
    facts = read_render(fixture_renders.regular)
    helper = dataclasses.replace(
        facts.helpers[0], tools=("mcp__beam_dump__open_valve", "mcp__python__execute", "Read")
    )
    facts = dataclasses.replace(
        facts,
        approval_tools=(*facts.approval_tools, "mcp__magnets__ramp_supply"),
        governed_tools=(*facts.governed_tools, "mcp__magnets__ramp_all"),
        helpers=(*facts.helpers, helper),
    )
    assert _leaks(facts, tmp_path / "store") == []
    labels = [
        row["label"] for group in payload.permissions(facts)["groups"] for row in group["rows"]
    ]
    assert "Ramp supply" in labels


def test_no_ids_in_the_admins_preview(
    fixture_renders: FixtureRenders, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.interfaces.web_terminal.test_settings_changes_prepare import (
        ADMIN as SERVICE_ADMIN,
    )
    from tests.interfaces.web_terminal.test_settings_changes_prepare import preview_payload

    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setenv(STORE_ROOT_ENV, str(store))
    monkeypatch.setenv(ADMINS_ENV, SERVICE_ADMIN)
    served = preview_payload(fixture_renders.admin, store)
    assert _leaks_in("preview", served, PREVIEW_QUOTED_FIELDS) == []
    # The exemption is the file field alone, and it is load-bearing.
    assert all(".file:" in leak for leak in _leaks_in("preview", served))
    assert _leaks_in("preview", served)


def test_the_leak_check_catches_each_kind() -> None:
    """The patterns are not vacuous: each kind of leak is caught."""
    dotted_keys = {key for key in registry().keys if "." in key}
    assert _TOOL_ID.search("mcp__python__execute")
    assert _FILE_EXTENSION.search("see config.yml")
    assert _LEADING_SLASH.search("under /opt/osprey")
    assert _CLAUDE_CODE.search("a PreToolUse rule")
    assert "approval.default_policy" in dotted_keys
    handle = next(iter(registry().keys))
    ids = {"rows": [{"id": handle, "accepted": ["20261209T000000000000Z-0123abcd"]}]}
    assert _not_ids({"part": ids}, ROUTE_ID_FIELDS) == []
    assert _not_ids({"part": {"rows": [{"id": "Turn it on"}]}}, ROUTE_ID_FIELDS)
    assert list(_strings({"label": "x", "name": "mcp__a__b", "rows": [{"value": "y"}]})) == [
        ("label", "x"),
        ("value", "y"),
    ]


def test_the_help_sentences_are_served_and_scanned(
    fixture_renders: FixtureRenders, tmp_path: Path
) -> None:
    """Every "?" sentence reaches the page through a payload the leak check walks."""
    served = _payloads(read_render(fixture_renders.admin), tmp_path / "store")
    helps = [
        text
        for part in ("overview", "overview-admin", "permissions", "assistant")
        for field, text in _strings(served[part])
        if field == "help"
    ]
    rows = served["overview"]["rows"] + served["overview-admin"]["rows"]
    assert all(row["help"] for row in rows)
    assert all(group["help"] for group in served["permissions"]["groups"])
    assert served["permissions"]["fixed"]["help"]
    assert all(tab["help"] for tab in served["assistant"]["tabs"].values())
    assert len(helps) >= len(rows) + len(served["permissions"]["groups"]) + 5


#: The login the change routes answer, an admin, and the login whose sent
#: request it decides.
ROUTE_ADMIN = "carol"
ROUTE_SENDER = "alice"

#: Fields of the change routes' answers the page sends back or keeps and
#: never displays: a line's id (its target, as ``handle`` is), echoed back by
#: the withdraw, accept and decline answers, and the fact its old value was
#: read from.
ROUTE_ID_FIELDS = frozenset({"id", "withdrawn", "accepted", "declined"})
ROUTE_QUOTED_FIELDS = QUOTED_FIELDS | ROUTE_ID_FIELDS | {"source_fact"}

#: Fields of the prepare route's answers that name the lines it took or refused:
#: the lines prepared, and the line of a request whose base moved.
PREPARE_ID_FIELDS = frozenset({"prepared", "line_id"})
PREPARE_QUOTED_FIELDS = QUOTED_FIELDS | PREPARE_ID_FIELDS

#: A request's id, as the request store writes it.
_REQUEST_ID = re.compile(r"^\d{8}T\d{12}Z-[0-9a-f]{8}$")


def _under(value: Any, fields: frozenset[str], field: str = "") -> Iterator[tuple[str, Any]]:
    """Every string held under one of ``fields``, at any depth, with that field."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _under(item, fields, key if key in fields else field)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _under(item, fields, field)
    elif field in fields:
        yield field, value


def _not_ids(served: dict[str, Any], fields: frozenset[str]) -> list[str]:
    """What an id exemption hides that is neither a registry handle nor a request id."""
    handles = set(registry().keys)
    return [
        f"{part}.{field}: {value!r}"
        for part, answer in served.items()
        for field, value in _under(answer, fields)
        if not (isinstance(value, str) and (value in handles or _REQUEST_ID.match(value)))
    ]


def _route_payloads(render: Path, store: Path) -> dict[str, Any]:
    """Every settings-changes route's answer over one staged, sent and decided session."""
    from fastapi.testclient import TestClient

    from osprey.interfaces.web_terminal.routes import settings_changes as routes
    from osprey.settings_changes.model import DraftedBy, Line
    from osprey.settings_changes.store import RequestStore
    from tests.interfaces.web_terminal.conftest import bare_route_app

    prefix = routes.PREFIX
    client = TestClient(
        bare_route_app(
            routes.router,
            project_cwd=str(render),
            terminal_user=ROUTE_ADMIN,
            config_panel_enabled=True,
        )
    )
    served: dict[str, Any] = {}

    def answer(name: str, method: str, path: str, **kw: Any) -> Any:
        response = client.request(method, f"{prefix}{path}", **kw)
        assert response.status_code == 200, (name, response.text)
        served[name] = response.json()
        return served[name]

    rows = answer("draftable", "GET", "/draftable")["rows"]
    staged = [
        row
        for row in rows
        if row["type"] == "enum" and any(v != row["current"] for v in row["values"])
    ][:3]
    assert len(staged) == 3, rows
    for number, row in enumerate(staged):
        new = next(v for v in row["values"] if v != row["current"])
        answer(
            f"draft-line-{number}",
            "POST",
            "/draft-line",
            json={"handle": row["handle"], "new": new},
        )
    answer("draft", "GET", "/draft")
    answer("delete-draft", "DELETE", f"/draft/{staged[2]['handle']}")
    sent = answer("send", "POST", "/send")
    request_id = sent["request"]["id"]
    answer(
        "withdraw",
        "POST",
        "/withdraw",
        json={"request_id": request_id, "line_id": staged[1]["handle"]},
    )
    answer("mine", "GET", "/mine")
    answer("clear-finished", "POST", "/clear-finished")

    sender = RequestStore(store, ROUTE_SENDER)
    for row in staged[:2]:
        new = next(v for v in row["values"] if v != row["current"])
        line = Line.draft(row["handle"], row["current"], new, by=DraftedBy.ASSISTANT)
        sender.put_line(ROUTE_SENDER, line, by=DraftedBy.ASSISTANT)
    from_sender = sender.send(ROUTE_SENDER)
    answer("incoming", "GET", "/admin/incoming")
    answer(
        "accept",
        "POST",
        "/admin/accept",
        json={"request_id": from_sender.id, "line_id": staged[0]["handle"]},
    )
    answer(
        "decline",
        "POST",
        "/admin/decline",
        json={"request_id": from_sender.id, "line_id": staged[1]["handle"]},
    )
    answer("accept-all", "POST", "/admin/accept-all")
    new = next(v for v in staged[2]["values"] if v != staged[2]["current"])
    answer(
        "draft-line-own", "POST", "/draft-line", json={"handle": staged[2]["handle"], "new": new}
    )
    answer(
        "send-and-accept", "POST", "/admin/send-and-accept", json={"line_id": staged[2]["handle"]}
    )
    answer("incoming-decided", "GET", "/admin/incoming")
    return served


def test_no_ids_in_the_change_routes(
    fixture_renders: FixtureRenders, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tray, the requests and the admin's incoming list, as the routes serve them."""
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setenv(STORE_ROOT_ENV, str(store))
    monkeypatch.setenv(ADMINS_ENV, ROUTE_ADMIN)
    served = _route_payloads(fixture_renders.admin, store)
    leaks = [
        leak
        for part, answer in served.items()
        for leak in _leaks_in(part, answer, ROUTE_QUOTED_FIELDS)
    ]
    assert leaks == []
    # Each exemption beyond the page's own is reached by the walk and load-bearing.
    for field in sorted(ROUTE_QUOTED_FIELDS - QUOTED_FIELDS):
        quoted = ROUTE_QUOTED_FIELDS - {field}
        unexempt = [
            leak for part, answer in served.items() for leak in _leaks_in(part, answer, quoted)
        ]
        assert unexempt, f"the {field!r} exemption is never needed"
    # What an id exemption hides is an id, never displayed text.
    assert _not_ids(served, ROUTE_ID_FIELDS) == []


def _prepare_payloads(render: Path, store: Path) -> dict[str, Any]:
    """What the prepare route answers: a pull request, a moved base, and no forge."""
    from tests.interfaces.change_proposals.fakes import FakeForge
    from tests.interfaces.web_terminal import test_settings_changes_prepare as prepare

    served: dict[str, Any] = {}

    def answer(name: str, client: Any, status: int, *refs: tuple[str, str]) -> None:
        response = prepare._prepare(client, *refs)
        assert response.status_code == status, (name, response.text)
        served[name] = response.json()

    first = prepare._accepted(store, prepare.CHECK, False, True)
    second = prepare._accepted(store, prepare.PER_LOGIN, "skip", "always", sender=prepare.OTHER)
    client, _ = prepare.wired(render, store, FakeForge(prepare.deployment()))
    answer("prepare", client, 200, (first, prepare.CHECK), (second, prepare.PER_LOGIN))

    moved = prepare._accepted(store, prepare.PER_LOGIN, "skip", "always")
    forge = FakeForge(prepare.deployment(**{"users/alice.yml": prepare.person_file("ask")}))
    client, _ = prepare.wired(render, store, forge)
    answer("prepare-moved", client, 409, (moved, prepare.PER_LOGIN))

    unset = prepare._accepted(store, prepare.CHECK, False, True)
    client, _ = prepare.wired(render, store, None)
    answer("prepare-not-set-up", client, 409, (unset, prepare.CHECK))
    answer("prepare-none-declared", prepare.terminal(render), 409, (unset, prepare.CHECK))
    return served


def test_no_ids_in_the_prepare_answers(
    fixture_renders: FixtureRenders, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pull request an admin prepares, and each refusal it can meet, as served."""
    from tests.interfaces.web_terminal.test_settings_changes_prepare import (
        ADMIN as SERVICE_ADMIN,
    )

    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setenv(STORE_ROOT_ENV, str(store))
    monkeypatch.setenv(ADMINS_ENV, SERVICE_ADMIN)
    served = _prepare_payloads(fixture_renders.admin, store)
    leaks = [
        leak
        for part, answer in served.items()
        for leak in _leaks_in(part, answer, PREPARE_QUOTED_FIELDS)
    ]
    assert leaks == []
    for field in sorted(PREPARE_ID_FIELDS):
        unexempt = [
            leak
            for part, answer in served.items()
            for leak in _leaks_in(part, answer, PREPARE_QUOTED_FIELDS - {field})
        ]
        assert unexempt, f"the {field!r} exemption is never needed"
    assert _not_ids(served, PREPARE_ID_FIELDS) == []
