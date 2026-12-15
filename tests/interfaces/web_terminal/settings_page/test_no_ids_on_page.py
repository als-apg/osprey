"""R2: no tool id, config key, file path or Claude Code name in what the page writes.

Every string of every section payload and of the search index is walked, over
every fixture render and over renders carrying an action and a helper server
the registry has no words for, as a login with a tray and an admin sees them
(change objects, request rows and the first screen's change facts included).
Render data quoted as written is excluded by field: names (channels, helpers,
skills, watchdogs, instruction pieces), descriptions, bodies and units; so is a
change object's ``handle``, the target the page sends back and never displays,
and a text change's ``current``, the instruction text quoted as written with its
placeholders unfilled (each one shown to be an instruction text's own source);
a draftable text row's ``label`` is that text's name, quoted as a name is.
The admin's pull request preview is walked the same way, its ``file`` field
(the file each line lands in, which the admin is shown) the one field excluded
for that route: each line is served under its row label, and no line serves its
handle. So is every other settings-changes route's answer over one
session that stages, sends, withdraws, decides and clears lines: a line's id,
the target the page sends back, and the fact its old value was read from are
excluded there, each exemption shown to be needed. So are the prepare route's
answers: the pull request it opens, a moved base, a preparation the service
refuses with a message naming a file, and the refusal when no change-proposals
service is declared or the declared one is not set up, with the lines prepared
or moved excluded. Every value an id exemption hides is
checked to be a registry handle or a request id, never displayed text.

The notes answers and note routes are walked over one session that reads,
adds, edits and deletes notes, refusals included, with a rule of their own: the
text a person wrote (a note's text, a topic note's title and hook, its heading)
is quoted, each exemption shown to be needed, but no memory-directory file name
(the notebook's, the sidecar's, or any topic file's) appears in any field, the
quoted fields and the note's ``handle`` included; every handle is a note
handle. The live switch history is walked the same way over both stores: each
switch is served by its word, and no switch id appears in any key or value.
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
#: A ``heading`` of a part's outline quotes a heading line of the text as written.
QUOTED_FIELDS = frozenset({"name", "description", "body", "unit", "handle", "heading"})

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


#: The admin's preview quotes only the file each line lands in; it serves no handle.
PREVIEW_QUOTED_FIELDS = frozenset({"file"})


def _strings(
    value: Any, field: str = "", quoted: frozenset[str] = QUOTED_FIELDS
) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in quoted and not (key in _TEXT_QUOTED and _is_text_change(value)):
                yield from _strings(item, key, quoted)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item, field, quoted)
    elif isinstance(value, str):
        yield field, value


#: The fields of a text change, or of a draftable text row, quoting the text's
#: render data: its text with placeholders unfilled, and its name.
_TEXT_QUOTED = frozenset({"current", "label"})


def _is_text_change(value: dict) -> bool:
    return value.get("type") == "text" and "handle" in value


def _text_currents(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        if _is_text_change(value):
            yield value["current"]
        for item in value.values():
            yield from _text_currents(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _text_currents(item)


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


def test_a_text_change_quotes_only_an_instruction_text(
    fixture_renders: FixtureRenders, tmp_path: Path
) -> None:
    """The text change's ``current`` exemption covers instruction sources and is needed."""
    facts = read_render(fixture_renders.regular)
    served = payload.assistant(facts, login=LOGIN, environ=_environ(tmp_path / "store"))
    currents = list(_text_currents(served))
    sources = {piece.source for piece in facts.instructions if piece.kind == "authored"}
    assert currents
    assert set(currents) <= sources
    assert any(_leaks_in("assistant", {"text": text}) for text in currents)


def test_an_outline_heading_quotes_only_a_heading_of_the_text(
    fixture_renders: FixtureRenders, tmp_path: Path
) -> None:
    """The ``heading`` exemption covers headings of instruction texts and is needed."""
    facts = read_render(fixture_renders.regular)
    served = payload.assistant(facts, login=LOGIN, environ=_environ(tmp_path / "store"))
    lines = {
        line.lstrip("#").strip().rstrip("#").strip()
        for piece in facts.instructions
        for line in piece.body.splitlines()
        if line.startswith("#")
    }
    headings = [
        entry["heading"]
        for text in served["texts"]
        for part in text["parts"]
        for entry in part["outline"]
    ]
    assert headings
    assert set(headings) <= lines
    assert any(_leaks_in("assistant", {"text": heading}) for heading in headings)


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
    unexempt = _leaks_in("preview", served, frozenset())
    assert unexempt
    assert all(".file:" in leak for leak in unexempt)
    # Each line is shown under its row label, never its handle.
    lines = served["lines"]
    assert all("handle" not in line for line in lines)
    assert all(line["label"] and line["label"] not in registry().keys for line in lines)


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
    names = {piece.name for piece in read_render(fixture_renders.admin).instructions}
    texts = [row for row in served["draftable"]["rows"] if _is_text_change(row)]
    assert texts
    assert {row["label"] for row in texts} <= names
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
    """What the prepare route answers: a pull request, a moved base, a refusal, no forge."""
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

    from osprey.interfaces.change_proposals import prepare as service_prepare

    refused = prepare._accepted(store, prepare.CHECK, False, True)
    client, _ = prepare.wired(render, store, FakeForge(prepare.deployment()))
    with pytest.MonkeyPatch.context() as patch:
        # The service's own message names a file; the page's sentence must not.
        patch.setattr(service_prepare, "_bounded_checks", lambda *_: ["profile.yml: invalid"])
        answer("prepare-refused", client, 409, (refused, prepare.CHECK))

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


# ── notes ───────────────────────────────────────────────────────────────────

#: The login the note routes record as the writer.
NOTE_WRITER = "carol"

#: Fields of a served note a person wrote and the page quotes as written: the
#: note's text, a topic note's title and hook, and the heading it sits under.
NOTE_TEXT_FIELDS = frozenset({"text", "title", "summary", "group"})
NOTES_QUOTED_FIELDS = QUOTED_FIELDS | NOTE_TEXT_FIELDS

#: The notebook file and the attribution sidecar beside the memory directory.
NOTEBOOK_FILE = "MEMORY.md"
NOTES_META_FILE = "notes_meta.json"

#: Topic files seeded in the memory directory: one an index line links, one
#: no index line links. Their stems differ from every title the page shows.
LINKED_TOPIC_FILE = "rf-cavity-log.md"
UNLINKED_TOPIC_FILE = "orbit-feedback-log.md"

#: A handle in the right form that names no note.
STALE_NOTE_HANDLE = "0" * 64 + ":0"

#: A note's handle, as the notes store mints it: an entry's or a topic note's.
_NOTE_HANDLE = re.compile(r"^(?:[0-9a-f]{16,}:\d+|topic:[0-9a-f]{16,})$")

#: Every person-written field quotes something the generic rules would flag,
#: so each notes exemption is shown to be needed.
_NOTEBOOK = f"""# Notes

## Injection, per the shift.txt runbook
- Beam current drifts after injection; compare against drift.yml before ramping.
- [RF cavity]({LINKED_TOPIC_FILE}) — tuned per the tuning.yaml steps
- Orbit feedback needs a [restart]({UNLINKED_TOPIC_FILE}) after a trip.
"""
_LINKED_TOPIC = "# RF cavity\n\nDetune by 2 kHz, as cavity.json records.\n"
_UNLINKED_TOPIC = "# Orbit feedback (feedback.cfg)\n\nRestart it after every trip.\n"


def _note_file_names() -> tuple[str, ...]:
    """The memory directory's file names, and each topic file's stem."""
    topics = (LINKED_TOPIC_FILE, UNLINKED_TOPIC_FILE)
    return (NOTEBOOK_FILE, NOTES_META_FILE, *topics, *(Path(t).stem for t in topics))


def _all_strings(value: Any, field: str = "") -> Iterator[tuple[str, str]]:
    """Every key and string of *value*, at any depth, no field exempt."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, str(key)
            yield from _all_strings(item, key)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _all_strings(item, field)
    elif isinstance(value, str):
        yield field, value


def _file_names_in(part: str, served: Any) -> list[str]:
    """Every memory-directory file name served anywhere, quoted fields and handles included."""
    names = [name.lower() for name in _note_file_names()]
    return [
        f"{part}.{field}: {text!r}"
        for field, text in _all_strings(served)
        if any(name in text.lower() for name in names)
    ]


def _not_note_handles(served: dict[str, Any]) -> list[str]:
    """What the ``handle`` exemption hides that is not a note handle."""
    return [
        f"{part}.{field}: {value!r}"
        for part, answer in served.items()
        for field, value in _under(answer, frozenset({"handle"}))
        if not (isinstance(value, str) and _NOTE_HANDLE.match(value))
    ]


def _note_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Every note route's answer over one session that reads, adds, edits and deletes."""
    from fastapi.testclient import TestClient

    from osprey.agent_runner.project_paths import claude_project_dir
    from osprey.interfaces.web_terminal.routes import memory, settings_page
    from tests.interfaces.web_terminal.conftest import bare_route_app

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr("osprey.audit.writer.record", lambda **_fields: "entry")
    project = tmp_path / "project"
    project.mkdir()
    memory_dir = claude_project_dir(project) / "memory"
    memory_dir.mkdir(parents=True)
    (memory_dir / NOTEBOOK_FILE).write_text(_NOTEBOOK, encoding="utf-8")
    (memory_dir / LINKED_TOPIC_FILE).write_text(_LINKED_TOPIC, encoding="utf-8")
    (memory_dir / UNLINKED_TOPIC_FILE).write_text(_UNLINKED_TOPIC, encoding="utf-8")

    client = TestClient(
        bare_route_app(
            memory.router,
            settings_page.router,
            project_cwd=str(project),
            terminal_user=NOTE_WRITER,
        )
    )
    served: dict[str, Any] = {}

    def answer(name: str, method: str, path: str, status: int = 200, **kw: Any) -> Any:
        response = client.request(method, path, **kw)
        assert response.status_code == status, (name, response.text)
        served[name] = response.json()
        return served[name]

    answer("settings-notes", "GET", "/api/settings/notes")
    items = answer("list", "GET", "/api/claude-memory")["items"]
    kinds = {item["kind"] for item in items}
    assert kinds == {"entry", "topic"}, items
    topic = next(item for item in items if item["kind"] == "topic")
    added = answer(
        "add", "POST", "/api/claude-memory", json={"text": "Check the interlock per ilk.toml."}
    )
    edited = answer(
        "edit-entry",
        "PUT",
        f"/api/claude-memory/{added['handle']}",
        json={"text": "Check the interlock per ilk.toml, then the vacuum."},
    )
    edited_topic = answer(
        "edit-topic",
        "PUT",
        f"/api/claude-memory/{topic['handle']}",
        json={"text": "Detune by 3 kHz now, as cavity.json records."},
    )
    answer(
        "edit-stale",
        "PUT",
        f"/api/claude-memory/{STALE_NOTE_HANDLE}",
        409,
        json={"text": "Gone."},
    )
    answer("edit-not-a-handle", "PUT", "/api/claude-memory/not-a-handle", 422, json={"text": "x"})
    answer("add-empty", "POST", "/api/claude-memory", 422, json={"text": "  "})
    answer("delete-entry", "DELETE", f"/api/claude-memory/{edited['handle']}")
    answer("delete-topic", "DELETE", f"/api/claude-memory/{edited_topic['handle']}")
    answer("delete-stale", "DELETE", f"/api/claude-memory/{STALE_NOTE_HANDLE}", 409)
    listing = answer("list-after", "GET", "/api/claude-memory")
    answer("settings-notes-after", "GET", "/api/settings/notes")

    # The assistant's own notes, approved by a person, past the load limit.
    by_assistant = [
        {**item, "writer": "assistant", "approved_by": NOTE_WRITER, "past_load_limit": True}
        for item in listing["items"]
    ]
    served["notes-assistant"] = payload.notes({"items": by_assistant, "past_load_limit": True})
    assert served["notes-assistant"]["warning"]
    return served


def test_no_ids_in_the_notes_answers_and_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The notebook as the page reads and writes it: person text quoted, no file name anywhere."""
    served = _note_payloads(tmp_path, monkeypatch)
    leaks = [
        leak
        for part, answer in served.items()
        for leak in _leaks_in(part, answer, NOTES_QUOTED_FIELDS)
    ]
    assert leaks == []
    # Each person-written field is reached by the walk and its exemption is needed.
    for field in sorted(NOTE_TEXT_FIELDS):
        unexempt = [
            leak
            for part, answer in served.items()
            for leak in _leaks_in(part, answer, NOTES_QUOTED_FIELDS - {field})
        ]
        assert unexempt, f"the {field!r} exemption is never needed"
    # No memory-directory file name, in any field: quoted text, handles and names too.
    assert [leak for part, answer in served.items() for leak in _file_names_in(part, answer)] == []
    # What the handle exemption hides is a note handle, never displayed text.
    assert _not_note_handles(served) == []


def test_the_file_name_rule_walks_the_quoted_fields() -> None:
    """The notes rule is not vacuous: a file name under ``handle`` or ``name`` is caught."""
    for field in ("handle", "name", "text"):
        served = {"items": [{field: f"topic:{LINKED_TOPIC_FILE}"}]}
        assert _leaks_in("notes", served, NOTES_QUOTED_FIELDS) == []
        assert _file_names_in("notes", served)
    assert _file_names_in("notes", {"items": [{"title": "see memory.md"}]})
    assert _file_names_in("notes", {"items": [{"handle": "topic:orbit-feedback-log"}]})
    assert _not_note_handles({"part": {"items": [{"handle": "x.md"}]}})


# ── live switch history ─────────────────────────────────────────────────────


def _switch_ids_in(part: str, served: Any) -> list[str]:
    """Every switch id served in *served*, as a key or a value, no field exempt.

    An id that is a plain word (``watchdog``) is also part of a switch's word
    ("Safety watchdog"), so it counts only when served alone; an id that is no
    word (``code_review``) counts wherever it appears.
    """
    from osprey.interfaces.live_switches import SWITCHABLE

    found = []
    for field, text in _all_strings(served):
        for switch in SWITCHABLE:
            if text == switch or (not switch.isalpha() and switch in text):
                found.append(f"{part}.{field}: {text!r} ({switch})")
    return found


def _history_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The history route's answers over both stores: moves, a timed switch-off, an expiry."""
    import time

    from fastapi.testclient import TestClient

    from osprey.interfaces.live_switches import (
        CODE_REVIEW_SWITCH,
        WATCHDOG_SWITCH,
    )
    from osprey.interfaces.live_switches import STORE_ROOT_ENV as SWITCH_STORE_ENV
    from osprey.interfaces.live_switches.store import Move, apply_move, expire_due
    from osprey.interfaces.web_terminal.routes.live_switches import router
    from osprey.interfaces.web_terminal.safety_switches import (
        MemoryStore,
        SafetySwitches,
        ServiceStore,
    )
    from tests.interfaces.web_terminal.conftest import bare_route_app

    monkeypatch.delenv(SWITCH_STORE_ENV, raising=False)

    def registry_on(store: Any) -> SafetySwitches:
        switches = SafetySwitches(store)
        switches.register(WATCHDOG_SWITCH, "Safety watchdog")
        switches.register(CODE_REVIEW_SWITCH, "Code review")
        return switches

    def history(switches: SafetySwitches) -> Any:
        app = bare_route_app(router, safety_switches=switches, config_panel_enabled=True)
        response = TestClient(app).get("/api/live-switches/history")
        assert response.status_code == 200, response.text
        return response.json()

    now = time.time()
    in_memory = registry_on(MemoryStore())
    in_memory.set(CODE_REVIEW_SWITCH, on=False, by=NOTE_WRITER, reason="long notebook run")
    in_memory.set(CODE_REVIEW_SWITCH, on=True, by=NOTE_WRITER)
    in_memory.set(WATCHDOG_SWITCH, on=False, by=NOTE_WRITER, until=now + 3600)

    directory = tmp_path / "live_switches" / NOTE_WRITER
    directory.mkdir(parents=True)
    apply_move(directory, Move(name=WATCHDOG_SWITCH, state="off", hours=1), by=NOTE_WRITER, now=now)
    apply_move(
        directory,
        Move(name=CODE_REVIEW_SWITCH, state="off", reason="benchmarks"),
        by=NOTE_WRITER,
        now=now + 1,
    )
    expire_due(directory, now=now + 7200)
    return {
        "history-memory": history(in_memory),
        "history-service": history(registry_on(ServiceStore(directory))),
    }


def test_no_switch_ids_in_the_live_switch_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switches are served by their words: no switch id in the history, in any field."""
    from osprey.interfaces.live_switches import SWITCHABLE

    served = _history_payloads(tmp_path, monkeypatch)
    entries = [entry for answer in served.values() for entry in answer["entries"]]
    kinds = {entry["kind"] for entry in entries}
    assert kinds == {"move", "expiry"}, entries
    words = next(s for s in registry().sections if s.id == "checks").copy["live_switches"]
    assert {entry["label"] for entry in entries} == {words["switches"][s] for s in SWITCHABLE}
    assert [leak for part, answer in served.items() for leak in _switch_ids_in(part, answer)] == []
    assert [leak for part, answer in served.items() for leak in _leaks_in(part, answer)] == []


def test_the_switch_id_rule_catches_an_id() -> None:
    """The switch id rule is not vacuous, and a switch's word is not an id."""
    assert _switch_ids_in("history", {"entries": [{"name": "watchdog"}]})
    assert _switch_ids_in("history", {"entries": [{"label": "turned code_review off"}]})
    assert _switch_ids_in("history", {"code_review": {}})
    assert _switch_ids_in("history", {"entries": [{"label": "Safety watchdog"}]}) == []
