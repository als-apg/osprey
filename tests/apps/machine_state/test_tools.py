"""The agent's tools: what they ask of the backend, what they answer, and who said yes.

Each call goes through :class:`Door`, which stands in for the terminal's proxy: it lets
only the routes of the projected panel through, and marks the request as the agent's.
Behind it is the real backend over fake readers.
"""

from __future__ import annotations

import asyncio
import html
import json
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastmcp.exceptions import ToolError, ValidationError
from machine_state_app import APP_NAME, REFERENCE_ROUTE, STATE_ROUTE, STATES_ROUTE, tools
from machine_state_app.link import comparison_link
from machine_state_app.shapes import Cell

from osprey.apps.sdk import ApprovalRefused
from osprey.audit.call import call_scope
from osprey.mcp_server.startup import application_server
from tests.apps.machine_state._agent import (
    APP_YML,
    CALL_ID,
    Session,
    agent_session,
    call,
    projected,
    read_manifest,
)
from tests.apps.machine_state._backend import (
    AGENT,
    DEFAULT_REAL,
    EIGHT,
    NOW,
    Reader,
    files,
    lines,
    record,
    serve,
)
from tests.hooks import conftest as hooks

pytestmark = [
    pytest.mark.no_auth_seam,
    pytest.mark.usefixtures("container"),
]

PREFIX = f"/panel/{APP_NAME}"
SAVE = {"name": "Morning", "comment": "Before the shutdown", "at": "now"}
MARK = {"name": "Morning"}
GUIDANCE = "The sentence before this one says why; pass it on."
render = hooks.import_hook("osprey_prompt_render")


class Door:
    """The terminal's proxy as a tool meets it."""

    def __init__(self, app: Any, headers: dict[str, str]) -> None:
        self.app = app
        self.headers = headers
        self.calls: list[tuple[str, str]] = []
        panel = projected()["web"]["panels"][APP_NAME]
        self.open = {
            (route["method"], route["path"])
            for route in [*panel["agent_routes"], *panel["confirm_routes"]]
        }

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        path = scope["path"].removeprefix(PREFIX)
        call = (scope["method"], path)
        assert scope["path"] != path
        assert call in self.open, call
        self.calls.append(call)
        added = [(key.lower().encode(), value.encode()) for key, value in self.headers.items()]
        scope = {
            **scope,
            "path": path,
            "raw_path": path.encode(),
            "headers": [*scope["headers"], *added],
        }
        await self.app(scope, receive, send)


@pytest.fixture
def door(container: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Door]:
    record(container, "live")
    with serve(**AGENT) as client:
        asks = {key: value for key, value in client.headers.items() if key.startswith("x-")}
        door = Door(client.app, asks)
        monkeypatch.setattr(tools, "TRANSPORT", httpx.ASGITransport(app=door))
        monkeypatch.setattr(tools, "web_terminal_url", lambda: "http://terminal")
        monkeypatch.setattr(tools, "agent_panel_headers", dict)
        yield door


@pytest.fixture
def approved(monkeypatch: pytest.MonkeyPatch) -> None:
    """A person said yes to every call."""
    monkeypatch.setattr(tools, "check_approved_call", lambda tool, arguments: None)


def refused(tool: str, **arguments: Any) -> ApprovalRefused:
    with pytest.raises(ToolError) as raised:
        call(tool, **arguments)
    refusal = raised.value.__cause__
    assert isinstance(refusal, ApprovalRefused), raised.value
    return refusal


def unreachable(tool: str, **arguments: Any) -> str:
    with pytest.raises(ToolError) as raised:
        call(tool, **arguments)
    envelope = json.loads(str(raised.value))
    assert envelope["error_type"] == "unreachable"
    return envelope["error_message"]


# --- the declaration ----------------------------------------------------------


def test_the_server_offers_exactly_the_declared_tools() -> None:
    declared = read_manifest().tools
    assert declared is not None
    server = application_server(APP_NAME)
    tools.register(server)
    offered = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    confirm = {entry.tool: entry.bind.input_digests[0] for entry in declared.confirm}
    assert list(offered) == [*declared.read, *confirm]
    for name, digest in confirm.items():
        # The person is shown every argument, and each must be sent: nothing is filled in.
        assert list(offered[name].parameters["properties"]) == [*digest.over, digest.field]
        assert offered[name].parameters["required"] == digest.over


def test_a_tool_waits_longer_than_the_panel() -> None:
    panel = read_manifest().panel
    assert panel is not None
    assert panel.read_timeout_s is not None
    assert panel.read_timeout_s < tools.TIMEOUT_S


def test_a_wheel_holds_the_skills_the_manifest_lists() -> None:
    wheel = tomllib.loads((APP_YML.parent / "pyproject.toml").read_text())["tool"]["hatch"]
    included = wheel["build"]["targets"]["wheel"]["force-include"]
    # Beside the module in the wheel, which is where the build looks for them.
    assert included["skills"] == f"{tools.__package__}/skills"
    for skill in read_manifest().skills:
        assert (APP_YML.parent / "skills" / skill / "SKILL.md").is_file()


# --- a person's yes -----------------------------------------------------------


@pytest.fixture
def session(
    tree: Path,
    hook_runner: Callable[..., Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Session]:
    # The file ``tree`` wrote the control system into, which the tools read as well.
    config = tree.parent / "config.yml"
    section = {**DEFAULT_REAL, "writes": "never"}
    config.write_text(yaml.safe_dump({"control_system": section, "apps": projected()["apps"]}))
    with agent_session(hook_runner, config, tmp_path, monkeypatch) as opened:
        yield opened


@pytest.mark.usefixtures("door")
def test_a_save_the_person_confirmed_is_stored_under_their_name(
    session: Session, states: Path
) -> None:
    shown, confirmed = session.asked("machine_state_save", SAVE)
    assert 'named "Morning" with the values of now' in shown
    assert 'the comment "Before the shutdown"' in shown
    with call_scope(CALL_ID, "conversation"):
        answer = call("machine_state_save", **confirmed)
    assert (answer["name"], answer["saved_by"], answer["by_agent"]) == ("Morning", "alice", True)
    assert files(states) == [f"{answer['id']}.json"]


@pytest.mark.usefixtures("door")
def test_a_mark_the_person_confirmed_is_in_force(session: Session, states: Path) -> None:
    _, confirmed = session.asked("machine_state_save", SAVE)
    with call_scope(CALL_ID, "conversation"):
        saved = call("machine_state_save", **confirmed)
    shown, confirmed = session.asked("machine_state_mark", MARK)
    assert 'Mark the machine state "Morning" as the reference' in shown
    with call_scope(CALL_ID, "conversation"):
        answer = call("machine_state_mark", **confirmed)
    assert (answer["id"], answer["reference"]) == (saved["id"], True)
    assert lines(states)[-1]["action"] == "mark"
    assert call("machine_state_status")["reference"]["id"] == saved["id"]


@pytest.mark.usefixtures("session")
@pytest.mark.parametrize(
    ("tool", "arguments"), [("machine_state_save", SAVE), ("machine_state_mark", MARK)]
)
def test_without_a_yes_nothing_is_asked_of_the_backend(
    door: Door, tool: str, arguments: dict[str, Any]
) -> None:
    with call_scope(CALL_ID, "conversation"):
        refusal = refused(tool, **arguments)
        assert refusal.reason == "approval_missing"
        # The declared text follows, and must not blame a backend that was not asked.
        assert refusal.message.endswith("Nothing was saved or marked. " + GUIDANCE)
        assert "backend" not in refusal.message
        forged = {**arguments, "approved_request": "f" * 64}
        assert refused(tool, **forged).reason == "approval_missing"
    assert door.calls == []


@pytest.mark.parametrize(
    "changed", [{"name": "Evening"}, {"comment": ""}, {"at": EIGHT}], ids=lambda c: next(iter(c))
)
def test_a_yes_is_for_the_arguments_that_were_shown(
    door: Door, session: Session, changed: dict[str, str]
) -> None:
    _, confirmed = session.asked("machine_state_save", SAVE)
    with call_scope(CALL_ID, "conversation"):
        refusal = refused("machine_state_save", **{**confirmed, **changed})
    assert refusal.reason == "approval_missing"
    assert door.calls == []


def test_a_yes_to_one_state_marks_no_other(door: Door, session: Session) -> None:
    _, confirmed = session.asked("machine_state_mark", MARK)
    with call_scope(CALL_ID, "conversation"):
        refusal = refused("machine_state_mark", **{**confirmed, "name": "Evening"})
    assert refusal.reason == "approval_missing"
    assert door.calls == []


def _read(shown: str) -> str:
    """The card's text with every spelled-out character read back as itself."""
    text = html.unescape(shown)
    for char in "\n\t\\":
        text = text.replace(f"\\x{ord(char):02x}", char)
    return text


def _longest(piece: str) -> str:
    """*piece* over and over, as often as the tools let it through."""
    text = ""
    while tools.shown_chars(text + piece) <= tools.MAX_SHOWN_CHARS:
        text += piece
    return text


PIECES = {
    "plain": "x",
    "apostrophe": "'",
    "quote": '"',
    "ampersand": "&",
    "newline": "\n",
    "less-than": "<",
    "backslash": "\\",
    "override": "\u202e",
    "prose": 'The "old" values & Bob\'s,  as\nread\\x0a. ',
}


@pytest.mark.parametrize("piece", PIECES.values(), ids=PIECES)
def test_the_longest_comment_is_read_in_full_and_stored_as_read(
    door: Door, session: Session, states: Path, piece: str
) -> None:
    comment = _longest(piece)
    assert comment
    arguments = {**SAVE, "comment": comment}
    shown, confirmed = session.asked("machine_state_save", arguments)
    assert "[truncated]" not in shown
    assert f'the comment "{comment}"' in _read(shown).replace("\\x{202e}", "\u202e")
    with pytest.raises(ValidationError, match="too long to be shown whole"):
        call("machine_state_save", **{**confirmed, "comment": comment + piece})
    assert door.calls == []
    with call_scope(CALL_ID, "conversation"):
        saved = call("machine_state_save", **confirmed)
    assert json.loads((states / f"{saved['id']}.json").read_text())["comment"] == comment


@pytest.mark.parametrize("piece", ["x", "'", "&", '"'])
def test_the_longest_name_is_read_in_full_and_stored_as_read(
    door: Door, session: Session, states: Path, piece: str
) -> None:
    name = _longest(piece)[:120]
    shown, confirmed = session.asked("machine_state_save", {**SAVE, "name": name})
    assert "[truncated]" not in shown
    assert f'named "{name}" with' in _read(shown)
    with pytest.raises(ValidationError, match="name"):
        call("machine_state_save", **{**confirmed, "name": name + piece})
    assert door.calls == []
    with call_scope(CALL_ID, "conversation"):
        saved = call("machine_state_save", **confirmed)
    assert json.loads((states / f"{saved['id']}.json").read_text())["name"] == name
    shown, confirmed = session.asked("machine_state_mark", {"name": name})
    assert "[truncated]" not in shown
    assert f'the machine state "{name}" as the reference' in _read(shown)
    with call_scope(CALL_ID, "conversation"):
        assert call("machine_state_mark", **confirmed)["id"] == saved["id"]


@pytest.mark.usefixtures("approved")
@pytest.mark.parametrize(
    "name", [" Morning", "Morning ", " " * 600 + "Evil", "x" * 121, "'" * 120, "Mor\nning", ""]
)
def test_a_name_that_would_not_be_stored_as_shown_is_refused(door: Door, name: str) -> None:
    for tool, arguments in (("machine_state_save", SAVE), ("machine_state_mark", MARK)):
        with pytest.raises(ValidationError, match="name"):
            call(tool, **{**arguments, "name": name})
    assert door.calls == []


@pytest.mark.usefixtures("approved")
@pytest.mark.parametrize("name", ["Mor\nning", "Morning\n", "Mor\x07ning", "Mor\x85ning"])
def test_a_name_of_more_than_one_line_is_refused_with_a_sentence(door: Door, name: str) -> None:
    for tool, arguments in (("machine_state_save", SAVE), ("machine_state_mark", MARK)):
        with pytest.raises(ValidationError) as refusal:
            call(tool, **{**arguments, "name": name})
        assert "a name is one line, without line breaks or control characters" in str(refusal.value)
        assert "pattern" not in str(refusal.value)
    assert door.calls == []


def test_no_character_takes_more_of_the_card_than_the_tools_count() -> None:
    assert tools.MAX_SHOWN_CHARS == render.MAX_VALUE_CHARS
    short = [
        char
        for char in map(chr, range(sys.maxunicode + 1))
        if len(render.escape_html(render.escape_control(char))) > tools.shown_chars(char)
    ]
    assert short == []


# --- saving and marking -------------------------------------------------------


@pytest.mark.usefixtures("approved")
def test_a_save_says_how_many_channels_it_holds_and_how_many_have_no_value(
    door: Door, live: Reader, past: Reader
) -> None:
    live.cells["TEST:VALVE"] = Cell(missing="no_answer")
    answer = call("machine_state_save", **SAVE)
    assert (answer["channel_count"], answer["missing_count"]) == (3, 1)
    assert (answer["source"], answer["comment"]) == ("live", "Before the shutdown")
    assert answer["links"] == {"panel": comparison_link(f"state:{answer['id']}", "now")}
    assert door.calls == [("POST", STATES_ROUTE), ("GET", STATE_ROUTE)]
    assert past.asked == []


@pytest.mark.usefixtures("door", "approved")
def test_a_save_of_a_past_time_reads_the_archiver(live: Reader) -> None:
    answer = call("machine_state_save", **{**SAVE, "at": EIGHT})
    assert (answer["source"], answer["at"]) == ("archive", EIGHT)
    assert live.asked == []


@pytest.mark.usefixtures("door", "approved")
def test_a_refused_save_gives_the_backends_sentence(states: Path) -> None:
    call("machine_state_save", **SAVE)
    refusal = refused("machine_state_save", **SAVE)
    assert refusal.reason == "backend_refused"
    assert refusal.message == "A saved state is already named 'Morning'"
    assert "`at`" in refused("machine_state_save", **{**SAVE, "name": "B", "at": "today"}).message
    assert len(files(states)) == 1


@pytest.mark.usefixtures("door", "approved")
def test_a_stored_save_that_cannot_be_read_again_is_not_reported_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "s1", "missing_count": 0})
        return httpx.Response(503, json={"detail": "The saved states cannot be read."})

    monkeypatch.setattr(tools, "TRANSPORT", httpx.MockTransport(answer))
    saved = call("machine_state_save", **SAVE)
    assert (saved["id"], saved["channel_count"]) == ("s1", None)


@pytest.mark.usefixtures("door", "approved")
def test_a_mark_finds_the_state_by_its_name() -> None:
    call("machine_state_save", **{**SAVE, "name": "Evening"})
    saved = call("machine_state_save", **SAVE)
    answer = call("machine_state_mark", **MARK)
    assert (answer["id"], answer["reference"]) == (saved["id"], True)
    assert (answer["channel_count"], answer["missing_count"]) == (3, 0)
    assert answer["links"] == {"panel": comparison_link("reference", "now")}
    listed = call("machine_state_list")["states"]
    assert [state["name"] for state in listed if state["reference"]] == ["Morning"]


@pytest.mark.usefixtures("approved")
def test_a_mark_of_an_unknown_name_marks_nothing(door: Door) -> None:
    refusal = refused("machine_state_mark", name="morning")
    assert refusal.reason == "unknown_state"
    assert "'morning'" in refusal.message
    assert ("POST", REFERENCE_ROUTE) not in door.calls


# --- reading ------------------------------------------------------------------


@pytest.mark.usefixtures("door", "approved")
def test_the_status_links_the_reference_when_there_is_one() -> None:
    status = call("machine_state_status")
    assert (status["available"], status["channel_count"]) == (True, 3)
    assert status["systems"] == ["Magnets", "Water"]
    assert "links" not in status
    call("machine_state_save", **SAVE)
    call("machine_state_mark", **MARK)
    status = call("machine_state_status")
    assert status["links"] == {"panel": comparison_link("reference", "now")}


@pytest.mark.usefixtures("door", "approved")
def test_the_list_is_newest_first_and_says_when_it_is_cut(states: Path) -> None:
    ids = [call("machine_state_save", **{**SAVE, "name": name})["id"] for name in ("A", "B", "C")]
    answer = call("machine_state_list", max_rows=2)
    assert [state["id"] for state in answer["states"]] == [ids[2], ids[1]]
    assert (answer["states_total"], answer["states_shown"]) == (3, 2)
    assert answer["states"][0]["links"] == {"panel": comparison_link(f"state:{ids[2]}", "now")}
    (states / f"{ids[2]}.json").write_text("not JSON")
    newest = call("machine_state_list")["states"][0]
    assert newest["unusable"]
    assert "links" not in newest


@pytest.mark.usefixtures("door", "approved")
def test_an_opened_state_shows_the_channels_asked_for() -> None:
    state_id = call("machine_state_save", **SAVE)["id"]
    whole = call("machine_state_open", state_id=state_id)
    values = {address: saved["cell"]["value"] for address, saved in whole["channels"].items()}
    assert values == NOW
    assert (whole["name"], whole["channel_count"], whole["rows_total"]) == ("Morning", 3, 3)
    assert whole["links"] == {"panel": comparison_link(f"state:{state_id}", "now")}

    cut = call("machine_state_open", state_id=state_id, max_rows=1)
    assert (list(cut["channels"]), cut["rows_total"], cut["rows_shown"]) == (["TEST:FIELD"], 3, 1)
    some = call("machine_state_open", state_id=state_id, systems=["Water"], channels=["TEST:LOOSE"])
    assert list(some["channels"]) == ["TEST:VALVE", "TEST:LOOSE"]
    assert (some["channel_count"], some["rows_total"], some["rows_shown"]) == (3, 2, 2)

    missing = refused("machine_state_open", state_id=state_id, channels=["TEST:OTHER"])
    assert missing.message == "The state holds no TEST:OTHER."
    assert refused("machine_state_open", state_id="none").reason == "backend_refused"


@pytest.mark.usefixtures("door", "approved")
def test_an_opened_state_names_its_channels_without_a_value(live: Reader) -> None:
    live.cells["TEST:VALVE"] = Cell(missing="no_answer")
    live.cells["TEST:LOOSE"] = Cell(missing="not_a_value")
    saved = call("machine_state_save", **SAVE)
    # A channel that only fails to answer now is none of the state's.
    live.cells["TEST:FIELD"] = Cell(missing="no_answer")
    asked = len(live.asked)
    answer = call("machine_state_open", state_id=saved["id"], only_missing=True)
    missing = {address: held["cell"]["missing"] for address, held in answer["channels"].items()}
    assert missing == {"TEST:VALVE": "no_answer"}
    assert answer["rows_total"] == answer["missing_count"] == 1
    assert len(live.asked) == asked
    of = {"state_id": saved["id"], "only_missing": True}
    assert call("machine_state_open", **of, systems=["Magnets"])["channels"] == {}


def _different(answer: dict[str, Any]) -> list[str]:
    return [row["channel"] for row in answer["rows"]["different"]]


@pytest.mark.usefixtures("door")
def test_a_comparison_answers_every_count_and_the_rows_that_differ() -> None:
    side = f"at:{EIGHT}"
    answer = call("machine_state_compare", a=side, b="now")
    assert _different(answer) == ["TEST:FIELD", "TEST:LOOSE"]
    assert list(answer["rows"]) == ["different"]
    counts = {group: count for group, count in answer["counts"].items() if count}
    assert counts == {"different": 2, "same": 1}
    assert len(answer["counts"]) == 9
    assert (answer["rows_total"], answer["rows_shown"]) == (2, 2)
    assert (answer["a"]["source"], answer["b"]["source"]) == ("archive", "live")
    assert answer["links"] == {"panel": comparison_link(side, "now", show="different")}
    [field, _] = answer["rows"]["different"]
    assert (field["a"]["value"], field["b"]["value"], field["change"]) == (2.0, 3.0, 1.0)


@pytest.mark.usefixtures("door")
def test_other_groups_are_shown_on_request_and_a_cut_is_stated(live: Reader) -> None:
    live.cells["TEST:LOOSE"] = Cell(missing="no_answer")
    asked = {"a": f"at:{EIGHT}", "b": "now", "groups": ["no_answer", "same", "different"]}
    answer = call("machine_state_compare", **asked)
    assert {group: len(rows) for group, rows in answer["rows"].items()} == {
        "no_answer": 1,
        "same": 1,
        "different": 1,
    }
    assert answer["links"]["panel"].endswith("&show=no_answer")
    cut = call("machine_state_compare", **asked, max_rows=2)
    assert [len(rows) for rows in cut["rows"].values()] == [1, 1, 0]
    assert (cut["rows_total"], cut["rows_shown"]) == (3, 2)
    assert cut["counts"] == answer["counts"]


@pytest.mark.usefixtures("door")
def test_a_comparison_narrows_to_systems_and_its_link_with_it() -> None:
    side = f"at:{EIGHT}"
    answer = call("machine_state_compare", a=side, b="now", systems=["Magnets", "Water"])
    assert answer["systems"] == ["Magnets", "Water"]
    assert _different(answer) == ["TEST:FIELD"]
    link = comparison_link(side, "now", systems=["Magnets", "Water"], show="different")
    assert answer["links"] == {"panel": link}
    assert "Gas" in refused("machine_state_compare", a=side, b="now", systems=["Gas"]).message


# --- refusals and silence -----------------------------------------------------


@pytest.mark.usefixtures("door")
def test_a_refusal_is_passed_on_in_the_backends_words(tree: Path, live: Reader) -> None:
    unmarked = refused("machine_state_compare", a="reference", b="now")
    assert unmarked.message == "no reference is marked; name a state or a time"
    record(tree, "standin")
    elsewhere = refused("machine_state_compare", a="reference", b="now")
    assert "for the real machine only" in elsewhere.message
    status = call("machine_state_status")
    assert (status["available"], status["reason"]) == (False, elsewhere.message)
    assert live.asked == []


@pytest.mark.usefixtures("door")
def test_the_backends_503_keeps_its_sentence_and_the_terminals_text_is_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for status, sent in ((503, {"json": {"detail": "No."}}), (403, {"text": "No."})):
        transport = httpx.MockTransport(lambda _, s=status, kw=sent: httpx.Response(s, **kw))
        monkeypatch.setattr(tools, "TRANSPORT", transport)
        assert refused("machine_state_list").message == "No."


@pytest.mark.usefixtures("door", "approved")
def test_a_redirect_is_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    call("machine_state_save", **SAVE)
    behind = tools.TRANSPORT
    assert behind is not None

    async def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(303)
        return await behind.handle_async_request(request)

    monkeypatch.setattr(tools, "TRANSPORT", httpx.MockTransport(answer))
    said = unreachable("machine_state_mark", **MARK)
    assert "answered 303: See Other." in said
    assert "It may have been done" in said


@pytest.mark.usefixtures("door", "approved")
def test_a_backend_that_does_not_answer_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def silent(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("")

    def gone(_: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Panel is not running")

    for handler, said in ((silent, "ReadTimeout"), (gone, "Panel is not running")):
        monkeypatch.setattr(tools, "TRANSPORT", httpx.MockTransport(handler))
        read = unreachable("machine_state_list")
        assert said in read
        assert "may have been done" not in read
        # The save may be stored: a second one would be another state.
        saved = unreachable("machine_state_save", **SAVE)
        assert said in saved
        assert "It may have been done: read machine_state_list before a retry." in saved
