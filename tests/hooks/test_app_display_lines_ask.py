"""Whether an application's ask was shown whole: the warning row and the ask state.

An application's prompt may be followed by up to 500 display lines, none of them
cut. A list that cannot be shown is left out and the prompt says so in a row of
the hook's own. Every ask of an application's tool that reaches a person is
``complete`` or ``warned``, on its stamp and on its record entry. These tests run
the real hook script as a subprocess, against a loopback stand-in for the web
terminal's panel route.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from osprey.interfaces._serving import run_app_server
from osprey_connectors_tests._harness import (
    pin_identity,
    state_dir_under,
    write_control_context,
    write_server_report,
)
from tests.hooks.conftest import ask_reason, hook_audit_records, import_hook

HOOK = "osprey_approval.py"
TOOL = "mcp__knob__set_knob"
CONFIRM_TOOL = "mcp__knob__share_knob"
FRAMEWORK_TOOL = "mcp__controls__channel_write"
FOOTER = "Review the operation above and approve to proceed."

ENTRY: dict[str, Any] = {
    "app": "knob",
    "panel_id": "knob",
    "state_path": "/api/state",
    "prompt": "Set {{ input.value }}",
    "display_lines_key": "lines",
    "bind": {},
    "require": {"all_of": ["approved_target"], "one_of": []},
    "errors": {"unreachable": "Open the panel.", "refused": "Ask again."},
}
CONFIRM_ENTRY: dict[str, Any] = {
    "app": "knob",
    "prompt": "Share {{ input.value }}",
    "bind": {},
    "errors": ENTRY["errors"],
}


@pytest.fixture(scope="module")
def _served() -> Iterator[tuple[int, dict[str, Any]]]:
    state: dict[str, Any] = {}
    app = FastAPI()

    @app.get("/panel/knob/api/state")
    def _state() -> JSONResponse:
        return JSONResponse(state)

    with run_app_server(app) as url:
        yield int(url.rsplit(":", 1)[1]), state


@pytest.fixture
def state(_served, monkeypatch) -> dict[str, Any]:
    """The application's state, one display line of it."""
    port, served = _served
    served.clear()
    served["lines"] = ["knob A: 1.0 -> 3.0"]
    monkeypatch.setenv("OSPREY_WEB_PORT", str(port))
    monkeypatch.setenv("OSPREY_PANEL_TOKEN", "panel-token-for-tests")
    return served


@pytest.fixture
def session(tmp_path, monkeypatch, make_config, hook_runner, state):  # noqa: ARG001 - state is served
    """One web chat on ``va``, its switch at ``asked``."""
    monkeypatch.setenv("OSPREY_WEB_UX", "chat")
    identity = pin_identity(monkeypatch)
    root = tmp_path / "agent_data"
    stamps = state_dir_under(root)
    stamps.mkdir(parents=True)
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))
    write_control_context(root, target="va", switch={"va": "on"})

    class _Session:
        who = identity

        @staticmethod
        def switch(position: str) -> None:
            write_control_context(root, target="va", switch={"va": position})

        @staticmethod
        def go_live(endpoint: str) -> None:
            """Move to ``live``, the target whose gateway the first row names."""
            write_control_context(root, target="live", switch={"live": "on"})
            report = {"live": {"label": "LIVE", "endpoint": endpoint}}
            write_server_report(root, os.getpid(), applied_target="live", targets=report)

        @staticmethod
        def run(value: Any = 3, *, tool=TOOL, mode: str | None = "default", app="knob", **entry):
            extra = {"hook_event_name": "PreToolUse", "tool_use_id": "toolu_1", "session_id": "c"}
            if mode is not None:
                extra["permission_mode"] = mode
            tool_input = {"value": value}
            if tool == FRAMEWORK_TOOL:
                tool_input = {"operations": [{"channel": "TEST:PV", "value": value}]}
            return hook_runner(
                HOOK,
                tool,
                tool_input,
                config_path=make_config(
                    {
                        "approval": {"enabled": True, "default_policy": "always"},
                        "control_system": {
                            "type": "epics",
                            "writes": "allowed",
                            "connector": {"epics": {}, "virtual_accelerator": {}},
                        },
                        "dispatch": {"denied_app_tools": []},
                    }
                ),
                cwd=Path(tmp_path),
                hook_config={
                    "server_prefixes": ["mcp__knob__", "mcp__controls__"],
                    "framework_prefixes": ["mcp__controls__"],
                    "approval_prefixes": ["mcp__knob__", "mcp__controls__"],
                    "write_tools": [TOOL, FRAMEWORK_TOOL],
                    "facility_write_tools": [TOOL],
                    "governed_tools": [TOOL],
                    "app_approvals": {TOOL: {**ENTRY, "app": app, **entry}},
                    "app_confirms": {CONFIRM_TOOL: {**CONFIRM_ENTRY, "app": app, **entry}},
                },
                hook_input_extra=extra,
                args=("--budget", "15"),
            )

        @staticmethod
        def ask_state() -> str | None:
            """The state on the ask's stamp, which its record entry must repeat."""
            (stamp,) = [json.loads(p.read_text()) for p in stamps.glob("approval_ask_*.json")]
            (entry,) = hook_audit_records(tmp_path, "hook_approval")
            assert entry["decision"] == "ask"
            detail = f"ask_state={stamp['ask_state']}" if "ask_state" in stamp else None
            assert entry.get("detail") == detail
            return stamp.get("ask_state")

        @staticmethod
        def stamped() -> dict[str, Any]:
            (stamp,) = [json.loads(p.read_text()) for p in stamps.glob("approval_ask_*.json")]
            return stamp

    return _Session


def _rows(result) -> list[str]:
    return ask_reason(result).split("\n")


def _lines(count: int) -> list[str]:
    return [f"M{i}: 1.0 -> 2.0" for i in range(count)]


# --- a list that is shown ---------------------------------------------------------


def test_144_lines_are_complete_in_the_web_chat(session, state):
    state["lines"] = _lines(144)

    rows = _rows(session.run())

    assert rows[2].startswith("LONG: 149 lines. ")
    assert rows[3:] == ["> Set 3", *(f"> {line}" for line in state["lines"]), FOOTER]
    assert session.ask_state() == "complete"


@pytest.mark.parametrize("surface", ["terminal", "", None])
def test_144_lines_are_warned_outside_the_web_chat(session, state, monkeypatch, surface):
    """A surface the hook does not know counts as a terminal."""
    if surface is None:
        monkeypatch.delenv("OSPREY_WEB_UX")
    else:
        monkeypatch.setenv("OSPREY_WEB_UX", surface)
    state["lines"] = _lines(144)

    rows = _rows(session.run())

    assert rows[2].startswith("LONG: 149 lines. ")
    assert rows[4:-1] == [f"> {line}" for line in state["lines"]]
    assert session.ask_state() == "warned"


def test_a_text_the_terminal_shows_whole_is_complete_there(session, monkeypatch):
    monkeypatch.setenv("OSPREY_WEB_UX", "terminal")

    assert not any(row.startswith("LONG:") for row in _rows(session.run()))
    assert session.ask_state() == "complete"


# --- a list that is not shown -----------------------------------------------------

_NOT_SHOWN = {
    "too-many": (_lines(501), "there are 501 display lines, over 500"),
    "too-long": (
        [*_lines(2), "a" * 201],
        "display line 3 is 201 characters once escaped, over 200",
    ),
}


def _warning(reason: str) -> str:
    return f"LIST NOT SHOWN: {reason}. Decline if you need the list to decide."


@pytest.mark.parametrize(("lines", "reason"), _NOT_SHOWN.values(), ids=_NOT_SHOWN)
def test_a_list_over_a_limit_is_left_out_and_the_ask_says_so(session, state, lines, reason):
    state["lines"] = lines

    rows = _rows(session.run())

    assert rows[1].startswith("Application: knob | Tool: set_knob | ")
    assert rows[2:] == [_warning(reason), "> Set 3", FOOTER]
    assert session.ask_state() == "warned"


def test_the_warning_stands_above_the_row_that_says_long(session, state):
    state["lines"] = _lines(501)

    rows = _rows(session.run(prompt="\n".join(["Set it", *_lines(20)])))

    assert rows[2] == _warning("there are 501 display lines, over 500")
    assert rows[3].startswith(f"LONG: {len(rows)} lines. ")
    assert rows[4] == "> Set it"


def test_application_text_that_imitates_the_warning_is_marked(session, state):
    imitated = _warning("there are 501 display lines, over 500")
    state["lines"] = [imitated]

    rows = _rows(session.run(prompt=imitated))

    assert rows[2:] == [f"> {imitated}", f"> {imitated}", FOOTER]
    assert session.ask_state() == "complete"


@pytest.mark.parametrize("lines", [None, "M1", [["M1"]], [*_lines(501), {"M1": 1}]])
def test_a_malformed_list_is_refused_and_not_warned_about(session, state, lines):
    state["lines"] = lines

    output = session.run()["hookSpecificOutput"]

    assert output["permissionDecision"] == "deny"
    assert "the prompt cannot be rendered" in output["permissionDecisionReason"]


def test_a_confirm_tool_with_a_display_lines_key_is_refused(session):
    """`app.yml` has no such key for one; it can only stand in an edited build."""
    output = session.run(tool=CONFIRM_TOOL, display_lines_key="lines")["hookSpecificOutput"]

    assert output["permissionDecision"] == "deny"
    assert "the prompt cannot be rendered" in output["permissionDecisionReason"]


# --- a part OSPREY cut -------------------------------------------------------------


@pytest.mark.parametrize("tool", [TOOL, CONFIRM_TOOL], ids=["approval", "confirm"])
@pytest.mark.parametrize(
    "call",
    [{"value": "v" * 501}, {"app": "k" * 120}],
    ids=["value", "application-name"],
)
def test_a_cut_part_makes_the_ask_warned(session, tool, call):
    """The cut is visible in the text, so no row is added for it."""
    rows = _rows(session.run(tool=tool, **call))

    assert not any(row.startswith("LIST NOT SHOWN") for row in rows)
    assert session.ask_state() == "warned"


@pytest.mark.parametrize(("length", "expected"), [(20, "complete"), (120, "warned")])
@pytest.mark.parametrize("tool", [TOOL, CONFIRM_TOOL], ids=["approval", "confirm"])
def test_a_cut_target_line_makes_the_ask_warned(session, tool, length, expected):
    session.go_live("g" * length)

    first = _rows(session.run(tool=tool))[0]

    assert " | Target: " in first
    assert first.endswith("…") is (expected == "warned")
    assert session.ask_state() == expected


@pytest.mark.parametrize("tool", [TOOL, CONFIRM_TOOL], ids=["approval", "confirm"])
def test_an_ellipsis_of_the_applications_own_is_no_cut(session, tool):
    session.run("wait… (truncated)", tool=tool, app="knob…")

    assert session.ask_state() == "complete"


@pytest.mark.parametrize(
    ("value", "expected"), [(3, "complete"), ("v" * 501, "warned")], ids=["complete", "warned"]
)
@pytest.mark.parametrize("tool", [TOOL, CONFIRM_TOOL], ids=["approval", "confirm"])
def test_an_ask_in_auto_mode_has_a_state(session, tool, value, expected):
    ask_reason(session.run(value, tool=tool, mode="auto"))

    assert session.ask_state() == expected


# --- asks without a state -----------------------------------------------------------


@pytest.mark.parametrize("mode", ["acceptEdits", "bypassPermissions", "dontAsk", None])
def test_a_mode_in_which_nobody_is_known_to_be_asked_has_no_state(session, mode):
    ask_reason(session.run(mode=mode))

    assert session.ask_state() is None


def test_a_dispatch_run_has_no_state(session, monkeypatch):
    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")
    monkeypatch.setenv("OSPREY_CONTROL_OWNER", session.who)

    ask_reason(session.run(state_path=None, display_lines_key=None))

    assert session.ask_state() is None


def test_ospreys_own_prompt_has_no_state(session):
    ask_reason(session.run(tool=FRAMEWORK_TOOL))

    assert session.ask_state() is None


@pytest.mark.parametrize("lines", [lines for lines, _ in _NOT_SHOWN.values()], ids=_NOT_SHOWN)
def test_at_allowed_the_call_runs_without_a_state(session, state, lines):
    session.switch("allowed")
    state["lines"] = lines

    result = session.run()

    assert result["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert session.stamped()["position"] == "allowed"
    assert "ask_state" not in session.stamped()


# --- an error in the text -------------------------------------------------------------


def _app_call(approval, tool: str) -> None:
    hook_input = {"tool_name": tool, "permission_mode": "default"}
    entry = {**ENTRY, "state_path": None, "display_lines_key": None, "require": {}}
    if tool == TOOL:
        approval._app_approval(hook_input, tool, "set_knob", {"value": 3}, {}, entry)
    else:
        approval._app_confirm(hook_input, tool, {"value": 3}, CONFIRM_ENTRY)


@pytest.fixture
def in_process(monkeypatch, capsys):
    """The hook module, with the calls it records, and a reader of its answer."""
    approval = import_hook("osprey_approval")
    recorded: list[str] = []
    monkeypatch.setattr(approval, "is_governed", lambda _name: True)
    monkeypatch.setattr(
        approval, "emit_audit", lambda *_args, decision, **_kwargs: recorded.append(decision)
    )

    def answer(tool: str) -> dict[str, Any]:
        with pytest.raises(SystemExit):
            _app_call(approval, tool)
        return json.loads(capsys.readouterr().out)["hookSpecificOutput"]

    return approval, recorded, answer


@pytest.mark.usefixtures("session")
@pytest.mark.parametrize(
    ("tool", "position"),
    [(TOOL, "asked"), (TOOL, "allowed"), (CONFIRM_TOOL, "asked")],
    ids=["asked", "allowed", "confirm"],
)
def test_an_error_in_the_text_refuses_the_call(in_process, monkeypatch, tool, position):
    approval, recorded, answer = in_process

    def fail(*_args, **_kwargs):
        raise RuntimeError("no text")

    monkeypatch.setattr(approval, "approval_text", fail)
    monkeypatch.setattr(approval, "_governed_position", lambda *_args: position)

    output = answer(tool)

    assert output["permissionDecision"] == "deny"
    assert output["permissionDecisionReason"].endswith("Ask again.")
    assert recorded == ["refused"]


@pytest.mark.usefixtures("session")
@pytest.mark.parametrize("tool", [TOOL, CONFIRM_TOOL], ids=["approval", "confirm"])
def test_a_failed_record_entry_never_stops_the_prompt(in_process, monkeypatch, tool):
    approval, _recorded, answer = in_process

    def fail(*_args, **_kwargs):
        raise OSError("no spool")

    monkeypatch.setattr(approval, "emit_audit", fail)

    assert answer(tool)["permissionDecision"] == "ask"
