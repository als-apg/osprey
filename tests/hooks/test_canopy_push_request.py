"""A CANOPY push a person confirmed files its Publish request (D21).

Where Requests are on and a person is behind the login, the render declares a
framework confirm for ``mcp__canopy__request_push``: the approval hook puts
every push to a person, with a prompt naming the panel and no tracker: filing
posts nothing to one.
After a confirmed push the hook step ``osprey_canopy_request.py`` files a
Publish request through the login's spool with the hooks' own emitter, the
push id as subject key and the panel as fact. With Requests off neither the
declaration nor the step exists.

Both hooks run as subprocesses, the way Claude Code runs them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from osprey.agent_record import contract as c
from osprey.cli.templates.claude_code import (
    CANOPY_REQUEST_CTX_KEY,
    CANOPY_REQUEST_SCRIPT,
    canopy_request_rule,
    canopy_request_step_on,
    config_derived_context,
)
from osprey.registry.mcp import CANOPY_PUSH_TOOL_FULL_NAME, canopy_push_confirm
from osprey.requests import filing
from osprey.requests import state as st
from osprey_connectors_tests._harness import pin_identity, state_dir_under, write_control_context
from tests.hooks.conftest import ask_reason

STEP = CANOPY_REQUEST_SCRIPT
TOOL = CANOPY_PUSH_TOOL_FULL_NAME
RID = "0123456789abcdef"
TOOL_USE_ID = "toolu_push_1"

#: A deployment that declares the confirm: Requests on, a login wall in front.
OFFERED: dict[str, Any] = {
    "modules": {"web_terminals": {"enabled": True, "auth": {"method": "password"}}},
}
TRACKER = "https://gitlab.example.org/controls/requests"
#: Requests on with a tracker configured: still no tracker in any prompt.
WITH_TRACKER: dict[str, Any] = {
    **OFFERED,
    "requests": {"tracker": {"url": TRACKER, "token_env": "REQUESTS_TRACKER_TOKEN"}},
}

INPUT: dict[str, Any] = {
    "id": "rf/view",
    "target_dir": "sr/rf",
    "note": "RF overview, used every shift",
}
#: What CANOPY answers a push it filed.
FILED = {"rid": RID, "files": 3, "target_dir": "sr/rf"}


def _entry(config: dict[str, Any] | None = None) -> dict[str, Any]:
    return canopy_push_confirm(config or OFFERED)[TOOL]


# ---------------------------------------------------------------------------
# The step's spool
# ---------------------------------------------------------------------------


@pytest.fixture
def spool(tmp_path, monkeypatch) -> Path:
    """The login's spool directory, named to the hook as a launcher names it."""
    directory = tmp_path / "spool" / "alice"
    monkeypatch.setenv(c.SPOOL_DIR_ENV, str(directory))
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.delenv("OSPREY_DISPATCH_RUN", raising=False)
    return directory


def _lines(directory: Path, kind: str = c.KIND_REQUEST) -> list[dict[str, Any]]:
    """Every spool line of *kind* in *directory*'s sealed segments."""
    found: list[dict[str, Any]] = []
    if not directory.is_dir():
        return found
    for path in sorted(directory.glob(f"*{c.SEALED_SUFFIX}")):
        for raw in path.read_bytes().splitlines():
            if raw.strip():
                line = json.loads(raw)
                if line.get("kind") == kind:
                    found.append(line)
    return found


def _step(
    hook_runner,
    *,
    tool_input: dict[str, Any] | None = None,
    response: Any = FILED,
    mode: str | None = "default",
    event: str = "PostToolUse",
    tool: str = TOOL,
    confirms: dict[str, Any] | None = None,
):
    extra: dict[str, Any] = {
        "hook_event_name": event,
        "tool_use_id": TOOL_USE_ID,
        "session_id": "conv-1",
    }
    if mode is not None:
        extra["permission_mode"] = mode
    return hook_runner(
        STEP,
        tool,
        dict(INPUT if tool_input is None else tool_input),
        tool_response=response,
        hook_input_extra=extra,
        hook_config={"app_confirms": {TOOL: _entry()} if confirms is None else confirms},
    )


# ---------------------------------------------------------------------------
# The hook step
# ---------------------------------------------------------------------------


def test_a_confirmed_push_files_one_publish_request(hook_runner, spool):
    assert _step(hook_runner) is None  # a step, never a decision

    [line] = _lines(spool)
    assert line["body"] == {
        "event": "filed",
        "kind": st.KIND_PUBLISH,
        "title": "Panel: rf/view",
        "text": "RF overview, used every shift",
        "origin": "canopy",
        "facts": {"panel": "rf/view"},
        "subject_key": RID,
    }
    assert line["tool_use_id"] == TOOL_USE_ID
    assert line["session_id"] == "conv-1"


def test_the_hook_line_is_the_line_filing_writes(hook_runner, spool, tmp_path):
    """The hooks import nothing from the framework, so the two writers are pinned."""
    _step(hook_runner)
    [hooked] = _lines(spool)

    framework = tmp_path / "spool-framework" / "alice"
    request_id = filing.file(
        st.KIND_PUBLISH,
        "Panel: rf/view",
        "RF overview, used every shift",
        origin="canopy",
        facts={"panel": "rf/view"},
        subject_key=RID,
        target=filing.Target(spool_dir=framework),
    )
    [filed] = _lines(framework)

    assert hooked["kind"] == filed["kind"] == c.KIND_REQUEST
    assert hooked["body"] == filed["body"]
    # Both parse as the record reads a spool line, and both ids name the sender.
    parsed = c.parse_spool_line(json.dumps(hooked).encode())
    assert parsed.kind == c.KIND_REQUEST
    assert request_id == c.spool_key("alice", filed["entry_id"])
    assert c.spool_key(spool.name, hooked["entry_id"]) == f"sp:alice:{hooked['entry_id']}"


@pytest.mark.parametrize(
    "response",
    [
        [{"type": "text", "text": json.dumps(FILED)}],
        {"content": [{"type": "text", "text": json.dumps(FILED)}]},
        {"structuredContent": FILED, "content": []},
        json.dumps(FILED),
    ],
    ids=["content-blocks", "content-mapping", "structured", "text"],
)
def test_every_result_shape_the_harness_hands_over_is_read(hook_runner, spool, response):
    _step(hook_runner, response=response)
    assert [line["body"]["subject_key"] for line in _lines(spool)] == [RID]


@pytest.mark.parametrize("mode", ["bypassPermissions", "acceptEdits", "dontAsk", "plan", None])
def test_a_push_no_person_was_asked_about_files_nothing(hook_runner, spool, mode):
    _step(hook_runner, mode=mode)
    assert _lines(spool) == []


def test_a_push_in_a_dispatch_job_files_nothing(hook_runner, spool, monkeypatch):
    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")
    _step(hook_runner)
    assert _lines(spool) == []


def test_without_the_confirm_declaration_a_push_files_nothing(hook_runner, spool):
    """Requests off: the render declares no confirm, so no push was confirmed."""
    _step(hook_runner, confirms={})
    assert _lines(spool) == []


@pytest.mark.parametrize(
    "response",
    [
        {"refused": True, "reason": "push_queue_full", "message": "8 requests wait"},
        {"rid": "not-a-push-id"},
        {"files": 3},
        "the push failed",
        None,
    ],
    ids=["refused", "malformed-rid", "no-rid", "prose", "no-result"],
)
def test_a_push_that_filed_nothing_files_no_request(hook_runner, spool, response):
    _step(hook_runner, response=response)
    assert _lines(spool) == []


def test_a_push_without_a_panel_files_nothing(hook_runner, spool):
    _step(hook_runner, tool_input={"target_dir": "sr/rf"})
    assert _lines(spool) == []


@pytest.mark.parametrize(
    ("event", "tool"),
    [("PreToolUse", TOOL), ("PostToolUseFailure", TOOL), ("PostToolUse", "mcp__canopy__check")],
)
def test_only_a_push_that_ran_is_considered(hook_runner, spool, event, tool):
    _step(hook_runner, event=event, tool=tool)
    assert _lines(spool) == []


def test_a_push_without_a_note_files_an_empty_text(hook_runner, spool):
    _step(hook_runner, tool_input={"id": "rf/view", "target_dir": "sr/rf"})
    [line] = _lines(spool)
    assert line["body"]["text"] == ""


def test_with_the_record_off_the_step_writes_nothing_and_succeeds(hook_runner, spool, monkeypatch):
    monkeypatch.setenv(c.RECORD_OFF_ENV, c.RECORD_OFF_VALUE)
    assert _step(hook_runner) is None
    assert _lines(spool) == []


# ---------------------------------------------------------------------------
# The render: the declaration and the step exist together, or neither
# ---------------------------------------------------------------------------


def test_the_render_declares_the_push_confirm_where_requests_are_on(tmp_path):
    entry = config_derived_context(OFFERED, tmp_path)["app_confirms"][TOOL]

    assert entry["app"] == "canopy"
    assert entry["bind"] == {}
    assert "builder" not in entry
    assert "{{ input.id }}" in entry["prompt"]
    assert not [key for key in entry if "tracker" in key]
    assert "posted to" not in entry["prompt"]


@pytest.mark.parametrize("config", [OFFERED, WITH_TRACKER], ids=["no-tracker", "tracker"])
def test_the_prompt_names_no_tracker_in_any_configuration(config):
    entry = _entry(config)
    assert not [key for key in entry if "tracker" in key]
    assert "tracker" not in entry["prompt"].lower()
    assert "gitlab.example.org" not in entry["prompt"]


@pytest.mark.parametrize(
    "config",
    [
        {**OFFERED, "requests": {"enabled": False}},
        {"modules": {"web_terminals": {"enabled": True, "auth": {"method": "none"}}}},
    ],
    ids=["requests-off", "no-person"],
)
def test_no_push_confirm_where_requests_are_off(tmp_path, config):
    assert canopy_push_confirm(config) == {}
    ctx = config_derived_context(config, tmp_path)
    assert TOOL not in ctx["app_confirms"]
    ctx["wired_servers"] = [_canopy_server()]
    assert canopy_request_step_on(ctx) is False


def _canopy_server(*, enabled: bool = True, approval: bool = True) -> dict[str, Any]:
    command = 'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_approval.py" --budget 5'
    return {
        "name": "canopy",
        "enabled": enabled,
        "hooks_pre": [
            {
                "matcher": TOOL,
                "hooks": [{"type": "command", "command": command, "timeout": 5}]
                if approval
                else [],
            }
        ],
    }


def test_the_step_is_wired_where_the_confirm_gates_a_wired_push(tmp_path):
    ctx = config_derived_context(OFFERED, tmp_path)
    ctx["wired_servers"] = [_canopy_server()]
    assert canopy_request_step_on(ctx) is True

    rule = canopy_request_rule()
    assert rule["matcher"] == TOOL
    [hook] = rule["hooks"]
    assert hook["command"].endswith(f'/.claude/hooks/{STEP}"')
    assert (
        Path(__file__).parents[2] / "src/osprey/templates/claude_code/claude/hooks" / STEP
    ).is_file()


@pytest.mark.parametrize(
    "server",
    [None, {"enabled": False}, {"approval": False}],
    ids=["no-canopy-server", "canopy-disabled", "push-not-gated"],
)
def test_no_step_without_a_wired_push_the_approval_hook_gates(tmp_path, server):
    ctx = config_derived_context(OFFERED, tmp_path)
    ctx["wired_servers"] = [] if server is None else [_canopy_server(**server)]
    assert canopy_request_step_on(ctx) is False


def test_the_step_ships_and_is_wired_only_with_the_confirm():
    """The copy step ships the script exactly when the ctx carries the step."""
    from osprey.cli.templates import claude_code

    assert claude_code._CANOPY_REQUEST_OUTPUT == f".claude/hooks/{STEP}"
    assert CANOPY_REQUEST_CTX_KEY == "canopy_request_step"


# ---------------------------------------------------------------------------
# The approval hook puts the push to a person
# ---------------------------------------------------------------------------


@pytest.fixture
def deployment(tmp_path, monkeypatch, make_config):
    """A session whose state directory the approval hook's stamps land in."""
    pin_identity(monkeypatch)
    root = tmp_path / "agent_data"
    state = state_dir_under(root)
    state.mkdir(parents=True)
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))
    monkeypatch.delenv("OSPREY_DISPATCH_RUN", raising=False)
    write_control_context(root, target="va", switch={"va": "off"})

    class _Deployment:
        record_root = root

        @staticmethod
        def config() -> Path:
            return make_config({"control_system": {"writes": "never"}})

    return _Deployment


def _ask(hook_runner, deployment, *, entry=None, mode="default"):
    extra = {"hook_event_name": "PreToolUse", "tool_use_id": TOOL_USE_ID, "session_id": "conv"}
    if mode is not None:
        extra["permission_mode"] = mode
    return hook_runner(
        "osprey_approval.py",
        TOOL,
        dict(INPUT),
        config_path=deployment.config(),
        cwd=deployment.record_root.parent,
        hook_config={
            "server_prefixes": ["mcp__canopy__"],
            "approval_prefixes": ["mcp__canopy__"],
            "write_tools": [],
            "facility_write_tools": [],
            "governed_tools": [],
            "app_approvals": {},
            "app_confirms": {TOOL: entry or _entry()},
        },
        hook_input_extra=extra,
    )


def test_the_approval_hook_asks_with_the_panel_and_no_tracker(hook_runner, deployment):
    entry = _entry(WITH_TRACKER)
    result = _ask(hook_runner, deployment, entry=entry)

    reason = ask_reason(result)
    assert "Share the panel rf/view with every login." in reason
    assert "Library directory: sr/rf" in reason
    assert "tracker" not in reason.lower()
    assert "gitlab.example.org" not in reason
    # No approved field is added: CANOPY runs with exactly the input shown.
    updated = result["hookSpecificOutput"].get("updatedInput")
    assert updated in (None, INPUT)


@pytest.mark.parametrize("mode", ["bypassPermissions", "acceptEdits"])
def test_the_approval_hook_refuses_a_push_no_person_can_be_asked_about(
    hook_runner, deployment, mode
):
    result = _ask(hook_runner, deployment, mode=mode)
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
