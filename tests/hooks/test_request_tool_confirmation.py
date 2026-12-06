"""A person confirms every call of the agent's request filing tool (D20).

The render declares a framework confirm for ``mcp__osprey_workspace__request_file``
in ``hook_config.json``'s ``app_confirms``. The approval hook builds that prompt
itself (kind, title, text, subject, one line per fact, no tracker and no
application header), binds the call to its whole input, and puts it to a person
whatever the approval section, a session allow or a per-tool skip says; it
refuses the call in a dispatch job and in a session that shows no prompt. The
tool recomputes the digest over the input it received and files nothing
without a person's stamp for exactly that input.

The hook runs as a subprocess, the way Claude Code runs it; the tool is called
directly with the input the hook handed back and the stamp it filed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastmcp.exceptions import ToolError

from osprey.agent_record import contract as c
from osprey.audit.call import call_scope
from osprey.mcp_server.workspace.tools import request_file as tool
from osprey.registry.mcp import (
    REQUEST_CONFIRM_FIELD,
    REQUEST_CONFIRM_OVER,
    REQUEST_TOOL_FULL_NAME,
    request_tool_confirm,
)
from osprey.requests import state as st
from osprey.requests import submit
from osprey_connectors_tests._harness import pin_identity, state_dir_under, write_control_context
from tests._approval_stamp_fixture import ApprovalStamps, use_stamp_dir
from tests.hooks.conftest import ask_reason, hook_audit_records, import_hook
from tests.requests.test_submit import ALICE, FoldRecord, spool_lines

HOOK = "osprey_approval.py"
TOOL = REQUEST_TOOL_FULL_NAME
TOOL_USE_ID = "toolu_request_1"

#: A deployment that offers the tool: Requests on, a login wall in front of the terminals.
OFFERED: dict[str, Any] = {
    "modules": {"web_terminals": {"enabled": True, "auth": {"method": "password"}}},
}
TRACKER = "https://gitlab.example.org/controls/requests"
#: Requests on with a tracker configured: filing still posts nothing to it.
WITH_TRACKER: dict[str, Any] = {
    **OFFERED,
    "requests": {"tracker": {"url": TRACKER, "token_env": "REQUESTS_TRACKER_TOKEN"}},
}

INPUT: dict[str, Any] = {
    "kind": st.KIND_MACHINE_DATA,
    "title": "Widen the HCM01 limit to 14 A",
    "text": "The orbit correction needs 13.2 A on SR01C:HCM1.",
    "subject_key": "SR01C:HCM1:Current",
    "facts": {"channel": "SR01C:HCM1:Current", "requested": 13.2, "limit": 12, "urgent": True},
}


def _render() -> Any:
    return import_hook("osprey_prompt_render")


def _entry(config: dict[str, Any] | None = None) -> dict[str, Any]:
    return request_tool_confirm(config or OFFERED)[TOOL]


def _hook_config(entry: Any, **extra: Any) -> dict[str, Any]:
    """The workspace server's approval rule, as the registry renders it."""
    return {
        "server_prefixes": ["mcp__osprey_workspace__"],
        "approval_prefixes": ["mcp__osprey_workspace__"],
        "write_tools": [],
        "facility_write_tools": [],
        "governed_tools": [],
        "app_approvals": {},
        "app_confirms": {TOOL: entry},
        **extra,
    }


@pytest.fixture
def deployment(tmp_path, monkeypatch, make_config):
    """A session whose state directory the hook's stamps land in."""
    pin_identity(monkeypatch)
    root = tmp_path / "agent_data"
    state = state_dir_under(root)
    state.mkdir(parents=True)
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))
    write_control_context(root, target="va", switch={"va": "off"})

    class _Deployment:
        record_root = root
        state_dir = state

        @staticmethod
        def config(**sections: Any) -> Path:
            return make_config({"control_system": {"writes": "never"}, **sections})

        @staticmethod
        def stamps() -> list[dict]:
            return [json.loads(p.read_text()) for p in sorted(state.glob("approval_ask_*.json"))]

    return _Deployment


def _run(
    hook_runner,
    deployment,
    tool_input=None,
    *,
    config=None,
    entry=None,
    mode="default",
    hook_config_extra=None,
):
    extra = {"hook_event_name": "PreToolUse", "tool_use_id": TOOL_USE_ID, "session_id": "conv"}
    if mode is not None:
        extra["permission_mode"] = mode
    return hook_runner(
        HOOK,
        TOOL,
        dict(INPUT if tool_input is None else tool_input),
        config_path=config or deployment.config(),
        cwd=deployment.record_root.parent,
        hook_config=_hook_config(entry or _entry(), **(hook_config_extra or {})),
        hook_input_extra=extra,
    )


def _deny_reason(result) -> str:
    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "deny"
    return output["permissionDecisionReason"]


# ---------------------------------------------------------------------------
# The render declares the confirm
# ---------------------------------------------------------------------------


def test_the_render_declares_a_framework_confirm_for_the_tool(tmp_path):
    from osprey.cli.templates.claude_code import config_derived_context

    confirms = config_derived_context(OFFERED, tmp_path)["app_confirms"]

    entry = confirms[TOOL]
    assert entry["builder"] == "request"
    assert "prompt" not in entry
    assert st.KIND_NOTICE not in entry["kinds"]
    assert set(entry["kinds"]) == set(tool.AGENT_KINDS)
    assert entry["bind"] == {
        "input_digests": [{"field": REQUEST_CONFIRM_FIELD, "over": list(REQUEST_CONFIRM_OVER)}]
    }
    assert not [key for key in entry if "tracker" in key]


def test_the_declaration_names_no_tracker_when_one_is_configured():
    assert not [key for key in _entry(WITH_TRACKER) if "tracker" in key]


@pytest.mark.parametrize(
    "config",
    [
        {**OFFERED, "requests": {"enabled": False}},
        {"modules": {"web_terminals": {"enabled": True, "auth": {"method": "none"}}}},
    ],
    ids=["requests-off", "no-person"],
)
def test_no_confirm_is_declared_where_the_tool_is_not_offered(tmp_path, config):
    from osprey.cli.templates.claude_code import config_derived_context

    assert request_tool_confirm(config) == {}
    assert TOOL not in config_derived_context(config, tmp_path)["app_confirms"]


def test_the_tool_binds_the_fields_the_declaration_binds():
    assert tool.CONFIRM_FIELD == REQUEST_CONFIRM_FIELD
    assert tool.CONFIRM_OVER == REQUEST_CONFIRM_OVER
    assert REQUEST_CONFIRM_OVER == _render().REQUEST_FIELDS


# ---------------------------------------------------------------------------
# The prompt's limits and the tool's caps
# ---------------------------------------------------------------------------


def test_the_tools_caps_are_the_prompts_limits_over_the_widest_escape():
    render = _render()
    caps = render.REQUEST_INPUT_CAPS

    assert (tool.MAX_TITLE, tool.MAX_TEXT, tool.MAX_SUBJECT_KEY) == (
        caps["title"],
        caps["text"],
        caps["subject_key"],
    )
    assert (tool.MAX_FACT_NAME, tool.MAX_FACT_VALUE) == (caps["fact_name"], caps["fact_value"])
    assert tool.MAX_FACTS == render.REQUEST_MAX_FACTS
    for field, limit in render.REQUEST_PROMPT_LIMITS.items():
        assert caps[field] * render.MAX_ESCAPE_EXPANSION <= limit


def test_no_character_escapes_wider_than_the_stated_expansion():
    render = _render()
    widest = max(
        len(render.escape_html(render.escape_control(chr(point))))
        for point in range(0x110000)
        if not 0xD800 <= point < 0xE000
    )
    assert widest == render.MAX_ESCAPE_EXPANSION


def test_input_at_every_cap_in_the_widest_escape_is_shown_whole():
    render = _render()
    caps = render.REQUEST_INPUT_CAPS
    wide = "\U0010fffd"  # unassigned: escapes to its eight-character token
    request = render.request_confirm_input(
        {
            "kind": st.KIND_ACCESS,
            "title": wide * caps["title"],
            "text": wide * caps["text"],
            "subject_key": wide * caps["subject_key"],
            "facts": {
                f"f{i:0{caps['fact_name'] - 1}d}": wide * caps["fact_value"]
                for i in range(render.REQUEST_MAX_FACTS)
            },
        },
        tool.AGENT_KINDS,
    )

    prompt = render.render_request_prompt(request)

    token = render.escape_control(wide)
    assert len(token) == render.MAX_ESCAPE_EXPANSION
    assert f"Title: {token * caps['title']}\n" in prompt
    assert f"Text: {token * caps['text']}\n" in prompt
    fact_lines = [line for line in prompt.splitlines() if line.startswith("  f")]
    assert len(fact_lines) == render.REQUEST_MAX_FACTS
    assert all(line.endswith(f": {token * caps['fact_value']}") for line in fact_lines)
    assert render.TRUNCATION_MARK not in prompt


def test_the_write_access_subject_shows_in_words_and_others_as_written() -> None:
    render = _render()

    def prompt(subject: str) -> str:
        request = render.request_confirm_input(
            {"kind": "access", "title": "Write access for this login", "subject_key": subject},
            tool.AGENT_KINDS,
        )
        return render.render_request_prompt(request)

    assert "Subject: Write access\n" in prompt(st.SUBJECT_WRITE_ACCESS)
    assert st.SUBJECT_WRITE_ACCESS not in prompt(st.SUBJECT_WRITE_ACCESS)
    # The server titles write access by the login: the call's title is not shown.
    assert "Title:" not in prompt(st.SUBJECT_WRITE_ACCESS)
    assert "Title: Write access for this login\n" in prompt("SR01C:HCM1:Current")
    assert "Subject: SR01C:HCM1:Current\n" in prompt("SR01C:HCM1:Current")


def test_a_write_access_call_without_a_title_is_confirmable() -> None:
    render = _render()
    request = render.request_confirm_input(
        {"kind": "access", "subject_key": st.SUBJECT_WRITE_ACCESS}, tool.AGENT_KINDS
    )
    assert request["title"] == ""
    assert "Subject: Write access" in render.render_request_prompt(request)


# ---------------------------------------------------------------------------
# The ask
# ---------------------------------------------------------------------------


def test_the_prompt_lists_every_field_one_fact_per_line_and_no_application_header(
    hook_runner, deployment
):
    reason = ask_reason(_run(hook_runner, deployment))

    assert "Kind: machine_data" in reason
    assert "Title: Widen the HCM01 limit to 14 A" in reason
    assert "Text: The orbit correction needs 13.2 A on SR01C:HCM1." in reason
    assert "Subject: SR01C:HCM1:Current" in reason
    for line in (
        "  channel: SR01C:HCM1:Current",
        "  requested: 13.2",
        "  limit: 12",
        "  urgent: true",
    ):
        assert f"\n{line}\n" in f"{reason}\n"
    assert "Application:" not in reason
    assert "Tool:" not in reason
    assert "acts outside the control system" not in reason


@pytest.mark.parametrize("config", [OFFERED, WITH_TRACKER], ids=["no-tracker", "tracker"])
def test_the_prompt_names_no_tracker_in_any_configuration(hook_runner, deployment, config):
    reason = ask_reason(_run(hook_runner, deployment, entry=_entry(config)))
    assert "tracker" not in reason.lower()
    assert "gitlab.example.org" not in reason


def test_a_value_that_could_forge_a_line_is_shown_escaped(hook_runner, deployment):
    forged = {**INPUT, "title": "Ok\nKind: access", "facts": {"note": "a‮b"}}

    reason = ask_reason(_run(hook_runner, deployment, forged))

    assert "Title: Ok\\x0aKind: access" in reason
    assert "  note: a\\x202eb" in reason
    assert "\nKind: access" not in reason


def test_the_call_is_bound_to_its_whole_input_with_defaults_filled(hook_runner, deployment):
    sent = {"kind": st.KIND_ACCESS, "title": "Bluesky panel for login bob"}

    result = _run(hook_runner, deployment, sent)

    whole = {**sent, "text": "", "subject_key": None, "facts": None}
    digest = _render().input_digest(whole, REQUEST_CONFIRM_OVER)
    assert result["hookSpecificOutput"]["updatedInput"] == {
        **whole,
        REQUEST_CONFIRM_FIELD: digest,
    }
    (stamp,) = deployment.stamps()
    assert stamp["tool"] == TOOL
    assert stamp["approver"] == "human"
    assert stamp["permission_mode"] == "default"
    assert "position" not in stamp
    assert stamp[REQUEST_CONFIRM_FIELD] == digest


def test_a_digest_the_agent_sends_is_replaced(hook_runner, deployment):
    result = _run(hook_runner, deployment, {**INPUT, REQUEST_CONFIRM_FIELD: "f" * 64})

    expected = _render().input_digest(INPUT, REQUEST_CONFIRM_OVER)
    assert result["hookSpecificOutput"]["updatedInput"][REQUEST_CONFIRM_FIELD] == expected


@pytest.mark.parametrize(
    ("sections", "hook_extra"),
    [
        ({"approval": {"enabled": False}}, None),
        ({"approval": {"enabled": True, "tools": {"request_file": "skip"}}}, None),
        ({"approval": {"enabled": True, "tools": {TOOL: "skip"}}}, None),
        ({"approval": {"enabled": True, "default_policy": "skip"}}, None),
        (
            {"approval": {"enabled": False}},
            {"session_ask_groups": [{"label": "Workspace", "tools": [TOOL]}]},
        ),
    ],
    ids=["approvals-off", "tool-skip", "full-name-skip", "default-skip", "session-allow"],
)
def test_no_setting_turns_the_question_off(hook_runner, deployment, sections, hook_extra):
    result = _run(
        hook_runner,
        deployment,
        config=deployment.config(**sections),
        hook_config_extra=hook_extra,
    )

    ask_reason(result)
    assert deployment.stamps()[0]["approver"] == "human"


def test_the_question_is_filed_in_the_agent_record(hook_runner, deployment, tmp_path):
    _run(hook_runner, deployment)

    records = hook_audit_records(tmp_path, "hook_approval")
    assert [record["decision"] for record in records] == ["ask"]


# ---------------------------------------------------------------------------
# The refusals before any prompt
# ---------------------------------------------------------------------------


def test_a_dispatched_run_is_denied(hook_runner, deployment, monkeypatch):
    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")

    assert "dispatch job" in _deny_reason(_run(hook_runner, deployment))
    assert deployment.stamps() == []


@pytest.mark.parametrize("mode", ["bypassPermissions", "acceptEdits", "dontAsk", None])
def test_an_unprompted_session_is_denied(hook_runner, deployment, mode):
    assert "permission mode" in _deny_reason(_run(hook_runner, deployment, mode=mode))
    assert deployment.stamps() == []


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"title": "t" * (tool.MAX_TITLE + 1)}, "`title`"),
        ({"text": "x" * (tool.MAX_TEXT + 1)}, "`text`"),
        ({"subject_key": "s" * (tool.MAX_SUBJECT_KEY + 1)}, "`subject_key`"),
        ({"facts": {f"f{i}": i for i in range(tool.MAX_FACTS + 1)}}, "facts"),
        ({"facts": {"value": "v" * (tool.MAX_FACT_VALUE + 1)}}, "'value'"),
        ({"facts": {"count": -(10**tool.MAX_FACT_VALUE)}}, "'count'"),
        ({"facts": {"Bad Name": 1}}, "Bad Name"),
        ({"facts": {"nested": {"a": 1}}}, "'nested'"),
        ({"kind": st.KIND_NOTICE}, "notice"),
        ({"kind": "wish"}, "wish"),
        ({"title": None}, "`title`"),
        ({"extra": 1}, "extra"),
    ],
    ids=[
        "title",
        "text",
        "subject",
        "fact-count",
        "fact-value",
        "fact-number",
        "fact-name",
        "fact-nested",
        "notice",
        "kind",
        "no-title",
        "unknown-field",
    ],
)
def test_input_the_prompt_cannot_show_whole_is_refused_before_anyone_is_asked(
    hook_runner, deployment, change, said
):
    reason = _deny_reason(_run(hook_runner, deployment, {**INPUT, **change}))

    assert said in reason
    assert reason.endswith("call request_file again.")
    assert deployment.stamps() == []


# ---------------------------------------------------------------------------
# The tool files only what a person confirmed
# ---------------------------------------------------------------------------


@pytest.fixture
def record(tmp_path, monkeypatch) -> FoldRecord:
    """alice's record and spool, as the 4.1 tool tests set them up."""
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)
    root = tmp_path / "spool"
    fold = FoldRecord(root, ALICE)
    monkeypatch.setattr(tool, "record_client", lambda: fold)
    monkeypatch.setattr(tool, "spool_dir", lambda: root / ALICE)
    return fold


def _requests_filed(record: FoldRecord) -> list[dict]:
    """Every line alice's spool holds: a filing writes one."""
    spool = record.root / ALICE
    return spool_lines(spool) if spool.is_dir() else []


async def _call(arguments: dict[str, Any]) -> dict:
    with call_scope(TOOL_USE_ID, "conv"):
        return json.loads(await tool.request_file(**arguments))


@pytest.mark.asyncio
async def test_what_the_person_confirmed_is_what_is_filed(
    hook_runner, deployment, monkeypatch, record
):
    confirmed = _run(hook_runner, deployment)["hookSpecificOutput"]["updatedInput"]
    use_stamp_dir(monkeypatch, deployment.state_dir)

    result = await _call(confirmed)

    assert result["title"] == INPUT["title"]
    assert result["kind"] == INPUT["kind"]
    filed = _requests_filed(record)
    assert len(filed) == 1
    body = filed[0]["body"]
    assert body["title"] == INPUT["title"]
    assert body["facts"] == INPUT["facts"]


@pytest.mark.asyncio
async def test_a_call_with_no_stamp_files_nothing(monkeypatch, tmp_path, record):
    use_stamp_dir(monkeypatch, tmp_path / "state")

    with pytest.raises(ToolError) as raised:
        await _call(INPUT)

    error = json.loads(str(raised.value))
    assert error["error_type"] == "not_confirmed_by_person"
    assert _requests_filed(record) == []


@pytest.mark.asyncio
async def test_a_call_that_differs_from_what_was_confirmed_files_nothing(
    hook_runner, deployment, monkeypatch, record
):
    confirmed = _run(hook_runner, deployment)["hookSpecificOutput"]["updatedInput"]
    use_stamp_dir(monkeypatch, deployment.state_dir)

    with pytest.raises(ToolError) as raised:
        await _call({**confirmed, "title": "Widen the HCM01 limit to 40 A"})

    assert json.loads(str(raised.value))["error_type"] == "not_confirmed_by_person"
    assert _requests_filed(record) == []


@pytest.mark.parametrize(
    "stamp",
    [
        {"approver": "write_switch", "permission_mode": "default"},
        {"approver": "dispatch_policy", "permission_mode": "default"},
        {"approver": "human", "permission_mode": "bypassPermissions"},
        {"approver": "human", "permission_mode": "default", "position": "allowed"},
    ],
    ids=["switch", "dispatch", "unprompted", "position"],
)
@pytest.mark.asyncio
async def test_a_stamp_no_person_answered_files_nothing(monkeypatch, tmp_path, record, stamp):
    digest = _render().input_digest(INPUT, REQUEST_CONFIRM_OVER)
    stamps: ApprovalStamps = use_stamp_dir(monkeypatch, tmp_path / "state")
    fields = {k: v for k, v in stamp.items() if k != "approver"}
    stamps.ask(
        TOOL,
        tool_use_id=TOOL_USE_ID,
        approver=stamp["approver"],
        **fields,
        **{REQUEST_CONFIRM_FIELD: digest},
    )

    with pytest.raises(ToolError):
        await _call(INPUT)

    assert _requests_filed(record) == []
