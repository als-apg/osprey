"""The approval hook's branch for an application's confirm tools.

A confirm tool acts outside the control system. The render writes its
declaration into ``hook_config.json`` under ``app_confirms``, and the hook puts
every call of it to a person: whatever the login's write tier, the write
switch and the approval section say, never in a dispatch job, and never under a
permission mode in which no prompt is shown. These tests run the real hook
script as a subprocess.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from osprey.apps.sdk import check_approved_call
from osprey.audit.call import call_scope
from osprey_connectors.workspace import reset_config_cache
from osprey_connectors_tests._harness import pin_identity, state_dir_under, write_control_context
from tests.hooks.conftest import ask_reason, hook_audit_records, import_hook

HOOK = "osprey_approval.py"
TOOL = "mcp__share__propose_screen"
TOOL_USE_ID = "toolu_confirm_1"
OVER = ["draft_id", "title"]
INPUT = {"draft_id": "vacuum/overview", "title": "Vacuum overview"}

ENTRY: dict[str, Any] = {
    "app": "share",
    "prompt": "Propose {{ input.draft_id }}: {{ input.title }}",
    "bind": {"input_digests": [{"field": "approved_request", "over": OVER}]},
    "errors": {"unreachable": "Try again later.", "refused": "Ask again."},
}


def _hook_config(entry: Any = ENTRY) -> dict[str, Any]:
    """A render that offers the tool the way the registry does: asked for, not a write."""
    return {
        "server_prefixes": ["mcp__share__"],
        "framework_prefixes": [],
        "approval_prefixes": ["mcp__share__"],
        "write_tools": [],
        "facility_write_tools": [],
        "governed_tools": [],
        "app_approvals": {},
        "app_confirms": {TOOL: entry},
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

        @staticmethod
        def config(**sections: Any) -> Path:
            return make_config({"control_system": {"writes": "never"}, **sections})

        @staticmethod
        def stamps() -> list[dict]:
            return [json.loads(p.read_text()) for p in sorted(state.glob("approval_ask_*.json"))]

    return _Deployment


def _run(hook_runner, deployment, tool_input=None, *, config=None, entry=ENTRY, mode="default"):
    extra = {"hook_event_name": "PreToolUse", "tool_use_id": TOOL_USE_ID, "session_id": "conv"}
    if mode is not None:
        extra["permission_mode"] = mode
    return hook_runner(
        HOOK,
        TOOL,
        dict(INPUT if tool_input is None else tool_input),
        config_path=config or deployment.config(),
        cwd=deployment.record_root.parent,
        hook_config=_hook_config(entry),
        hook_input_extra=extra,
    )


def _deny_reason(result) -> str:
    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "deny"
    return output["permissionDecisionReason"]


def _digest() -> str:
    return import_hook("osprey_prompt_render").input_digest(INPUT, OVER)


# --- the ask ------------------------------------------------------------------


def test_a_read_only_login_with_the_switch_off_is_asked(hook_runner, deployment):
    reason = ask_reason(_run(hook_runner, deployment))

    assert "Application: share" in reason
    assert "Tool: propose_screen" in reason
    assert reason.split("\n")[1] == (
        "Application: share | Tool: propose_screen | "
        "Acts outside the control system; the write switch does not decide it."
    )
    assert reason.split("\n")[2] == "> Propose vacuum/overview: Vacuum overview"
    assert "Propose vacuum/overview: Vacuum overview" in reason
    assert "This call writes." not in reason
    assert "Write switch:" not in reason


def test_the_ask_lists_a_list_of_the_call(hook_runner, deployment):
    entry = {**ENTRY, "prompt": "Propose {{ input.draft_ids }}", "bind": {}}

    result = _run(hook_runner, deployment, {"draft_ids": ["a/one", "b/two"]}, entry=entry)

    assert (
        "> Propose (input.draft_ids, listed below)\n> input.draft_ids (2):\n>   - a/one\n>   - b/two\n"
    ) in ask_reason(result)


def test_the_ask_binds_the_declared_digest_and_names_a_person(hook_runner, deployment):
    result = _run(hook_runner, deployment)

    bound = {"approved_request": _digest()}
    assert result["hookSpecificOutput"]["updatedInput"] == {**INPUT, **bound}
    (stamp,) = deployment.stamps()
    assert stamp["tool"] == TOOL
    assert stamp["approver"] == "human"
    assert stamp["permission_mode"] == "default"
    assert "position" not in stamp
    assert {k: v for k, v in stamp.items() if k.startswith("approved_")} == bound


def test_a_value_the_agent_sends_for_a_bound_field_is_replaced(hook_runner, deployment):
    result = _run(hook_runner, deployment, {**INPUT, "approved_request": "f" * 64})
    assert result["hookSpecificOutput"]["updatedInput"]["approved_request"] == _digest()


@pytest.mark.parametrize(
    "sections",
    [
        {"approval": {"enabled": False}},
        {"approval": {"enabled": True, "default_policy": "skip"}},
        {"approval": {"enabled": True, "tools": {TOOL: "skip"}}},
        {"approval": "not a mapping"},
        {"control_system": {"writes": "allowed"}},
    ],
    ids=["approval-off", "default-skip", "tool-skip", "approval-invalid", "tier-allowed"],
)
def test_no_approval_setting_and_no_tier_turns_the_question_off(hook_runner, deployment, sections):
    result = _run(hook_runner, deployment, config=deployment.config(**sections))
    ask_reason(result)
    assert deployment.stamps()[0]["approver"] == "human"


def test_the_question_is_filed_in_the_agent_record(hook_runner, deployment, tmp_path):
    _run(hook_runner, deployment)

    records = hook_audit_records(tmp_path, "hook_approval")
    assert [(record["decision"], record["detail"]) for record in records] == [
        ("ask", f"ask_state={deployment.stamps()[0]['ask_state']}")
    ]


def test_the_switch_at_allowed_does_not_answer(hook_runner, deployment):
    write_control_context(deployment.record_root, target="va", switch={"va": "allowed"})
    config = deployment.config(control_system={"writes": "allowed"})

    result = _run(hook_runner, deployment, config=config)

    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


@pytest.mark.parametrize("mode", ["default", "auto"])
def test_a_yes_in_a_mode_that_asks_a_person_lets_the_tool_server_run(
    hook_runner, deployment, monkeypatch, mode
):
    """The hook files the stamp, and the application's own server accepts it."""
    config = deployment.config(apps={"share": {"confirm": {"propose_screen": ENTRY}}})
    monkeypatch.setenv("OSPREY_CONFIG", str(config))
    monkeypatch.setenv("OSPREY_APP_NAME", "share")
    reset_config_cache()

    asked = _run(hook_runner, deployment, config=config, mode=mode)
    ask_reason(asked)
    try:
        with call_scope(TOOL_USE_ID, "conv"):
            state = check_approved_call(
                "propose_screen", asked["hookSpecificOutput"]["updatedInput"]
            )
    finally:
        reset_config_cache()

    assert deployment.stamps()[0]["permission_mode"] == mode
    assert state.approver == "human"
    assert state.ask_state == "complete"


# --- the refusals ---------------------------------------------------------------


def test_a_dispatch_job_runs_no_confirm_tool(hook_runner, deployment, monkeypatch, tmp_path):
    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")

    reason = _deny_reason(_run(hook_runner, deployment))

    assert "dispatch job" in reason
    assert deployment.stamps() == []
    (record,) = hook_audit_records(tmp_path, "hook_approval")
    assert (record["decision"], record["reason"]) == ("refused", "app_denied_in_jobs")


@pytest.mark.parametrize(
    "mode", ["bypassPermissions", "acceptEdits", "dontAsk", "plan", "someFutureMode", None]
)
def test_a_session_that_shows_no_prompt_runs_no_confirm_tool(hook_runner, deployment, mode):
    result = _run(hook_runner, deployment, mode=mode)

    if mode == "plan" and result is None:
        # The plan-mode rule left the call to the harness, which runs no tool in plan mode.
        assert deployment.stamps() == []
        return
    assert "permission mode" in _deny_reason(result)
    assert deployment.stamps() == []


def test_a_call_missing_a_bound_argument_is_refused(hook_runner, deployment):
    reason = _deny_reason(_run(hook_runner, deployment, {"draft_id": "vacuum/overview"}))

    assert "`title`" in reason
    assert reason.endswith("Ask again.")
    assert deployment.stamps() == []


@pytest.mark.parametrize(
    "entry",
    [
        "not a mapping",
        {**ENTRY, "prompt": None},
        {**ENTRY, "prompt": "{{ state.secret }}"},
        {**ENTRY, "bind": {"state_fields": [{"field": "approved_x", "key": "x"}]}},
        {**ENTRY, "bind": {"input_digests": [{"field": "request", "over": OVER}]}},
    ],
    ids=["not-a-mapping", "no-prompt", "state-in-prompt", "state-bound", "field-name"],
)
def test_a_declaration_the_hook_cannot_read_is_refused(hook_runner, deployment, entry):
    _deny_reason(_run(hook_runner, deployment, entry=entry))
    assert deployment.stamps() == []
