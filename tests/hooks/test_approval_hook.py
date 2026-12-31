"""Tests for the osprey_approval hook.

This hook implements the human-in-the-loop approval system. Based on the
`approval` section of config.yml:
- `enabled: false` — all tools pass through
- `tools: {name: policy}` with policies `skip` / `selective` / `always`
- `default_policy` — applied to tools absent from `tools`

Also covers pre-execution notebook creation for execute (python) approval.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from osprey_connectors.control_context import _record_path_under
from osprey_connectors.types import default_target
from osprey_connectors_tests._harness import (
    pin_identity,
    state_dir_under,
    write_control_context,
    write_server_report,
)
from tests._guarded_run import (
    PLANTED_REFUSED,
    held_lock,
    link_directory,
    lock_path,
    plant_kind,
)
from tests.hooks.conftest import hook_audit_records, pending_review_items, unwrapped

# Default hook_config matching the original hard-coded OSPREY_PREFIXES
DEFAULT_APPROVAL_CONFIG = {
    "server_prefixes": [
        "mcp__controls__",
        "mcp__python__",
        "mcp__osprey_workspace__",
        "mcp__ariel__",
    ],
    "framework_prefixes": [
        "mcp__controls__",
        "mcp__python__",
        "mcp__osprey_workspace__",
        "mcp__ariel__",
    ],
    "approval_prefixes": [
        "mcp__controls__",
        "mcp__python__",
        "mcp__osprey_workspace__",
        "mcp__ariel__",
    ],
}

#: Every machine switched on, the way the operator's chip leaves them.
SWITCHED_ON = {"live": "on", "va": "on", "standin": "on"}

#: The section a config that names none is given: a tier that allows writes on
#: both targets of a real-machine deployment.
WRITES_ALLOWED_SECTION = {
    "type": "epics",
    "writes": "allowed",
    "connector": {"epics": {}, "virtual_accelerator": {}},
}


@pytest.fixture
def make_config(make_config, tmp_path):
    """The shared factory, on a deployment whose write verdict allows.

    The hook defers, with no decision, on any write the verdict refuses, ahead of
    every prompt and every config deny. Most tests here are about what the prompt
    or the deny says, so each config is written onto a verdict that allows: a
    config naming no ``control_system`` gets :data:`WRITES_ALLOWED_SECTION`, and
    the first config of a test also files a record pointing at the section's
    baseline with every machine switched on, under the stamped
    ``OSPREY_AGENT_DATA_ROOT`` or else ``<tmp_path>/var/agent_data`` (the root the
    hook derives from that config). A test that writes its own record
    replaces it; the posture tests below state their section and record in full.
    """

    def _make(config_dict):
        if isinstance(config_dict, dict) and "control_system" not in config_dict:
            config_dict = {**config_dict, "control_system": WRITES_ALLOWED_SECTION}
        path = make_config(config_dict)
        stamped = os.environ.get("OSPREY_AGENT_DATA_ROOT")
        root = Path(stamped) if stamped else tmp_path / "var" / "agent_data"
        if not _record_path_under(root).exists():
            section = config_dict.get("control_system") if isinstance(config_dict, dict) else None
            write_control_context(root, target=default_target(section), switch=SWITCHED_ON)
        return path

    return _make


# Per-tool approval config for new tests
DEFAULT_TOOLS_CONFIG = {
    "enabled": True,
    "default_policy": "always",
    "tools": {
        "channel_write": "always",
        "channel_read": "skip",
        "archiver_read": "skip",
        "execute": "selective",
        "setup_patch": "always",
        "entry_create": "always",
    },
}


def _is_allow(result) -> bool:
    """Check if hook result is an allow decision (None or explicit allow)."""
    if result is None:
        return True
    output = result.get("hookSpecificOutput", {})
    return output.get("permissionDecision") == "allow"


def test_approval_disabled_passes_all(tmp_path, hook_runner, make_config):
    """When approval mode is 'disabled', all tools pass through."""
    config = make_config(
        {
            "approval": {"enabled": False},
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 1.0}]},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _is_allow(result)  # All tools pass


#: The values a hand edit can leave on ``approval.enabled`` that are not a bool.
NON_BOOL_SWITCHES = [None, "false", 0, "", 1]

#: A write the policy asks about and a read the policy skips: the deny covers both.
SWITCH_CALLS = [
    pytest.param(
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 1.0}]},
        id="write",
    ),
    pytest.param("mcp__controls__channel_read", {"channels": ["TEST:PV"]}, id="skip-read"),
]


def _switch_config(make_config, approval):
    return make_config({"approval": approval, "control_system": {"writes": "allowed"}})


def _switch_sentence(value):
    return (
        f"approval.enabled is {value!r}, not true or false; "
        "set approval.enabled to true or false in profile.yml and rebuild"
    )


def _section_sentence(value):
    return (
        f"approval is {value!r}, not a mapping; "
        "set approval.enabled to true or false in profile.yml and rebuild"
    )


def _deny_reason(result):
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "deny"
    return unwrapped(output["permissionDecisionReason"])


@pytest.mark.parametrize(("tool_name", "tool_input"), SWITCH_CALLS)
@pytest.mark.parametrize("enabled", NON_BOOL_SWITCHES)
def test_a_non_bool_switch_denies_every_call(
    tmp_path, hook_runner, make_config, enabled, tool_name, tool_input
):
    """A switch that is not true or false asks nobody and allows nothing."""
    config = _switch_config(make_config, {**DEFAULT_TOOLS_CONFIG, "enabled": enabled})

    result = hook_runner(
        "osprey_approval.py",
        tool_name,
        tool_input,
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _deny_reason(result) == _switch_sentence(enabled)


@pytest.mark.parametrize(("tool_name", "tool_input"), SWITCH_CALLS)
@pytest.mark.parametrize("section", [None, "disabled"], ids=["bare", "string"])
def test_a_section_that_is_not_a_mapping_denies_every_call(
    tmp_path, hook_runner, make_config, section, tool_name, tool_input
):
    """A bare ``approval:`` line is a deny with the fix, never a crash."""
    config = _switch_config(make_config, section)

    result = hook_runner(
        "osprey_approval.py",
        tool_name,
        tool_input,
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _deny_reason(result) == _section_sentence(section)


def test_a_non_bool_switch_deny_files_a_refused_record(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The deny is a refusal on the audit trail — `refused`, reason `approval_config_invalid`."""

    from osprey_connectors_tests._harness import pin_identity, state_dir_under

    pin_identity(monkeypatch)
    root = tmp_path / "agent_data"
    state_dir_under(root).mkdir(parents=True)
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 1.0}]},
        config_path=_switch_config(make_config, {**DEFAULT_TOOLS_CONFIG, "enabled": "false"}),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _deny_reason(result) == _switch_sentence("false")
    from tests.hooks.conftest import hook_audit_records

    records = hook_audit_records(tmp_path, "hook_approval")
    assert len(records) == 1
    assert records[0]["decision"] == "refused"
    assert records[0]["reason"] == "approval_config_invalid"
    assert records[0]["subject"] == "mcp__controls__channel_write"


def test_a_non_bool_switch_denies_under_dispatch(tmp_path, hook_runner, make_config, monkeypatch):
    """A headless dispatch run gets the same deny; nobody is there to ask.

    The job's owner is stamped, as the dispatcher does: an unscheduled job's
    write is refused by the verdict and deferred before the config is read.
    """
    from osprey_connectors_tests._harness import pin_identity

    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")
    monkeypatch.setenv("OSPREY_CONTROL_OWNER", pin_identity(monkeypatch))

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 1.0}]},
        config_path=_switch_config(make_config, {**DEFAULT_TOOLS_CONFIG, "enabled": 0}),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _deny_reason(result) == _switch_sentence(0)


@pytest.mark.parametrize("enabled", [*NON_BOOL_SWITCHES, "true"])
def test_the_hook_spells_the_switch_fault_like_the_build(enabled):
    """The standalone hook restates the build's sentence; the two never drift."""
    from osprey.cli.build_posture_check import approval_enabled_fault
    from tests.hooks.conftest import import_hook

    hook = import_hook("osprey_approval")
    rendered = {"approval": {**DEFAULT_TOOLS_CONFIG, "enabled": enabled}}
    assert hook._APPROVAL_CONFIG_INVALID_REASON.format(value=enabled) == approval_enabled_fault(
        rendered
    )


@pytest.mark.parametrize("section", [None, "disabled"], ids=["bare", "string"])
def test_the_hook_spells_the_section_fault_like_the_build(section):
    from osprey.cli.build_posture_check import approval_enabled_fault
    from tests.hooks.conftest import import_hook

    hook = import_hook("osprey_approval")
    assert hook._APPROVAL_SECTION_INVALID_REASON.format(value=section) == approval_enabled_fault(
        {"approval": section}
    )


def test_channel_read_skip_emits_allow_decision(tmp_path, hook_runner, make_config):
    """DETERMINISTIC contract pin for the e2e read test (test_safety_reads.py).

    The default demo config ships ``channel_read: skip``. This test
    drives the approval hook directly (no LLM/SDK) and asserts the skip branch
    emits an explicit ``permissionDecision: 'allow'`` — that is the decision the
    SDK later surfaces through can_use_tool as a recorded `allow` hook event,
    which is exactly why the e2e asserts "all read events are allow" (not zero).
    Asserting `allow` here (not merely "not ask") locks the product contract so
    any regression in the skip branch is caught without an API key.
    """
    config = make_config(
        {
            "approval": {
                "enabled": True,
                "default_policy": "always",
                "tools": {"channel_read": "skip"},
            },
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_read",
        {"channels": ["SR:BEAM:CURRENT"]},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    # Skip branch must emit an EXPLICIT allow (not None) so the SDK records it.
    assert result is not None, "skip policy must emit an explicit allow decision"
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "allow"


#: The one sentence a refused action is denied with, spelled as the hook does.
REFUSED_SENTENCE = (
    "This action never runs for this login; the deployment admin can change that "
    "in Settings, Permissions."
)


def _refuse_config(make_config, **approval):
    return make_config(
        {
            "approval": {
                "enabled": True,
                "default_policy": "always",
                "tools": {"channel_read": "refuse", "execute": "refuse"},
                **approval,
            },
            "control_system": {"writes": "allowed"},
        }
    )


def test_a_refused_readonly_execute_is_denied(tmp_path, hook_runner, make_config):
    """No content check lets a refused action through."""
    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": "print(1)", "execution_mode": "readonly"},
        config_path=_refuse_config(make_config),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _deny_reason(result) == REFUSED_SENTENCE


def test_a_refused_default_policy_denies_an_unlisted_action(tmp_path, hook_runner, make_config):
    """The same rule read through the default, for an action with no row of its own."""
    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__archiver_read",
        {"channels": ["SR:BEAM:CURRENT"]},
        config_path=_refuse_config(make_config, default_policy="refuse", tools={}),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _deny_reason(result) == REFUSED_SENTENCE


def test_a_refused_action_files_a_refused_record(tmp_path, hook_runner, make_config, monkeypatch):
    """The deny is a refusal on the audit trail, reason ``policy_refuse``."""
    from osprey_connectors_tests._harness import pin_identity, state_dir_under

    pin_identity(monkeypatch)
    root = tmp_path / "agent_data"
    state_dir_under(root).mkdir(parents=True)
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_read",
        {"channels": ["SR:BEAM:CURRENT"]},
        config_path=_refuse_config(make_config),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _deny_reason(result) == REFUSED_SENTENCE
    records = hook_audit_records(tmp_path, "hook_approval")
    assert len(records) == 1
    assert records[0]["decision"] == "refused"
    assert records[0]["reason"] == "policy_refuse"
    assert records[0]["subject"] == "mcp__controls__channel_read"


def test_approval_off_leaves_a_refused_action_to_run(tmp_path, hook_runner, make_config):
    """Approval off applies no policy, ``refuse`` included, as for the other two values."""
    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_read",
        {"channels": ["SR:BEAM:CURRENT"]},
        config_path=_refuse_config(make_config, enabled=False),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _is_allow(result)


def test_channel_read_always_asks(tmp_path, hook_runner, make_config):
    """Paired contract: with ``default_policy: always`` and no ``tools`` map,
    even channel_read must `ask` — the fail-closed backstop (scenario 2d). This
    guards against the lazy 'fix' of statically allowlisting channel_read, which
    would short-circuit the PreToolUse hook and silently break default-always.
    """
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "always"},
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_read",
        {"channels": ["SR:BEAM:CURRENT"]},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"


def test_non_osprey_tools_pass_through(tmp_path, hook_runner, make_config):
    """Non-osprey tools bypass the approval hook entirely."""
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "always"},
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "some_other_tool",
        {"param": "value"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is None  # Not an osprey tool


def test_approval_ask_includes_tool_info(tmp_path, hook_runner, make_config):
    """Approval ask decision includes tool details for the operator."""
    config = make_config(
        {
            "approval": {
                "enabled": True,
                "default_policy": "selective",
                "requires_approval": ["channel_write"],
            },
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 42.0}]},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"
    # Should include context about what is being approved
    assert "permissionDecisionReason" in output
    assert "TEST:PV" in output["permissionDecisionReason"]


def test_approval_python_write_creates_notebook(tmp_path, hook_runner, make_config):
    """Approval for python_execute with write patterns creates a pre-execution notebook."""
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "selective"},
            "control_system": {"writes": "allowed"},
            "artifact_server": {"host": "127.0.0.1", "port": 10200},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": "write_channel('PV', 1.0)", "execution_mode": "readwrite"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"
    # Gallery link should be in the reason (may fail if osprey not importable
    # in subprocess, but the approval itself must still work)
    reason = output["permissionDecisionReason"]
    assert "Python execution" in reason


def test_approval_notebook_failure_nonfatal(tmp_path, hook_runner, make_config):
    """If notebook creation fails in the hook, approval still works normally."""
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "selective"},
            "control_system": {"writes": "allowed"},
        }
    )

    # Even without osprey importable, the hook should not crash
    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": "write_channel('PV', 5.0)", "execution_mode": "readwrite"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"
    assert "write patterns" in output["permissionDecisionReason"]


# ============================================================================
# Framework pattern detection — extended coverage (Tango, LabVIEW, etc.)
# ============================================================================


@pytest.mark.parametrize(
    "code",
    [
        # Tango write_attribute pattern.
        pytest.param("device.write_attribute('MOTOR:POS', 100)", id="tango-write"),
        # OPC UA (asyncua) value write and method call.
        pytest.param("await node.write_value(42.0)", id="opcua-write"),
        pytest.param("await node.call_method('ns=2;s=Reset')", id="opcua-method"),
        # LabVIEW set_control pattern.
        pytest.param("labview.set_control('temperature', 350)", id="labview-write"),
        # EPICS .set_value() pattern.
        pytest.param("pv.set_value(42.0)", id="set-value"),
    ],
)
def test_framework_pattern_detection_triggers_approval(tmp_path, hook_runner, make_config, code):
    """A write pattern triggers approval via framework detection."""
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "selective"},
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": code, "execution_mode": "readonly"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"


def test_framework_pattern_no_false_positive_dict(tmp_path, hook_runner, make_config):
    """Dict operations should not trigger write pattern detection."""
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "selective"},
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": "cache = {}\ncache['key'] = 'value'", "execution_mode": "readonly"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _is_allow(result)  # No approval needed


def test_has_write_patterns_passes_config_to_framework(tmp_path, hook_runner, make_config):
    """Config patterns flow from hook config dict through to framework detection.

    When custom patterns are in config AND the framework module is importable,
    the hook must pass them to detect_control_system_operations() so they are
    merged with framework standards — not silently ignored.
    """
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "selective"},
            "control_system": {
                "writes": "allowed",
                "patterns": {
                    "write": [r"\bfacility_hw_write\s*\("],
                    "read": [],
                },
            },
        }
    )

    # Custom pattern should trigger approval
    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": "facility_hw_write('MOTOR', 100)", "execution_mode": "readonly"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"

    # Framework EPICS pattern should ALSO still trigger approval (merged, not replaced)
    result2 = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": "epics.caput('PV', 1.0)", "execution_mode": "readonly"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result2 is not None
    output2 = result2["hookSpecificOutput"]
    assert output2["permissionDecision"] == "ask"


def test_has_write_patterns_override_via_config(tmp_path, hook_runner, make_config):
    """Config with mode: override replaces framework patterns in the hook subprocess.

    When a facility sets mode: override, ONLY their custom patterns should be
    used. Framework patterns (e.g., epics.caput) should NOT trigger approval.
    """
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "selective"},
            "control_system": {
                "writes": "allowed",
                "patterns": {
                    "mode": "override",
                    "write": [r"\bfacility_hw_write\s*\("],
                    "read": [],
                },
            },
        }
    )

    # Custom pattern should still trigger approval
    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": "facility_hw_write('MOTOR', 100)", "execution_mode": "readonly"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"

    # Framework EPICS pattern should NOT trigger approval (override mode)
    result2 = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": "epics.caput('PV', 1.0)", "execution_mode": "readonly"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _is_allow(result2)


# -- Config edge cases (gap fill) --


def test_missing_approval_section_defaults_to_always(tmp_path, hook_runner, make_config):
    """Config without 'approval' key falls through to default_policy='always' (fail-closed).

    The hook reads ``config.get("approval", {})`` so a missing section yields
    an empty dict. With no per-tool ``tools`` mapping, every tool resolves
    through the ``default_policy`` default of ``"always"`` -> ask.
    """
    config = make_config(
        {
            "control_system": {"writes": "allowed"},
            # No 'approval' section at all
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 1.0}]},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"


# ============================================================================
# Dynamic prefix tests — custom server hooks
# ============================================================================


def test_custom_server_prefix_triggers_approval(tmp_path, hook_runner, make_config):
    """Custom server prefix in hook_config triggers approval under `default_policy: always`."""
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "always"},
        }
    )

    custom_config = {
        "server_prefixes": ["mcp__controls__", "mcp__my_plc__"],
        "framework_prefixes": ["mcp__controls__"],
        "approval_prefixes": ["mcp__controls__", "mcp__my_plc__"],
    }

    result = hook_runner(
        "osprey_approval.py",
        "mcp__my_plc__set_output",
        {"output": "valve_1", "value": True},
        config_path=config,
        cwd=tmp_path,
        hook_config=custom_config,
    )

    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"
    assert "set_output" in output["permissionDecisionReason"]


#: A facility server whose tools are spelled like the framework's.
NAMESAKE_HOOK_CONFIG = {
    "server_prefixes": ["mcp__python__", "mcp__controls__", "mcp__my_plc__"],
    "framework_prefixes": ["mcp__python__", "mcp__controls__"],
    "approval_prefixes": ["mcp__python__", "mcp__controls__", "mcp__my_plc__"],
}


@pytest.mark.parametrize(
    ("tool_name", "tool_input", "asks"),
    [
        # The framework's readonly execute keeps its selective allow...
        pytest.param(
            "mcp__python__execute",
            {"code": "print(42)", "execution_mode": "readonly"},
            False,
            id="framework-execute-allows",
        ),
        # ...a facility tool named `execute` is asked, whatever mode it names.
        pytest.param(
            "mcp__my_plc__execute",
            {"code": "print(42)", "execution_mode": "readonly"},
            True,
            id="facility-execute-asks",
        ),
        pytest.param(
            "mcp__my_plc__channel_write",
            {"operations": [{"channel": "TEST:PV", "value": 1.0}]},
            True,
            id="facility-channel-write-asks",
        ),
        # A facility `pyaml_apply` is asked under its policy; the framework's
        # would read the record first and deny it, since none is stored.
        pytest.param(
            "mcp__my_plc__pyaml_apply",
            {"record": "0" * 64},
            True,
            id="facility-pyaml-apply-asks",
        ),
    ],
)
def test_a_tool_named_like_a_framework_tool_is_gated_as_its_own_servers(
    tmp_path, hook_runner, make_config, tool_name, tool_input, asks
):
    """The hook knows a framework tool by its full name, never the short one."""
    config = make_config({"approval": DEFAULT_TOOLS_CONFIG})

    result = hook_runner(
        "osprey_approval.py",
        tool_name,
        tool_input,
        config_path=config,
        cwd=tmp_path,
        hook_config=NAMESAKE_HOOK_CONFIG,
    )

    if asks:
        assert result is not None
        output = result["hookSpecificOutput"]
        assert output["permissionDecision"] == "ask"
        # Asked under the policy path, not the framework's describers.
        assert "Approval policy:" in output["permissionDecisionReason"]
    else:
        assert _is_allow(result)


def test_the_framework_pyaml_apply_reads_its_record_where_a_namesake_does_not(
    tmp_path, hook_runner, make_config
):
    """The record check is the framework's; its namesake case above never reaches it."""
    config = make_config({"approval": DEFAULT_TOOLS_CONFIG})

    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__pyaml_apply",
        {"record": "0" * 64},
        config_path=config,
        cwd=tmp_path,
        hook_config=NAMESAKE_HOOK_CONFIG,
    )

    assert _decision(result) == "deny"
    assert _denied_reason(result).startswith("pyaml_apply: ")


def test_a_render_naming_no_framework_server_asks_for_a_readonly_execute(
    tmp_path, hook_runner, make_config
):
    """A hook_config without ``framework_prefixes`` reads no tool as the framework's."""
    config = make_config({"approval": DEFAULT_TOOLS_CONFIG})
    hook_config = {k: v for k, v in NAMESAKE_HOOK_CONFIG.items() if k != "framework_prefixes"}

    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": "print(42)", "execution_mode": "readonly"},
        config_path=config,
        cwd=tmp_path,
        hook_config=hook_config,
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


# ============================================================================
# Per-tool approval tests (new config format)
# ============================================================================


@pytest.mark.parametrize(
    ("tool_name", "tool_input", "asks"),
    [
        pytest.param(
            "mcp__controls__channel_write",
            {"operations": [{"channel": "TEST:PV", "value": 1.0}]},
            True,
            id="always-asks",
        ),
        # `selective` on execute prompts for write-mode execution...
        pytest.param(
            "mcp__python__execute",
            {"code": "print(42)", "execution_mode": "readwrite"},
            True,
            id="selective-execute-write-mode-asks",
        ),
        # ...lets readonly code without write patterns through...
        pytest.param(
            "mcp__python__execute",
            {"code": "print(42)", "execution_mode": "readonly"},
            False,
            id="selective-execute-readonly-allows",
        ),
        # ...and still prompts for readonly code that contains a write pattern.
        pytest.param(
            "mcp__python__execute",
            {"code": "caput('PV', 1.0)", "execution_mode": "readonly"},
            True,
            id="selective-execute-write-patterns-asks",
        ),
        pytest.param(
            "mcp__osprey_workspace__setup_patch",
            {"path": "control_system.writes", "value": "allowed"},
            True,
            id="setup-patch-asks",
        ),
        pytest.param(
            "mcp__ariel__entry_create",
            {"title": "Test entry", "content": "Test content"},
            True,
            id="entry-create-asks",
        ),
        # Publishing reaches the facility's logbook. It names no policy of its
        # own and falls to `default_policy`, which is fail-closed and is what
        # the shipped presets state explicitly.
        pytest.param(
            "mcp__ariel__entry_publish",
            {"entry_id": "e-1"},
            True,
            id="entry-publish-asks",
        ),
    ],
)
def test_tool_policy_decides_the_prompt(
    tmp_path, hook_runner, make_config, tool_name, tool_input, asks
):
    """Each tool is gated by the policy the `tools` map gives it.

    `always` prompts, `skip` lets the call through, `selective` prompts only for
    a write, and a tool the map does not name takes `default_policy`.
    """
    config = make_config({"approval": DEFAULT_TOOLS_CONFIG})

    result = hook_runner(
        "osprey_approval.py",
        tool_name,
        tool_input,
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    if asks:
        assert result is not None
        assert result["hookSpecificOutput"]["permissionDecision"] == "ask"
    else:
        assert _is_allow(result)


@pytest.mark.parametrize(
    "tool_name",
    ["mcp__ring__channel_write", "mcp__ring__control_target_set"],
    ids=["channel_write", "control_target_set"],
)
def test_clone_approval_gated_tools_still_ask(tmp_path, hook_runner, make_config, tool_name):
    """A clone renames only the server prefix, never the tool.

    The registry rewrites each rule's matcher to `mcp__<clone>__<tool>`, so the
    hook fires; the policy has to be resolved from the SHORT name or every
    approval-gated controls tool on a clone falls through unrecognised.
    """
    config = make_config({"approval": DEFAULT_TOOLS_CONFIG})

    result = hook_runner(
        "osprey_approval.py",
        tool_name,
        {"channel": "TEST:PV", "value": 1.0},
        config_path=config,
        cwd=tmp_path,
        hook_config={
            "server_prefixes": ["mcp__ring__"],
            "framework_prefixes": ["mcp__ring__"],
            "approval_prefixes": ["mcp__ring__"],
        },
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


# ============================================================================
# Pattern parity — fallback patterns must match framework patterns
# ============================================================================


def test_fallback_pattern_parity_with_framework(hook_module):
    """Fallback write patterns in the hook must match framework standard patterns.

    This catches drift between the two pattern lists. If a pattern is added to
    get_framework_standard_patterns()["write"] but not to _FALLBACK_WRITE_PATTERNS,
    this test fails — preventing silent gaps in the fallback approval path.
    """
    from osprey.services.python_executor.analysis.pattern_detection import (
        get_framework_standard_patterns,
    )

    framework_patterns = get_framework_standard_patterns()["write"]
    fallback_patterns = hook_module("osprey_approval")._FALLBACK_WRITE_PATTERNS

    assert fallback_patterns == framework_patterns, (
        f"Fallback patterns ({len(fallback_patterns)}) differ from "
        f"framework patterns ({len(framework_patterns)}).\n"
        f"Missing from fallback: {set(framework_patterns) - set(fallback_patterns)}\n"
        f"Extra in fallback: {set(fallback_patterns) - set(framework_patterns)}"
    )


def test_fallback_covers_p4p_write_idioms(hook_module):
    """The fallback list must carry the p4p (PVAccess) write spellings.

    Parity alone would stay green if both lists lost p4p together, so the
    idioms are pinned here as well: put and post anchored to p4p, the rpc
    round trip, and SharedPV (serving a PV puts values on the wire). There is
    deliberately no bare ``.post(`` entry - it would flag every requests.post()
    in ordinary analysis code.
    """
    fallback_patterns = hook_module("osprey_approval")._FALLBACK_WRITE_PATTERNS

    for pattern in (
        r"\bp4p\b[\s\S]*?\.put\s*\(",
        r"\bp4p\b[\s\S]*?\.post\s*\(",
        r"\.rpc\s*\(",
        r"\bSharedPV\b",
    ):
        assert pattern in fallback_patterns

    assert r"\.post\s*\(" not in fallback_patterns


def test_fallback_covers_pvaccess_write_idioms(hook_module):
    """The fallback list must carry the pvaPy (``pvaccess``) write spellings.

    Pinned for the same reason p4p is: parity alone would stay green if both
    lists lost them together. The generic ``.put(`` misses the typed setters,
    asyncPut and parsePut, which are matched unanchored, for an import that
    never writes the token pvaccess; RpcClient is pvaPy's rpc.
    """
    fallback_patterns = hook_module("osprey_approval")._FALLBACK_WRITE_PATTERNS

    for pattern in (
        r"\.put(?:Get|Boolean|Byte|Double|Float|Int|Long|Short|String|ScalarArray"
        r"|UByte|UInt|ULong|UShort|AsDoubleArray)\w*\s*\(",
        r"\.asyncPut\s*\(",
        r"\.parsePut\w*\s*\(",
        r"\bRpcClient\s*\(",
        r"\bpvaccess\b[\s\S]*?\.invoke\s*\(",
        r"\b(?:PvaServer|PvaMirrorServer|RpcServer|CaIoc)\b",
    ):
        assert pattern in fallback_patterns


def test_fallback_covers_the_opcua_write_idioms(hook_module):
    """The fallback list must carry the OPC UA write spellings.

    Pinned for the same reason p4p is: parity alone would stay green if both
    lists lost them together. ``write_attribute`` and ``set_value`` are matched
    by the Tango and EPICS entries.
    """
    fallback_patterns = hook_module("osprey_approval")._FALLBACK_WRITE_PATTERNS

    for pattern in (
        r"\.write_values?\s*\(",
        r"\.write_attributes\s*\(",
        r"\.write_params\s*\(",
        r"\.call_method\s*\(",
        r"\.write_attribute\s*\(",
        r"\.set_value\s*\(",
    ):
        assert pattern in fallback_patterns


def test_fallback_covers_the_doocs_write_idiom(hook_module):
    """The fallback list must carry the DOOCS write spelling.

    ``doocs4py.set`` is what the shipped DOOCS connector writes through, so a
    deployment on that connector is guaranteed to have the library. Anchored
    to ``doocs4py`` on purpose: a bare ``.set(`` would flag every set() call in
    ordinary analysis code.
    """
    fallback_patterns = hook_module("osprey_approval")._FALLBACK_WRITE_PATTERNS

    assert r"\bdoocs4py\b[\s\S]*?\.set\s*\(" in fallback_patterns
    assert r"\.set\s*\(" not in fallback_patterns


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(
            "import p4p.client.thread\np4p.client.thread.Context('pva').put('SR:A:SP', 1)\n",
            id="p4p-put",
        ),
        pytest.param(
            "from p4p.server.thread import SharedPV\npv = SharedPV()\npv.post(1.0)\n",
            id="p4p-sharedpv-post",
        ),
        pytest.param(
            "from p4p.client.asyncio import Context\nr = await Context('pva').rpc('SR:C', a)\n",
            id="p4p-rpc",
        ),
        pytest.param(
            "import pvaccess as pva\npva.Channel('SR:A:SP', pva.CA).putDouble(1.0)\n",
            id="pvaccess-typed-put",
        ),
        pytest.param(
            "import pvaccess\npvaccess.Channel('SR:A:SP').asyncPut(pv, cb, err)\n",
            id="pvaccess-async-put",
        ),
        pytest.param(
            "import pvaccess\npvaccess.MultiChannel(['SR:A']).putAsDoubleArray([1.0])\n",
            id="pvaccess-multichannel-put",
        ),
        pytest.param(
            "from pvaccess import RpcClient\nRpcClient('SR:C').invoke(request)\n",
            id="pvaccess-rpc",
        ),
        pytest.param(
            "import importlib\n"
            "importlib.import_module('pva' + 'ccess').Channel('SR:A:SP').putDouble(1.0)\n",
            id="pvaccess-typed-put-built-import",
        ),
        pytest.param(
            "m = __import__('pva' + 'ccess')\nm.Channel('SR:A:SP').asyncPut(pv, cb, err)\n",
            id="pvaccess-async-put-built-import",
        ),
    ],
)
def test_fallback_regexes_match_pva_client_code(hook_module, code):
    """The pinned fallback regexes fire on code an agent would actually write."""
    import re as _re

    fallback_patterns = hook_module("osprey_approval")._FALLBACK_WRITE_PATTERNS

    assert any(_re.search(p, code) for p in fallback_patterns)


# ============================================================================
# readwrite mode always asks — approval does not rest on pattern detection
# ============================================================================


@pytest.mark.parametrize(
    "code",
    [
        pytest.param("print('nothing to see')", id="no-write-pattern"),
        # ``from epics import caput as _w`` evades every write regex.
        pytest.param(
            "from epics import caput as _w\n_w('SR:MAG:QF:01:CURRENT:SP', 150)",
            id="aliased-caput",
        ),
    ],
)
def test_selective_readwrite_asks_whatever_the_detector_sees(
    tmp_path, hook_runner, make_config, code
):
    """A readwrite run prompts even when the detector sees no write pattern.

    The agent asking for write mode is itself the signal: approval for
    readwrite must not depend on the regex recognising the spelling."""
    config = make_config(
        {
            "approval": {"enabled": True, "default_policy": "selective"},
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": code, "execution_mode": "readwrite"},
        config_path=config,
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


# ============================================================================
# Write verdict — the defer that keeps a refused write from prompting
# ============================================================================
# When the write verdict refuses the machine a call writes to, this hook must
# emit NO decision at all: the layer that refuses the call has already spoken,
# and an "ask" from here would reopen `can_use_tool` over it. The hook asks the
# stdlib twin exactly what `osprey_writes_check` asks (which machine, then the
# verdict on it), and a defer is only safe where a refusal is GUARANTEED: by
# `osprey_writes_check`'s deny for every tool it does not carve out by lane, or
# by `queue_start`'s own pre-bridge lane gate for a start whose lane is placed.
#
# These tests state their section and record in full, written past the
# module's allowing `make_config`.

#: A hook_config naming the framework write tools the way a rendered project
#: does, with the queue tools a plan lane addresses.
POSTURE_HOOK_CONFIG = {
    "server_prefixes": ["mcp__controls__", "mcp__python__", "mcp__bluesky__"],
    "framework_prefixes": ["mcp__controls__", "mcp__python__", "mcp__bluesky__"],
    "approval_prefixes": ["mcp__controls__", "mcp__python__", "mcp__bluesky__"],
    "write_tools": [
        "mcp__controls__channel_write",
        "mcp__python__execute",
        "mcp__bluesky__queue_add",
        "mcp__bluesky__queue_start",
    ],
    "lane_addressed_tools": ["queue_add", "queue_start", "queue_stop", "queue_remove"],
}

#: A real-machine deployment with a simulator beside it, whose tier allows
#: writes: every refusal over it comes from the switch, the record or the lane.
TWO_TARGETS = {
    "type": "epics",
    "writes": "allowed",
    "connector": {"epics": {}, "virtual_accelerator": {}},
}

#: The same deployment with no tier stated anywhere, which is a tier that never
#: writes.
NO_TIER = {"type": "epics", "connector": {"epics": {}, "virtual_accelerator": {}}}

#: A simulator-only deployment whose tier never writes.
SIMULATOR_NEVER = {
    "type": "virtual_accelerator",
    "connector": {"virtual_accelerator": {"serving": "in_process"}},
    "writes": "never",
}

#: The old per-type ceiling, unrebuilt: the mock connector armed, the machine's
#: not, and no tier key. The runtime reads no retired leaf (D2), so this section
#: is a tier that never writes, whatever its switch says.
PER_TYPE_CEILING = {
    "type": "epics",
    "connector": {"mock": {"writes_enabled": True}, "epics": {"writes_enabled": False}},
}

#: Two rendered plan lanes, one per target.
TWO_LANE_SERVICES = {
    "bluesky": {"port": 10080, "target": "va"},
    "bluesky_live": {"port": 10081, "target": "live"},
}

#: One rendered plan lane, serving the machine.
ONE_LANE_SERVICES = {"bluesky": {"port": 10080, "target": "live"}}

CHANNEL_WRITE_INPUT = {"operations": [{"channel": "SR:QF:SP", "value": 1.5}]}


def _posture_config(tmp_path, control_system, services=None):
    """A config that prompts for everything, over the given control_system block."""
    import yaml

    config = {
        "approval": {"enabled": True, "default_policy": "always"},
        "control_system": control_system,
    }
    if services is not None:
        config["services"] = services
    path = tmp_path / "config.yml"
    path.write_text(yaml.dump(config))
    return path


def _write_session_state(repo_root, target, on=()):
    """Point the deployment at *target*, with the switch on for each of *on*.

    Lands under ``<repo_root>/var/agent_data``, which is the root the hooks
    derive when nothing stamps ``OSPREY_AGENT_DATA_ROOT`` and the config sits in
    *repo_root*, so the read is the real one. A live server's report is written
    beside it so the prompt's ``Target:`` line can name the machine.
    """
    root = repo_root / "var" / "agent_data"
    write_control_context(
        root,
        target=target,
        generation=1,
        switch=dict.fromkeys(on, "on") if on else None,
    )
    write_server_report(
        root,
        os.getpid(),
        applied_target=target,
        applied_generation=1,
        targets={
            "live": {"label": "Storage ring", "endpoint": "pva://gw:5075"},
            "va": {"label": "Virtual accelerator", "endpoint": "pva://127.0.0.1:5074"},
        },
    )


def _decision(result):
    """The permission decision in a hook result, or ``None`` when it emitted none."""
    if result is None:
        return None
    return result["hookSpecificOutput"]["permissionDecision"]


def _run(hook, tmp_path, hook_runner, config, tool_name, tool_input):
    return _decision(
        hook_runner(
            hook,
            tool_name,
            tool_input,
            config_path=config,
            cwd=tmp_path,
            hook_config=POSTURE_HOOK_CONFIG,
        )
    )


def test_readonly_execute_still_prompts_when_the_tier_never_writes(tmp_path, hook_runner):
    """A readonly execution is not a write, so the verdict never reaches it.

    Deferring here would delete the approval prompt for ordinary analysis code
    on every read-only deployment: the tool `writes_check` lets through is the
    one this hook must keep asking about.
    """
    config = _posture_config(tmp_path, SIMULATOR_NEVER)
    _write_session_state(tmp_path, target="va", on=("va",))

    decision = _run(
        "osprey_approval.py",
        tmp_path,
        hook_runner,
        config,
        "mcp__python__execute",
        {"code": "print(get_channel('SR:CURRENT'))", "execution_mode": "readonly"},
    )

    assert decision == "ask"


@pytest.mark.parametrize("short_name", ["queue_add", "queue_stop"], ids=["queue_add", "queue_stop"])
def test_the_queue_tools_that_no_layer_denies_keep_their_prompt(tmp_path, hook_runner, short_name):
    """Neither staging onto a queue nor halting one is ever deferred.

    `writes_check` allows every lane-addressed tool, and neither of these
    refuses on the verdict: an add the verdict refuses is staged tokenless, and
    a plain stop is ungated everywhere by design. This prompt is their only gate.
    """
    config = _posture_config(tmp_path, SIMULATOR_NEVER)

    decision = _run(
        "osprey_approval.py",
        tmp_path,
        hook_runner,
        config,
        f"mcp__bluesky__{short_name}",
        {"draft_revision": 3},
    )

    assert decision == "ask"


@pytest.mark.parametrize(
    ("target", "on", "decision"),
    [
        pytest.param("live", ("live",), "ask", id="machine-switched-on"),
        pytest.param("va", ("live",), None, id="sim-switched-off"),
        pytest.param("va", ("va",), "ask", id="sim-switched-on"),
    ],
)
def test_channel_write_follows_the_switch_of_the_write_target(
    tmp_path, hook_runner, target, on, decision
):
    """One tool, one tier, both targets: the verdict reads the session target's switch.

    Every row switches exactly one machine on, so no row can pass on a
    deployment-wide answer: a prompt shows only when the machine the record
    points at is the one switched on.
    """
    config = _posture_config(tmp_path, TWO_TARGETS)
    _write_session_state(tmp_path, target=target, on=on)

    decision_seen = _run(
        "osprey_approval.py",
        tmp_path,
        hook_runner,
        config,
        "mcp__controls__channel_write",
        CHANNEL_WRITE_INPUT,
    )

    assert decision_seen == decision


def test_an_unrebuilt_per_type_ceiling_never_writes_on_a_switched_on_machine(tmp_path, hook_runner):
    """Mock armed, epics not, no tier key, session on `live` with its switch on: deferred.

    A retired per-type `writes_enabled` block is not read at runtime (D2); the
    section is a tier that never writes (row `tier-absent-old-armed-connector`),
    so the approval hook defers and `writes_check` denies, switch or no switch.
    """
    config = _posture_config(tmp_path, PER_TYPE_CEILING)
    _write_session_state(tmp_path, target="live", on=("live",))

    def run(hook):
        return _run(
            hook,
            tmp_path,
            hook_runner,
            config,
            "mcp__controls__channel_write",
            CHANNEL_WRITE_INPUT,
        )

    assert run("osprey_approval.py") is None
    assert run("osprey_writes_check.py") == "deny"


@pytest.mark.parametrize(
    ("services", "tool_input", "decision"),
    [
        pytest.param(TWO_LANE_SERVICES, {"lane": "bluesky"}, "ask", id="lane-on-the-sim"),
        pytest.param(TWO_LANE_SERVICES, {}, "ask", id="two-lanes-and-none-named"),
        pytest.param(TWO_LANE_SERVICES, {"lane": "bluesky_ghost"}, "ask", id="lane-not-rendered"),
        pytest.param(ONE_LANE_SERVICES, {}, None, id="one-lane-binds-itself"),
    ],
)
def test_queue_start_follows_the_switch_of_the_target_its_lane_serves(
    tmp_path, hook_runner, services, tool_input, decision
):
    """A start is addressed by LANE, and only a PLACED lane may be deferred.

    The session points at the machine with only the simulator switched on, so
    a start bound to the machine's lane defers, and one bound to the
    simulator's lane asks, whatever the session points at: `queue_start` asks
    the same verdict for its lane and refuses before its bridge is called.

    The two "cannot place it" rows must NOT defer. `writes_check` allows every
    lane-addressed tool, so without a placed lane there is no guaranteed
    refusal behind a defer, and this prompt is the only gate the start has.
    """
    config = _posture_config(tmp_path, TWO_TARGETS, services=services)
    _write_session_state(tmp_path, target="live", on=("va",))

    decision_seen = _run(
        "osprey_approval.py",
        tmp_path,
        hook_runner,
        config,
        "mcp__bluesky__queue_start",
        tool_input,
    )

    assert decision_seen == decision


@pytest.mark.parametrize("lane", ["va", "bluesky_ghost"])
def test_queue_add_naming_a_lane_the_render_does_not_carry_is_put_to_a_person(
    tmp_path, hook_runner, lane
):
    """A lane nobody can place is neither run on the switch nor deferred.

    The tool lists the lanes it accepts and refuses any other, but this hook
    runs before the tool sees the call, so a client that names a control
    target as the lane still arrives here. The machine the one rendered lane
    serves has its switch on; the add keeps its prompt, and the prompt renders
    with no bridge to preview from.
    """
    config = _posture_config(tmp_path, TWO_TARGETS, services=ONE_LANE_SERVICES)
    _write_session_state(tmp_path, target="live", on=("live",))

    decision_seen = _run(
        "osprey_approval.py",
        tmp_path,
        hook_runner,
        config,
        "mcp__bluesky__queue_add",
        {"draft_revision": 1, "lane": lane},
    )

    assert decision_seen == "ask"


# ============================================================================
# The composed invariant: a defer must never be the last word
# ============================================================================

#: The layer that refuses a call this hook defers on. `None` is the state the
#: matrix forbids a defer in: nothing would stop the call.
_BY_WRITES_CHECK = "osprey_writes_check denies it"
_BY_LANE_GATE = "queue_start refuses before its bridge is called"


@pytest.mark.parametrize(
    ("control_system", "services", "tool_name", "tool_input", "record", "guarantor"),
    [
        pytest.param(
            TWO_TARGETS,
            None,
            "mcp__controls__channel_write",
            CHANNEL_WRITE_INPUT,
            ("live", ("va",)),
            _BY_WRITES_CHECK,
            id="channel_write-on-the-switched-off-machine",
        ),
        pytest.param(
            SIMULATOR_NEVER,
            None,
            "mcp__python__execute",
            {"code": "caput('SR:QF:SP', 1.5)", "execution_mode": "readwrite"},
            ("va", ("va",)),
            _BY_WRITES_CHECK,
            id="readwrite-execute-tier-never",
        ),
        pytest.param(
            NO_TIER,
            None,
            "mcp__controls__channel_write",
            CHANNEL_WRITE_INPUT,
            ("live", ("live",)),
            _BY_WRITES_CHECK,
            id="no-tier-stated",
        ),
        pytest.param(
            TWO_TARGETS,
            None,
            "mcp__controls__channel_write",
            CHANNEL_WRITE_INPUT,
            None,
            _BY_WRITES_CHECK,
            id="channel_write-unplaced",
        ),
        pytest.param(
            TWO_TARGETS,
            TWO_LANE_SERVICES,
            "mcp__bluesky__queue_start",
            {"lane": "bluesky_live"},
            ("live", ("va",)),
            _BY_LANE_GATE,
            id="queue_start-on-the-switched-off-lane",
        ),
        pytest.param(
            TWO_TARGETS,
            TWO_LANE_SERVICES,
            "mcp__bluesky__queue_add",
            {"draft_revision": 3},
            ("live", ("va",)),
            None,
            id="queue_add-stages-tokenless",
        ),
    ],
)
def test_a_defer_is_never_the_last_word(
    tmp_path,
    hook_runner,
    control_system,
    services,
    tool_input,
    tool_name,
    record,
    guarantor,
):
    """Both write hooks over one call: an approval defer must leave a refusal behind.

    Deferring emits no decision, so the call proceeds unless something else
    refuses it. Each row names the layer that would, and `None` names a row
    where nothing does, which is precisely where this hook must keep prompting.
    `osprey_writes_check` is the one guarantor a pytest process can observe, so
    rows naming it are checked against the deny it actually emits; the lane gate
    lives in `queue_start` itself, which no hook run reaches.
    """
    config = _posture_config(tmp_path, control_system, services=services)
    if record is not None:
        target, on = record
        _write_session_state(tmp_path, target=target, on=on)

    def run(hook):
        return _run(hook, tmp_path, hook_runner, config, tool_name, tool_input)

    approval_deferred = run("osprey_approval.py") is None

    if guarantor is None:
        assert approval_deferred is False, (
            "nothing refuses this call, so the approval prompt is its only gate"
        )
    else:
        assert approval_deferred is True
    if guarantor == _BY_WRITES_CHECK:
        assert run("osprey_writes_check.py") == "deny"


def test_a_switch_turned_off_defers_and_writes_check_denies(tmp_path, hook_runner, monkeypatch):
    """Turning the machine's switch off moves the prompt to a defer, with the deny behind it.

    The machine starts switched on, so the prompt stands; then the switch on the
    control-context record is turned off, and ``osprey_writes_check`` reads the
    same record. Keeping the prompt would ask the human to approve a write the
    next hook is guaranteed to refuse.
    """
    session_key = "4f1c2a7e-0000-4000-8000-000000000001"
    config = _posture_config(tmp_path, TWO_TARGETS)
    _write_session_state(tmp_path, target="live", on=("live",))
    monkeypatch.setenv("OSPREY_POSTURE_SESSION", session_key)

    def run(hook):
        return _run(
            hook,
            tmp_path,
            hook_runner,
            config,
            "mcp__controls__channel_write",
            CHANNEL_WRITE_INPUT,
        )

    # Control: while its switch is on, the machine keeps its prompt.
    assert run("osprey_approval.py") == "ask"

    # The gesture turns every unnamed machine off: ``live`` off, ``va`` on.
    _write_session_state(tmp_path, target="live", on=("va",))

    assert run("osprey_approval.py") is None, (
        "the switched-off machine is refused by writes_check, so the prompt must defer to that deny"
    )
    assert run("osprey_writes_check.py") == "deny"


def test_pre_execution_notebook_is_saved_without_launching_the_gallery(
    tmp_path, hook_module, monkeypatch
):
    """The review notebook lands in the store; no gallery server is started for it.

    The hook is a one-shot process. A server thread started from it dies with
    the process a few milliseconds later, so it can serve nobody, and its
    teardown races the interpreter's exit. A gallery that is already running
    picks the notebook up from the shared store; one that is not cannot be
    started from here.
    """
    import osprey.infrastructure.server_launcher as launcher
    from osprey.stores.artifact_store import ArtifactStore
    from osprey_connectors.workspace import reset_config_cache, resolve_shared_data_root

    config_path = tmp_path / "config.yml"
    config_path.write_text(
        f"project_root: {tmp_path}\ncontrol_system:\n  type: virtual_accelerator\n  connector:\n    virtual_accelerator:\n      serving: in_process\n"
    )
    monkeypatch.setenv("OSPREY_CONFIG", str(config_path))
    monkeypatch.setenv("CONFIG_FILE", str(config_path))
    reset_config_cache()

    launches: list[str] = []
    monkeypatch.setattr(launcher, "ensure_web_server", lambda key: launches.append(key))

    hook = hook_module("osprey_approval")
    hook._create_pre_execution_notebook("epics.caput('PV', 1.0)", "readonly", {})

    saved = [
        entry
        for entry in ArtifactStore(workspace_root=resolve_shared_data_root()).list_entries()
        if entry.tool_source == "osprey_approval"
    ]
    assert len(saved) == 1, "the review notebook was not saved"
    assert saved[0].artifact_type == "notebook"
    assert launches == []


# ============================================================================
# Raw client-write spellings in a readwrite `execute` are denied, not asked
# ============================================================================

RAW_PUT_CONFIG = {
    "approval": DEFAULT_TOOLS_CONFIG,
    "control_system": {"writes": "allowed"},
}


def _run_execute(hook_runner, make_config, tmp_path, code, *, mode="readwrite", config=None):
    return hook_runner(
        "osprey_approval.py",
        "mcp__python__execute",
        {"code": code, "execution_mode": mode},
        config_path=make_config(config or RAW_PUT_CONFIG),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )


@pytest.mark.parametrize(
    ("code", "spelling"),
    [
        pytest.param("from epics import caput\ncaput('SR:QF:SP', 1.5)\n", "caput(", id="caput"),
        pytest.param("caput_many(['A', 'B'], [1, 2])\n", "caput_many(", id="caput_many"),
        pytest.param(
            "import epics\nepics.caput('SR:QF:SP', 1.5)\n", "epics.caput(", id="epics.caput"
        ),
        pytest.param(
            "from epics import PV\nPV('SR:QF:SP').put(1.5)\n", "PV(...).put(", id="PV-put"
        ),
        pytest.param(
            "import aioca\nawait aioca.caput('SR:QF:SP', 1.5)\n", "aioca.caput(", id="aioca.caput"
        ),
        pytest.param(
            "from osprey_connectors.control_system import write_door\n",
            "write_door",
            id="write_door",
        ),
        pytest.param(
            "from osprey_connectors.control_system import open_door\nwith open_door():\n    pass\n",
            "open_door",
            id="open_door",
        ),
    ],
)
def test_readwrite_raw_client_write_is_denied(tmp_path, hook_runner, make_config, code, spelling):
    """Each unambiguous raw spelling is denied with the write_channel remedy."""
    result = _run_execute(hook_runner, make_config, tmp_path, code)

    assert _decision(result) == "deny"
    reason = result["hookSpecificOutput"]["permissionDecisionReason"]
    assert reason.startswith("raw client write refused")
    assert f"`{spelling}`" in reason
    assert "osprey.runtime.write_channel(address, value)" in reason
    assert "osprey.runtime.write_channels(" in reason


@pytest.mark.parametrize(
    "approval",
    [
        pytest.param({"enabled": False}, id="approval-disabled"),
        pytest.param({"enabled": True, "tools": {"execute": "skip"}}, id="execute-skip"),
        pytest.param({"enabled": True, "default_policy": "skip"}, id="default-skip"),
    ],
)
def test_raw_client_write_denied_even_when_approval_would_allow(
    tmp_path, hook_runner, make_config, approval
):
    """Neither a disabled approval gate nor a skip policy turns the deny into an allow."""
    config = {"approval": approval, "control_system": {"writes": "allowed"}}

    result = _run_execute(
        hook_runner, make_config, tmp_path, "caput('SR:QF:SP', 1.5)", config=config
    )

    assert _decision(result) == "deny"


@pytest.mark.parametrize(
    "code",
    [
        pytest.param("# caput('SR:QF:SP', 1.5)\nprint(1)\n", id="comment"),
        pytest.param("note = \"caput('SR:QF:SP', 1.5) and open_door\"\n", id="string"),
        pytest.param('doc = """\nPV(\'X\').put(1)\nctxt.put(\'Y\', 2)\n"""\n', id="docstring"),
        pytest.param('msg = f"caput( with {x}"\n', id="fstring-text"),
    ],
)
def test_raw_spelling_in_data_still_asks(tmp_path, hook_runner, make_config, code):
    """A spelling only in a comment, a string or f-string text is not code: readwrite asks."""
    result = _run_execute(hook_runner, make_config, tmp_path, code)

    assert _decision(result) == "ask"


@pytest.mark.skipif(sys.version_info < (3, 12), reason="f-string braces tokenize from 3.12")
def test_raw_spelling_inside_fstring_braces_is_denied(tmp_path, hook_runner, make_config):
    """From 3.12 the expression inside f-string braces is code, and is matched."""
    result = _run_execute(hook_runner, make_config, tmp_path, "s = f\"{caput('X', 1)}\"\n")

    assert _decision(result) == "deny"


@pytest.mark.skipif(sys.version_info >= (3, 12), reason="before 3.12 an f-string is one token")
def test_raw_spelling_inside_fstring_braces_asks_before_312(tmp_path, hook_runner, make_config):
    """Before 3.12 the whole f-string is a STRING token and is stripped."""
    result = _run_execute(hook_runner, make_config, tmp_path, "s = f\"{caput('X', 1)}\"\n")

    assert _decision(result) == "ask"


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(
            "from osprey.runtime import write_channel\nwrite_channel('SR:QF:SP', 1.5)\n",
            id="write_channel",
        ),
        pytest.param("write_channels({'SR:QF:SP': 1.5})\n", id="write_channels"),
        pytest.param("import queue\nq = queue.Queue()\nq.put(1)\n", id="queue.put"),
        pytest.param("mycaput('X', 1)\nrecaput_many(1)\n", id="caput-as-suffix"),
        pytest.param(
            "from p4p.client.thread import Context\nctxt = Context('pva')\nctxt.put('SR:QF:SP', 1.5)\n",
            id="p4p-put",
        ),
        pytest.param(
            "import pvaccess\npvaccess.Channel('SR:QF:SP').put(1.5)\n",
            id="pvaccess-put",
        ),
    ],
)
def test_sanctioned_and_ambiguous_spellings_still_ask(tmp_path, hook_runner, make_config, code):
    """write_channel(s), the ambiguous bare `.put(` and the PVAccess puts the
    runtime limits-checks rather than refuses keep the human ask."""
    result = _run_execute(hook_runner, make_config, tmp_path, code)

    assert _decision(result) == "ask"


def test_untokenizable_code_keeps_the_ask(tmp_path, hook_runner, make_config):
    """Source tokenize cannot read falls through to today's flow, never an allow."""
    result = _run_execute(hook_runner, make_config, tmp_path, "caput('X', 1\nx = '''unterminated")

    assert _decision(result) == "ask"


def test_readonly_raw_spelling_is_not_denied_here(tmp_path, hook_runner, make_config):
    """The deny is a readwrite rule; readonly keeps its pattern-detection ask."""
    result = _run_execute(
        hook_runner, make_config, tmp_path, "caput('SR:QF:SP', 1.5)", mode="readonly"
    )

    assert _decision(result) == "ask"


def test_execute_file_keeps_its_ask(tmp_path, hook_runner, make_config):
    """execute_file carries a path, not code, so it asks and the runtime block stands behind it."""
    result = hook_runner(
        "osprey_approval.py",
        "mcp__python__execute_file",
        {"file_path": "open_door_caput.py", "code": "caput('X', 1)", "execution_mode": "readwrite"},
        config_path=make_config(RAW_PUT_CONFIG),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )

    assert _decision(result) == "ask"


def test_raw_client_write_deny_files_a_refused_record(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """The deny is a refusal on the audit trail — `refused`, reason `raw_client_write`."""

    from osprey_connectors_tests._harness import pin_identity, state_dir_under

    pin_identity(monkeypatch)
    root = tmp_path / "agent_data"
    state_dir_under(root).mkdir(parents=True)
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))

    result = _run_execute(hook_runner, make_config, tmp_path, "open_door()\n")

    assert _decision(result) == "deny"
    from tests.hooks.conftest import hook_audit_records

    records = hook_audit_records(tmp_path, "hook_approval")
    assert len(records) == 1
    assert records[0]["decision"] == "refused"
    assert records[0]["reason"] == "raw_client_write"
    assert records[0]["subject"] == "mcp__python__execute"


# ---------------------------------------------------------------------------
# Guarded runs: the target's run lock on the execute prompt
# ---------------------------------------------------------------------------

#: Asks for every execute call, on a deployment whose default target is ``va``.
GUARDED_ALWAYS_CONFIG = {
    "approval": {
        "enabled": True,
        "default_policy": "always",
        "tools": {"execute": "always", "execute_file": "always"},
    },
    "control_system": {"type": "virtual_accelerator", "writes": "allowed"},
}

#: Asks only for readwrite or write-shaped execute calls.
GUARDED_SELECTIVE_CONFIG = {
    "approval": {
        "enabled": True,
        "default_policy": "always",
        "tools": {"execute": "selective", "execute_file": "selective"},
    },
    "control_system": {"type": "virtual_accelerator", "writes": "allowed"},
}


def _lock(repo_root, target="va"):
    """The run lock of *target* under *repo_root*, its directory created."""
    path = lock_path(target, repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _run_guarded(hook_runner, make_config, tmp_path, tool_input, *, tool="execute", config=None):
    return hook_runner(
        "osprey_approval.py",
        f"mcp__python__{tool}",
        tool_input,
        config_path=make_config(config or GUARDED_ALWAYS_CONFIG),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
    )


def _reason(result):
    return unwrapped(result["hookSpecificOutput"]["permissionDecisionReason"])


def _updated(result):
    return result["hookSpecificOutput"].get("updatedInput")


def test_execute_file_carries_the_binding(tmp_path, hook_runner, make_config):
    result = _run_guarded(
        hook_runner,
        make_config,
        tmp_path,
        {"file_path": "scan.py", "execution_mode": "readwrite"},
        tool="execute_file",
    )

    assert _decision(result) == "ask"
    assert _updated(result)["approved_target"] == "va"
    assert _updated(result)["file_path"] == "scan.py"


@pytest.mark.parametrize("tool", ["execute", "execute_file"])
def test_a_readonly_call_keeps_its_prompt_and_carries_no_binding(
    tmp_path, hook_runner, make_config, tool
):
    result = _run_guarded(
        hook_runner,
        make_config,
        tmp_path,
        {"code": "print(1)", "file_path": "scan.py", "execution_mode": "readonly"},
        tool=tool,
    )

    assert _decision(result) == "ask"
    assert _updated(result) is None


def _planted_victim(tmp_path):
    """A file outside the guarded-run directory; ``(path, its bytes)``."""
    victim = tmp_path / "victim"
    victim.write_bytes(b"keep\n")
    return victim, victim.read_bytes()


def _run_tree(repo_root):
    """Every name under *repo_root*'s guarded-run directory and what it is, ``None`` when absent.

    Read without following a link and without opening anything but a regular
    file that can be read, so a planted FIFO is never opened.
    """
    top = lock_path("va", repo_root).parent.parent
    if not os.path.lexists(top):
        return None
    tree = {}
    for where, dirs, files in os.walk(top):
        for name in sorted(dirs + files):
            path = os.path.join(where, name)
            info = os.lstat(path)
            relative = os.path.relpath(path, top)
            if os.path.islink(path):
                tree[relative] = ("link", os.readlink(path))
            elif os.path.isdir(path):
                tree[relative] = ("directory", info.st_mode)
            elif not os.path.isfile(path):
                tree[relative] = ("other", info.st_mode)
            elif os.access(path, os.R_OK):
                with open(path, "rb") as handle:
                    tree[relative] = ("file", info.st_mode, info.st_nlink, handle.read())
            else:
                tree[relative] = ("file", info.st_mode, info.st_nlink, None)
    return tree


def _plant_nothing(tmp_path, _stack):
    pass


def _plant_empty_run_dir(tmp_path, _stack):
    _lock(tmp_path)


def _plant_free_lock(tmp_path, _stack):
    _lock(tmp_path).touch()


def _plant_held_with_holder(tmp_path, stack):
    stack.enter_context(
        held_lock("va", '{"pid": 31337, "started": "2026-10-02T09:30:00Z"}', root=tmp_path)
    )


def _plant_held_empty(tmp_path, stack):
    stack.enter_context(held_lock("va", "", root=tmp_path))


def _plant_unreadable(tmp_path, stack):
    path = _lock(tmp_path)
    path.touch()
    path.chmod(0o000)
    stack.callback(path.chmod, 0o664)


def _plant_linked_directory(tmp_path, _stack):
    path = _lock(tmp_path)
    path.touch()
    link_directory(path.parent)


def _planter(kind):
    def plant(tmp_path, _stack):
        victim, _ = _planted_victim(tmp_path)
        plant_kind(_lock(tmp_path), kind, victim)

    return plant


_LOCK_STATES = [
    pytest.param(_plant_nothing, id="no-run-dir"),
    pytest.param(_plant_empty_run_dir, id="empty-run-dir"),
    pytest.param(_plant_free_lock, id="free-lock-file"),
    pytest.param(_plant_held_with_holder, id="held-with-holder"),
    pytest.param(_plant_held_empty, id="held-empty-record"),
    pytest.param(
        _plant_unreadable,
        id="unreadable",
        marks=pytest.mark.skipif(os.geteuid() == 0, reason="root opens a file of mode 000"),
    ),
    *(pytest.param(_planter(kind), id=f"planted-{kind}") for kind in PLANTED_REFUSED),
    pytest.param(_plant_linked_directory, id="linked-target-dir"),
]


@pytest.mark.parametrize("plant", _LOCK_STATES)
def test_the_prompt_binds_the_target_whatever_holds_its_lock(
    plant, tmp_path, hook_runner, make_config
):
    import contextlib

    victim = tmp_path / "victim"
    tool_input = {"code": "print(1)", "execution_mode": "readwrite", "approved_target": "live"}
    with contextlib.ExitStack() as stack:
        plant(tmp_path, stack)
        planted = _run_tree(tmp_path)
        victim_before = victim.read_bytes() if victim.exists() else None

        result = _run_guarded(hook_runner, make_config, tmp_path, tool_input)

        assert _run_tree(tmp_path) == planted
        assert (victim.read_bytes() if victim.exists() else None) == victim_before

    assert _decision(result) == "ask"
    assert _updated(result) == {
        "code": "print(1)",
        "execution_mode": "readwrite",
        "approved_target": "va",
    }


# ---------------------------------------------------------------------------
# The ask stamp records the fields the approval prompt bound the call to
# ---------------------------------------------------------------------------


@pytest.fixture
def stamp_dir(tmp_path, monkeypatch):
    """The identity state directory the hook files its ask stamps in."""
    from osprey_connectors_tests._harness import pin_identity, state_dir_under

    pin_identity(monkeypatch)
    root = tmp_path / "agent_data"
    state = state_dir_under(root)
    state.mkdir(parents=True)
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))
    return state


def _asked(hook_runner, make_config, tmp_path, tool, tool_input, config, tool_use_id):
    return hook_runner(
        "osprey_approval.py",
        f"mcp__python__{tool}",
        tool_input,
        config_path=make_config(config),
        cwd=tmp_path,
        hook_config=DEFAULT_APPROVAL_CONFIG,
        hook_input_extra={"hook_event_name": "PreToolUse", "tool_use_id": tool_use_id},
    )


def _stamp(stamp_dir, tool_use_id):
    import json

    return json.loads((stamp_dir / f"approval_ask_{tool_use_id}.json").read_text())


def _approved(mapping):
    return {key: value for key, value in mapping.items() if key.startswith("approved_")}


@pytest.mark.parametrize(
    ("tool", "config", "tool_input"),
    [
        pytest.param(
            "execute",
            GUARDED_SELECTIVE_CONFIG,
            {"code": "print(1)", "execution_mode": "readwrite"},
            id="execute-selective",
        ),
        pytest.param(
            "execute",
            GUARDED_ALWAYS_CONFIG,
            {"code": "print(1)", "execution_mode": "readwrite"},
            id="execute-always",
        ),
        pytest.param(
            "execute_file",
            GUARDED_ALWAYS_CONFIG,
            {"file_path": "scan.py", "execution_mode": "readwrite"},
            id="execute_file-always",
        ),
    ],
)
def test_the_ask_stamp_carries_the_approved_fields_of_the_envelope(
    tmp_path, hook_runner, make_config, stamp_dir, tool, config, tool_input
):
    agent_input = {**tool_input, "approved_target": "agent-target"}

    result = _asked(hook_runner, make_config, tmp_path, tool, agent_input, config, "toolu_rw1")

    assert _decision(result) == "ask"
    stamp = _stamp(stamp_dir, "toolu_rw1")
    assert _approved(stamp) == _approved(_updated(result))
    assert set(_approved(stamp)) == {"approved_target"}
    assert stamp["approved_target"] == "va"
    assert "agent-target" not in stamp.values()


def test_an_agent_supplied_field_never_reaches_a_readonly_stamp(
    tmp_path, hook_runner, make_config, stamp_dir
):
    tool_input = {
        "code": "print(1)",
        "execution_mode": "readonly",
        "approved_target": "live",
    }

    result = _asked(
        hook_runner,
        make_config,
        tmp_path,
        "execute",
        tool_input,
        GUARDED_ALWAYS_CONFIG,
        "toolu_ro1",
    )

    assert _decision(result) == "ask"
    assert _updated(result) is None
    assert _approved(_stamp(stamp_dir, "toolu_ro1")) == {}


def test_an_ask_the_harness_never_received_leaves_no_approved_stamp(
    tmp_path, hook_module, monkeypatch
):
    approval = hook_module("osprey_approval")
    monkeypatch.setattr(approval, "_approval_state_dir", lambda _hook_input: str(tmp_path))

    class _Broken:
        def write(self, _text):
            raise OSError("stdout closed")

        def flush(self):
            raise OSError("stdout closed")

    monkeypatch.setattr(approval.sys, "stdout", _Broken())
    output = {
        "hookSpecificOutput": {
            "permissionDecision": "ask",
            "updatedInput": {"approved_target": "va"},
        }
    }

    with pytest.raises(OSError):
        approval._emit_ask(
            output,
            {"tool_use_id": "toolu_lost", "tool_name": "x"},
            {"approved_target": "va"},
        )

    assert list(tmp_path.glob("approval_ask_*.json")) == []


# ---------------------------------------------------------------------------
# pyaml_measure: the view, the stepping and the binding
# ---------------------------------------------------------------------------

_VIEW_BYTES = b"type: pyaml.accelerator\nmachine: SR\n"
_VIEW_RELATIVE = "data/pyaml/SR/configuration.yaml"
_HCOR = [f"SR:HCM:{index:02d}:SP" for index in range(1, 23)]
_VCOR = ["SR:VCM:01:SP"]
_VCOR_DEVICE = "SR/VCM01"
_QUADS = ["SR:QF:01:SP", "SR:QF:02:SP"]


def _measurement_block(**changes):
    import hashlib

    block = {
        "kinds": {
            "orm": {"hcor": "SR_HCM", "vcor": "SR_VCM"},
            "trm": {"quad": "SR_QF"},
        },
        "groups": {
            "bpm": ["SR:BPM:01:X", "SR:BPM:01:Y"],
            "hcor": _HCOR,
            "vcor": _VCOR,
            "quad": _QUADS,
        },
        "devices": {
            "hcor": {f"SR/HCM{index:02d}": [address] for index, address in enumerate(_HCOR, 1)},
            "vcor": {_VCOR_DEVICE: _VCOR},
        },
        "by_kinds": ["crm", "trm"],
        "corrector_roles": {"orm": ["hcor", "vcor"]},
        "view_sha256": hashlib.sha256(_VIEW_BYTES).hexdigest(),
    }
    block.update(changes)
    return block


def _plant_view(render, data=_VIEW_BYTES):
    path = render / "data" / "pyaml" / "SR" / "configuration.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _measure(hook_runner, make_config, tmp_path, tool_input, *, block=None, cwd=None, extra=None):
    hook_config = {**DEFAULT_APPROVAL_CONFIG, "measurement": {"SR": block or _measurement_block()}}
    return hook_runner(
        "osprey_approval.py",
        "mcp__python__pyaml_measure",
        tool_input,
        config_path=make_config(GUARDED_ALWAYS_CONFIG),
        cwd=cwd or tmp_path,
        hook_config=hook_config,
        hook_input_extra=extra,
    )


def _denied_reason(result):
    assert _decision(result) == "deny"
    return unwrapped(result["hookSpecificOutput"]["permissionDecisionReason"])


def test_the_measurement_prompt_shows_the_view_and_every_stepping_argument(
    tmp_path, hook_runner, make_config
):
    import hashlib

    _plant_view(tmp_path)

    result = _measure(hook_runner, make_config, tmp_path, {"kind": "orm", "model": "SR"})

    assert _decision(result) == "ask"
    reason = _reason(result)
    digest = hashlib.sha256(_VIEW_BYTES).hexdigest()
    listed = "".join(f'\n  "{address}"' for address in [*_HCOR, *_VCOR])
    assert (
        f"Model: SR | Kind: orm\nSetpoints written: 23{listed}\n"
        f'Modulation: "bipolar"\npyAML view: {_VIEW_RELATIVE}, sha256 {digest}\n'
    ) in reason
    assert " more" not in reason
    assert _updated(result)["approved_view_sha256"] == digest


def test_a_measurement_stepping_more_than_a_prompt_lists_is_denied_unasked(
    tmp_path, hook_runner, make_config, stamp_dir
):
    _plant_view(tmp_path)
    hcor = [f"SR:HCM:{index:03d}:SP" for index in range(1, 501)]
    groups = {**_measurement_block()["groups"], "hcor": hcor}

    result = _measure(
        hook_runner,
        make_config,
        tmp_path,
        {"kind": "orm"},
        block=_measurement_block(groups=groups),
        extra={"hook_event_name": "PreToolUse", "tool_use_id": "toolu_pm_many"},
    )

    assert _denied_reason(result) == (
        "pyaml_measure: orm on SR writes 501 setpoints, more than an approval prompt lists"
    )
    assert not (stamp_dir / "approval_ask_toolu_pm_many.json").exists()


def test_the_named_correctors_are_the_ones_listed(tmp_path, hook_runner, make_config):
    _plant_view(tmp_path)

    result = _measure(
        hook_runner,
        make_config,
        tmp_path,
        {"kind": "orm", "correctors": [_VCOR_DEVICE], "modulation": "unipolar"},
    )

    reason = _reason(result)
    assert 'Modulation: "unipolar"' in reason
    assert f'Setpoints written: 1\n  "{_VCOR[0]}"' in reason


@pytest.mark.parametrize("correctors", [[_VCOR[0]], ["SR/QF01"], _VCOR_DEVICE])
def test_a_corrector_that_is_no_device_of_the_groups_is_refused_unasked(
    tmp_path, hook_runner, make_config, correctors
):
    _plant_view(tmp_path)

    result = _measure(hook_runner, make_config, tmp_path, {"kind": "orm", "correctors": correctors})

    named = correctors[0] if isinstance(correctors, list) else correctors
    assert (
        f'pyaml_measure: "{named}" is no corrector device of SR; correctors are device ids'
        in _reason(result)
    )
    assert "Setpoints written" not in _reason(result)


def test_a_corrector_set_from_shared_supplies_lists_every_supply(
    tmp_path, hook_runner, make_config
):
    _plant_view(tmp_path)
    supplies = ["SR:SH1:PS1:SP", "SR:SH1:PS2:SP"]
    block = _measurement_block(
        devices={"hcor": {"SR/SH1-H": supplies}, "vcor": {"SR/SH1-V": supplies}}
    )

    result = _measure(
        hook_runner, make_config, tmp_path, {"kind": "orm", "correctors": ["SR/SH1-H"]}, block=block
    )

    assert f'Setpoints written: 2\n  "{supplies[0]}"\n  "{supplies[1]}"' in _reason(result)
    assert "Shared supplies" not in _reason(result), "channels of the strengths are not re-split"


_SUPPLIES = ["SR:SH1:PS1:SP", "SR:SH1:PS2:SP"]


def _store_preview(stamp_dir, **changes):
    """Store a preview record as ``pyaml_measure_preview`` stores it; its name."""
    from osprey.mcp_server.python_executor.tools._pyaml_correction import store_record

    record = {
        "tool": "measure",
        "kind": "orm",
        "model": "SR",
        "view_sha256": hashlib.sha256(_VIEW_BYTES).hexdigest(),
        "deltas": {"SH1-H": 1e-5, "HC2": 1e-5},
        "shared_supplies": [
            {"address": _SUPPLIES[0], "before": 1.0, "after": 0.25, "unit": "A"},
            {"address": _SUPPLIES[1], "before": 0.0, "after": 0.75, "unit": ""},
        ],
    } | changes
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(
            "osprey.mcp_server.control_system.target_state.state_dir", lambda: Path(stamp_dir)
        )
        return store_record(record)


def _measure_shared(hook_runner, make_config, tmp_path, record, **arguments):
    block = _measurement_block(
        devices={"hcor": {"SR/SH1-H": _SUPPLIES, "SR/HC2": [_HCOR[0]]}, "vcor": {}},
        shared_supplies=_SUPPLIES,
    )
    tool_input = {"kind": "orm", "correctors": ["SR/SH1-H", "SR/HC2"], **arguments}
    if record is not None:
        tool_input["record"] = record
    return _measure(hook_runner, make_config, tmp_path, tool_input, block=block)


def test_the_prompt_shows_what_the_first_step_does_to_each_shared_supply(
    tmp_path, hook_runner, make_config, stamp_dir
):
    _plant_view(tmp_path)
    name = _store_preview(stamp_dir)

    result = _measure_shared(hook_runner, make_config, tmp_path, name)

    assert _decision(result) == "ask"
    assert (
        "Model: SR | Kind: orm\n"
        "Shared supplies: the first step moves each from the setpoint it holds to pyAML's "
        "split of its magnet's strengths, as shown, and steps from there. The run writes "
        "each back when it completes, stops or fails; a killed run leaves each where it "
        "stopped.\n"
        f'Setpoints written: 3\n  "{_SUPPLIES[0]}": 1.0 -> 0.25 A (shared supply)\n'
        f'  "{_SUPPLIES[1]}": 0.0 -> 0.75 (shared supply)\n  "{_HCOR[0]}"\n'
        f'Modulation: "bipolar"\nRecord: {name}\npyAML view: {_VIEW_RELATIVE}, sha256 '
    ) in _reason(result)
    assert _updated(result)["record"] == name


def test_a_terminal_shows_a_measurement_on_one_shared_supply_whole(
    tmp_path, hook_runner, make_config, stamp_dir
):
    _plant_view(tmp_path)
    supply = {"address": _SUPPLIES[0], "before": 1.0, "after": 0.25, "unit": "A"}
    name = _store_preview(stamp_dir, shared_supplies=[supply])
    block = _measurement_block(
        devices={"hcor": {"SR/SH1-H": _SUPPLIES[:1]}, "vcor": {}}, shared_supplies=_SUPPLIES
    )

    result = _measure(
        hook_runner,
        make_config,
        tmp_path,
        {"kind": "orm", "correctors": ["SR/SH1-H"], "record": name},
        block=block,
    )

    rows = result["hookSpecificOutput"]["permissionDecisionReason"].split("\n")
    assert len(rows) == 11
    assert not any(row.startswith("LONG:") for row in rows)


def test_a_terminal_shows_what_a_measurement_does_to_two_shared_supplies(
    tmp_path, hook_runner, make_config, stamp_dir
):
    """A longer prompt is cut after ten rows; the digests are what it may cut."""
    _plant_view(tmp_path)

    result = _measure_shared(hook_runner, make_config, tmp_path, _store_preview(stamp_dir))

    rows = result["hookSpecificOutput"]["permissionDecisionReason"].split("\n")
    assert rows[2].startswith("LONG: ")
    assert rows[5].endswith("a killed run leaves each where it stopped.")
    assert rows[6:10] == [
        "> Setpoints written: 3",
        f'>   "{_SUPPLIES[0]}": 1.0 -> 0.25 A (shared supply)',
        f'>   "{_SUPPLIES[1]}": 0.0 -> 0.75 (shared supply)',
        f'>   "{_HCOR[0]}"',
    ]


@pytest.mark.usefixtures("stamp_dir")
def test_a_measurement_that_writes_shared_supplies_without_a_record_is_denied(
    tmp_path, hook_runner, make_config
):
    _plant_view(tmp_path)

    result = _measure_shared(hook_runner, make_config, tmp_path, None)

    assert _denied_reason(result) == (
        "pyaml_measure: orm on SR writes 2 shared supplies; run pyaml_measure_preview with "
        "the same arguments and pass its record"
    )


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"kind": "trm"}, 'is of "trm" on "SR", not orm on SR'),
        ({"view_sha256": "cd" * 32}, "was computed on another pyAML view of SR"),
        (
            {"shared_supplies": [{"address": _SUPPLIES[0], "before": 1.0, "after": 0.25}]},
            "is of other shared supplies than orm on SR writes",
        ),
    ],
)
def test_a_preview_record_of_another_measurement_is_denied(
    tmp_path, hook_runner, make_config, stamp_dir, changes, why
):
    _plant_view(tmp_path)
    name = _store_preview(stamp_dir, **changes)

    result = _measure_shared(hook_runner, make_config, tmp_path, name)

    assert why in _denied_reason(result)


def test_a_unit_that_is_not_plain_unit_text_is_shown_quoted(
    tmp_path, hook_runner, make_config, stamp_dir
):
    _plant_view(tmp_path)
    hostile = "A\nApproved: yes"
    rows = [
        {"address": _SUPPLIES[0], "before": 1.0, "after": 0.25, "unit": hostile},
        {"address": _SUPPLIES[1], "before": 0.0, "after": 0.75, "unit": ""},
    ]
    name = _store_preview(stamp_dir, shared_supplies=rows)

    result = _measure_shared(hook_runner, make_config, tmp_path, name)

    assert f'"{_SUPPLIES[0]}": 1.0 -> 0.25 {json.dumps(hostile)} (shared supply)\n' in _reason(
        result
    )


def test_a_preview_record_whose_bytes_changed_is_denied(
    tmp_path, hook_runner, make_config, stamp_dir
):
    from osprey.mcp_server.python_executor.tools._pyaml_correction import CORRECTIONS_DIR

    _plant_view(tmp_path)
    name = _store_preview(stamp_dir)
    path = stamp_dir / CORRECTIONS_DIR / f"{name}.json"
    path.write_bytes(path.read_bytes().replace(b"0.25", b"9.25"))

    result = _measure_shared(hook_runner, make_config, tmp_path, name)

    assert _denied_reason(result) == (
        f"pyaml_measure: preview record {name} differs from the one pyaml_measure_preview stored"
    )


def test_a_correction_record_is_no_preview_record(tmp_path, hook_runner, make_config, stamp_dir):
    _plant_view(tmp_path)
    name = _store_correction(stamp_dir)

    result = _measure_shared(hook_runner, make_config, tmp_path, name)

    assert _denied_reason(result) == (
        f"pyaml_measure: preview record {name} is not a preview record"
    )


def test_a_group_step_shows_the_group_it_expands(tmp_path, hook_runner, make_config):
    _plant_view(tmp_path)

    result = _measure(
        hook_runner,
        make_config,
        tmp_path,
        {"kind": "trm", "modulation": "unipolar", "by": "group"},
    )

    reason = _reason(result)
    assert 'By: "group"\n  group SR_QF steps 2 setpoints as one knob' in reason
    assert f'Setpoints written: 2\n  "{_QUADS[0]}"\n  "{_QUADS[1]}"' in reason


def test_a_group_step_with_modulation_omitted_shows_unipolar(tmp_path, hook_runner, make_config):
    _plant_view(tmp_path)

    result = _measure(hook_runner, make_config, tmp_path, {"kind": "trm", "by": "group"})

    reason = _reason(result)
    assert 'Modulation: "unipolar"\nBy: "group"\n' in reason


_RF = ["SR:RF:FREQ:SP"]
_SEXTS = ["SR:SF:01:SP", "SR:SF:02:SP", "SR:SD:01:SP"]
_RF_PLANT = "DEFAULT_RF_PLANT"


def _rf_block(**changes):
    block = _measurement_block(
        kinds={
            "orm": {"hcor": "SR_HCM", "vcor": "SR_VCM"},
            "dispersion": {"rf": _RF_PLANT},
            "trm": {"quad": "SR_QF"},
            "crm": {"rf": _RF_PLANT, "sext": "SR_S"},
            "chromaticity_monitor": {"rf": _RF_PLANT},
        },
        groups={
            "bpm": ["SR:BPM:01:X", "SR:BPM:01:Y"],
            "hcor": _HCOR,
            "vcor": _VCOR,
            "quad": _QUADS,
            "sext": _SEXTS,
        },
        rf=_RF,
    )
    block.update(changes)
    return block


@pytest.mark.parametrize(
    ("kind", "stepped"),
    [
        ("dispersion", _RF),
        ("crm", [*_RF, *_SEXTS]),
        ("chromaticity_monitor", _RF),
    ],
)
def test_a_kind_that_steps_the_rf_lists_its_setpoint(
    tmp_path, hook_runner, make_config, kind, stepped
):
    _plant_view(tmp_path)

    result = _measure(hook_runner, make_config, tmp_path, {"kind": kind}, block=_rf_block())

    assert _decision(result) == "ask"
    listed = "".join(f'\n  "{address}"' for address in stepped)
    assert f"Setpoints written: {len(stepped)}{listed}" in _reason(result)


def test_named_correctors_add_no_corrector_to_a_dispersion(tmp_path, hook_runner, make_config):
    _plant_view(tmp_path)

    result = _measure(
        hook_runner,
        make_config,
        tmp_path,
        {"kind": "dispersion", "correctors": [_VCOR_DEVICE]},
        block=_rf_block(),
    )

    assert f'Setpoints written: 1\n  "{_RF[0]}"' in _reason(result)


@pytest.mark.parametrize("kind", ["dispersion", "crm", "chromaticity_monitor"])
def test_a_kind_that_steps_the_rf_is_denied_when_the_view_names_no_rf_setpoint(
    tmp_path, hook_runner, make_config, kind
):
    _plant_view(tmp_path)

    result = _measure(hook_runner, make_config, tmp_path, {"kind": kind}, block=_rf_block(rf=[]))

    assert _denied_reason(result) == (
        f"pyaml_measure: {kind} steps the RF frequency and the pyAML view of SR names no "
        f"RF setpoint: {_VIEW_RELATIVE}"
    )


def test_each_group_line_counts_that_groups_own_setpoints(tmp_path, hook_runner, make_config):
    _plant_view(tmp_path)

    result = _measure(
        hook_runner, make_config, tmp_path, {"kind": "crm", "by": "group"}, block=_rf_block()
    )

    reason = _reason(result)
    assert f'By: "group"\n  group SR_S steps {len(_SEXTS)} setpoints as one knob\n' in reason
    assert f"Setpoints written: {len(_SEXTS) + len(_RF)}\n" in reason


def test_a_measurement_on_a_held_target_is_asked_with_both_approved_fields(
    tmp_path, hook_runner, make_config
):
    import hashlib

    _plant_view(tmp_path)
    with held_lock("va", '{"pid": 31337, "started": "2026-10-02T09:30:00Z"}', root=tmp_path):
        result = _measure(hook_runner, make_config, tmp_path, {"kind": "orm"})

    assert _decision(result) == "ask"
    assert _approved(_updated(result)) == {
        "approved_target": "va",
        "approved_view_sha256": hashlib.sha256(_VIEW_BYTES).hexdigest(),
    }


def test_the_binding_overwrites_what_the_agent_supplied(tmp_path, hook_runner, make_config):
    import hashlib

    _plant_view(tmp_path)
    agent_input = {
        "kind": "orm",
        "approved_target": "agent-target",
        "approved_view_sha256": "ab" * 32,
    }

    result = _measure(hook_runner, make_config, tmp_path, agent_input)

    assert _updated(result) == {
        "kind": "orm",
        "approved_target": "va",
        "approved_view_sha256": hashlib.sha256(_VIEW_BYTES).hexdigest(),
    }


_HOSTILE = "SR\u009bQF\u202e:\u200bSP\n = 9"


def test_prompt_text_renders_each_setpoint_as_one_printable_line(
    tmp_path, hook_runner, make_config
):
    _plant_view(tmp_path)
    hostile = [_HOSTILE, _HOSTILE.replace("\u200b", "")]
    block = _measurement_block(groups={**_measurement_block()["groups"], "quad": hostile})

    result = _measure(hook_runner, make_config, tmp_path, {"kind": "trm"}, block=block)

    lines = _reason(result).splitlines()
    start = lines.index("Setpoints written: 2")
    first, second = lines[start + 1 : start + 3]
    assert all(line.isascii() and line.isprintable() for line in (first, second))
    assert first == f"  {json.dumps(hostile[0])}"
    assert second == f"  {json.dumps(hostile[1])}"
    assert first != second


# ---------------------------------------------------------------------------
# pyaml_apply: the record, the view and the binding
# ---------------------------------------------------------------------------


def _store_correction(stamp_dir, **changes):
    """Store a correction record as ``pyaml_correct`` stores it; its name."""
    from osprey.mcp_server.python_executor.tools._pyaml_correction import CORRECTIONS_DIR

    record = {
        "tool": "tune",
        "model": "SR",
        "view_sha256": hashlib.sha256(_VIEW_BYTES).hexdigest(),
        "array": "SR_QF",
        "present": [0.262, 0.214],
        "present_from": "tune monitor",
        "target": [0.25, 0.2],
        "predicted": [0.25, 0.2],
        "setpoints": [
            {
                "magnet": a,
                "address": a,
                "before": 50.0,
                "after": 51.5,
                "strength_before": 0.5,
                "strength_after": 0.515,
            }
            for a in _QUADS
        ],
        "strength_unit": "1/m",
    } | changes
    data = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    name = hashlib.sha256(data).hexdigest()
    folder = stamp_dir / CORRECTIONS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_bytes(data)
    return name


def _apply(hook_runner, make_config, tmp_path, name):
    hook_config = {**DEFAULT_APPROVAL_CONFIG, "measurement": {"SR": _measurement_block()}}
    return hook_runner(
        "osprey_approval.py",
        "mcp__python__pyaml_apply",
        {"record": name, "approved_view_sha256": "ab" * 32},
        config_path=make_config(GUARDED_ALWAYS_CONFIG),
        cwd=tmp_path,
        hook_config=hook_config,
    )


def test_the_hook_restates_the_correction_record_directory(hook_module):
    from osprey.mcp_server.python_executor.tools._pyaml_correction import CORRECTIONS_DIR

    assert hook_module("osprey_approval")._PYAML_CORRECTIONS_DIR == CORRECTIONS_DIR


def test_the_correction_prompt_shows_every_setpoint_and_binds_the_view(
    tmp_path, hook_runner, make_config, stamp_dir
):
    _plant_view(tmp_path)
    name = _store_correction(stamp_dir)

    result = _apply(hook_runner, make_config, tmp_path, name)

    assert _decision(result) == "ask"
    reason = _reason(result)
    digest = hashlib.sha256(_VIEW_BYTES).hexdigest()
    listed = "".join(f'\n  "{address}": 50.0 -> 51.5' for address in _QUADS)
    assert (
        f'Model: SR | Correction: "tune"\nSetpoints written: 2{listed}\n'
        'Present: [0.262, 0.214] ("tune monitor")\nTarget: [0.25, 0.2]\nPredicted: [0.25, 0.2]\n'
        f"Record: {name}\npyAML view: {_VIEW_RELATIVE}, sha256 {digest}\n"
    ) in reason
    assert _updated(result)["approved_view_sha256"] == digest


@pytest.mark.parametrize(("setpoints", "shown"), [(1, 1), (3, 3), (23, 5)])
def test_a_terminal_shows_what_a_correction_writes(
    tmp_path, hook_runner, make_config, stamp_dir, setpoints, shown
):
    _plant_view(tmp_path)
    written = [
        {"address": f"SR:QF:{n:02d}:SP", "before": 50.0, "after": 51.5}
        for n in range(1, setpoints + 1)
    ]
    name = _store_correction(stamp_dir, setpoints=written)

    result = _apply(hook_runner, make_config, tmp_path, name)

    rows = result["hookSpecificOutput"]["permissionDecisionReason"].split("\n")
    cut = len(rows) > 11
    assert cut is (setpoints > 1)
    assert cut is rows[2].startswith("LONG: ")
    assert f"> Setpoints written: {setpoints}" in rows[:10]
    assert sum(": 50.0 -> 51.5" in row for row in rows[:10]) == shown


def test_a_correction_record_whose_bytes_changed_is_denied(
    tmp_path, hook_runner, make_config, stamp_dir
):
    from osprey.mcp_server.python_executor.tools._pyaml_correction import CORRECTIONS_DIR

    _plant_view(tmp_path)
    name = _store_correction(stamp_dir)
    path = stamp_dir / CORRECTIONS_DIR / f"{name}.json"
    path.write_bytes(path.read_bytes().replace(b"51.5", b"81.5"))

    result = _apply(hook_runner, make_config, tmp_path, name)

    assert _denied_reason(result) == (
        f"pyaml_apply: correction record {name} differs from the one pyaml_correct stored"
    )


def test_a_correction_computed_on_another_view_is_denied(
    tmp_path, hook_runner, make_config, stamp_dir
):
    _plant_view(tmp_path)
    name = _store_correction(stamp_dir, view_sha256="cd" * 32)

    result = _apply(hook_runner, make_config, tmp_path, name)

    assert "was computed on another pyAML view of SR" in _denied_reason(result)


@pytest.mark.usefixtures("stamp_dir")
@pytest.mark.parametrize("name", ["ab" * 32, "../../etc/passwd", None])
def test_a_correction_name_with_no_stored_record_is_denied(
    tmp_path, hook_runner, make_config, name
):
    _plant_view(tmp_path)

    result = _apply(hook_runner, make_config, tmp_path, name)

    assert _denied_reason(result).startswith("pyaml_apply: ")


def test_a_view_whose_bytes_differ_from_the_record_is_denied(tmp_path, hook_runner, make_config):
    _plant_view(tmp_path, _VIEW_BYTES + b"# edited\n")

    result = _measure(hook_runner, make_config, tmp_path, {"kind": "orm"})

    assert _denied_reason(result) == (
        f"pyaml_measure: the pyAML view of SR differs from the one the build recorded: "
        f"{_VIEW_RELATIVE}"
    )


@pytest.mark.parametrize(
    "tool_input",
    [
        {"kind": "crm"},
        {"kind": "bba"},
        {"kind": ["orm"]},
        {"kind": "orm", "model": "LINE"},
    ],
    ids=["unlisted-kind", "unknown-kind", "non-string-kind", "model-without-view"],
)
def test_a_call_the_block_does_not_map_reaches_the_tool_unasked(
    tmp_path, hook_runner, make_config, stamp_dir, tool_input
):
    _plant_view(tmp_path)

    result = _measure(
        hook_runner,
        make_config,
        tmp_path,
        tool_input,
        extra={"hook_event_name": "PreToolUse", "tool_use_id": "toolu_um1"},
    )

    assert _decision(result) == "allow"
    assert _updated(result) is None
    assert not (stamp_dir / "approval_ask_toolu_um1.json").exists()


def test_the_prompt_lists_only_what_the_blocks_map_steps(tmp_path, hook_runner, make_config):
    _plant_view(tmp_path)
    block = _measurement_block(kinds={"orm": {"hcor": "SR_HCM"}})

    result = _measure(hook_runner, make_config, tmp_path, {"kind": "orm"}, block=block)

    listed = "".join(f'\n  "{address}"' for address in _HCOR)
    assert f"Setpoints written: {len(_HCOR)}{listed}" in _reason(result)
    assert all(address not in _reason(result) for address in _VCOR)


@pytest.mark.parametrize("layout", ["host", "container"])
def test_a_host_and_a_container_render_resolve_the_same_view(
    tmp_path, hook_runner, make_config, layout
):
    render = tmp_path / "repo" / "build" if layout == "host" else tmp_path / "project"
    if layout == "host":
        (tmp_path / "repo" / "profile.yml").parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "repo" / "profile.yml").write_text("name: demo\n", encoding="utf-8")
    _plant_view(render)

    result = _measure(hook_runner, make_config, tmp_path, {"kind": "orm"}, cwd=render)

    assert _decision(result) == "ask"
    assert f"pyAML view: {_VIEW_RELATIVE}, sha256 " in _reason(result)


def test_the_measurement_stamp_holds_its_two_approved_fields(
    tmp_path, hook_runner, make_config, stamp_dir
):
    _plant_view(tmp_path)

    result = _measure(
        hook_runner,
        make_config,
        tmp_path,
        {"kind": "orm", "approved_view_sha256": "ab" * 32},
        extra={"hook_event_name": "PreToolUse", "tool_use_id": "toolu_pm1"},
    )

    stamp = _stamp(stamp_dir, "toolu_pm1")
    assert _approved(stamp) == _approved(_updated(result))
    assert set(_approved(stamp)) == {"approved_target", "approved_view_sha256"}


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [
        ("execute", {"code": "print(1)", "execution_mode": "readwrite"}),
        ("execute_file", {"file_path": "scan.py", "execution_mode": "readwrite"}),
    ],
)
def test_a_view_digest_rides_only_in_a_measurements_input(
    tmp_path, hook_runner, make_config, stamp_dir, tool, tool_input
):
    result = _asked(
        hook_runner,
        make_config,
        tmp_path,
        tool,
        {**tool_input, "approved_view_sha256": "ab" * 32},
        GUARDED_ALWAYS_CONFIG,
        "toolu_nv1",
    )

    assert _decision(result) == "ask"
    assert "approved_view_sha256" not in _updated(result)
    stamp = _stamp(stamp_dir, "toolu_nv1")
    assert set(_approved(stamp)) == {"approved_target"}


def test_the_hook_restates_the_tools_defaults(hook_module):
    from osprey.mcp_server.python_executor.tools import _pyaml_measure_args as tool

    approval = hook_module("osprey_approval")
    assert approval._PYAML_DEFAULT_MODULATION == tool.DEFAULT_MODULATION
    assert approval._PYAML_DEFAULT_BY == tool.DEFAULT_BY
    assert approval._PYAML_GROUP == tool.GROUP
    assert approval._PYAML_GROUP_MODULATION == tool.GROUP_MODULATION


def test_the_hook_holds_no_kind_table(hook_module):
    """Which kinds take ``by`` and whose setpoints ``correctors`` name come from the block."""
    approval = hook_module("osprey_approval")
    assert not hasattr(approval, "_PYAML_BY_KINDS")
    assert not hasattr(approval, "_PYAML_CORRECTOR_ROLES")


def test_by_follows_the_blocks_by_kinds(tmp_path, hook_runner, make_config):
    _plant_view(tmp_path)

    taken = _measure(
        hook_runner,
        make_config,
        tmp_path,
        {"kind": "orm", "by": "group"},
        block=_measurement_block(by_kinds=["orm"]),
    )
    ignored = _measure(
        hook_runner,
        make_config,
        tmp_path,
        {"kind": "trm", "by": "group"},
        block=_measurement_block(by_kinds=[]),
    )

    assert 'By: "group"\n' in _reason(taken)
    assert "By:" not in _reason(ignored)


def test_correctors_narrow_only_the_blocks_corrector_roles(tmp_path, hook_runner, make_config):
    _plant_view(tmp_path)
    named = {"kind": "orm", "correctors": [_VCOR_DEVICE]}

    narrowed = _measure(hook_runner, make_config, tmp_path, named)
    whole = _measure(
        hook_runner, make_config, tmp_path, named, block=_measurement_block(corrector_roles={})
    )

    assert f'Setpoints written: 1\n  "{_VCOR[0]}"' in _reason(narrowed)
    assert f"Setpoints written: {len(_HCOR) + len(_VCOR)}\n" in _reason(whole)


def _registered_kind_facts():
    """A render's facts holding one model whose measurement file allows a registered kind."""
    import hashlib

    return {
        "measurement_models": {
            "SR": {
                "path": "data/pyaml/SR/configuration.yaml",
                "sha256": hashlib.sha256(_VIEW_BYTES).hexdigest(),
                "files": {},
                "names": {"bpm": "SR_BPM", "hcor": "SR_HCM", "vcor": "SR_VCM"},
                "instruments": {},
                "rf": [],
                "kinds": {
                    "registry_kind": {
                        "members": {
                            "bpm": {"requirement": "wired", "addresses": ["SR:BPM:01:X"]},
                            "hcor": {"requirement": "wired", "addresses": _HCOR[:2]},
                            "vcor": {"requirement": "wired", "addresses": _VCOR},
                        },
                        "stepped_roles": ["hcor", "vcor"],
                        "corrector_roles": ["hcor", "vcor"],
                        "takes_by": False,
                    }
                },
            }
        }
    }


def test_a_registered_kind_is_asked_naming_its_stepped_channels(tmp_path, hook_runner, make_config):
    """The block the build writes for a registered kind is what the prompt lists."""
    from osprey.facility.views.facts import hook_measurement

    _plant_view(tmp_path)
    block = hook_measurement(_registered_kind_facts(), tmp_path)["SR"]

    result = _measure(hook_runner, make_config, tmp_path, {"kind": "registry_kind"}, block=block)

    assert _decision(result) == "ask"
    stepped = [*_HCOR[:2], *_VCOR]
    listed = "".join(f'\n  "{address}"' for address in stepped)
    assert f"Setpoints written: {len(stepped)}{listed}" in _reason(result)


def test_the_hook_restates_the_view_writers_names(hook_module):
    from osprey.facility.views import pyaml as view

    approval = hook_module("osprey_approval")
    assert approval._PYAML_VIEW_ROOT == ("data", view.PYAML_DIR)
    assert approval._PYAML_CONFIGURATION_FILE == view.CONFIGURATION_FILE


# ---------------------------------------------------------------------------
# The write switch's position decides for a governed tool
# ---------------------------------------------------------------------------

GOVERNED_PREFIXES = ["mcp__controls__", "mcp__python__", "mcp__bluesky__"]

#: A render whose governed set is the framework's.
GOVERNED_HOOK_CONFIG = {
    "server_prefixes": GOVERNED_PREFIXES,
    "framework_prefixes": GOVERNED_PREFIXES,
    "approval_prefixes": GOVERNED_PREFIXES,
    "write_tools": [
        "mcp__controls__channel_write",
        "mcp__python__execute",
        "mcp__python__execute_file",
        "mcp__python__pyaml_measure",
        "mcp__bluesky__queue_add",
        "mcp__bluesky__queue_start",
    ],
    "governed_tools": [
        "mcp__controls__channel_write",
        "mcp__python__execute",
        "mcp__python__execute_file",
        "mcp__python__pyaml_measure",
        "mcp__bluesky__queue_add",
        "mcp__bluesky__queue_start",
    ],
    "lane_addressed_tools": ["queue_add", "queue_start", "queue_stop", "queue_remove"],
}

#: A facility write tool that is not governed: a ``control_system.write_tools``
#: entry on an approval-only server keeps its own policy.
POLICY_WRITE = "mcp__plc__set_output"
POLICY_WRITE_CALL = {"value": 1.5}
POLICY_WRITE_HOOK_CONFIG = {
    **GOVERNED_HOOK_CONFIG,
    "server_prefixes": [*GOVERNED_PREFIXES, "mcp__plc__"],
    "approval_prefixes": [*GOVERNED_PREFIXES, "mcp__plc__"],
    "write_tools": [*GOVERNED_HOOK_CONFIG["write_tools"], POLICY_WRITE],
}

CHANNEL_WRITE = "mcp__controls__channel_write"
CHANNEL_WRITE_CALL = {"operations": [{"channel": "TEST:PV", "value": 1.0}]}
EXECUTE = "mcp__python__execute"
READONLY_CODE = {"code": "x = 1\n", "execution_mode": "readonly"}
READWRITE_CODE = {"code": "x = 1\n", "execution_mode": "readwrite"}
STORE_CODE = {"code": "print('control_context.json')\n", "execution_mode": "readonly"}
QUEUE_ADD = "mcp__bluesky__queue_add"
QUEUE_START = "mcp__bluesky__queue_start"

#: Policies that would each let a call through unasked, or always ask.
PERMISSIVE_APPROVAL = [
    pytest.param({"enabled": False}, id="disabled"),
    pytest.param({"enabled": True, "default_policy": "skip"}, id="skip"),
]


class _Governed:
    """One deployment on the simulator, at a chosen switch position."""

    def __init__(self, root, state, tmp_path, hook_runner):
        self.root = root
        self.state = state
        self.tmp_path = tmp_path
        self.hook_runner = hook_runner

    def run(
        self,
        tool,
        call,
        position,
        approval=None,
        *,
        hook_config=None,
        services=None,
        tool_use_id="toolu_g",
    ):
        write_control_context(
            self.root,
            target="va",
            switch={"va": position, "live": position} if position != "off" else None,
        )
        config = self.tmp_path / "config.yml"
        config.write_text(
            yaml.safe_dump(
                {
                    "approval": approval or {"enabled": True, "default_policy": "always"},
                    "control_system": WRITES_ALLOWED_SECTION,
                    **({"services": services} if services else {}),
                }
            )
        )
        return self.hook_runner(
            "osprey_approval.py",
            tool,
            call,
            config_path=config,
            cwd=self.tmp_path,
            hook_config=hook_config or GOVERNED_HOOK_CONFIG,
            hook_input_extra={
                "hook_event_name": "PreToolUse",
                "tool_use_id": tool_use_id,
                "session_id": "conv-g",
                "permission_mode": "default",
            },
        )

    def stamp(self, tool_use_id="toolu_g"):
        path = self.state / f"approval_ask_{tool_use_id}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def window_stamps(self):
        return sorted(self.state.glob("write_approval_*.json"))

    def audit_entries(self):
        return hook_audit_records(self.tmp_path, "hook_approval")


@pytest.fixture
def governed(tmp_path, hook_runner, monkeypatch):
    pin_identity(monkeypatch)
    monkeypatch.delenv("OSPREY_DISPATCH_RUN", raising=False)
    root = tmp_path / "agent_data"
    state = state_dir_under(root)
    state.mkdir(parents=True)
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))
    return _Governed(root, state, tmp_path, hook_runner)


@pytest.fixture
def dispatch_run(governed, monkeypatch):
    """A scheduled job of the pinned identity's, as the dispatcher stamps it."""
    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")
    monkeypatch.setenv("OSPREY_CONTROL_OWNER", pin_identity(monkeypatch))
    return governed


@pytest.mark.parametrize("approval", PERMISSIVE_APPROVAL)
def test_asked_prompts_whatever_the_approval_policy_says(governed, approval):
    result = governed.run(CHANNEL_WRITE, CHANNEL_WRITE_CALL, "asked", approval)

    assert _decision(result) == "ask"
    stamp = governed.stamp()
    assert stamp["position"] == "asked"
    assert stamp["approver"] == "human"
    assert "answered_at" not in stamp


@pytest.mark.parametrize("position", ["off", "asked", "allowed"])
@pytest.mark.parametrize(
    "approval",
    [
        pytest.param({"enabled": True, "default_policy": "always"}, id="always"),
        pytest.param({"enabled": False}, id="disabled"),
    ],
)
def test_a_read_only_execute_runs_unprompted_in_every_position(governed, position, approval):
    result = governed.run(EXECUTE, READONLY_CODE, position, approval)

    assert _decision(result) == "allow"
    assert governed.stamp() is None
    assert governed.audit_entries() == []


def test_a_read_only_execute_spelling_a_write_is_still_put_to_a_person(governed):
    call = {"code": "write_channel('A', 1)\n", "execution_mode": "readonly"}

    assert _decision(governed.run(EXECUTE, call, "allowed")) == "ask"


def test_allowed_channel_write_runs_with_the_records_an_ask_leaves(governed):
    result = governed.run(CHANNEL_WRITE, CHANNEL_WRITE_CALL, "allowed", {"enabled": False})

    assert _decision(result) == "allow"
    stamp = governed.stamp()
    assert stamp["approver"] == "write_switch"
    assert stamp["position"] == "allowed"
    assert isinstance(stamp["answered_at"], float)
    assert len(governed.window_stamps()) == 1
    [record] = governed.audit_entries()
    assert (record["decision"], record["reason"]) == ("approved", "switch")
    assert record["detail"] == "approver=write_switch position=allowed"
    assert record["subject"] == CHANNEL_WRITE


def test_allowed_execute_carries_its_binding_and_opens_no_review(governed, tmp_path):
    result = governed.run(EXECUTE, READWRITE_CODE, "allowed")

    assert _decision(result) == "allow"
    assert _updated(result)["approved_target"] == "va"
    stamp = governed.stamp()
    assert stamp["approved_target"] == "va"
    assert "review_artifact_id" not in stamp
    assert not pending_review_items(tmp_path)


def test_allowed_execute_replaces_a_binding_the_agent_sent(governed):
    call = {**READWRITE_CODE, "approved_target": "live"}

    assert _updated(governed.run(EXECUTE, call, "allowed"))["approved_target"] == "va"


def test_allowed_measure_carries_target_and_view_digest(governed, tmp_path):
    _plant_view(tmp_path)
    hook_config = {**GOVERNED_HOOK_CONFIG, "measurement": {"SR": _measurement_block()}}

    result = governed.run(
        "mcp__python__pyaml_measure", {"kind": "orm"}, "allowed", hook_config=hook_config
    )

    assert _decision(result) == "allow"
    updated = _updated(result)
    assert updated["approved_target"] == "va"
    assert updated["approved_view_sha256"] == hashlib.sha256(_VIEW_BYTES).hexdigest()
    assert governed.stamp()["approved_view_sha256"] == updated["approved_view_sha256"]


def test_a_measurement_refused_for_length_is_denied_at_allowed(governed, tmp_path):
    _plant_view(tmp_path)
    long_group = [f"SR:HCM:{index:03d}:SP" for index in range(501)]
    block = _measurement_block(groups={**_measurement_block()["groups"], "hcor": long_group})
    hook_config = {**GOVERNED_HOOK_CONFIG, "measurement": {"SR": block}}

    result = governed.run(
        "mcp__python__pyaml_measure", {"kind": "orm"}, "allowed", hook_config=hook_config
    )

    assert _decision(result) == "deny"
    assert governed.stamp() is None


@pytest.mark.parametrize("position", ["asked", "allowed"])
def test_store_naming_code_asks_in_every_position_under_any_policy(governed, position):
    result = governed.run(EXECUTE, STORE_CODE, position, {"enabled": False})

    assert _decision(result) == "ask"
    assert governed.stamp()["approver"] == "human"


def test_store_naming_code_asks_with_the_switch_off(governed):
    assert _decision(governed.run(EXECUTE, STORE_CODE, "off", {"enabled": False})) == "ask"


def test_store_naming_code_is_denied_in_a_dispatch_run(dispatch_run):
    result = dispatch_run.run(EXECUTE, STORE_CODE, "allowed")

    assert _decision(result) == "deny"
    assert dispatch_run.stamp() is None


def test_a_refused_governed_write_defers(governed):
    assert governed.run(CHANNEL_WRITE, CHANNEL_WRITE_CALL, "off") is None
    assert governed.stamp() is None


@pytest.mark.parametrize(
    ("policy", "expected"),
    [("skip", "allow"), ("always", "ask")],
)
def test_an_ungoverned_write_at_allowed_follows_its_policy(governed, policy, expected):
    approval = {"enabled": True, "default_policy": "always", "tools": {"set_output": policy}}

    result = governed.run(
        POLICY_WRITE, POLICY_WRITE_CALL, "allowed", approval, hook_config=POLICY_WRITE_HOOK_CONFIG
    )

    assert _decision(result) == expected
    if expected == "ask":
        stamp = governed.stamp()
        assert stamp["approver"] == "human"
        assert "position" not in stamp


def test_an_ungoverned_write_still_defers_when_refused(governed):
    result = governed.run(
        POLICY_WRITE, POLICY_WRITE_CALL, "off", hook_config=POLICY_WRITE_HOOK_CONFIG
    )

    assert result is None


def test_a_dispatch_run_at_allowed_sends_an_ask_carrying_the_binding(dispatch_run):
    result = dispatch_run.run(EXECUTE, READWRITE_CODE, "allowed")

    assert _decision(result) == "ask"
    assert "\nTool: execute | Write switch: allowed\n" in _reason(result)
    assert _updated(result)["approved_target"] == "va"
    stamp = dispatch_run.stamp()
    assert stamp["approver"] == "dispatch_policy"
    assert stamp["position"] == "allowed"
    assert stamp["approved_target"] == "va"
    [record] = dispatch_run.audit_entries()
    assert (record["decision"], record["reason"]) == ("approved", "switch")
    assert record["detail"] == "approver=dispatch_policy position=allowed"


def test_a_dispatch_run_at_asked_stamps_the_position_it_was_put_under(dispatch_run):
    result = dispatch_run.run(EXECUTE, READWRITE_CODE, "asked")

    assert _decision(result) == "ask"
    stamp = dispatch_run.stamp()
    assert (stamp["approver"], stamp["position"]) == ("dispatch_policy", "asked")


@pytest.mark.parametrize(("position", "expected"), [("allowed", "allow"), ("asked", "ask")])
def test_queue_add_follows_the_position(governed, position, expected):
    result = governed.run(QUEUE_ADD, {"draft_revision": 3}, position)

    assert _decision(result) == expected
    assert governed.stamp()["position"] == position


def test_queue_add_naming_no_lane_of_two_is_put_to_a_person_at_allowed(governed):
    """The hook cannot tell which lane, so which switch, the add would run under.

    The tool can: it adds to the lane of the login's target, so no later refusal
    stands in for this prompt.
    """
    result = governed.run(QUEUE_ADD, {"draft_revision": 3}, "allowed", services=TWO_LANE_SERVICES)

    assert _decision(result) == "ask"
    assert governed.stamp()["approver"] == "human"


def test_queue_add_keeps_its_prompt_when_refused_and_never_defers(governed):
    assert _decision(governed.run(QUEUE_ADD, {"draft_revision": 3}, "off")) == "ask"


def test_queue_start_at_allowed_withdraws_a_token_no_prompt_showed(
    governed, monkeypatch, hook_module
):
    """A token left by an earlier prompt would bind this start to a queue nobody saw."""
    monkeypatch.setenv("OSPREY_POSTURE_SESSION", "sess-g")
    approval = hook_module("osprey_approval")
    stale = governed.state / approval.queue_start_approval_filename("sess-g", None)
    stale.write_text(json.dumps({"lane": "", "plan_queue_uid": "uid-old", "ts": 1.0}))

    result = governed.run(QUEUE_START, {}, "allowed")

    assert _decision(result) == "allow"
    assert json.loads(stale.read_text())["plan_queue_uid"] is None


def test_an_ungoverned_render_keeps_the_policy_path(governed):
    """A render with no governed list leaves every tool to its policy."""
    hook_config = {k: v for k, v in GOVERNED_HOOK_CONFIG.items() if k != "governed_tools"}

    result = governed.run(
        CHANNEL_WRITE, CHANNEL_WRITE_CALL, "allowed", {"enabled": False}, hook_config=hook_config
    )

    assert _decision(result) == "allow"
    assert governed.stamp() is None


# ── Plan mode: silent where the plan-mode rule denies ────────────────

#: A render's hook config with the plan-mode list, in the shape the build writes.
PLAN_MODE_HOOK_CONFIG = {
    "server_prefixes": ["mcp__controls__", "mcp__bluesky__"],
    "framework_prefixes": ["mcp__controls__", "mcp__bluesky__"],
    "approval_prefixes": ["mcp__controls__", "mcp__bluesky__"],
    "write_tools": ["mcp__controls__channel_write", "mcp__bluesky__queue_add"],
    "plan_mode_denied_tools": ["mcp__controls__channel_write", "mcp__bluesky__queue_add"],
}

PLAN_MODE_APPROVAL_CONFIG = {
    "approval": {
        "enabled": True,
        "default_policy": "always",
        "tools": {"channel_write": "always", "stop_run": "always"},
    },
    "control_system": {"writes": "asked"},
}

PLAN_WRITE_INPUT = {"operations": [{"channel": "TEST:PV", "value": 1.0}]}


def _plan_mode_run(hook_runner, make_config, tmp_path, tool, mode, hook_config=None, tid="t1"):
    return hook_runner(
        "osprey_approval.py",
        tool,
        PLAN_WRITE_INPUT if tool.endswith("channel_write") else {},
        config_path=make_config(PLAN_MODE_APPROVAL_CONFIG),
        cwd=tmp_path,
        hook_config=PLAN_MODE_HOOK_CONFIG if hook_config is None else hook_config,
        hook_input_extra={
            "hook_event_name": "PreToolUse",
            "permission_mode": mode,
            "tool_use_id": f"toolu_{tid}",
            "session_id": "conv-plan",
        },
    )


@pytest.fixture
def plan_stamp_dir(tmp_path, monkeypatch):
    from osprey_connectors_tests._harness import pin_identity, state_dir_under

    pin_identity(monkeypatch)
    root = tmp_path / "agent_data"
    state = state_dir_under(root)
    state.mkdir(parents=True)
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(root))
    return state


def test_plan_mode_leaves_a_denied_tool_to_the_plan_mode_rule(
    tmp_path, hook_runner, make_config, monkeypatch, plan_stamp_dir
):
    """An ask here would win over the plan-mode deny, so the hook says nothing."""
    monkeypatch.setenv("OSPREY_HOOK_DEBUG", "1")

    result = _plan_mode_run(
        hook_runner, make_config, tmp_path, "mcp__controls__channel_write", "plan", tid="pm1"
    )

    assert result is None
    from tests.hooks.conftest import hook_debug_records

    approval_lines = hook_debug_records(tmp_path, hook="approval")
    assert [rec["status"] for rec in approval_lines] == ["defer"]
    assert "plan_mode" in approval_lines[0]["detail"]
    assert sorted(plan_stamp_dir.glob("approval_ask_*.json")) == []


def test_plan_mode_asks_for_an_unlisted_approval_gated_tool(tmp_path, hook_runner, make_config):
    """A tool that stays callable while planning keeps exactly its default-mode prompt."""
    planned = _plan_mode_run(hook_runner, make_config, tmp_path, "mcp__bluesky__stop_run", "plan")
    default = _plan_mode_run(
        hook_runner, make_config, tmp_path, "mcp__bluesky__stop_run", "default"
    )

    assert _decision(planned) == _decision(default) == "ask"


@pytest.mark.parametrize(
    "hook_config",
    [
        pytest.param(
            {k: v for k, v in PLAN_MODE_HOOK_CONFIG.items() if k != "plan_mode_denied_tools"},
            id="key-missing",
        ),
        pytest.param(
            {**PLAN_MODE_HOOK_CONFIG, "plan_mode_denied_tools": "mcp__controls__channel_write"},
            id="non-list",
        ),
    ],
)
def test_plan_mode_without_a_readable_list_asks_as_before(
    tmp_path, hook_runner, make_config, hook_config
):
    result = _plan_mode_run(
        hook_runner, make_config, tmp_path, "mcp__controls__channel_write", "plan", hook_config
    )

    assert _decision(result) == "ask"


def test_plan_mode_with_an_unreadable_hook_config_asks_as_before(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """No list, no prefixes: the hook behaves exactly as with any unreadable config."""
    broken = tmp_path / "hook_config.json"
    broken.write_text("{not json")
    monkeypatch.setenv("OSPREY_HOOK_CONFIG", str(broken))

    planned = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_write",
        PLAN_WRITE_INPUT,
        config_path=make_config(PLAN_MODE_APPROVAL_CONFIG),
        cwd=tmp_path,
        hook_input_extra={"hook_event_name": "PreToolUse", "permission_mode": "plan"},
    )
    default = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_write",
        PLAN_WRITE_INPUT,
        config_path=make_config(PLAN_MODE_APPROVAL_CONFIG),
        cwd=tmp_path,
        hook_input_extra={"hook_event_name": "PreToolUse", "permission_mode": "default"},
    )

    assert planned == default


def test_plan_mode_without_the_sibling_rule_asks(
    tmp_path, hook_module, make_config, monkeypatch, capsys
):
    """A render that ships no plan-mode rule gets no early exit: the hook asks."""
    import io

    approval = hook_module("osprey_approval")
    monkeypatch.setattr(approval, "_plan_mode", None)
    hook_config = tmp_path / "plan_hook_config.json"
    hook_config.write_text(json.dumps(PLAN_MODE_HOOK_CONFIG))
    monkeypatch.setenv("OSPREY_HOOK_CONFIG", str(hook_config))
    config_path = make_config(PLAN_MODE_APPROVAL_CONFIG)
    monkeypatch.setenv("OSPREY_CONFIG", str(config_path))
    monkeypatch.setenv("CONFIG_FILE", str(config_path))
    monkeypatch.setattr(sys, "argv", ["osprey_approval.py"])
    payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": "mcp__controls__channel_write",
        "tool_input": PLAN_WRITE_INPUT,
        "permission_mode": "plan",
        "cwd": str(tmp_path),
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))

    with pytest.raises(SystemExit) as exit_info:
        approval.main()

    assert exit_info.value.code == 0
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert _decision(result) == "ask"


# ============================================================================
# The automatic review-notebook focus names the session it belongs to
# ============================================================================

#: A canonical session UUID, as the harness sends ``session_id``.
_FOCUS_SESSION = "33333333-3333-4333-8333-333333333333"

#: Every variable the focus sender's session gate reads.
_FOCUS_GATE_ENV = ("OSPREY_DISPATCH_RUN_ID", "OSPREY_DISPATCH_RUN", "OSPREY_TERMINAL_SESSION")


@pytest.fixture
def focus_posts(monkeypatch):
    """The JSON bodies the hook POSTs to the gallery; nothing leaves the process."""
    import urllib.request

    for name in _FOCUS_GATE_ENV:
        monkeypatch.delenv(name, raising=False)
    bodies: list[dict] = []

    def _urlopen(req, timeout=None):  # noqa: ARG001
        assert req.full_url.endswith("/api/focus")
        bodies.append(json.loads(req.data.decode()))

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)
    return bodies


def test_approval_focus_carries_the_payload_session(approval, focus_posts):
    approval._focus_artifact("http://127.0.0.1:1", "art-1", _FOCUS_SESSION)

    assert focus_posts == [
        {"artifact_id": "art-1", "automatic": True, "transcript_id": _FOCUS_SESSION}
    ]


@pytest.mark.parametrize(
    "session_id",
    [
        pytest.param(None, id="none"),
        pytest.param("", id="empty"),
        pytest.param("not-a-session", id="non-canonical"),
        pytest.param("ABCDEF01-ABCD-4ABC-8ABC-ABCDEF012345", id="uppercase"),
        pytest.param(f"kernel:{_FOCUS_SESSION}", id="prefixed"),
        pytest.param(f"{_FOCUS_SESSION}\n", id="trailing-newline"),
        pytest.param(12345, id="not-a-string"),
    ],
)
def test_approval_focus_without_a_canonical_session_is_unscoped(approval, focus_posts, session_id):
    approval._focus_artifact("http://127.0.0.1:1", "art-1", session_id)

    assert focus_posts == [{"artifact_id": "art-1", "automatic": True}]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OSPREY_DISPATCH_RUN_ID", "run-1"),
        ("OSPREY_DISPATCH_RUN", "1"),
        ("OSPREY_TERMINAL_SESSION", "watchdog-0123456789abcdef0123456789abcdef"),
    ],
    ids=["dispatch-run-id", "dispatch-run", "watchdog"],
)
def test_approval_focus_in_a_dispatch_or_watchdog_run_is_unscoped(
    approval, focus_posts, monkeypatch, name, value
):
    monkeypatch.setenv(name, value)

    approval._focus_artifact("http://127.0.0.1:1", "art-1", _FOCUS_SESSION)

    assert focus_posts == [{"artifact_id": "art-1", "automatic": True}]


def test_approval_focus_in_a_host_terminal_keeps_the_session(approval, focus_posts, monkeypatch):
    """Only the watchdog prefix withholds the session; a chat terminal keeps it."""
    monkeypatch.setenv("OSPREY_TERMINAL_SESSION", "chat-ffffffff-ffff-4fff-8fff-ffffffffffff")
    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "0")

    approval._focus_artifact("http://127.0.0.1:1", "art-1", _FOCUS_SESSION)

    assert focus_posts[0]["transcript_id"] == _FOCUS_SESSION


def test_approval_focus_swallows_a_failing_gallery(approval, monkeypatch):
    import urllib.request

    def _refuse(req, timeout=None):  # noqa: ARG001
        raise OSError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", _refuse)

    assert approval._focus_artifact("http://127.0.0.1:1", "art-1", _FOCUS_SESSION) is None


def test_review_notebook_focus_carries_the_session(tmp_path, approval, focus_posts, monkeypatch):
    """The notebook the prompt saves is focused in the session that asked."""
    import osprey.infrastructure.server_launcher as launcher
    from osprey_connectors.workspace import reset_config_cache

    config_path = tmp_path / "config.yml"
    config_path.write_text(
        f"project_root: {tmp_path}\ncontrol_system:\n  type: virtual_accelerator\n  connector:\n    virtual_accelerator:\n      serving: in_process\n"
    )
    monkeypatch.setenv("OSPREY_CONFIG", str(config_path))
    monkeypatch.setenv("CONFIG_FILE", str(config_path))
    reset_config_cache()
    monkeypatch.setattr(launcher, "ensure_web_server", lambda key: None)
    monkeypatch.setattr(approval, "_gallery_base_url", lambda config: "http://127.0.0.1:1")

    link, artifact_id = approval._create_pre_execution_notebook(
        "epics.caput('PV', 1.0)", "readonly", {}, session_id=_FOCUS_SESSION
    )

    assert link == "http://127.0.0.1:1#focus"
    assert focus_posts == [
        {"artifact_id": artifact_id, "automatic": True, "transcript_id": _FOCUS_SESSION}
    ]


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(GUARDED_ALWAYS_CONFIG, id="ask-path"),
        pytest.param(GUARDED_SELECTIVE_CONFIG, id="selective-path"),
    ],
)
def test_both_execute_prompts_thread_the_payload_session(
    tmp_path, approval, make_config, monkeypatch, capsys, config
):
    """Each execute prompt that saves a review notebook hands it the payload's session."""
    import io

    for name in _FOCUS_GATE_ENV:
        monkeypatch.delenv(name, raising=False)
    hook_config = tmp_path / "focus_hook_config.json"
    hook_config.write_text(json.dumps(DEFAULT_APPROVAL_CONFIG))
    monkeypatch.setenv("OSPREY_HOOK_CONFIG", str(hook_config))
    config_path = make_config(config)
    monkeypatch.setenv("OSPREY_CONFIG", str(config_path))
    monkeypatch.setenv("CONFIG_FILE", str(config_path))
    monkeypatch.setattr(sys, "argv", ["osprey_approval.py"])

    calls: list[dict] = []

    def _notebook(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return None, None

    monkeypatch.setattr(approval, "_create_pre_execution_notebook", _notebook)
    payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": "mcp__python__execute",
        "tool_input": {"code": "write_channel('PV', 1.0)", "execution_mode": "readwrite"},
        "session_id": _FOCUS_SESSION,
        "cwd": str(tmp_path),
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))

    with pytest.raises(SystemExit) as exit_info:
        approval.main()

    assert exit_info.value.code == 0
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert _decision(result) == "ask"
    assert len(calls) == 1
    passed = calls[0]
    session = passed["kwargs"].get(
        "session_id", passed["args"][5] if len(passed["args"]) > 5 else None
    )
    assert session == _FOCUS_SESSION


# ============================================================================
# Session-approvable tools
# ============================================================================

_SESSION_HOOK_CONFIG = {
    "server_prefixes": ["mcp__screens__"],
    "framework_prefixes": [],
    "approval_prefixes": ["mcp__screens__"],
    "session_ask_groups": [{"label": "draft edits", "tools": ["mcp__screens__add_node"]}],
}


def _session_call(hook_runner, tmp_path, config, tool="mcp__screens__add_node", mode="default"):
    return hook_runner(
        "osprey_approval.py",
        tool,
        {"screen": "a", "node": {}},
        config_path=config,
        cwd=tmp_path,
        hook_config=_SESSION_HOOK_CONFIG,
        hook_input_extra={"permission_mode": mode},
    )


def test_a_session_tool_gets_no_decision_in_the_default_mode(tmp_path, hook_runner, make_config):
    """The permission flow asks, so a session allow rule can answer the next call."""
    config = make_config({"approval": {"enabled": True, "default_policy": "always"}})
    assert _session_call(hook_runner, tmp_path, config) is None


@pytest.mark.parametrize("mode", ["auto", "acceptEdits", "bypassPermissions", "dontAsk", None])
def test_a_session_tool_is_asked_about_in_every_other_mode(
    tmp_path, hook_runner, make_config, mode
):
    """Left to the permission flow, ``auto``'s classifier would answer and no person."""
    config = make_config({"approval": {"enabled": True, "default_policy": "always"}})
    result = _session_call(hook_runner, tmp_path, config, mode=mode)
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


def test_a_stated_policy_outranks_the_session_group(tmp_path, hook_runner, make_config):
    config = make_config({"approval": {"enabled": True, "tools": {"add_node": "always"}}})
    result = _session_call(hook_runner, tmp_path, config)
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"

    config = make_config({"approval": {"enabled": True, "tools": {"add_node": "skip"}}})
    assert _is_allow(_session_call(hook_runner, tmp_path, config))


def test_a_tool_outside_the_group_keeps_its_ask(tmp_path, hook_runner, make_config):
    config = make_config({"approval": {"enabled": True, "default_policy": "always"}})
    result = _session_call(hook_runner, tmp_path, config, tool="mcp__screens__delete_draft")
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


@pytest.mark.parametrize("groups", ["add_node", [7], [{"tools": "mcp__screens__add_node"}]])
def test_a_malformed_group_list_names_nothing(tmp_path, hook_runner, make_config, groups):
    config = make_config({"approval": {"enabled": True, "default_policy": "always"}})
    result = hook_runner(
        "osprey_approval.py",
        "mcp__screens__add_node",
        {"screen": "a"},
        config_path=config,
        cwd=tmp_path,
        hook_config={**_SESSION_HOOK_CONFIG, "session_ask_groups": groups},
        hook_input_extra={"permission_mode": "default"},
    )
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"
