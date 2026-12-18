"""Integration tests for the hook chain execution order.

Claude Code runs hooks in the order they appear in settings.json.
The expected chain for osprey write operations is:
  1. osprey_writes_check — master kill switch (deny if the write verdict refuses)
  2. osprey_limits — channel limits validation (deny if out of range)
  3. osprey_approval — human approval prompt (ask if required)

If any hook denies, subsequent hooks do not run. These tests verify
the chain behavior by running hooks sequentially.
"""

import json

import pytest
import yaml

from osprey_connectors.refusals import refusal_phrase
from osprey_connectors_tests._harness import isolate_verdict_environment, write_control_context

WRITE_HOOK_CHAIN = [
    "osprey_writes_check.py",
    "osprey_limits.py",
    "osprey_approval.py",
]

# Default hook_config for chain tests (approval hook needs approval_prefixes)
DEFAULT_CHAIN_CONFIG = {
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

# Default hook_config for error guidance tests
DEFAULT_ERROR_CONFIG = {
    "server_prefixes": [
        "mcp__controls__",
        "mcp__python__",
        "mcp__osprey_workspace__",
        "mcp__ariel__",
        "mcp__channel-finder__",
    ],
    "framework_prefixes": [
        "mcp__controls__",
        "mcp__python__",
        "mcp__osprey_workspace__",
        "mcp__ariel__",
        "mcp__channel-finder__",
    ],
    "approval_prefixes": [],
}


@pytest.fixture(autouse=True)
def _stamped_agent_data_root(tmp_path, monkeypatch):
    """Stamp the agent-data root and switch the simulator on for every chain run.

    ``osprey_writes_check`` refuses an UNSTAMPED process whose derived directory
    holds no control-context record, and refuses every write whose machine's
    switch is off. Both are the first link's own subject and have their own
    suites; here they would end every chain at link one and hide the ORDER these
    tests are about. The chain configs below run a simulator deployment, so its
    target is recorded with its switch on, under a pinned identity the hook
    children share.
    """
    root = tmp_path / "var" / "agent_data"
    root.mkdir(parents=True, exist_ok=True)
    isolate_verdict_environment(monkeypatch, root)
    write_control_context(root, target="va", switch={"va": "on"})
    return root


def _make_chain_config(
    tmp_path,
    writes="allowed",
    limits_enabled=True,
    approval_enabled=True,
    approval_default_policy="selective",
    approval_tools=None,
    channels_db=None,
    mode="optional",
):
    """Create config.yml + optional channel_limits.json for chain testing."""
    approval = {"enabled": approval_enabled, "default_policy": approval_default_policy}
    if approval_tools is not None:
        approval["tools"] = approval_tools
    config_dict = {
        "control_system": {
            "type": "virtual_accelerator",
            "connector": {"virtual_accelerator": {"serving": "in_process"}},
            "writes": writes,
            "limits_checking": {
                "enabled": limits_enabled,
                "mode": mode,
            },
        },
        "approval": approval,
    }

    if channels_db is not None and limits_enabled:
        db_path = tmp_path / "channel_limits.json"
        db_path.write_text(json.dumps(channels_db))
        config_dict["control_system"]["limits_checking"]["database_path"] = str(db_path)

    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.dump(config_dict))
    return config_path


def run_hook_chain(hook_runner, hook_names, tool_name, tool_input, config_path, cwd):
    """Run hooks in sequence, stopping at first deny."""
    for hook_name in hook_names:
        result = hook_runner(
            hook_name,
            tool_name,
            tool_input,
            config_path=config_path,
            cwd=cwd,
            hook_config=DEFAULT_CHAIN_CONFIG,
        )
        if result is not None:
            decision = result.get("hookSpecificOutput", {}).get("permissionDecision")
            if decision == "deny":
                return result, hook_name  # Blocked at this hook
            elif decision == "ask":
                return result, hook_name  # Paused for approval at this hook
    return None, None  # All hooks passed


def test_writes_disabled_blocks_before_limits(tmp_path, hook_runner):
    """Writes-disabled hook blocks before limits hook ever runs."""
    config = _make_chain_config(
        tmp_path,
        writes="never",
        channels_db={"TEST:PV": {"min_value": 0.0, "max_value": 100.0, "writable": True}},
        approval_enabled=False,
    )

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 50.0}]},
        config_path=config,
        cwd=tmp_path,
    )

    assert result is not None
    assert blocked_by == "osprey_writes_check.py"
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_switch_off_blocks_before_limits(tmp_path, hook_runner, _stamped_agent_data_root):
    """The simulator's switch off refuses at link one, before limits runs."""
    write_control_context(_stamped_agent_data_root, target="va", switch={})
    config = _make_chain_config(
        tmp_path,
        writes="allowed",
        channels_db={"TEST:PV": {"min_value": 0.0, "max_value": 100.0, "writable": True}},
        approval_enabled=False,
    )

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 500.0}]},
        config_path=config,
        cwd=tmp_path,
    )

    assert blocked_by == "osprey_writes_check.py"
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert (
        refusal_phrase("switch_off", "virtual")
        in result["hookSpecificOutput"]["permissionDecisionReason"]
    )


def test_limits_violation_blocks_before_approval(tmp_path, hook_runner):
    """Limits violation blocks before approval hook runs."""
    config = _make_chain_config(
        tmp_path,
        writes="allowed",
        channels_db={"TEST:PV": {"min_value": 0.0, "max_value": 100.0, "writable": True}},
        approval_default_policy="selective",
        mode="exclusive",
    )

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 999.0}]},
        config_path=config,
        cwd=tmp_path,
    )

    assert result is not None
    assert blocked_by == "osprey_limits.py"
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_valid_write_reaches_approval(tmp_path, hook_runner):
    """Valid write with enabled writes and valid limits reaches approval hook."""
    config = _make_chain_config(
        tmp_path,
        writes="allowed",
        channels_db={"TEST:PV": {"min_value": 0.0, "max_value": 100.0, "writable": True}},
        approval_default_policy="selective",
        mode="optional",
    )

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 50.0}]},
        config_path=config,
        cwd=tmp_path,
    )

    assert result is not None
    assert blocked_by == "osprey_approval.py"
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


def test_valid_write_disabled_approval_passes_all(tmp_path, hook_runner):
    """Valid write with disabled approval passes all hooks."""
    config = _make_chain_config(
        tmp_path,
        writes="allowed",
        channels_db={"TEST:PV": {"min_value": 0.0, "max_value": 100.0, "writable": True}},
        approval_enabled=False,
        mode="optional",
    )

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 50.0}]},
        config_path=config,
        cwd=tmp_path,
    )

    assert result is None  # All hooks passed
    assert blocked_by is None


def test_read_tool_skips_write_checks(tmp_path, hook_runner):
    """Read tools pass through all write-focused hooks."""
    config = _make_chain_config(
        tmp_path,
        writes="never",
        limits_enabled=False,
        approval_enabled=False,
    )

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "mcp__controls__channel_read",
        {"channels": ["SR:CURRENT:RB"]},
        config_path=config,
        cwd=tmp_path,
    )

    # Read operations pass through all hooks
    assert result is None
    assert blocked_by is None


def test_non_osprey_tool_passes_entire_chain(tmp_path, hook_runner):
    """Non-osprey tools pass through the entire hook chain untouched."""
    config = _make_chain_config(
        tmp_path,
        writes="never",
        limits_enabled=False,
        approval_default_policy="always",
    )

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "some_other_tool",
        {"param": "value"},
        config_path=config,
        cwd=tmp_path,
    )

    assert result is None
    assert blocked_by is None


def test_python_execute_chain_with_framework_patterns(tmp_path, hook_runner):
    """Full hook chain triggers approval for Tango write patterns through python_execute."""
    config = _make_chain_config(
        tmp_path,
        writes="allowed",
        approval_default_policy="selective",
    )

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "mcp__python__execute",
        {"code": "device.write_attribute('MOTOR:POS', 100)", "execution_mode": "readonly"},
        config_path=config,
        cwd=tmp_path,
    )

    assert result is not None
    assert blocked_by == "osprey_approval.py"
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


def test_per_tool_chain_write_always(tmp_path, hook_runner):
    """Full hook chain with per-tool config asks approval for channel_write."""
    config_dict = {
        "control_system": {
            "type": "virtual_accelerator",
            "connector": {"virtual_accelerator": {"serving": "in_process"}},
            "writes": "allowed",
            "limits_checking": {"enabled": False},
        },
        "approval": {
            "enabled": True,
            "default_policy": "always",
            "tools": {
                "channel_write": "always",
                "channel_read": "skip",
            },
        },
    }
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.dump(config_dict))

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "mcp__controls__channel_write",
        {"operations": [{"channel": "TEST:PV", "value": 50.0}]},
        config_path=config_path,
        cwd=tmp_path,
    )

    assert result is not None
    assert blocked_by == "osprey_approval.py"
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


def test_per_tool_chain_read_skip(tmp_path, hook_runner):
    """Full hook chain with per-tool config allows channel_read with skip policy."""
    config_dict = {
        "control_system": {
            "type": "virtual_accelerator",
            "connector": {"virtual_accelerator": {"serving": "in_process"}},
            "writes": "allowed",
            "limits_checking": {"enabled": False},
        },
        "approval": {
            "enabled": True,
            "default_policy": "always",
            "tools": {
                "channel_write": "always",
                "channel_read": "skip",
            },
        },
    }
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.dump(config_dict))

    result, blocked_by = run_hook_chain(
        hook_runner,
        WRITE_HOOK_CHAIN,
        "mcp__controls__channel_read",
        {"channels": ["SR:CURRENT:RB"]},
        config_path=config_path,
        cwd=tmp_path,
    )

    assert result is None  # Skip policy allows through
    assert blocked_by is None


# ============================================================================
# Hook crash resilience tests
# ============================================================================


@pytest.mark.parametrize(
    ("hook", "stdin_override"),
    [
        # All hooks wrap stdin parsing in try/except and call sys.exit(0) on failure,
        # which allows the tool to proceed. This is intentional -- a broken hook
        # should not block the entire system.
        pytest.param("osprey_writes_check.py", "this is not valid json {{{", id="invalid-json"),
        pytest.param("osprey_approval.py", "", id="empty"),
    ],
)
def test_hook_unusable_stdin_exits_cleanly(hook_runner_raw, hook, stdin_override):
    """Hook receiving unusable stdin exits with code 0 (fail-open)."""
    returncode, stdout, stderr = hook_runner_raw(
        hook,
        tool_name="unused",
        tool_input={},
        stdin_override=stdin_override,
    )

    assert returncode == 0
    assert stdout.strip() == ""  # No output = allow


# ============================================================================
# PostToolUse chain integration tests
# ============================================================================


def test_error_guidance_fires_on_tool_error(hook_runner, make_config):
    """After a tool returns an error envelope, error_guidance injects additionalContext."""
    config = make_config({})

    result = hook_runner(
        "osprey_error_guidance.py",
        "mcp__controls__channel_read",
        {"channels": ["SR:CURRENT:RB"]},
        config_path=config,
        tool_response={
            "isError": True,
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "error": True,
                            "error_type": "connection_error",
                            "error_message": "Control system unreachable",
                            "suggestions": [],
                        }
                    ),
                }
            ],
        },
        hook_config=DEFAULT_ERROR_CONFIG,
    )

    assert result is not None
    assert "additionalContext" in result["hookSpecificOutput"]
    ctx = result["hookSpecificOutput"]["additionalContext"]
    assert "Connection" in ctx
    assert "error-handling" in ctx.lower()


def test_notebook_update_fires_on_notebook_edit(tmp_path, hook_runner):
    """After NotebookEdit, notebook cache hook deletes stale cached HTML."""
    # Create a fake notebook and its cached HTML
    nb_path = tmp_path / "test_notebook.ipynb"
    nb_path.write_text("{}")  # Minimal file
    cache_dir = tmp_path / "_notebook_cache"
    cache_dir.mkdir()
    cached_html = cache_dir / "test_notebook_rendered.html"
    cached_html.write_text("<html>stale</html>")

    assert cached_html.exists()

    # Run the notebook_update hook
    hook_runner(
        "osprey_notebook_update.py",
        "NotebookEdit",
        {"notebook_path": str(nb_path)},
    )

    # Cached HTML should have been deleted
    assert not cached_html.exists()


def test_notebook_update_no_cache_is_noop(tmp_path, hook_runner):
    """Notebook update hook is a no-op when no cached HTML exists."""
    nb_path = tmp_path / "test_notebook.ipynb"
    nb_path.write_text("{}")

    # No cache dir exists -- should not raise or produce output
    result = hook_runner(
        "osprey_notebook_update.py",
        "NotebookEdit",
        {"notebook_path": str(nb_path)},
    )

    assert result is None  # Silent no-op


def test_post_tool_use_hooks_independent(hook_runner, make_config):
    """PostToolUse hooks can fire independently for different tool matchers.

    error_guidance matches OSPREY MCP tools, notebook_update matches NotebookEdit.
    They don't interfere with each other.
    """
    config = make_config({})

    # error_guidance does not fire for NotebookEdit (not an OSPREY prefix)
    error_result = hook_runner(
        "osprey_error_guidance.py",
        "NotebookEdit",
        {"notebook_path": "/tmp/test.ipynb"},
        config_path=config,
        tool_response=json.dumps(
            {
                "error": True,
                "error_type": "internal_error",
                "error_message": "something broke",
            }
        ),
        hook_config=DEFAULT_ERROR_CONFIG,
    )

    assert error_result is None  # NotebookEdit is not an OSPREY MCP tool

    # notebook_update does not fire for channel_read (not NotebookEdit)
    nb_result = hook_runner(
        "osprey_notebook_update.py",
        "mcp__controls__channel_read",
        {"channels": ["SR:CURRENT:RB"]},
    )

    assert nb_result is None  # channel_read has no notebook_path


def test_plan_mode_channel_write_is_denied_once_and_asked_nowhere(tmp_path, hook_runner):
    """In plan mode the whole PreToolUse chain yields one deny and no ask.

    Every hook runs, as the harness runs them all and aggregates: the plan-mode
    rule's deny would lose to an ask from the approval hook, so the approval
    hook must stay silent where the rule denies.
    """
    config = _make_chain_config(
        tmp_path,
        writes="allowed",
        channels_db={"TEST:PV": {"min_value": 0.0, "max_value": 100.0, "writable": True}},
        approval_default_policy="always",
        approval_tools={"channel_write": "always"},
    )
    hook_config = {
        **DEFAULT_CHAIN_CONFIG,
        "write_tools": ["mcp__controls__channel_write"],
        "plan_mode_denied_tools": ["mcp__controls__channel_write"],
    }

    decisions = []
    for hook_name in ["osprey_plan_mode.py", *WRITE_HOOK_CHAIN]:
        result = hook_runner(
            hook_name,
            "mcp__controls__channel_write",
            {"operations": [{"channel": "TEST:PV", "value": 50.0}]},
            config_path=config,
            cwd=tmp_path,
            hook_config=hook_config,
            hook_input_extra={"hook_event_name": "PreToolUse", "permission_mode": "plan"},
        )
        if result is not None:
            decision = result.get("hookSpecificOutput", {}).get("permissionDecision")
            if decision is not None:
                decisions.append((hook_name, decision))

    assert decisions == [("osprey_plan_mode.py", "deny")]
