"""The limits hook's deny ends with the machine-readable limits mark.

The deny text is for the agent; the mark on its last line,
``[osprey-limits: <JSON list>]``, is what the web terminal reads to show the
deny as a ``limits_violation`` refusal. Each entry names the refused write's
channel, attempted value and violation type, taken from the validator's error.
"""

from __future__ import annotations

import json
import re

import yaml

from osprey.interfaces.web_terminal.tool_preview import LIMITS_MARK, tool_result_refusal

WRITE = "mcp__controls__channel_write"
MARK_LINE = re.compile(r"^\[osprey-limits: (.*)\]$")


def _config(tmp_path, channels_db):
    """A deployment-wide posture: one simulated connector, writes armed, limits on."""
    db_path = tmp_path / "channel_limits.json"
    db_path.write_text(json.dumps(channels_db))
    section = {
        "type": "virtual_accelerator",
        "connector": {"virtual_accelerator": {"serving": "in_process"}},
        "writes_enabled": True,
        "limits_checking": {
            "enabled": True,
            "mode": "exclusive",
            "database_path": str(db_path),
        },
    }
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.dump({"control_system": section}))
    return config_path


def _deny_reason(result) -> str:
    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "deny"
    return output["permissionDecisionReason"]


def _mark(reason: str) -> list[dict]:
    last = reason.rsplit("\n", 1)[-1]
    match = MARK_LINE.match(last)
    assert match, f"deny does not end with the limits mark: {last!r}"
    return json.loads(match.group(1))


DB = {
    "TEST:PV": {"min_value": 0.0, "max_value": 100.0, "writable": True},
    "TEST:RO": {"writable": False},
}


def test_a_value_above_its_maximum_is_marked(tmp_path, hook_runner):
    result = hook_runner(
        "osprey_limits.py",
        WRITE,
        {"operations": [{"channel": "TEST:PV", "value": 999.0}]},
        config_path=_config(tmp_path, DB),
        cwd=tmp_path,
    )

    reason = _deny_reason(result)

    assert "CHANNEL LIMITS VIOLATION" in reason
    assert _mark(reason) == [
        {"channel": "TEST:PV", "attempted_value": 999.0, "violation_type": "MAX_EXCEEDED"}
    ]


def test_the_single_write_form_is_marked(tmp_path, hook_runner):
    result = hook_runner(
        "osprey_limits.py",
        WRITE,
        {"channel": "TEST:PV", "value": -5},
        config_path=_config(tmp_path, DB),
        cwd=tmp_path,
    )

    assert _mark(_deny_reason(result)) == [
        {"channel": "TEST:PV", "attempted_value": -5, "violation_type": "MIN_EXCEEDED"}
    ]


def test_every_refused_write_of_a_batch_is_marked_and_a_passing_one_is_not(tmp_path, hook_runner):
    result = hook_runner(
        "osprey_limits.py",
        WRITE,
        {
            "operations": [
                {"channel": "TEST:PV", "value": 50.0},
                {"channel": "TEST:RO", "value": 1},
                {"channel": "TEST:UNLISTED", "value": 2},
            ]
        },
        config_path=_config(tmp_path, DB),
        cwd=tmp_path,
    )

    assert _mark(_deny_reason(result)) == [
        {"channel": "TEST:RO", "attempted_value": 1, "violation_type": "READ_ONLY_CHANNEL"},
        {"channel": "TEST:UNLISTED", "attempted_value": 2, "violation_type": "UNLISTED_CHANNEL"},
    ]


def test_an_allowed_write_carries_no_mark(tmp_path, hook_runner):
    result = hook_runner(
        "osprey_limits.py",
        WRITE,
        {"operations": [{"channel": "TEST:PV", "value": 50.0}]},
        config_path=_config(tmp_path, DB),
        cwd=tmp_path,
    )

    assert result is None


def test_the_terminal_reads_the_hook_deny_as_a_limits_refusal(tmp_path, hook_runner):
    """The deny as the CLI hands it back (lead, command, reason) is a limits refusal."""
    reason = _deny_reason(
        hook_runner(
            "osprey_limits.py",
            WRITE,
            {"operations": [{"channel": "TEST:PV", "value": 999.0}]},
            config_path=_config(tmp_path, DB),
            cwd=tmp_path,
        )
    )
    text = f"PreToolUse:{WRITE} hook error: [python3 .claude/hooks/osprey_limits.py]: {reason}"

    refusal, stripped = tool_result_refusal(text, is_error=True)

    assert refusal is not None
    assert refusal["reason"] == "limits_violation"
    assert refusal["violations"] == [
        {"channel": "TEST:PV", "attempted_value": 999.0, "violation_type": "MAX_EXCEEDED"}
    ]
    assert "TEST:PV" in refusal["phrase"]
    assert f"[{LIMITS_MARK}: " not in stripped
    assert "CHANNEL LIMITS VIOLATION" in stripped


def test_the_hook_and_the_terminal_spell_the_mark_alike():
    import osprey.templates.claude_code.claude.hooks.osprey_limits as hook

    assert hook.LIMITS_MARK == LIMITS_MARK
