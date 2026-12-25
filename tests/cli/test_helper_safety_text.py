"""A helper that can run code reads the control-system safety text.

The demo's ``pyat-specialist`` holds the Python executor, which reaches the
control system like the main session does. Its assembled prompt carries the
raw-client refusals and the write switch. The pointer to the connections skill
is the main session's: a helper cannot open a skill, and the render installs
the skill for the main session.
"""

from __future__ import annotations

from tests._builds import BuiltProject


def test_a_code_running_helper_reads_the_control_system_safety_text(
    built_demo: BuiltProject,
) -> None:
    render = built_demo.build_dir
    helper = (render / ".claude" / "agents" / "pyat-specialist.md").read_text("utf-8")
    assert "mcp__python__execute" in helper
    assert "Never use a control-system client library directly" in helper
    assert "`RAW_CLIENT_WRITE`" in helper
    assert "## The Write Switch" in helper
    assert "`control-system-connections` skill" not in helper
    assert "`control-system-connections` skill" in (render / "CLAUDE.md").read_text("utf-8")
    assert (render / ".claude" / "skills" / "control-system-connections" / "SKILL.md").is_file()
