"""Hook commands in the registry are built from the build-artifact catalog.

Each framework ``HookEntry`` names its script through the catalog row's
``output_path``, so the path a hook is rendered to and the path a rule runs
are one fact. The pinned literals below are the commands as they were spelled
by hand; deriving them must not change a single byte, because rules are matched
by exact command equality, by identity and by regex on the rendered string.
"""

from __future__ import annotations

import pytest

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog
from osprey.registry import mcp

#: name in ``osprey.registry.mcp`` -> (command, timeout) as spelled by hand.
PINNED: dict[str, tuple[str, int]] = {
    "_APPROVAL": (
        'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_approval.py" --budget 5',
        5,
    ),
    "_APPROVAL_PREFLIGHT": (
        'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_approval.py" --budget 30',
        30,
    ),
    "_APPROVAL_CONFIRM": (
        'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_approval.py" --budget 30',
        30,
    ),
    "_WRITES_CHECK": (
        'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_writes_check.py"',
        5,
    ),
    "_LIMITS": (
        'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_limits.py"',
        10,
    ),
    "_ERROR_GUIDANCE": (
        'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_error_guidance.py"',
        5,
    ),
    "_CF_FEEDBACK": (
        'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_cf_feedback_capture.py"',
        10,
    ),
}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_hook_entry_matches_pinned_literal(name: str) -> None:
    entry = getattr(mcp, name)
    command, timeout = PINNED[name]
    assert entry.type == "command"
    assert entry.command == command
    assert entry.timeout == timeout


def test_hook_presets_keys_and_entries_unchanged() -> None:
    assert list(mcp.HOOK_PRESETS) == ["approval", "limits"]
    assert mcp.HOOK_PRESETS["approval"] is mcp._APPROVAL
    assert mcp.HOOK_PRESETS["limits"] is mcp._LIMITS


def test_approval_entry_budget_tracks_timeout() -> None:
    entry = mcp._approval_entry(17)
    assert entry.command == (
        'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_approval.py" --budget 17'
    )
    assert entry.timeout == 17


def test_hook_command_names_catalog_output_path() -> None:
    catalog = BuildArtifactCatalog.default()
    for short in ("approval", "writes-check", "limits", "error-guidance", "cf-feedback-capture"):
        artifact = catalog.get(f"hooks/{short}")
        assert artifact is not None
        assert mcp._hook_command(f"hooks/{short}") == (
            f'python3 "$CLAUDE_PROJECT_DIR/{artifact.output_path}"'
        )


def test_hook_command_unknown_name_raises() -> None:
    with pytest.raises(KeyError, match="hooks/no-such-hook"):
        mcp._hook_command("hooks/no-such-hook")
