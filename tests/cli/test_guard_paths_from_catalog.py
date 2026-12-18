"""The hand-wired guard script locations come from the build catalog's rows.

The watchdog trigger, the edit guard and the approval hook's outcome rules are
wired outside the profile's ``hooks:`` selection, so ``claude_code.py`` names
their scripts itself. Those names are read from each row's ``output_path``; the
rendered strings stay exactly what ``settings.json`` has always carried.
"""

from __future__ import annotations

import pytest

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog
from osprey.cli.templates import claude_code


@pytest.fixture(scope="module")
def catalog() -> BuildArtifactCatalog:
    return BuildArtifactCatalog.default()


def test_watchdog_trigger_output_is_pinned() -> None:
    assert claude_code._WATCHDOG_TRIGGER_OUTPUT == ".claude/hooks/osprey_watchdog_trigger.py"


def test_edit_guard_output_is_pinned() -> None:
    assert claude_code._EDIT_GUARD_OUTPUT == ".claude/hooks/osprey_edit_guard.py"


def test_approval_outcome_command_is_pinned() -> None:
    assert (
        claude_code._APPROVAL_OUTCOME_COMMAND
        == 'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/osprey_approval.py"'
    )


@pytest.mark.parametrize(
    ("attr", "row"),
    [
        ("_WATCHDOG_TRIGGER_OUTPUT", "hooks/watchdog-trigger"),
        ("_EDIT_GUARD_OUTPUT", "hooks/edit-guard"),
    ],
)
def test_guard_output_equals_catalog_row(catalog, attr: str, row: str) -> None:
    artifact = catalog.get(row)
    assert artifact is not None
    assert getattr(claude_code, attr) == artifact.output_path


def test_guard_rows_named_by_the_short_hook_names(catalog) -> None:
    for short in (claude_code.WATCHDOG_TRIGGER_HOOK, claude_code.EDIT_GUARD_HOOK, "approval"):
        assert catalog.get(f"hooks/{short}") is not None


def test_approval_outcome_command_runs_the_catalog_row(catalog) -> None:
    artifact = catalog.get("hooks/approval")
    assert artifact is not None
    assert claude_code._APPROVAL_OUTCOME_COMMAND == (
        f'python3 "$CLAUDE_PROJECT_DIR/{artifact.output_path}"'
    )
