"""The handle table: the change targets that are not one config key.

Each handle is held to the file it lands in, whom it reaches, where its checked
value comes from and the data its marks are computed from; the spelling parser
is held to every handle and to the config keys it must leave alone.
"""

from __future__ import annotations

import pytest

from osprey.cli.build_profile_person import SETTINGS_EDITING_SKILL
from osprey.settings_changes.handles import (
    HANDLES,
    KEY_BASE_SOURCE,
    LOOSENING_SKILLS,
    BaseSource,
    FileKind,
    Reach,
    base_source_of,
    handle_of,
)
from osprey.settings_registry import Direction, DirectionKind, registry


def test_the_table_holds_the_six_handles() -> None:
    assert set(HANDLES) == {
        "skills",
        "person-skill",
        "limits",
        "watchdogs",
        "text",
        "person-text",
    }


@pytest.mark.parametrize(
    ("kind", "file", "reach", "base", "admin_only"),
    [
        ("skills", FileKind.PROFILE, Reach.EVERY_LOGIN, BaseSource.FORGE, True),
        ("person-skill", FileKind.PERSON, Reach.THIS_LOGIN, BaseSource.PERSON_FILE, False),
        ("limits", FileKind.LIMITS, Reach.EVERY_LOGIN, BaseSource.LIMITS_ENTRY, False),
        ("watchdogs", FileKind.PROFILE, Reach.EVERY_LOGIN, BaseSource.WATCHDOGS, False),
        ("text", FileKind.AGENT, Reach.EVERY_LOGIN, BaseSource.TEXT, False),
        ("person-text", FileKind.AGENT, Reach.THIS_LOGIN, BaseSource.TEXT, False),
    ],
)
def test_each_handle_lands_where_the_scope_table_says(
    kind: str, file: FileKind, reach: Reach, base: BaseSource, admin_only: bool
) -> None:
    handle = HANDLES[kind]
    assert (handle.file, handle.reach, handle.base_source, handle.admin_only) == (
        file,
        reach,
        base,
        admin_only,
    )


@pytest.mark.parametrize(
    ("target", "kind", "name"),
    [
        ("skills:logbook", "skills", "logbook"),
        ("person-skill:pyat-specialist", "person-skill", "pyat-specialist"),
        ("limits:SR:RF:CAVITY:01:FREQUENCY:SP", "limits", "SR:RF:CAVITY:01:FREQUENCY:SP"),
        ("watchdogs.guard-circumvention.enabled", "watchdogs", "guard-circumvention"),
        ("text:web-terminal-base", "text", "web-terminal-base"),
        ("text:safety", "text", "safety"),
        ("person-text:alice", "person-text", "alice"),
    ],
)
def test_a_handle_target_parses_to_its_handle_and_argument(
    target: str, kind: str, name: str
) -> None:
    found = handle_of(target)
    assert found is not None
    handle, argument = found
    assert (handle.kind, argument) == (kind, name)
    assert handle.target(argument) == target


@pytest.mark.parametrize(
    "target",
    [
        "approval.tools.entry_publish",
        "code_review.enabled",
        "watchdogs",
        "watchdogs..enabled",
        "watchdogs.a.b.enabled",
        "skills:",
        "unknown:thing",
        "watchdogs:guard",
        "text:",
        "person-text:",
        "text",
    ],
)
def test_a_config_key_or_a_malformed_handle_is_no_handle(target: str) -> None:
    assert handle_of(target) is None


def test_a_config_key_is_checked_against_the_render() -> None:
    assert KEY_BASE_SOURCE is BaseSource.CONFIG
    assert base_source_of("control_system.limits_checking.mode") is BaseSource.CONFIG
    assert base_source_of("skills:logbook") is BaseSource.FORGE
    assert base_source_of("watchdogs.guard.enabled") is BaseSource.WATCHDOGS
    assert base_source_of("text:safety") is BaseSource.TEXT
    assert base_source_of("person-text:alice") is BaseSource.TEXT


def test_turning_the_settings_editing_skill_on_loosens() -> None:
    assert frozenset({SETTINGS_EDITING_SKILL}) == LOOSENING_SKILLS
    assert HANDLES["skills"].loosening_on == LOOSENING_SKILLS
    assert HANDLES["person-skill"].loosening_on == LOOSENING_SKILLS


def test_a_limits_entry_loosens_as_its_range_widens_and_its_checks_drop() -> None:
    limits = HANDLES["limits"]
    assert dict(limits.field_directions) == {
        "min_value": Direction(DirectionKind.RANGE, "high-safe"),
        "max_value": Direction(DirectionKind.RANGE, "low-safe"),
        "max_step": Direction(DirectionKind.RANGE, "low-safe"),
        "writable": Direction(DirectionKind.SAFE, False),
        "confirm": Direction(DirectionKind.SAFE, True),
    }


def test_removing_a_limits_entry_is_strict_and_adding_one_loosens_under_exclusive() -> None:
    limits = HANDLES["limits"]
    assert limits.strict_on == frozenset({"remove"})
    assert limits.add_loosens_in_mode == "exclusive"
    assert "exclusive" in registry().keys["control_system.limits_checking.mode"].values


def test_a_watchdog_is_safe_on() -> None:
    watchdog = HANDLES["watchdogs"]
    assert watchdog.direction == Direction(DirectionKind.SAFE, True)
    # Watchdog off loosens but is not one of the strict lines.
    assert watchdog.strict_on == frozenset()


@pytest.mark.parametrize("kind", ["text", "person-text"])
def test_a_text_line_carries_no_direction_and_accept_all_skips_it(kind: str) -> None:
    # A typo fix is not "loosening": text carries no direction mark, and every
    # text line waits for the admin's own decision.
    handle = HANDLES[kind]
    assert handle.accept_all_skips is True
    assert handle.direction is None
    assert handle.loosening_on == frozenset()
    assert dict(handle.field_directions) == {}
    assert handle.strict_on == frozenset()


@pytest.mark.parametrize("kind", ["skills", "person-skill", "limits", "watchdogs"])
def test_accept_all_leaves_the_other_handles_to_their_marks(kind: str) -> None:
    assert HANDLES[kind].accept_all_skips is False
