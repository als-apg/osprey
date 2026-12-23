"""The handle table: the change targets that are not one config key.

The spelling parser is held to every handle and to the config keys it must
leave alone, and each target to where its checked value comes from.
"""

from __future__ import annotations

import pytest

from osprey.settings_changes.handles import (
    KEY_BASE_SOURCE,
    BaseSource,
    base_source_of,
    handle_of,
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


@pytest.mark.parametrize(
    ("target", "source"),
    [
        ("control_system.limits_checking.mode", BaseSource.CONFIG),
        ("skills:logbook", BaseSource.FORGE),
        ("watchdogs.guard.enabled", BaseSource.WATCHDOGS),
        ("text:safety", BaseSource.TEXT),
        ("person-text:alice", BaseSource.TEXT),
    ],
)
def test_each_target_is_checked_against_its_base_source(target: str, source: BaseSource) -> None:
    assert base_source_of(target) is source
