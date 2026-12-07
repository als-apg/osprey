"""The framework's session-event wiring agrees with each guard's own frontmatter.

``_FRAMEWORK_EVENT_HOOKS`` is the one producer of the matchers, timeouts and
in-event order of the session-event rules; each library hook's frontmatter
``event:`` line says which events the hook is written to handle. The two are
written by hand in different files, so they are checked against each other in
both directions: every (guard, event) pair the table wires is one the guard
declares, and every session event a library hook declares is one the table
wires it to.

Tool events (``PreToolUse`` and friends) are wired from frontmatter alone and
are outside this check.
"""

from __future__ import annotations

import pytest

from osprey.cli.templates.artifact_library import (
    hook_events,
    list_artifacts,
    resolve_artifact,
)
from osprey.cli.templates.claude_code import _FRAMEWORK_EVENT_HOOKS

#: The events the framework wires from ``_FRAMEWORK_EVENT_HOOKS`` rather than
#: from hook frontmatter. Written out here, not read from the table, so a
#: session event dropped from the table entirely is still caught by the
#: reverse check.
SESSION_EVENTS = frozenset({"SessionStart", "UserPromptSubmit", "Stop", "StopFailure"})


def _table_pairs() -> set[tuple[str, str]]:
    return {
        (name, event)
        for event, _matcher, entries in _FRAMEWORK_EVENT_HOOKS
        for name, _timeout in entries
    }


def _frontmatter_pairs() -> set[tuple[str, str]]:
    return {
        (name, event)
        for name in list_artifacts("hooks")
        for event in hook_events(resolve_artifact("hooks", name))
        if event in SESSION_EVENTS
    }


def test_table_wires_only_session_events():
    events = {event for event, _matcher, _entries in _FRAMEWORK_EVENT_HOOKS}
    assert events == SESSION_EVENTS


def test_every_table_guard_is_a_library_hook():
    library = set(list_artifacts("hooks"))
    missing = sorted({name for name, _event in _table_pairs()} - library)
    assert not missing, f"_FRAMEWORK_EVENT_HOOKS names hooks not in the library: {missing}"


@pytest.mark.parametrize("pair", sorted(_table_pairs()), ids=lambda p: f"{p[0]}@{p[1]}")
def test_table_pair_is_declared_in_frontmatter(pair):
    name, event = pair
    declared = hook_events(resolve_artifact("hooks", name))
    assert event in declared, (
        f"_FRAMEWORK_EVENT_HOOKS wires {name!r} on {event}, "
        f"but its frontmatter declares only {declared}"
    )


def test_every_frontmatter_session_event_is_wired_by_the_table():
    unwired = sorted(_frontmatter_pairs() - _table_pairs())
    assert not unwired, (
        f"hooks declare session events that _FRAMEWORK_EVENT_HOOKS does not wire them on: {unwired}"
    )


def test_pair_sets_are_equal():
    assert _table_pairs() == _frontmatter_pairs()
