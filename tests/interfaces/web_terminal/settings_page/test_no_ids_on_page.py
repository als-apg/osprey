"""R2: no tool id, config key, file path or Claude Code name in what the page writes.

Every string of every section payload and of the search index is walked, over
every fixture render and over renders carrying an action and a helper server
the registry has no words for. Render data quoted as written is excluded by
field: names (channels, helpers, skills, instruction pieces), descriptions,
bodies and units.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator
from typing import Any

import pytest

from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.render_reader import RenderFacts, read_render
from osprey.settings_registry import registry

from .conftest import FixtureRenders

pytestmark = pytest.mark.slow

#: Fields that quote render data as written.
QUOTED_FIELDS = frozenset({"name", "description", "body", "unit"})

#: Names the agent runtime uses that the page must never write.
CLAUDE_CODE_NAMES = (
    "PreToolUse",
    "PostToolUse",
    "UserPromptSubmit",
    "settings.json",
    "CLAUDE.md",
    "mcpServers",
    "subagent",
    "hook_config",
    "Bash",
    "WebFetch",
    "MultiEdit",
    "NotebookEdit",
    "TodoWrite",
)

_TOOL_ID = re.compile(r"mcp__")
_FILE_EXTENSION = re.compile(r"\.(ya?ml|md|json|py|sh|txt|toml|cfg)\b")
_LEADING_SLASH = re.compile(r"(?:^|\s)/[\w.-]")
_CLAUDE_CODE = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in CLAUDE_CODE_NAMES) + r")\b")
_TOKEN = re.compile(r"[\w.<>*-]+")


def _strings(value: Any, field: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in QUOTED_FIELDS:
                yield from _strings(item, key)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item, field)
    elif isinstance(value, str):
        yield field, value


def _payloads(facts: RenderFacts) -> dict[str, Any]:
    return {
        "overview": payload.overview(facts, notes_count=0),
        "channel-limits": payload.channel_limits(facts),
        "not-listed": payload.not_listed(facts, "", 0),
        "permissions": payload.permissions(facts),
        "checks": payload.checks(facts),
        "assistant": payload.assistant(facts),
        "search": payload.search_index(facts),
    }


def _leaks(facts: RenderFacts) -> list[str]:
    dotted_keys = {key for key in registry().keys if "." in key}
    found = []
    for part, served in _payloads(facts).items():
        for field, text in _strings(served):
            reasons = []
            if _TOOL_ID.search(text):
                reasons.append("tool id")
            if _FILE_EXTENSION.search(text) or _LEADING_SLASH.search(text):
                reasons.append("file path")
            if _CLAUDE_CODE.search(text):
                reasons.append("Claude Code name")
            if any(token.rstrip(".") in dotted_keys for token in _TOKEN.findall(text)):
                reasons.append("config key")
            if reasons:
                found.append(f"{part}.{field}: {text!r} ({', '.join(reasons)})")
    return found


@pytest.mark.parametrize(
    "name", ["regular", "admin", "person", "person_login", "three_limits", "no_limits"]
)
def test_no_ids_on_any_fixture_render(name: str, fixture_renders: FixtureRenders) -> None:
    facts = read_render(getattr(fixture_renders, name))
    assert _leaks(facts) == []


def test_no_ids_for_an_action_and_a_server_the_registry_has_no_words_for(
    fixture_renders: FixtureRenders,
) -> None:
    facts = read_render(fixture_renders.regular)
    helper = dataclasses.replace(
        facts.helpers[0], tools=("mcp__beam_dump__open_valve", "mcp__python__execute", "Read")
    )
    facts = dataclasses.replace(
        facts,
        approval_tools=(*facts.approval_tools, "mcp__magnets__ramp_supply"),
        governed_tools=(*facts.governed_tools, "mcp__magnets__ramp_all"),
        helpers=(*facts.helpers, helper),
    )
    assert _leaks(facts) == []
    labels = [
        row["label"] for group in payload.permissions(facts)["groups"] for row in group["rows"]
    ]
    assert "Ramp supply" in labels


def test_the_leak_check_catches_each_kind() -> None:
    """The patterns are not vacuous: each kind of leak is caught."""
    dotted_keys = {key for key in registry().keys if "." in key}
    assert _TOOL_ID.search("mcp__python__execute")
    assert _FILE_EXTENSION.search("see config.yml")
    assert _LEADING_SLASH.search("under /opt/osprey")
    assert _CLAUDE_CODE.search("a PreToolUse rule")
    assert "approval.default_policy" in dotted_keys
    assert list(_strings({"label": "x", "name": "mcp__a__b", "rows": [{"value": "y"}]})) == [
        ("label", "x"),
        ("value", "y"),
    ]
