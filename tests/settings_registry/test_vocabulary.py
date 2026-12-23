"""The registry's page copy speaks OSPREY words only.

Every label and meaning the settings registry carries -- page section labels
and copy, family labels and meanings, key labels and groups -- is text a person reads on the
settings page. None of it may name the assistant product the deployment runs
on or its settings, spell a harness file path, a tool id or a config key: the
page describes what a setting decides, never how the harness spells it.

The patterns below are deliberately shape-based (a snake_case word, a dotted
key, a path, a camelCase setting name) so a new label cannot slip a key or a
tool id past them by spelling one the lists here do not name. Tool ids made of
one ordinary English word (``search``, ``check``) are left to that shape rule:
forbidding the word itself would forbid plain English.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping

import pytest

from osprey.cli.templates.claude_code import CLAUDE_CODE_HOOK_EVENTS
from osprey.registry.mcp import FRAMEWORK_AGENTS, FRAMEWORK_SERVERS
from osprey.settings_registry import SettingsRegistry

#: The assistant product, its instruction files and its own setting words.
_PRODUCT_WORDS = (
    r"\bclaude\b",
    r"\bagents\.md\b",
    r"\bmcp\b",
    r"\bhooks?\b",
    r"\bsub-?agents?\b",
    r"\boutput styles?\b",
    r"\bslash commands?\b",
    r"\bsettings(\.local)?\.json\b",
)

#: Shapes no page copy takes: identifiers, keys, paths and markup.
_SHAPES = {
    "snake_case identifier": r"\b[a-z0-9]+_[a-z0-9_]+\b",
    "camelCase setting name": r"\b[a-z]+[A-Z][A-Za-z]*\b",
    "dotted config key": r"\b[a-z][a-z0-9_-]*\.[a-z][a-z0-9_-]*\b",
    "file path": r"/|~|\.claude\b",
    "file name": r"\.(py|json|md|ya?ml|j2|toml|sh)\b",
    "backtick": r"`",
}


def _tool_ids() -> set[str]:
    ids: set[str] = set()
    for server in FRAMEWORK_SERVERS.values():
        for field in ("permissions_allow", "permissions_ask", "fixed_allow", "fixed_ask"):
            ids.update(getattr(server, field) or ())
    return ids


def _agent_names() -> set[str]:
    agents = FRAMEWORK_AGENTS
    names = agents.keys() if isinstance(agents, dict) else agents
    return {name if isinstance(name, str) else name.name for name in names}


def _forbidden_names(reg: SettingsRegistry) -> set[str]:
    """Spelled names copy may not carry: multi-word tool ids, helper ids, hook events."""
    names = {tool for tool in _tool_ids() if "_" in tool}
    names |= _agent_names()
    names |= {
        dotted.rsplit(".", 1)[-1] for dotted in reg.keys if dotted.startswith("approval.tools.")
    }
    # One-word events (Stop, Notification) are ordinary English words.
    names |= {event for event in CLAUDE_CODE_HOOK_EVENTS if re.search(r"[a-z][A-Z]", event)}
    return names


def _offences(text: str, names: set[str]) -> list[str]:
    found = [pattern for pattern in _PRODUCT_WORDS if re.search(pattern, text, re.IGNORECASE)]
    found += [shape for shape, pattern in _SHAPES.items() if re.search(pattern, text)]
    found += [name for name in names if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text)]
    return found


def _copy_leaves(where: str, value: object) -> Iterator[tuple[str, str]]:
    """Every text leaf of a section's copy; the names are lookup keys, never printed."""
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, Mapping):
        for name, child in value.items():
            yield from _copy_leaves(f"{where}.{name}", child)
    else:
        for index, child in enumerate(value):  # type: ignore[call-overload]
            yield from _copy_leaves(f"{where}[{index}]", child)


def _page_copy(reg: SettingsRegistry) -> Iterator[tuple[str, str]]:
    for section in reg.sections:
        yield f"page section {section.id} label", section.label
        yield from _copy_leaves(f"page section {section.id} copy", section.copy)
    for family in reg.families:
        yield f"family {family.id} label", family.label
        yield f"family {family.id} meaning", family.meaning
    for dotted, row in reg.keys.items():
        if row.label is not None:
            yield f"key {dotted} label", row.label
        if row.group is not None:
            yield f"key {dotted} group", row.group


def test_the_registry_carries_page_copy(packaged: SettingsRegistry) -> None:
    labelled = [where for where, _ in _page_copy(packaged) if where.startswith("key ")]
    assert labelled, "no key carries a label; the vocabulary check would hold nothing"
    grouped = [where for where, _ in _page_copy(packaged) if where.endswith(" group")]
    assert grouped, "no key carries a group; the vocabulary check would hold nothing"
    copied = [where for where, _ in _page_copy(packaged) if " copy." in where]
    assert copied, "no section carries copy; the vocabulary check would hold nothing"


def test_no_page_copy_uses_forbidden_vocabulary(packaged: SettingsRegistry) -> None:
    names = _forbidden_names(packaged)
    offending = [
        (where, text, offences)
        for where, text in _page_copy(packaged)
        if (offences := _offences(text, names))
    ]
    assert not offending, f"page copy using forbidden vocabulary: {offending}"


@pytest.mark.parametrize(
    ("text", "offence"),
    [
        ("Which tools Claude Code may use", r"\bclaude\b"),
        ("The CLAUDE.md instructions", r"\bclaude\b"),
        ("The AGENTS.md instructions", r"\bagents\.md\b"),
        ("MCP servers the agent reaches", r"\bmcp\b"),
        ("The hooks that run first", r"\bhooks?\b"),
        ("Which subagents it may call", r"\bsub-?agents?\b"),
        ("The output style it answers in", r"\boutput styles?\b"),
        ("The slash commands it offers", r"\bslash commands?\b"),
        ("Rules written to settings.json", r"\bsettings(\.local)?\.json\b"),
        ("Policy for channel_read", "snake_case identifier"),
        ("The permissionMode it starts in", "camelCase setting name"),
        ("Stated at approval.default_policy", "dotted config key"),
        ("Kept under .claude/rules", "file path"),
        ("The reviewer.md prompt", "file name"),
        ("The `writes` switch", "backtick"),
        ("Runs on PreToolUse", "PreToolUse"),
        ("The logbook-search helper", "logbook-search"),
    ],
)
def test_the_check_catches_harness_vocabulary(
    packaged: SettingsRegistry, text: str, offence: str
) -> None:
    assert offence in _offences(text, _forbidden_names(packaged))


@pytest.mark.parametrize(
    "text",
    [
        "Read channel values",
        "Logbook search helper",
        "Judge via OpenRouter: request token limit",
        "Review time limit (s)",
        "Whether the agent may change machine values, which logins may, and the checks "
        "every write passes first.",
    ],
)
def test_the_check_passes_osprey_words(packaged: SettingsRegistry, text: str) -> None:
    assert not _offences(text, _forbidden_names(packaged)), text
