"""The packaged manifest's registry data: sections, families, key fields and protection.

The settings registry reads ``page_sections:``, ``setting_families:`` and the
optional per-key columns from the packaged config-key manifest. These tests load
that manifest through the real loader and hold it to what the rest of the
framework relies on:

* it loads -- every key sits in exactly one family, every glob claims a key;
* the page sections are the settings page's rows, in page order;
* every family states its page copy, and the families shown on the page are the
  ones whose keys back a page row, each key of them typed and labelled;
* each enum offers the values its reader accepts, wherever the code states them;
* the runtime-write key and the derived keys carry today's facts;
* the protection the families derive answers every path of the pinned record
  (``tests/fixtures/settings_registry/protected_answers.json``) the way the
  hand-written table answered it.
"""

from __future__ import annotations

import json
import typing
from collections.abc import Iterator
from pathlib import Path

import pytest

from osprey import settings_registry
from osprey.agent_runner.launcher import THINKING_DISPLAY_VALUES
from osprey.cli.chat_cmd import chat
from osprey.cli.derived_keys import _DERIVED_KEY_SOURCES
from osprey.models.jev.config import Route
from osprey.services.code_review.settings import LEVELS
from osprey.settings_registry import SettingsRegistry, ValueType, key_path_matches
from osprey_connectors.types import LIMITS_MODES, TIER_WORDS

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES = _REPO_ROOT / "tests" / "fixtures" / "settings_registry"
RECORD_PATH = _FIXTURES / "protected_answers.json"

#: The settings page's sections, in page order: the first screen itself, then
#: its rows.
PAGE_SECTIONS = (
    ("first-screen", "Settings"),
    ("assistant", "Assistant"),
    ("channel-limits", "Channel limits"),
    ("permissions", "Permissions"),
    ("checks", "Checks"),
    ("notes", "Notes"),
    ("requests", "Your change requests"),
    ("incoming", "Incoming change requests"),
)

#: The families the settings page shows, and the section that shows each: the
#: ones whose keys back a row of the page.
SHOWN_FAMILIES = {
    "approval": "permissions",
    "per-action-approval": "permissions",
    "write-access": "checks",
    "watchdogs-and-code-review": "checks",
    "model": "assistant",
}

#: The key the running deployment writes beneath; its subtree stays open.
RUNTIME_WRITE_KEY = "simulation.state_dir"


def _effort_choices() -> tuple[str, ...]:
    option = next(param for param in chat.params if param.name == "effort")
    return tuple(option.type.choices)


#: Each enum whose reader states the values it accepts, with those values in
#: the reader's order.
READER_VALUES = {
    "control_system.writes": tuple(TIER_WORDS),
    "control_system.limits_checking.mode": tuple(LIMITS_MODES),
    "claude_code.effort": _effort_choices(),
    "code_review.level": tuple(LEVELS),
    "claude_code.thinking.display": tuple(THINKING_DISPLAY_VALUES),
    "api.jev.route": typing.get_args(Route),
}

#: The approval policies. The approval check branches on each policy word in
#: turn and names no list of them, so the values are held to the pinned record
#: of the form that offers them.
APPROVAL_POLICY_KEY = "approval.default_policy"

#: Exact exemptions today's table carries, each by a different route: a manifest
#: key claimed by a family the agent may change, and a path no key declares.
EXEMPTIONS = {("hooks", "debug"), ("web_terminal", "port")}


@pytest.fixture(scope="module")
def packaged() -> Iterator[SettingsRegistry]:
    settings_registry.registry.cache_clear()
    try:
        yield settings_registry.registry()
    finally:
        settings_registry.registry.cache_clear()


def _derived_protected(reg: SettingsRegistry, path: tuple[str, ...]) -> bool:
    patterns = reg.agent_protected_patterns()
    if not any(key_path_matches(pattern, path) for pattern in patterns):
        return False
    return path not in reg.agent_exemptions()


def test_the_packaged_manifest_loads(packaged: SettingsRegistry) -> None:
    assert packaged.families
    for dotted in packaged.keys:
        assert packaged.family_of(dotted).id


def test_page_sections_are_the_page_rows_in_order(packaged: SettingsRegistry) -> None:
    assert tuple((s.id, s.label) for s in packaged.sections) == PAGE_SECTIONS


def _one_sentence(text: object) -> bool:
    return isinstance(text, str) and text.endswith(".") and text.count(". ") == 0


def test_every_detail_tab_and_group_has_one_help_sentence(packaged: SettingsRegistry) -> None:
    """The "?" beside each detail title, Assistant tab and permission group has its sentence."""
    details = [s for s in packaged.sections if s.id != "first-screen"]
    assert all(_one_sentence(s.copy.get("help")) for s in details), [
        s.id for s in details if not _one_sentence(s.copy.get("help"))
    ]
    tabs = next(s for s in packaged.sections if s.id == "assistant").copy["tabs"]
    assert set(tabs) == {"instructions", "helpers", "skills", "library"}
    assert all(_one_sentence(tab["help"]) for tab in tabs.values())
    perms = next(s for s in packaged.sections if s.id == "permissions").copy
    groups = {
        row.group
        for dotted, row in packaged.keys.items()
        if dotted.startswith("approval.tools.") and row.label and row.group
    }
    groups |= {perms["other_group"], perms["fixed_group"]}
    helps = perms["group_help"]
    assert groups <= set(helps), sorted(groups - set(helps))
    assert all(_one_sentence(helps[group]) for group in groups)


def test_the_shown_families_are_the_page_rows(packaged: SettingsRegistry) -> None:
    shown = {f.id: f.page for f in packaged.families if f.page is not None}
    assert shown == SHOWN_FAMILIES


def test_every_key_of_a_shown_family_is_typed_and_labelled(packaged: SettingsRegistry) -> None:
    bare = [
        dotted
        for dotted, row in packaged.keys.items()
        if packaged.family_of(dotted).page is not None
        and (row.type is None or not (row.label or "").strip())
    ]
    assert not bare, f"shown keys without a type or a label: {bare}"


def test_every_key_label_is_page_copy(packaged: SettingsRegistry) -> None:
    for dotted, row in packaged.keys.items():
        if row.label is None:
            continue
        assert row.label == row.label.strip(), dotted
        assert not row.label.endswith("."), dotted


def test_each_enum_offers_what_its_reader_accepts(packaged: SettingsRegistry) -> None:
    for dotted, accepted in READER_VALUES.items():
        row = packaged.keys[dotted]
        assert row.type is ValueType.ENUM, dotted
        assert row.values == accepted, dotted


def test_each_approval_policy_enum_offers_the_recorded_policies(
    packaged: SettingsRegistry,
) -> None:
    default_policy = packaged.keys[APPROVAL_POLICY_KEY]
    assert default_policy.type is ValueType.ENUM
    policies = default_policy.values
    assert policies
    tools = packaged.keys["approval.tools"]
    assert tools.item is not None
    assert tools.item["values"] == policies
    for dotted, row in packaged.keys.items():
        if dotted == APPROVAL_POLICY_KEY or dotted.startswith("approval.tools."):
            assert row.type is ValueType.ENUM, dotted
            assert row.values == policies, dotted


def test_no_enum_escapes_a_reader_check(packaged: SettingsRegistry) -> None:
    unchecked = [
        dotted
        for dotted, row in packaged.keys.items()
        if row.type is ValueType.ENUM
        and dotted not in READER_VALUES
        and dotted != APPROVAL_POLICY_KEY
        and not dotted.startswith("approval.tools.")
    ]
    assert not unchecked, f"enums no test holds to a reader: {unchecked}"


def test_the_runtime_write_key_is_todays(packaged: SettingsRegistry) -> None:
    assert packaged.runtime_write_path_keys() == (RUNTIME_WRITE_KEY,)


def test_the_derived_keys_carry_todays_phrases(packaged: SettingsRegistry) -> None:
    assert dict(packaged.derived_key_phrases()) == _DERIVED_KEY_SOURCES


def test_every_family_states_its_copy(packaged: SettingsRegistry) -> None:
    for family in packaged.families:
        assert family.label.strip(), family.id
        assert family.meaning.strip().endswith("."), family.id
        assert family.label == family.label.strip()
    labels = [family.label for family in packaged.families]
    assert len(labels) == len(set(labels)), "two families share a label"


def test_every_unlisted_entry_gives_a_reason(packaged: SettingsRegistry) -> None:
    entries = [
        entry
        for family in packaged.families
        for entry in (*family.protects_unlisted, *family.exempts_unlisted)
    ]
    assert entries
    for entry in entries:
        assert entry.reason.strip(), entry.path


def test_the_exemptions_are_todays(packaged: SettingsRegistry) -> None:
    assert packaged.agent_exemptions() == EXEMPTIONS


def test_derived_protection_answers_the_pinned_record(packaged: SettingsRegistry) -> None:
    record = json.loads(RECORD_PATH.read_text(encoding="utf-8"))
    mismatches = [
        (entry["path"], entry["protected"])
        for entry in record["answers"]
        if _derived_protected(packaged, tuple(entry["path"])) != entry["protected"]
    ]
    assert not mismatches, (
        f"{len(mismatches)} path(s) answer differently from the pinned record "
        f"(path, recorded answer); fix the families, never the record: {mismatches[:20]}"
    )


# ── change fields ───────────────────────────────────────────────────────────

#: The scope table's keyed rows a person may propose a change to: every
#: per-action permission but the setup tool, which stays the access level's
#: decision, plus the limits mode and the code-review settings under Checks.
#: The code-review prompt is a file path the page cannot stage content for.
PROPOSABLE_NON_TOOL_KEYS = frozenset(
    {
        "control_system.limits_checking.mode",
        "code_review.enabled",
        "code_review.level",
        "code_review.modes",
        "code_review.time_limit",
    }
)

#: The permissions whose action reaches beyond OSPREY: publish, register a
#: panel, the three stop/remove rows, start a job by hand and propose a screen
#: for the shared library.
ACTS_OUTSIDE_KEYS = frozenset(
    {
        "approval.tools.entry_publish",
        "approval.tools.register_panel",
        "approval.tools.stop_run",
        "approval.tools.queue_stop",
        "approval.tools.queue_remove",
        "approval.tools.manual_fire",
        "approval.tools.propose_panel",
    }
)

#: The keyed strict lines: code review off, limits mode to written without a
#: range check.
STRICT_KEYS = frozenset({"code_review.enabled", "control_system.limits_checking.mode"})


def _tool_keys(packaged: SettingsRegistry) -> list[str]:
    return [
        dotted
        for dotted in packaged.keys
        if dotted.startswith("approval.tools.") and dotted.count(".") == 2
    ]


def test_the_proposable_keys_are_the_scope_tables_rows(packaged: SettingsRegistry) -> None:
    proposable = {dotted for dotted, row in packaged.keys.items() if row.proposable}
    tools = {
        dotted
        for dotted in _tool_keys(packaged)
        if packaged.family_of(dotted).id == "per-action-approval"
    }
    assert proposable == PROPOSABLE_NON_TOOL_KEYS | tools
    assert not packaged.keys["approval.tools.setup_patch"].proposable


def test_every_proposable_row_of_a_safety_family_carries_a_direction(
    packaged: SettingsRegistry,
) -> None:
    for dotted, row in packaged.keys.items():
        if row.proposable and packaged.family_of(dotted).safety:
            assert row.direction is not None, dotted


def test_every_served_permission_row_resolves_to_change_fields(
    packaged: SettingsRegistry,
) -> None:
    served = [
        dotted
        for dotted in _tool_keys(packaged)
        if packaged.family_of(dotted).id == "per-action-approval"
    ]
    served.append("approval.tools.a_deployment_app_tool")
    for dotted in served:
        fields = packaged.change_fields(dotted)
        assert fields is not None and fields.proposable, dotted
        assert fields.direction == settings_registry.Direction(
            settings_registry.DirectionKind.STRICT_FIRST
        ), dotted


def test_an_unlisted_tool_resolves_to_the_policy_map_item(packaged: SettingsRegistry) -> None:
    fields = packaged.change_fields(("approval", "tools", "not_a_listed_tool"))
    assert fields == packaged.keys["approval.tools"].item_change
    assert fields is not None and not fields.acts_outside and not fields.strict


def test_the_actions_reaching_outside_are_marked(packaged: SettingsRegistry) -> None:
    assert {d for d, row in packaged.keys.items() if row.acts_outside} == ACTS_OUTSIDE_KEYS


def test_the_strict_keys_are_spec_sevens(packaged: SettingsRegistry) -> None:
    assert {d for d, row in packaged.keys.items() if row.strict} == STRICT_KEYS


def test_accept_all_leaves_only_loosening_and_acts_outside_lines(
    packaged: SettingsRegistry,
) -> None:
    assert packaged.change_rules == settings_registry.ChangeRules(
        accept_all_skips=frozenset({"loosens", "acts_outside"}),
    )
