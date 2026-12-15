"""The settings-changes words: one ``change_copy`` block and the ``admin_shows`` flag.

Every word of the settings-changes flow that is not a page section's own lives
in the manifest's top-level ``change_copy`` block, and which requests row the
admin's first screen shows is the ``admin_shows`` flag. Both are read from the
packaged manifest as written: every leaf is a non-empty sentence or word in
OSPREY's page vocabulary, the block names each part of the flow the page,
the tray and the pull request print, and the request rows are page sections
of their own.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import pytest
import yaml
from tests.settings_registry.test_vocabulary import _forbidden_names, _offences

from osprey import settings_registry
from osprey.settings_registry import CHANGE_MARKS, SettingsRegistry, packaged_manifest_path

#: The parts of the flow ``change_copy`` holds words for.
CHANGE_COPY_PARTS = frozenset(
    {
        "provisional",
        "faults",
        "who_can_change",
        "no_tray",
        "no_admin",
        "no_forge",
        "tray",
        "review",
        "incoming",
        "drafted",
        "marks",
        "states",
        "withdraw",
        "clear_finished",
        "requests_empty",
        "pull_request",
    }
)

#: The refusals the page has a sentence for, by fault id.
FAULT_IDS = frozenset(
    {
        "not_proposable",
        "not_in_domain",
        "value_unchanged",
        "limits_off",
        "bulk_limits",
        "settings_editing_unasked",
        "retired_spelling",
        "set_by_access_level",
        "not_per_login",
        "per_login_choice",
        "no_person_file",
        "follows_write_switch",
        "approval_off",
        "not_an_action",
        "skill_turned_off_per_login",
        "skill_not_shipped",
        "skill_no_setup_door",
        "skill_grants_tools",
        "watchdog_on",
        "text_empty",
        "text_too_long",
        "text_not_authored",
        "text_frontmatter",
        "text_generated",
        "text_person_owned",
    }
)

#: A request line's states as its sender reads them.
REQUEST_STATES = frozenset(
    {"sent", "withdrawn", "accepted", "declined", "preparing", "in_pull_request", "live"}
)


@pytest.fixture(scope="module")
def manifest() -> Mapping[str, Any]:
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(packaged_manifest_path().read_text(encoding="utf-8"), Loader=loader)


@pytest.fixture(scope="module")
def packaged() -> Iterator[SettingsRegistry]:
    settings_registry.registry.cache_clear()
    try:
        yield settings_registry.registry()
    finally:
        settings_registry.registry.cache_clear()


def _leaves(where: str, value: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(value, Mapping):
        for name, child in value.items():
            yield from _leaves(f"{where}.{name}", child)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _leaves(f"{where}[{index}]", child)
    else:
        yield where, value


def _words(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    return {name: part for name, part in manifest["change_copy"].items() if name != "provisional"}


def test_change_copy_is_provisional_and_holds_every_part(manifest) -> None:
    block = manifest["change_copy"]
    assert block["provisional"] is True
    assert set(block) == CHANGE_COPY_PARTS


def test_every_change_copy_leaf_is_a_non_empty_string(manifest) -> None:
    bad = [
        (where, value)
        for where, value in _leaves("change_copy", _words(manifest))
        if not isinstance(value, str) or not value.strip()
    ]
    assert not bad, bad


def test_change_copy_speaks_osprey_words_only(manifest, packaged) -> None:
    names = _forbidden_names(packaged)
    offending = [
        (where, text, offences)
        for where, text in _leaves("change_copy", _words(manifest))
        if (offences := _offences(text, names))
    ]
    assert not offending, offending


def test_every_fault_has_a_page_sentence(manifest) -> None:
    faults = manifest["change_copy"]["faults"]
    assert set(faults) == FAULT_IDS
    assert all(sentence.endswith(".") for sentence in faults.values())


def test_every_mark_and_request_state_has_a_word(manifest) -> None:
    block = manifest["change_copy"]
    assert set(block["marks"]) == set(CHANGE_MARKS)
    assert set(block["states"]) == REQUEST_STATES


def test_the_pull_request_words_name_its_title_and_file_sections(manifest) -> None:
    words = manifest["change_copy"]["pull_request"]
    assert set(words["title"]) == {"prefix", "one", "many"}
    assert set(words["sections"]) == {"added", "replaced"}


def test_change_copy_is_not_a_page_section(packaged) -> None:
    assert "change_copy" not in {section.id for section in packaged.sections}


def test_admin_shows_defaults_to_incoming(manifest) -> None:
    assert manifest["admin_shows"] == "incoming"
    assert manifest["admin_shows"] in {"incoming", "both"}


@pytest.mark.parametrize(
    ("section_id", "words"),
    [
        ("requests", {"sent", "accepted", "declined", "in_pull_request"}),
        ("incoming", {"loosens", "accepted"}),
    ],
)
def test_the_request_rows_are_provisional_sections_with_row_words(
    packaged, section_id, words
) -> None:
    section = next(s for s in packaged.sections if s.id == section_id)
    assert section.provisional is True
    assert set(section.copy["first_screen"]) == words
    assert section.copy["empty"]


def test_accept_all_says_which_lines_it_skipped(manifest) -> None:
    """The lines "Accept all" leaves are headed by a sentence saying they were skipped."""
    sentence = manifest["change_copy"]["incoming"]["accept_all_left"]
    assert "skipped" in sentence
    assert sentence.endswith(".")
