"""The characters an approval text shows are those the dialog was seen to draw.

The hook counts the rows a person sees and marks each, so a character the dialog
draws wider than the hook counts hides rows without a word. No table says what a
terminal draws. ``dialog_width_sweep.py`` drew every candidate in Claude Code's own
dialog and wrote down what came back; the hook shows those characters and spells
out every other one.
"""

from __future__ import annotations

import json
import sys
import unicodedata

import pytest

from tests.hooks.conftest import import_hook
from tests.hooks.dialog_width_sweep import RESULT, candidates, ranges, read_ranges

MEASURED = json.loads(RESULT.read_text(encoding="utf-8"))
#: Kept for the hook's own mark on a row that goes on with the line above.
RESERVED = "\u21b3"


@pytest.fixture
def hook_log():
    return import_hook("osprey_hook_log")


def _shown(hook_log) -> list[str]:
    """Every character of Unicode the hook leaves as it is."""
    return [c for c in map(chr, range(sys.maxunicode + 1)) if hook_log._visible(c) == c]


def test_the_hook_names_the_ranges_the_sweep_measured(hook_log):
    """After a new sweep, these two literals are its ``one_column`` and ``two_columns``."""
    assert hook_log._ONE_COLUMN.split() == MEASURED["one_column"]
    assert hook_log._TWO_COLUMNS.split() == MEASURED["two_columns"]


def test_the_hook_shows_exactly_what_the_sweep_saw(hook_log):
    """No character is shown without a measurement behind it."""
    measured = {*read_ranges(MEASURED["one_column"] + MEASURED["two_columns"])}
    assert ranges(_shown(hook_log)) == ranges([*(measured - {RESERVED}), " "])


@pytest.mark.parametrize(("columns", "name"), [(1, "one_column"), (2, "two_columns")])
def test_a_character_is_counted_for_the_columns_it_was_measured_at(hook_log, columns, name):
    assert {hook_log._columns(c) for c in read_ranges(MEASURED[name])} == {columns}


def test_the_sweep_names_what_it_measured():
    assert MEASURED["claude_code"].count(".") == 2
    assert MEASURED["window_columns"] == 140
    swept = [*MEASURED["one_column"], *MEASURED["two_columns"], *MEASURED["not_shown"]]
    assert len(read_ranges(swept)) == len(set(read_ranges(swept)))
    if unicodedata.unidata_version == MEASURED["unicode"]:
        assert set(read_ranges(swept)) == set(candidates())


def test_nothing_shown_joins_stacks_or_runs_right_to_left(hook_log):
    """A character's place and width never depend on the one beside it."""
    for c in _shown(hook_log):
        assert unicodedata.category(c)[0] not in "CM", hex(ord(c))
        assert unicodedata.bidirectional(c) not in {"R", "AL"}, hex(ord(c))


_SPELLED_OUT = {
    "khitan-filler": "\U00016fe4",
    "hangul-fillers": "\u3164\uffa0\u115f\u1160",
    "marks": "\u0301\u034f\u20e3\ufe0f",
    "joiner": "\u200d",
    "braille-blank": "\u2800",
    "three-columns": "\u2e3b\ufdfd",
    "thai-devanagari": "\u0e1c\u0915",
    "hebrew-arabic": "\u05d0\u0628",
    "tangut-extension-b": "\U00017000\U00020000",
}


@pytest.mark.parametrize("characters", _SPELLED_OUT.values(), ids=_SPELLED_OUT)
def test_a_character_not_swept_is_spelled_out(hook_log, characters):
    for c in characters:
        assert hook_log._visible(f"a{c}b") == f"a\\x{{{ord(c):x}}}b"
