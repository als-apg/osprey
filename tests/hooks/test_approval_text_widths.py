"""The characters an approval text shows are those the dialog was seen to draw.

The hook counts the rows a person sees and marks each, so a character the dialog
draws wider than the hook counts hides rows without a word. No table says what a
terminal draws. ``dialog_width_sweep.py`` drew every candidate in Claude Code's own
dialog and wrote down what came back; the hook shows those characters and spells
out every other one.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import pytest

from osprey.cli.templates.scaffolding import _DEFAULT_CLAUDE_CLI_VERSION
from tests.hooks.conftest import import_hook
from tests.hooks.dialog_width_sweep import (
    ARROWS,
    RESULT,
    UNICODE,
    candidates,
    ranges,
    read_ranges,
)

MEASURED = json.loads(RESULT.read_text(encoding="utf-8"))
#: Kept for the hook's own mark on a row that goes on with the line above.
RESERVED = "\u21b3"


@pytest.fixture
def hook_log():
    return import_hook("osprey_hook_log")


def _shown(hook_log) -> list[str]:
    """Every character of Unicode the hook leaves as it is."""
    return [c for c in map(chr, range(sys.maxunicode + 1)) if hook_log._visible(f"{c}.") == f"{c}."]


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


def test_the_pinned_claude_code_is_the_one_measured():
    """A new version may draw its dialog differently, and only a new sweep would tell."""
    assert MEASURED["claude_code"] == _DEFAULT_CLAUDE_CLI_VERSION, (
        f"the approval dialog was measured on Claude Code {MEASURED['claude_code']}, and "
        f"{_DEFAULT_CLAUDE_CLI_VERSION} is pinned. Run tests/hooks/dialog_width_sweep.py with "
        "--claude naming the pinned version, and copy a changed range or limit into "
        "osprey_hook_log.py."
    )


def test_the_sweep_names_what_it_measured():
    assert MEASURED["window_columns"] == 140
    swept = [*MEASURED["one_column"], *MEASURED["two_columns"], *MEASURED["not_shown"]]
    assert len(read_ranges(swept)) == len(set(read_ranges(swept)))
    assert MEASURED["unicode"] == UNICODE
    if unicodedata.unidata_version == UNICODE:
        assert set(read_ranges(swept)) == set(candidates())


@pytest.mark.parametrize("name", ["osprey_hook_log", "osprey_prompt_render", "osprey_approval"])
def test_no_text_depends_on_the_unicode_of_the_python_that_runs_the_hook(name):
    """Each Python knows another Unicode, and a deployment's may be any of them."""
    source = Path(import_hook(name).__file__).read_text(encoding="utf-8")
    assert "unicodedata" not in source
    assert "isprintable" not in source


def test_no_text_quotes_a_value_with_repr():
    """``repr`` spells what the running Python calls unprintable, so it differs by version.

    The two sentences on a malformed ``approval`` section refuse a call and quote
    the deployment's own config; no person approves them.
    """
    source = Path(import_hook("osprey_approval").__file__).read_text(encoding="utf-8")
    quoted = re.findall(r"^.*(?:![ra]\}|\brepr\(|\bascii\(|%r).*$", source, re.M)
    assert [line.strip() for line in quoted] == [
        '"approval.enabled is {value!r}, not true or false; "',
        '"approval is {value!r}, not a mapping; "',
    ]


def test_every_character_shown_is_known_to_the_oldest_python(hook_log):
    """U+31EF came with Unicode 15.1 and U+1FAF7 with 15.0; the oldest has 14.0."""
    assert not [hex(ord(c)) for c in _shown(hook_log) if unicodedata.category(c) == "Cn"]
    assert hook_log._visible("\u31ef\U0001faf7") == "\\x{31ef}\\x{1faf7}"


def test_no_other_arrow_can_pass_for_the_mark_of_a_row_that_goes_on(hook_log):
    shown = {c for c in _shown(hook_log) if "ARROW" in unicodedata.name(c, "")}
    assert shown == set(ARROWS) - {RESERVED}
    for c in "\u2ba1\u2937\u21aa\u2b91\u23ce":
        assert hook_log._visible(c) == f"\\x{{{ord(c):x}}}"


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
    "blanks": "\u2003\u3000",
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
