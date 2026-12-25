"""The layout of every approval text: what a person sees in its first rows.

The terminal's approval dialog shows ten rows of the text and drops the rest,
with no way to expand it. ``osprey_hook_log.approval_text`` is the one place
that lays the text out, so what a person decides on starts in row 3 and a text
the dialog cuts says so.
"""

from __future__ import annotations

import pytest

from tests.hooks.conftest import import_hook

HEADLINE = "⚠️  OSPREY APPROVAL REQUIRED"
TARGET = "Target: Live — writes move hardware (pva://gw.example.org:5075)"
NAMES = ["Tool: set_value"]
FACTS = ["Write switch: asked"]
FOOTER = "Review the operation above and approve to proceed."
#: The rows around the detail: the two header rows and the closing one.
FRAME_ROWS = 3


@pytest.fixture
def hook_log():
    return import_hook("osprey_hook_log")


def _rows(hook_log, detail: str) -> list[str]:
    return hook_log.approval_text((NAMES, FACTS), detail, FOOTER, target_line=TARGET).split("\n")


def _long_row(count: int) -> str:
    return (
        f"LONG: {count} lines. A terminal shows the first 10. If you cannot see them all, "
        "decline and ask again in the web chat."
    )


def test_two_header_rows_then_the_detail(hook_log):
    assert _rows(hook_log, "M1: 1.0 -> 2.0\nM2: 1.5 -> 2.5") == [
        f"{HEADLINE} | {TARGET}",
        "Tool: set_value | Write switch: asked",
        "M1: 1.0 -> 2.0",
        "M2: 1.5 -> 2.5",
        FOOTER,
    ]


def test_a_call_with_nothing_to_describe_has_no_empty_row(hook_log):
    assert _rows(hook_log, "") == [f"{HEADLINE} | {TARGET}", " | ".join(NAMES + FACTS), FOOTER]


def test_a_text_that_names_no_machine_is_headed_by_the_headline_alone(hook_log):
    text = hook_log.approval_text((["Saves a note."], []), "  + a", "Approve to save it.")
    assert text == f"{HEADLINE}\nSaves a note.\n  + a\nApprove to save it."


@pytest.mark.parametrize("rows", range(1, 12 - FRAME_ROWS))
def test_a_text_the_terminal_shows_whole_never_says_long(hook_log, rows):
    """Up to eleven rows: the dialog prints an eleventh row rather than count it."""
    text = _rows(hook_log, "\n".join(f"M{n}" for n in range(rows)))
    assert len(text) == rows + FRAME_ROWS <= 11
    assert not any(row.startswith("LONG:") for row in text)


def test_the_twelfth_row_makes_the_text_say_long_in_row_three(hook_log):
    """The count is the whole text, its own row included."""
    text = _rows(hook_log, "\n".join(f"M{n}" for n in range(12 - FRAME_ROWS)))
    assert text[2] == _long_row(13)
    assert len(text) == 13
    assert text[3] == "M0"
    assert text[-1] == FOOTER


def test_a_blank_row_counts(hook_log):
    assert _rows(hook_log, "a" + "\n" * 8 + "b")[2] == _long_row(13)


def _with_last_line(hook_log, line: str) -> bool:
    """Whether a text of nine one-row lines and *line* says it is long."""
    detail = "\n".join([*(f"M{n}" for n in range(9 - FRAME_ROWS)), line])
    return _rows(hook_log, detail)[2].startswith("LONG:")


@pytest.mark.parametrize(
    ("line", "says_long"),
    [
        ("x" * 132, False),
        ("x" * 133, False),
        ("x" * 264, False),
        ("x" * 265, True),
        ("  " + "x" * 264, False),
        ("値" * 132, False),
        ("値" * 133, True),
    ],
    ids=["one-row", "two-rows", "two-full", "three-rows", "indent", "wide-two", "wide-three"],
)
def test_a_wrapped_line_counts_once_per_row_of_a_140_column_window(hook_log, line, says_long):
    """The dialog has 132 columns for the text there and strips a line's indent."""
    assert _with_last_line(hook_log, line) is says_long


def test_a_line_wraps_between_words(hook_log):
    """Three words of 90 columns take a row each, not 271 columns' worth of rows."""
    assert _with_last_line(hook_log, " ".join(["w" * 90] * 3)) is True


def test_one_long_channel_list_says_long_by_its_rows(hook_log):
    """A single line that fills many rows is as cut as many lines are."""
    text = _rows(hook_log, "Channels: " + ", ".join(f"RING:Q{n:03d}:SP=1.25" for n in range(80)))
    assert text[2].startswith("LONG: ")
    assert int(text[2].split()[1]) > 12


def _counted(hook_log, line: str) -> int:
    """The rows *line* is counted as, in a text long enough to say its length."""
    fill = 12
    text = _rows(hook_log, "\n".join([line, *["M"] * fill]))
    return int(text[2].split()[1]) - 1 - fill - FRAME_ROWS


#: Lines of a detail, and the rows a tool-server dialog 140 columns wide drew each
#: on, as ``approval_text`` hands it over (measured in Claude Code 2.1.355).
_DRAWN = {
    "gap": ("x" + " " * 300 + "y", 2),
    "lead": (" " * 300 + "y", 1),
    "blank": (" " * 300, 1),
    "double-spaces": ("ab  " * 100, 4),
    "space-at-the-edge": ("w" * 130 + "   " + "z" * 130, 2),
    "tabs": ("a\t" * 130, 5),
    "no-break-spaces": ("x" + "\u00a0" * 300 + "y", 2),
    "ideographic-spaces": ("x" + "\u3000" * 150 + "y", 2),
    "zero-width-spaces": ("x" + "\u200b" * 300 + "y", 14),
    "bidi": ("x" + "\u202e" * 60 + "y", 3),
    "carriage-returns": ("x" + "\r" * 300 + "y", 10),
    "next-lines": ("x" + "\x85" * 300 + "y", 10),
    "ansi": ("\x1b[31m" * 60 + "y", 4),
    "emoji": ("\u2600\ufe0f" * 100, 2),
    "flags": ("\U0001f1e9\U0001f1ea" * 80, 2),
    "hyphens": ("ab-" * 100, 3),
}


@pytest.mark.parametrize(("line", "drawn"), _DRAWN.values(), ids=_DRAWN)
def test_a_line_never_counts_for_fewer_rows_than_the_terminal_draws(hook_log, line, drawn):
    assert _counted(hook_log, line) >= drawn


def test_an_invisible_character_is_spelled_out_and_a_blank_is_a_space(hook_log):
    text = _rows(hook_log, "a\u202eb\x1b[2Jc\u2028d\u00a0e\tf\n値é⚠️")
    assert text[2:4] == ["a\\x202eb\\x1b[2Jc\\x2028d e    f", "値é⚠️"]


_HOSTILE = {
    "long": "n" * 5000,
    "wide": "値" * 5000,
    "words": "name " * 1000,
    "padded": "a" + " " * 5000 + "b",
    "lines": "a\n" * 50 + "b",
    "invisible": "a" + "\u200b\u202e" * 500 + "b",
}


@pytest.mark.parametrize("name", _HOSTILE.values(), ids=_HOSTILE)
def test_no_name_makes_a_header_row_more_than_one_row(hook_log, name):
    """A name gives way; the machine's words and the facts of the call do not."""
    detail = "\n".join(f"M{n}" for n in range(12))
    text = hook_log.approval_text(
        ([f"Application: {name}", f"Tool: {name}"], FACTS),
        detail,
        FOOTER,
        target_line=f"Target: Live — writes move hardware ({name})",
    ).split("\n")

    assert text[0].startswith(f"{HEADLINE} | Target: Live — writes move hardware (")
    assert text[1].startswith("Application: ")
    assert " | Tool: " in text[1]
    assert text[1].endswith(" | Write switch: asked")
    assert text[2] == _long_row(16)
    assert text[3:] == [*detail.split("\n"), FOOTER]


def test_names_that_fit_are_shown_whole(hook_log):
    names = ["Application: " + "a" * 40, "Tool: " + "t" * 40]
    row = hook_log.approval_text((names, FACTS), "", FOOTER).split("\n")[1]
    assert row == " | ".join(names + FACTS)
