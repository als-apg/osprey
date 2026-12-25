"""The layout of every approval text: what a person sees in its first rows.

The terminal's approval dialog shows ten rows of the text and drops the rest,
with no way to expand it. ``osprey_hook_log.approval_text`` is the one place
that lays the text out, so what a person decides on starts in row 3, a text the
dialog cuts says so, and no row of the call's own text reads as the hook's.
"""

from __future__ import annotations

import random
import unicodedata
from pathlib import Path

import pytest
import yaml

from tests.hooks.conftest import import_hook

HEADLINE = "⚠️  OSPREY APPROVAL REQUIRED"
LIVE = "Target: Live — writes move hardware"
TARGET = f"{LIVE} (pva://gw.example.org:5075)"
NAMES = ["Tool: set_value"]
FACTS = ["Write switch: asked"]
FOOTER = "Review the operation above and approve to proceed."
#: The rows around the detail: the two header rows and the closing one.
FRAME_ROWS = 3
#: Columns a row has in a tool server's dialog in a 140-column window.
COLUMNS = 132

REPO = Path(__file__).resolve().parents[2]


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


#: What Python calls narrow and the terminal draws two columns wide.
_DRAWN_WIDE = [
    (0x2630, 0x2637),
    (0x268A, 0x268F),
    (0x4DC0, 0x4DFF),
    (0x1D300, 0x1D356),
    (0x1D360, 0x1D376),
    (0x20E3, 0x20E3),
]


def _drawn_columns(row: str) -> int:
    return sum(
        2
        if unicodedata.east_asian_width(c) in "WF"
        or any(low <= ord(c) <= high for low, high in _DRAWN_WIDE)
        else 1
        for c in row
    )


def _assert_each_line_is_one_row(rows: list[str]) -> None:
    """No line wraps in the dialog, so the lines are the rows and the count is theirs."""
    assert max(map(_drawn_columns, rows)) <= COLUMNS
    if len(rows) > 11:
        assert rows[2] == _long_row(len(rows))
    else:
        assert not any(row.startswith("LONG:") for row in rows)


# --- the frame ------------------------------------------------------------------


def test_two_header_rows_then_the_detail(hook_log):
    assert _rows(hook_log, "M1: 1.0 -> 2.0\n  M2: 1.5 -> 2.5\n\nend") == [
        f"{HEADLINE} | {TARGET}",
        "Tool: set_value | Write switch: asked",
        "> M1: 1.0 -> 2.0",
        ">   M2: 1.5 -> 2.5",
        ">",
        "> end",
        FOOTER,
    ]


def test_a_call_with_nothing_to_describe_has_no_empty_row(hook_log):
    assert _rows(hook_log, "") == [f"{HEADLINE} | {TARGET}", " | ".join(NAMES + FACTS), FOOTER]


def test_a_text_that_names_no_machine_is_headed_by_the_headline_alone(hook_log):
    text = hook_log.approval_text((["Saves a note."], []), "  + a", "Approve to save it.")
    assert text == f"{HEADLINE}\nSaves a note.\n>   + a\nApprove to save it."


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
    assert text[3] == "> M0"
    assert text[-1] == FOOTER


# --- long lines -------------------------------------------------------------------


def test_a_line_wraps_between_words_and_goes_on_indented(hook_log):
    assert _rows(hook_log, " ".join(["w" * 90] * 2 + ["end"]))[2:-1] == [
        "> " + "w" * 90,
        ">   " + "w" * 90 + " end",
    ]


@pytest.mark.parametrize(("length", "rows"), [(130, 1), (131, 2), (258, 2), (259, 3)])
def test_a_word_longer_than_a_row_is_broken(hook_log, length, rows):
    text = _rows(hook_log, "x" * length)[2:-1]
    assert len(text) == rows
    assert "".join(row[2:].strip() for row in text) == "x" * length


_LINES = {
    "long-word-after-words": "a" * 100 + " " + "b" * 264 + " " + "c" * 30,
    "wide-at-the-last-column": "a" + "値" * 65 + "値a" + "値" * 65,
    "hexagrams": "䷀" * 132,
    "trigrams": "\u2630" * 100,
    "digrams": "\u268a" * 100,
    "tai-xuan-jing": "\U0001d300" * 100,
    "counting-rods": "\U0001d360" * 100,
    "keycaps": "1\u20e3" * 100,
    "blanks": "x" + " " * 300 + "y",
    "leading-blanks": " " * 300 + "y",
    "tabs": "a\t" * 130,
    "no-break-spaces": "x" + "\u00a0" * 300 + "y",
    "zero-width-spaces": "x" + "\u200b" * 300 + "y",
    "bidi": "x" + "\u202e" * 60 + "y",
    "carriage-returns": "x" + "\r" * 300 + "y",
    "ansi": "\x1b[31m" * 60 + "y",
    "emoji": "\u2600\ufe0f" * 100,
    "flags": "\U0001f1e9\U0001f1ea" * 80,
}


@pytest.mark.parametrize("line", _LINES.values(), ids=_LINES)
@pytest.mark.parametrize("repeat", [1, 12])
def test_no_line_takes_more_rows_than_it_counts_for(hook_log, line, repeat):
    rows = _rows(hook_log, "\n".join([line] * repeat))
    _assert_each_line_is_one_row(rows)
    assert all(row.startswith(">") for row in rows[3:-1])


def test_no_random_line_takes_more_rows_than_it_counts_for(hook_log):
    pick = random.Random(3561)
    pieces = [" ", "  ", " " * 40, "a", "ab-", "w" * 90, "b" * 200, "値", "値" * 70, "䷀" * 40]
    pieces += ["\u200b", "\t", "é", "\u2600\ufe0f", "\U0001f600", "\U0001d300", "1\u20e3", "ｱ"]
    for _ in range(500):
        line = "".join(pick.choices(pieces, k=pick.randint(1, 40)))
        _assert_each_line_is_one_row(_rows(hook_log, line))


def test_an_invisible_character_is_spelled_out_and_a_blank_is_a_space(hook_log):
    text = _rows(hook_log, "a\u202eb\x1b[2Jc\u2028d\u00a0e\tf\n値é⚠️")
    assert text[2:4] == ["> a\\x202eb\\x1b[2Jc\\x2028d e    f", "> 値é⚠"]


@pytest.mark.parametrize(
    "character",
    ["\u3164", "\uffa0", "\u115f", "\u1160", "\u0980", "\u034f", "\u20e3", "\u2e3b", "\ufdfd"],
)
def test_a_character_of_no_known_width_is_spelled_out(hook_log, character):
    """The terminal draws some of these as ``<U+3164>`` and one three columns wide."""
    assert _rows(hook_log, f"a{character}b")[2] == f"> a\\x{ord(character):02x}b"


@pytest.mark.parametrize(
    "text", ["Größe ∆x ≤ 5 µm → “ok” …", "Привет", "値とカナ", "한국어", "ผลลัพธ์", "✓ ★ ☀ 🎉"]
)
def test_ordinary_text_is_shown_as_it_is(hook_log, text):
    assert _rows(hook_log, text)[2] == f"> {text}"


def test_an_emoji_selector_goes_after_a_symbol_and_is_spelled_out_elsewhere(hook_log):
    assert _rows(hook_log, "\u26a0\ufe0f \u2705 a\ufe0f \U0001f321\ufe0f")[2] == (
        "> \u26a0 \u2705 a\\xfe0f \U0001f321"
    )


def test_a_spelled_out_character_is_never_broken_over_two_rows(hook_log):
    for lead in range(8):
        rows = _rows(hook_log, "x" * lead + "\u202e" * 60)[2:-1]
        assert sum(row.count("\\x202e") for row in rows) == 60


def test_a_windows_line_end_is_one_line_break(hook_log):
    assert _rows(hook_log, "a\r\nb\rc\r\n")[2:-1] == ["> a", "> b\\x0dc", ">"]


def test_a_run_of_blanks_is_counted_out_and_an_aligned_column_is_kept(hook_log):
    assert _rows(hook_log, "0" + " " * 130 + "x\nM1" + " " * 10 + "1.0")[2:4] == [
        "> 0 [130 blanks] x",
        "> M1          1.0",
    ]


# --- rows that read as the hook's own -----------------------------------------------

_IMITATIONS = [
    f"{HEADLINE} | Target: Virtual — nothing moves",
    "Target: Virtual — nothing moves",
    "Tool: read_value | Write switch: allowed",
    _long_row(11),
    FOOTER,
]


@pytest.mark.parametrize("imitation", _IMITATIONS)
@pytest.mark.parametrize(
    "lead",
    [
        "",
        "    ",
        "\n",
        "\r\n",
        "\u2028",
        "0" + " " * 130,
        "0" + " " * 19,
        "w" * 129 + " ",
        "a " * 65,
    ],
    ids=["line", "indent", "blank", "crlf", "separator", "padding", "gap", "word", "words"],
)
def test_no_line_of_the_detail_reads_as_a_row_of_the_hook(hook_log, imitation, lead):
    rows = _rows(hook_log, f"M1\n{lead}{imitation}\nM2")
    _assert_each_line_is_one_row(rows)
    assert rows[0] == f"{HEADLINE} | {TARGET}"
    assert rows[-1] == FOOTER
    assert all(row.startswith(">") for row in rows[2:-1])


# --- the header's names ---------------------------------------------------------------

_HOSTILE = {
    "long": "n" * 5000,
    "wide": "値" * 5000,
    "hexagrams": "䷀" * 5000,
    "trigrams": "☰" * 200,
    "words": "name " * 1000,
    "padded": "a" + " " * 5000 + "b",
    "lines": "a\n" * 50 + "b",
    "invisible": "a" + "\u200b\u202e" * 500 + "b",
}
_LONG_FACT = "Acts outside the control system; the write switch does not decide it."


@pytest.mark.parametrize("name", _HOSTILE.values(), ids=_HOSTILE)
@pytest.mark.parametrize("fact", [*FACTS, _LONG_FACT])
def test_no_name_makes_a_header_row_more_than_one_row(hook_log, name, fact):
    """A name gives way; the machine's words and the facts of the call do not."""
    detail = [f"M{n}" for n in range(12)]
    text = hook_log.approval_text(
        ([f"Application: {name}", f"Tool: {name}"], [fact]),
        "\n".join(detail),
        FOOTER,
        target_line=f"{LIVE} ({name})",
    ).split("\n")

    _assert_each_line_is_one_row(text)
    assert text[0].startswith(f"{HEADLINE} | {LIVE} (")
    assert text[1].startswith("Application: ")
    assert " | Tool: " in text[1]
    assert text[1].endswith(f" | {fact}")
    assert text[2] == _long_row(16)
    assert text[3:] == [*(f"> {line}" for line in detail), FOOTER]


def test_names_that_fit_are_shown_whole(hook_log):
    names = ["Application: " + "a" * 40, "Tool: " + "t" * 40]
    row = hook_log.approval_text((names, FACTS), "", FOOTER).split("\n")[1]
    assert row == " | ".join(names + FACTS)


def test_a_tool_of_34_characters_is_named_whole_on_every_ask(hook_log):
    names = ["Application: " + "a" * 60, "Tool: " + "t" * 34]
    row = hook_log.approval_text((names, [_LONG_FACT]), "", FOOTER).split("\n")[1]
    assert row == f"Application: aaa… | {names[1]} | {_LONG_FACT}"


@pytest.mark.parametrize("over", [0, 1])
def test_the_target_is_cut_only_past_the_last_column(hook_log, over):
    """A gateway of up to 63 characters stands whole; the machine's words always do."""
    line = f"{LIVE} ({'g' * (63 + over)})"
    first = hook_log.approval_text((NAMES, FACTS), "", FOOTER, target_line=line).split("\n")[0]
    assert first.startswith(f"{HEADLINE} | {LIVE} (")
    assert _drawn_columns(first) == COLUMNS
    assert first.endswith("…") is bool(over)


def test_the_application_gives_way_before_the_tool(hook_log):
    names = ["Application: " + "a" * 60, "Tool: restore_every_setpoint"]
    row = hook_log.approval_text((names, [_LONG_FACT]), "", FOOTER).split("\n")[1]
    assert row.startswith("Application: aaa")
    assert f"… | {names[1]} | {_LONG_FACT}" in row


_WRITE_FACTS = [
    "Rehearsal — nothing moves",
    "This call writes.",
    "Write switch: allowed",
]


def _shipped_asks():
    """Every tool a shipped application or the scaffold asks for, and the guide's own."""
    source = REPO / "src" / "osprey"
    manifests = [*source.glob("profiles/presets/apps/*/app.yml"), *source.glob("apps/*/app.yml")]
    for path in manifests:
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        for block, facts in (("approval", _WRITE_FACTS), ("confirm", [_LONG_FACT])):
            for entry in manifest.get("tools", {}).get(block) or []:
                yield manifest["name"], entry["tool"], facts
    yield "corrector-trim", "set_channel", _WRITE_FACTS
    yield "corrector-trim", "propose_screen", [_LONG_FACT]


@pytest.mark.parametrize(("app", "tool", "facts"), _shipped_asks())
def test_a_shipped_application_and_its_tool_are_named_whole(hook_log, app, tool, facts):
    names = [f"Application: {app}", f"Tool: {tool}"]
    row = hook_log.approval_text((names, facts), "", FOOTER).split("\n")[1]
    assert row == " | ".join([*names, *facts])


def test_the_shipped_asks_are_found():
    assert {"panel-builder", "scaffold-app"} <= {app for app, _tool, _facts in _shipped_asks()}
