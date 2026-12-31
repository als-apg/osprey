"""The layout of every approval text: what a person sees in its first rows.

The terminal's approval dialog shows ten rows of the text and drops the rest,
with no way to expand it. ``osprey_hook_log.approval_text`` is the one place
that lays the text out, so what a person decides on starts in row 3, a text the
dialog cuts says so, and no row of the call's own text reads as the hook's.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest
import yaml

from tests.hooks.conftest import import_hook
from tests.hooks.dialog_width_sweep import RESULT, read_ranges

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
        f"LONG: {count} lines. A terminal may show the first 10 or fewer. If you cannot see "
        "them all, decline and ask again in the web chat."
    )


MEASURED = json.loads(RESULT.read_text(encoding="utf-8"))
_COLUMNS_OF = dict.fromkeys(" \ufe0f", 1) | {
    c: columns
    for columns, name in ((1, "one_column"), (2, "two_columns"))
    for c in read_ranges(MEASURED[name])
}


def _drawn_columns(row: str) -> int:
    """The columns the dialog draws *row* in; every character of it must have been swept."""
    return sum(_COLUMNS_OF[c] for c in row)


def _units(rows: list[str]) -> int:
    """What the dialog counts of a text: its UTF-16 units, line breaks included."""
    return len("\n".join(rows).encode("utf-16-le")) // 2


def _assert_each_line_is_one_row(rows: list[str]) -> None:
    """No line wraps in the dialog, so the lines are the rows, and it takes all or says so."""
    assert max(map(_drawn_columns, rows)) <= COLUMNS
    if len(rows) > 11 or _units(rows) > MEASURED["text_units"]:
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


_CARD = "\U0001f0a1"  # one column, two UTF-16 units


def test_a_text_the_terminal_cuts_by_its_length_says_long(hook_log):
    """Eleven rows, and the terminal still drops the last write: too many UTF-16 units."""
    channel = f"{_CARD * 118}{f' {_CARD * 127}' * 6} {_CARD * 100}"
    rows = _rows(hook_log, f"Channels: {channel}=0, RING:QF:SP=99")
    assert len(rows) == 12
    assert _units(rows) > MEASURED["text_units"]
    assert rows[2] == _long_row(12)
    assert "RING:QF:SP=99" in rows[-2]


@pytest.mark.parametrize(("over", "is_long"), [(0, False), (1, True)])
def test_the_length_that_makes_a_text_long(hook_log, over, is_long):
    """The hook keeps a margin under the units the dialog was measured to take."""
    limit = hook_log._DIALOG_UNITS
    assert limit == MEASURED["text_units"] - 100
    detail = "\n".join([_CARD * 128] * 6)
    room = limit + over - _units(_rows(hook_log, detail)) - 3
    rows = _rows(hook_log, f"{detail}\n{_CARD * (room // 2)}{'a' * (room % 2)}")
    assert any(row.startswith("LONG:") for row in rows) is is_long
    if not is_long:
        assert _units(rows) == limit


def test_the_long_row_stays_one_row_for_any_length(hook_log):
    rows = _rows(hook_log, "\n" * 200_000)
    assert rows[2] == _long_row(len(rows))
    assert len(rows[2]) <= COLUMNS


# --- long lines -------------------------------------------------------------------


def test_a_line_wraps_between_words_and_says_that_it_goes_on(hook_log):
    assert _rows(hook_log, " ".join(["w" * 90] * 2 + ["end"]))[2:-1] == [
        "> " + "w" * 90,
        "> ↳  " + "w" * 90 + " end",
    ]


@pytest.mark.parametrize(("length", "rows"), [(130, 1), (131, 2), (258, 2), (259, 3)])
def test_a_word_longer_than_a_row_is_broken(hook_log, length, rows):
    text = _rows(hook_log, "x" * length)[2:-1]
    assert len(text) == rows
    assert "".join(row[2:].removeprefix("↳ ") for row in text) == "x" * length
    assert all(row.startswith("> ↳ ") for row in text[1:])


@pytest.mark.parametrize("indent", ["", "  ", "    "])
def test_a_row_that_goes_on_never_reads_as_an_entry(hook_log, indent):
    """The tail of a value that spells an entry is told from the entry it imitates."""
    entry = f'{indent}- name: RING:QF:SP, after: 5, note: "{"x" * 90}'
    rows = _rows(hook_log, f'{entry} - name: RING:QD:SP, after: 0.1, note: ok {"y" * 85}"')[2:-1]
    assert len(rows) > 1
    assert rows[0].startswith(f"> {indent}- name: RING:QF:SP")
    assert all(row.startswith("> ↳ ") for row in rows[1:])


def test_a_listed_value_that_goes_on_never_reads_as_a_listed_entry(hook_log):
    """One entry of a list, drawn over three rows, stays one entry to the eye."""
    note = f"{'x' * 90} - name: RING:QD:SP, after: 0.1, note: ok {'y' * 85}"
    prompt = import_hook("osprey_prompt_render").render_prompt(
        "Set {{ input.values }}",
        input={"values": [{"name": "RING:QF:SP", "after": 5, "note": note}]},
        state={},
    )
    assert _rows(hook_log, prompt)[2:-1] == [
        "> Set (input.values, listed below)",
        "> input.values (1):",
        ">   - name: RING:QF:SP, after: 5,",
        f'> ↳  note: "{"x" * 90} - name: RING:QD:SP,',
        f'> ↳  after: 0.1, note: ok {"y" * 85}"',
    ]


@pytest.mark.parametrize("lead", ["", "  ", "x"])
def test_the_mark_of_a_row_that_goes_on_is_never_text_of_the_call(hook_log, lead):
    row = _rows(hook_log, f"{lead}↳ RING:QD:SP=0.1")[2]
    assert row == f"> {lead}\\x{{21b3}} RING:QD:SP=0.1"


def test_a_number_broken_over_two_rows_says_that_it_goes_on(hook_log):
    name = "N" * 125
    rows = _rows(hook_log, f"Channels: A=1, {name}=12345.678")[2:-1]
    assert rows == ["> Channels: A=1,", f"> ↳  {name}=1", "> ↳ 2345.678"]


@pytest.mark.parametrize(
    ("pair", "rest"),
    [("note: beam is off", ", b: 1"), ("RING:QF:SP=beam is off", ""), ("M9: 1.0 -> 2.0", "")],
)
def test_a_value_stays_on_the_row_of_its_name_where_both_fit(hook_log, pair, rest):
    rows = _rows(hook_log, f"first: {'w' * 112}, {pair}{rest}")[2:-1]
    assert rows == [f"> first: {'w' * 112},", f"> ↳  {pair}{rest}"]


def test_a_value_too_long_for_one_row_starts_beside_its_name(hook_log):
    rows = _rows(hook_log, "note: " + "word " * 60)[2:-1]
    assert rows[0].startswith("> note: word word")
    assert len(rows) == 3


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
    "khitan-fillers": "a\U00016fe4" * 200,
    "tangut": "\U00017000" * 100,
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


def test_an_invisible_character_is_spelled_out(hook_log):
    text = _rows(hook_log, "a\u202eb\x1b[2Jc\u2028d\u00a0e\tf\n値é⚠️")
    assert text[2:4] == [
        "> a\\x{202e}b\\x1b[2Jc\\x{2028}d\\xa0e\\x09f",
        "> 値é⚠\\x{fe0f}",
    ]


@pytest.mark.parametrize(
    "text", ["Größe ∆x ≤ 5 µm → “ok” …", "Привет", "値とカナ", "한국어", "✓ ★ ☀ 🎉"]
)
def test_ordinary_text_is_shown_as_it_is(hook_log, text):
    assert _rows(hook_log, text)[2] == f"> {text}"


def test_a_spelled_out_character_is_never_broken_over_two_rows(hook_log):
    for lead in range(8):
        rows = _rows(hook_log, "x" * lead + "\u202e" * 60)[2:-1]
        assert sum(row.count("\\x{202e}") for row in rows) == 60


def test_a_windows_line_end_is_one_line_break(hook_log):
    assert _rows(hook_log, "a\r\nb\rc\r\n")[2:-1] == ["> a", "> b\\x0dc", ">"]


@pytest.mark.parametrize("blanks", [0, 1, 2, 15, 19])
def test_the_blanks_a_line_is_broken_at_start_the_next_row(hook_log, blanks):
    name = "A" * 110 + " " * blanks + "B" + "C" * 30
    rows = _rows(hook_log, name)[2:-1]
    if blanks:
        assert rows == ["> " + "A" * 110, "> ↳ " + " " * blanks + "B" + "C" * 30]
    else:
        assert rows == ["> " + "A" * 110 + "B" + "C" * 19, "> ↳ " + "C" * 11]


@pytest.mark.parametrize(
    ("line", "shown"),
    [
        ("RING:QF:SP ", "RING:QF:SP\\x20"),
        ("RING:QF:SP   ", "RING:QF:SP  \\x20"),
        ("   ", "  \\x20"),
        ("a" + " " * 40, "a [39 blanks] \\x20"),
        (" " * 24 + "deep", " " * 24 + "deep"),
        (" " * 300 + "far", " [300 blanks] far"),
    ],
)
def test_the_blanks_at_the_ends_of_a_line_are_seen(hook_log, line, shown):
    assert _rows(hook_log, line)[2] == f"> {shown}"


def test_the_rows_of_a_line_hold_all_of_it(hook_log):
    """Joined again, the rows are the line as it is shown, so two lines never share theirs."""
    pick = random.Random(3569)
    pieces = [" ", "  ", " " * 7, " " * 19, " " * 70, "A", "B:", "C=1", ",", "w" * 60, "値" * 30]
    for _ in range(3000):
        line = "".join(pick.choices(pieces, k=pick.randint(1, 14)))
        rows = _rows(hook_log, line)
        rows = [row for row in rows if row.startswith(">")]
        assert not any(row.endswith(" ") for row in rows)
        joined = rows[0].removeprefix("> ") + "".join(row.removeprefix("> ↳ ") for row in rows[1:])
        assert joined == hook_log._visible(line)


def test_a_run_of_blanks_is_counted_out_and_an_aligned_column_is_kept(hook_log):
    assert _rows(hook_log, "0" + " " * 130 + "x\nM1" + " " * 10 + "1.0")[2:4] == [
        "> 0 [130 blanks] x",
        "> M1          1.0",
    ]


# --- spellings that stay apart -----------------------------------------------------


def _read_back(shown: str) -> str:
    """The text *shown* stands for: each spelling is its character, a count its blanks."""
    shown = re.sub(r" \[(\d+) blanks\] ", lambda run: " " * int(run[1]), shown)
    return re.sub(
        r"\\x(?:\{([0-9a-f]+)\}|([0-9a-f]{2}))", lambda c: chr(int(c[1] or c[2], 16)), shown
    )


_ALIKE = [
    ("a\u202eb", "a\\x{202e}b"),
    ("a\u202eb", "a\\x202eb"),
    ("a\x0ab", "a\\x0ab"),
    ("a\ue0001", "a\U000e0001"),
    ("a\u0e011", "a\ue011"),
    ("a\\\u202e", "a\\\\x{202e}"),
    ("a\\x5cx0a", "a\\x0a"),
    ("0" + " " * 25 + "x", "0 [25 blanks] x"),
    ("0 [25 blanks] x", "0 \\x5b25 blanks] x"),
    ("a\u21b3", "a\\x{21b3}"),
    ("a\u00a0b", "a b"),
    ("a\u3000b", "a\u2003b"),
    ("a\tb", "a    b"),
    ("a\u2600\ufe0fb", "a\u2600b"),
    ("a ", "a"),
    ("a ", "a\\x20"),
]


@pytest.mark.parametrize("pair", _ALIKE)
def test_two_texts_never_read_alike(hook_log, pair):
    """What the hook spells out is told from a text that spells the same itself."""
    escape = import_hook("osprey_prompt_render").escape_control
    shown = [_rows(hook_log, escape(text))[2].removeprefix("> ") for text in pair]
    assert shown[0] != shown[1]
    assert [_read_back(text) for text in shown] == list(pair)


def test_no_random_text_reads_as_another(hook_log):
    pick = random.Random(3561)
    pieces = ["\\", "x", "0a", "202e", "{", "}", "5c", "\u202e", "\n", "\ue000", "[", "25 blanks]"]
    pieces += [" " * 25, "a", "\U000e0001", "↳", "\u0e01"]
    escape = import_hook("osprey_prompt_render").escape_control
    for _ in range(2000):
        text = "a" + "".join(pick.choices(pieces, k=pick.randint(1, 8))) + "b"
        shown = _rows(hook_log, escape(text))[2:-1]
        if len(shown) == 1:
            assert _read_back(shown[0].removeprefix("> ")) == text


def test_raw_text_keeps_its_backslashes_but_those_that_spell_a_character(hook_log):
    raw = 'path = "C:\\new" \\\n    esc = "\\x1b["'
    assert hook_log.escape_backslashes(raw) == 'path = "C:\\new" \\\n    esc = "\\x5cx1b["'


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
        "Channels: RING:QF:SP=99, " + "\U00016fe4" * 12 + " ",
    ],
    ids=[
        *["line", "indent", "blank", "crlf", "separator", "padding", "gap", "word", "words"],
        "khitan-fillers",
    ],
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
    "khitan-fillers": "\U00016fe4" * 50,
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


def test_a_caller_learns_which_header_parts_were_cut(hook_log):
    """A name that ends in an ellipsis of its own was not cut."""
    names = ["Application: " + "a" * 60, "Tool: restore…"]
    target = f"{LIVE} ({'g' * 64})"
    cut: list[str] = []

    text = hook_log.approval_text((names, [_LONG_FACT]), "", FOOTER, target_line=target, cut=cut)

    assert cut == [target, names[0]]
    assert text == hook_log.approval_text((names, [_LONG_FACT]), "", FOOTER, target_line=target)


def test_a_header_that_fits_reports_no_cut(hook_log):
    cut: list[str] = []
    hook_log.approval_text((NAMES, FACTS), "x" * 5000, FOOTER, target_line=TARGET, cut=cut)
    assert cut == []


# --- the hook's own warning ---------------------------------------------------------

WARNING = "LIST NOT SHOWN: there are 501 display lines, over 500."


def test_the_warning_is_the_hooks_own_row_above_the_detail(hook_log):
    text = hook_log.approval_text((NAMES, FACTS), "Set 3", FOOTER, TARGET, warning=WARNING)
    header = [f"{HEADLINE} | {TARGET}", " | ".join(NAMES + FACTS)]
    assert text.split("\n") == [*header, WARNING, "> Set 3", FOOTER]


def test_the_warning_counts_as_a_row(hook_log):
    detail = "\n".join(f"M{n}" for n in range(8))
    text = hook_log.approval_text((NAMES, FACTS), detail, FOOTER, TARGET, warning=WARNING)
    assert text.split("\n")[2:5] == [WARNING, _long_row(13), "> M0"]


@pytest.mark.parametrize(
    "lines", [["M1"] * 131_072, [*["M1"] * 499, "'" * 262_144]], ids=["too-many", "too-long"]
)
def test_the_longest_warning_is_one_row(approval, lines):
    """The lists are the largest that a state of 256 KB can carry."""
    entry = {"prompt": "Set it", "display_lines_key": "lines"}
    _text, warning = approval._app_prompt(entry, {}, {"lines": lines}, [])
    assert _drawn_columns(warning) <= COLUMNS


@pytest.mark.parametrize(("rows", "whole"), [(11, True), (12, False)])
def test_a_finished_text_is_measured_as_it_was_built(hook_log, rows, whole):
    text = "\n".join(_rows(hook_log, "\n".join(f"M{n}" for n in range(rows - FRAME_ROWS))))
    assert hook_log.terminal_shows_whole(text) is whole
    assert ("\nLONG: " in text) is not whole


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
