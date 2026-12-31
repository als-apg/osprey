"""Two moments compared: what differs, what cannot be compared, the order, the counts."""

from __future__ import annotations

import math
import random
import struct
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any, get_args

import pytest
from machine_state_app.compare import ListedChannel, Moment, compare
from machine_state_app.shapes import (
    GROUPS,
    AbsoluteLimit,
    Cell,
    ComparedSide,
    Comparison,
    Kind,
    Limit,
    ListEntry,
    Missing,
    RelativeLimit,
    Row,
    SavedChannel,
    SavedState,
)

from osprey_connectors.v2.record import parse_instant

NOON = parse_instant("2027-01-05T12:00:00+00:00")
HOUR = timedelta(hours=1)
CHANNEL = "TEST:ONE"


def _single(value: float) -> float:
    """*value* as a single-precision archive gives it back."""
    return float(struct.unpack("f", struct.pack("f", value))[0])


def _listed(
    channel: str = CHANNEL, *, name: str | None = None, unit: str | None = None, **entry: Any
) -> ListedChannel:
    return ListedChannel(entry=ListEntry(channel=channel, **entry), name=name, unit=unit)


def _read(cells: Mapping[str, Cell], side: str = "now") -> Moment:
    source = "live" if side == "now" else "archive"
    return Moment(ComparedSide(side=side, at=NOON, source=source), cells)


def _state(
    listed: Sequence[ListedChannel],
    cells: Mapping[str, Cell],
    *,
    name: str = "good",
    saved_at: Any = NOON,
) -> Moment:
    channels = {
        channel.entry.channel: SavedChannel(
            entry=channel.entry, unit=channel.unit, cell=cells[channel.entry.channel]
        )
        for channel in listed
    }
    state = SavedState(
        id=name,
        name=name,
        comment="",
        at=NOON,
        source="live",
        saved_at=saved_at,
        saved_by="alice",
        by_agent=False,
        channels=channels,
        missing_count=sum(cell.absent for cell in cells.values()),
    )
    side = ComparedSide(side=f"state:{name}", name=name, at=NOON, source="live", saved_by="alice")
    return Moment(side, state)


def _row(a: Cell, b: Cell, **entry: Any) -> Row:
    """The row of one channel that was *a* and is *b*."""
    [row] = compare(
        [_listed(**entry)], _read({CHANNEL: a}, "at:2027-01-04T12:00Z"), _read({CHANNEL: b})
    ).rows
    return row


def _values(a: float | str, b: float | str, **entry: Any) -> Row:
    return _row(Cell(value=a), Cell(value=b), **entry)


def _addresses(comparison: Comparison) -> list[str]:
    return [row.channel for row in comparison.rows]


# --- one value kind, live and archived ----------------------------------------


@pytest.mark.parametrize(
    ("live", "archived"),
    [
        pytest.param(Cell(value=2, label="Remote"), Cell(value=2), id="an option without its text"),
        pytest.param(Cell(value=1), Cell(value=1.0), id="a boolean or whole number as a float"),
        pytest.param(Cell(value=0.1), Cell(value=0.1), id="double precision"),
        pytest.param(Cell(value=0.1), Cell(value=_single(0.1)), id="single precision"),
        pytest.param(Cell(value="ramp.txt"), Cell(value="ramp.txt"), id="text"),
        pytest.param(Cell(value=0), Cell(value=-0.0), id="zero"),
    ],
)
def test_the_live_and_the_archived_form_of_one_value_are_the_same(
    live: Cell, archived: Cell
) -> None:
    assert _row(live, archived).result == "same"
    assert _row(archived, live).result == "same"


@pytest.mark.parametrize(
    ("live", "archived"),
    [
        pytest.param(Cell(value=2, label="Remote"), Cell(value=1), id="another option"),
        pytest.param(Cell(value=1), Cell(value=0.0), id="a boolean"),
        pytest.param(Cell(value=0.1), Cell(value=_single(0.1001)), id="single precision"),
        pytest.param(Cell(value="ramp.txt"), Cell(value="Ramp.txt"), id="text"),
        pytest.param(Cell(value=5000000), Cell(value=5000001), id="one count in five million"),
        pytest.param(Cell(value=499643876.9), Cell(value=499644276.9), id="400 Hz in 500 MHz"),
        pytest.param(Cell(value=0.1), Cell(value=0.1 + 1e-15), id="the last digits"),
    ],
)
def test_two_values_differ_in_either_form_and_direction(live: Cell, archived: Cell) -> None:
    assert _row(live, archived).result == "different"
    assert _row(archived, live).result == "different"


def test_two_whole_numbers_are_never_equal_by_rounding() -> None:
    assert _single(16777217) == 16777216
    assert _values(16777217, 16777216).result == "different"


def test_a_number_beyond_single_precision_is_compared_as_it_is() -> None:
    assert _values(1e300, 1e300).result == "same"
    assert _values(1e300, 2e300).result == "different"
    assert _values(10**400, 1.5).result == "different"


def test_an_options_text_is_not_compared() -> None:
    row = _row(Cell(value=1, label="On"), Cell(value=1, label="Enabled"), kind="switch")
    assert row.result == "same"


# --- limits -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("limit", "a", "b", "result"),
    [
        (AbsoluteLimit(absolute=0.5), 10.0, 10.4, "same"),
        (AbsoluteLimit(absolute=0.5), 10.0, 10.5, "same"),
        (AbsoluteLimit(absolute=0.5), 10.0, 10.6, "different"),
        # 1.1 - 1.0 is more than 0.1 in binary arithmetic.
        (AbsoluteLimit(absolute=0.1), 1.0, 1.1, "same"),
        (AbsoluteLimit(absolute=0.1), -0.06, 0.06, "different"),
        (RelativeLimit(relative=0.1), 100.0, 90.0, "same"),
        (RelativeLimit(relative=0.1), 100.0, 89.9, "different"),
        (RelativeLimit(relative=0.1), -100.0, -90.0, "same"),
        (RelativeLimit(relative=0.1), 0, 0.0, "same"),
        (RelativeLimit(relative=0.1), 0, 1e-9, "different"),
        # The limit alone decides, also when it is finer than an archive's rounding.
        (AbsoluteLimit(absolute=1e-12), 0.1, _single(0.1), "different"),
    ],
)
def test_the_entrys_limit_decides_in_both_directions(
    limit: Limit, a: float, b: float, result: str
) -> None:
    assert _values(a, b, limit=limit).result == result
    assert _values(b, a, limit=limit).result == result


# --- the change ---------------------------------------------------------------


def test_the_change_is_from_side_a_to_side_b() -> None:
    assert _values(25860, 25854).change == -6
    assert _values(25854, 25860).change == 6
    assert isinstance(_values(25860, 25854).change, int)
    assert _values(1.0, 1.1).change == 0.1
    assert _values(1.1, 1.0).change == -0.1


def test_a_change_that_is_no_quantity_is_not_stated() -> None:
    assert _values("one", "two").change is None
    assert _values(0, 1, kind="switch").change is None
    assert _values(-1.7e308, 1.7e308).change is None
    assert _values(-1.7e308, 1.7e308).result == "different"


# --- not comparable -----------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "said"),
    [
        (Cell(missing="not_a_value"), Cell(value=1), ["side a", "not-a-number or an array"]),
        (Cell(value=1), Cell(missing="not_a_value"), ["side b", "not-a-number or an array"]),
        (Cell(missing="not_a_value"), Cell(missing="not_a_value"), ["side a", "side b"]),
        (Cell(value=1, severity=3), Cell(value=1), ["side a", "invalid"]),
        (Cell(value=1), Cell(value=2, severity=3), ["side b", "invalid"]),
        (Cell(value=1, severity=3), Cell(missing="not_a_value"), ["side a", "invalid", "side b"]),
        (Cell(value="1"), Cell(value=1), ["side a is text", "side b is a number"]),
        (Cell(value=1), Cell(value="1"), ["side a is a number", "side b is text"]),
    ],
)
def test_a_row_that_cannot_be_compared_says_which_side_and_why(
    a: Cell, b: Cell, said: list[str]
) -> None:
    row = _row(a, b)
    assert (row.result, row.group, row.change) == ("not_comparable", "not_comparable", None)
    assert row.reason is not None
    assert [part for part in said if part not in row.reason] == []
    assert (row.a, row.b) == (a, b)


@pytest.mark.parametrize("severity", [None, 0, 1, 2])
def test_any_other_alarm_severity_is_compared(severity: int | None) -> None:
    cell = Cell(value=1, severity=severity)
    assert _row(cell, cell).result == "same"
    assert _row(cell, Cell(value=2)).result == "different"


def test_numbers_of_two_units_are_not_compared() -> None:
    before = _state([_listed(unit="mA")], {CHANNEL: Cell(value=0.1)})
    now = _read({CHANNEL: Cell(value=0.1)})
    [row] = compare([_listed(unit="A")], before, now).rows
    assert row.result == "not_comparable"
    assert row.reason == "side a is in mA and side b in A"
    [row] = compare([_listed(unit="A")], now, before).rows
    assert row.reason == "side a is in A and side b in mA"


def test_a_unit_that_was_not_known_is_no_contradiction() -> None:
    before = _state([_listed()], {CHANNEL: Cell(value=0.1)})
    [row] = compare([_listed(unit="A")], before, _read({CHANNEL: Cell(value=0.1)})).rows
    assert (row.result, row.unit) == ("same", "A")


# --- no value -----------------------------------------------------------------


@pytest.mark.parametrize("missing", [m for m in get_args(Missing) if m != "not_a_value"])
@pytest.mark.parametrize("other", [Cell(value=1), Cell(missing="not_a_value")])
def test_a_side_without_a_value_is_named_with_its_reason(missing: Any, other: Cell) -> None:
    empty = Cell(missing=missing)
    for row in (_row(empty, other), _row(other, empty)):
        assert (row.result, row.group) == ("no_value", missing)
        assert (row.reason, row.change) == (None, None)
    assert _row(empty, other).a == empty
    assert _row(other, empty).b == empty


def test_a_channel_without_a_value_on_both_sides_counts_once_under_side_a() -> None:
    a, b = Cell(missing="not_archived"), Cell(missing="no_answer")
    comparison = compare([_listed()], _read({CHANNEL: a}), _read({CHANNEL: b}))
    [row] = comparison.rows
    assert (row.a, row.b, row.group) == (a, b, "not_archived")
    assert (comparison.counts.not_archived, comparison.counts.no_answer) == (1, 0)


# --- readings -----------------------------------------------------------------


def test_a_reading_that_differs_never_counts_with_the_settings() -> None:
    listed = [
        _listed("TEST:SET"),
        _listed("TEST:SWITCH", kind="switch"),
        _listed("TEST:READ", kind="reading"),
        _listed("TEST:QUIET", kind="reading"),
    ]
    was = {channel.entry.channel: Cell(value=0) for channel in listed}
    now = {**was, **{name: Cell(value=1) for name in ("TEST:SET", "TEST:SWITCH", "TEST:READ")}}
    counts = compare(listed, _read(was), _read(now)).counts
    assert (counts.different, counts.readings_different, counts.same) == (2, 1, 1)


# --- a list that changed since a state was saved -------------------------------


def test_a_channel_added_since_was_not_in_the_list() -> None:
    old, new = _listed("TEST:OLD"), _listed("TEST:NEW")
    cells = {"TEST:OLD": Cell(value=1), "TEST:NEW": Cell(value=2)}
    comparison = compare([old, new], _state([old], {"TEST:OLD": Cell(value=1)}), _read(cells))
    assert _addresses(comparison) == ["TEST:OLD", "TEST:NEW"]
    assert comparison.rows[1].a == Cell(missing="not_in_list")
    assert comparison.rows[1].b == Cell(value=2)
    assert (comparison.counts.same, comparison.counts.not_in_list) == (1, 1)


def test_a_channel_removed_since_is_shown_with_the_entry_the_state_holds() -> None:
    kept = _listed("TEST:KEPT", name="Kept", unit="A")
    limit = AbsoluteLimit(absolute=2)
    gone = _listed("TEST:GONE", system="Old", kind="reading", limit=limit, name="Gone", unit="V")
    saved = _state([gone, kept], {"TEST:GONE": Cell(value=1), "TEST:KEPT": Cell(value=1)})
    now = _read({"TEST:KEPT": Cell(value=1)})
    for comparison in (compare([kept], saved, now), compare([kept], now, saved)):
        assert _addresses(comparison) == ["TEST:KEPT", "TEST:GONE"]
        row = comparison.rows[1]
        assert (row.system, row.kind, row.limit, row.unit) == ("Old", "reading", limit, "V")
        assert row.name is None
        assert {row.a.missing, row.b.missing} == {None, "not_in_list"}
        assert comparison.counts.not_in_list == 1


def test_a_removed_channel_two_states_hold_is_compared_by_the_later_entry() -> None:
    loose = _listed(limit=AbsoluteLimit(absolute=5))
    tight = _listed(limit=AbsoluteLimit(absolute=1))
    early = _state([loose], {CHANNEL: Cell(value=1)}, name="early", saved_at=NOON - HOUR)
    late = _state([tight], {CHANNEL: Cell(value=3)}, name="late", saved_at=NOON)
    for comparison in (compare([], early, late), compare([], late, early)):
        [row] = comparison.rows
        assert (row.result, row.limit) == ("different", tight.entry.limit)


def test_a_listed_channel_neither_state_holds_is_counted_too() -> None:
    old = _listed("TEST:OLD")
    state = _state([old], {"TEST:OLD": Cell(value=1)})
    comparison = compare([old, _listed("TEST:NEW")], state, state)
    assert (comparison.counts.same, comparison.counts.not_in_list) == (1, 1)


def test_the_list_of_today_decides_for_a_channel_it_still_holds() -> None:
    saved = _state(
        [_listed(system="Old", kind="reading", limit=AbsoluteLimit(absolute=5))],
        {CHANNEL: Cell(value=1)},
    )
    today = _listed(system="New", name="One")
    [row] = compare([today], saved, _read({CHANNEL: Cell(value=2)})).rows
    assert (row.system, row.kind, row.limit, row.name) == ("New", "setting", None, "One")
    assert row.group == "different"


def test_a_read_that_leaves_out_a_listed_channel_is_refused() -> None:
    whole = _read({CHANNEL: Cell(value=1)})
    with pytest.raises(KeyError, match=CHANNEL):
        compare([_listed()], whole, _read({}))


# --- systems ------------------------------------------------------------------


def test_a_comparison_of_chosen_systems_says_so_and_needs_only_their_values() -> None:
    listed = [_listed("TEST:A", system="A"), _listed("TEST:B", system="B"), _listed("TEST:C")]
    state = _state(listed, {channel.entry.channel: Cell(value=1) for channel in listed})
    now = _read({"TEST:B": Cell(value=1)})
    comparison = compare(listed, state, now, systems=["B"])
    assert comparison.systems == ("B",)
    assert _addresses(comparison) == ["TEST:B"]
    assert comparison.counts.same == 1
    assert compare(listed, state, state).systems is None


def test_a_system_only_a_saved_state_knows_can_be_chosen() -> None:
    gone = _listed("TEST:GONE", system="Old")
    state = _state([gone], {"TEST:GONE": Cell(value=1)})
    assert _addresses(compare([], state, _read({}), systems=["Old"])) == ["TEST:GONE"]


def test_a_system_no_channel_is_in_is_refused() -> None:
    read = _read({CHANNEL: Cell(value=1)})
    with pytest.raises(ValueError, match="no channel is in the system 'Typo'"):
        compare([_listed(system="A")], read, read, systems=["A", "Typo"])


# --- the order ----------------------------------------------------------------


def test_the_rows_are_in_the_order_they_are_read() -> None:
    absolute, relative = AbsoluteLimit(absolute=2), RelativeLimit(relative=0.1)
    # (channel, entry, side a, side b), in the order they are expected.
    expected: list[tuple[str, dict[str, Any], Any, Any]] = [
        ("second:switch-1", {"system": "Second", "kind": "switch"}, 1, 2),
        ("second:switch-2", {"system": "Second", "kind": "switch"}, 0, 9),
        ("second:five-limits", {"system": "Second", "limit": relative}, 100, 50),
        ("second:three-limits", {"system": "Second", "limit": absolute}, 1000, 1006),
        ("second:text", {"system": "Second"}, "a", "b"),
        ("second:all-of-it", {"system": "Second"}, 0, 1e-6),
        ("second:half-of-it", {"system": "Second"}, 1000, 500),
        ("second:not-changed", {"system": "Second"}, 7, 7),
        ("second:reading", {"system": "Second", "kind": "reading", "limit": absolute}, 0, 99),
        ("none:setting", {}, 1, 2),
        ("first:setting", {"system": "First"}, 1, 2),
    ]
    listed = [_listed(channel, **entry) for channel, entry, _, _ in expected]
    # The systems keep the places they have in the list; the rest is shuffled.
    shuffled = [listed[4], listed[9], listed[10], listed[8], listed[0], listed[6]]
    shuffled += [listed[7], listed[3], listed[1], listed[5], listed[2]]
    a = _read({channel: Cell(value=was) for channel, _, was, _ in expected})
    b = _read({channel: Cell(value=now) for channel, _, _, now in expected})
    in_order = [channel for channel, _, _, _ in expected]
    assert _addresses(compare(shuffled, a, b)) == in_order
    assert _addresses(compare(shuffled, b, a)) == in_order


# --- every channel is counted once --------------------------------------------


def test_the_counts_add_up_over_generated_inputs() -> None:
    rng = random.Random(20270105)
    seen: set[str] = set()

    def cell() -> Cell:
        if rng.random() < 0.3:
            return Cell(missing=rng.choice([m for m in get_args(Missing) if m != "not_in_list"]))
        value = rng.choice([0, 1, 1.0, -2.5, 0.1, _single(0.1), 1e300, "on", "off"])
        return Cell(value=value, severity=rng.choice([None, 0, 1, 2, 3]))

    def channels(count: int) -> list[ListedChannel]:
        return [
            _listed(
                f"TEST:{number}",
                system=rng.choice([None, "A", "B"]),
                kind=rng.choice(get_args(Kind)),
                limit=rng.choice([None, AbsoluteLimit(absolute=0.5), RelativeLimit(relative=0.1)]),
                unit=rng.choice([None, "A", "V"]),
            )
            for number in rng.sample(range(40), count)
        ]

    def moment(listed: list[ListedChannel], name: str) -> Moment:
        if rng.random() < 0.5:
            return _read({channel.entry.channel: cell() for channel in listed})
        then = channels(rng.randint(0, 30))
        cells = {channel.entry.channel: cell() for channel in then}
        return _state(then, cells, name=name, saved_at=NOON - rng.randint(0, 5) * HOUR)

    for _ in range(300):
        listed = channels(rng.randint(0, 30))
        a, b = moment(listed, "a"), moment(listed, "b")
        there, back = compare(listed, a, b), compare(listed, b, a)
        expected = {channel.entry.channel for channel in listed}
        for side in (a, b):
            if isinstance(side.values, SavedState):
                expected |= side.values.channels.keys()
        addresses = _addresses(there)
        assert len(addresses) == len(expected) and set(addresses) == expected
        assert sum(getattr(there.counts, group) for group in GROUPS) == len(expected)
        assert addresses == _addresses(back)
        for one, other in zip(there.rows, back.rows, strict=True):
            assert (one.result, one.limit, one.unit) == (other.result, other.limit, other.unit)
            if one.change is not None:
                assert other.change == -one.change and math.isfinite(one.change)
        seen |= {row.group for row in there.rows}
    assert seen == set(GROUPS)
