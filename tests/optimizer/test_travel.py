"""The arithmetic of a move that is split into several writes."""

import math
import pickle
import random
import struct

import pytest

from osprey_optimizer.environments.travel import (
    TRAVEL_FRACTION,
    OutsideRange,
    next_values,
    writes_needed,
)

REL = 1e-9


def _single(value: float) -> float:
    """*value* as a single-precision record gives it back."""
    return struct.unpack("f", struct.pack("f", value))[0]


def _travel(read, target, max_steps, *, record=lambda v: v, ranges=None, margins=None):
    """Write until arrival, checking every write; return the values of each write."""
    cap = writes_needed({k: abs(target[k] - read[k]) for k in read}, max_steps)
    sent = []
    arrived = False
    while not arrived:
        assert len(sent) < cap, f"not there after {cap} writes"
        values, arrived = next_values(read, target, max_steps, ranges, margins)
        assert values.keys() == target.keys()
        for knob, value in values.items():
            step = max_steps.get(knob)
            if step is None:
                assert value == target[knob]
            else:
                assert abs(value - read[knob]) <= TRAVEL_FRACTION * step * (1 + REL)
            if ranges and knob in ranges:
                assert ranges[knob][0] <= value <= ranges[knob][1]
        sent.append(values)
        read = {knob: record(value) for knob, value in values.items()}
    assert sent[-1] == target
    return sent


@pytest.mark.parametrize(
    ("spans", "max_steps", "writes"),
    [
        ({}, {}, 1),
        ({"A": 5.0}, {}, 1),
        ({"A": 5.0}, {"A": None}, 1),
        ({"A": 0.0}, {"A": 1.0}, 1),
        ({"A": 0.5}, {"A": 1.0}, 2),
        ({"A": 1.0}, {"A": 1.0}, 3),
        ({"A": 5.0}, {"A": 1.0}, 7),
        ({"A": 5.0, "B": 0.1, "C": 900.0}, {"A": 1.0, "B": 1.0}, 7),
        ({"A": 1.0}, {"A": 1.0, "NOT_MOVED": 0.001}, 3),
    ],
)
def test_the_most_writes_a_move_takes(spans, max_steps, writes):
    assert writes_needed(spans, max_steps) == writes


def test_a_move_within_one_change_is_one_write_at_the_requested_values():
    target = {"A": 0.3, "B": 7.0}
    assert next_values({"A": 0.0}, target, {"A": 1.0}) == (target, True)


def test_a_move_without_a_travelling_knob_needs_no_read():
    target = {"A": 0.3, "B": 7.0}
    assert next_values({}, target, {"A": None}) == (target, True)


def test_a_knob_already_at_its_target_arrives():
    assert next_values({"A": 2.0}, {"A": 2.0}, {"A": 1.0}) == ({"A": 2.0}, True)


@pytest.mark.parametrize("target", [5.0, -5.0])
def test_the_distance_is_split_into_equal_changes(target):
    sent = _travel({"A": 0.0}, {"A": target}, {"A": 1.0})
    assert [w["A"] for w in sent] == pytest.approx([target * k / 6 for k in range(1, 7)])


def test_all_travelling_knobs_arrive_with_the_same_write():
    sent = _travel(
        {"FAR": 0.0, "NEAR": 0.0, "FREE": 0.0},
        {"FAR": 10.0, "NEAR": 0.5, "FREE": 3.0},
        {"FAR": 1.0, "NEAR": 1.0, "FREE": None},
    )
    assert len(sent) == 11
    assert all(w["NEAR"] < 0.5 for w in sent[:-1])
    assert all(w["FREE"] == 3.0 for w in sent)


@pytest.mark.parametrize("record", [lambda v: v, _single], ids=["exact", "single_precision"])
@pytest.mark.parametrize("whole_changes", [True, False])
def test_random_moves_arrive_within_the_count(record, whole_changes):
    rng = random.Random(20261227)
    for _ in range(500):
        read, target, max_steps, ranges = {}, {}, {}, {}
        for knob in "ABC":
            step = 10 ** rng.uniform(-3, 2)
            low = rng.uniform(-20, 20) * step
            # A whole number of changes is where a rounded read costs the extra write.
            count = rng.randint(0, 60) if whole_changes else rng.uniform(0, 60)
            high = low + count * TRAVEL_FRACTION * step
            ends = [low, high]
            rng.shuffle(ends)
            read[knob], target[knob] = record(ends[0]), ends[1]
            max_steps[knob] = rng.choice([step, step, None])
            ranges[knob] = (low, high)
        _travel(read, target, max_steps, record=record)
        _travel(read, target, max_steps, record=record, ranges=ranges)


def test_a_rounded_read_uses_the_extra_write():
    """The read after the first write lies a little further from the target than asked."""
    change = TRAVEL_FRACTION * 1.0
    target = {"A": 3 * change}
    read = {"A": 0.0}
    writes = 0
    arrived = False
    while not arrived:
        values, arrived = next_values(read, target, {"A": 1.0})
        read = {"A": values["A"] - 1e-7}
        writes += 1
    assert writes == 4 == writes_needed({"A": 3 * change}, {"A": 1.0})


@pytest.mark.parametrize("found", [-0.11, 10.11, math.nan])
def test_a_read_outside_the_range_by_more_than_the_margin_is_refused(found):
    with pytest.raises(OutsideRange) as caught:
        next_values({"A": found}, {"A": 5.0}, {"A": 1.0}, {"A": (0.0, 10.0)}, {"A": 0.1})
    error = caught.value
    assert (error.knob, error.low, error.high) == ("A", 0.0, 10.0)
    assert error.found is found
    assert str(error) == f"A was read at {found}, outside its range 0.0 to 10.0"


@pytest.mark.parametrize(("found", "edge"), [(-0.09, 0.0), (10.09, 10.0)])
def test_a_read_inside_the_margin_is_moved_into_the_range(found, edge):
    """B needs 100 writes, so A's share of the way would still lie outside the range."""
    values, arrived = next_values(
        {"A": found, "B": 0.0},
        {"A": 5.0, "B": 99.0},
        {"A": 1.0, "B": 1.0},
        {"A": (0.0, 10.0), "B": (0.0, 99.0)},
        {"A": 0.1, "B": 0.1},
    )
    assert not arrived
    assert values["A"] == edge


@pytest.mark.parametrize("margins", [None, {}, {"A": 50.0}])
def test_the_margin_is_never_more_than_one_change(margins):
    target, ranges = {"A": 0.0}, {"A": (0.0, 0.0)}
    assert next_values({"A": 0.98}, target, {"A": 1.0}, ranges, margins) == (target, True)
    with pytest.raises(OutsideRange):
        next_values({"A": 1.0}, target, {"A": 1.0}, ranges, margins)


@pytest.mark.parametrize("found", [2.0, 2.0 + 0.98, 2.0 - 0.98])
def test_a_held_knob_gets_its_held_value_in_every_write(found):
    sent = _travel(
        {"HELD": found, "TUNED": 0.0},
        {"HELD": 2.0, "TUNED": 5.0},
        {"HELD": 1.0, "TUNED": 1.0},
        ranges={"HELD": (2.0, 2.0), "TUNED": (0.0, 5.0)},
    )
    assert len(sent) == 6
    assert all(w["HELD"] == 2.0 for w in sent)


def test_a_knob_that_does_not_travel_may_be_read_anywhere():
    target = {"A": 5.0}
    assert next_values({"A": 99.0}, target, {"A": None}, {"A": (0.0, 10.0)}) == (target, True)


@pytest.mark.parametrize("max_step", [1.0, None])
def test_a_requested_value_outside_its_range_is_refused(max_step):
    with pytest.raises(ValueError, match="A: 11.0 is outside its range 0.0 to 10.0"):
        next_values({"A": 5.0}, {"A": 11.0}, {"A": max_step}, {"A": (0.0, 10.0)})


def test_a_knob_outside_every_range_travels_back_when_none_is_given():
    sent = _travel({"A": 12.0}, {"A": 9.0}, {"A": 1.0})
    assert [w["A"] for w in sent] == pytest.approx([11.25, 10.5, 9.75, 9.0])


def test_outside_range_survives_pickling():
    error = pickle.loads(pickle.dumps(OutsideRange("A", 3.0, 0.0, 1.0)))
    assert (error.knob, error.found, error.low, error.high) == ("A", 3.0, 0.0, 1.0)


@pytest.mark.parametrize("step", [0.0, -0.5])
def test_a_largest_change_that_allows_no_write_is_refused(step: float) -> None:
    with pytest.raises(ValueError, match="K1: a largest change per write of .* allows no write"):
        writes_needed({"K1": 1.0}, {"K1": step})
    with pytest.raises(ValueError, match="K1: a largest change per write of .* allows no write"):
        next_values({"K1": 0.0}, {"K1": 1.0}, {"K1": step})
