"""The arithmetic of a move whose knobs may only change by so much per write.

Pure functions. A knob travels when it has a largest change per write; any other
knob is written at its requested value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

__all__ = ["TRAVEL_FRACTION", "OutsideRange", "next_values", "writes_needed"]

TRAVEL_FRACTION: float = 0.99
"""Share of a knob's largest change per write that one write uses.

The connector refuses a larger change with no tolerance and measures it from its own
read, so the rest is room for rounding.
"""


class OutsideRange(Exception):
    """A travelling knob was read outside the range it is held to."""

    def __init__(self, knob: str, found: float, low: float, high: float) -> None:
        super().__init__(knob, found, low, high)
        self.knob = knob
        self.found = found
        self.low = low
        self.high = high

    def __str__(self) -> str:
        return f"{self.knob} was read at {self.found}, outside its range {self.low} to {self.high}"


def writes_needed(spans: Mapping[str, float], max_steps: Mapping[str, float | None]) -> int:
    """The most writes one move over *spans* takes; 1 when no knob travels.

    One write more than the distance asks for: a rounded read can leave a knob just
    over a whole number of changes from its target.

    Args:
        spans: Knob name to the distance it has to cover.
        max_steps: Knob name to its largest change per write. A knob that is absent
            or mapped to None does not travel.
    """
    changes = _largest_changes(spans, max_steps)
    return 1 + max((math.ceil(spans[knob] / change) for knob, change in changes.items()), default=0)


def next_values(
    read: Mapping[str, float],
    target: Mapping[str, float],
    max_steps: Mapping[str, float | None],
    ranges: Mapping[str, tuple[float, float]] | None = None,
    margins: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], bool]:
    """The values to write next, and whether that write reaches *target*.

    Travelling knobs all arrive with the same write. A knob that does not travel gets
    its requested value every time.

    Args:
        read: Knob name to its setpoint as just read; every travelling knob is needed.
        target: Knob name to its requested value.
        max_steps: Knob name to its largest change per write. A knob that is absent
            or mapped to None does not travel.
        ranges: Knob name to the lowest and highest value it may be written. A knob
            that is absent has no range.
        margins: Knob name to how far outside its range a travelling knob may be read;
            its next value is then moved into the range. Never more than one write's
            change, which is also the margin of a knob that is absent.

    Raises:
        OutsideRange: A travelling knob was read outside its range by more than its margin.
        ValueError: A requested value lies outside its range.
    """
    ranges = ranges or {}
    margins = margins or {}
    changes = _largest_changes(target, max_steps)

    for knob, (low, high) in ranges.items():
        if knob in target and not low <= target[knob] <= high:
            raise ValueError(f"{knob}: {target[knob]} is outside its range {low} to {high}")
        if knob in changes:
            margin = min(margins.get(knob, changes[knob]), changes[knob])
            if not low - margin <= read[knob] <= high + margin:
                raise OutsideRange(knob, read[knob], low, high)

    writes = max(
        (math.ceil(abs(target[knob] - read[knob]) / change) for knob, change in changes.items()),
        default=1,
    )
    values = dict(target)
    if writes <= 1:
        return values, True
    for knob in changes:
        value = read[knob] + (target[knob] - read[knob]) / writes
        low, high = ranges.get(knob, (-math.inf, math.inf))
        values[knob] = min(max(value, low), high)
    return values, False


def _largest_changes(
    knobs: Iterable[str], max_steps: Mapping[str, float | None]
) -> dict[str, float]:
    """The change one write may make to each travelling knob of *knobs*.

    Raises:
        ValueError: A largest change per write is zero or below, so no write can move
            the knob.
    """
    steps = {knob: step for knob in knobs if (step := max_steps.get(knob)) is not None}
    for knob, step in steps.items():
        if not step > 0:
            raise ValueError(f"{knob}: a largest change per write of {step} allows no write")
    return {knob: TRAVEL_FRACTION * step for knob, step in steps.items()}
