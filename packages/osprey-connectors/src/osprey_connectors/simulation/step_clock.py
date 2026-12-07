"""The step clock: the instant a served machine's readings are taken at.

A served machine reads its keyed motion (drift, couplings, noise, pulses) at
an instant, and its server posts each value with a time stamp. On the
``wall`` clock, the default, both are the wall clock's reading, so what a
client reads depends on when it reads.

On the ``passes`` clock both are the step clock's reading instead:
:data:`PASSES_EPOCH_S` plus the number of ticks counted since the clock was
selected, times the step. The runner that serves the machine counts one tick
per tick of its step (a periodic publishing pass), never per timed pass, so
every read between two ticks reads the same instant, however a client times
its reads, and two servings that start alike serve the same series.

Which clock serves is the active scenarios' to say: a scenario that states
``clock: passes`` selects the passes clock while it is active, and every
change of the active set selects again and starts the count at zero. Nothing
else reads this clock: a put's record, the time-driven children of a
composite, their deadlines and a server's uptime stay on the wall clock.

The time stamps of the passes clock are not monotonic across selections:
selecting it moves them back to :data:`PASSES_EPOCH_S`, at every change of
the active set again, and selecting the wall clock moves them forward. A
client that refuses a sample older than the last one it holds sees no update
until the count passes that sample.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping

__all__ = ["CLOCKS", "PASSES", "PASSES_EPOCH_S", "WALL", "StepClock", "clock_of"]

#: The clock that reads the wall clock.
WALL = "wall"

#: The clock that reads the counted ticks.
PASSES = "passes"

#: The clocks a scenario's ``clock`` may name.
CLOCKS = (WALL, PASSES)

#: The instant tick zero of the passes clock reads, in epoch seconds:
#: 2000-01-01T00:00:00Z, a fixed instant after every control system's epoch,
#: so two servings read the same series and a time stamp stays valid.
PASSES_EPOCH_S = 946_684_800.0


def clock_of(scenarios: Iterable[Mapping[str, object]]) -> str:
    """The clock a set of active scenarios selects: ``passes`` when one states it."""
    return PASSES if any(scenario.get("clock") == PASSES for scenario in scenarios) else WALL


def _positive_seconds(value: object) -> float:
    """``value`` as seconds greater than zero; a bool or a non-number is refused."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"the step must be a number greater than zero, got {value!r}")
    return float(value)


class StepClock:
    """A clock that reads the wall clock or the counted ticks of a step.

    Callable like :func:`time.time`: a call returns the current instant in
    epoch seconds on the selected clock. Safe to share between the threads
    that tick it and read it.

    Args:
        step_s: The seconds one tick stands for on the passes clock.
        wall: Returns the wall clock's instant in epoch seconds.

    Raises:
        ValueError: ``step_s`` is not a number greater than zero.
    """

    def __init__(self, *, step_s: float = 1.0, wall: Callable[[], float] = time.time) -> None:
        self._step_s = _positive_seconds(step_s)
        self._wall = wall
        self._mode = WALL
        self._passes = 0
        self._lock = threading.Lock()

    @property
    def mode(self) -> str:
        """The selected clock, one of :data:`CLOCKS`."""
        return self._mode

    @property
    def passes(self) -> int:
        """The ticks counted since the clock was last selected."""
        return self._passes

    @property
    def step_s(self) -> float:
        """The seconds one tick stands for on the passes clock."""
        return self._step_s

    def select(self, mode: str) -> None:
        """Serve the clock ``mode`` and start the count of ticks at zero.

        Raises:
            ValueError: ``mode`` is not one of :data:`CLOCKS`.
        """
        if mode not in CLOCKS:
            raise ValueError(f"the clock is {mode!r}; use one of {list(CLOCKS)}")
        with self._lock:
            self._mode = mode
            self._passes = 0

    def tick(self) -> None:
        """Count one tick of the step."""
        with self._lock:
            self._passes += 1

    def __call__(self) -> float:
        """The current instant on the selected clock, in epoch seconds."""
        with self._lock:
            if self._mode == PASSES:
                return PASSES_EPOCH_S + self._passes * self._step_s
        return float(self._wall())
