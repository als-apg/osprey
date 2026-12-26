"""The step clock: the instant a served machine's readings are taken at.

A served machine reads its keyed motion (drift, couplings, noise, pulses) at
an instant, and its server posts each value with a time stamp. On the
``wall`` clock, the default, both are the wall clock's reading, so what a
client reads depends on when it reads.

On the ``passes`` clock both are the step clock's reading instead:
:data:`PASSES_EPOCH_S` plus the number of ticks counted since the clock was
selected, times the step. The runner that serves the machine counts one tick
per tick of its step (a periodic publishing pass), never per timed pass, so
every read of the machine between two ticks reads the same instant, and two
servings that start alike serve the same series of steps.

That is all the counted ticks promise. They do not promise which step a
client's call meets: a tick follows the end of the pass before it by the tick
interval, so a step lasts the interval plus the time its pass took, and a
tick may fall while a client reads several channels, which then gives it
some readings of one step and the rest of the next. Two runs of one client
program therefore read different steps at the same call.

A passes clock that counts writes promises that. Its step is the number of
client writes counted since the clock was selected, divided by the writes
one step takes and rounded down, and nothing else moves it: no tick, no pass,
no read. The runner counts a client's put (:meth:`StepClock.wrote`) as the
put's pass starts, on the one thread that reads the machine, whether the
machine then takes the write or refuses it, and posts the readings of a new
step before that pass and so before the put completes. Every reading served
between two puts is then of one step, and a client that waits for each put
reads the same values at the same call in every run. A put the server
refuses before it reaches the machine (a read-only or unknown name, an
option out of range, an array of another length) is not counted: it
completes on the thread that received it, where a step could change under a
pass, and the same program meets the same refusals, so the step stays a
function of the program. A write through the model's own remote calls is not
counted either.

Which clock serves is the active scenarios' to say: a scenario that states
``clock: passes`` selects the passes clock while it is active, and one that
states ``writes_per_step`` beside it has the clock count writes. Of an
active set in which one scenario counts ticks and another writes, the
writes are counted, by the smallest ``writes_per_step`` stated: the set is
chosen while the machine is served, so no build can refuse the pair, and
the clock that promises more is the one a set that asks for it gets. A
clock told to follow a simulated model (:meth:`StepClock.follow`) reads the
model's active set before every reading, tick and write, and selects again,
starting the counts at zero, whenever the set changed or was applied again;
the readings of the new set reach a client with the next periodic pass.
Nothing else
reads this clock: a put's record, the time-driven children of a composite,
their deadlines and a server's uptime stay on the wall clock.

The clock is the serving side's: the simulation package knows nothing of it.
A composite takes it as the clock its reads follow, and the runner that
serves the composite ticks it.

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
from pathlib import Path
from typing import Any

from osprey_connectors.simulation.state import ACTIVE_SCENARIOS_FILENAME

__all__ = [
    "CLOCKS",
    "PASSES",
    "PASSES_EPOCH_S",
    "WALL",
    "StepClock",
    "clock_of",
    "writes_per_step_of",
]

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


#: How often a look at a followed model is repeated while its file is being written.
_LOOKS = 3


def clock_of(scenarios: Iterable[Mapping[str, object]]) -> str:
    """The clock a set of active scenarios selects: ``passes`` when one states it."""
    return PASSES if any(scenario.get("clock") == PASSES for scenario in scenarios) else WALL


def writes_per_step_of(scenarios: Iterable[Mapping[str, object]]) -> int | None:
    """The client writes one step takes for a set of active scenarios.

    The smallest ``writes_per_step`` of the scenarios that state it beside
    ``clock: passes``; ``None``, the step of the periodic pass, when none does.

    Raises:
        ValueError: a ``writes_per_step`` is not a whole number of one or more.
    """
    stated = [
        _whole_writes(scenario["writes_per_step"])
        for scenario in scenarios
        if scenario.get("clock") == PASSES and scenario.get("writes_per_step") is not None
    ]
    return min(stated, default=None)


def _whole_writes(value: object) -> int:
    """``value`` as a count of writes of one or more; anything else is refused."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"the writes of a step must be a whole number of 1 or more, got {value!r}")
    return value


def _positive_seconds(value: object) -> float:
    """``value`` as seconds greater than zero; a bool or a non-number is refused."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"the step must be a number greater than zero, got {value!r}")
    return float(value)


class StepClock:
    """A clock that reads the wall clock or the counted ticks of a step.

    Callable like :func:`time.time`: a call returns the current instant in
    epoch seconds on the selected clock. Safe to share between the threads
    that tick it and read it. A clock that follows a model
    (:meth:`follow`) looks at the model's active set first, at every reading,
    tick, write and look at :attr:`mode`, :attr:`passes`, :attr:`writes`,
    :attr:`writes_per_step` or :attr:`step`.

    Args:
        step_s: The seconds one step stands for on the passes clock.
        wall: Returns the wall clock's instant in epoch seconds.

    Raises:
        ValueError: ``step_s`` is not a number greater than zero.
    """

    def __init__(self, *, step_s: float = 1.0, wall: Callable[[], float] = time.time) -> None:
        self._step_s = _positive_seconds(step_s)
        self._wall = wall
        self._mode = WALL
        self._passes = 0
        self._writes = 0
        self._writes_per_step: int | None = None
        self._lock = threading.Lock()
        self._model: Any = None
        self._clocks: dict[str, Mapping[str, object]] = {}
        self._state_path: Path | None = None
        self._followed: object = None

    @property
    def mode(self) -> str:
        """The selected clock, one of :data:`CLOCKS`."""
        self._sync()
        return self._mode

    @property
    def passes(self) -> int:
        """The ticks counted since the clock was last selected."""
        self._sync()
        return self._passes

    @property
    def writes(self) -> int:
        """The client writes counted since the clock was last selected."""
        self._sync()
        return self._writes

    @property
    def writes_per_step(self) -> int | None:
        """The client writes one step takes; ``None`` while the step is the periodic pass's."""
        self._sync()
        return self._writes_per_step

    @property
    def step(self) -> int:
        """The step the passes clock reads: the ticks counted, or the whole steps of writes."""
        self._sync()
        with self._lock:
            return self._step()

    @property
    def step_s(self) -> float:
        """The seconds one step stands for on the passes clock."""
        return self._step_s

    def select(self, mode: str, *, writes_per_step: int | None = None) -> None:
        """Serve the clock ``mode`` and start the counts of ticks and writes at zero.

        Args:
            mode: One of :data:`CLOCKS`.
            writes_per_step: The client writes one step of the passes clock
                takes; ``None``, the default, leaves the step to the tick.

        Raises:
            ValueError: ``mode`` is not one of :data:`CLOCKS`, or
                ``writes_per_step`` is not a whole number of one or more, or
                is stated for the wall clock.
        """
        if mode not in CLOCKS:
            raise ValueError(f"the clock is {mode!r}; use one of {list(CLOCKS)}")
        if writes_per_step is not None:
            _whole_writes(writes_per_step)
            if mode != PASSES:
                raise ValueError(f"the {mode!r} clock has no step for writes to advance")
        with self._lock:
            self._mode = mode
            self._passes = 0
            self._writes = 0
            self._writes_per_step = writes_per_step

    def _step(self) -> int:
        """The step the passes clock reads; the caller holds the lock."""
        if self._writes_per_step is None:
            return self._passes
        return self._writes // self._writes_per_step

    def follow(
        self,
        model: Any,
        scenarios: Iterable[Mapping[str, object]],
        *,
        state_dir: Path | str | None = None,
    ) -> None:
        """Select the clock from ``model``'s active scenarios from now on.

        Before every reading, tick, write and look at its counts, the clock
        reads ``model.active``, which has the model
        take up a change of its active set first, and selects the clock the
        set states (:func:`clock_of`, :func:`writes_per_step_of`), starting
        the counts at zero, when the
        set differs from the last one seen. With ``state_dir`` a set written
        again unchanged counts as a change too, as a reset of the machine
        writes it. The first look is taken here.

        Args:
            model: The simulated model; its ``active`` names the active scenarios.
            scenarios: The scenario records the names are looked up in, each
                with its ``name`` and, when it states them, its ``clock`` and
                ``writes_per_step``.
            state_dir: The directory holding the model's active-scenarios file.

        Raises:
            ValueError: a scenario's ``writes_per_step`` is not a whole number
                of one or more.
        """
        self._clocks = {
            str(scenario.get("name")): {
                "clock": clock_of([scenario]),
                "writes_per_step": writes_per_step_of([scenario]),
            }
            for scenario in scenarios
        }
        self._state_path = (
            None if state_dir is None else Path(state_dir) / ACTIVE_SCENARIOS_FILENAME
        )
        self._model = model
        self._sync()

    def stamp(self, ts: float) -> float:
        """The time stamp of a post read at ``ts``: the clock's instant on ``passes``, else ``ts``."""
        self._sync()
        with self._lock:
            if self._mode == PASSES:
                return PASSES_EPOCH_S + self._step() * self._step_s
        return ts

    def tick(self) -> None:
        """Count one tick of the step, after taking up a change of a followed model's set.

        A clock that counts writes does not count the tick.
        """
        self._sync()
        with self._lock:
            if self._writes_per_step is None:
                self._passes += 1

    def wrote(self, count: int = 1) -> bool:
        """Count ``count`` client writes, after taking up a change of a followed model's set.

        Only a clock that counts writes counts them.

        Returns:
            Whether the step changed.
        """
        self._sync()
        with self._lock:
            if self._writes_per_step is None or count < 1:
                return False
            before = self._step()
            self._writes += count
            return self._step() != before

    def __call__(self) -> float:
        """The current instant on the selected clock, in epoch seconds."""
        self._sync()
        with self._lock:
            if self._mode == PASSES:
                return PASSES_EPOCH_S + self._step() * self._step_s
        return float(self._wall())

    def _written(self) -> int | None:
        """When the followed model's active-scenarios file was last written, if it is watched."""
        if self._state_path is None:
            return None
        try:
            return self._state_path.stat().st_mtime_ns
        except FileNotFoundError:
            return None

    def _sync(self) -> None:
        """Select again when the followed model's active set changed or was applied again.

        The model's own look at its file lies between two of this clock's; the
        looks are repeated until the two agree, so the set read is the set of
        the file as it was seen.
        """
        model = self._model
        if model is None:
            return
        for _ in range(_LOOKS):
            written = self._written()
            names = tuple(str(name) for name in model.active)
            if self._written() == written:
                break
        seen = (written, names)
        with self._lock:
            if seen == self._followed:
                return
            self._followed = seen
            active = [self._clocks[name] for name in names if name in self._clocks]
            self._mode = clock_of(active)
            self._passes = 0
            self._writes = 0
            self._writes_per_step = writes_per_step_of(active)
