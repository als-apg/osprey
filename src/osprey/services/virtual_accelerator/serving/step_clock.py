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
``clock: passes`` selects the passes clock while it is active. A clock told
to follow a served model (:meth:`StepClock.follow`) reads the model's active
set before every reading and every tick, and selects again, starting the
count at zero, whenever the set changed or was applied again. Nothing else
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


#: How often a look at a followed model is repeated while its file is being written.
_LOOKS = 3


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
    that tick it and read it. A clock that follows a model
    (:meth:`follow`) looks at the model's active set first, at every reading,
    tick and look at :attr:`mode` or :attr:`passes`.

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
        self._model: Any = None
        self._clocks: dict[str, str] = {}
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

    def follow(
        self,
        model: Any,
        scenarios: Iterable[Mapping[str, object]],
        *,
        state_dir: Path | str | None = None,
    ) -> None:
        """Select the clock from ``model``'s active scenarios from now on.

        Before every reading, tick and look at :attr:`mode` or
        :attr:`passes`, the clock reads ``model.active``, which has the model
        take up a change of its active set first, and selects the clock the
        set states (:func:`clock_of`), starting the count at zero, when the
        set differs from the last one seen. With ``state_dir`` a set written
        again unchanged counts as a change too, as a reset of the machine
        writes it. The first look is taken here.

        Args:
            model: The served model; its ``active`` names the active scenarios.
            scenarios: The scenario records the names are looked up in, each
                with its ``name`` and, when it states one, its ``clock``.
            state_dir: The directory holding the model's active-scenarios file.
        """
        self._clocks = {str(scenario.get("name")): clock_of([scenario]) for scenario in scenarios}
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
                return PASSES_EPOCH_S + self._passes * self._step_s
        return ts

    def tick(self) -> None:
        """Count one tick of the step, after taking up a change of a followed model's set."""
        self._sync()
        with self._lock:
            self._passes += 1

    def __call__(self) -> float:
        """The current instant on the selected clock, in epoch seconds."""
        self._sync()
        with self._lock:
            if self._mode == PASSES:
                return PASSES_EPOCH_S + self._passes * self._step_s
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
            passes = any(self._clocks.get(name) == PASSES for name in names)
            self._mode = PASSES if passes else WALL
            self._passes = 0
