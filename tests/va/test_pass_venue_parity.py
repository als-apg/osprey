"""Both simulator venues publish the same values at the same passes.

One script of writes and instants runs on a fake clock against the injection
fixture, once through the in-process simulator's passes and once through the
container runner's: each venue's own pass code, over a composite of its own,
scheduled by the shared :class:`~osprey_connectors.simulation.passes.PassScheduler`.
After each step the values the step published are taken, as each venue
publishes them: what the in-process simulator told its subscriptions, and
what the runner posted through its base class.

The in-process half is checked against :data:`EXPECTED`, which states what
the pass rules publish at each step, so the schedule, the roster and the
posting rules both venues share are checked on every host. The runner half
needs the serving package, which ships for Linux only; there the two venues
are compared step by step, and the runner's against :data:`EXPECTED` too.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import osprey_connectors.simulation.composite as composite_module
from osprey_connectors.control_system._base import ChannelValue, WriteOutcome
from osprey_connectors.control_system._va_in_process_connector import (
    VAInProcessConnector,
    simulator_view_dir,
)
from osprey_connectors.simulation.passes import PassRoster, PassScheduler
from osprey_connectors.simulation.view import SimulatorView
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests.facility._injection_fixture import (
    BUSY,
    CHARGES,
    COUNTERS,
    CURRENT,
    CURRENT_FAST,
    EFFICIENCIES,
    PARAMETERS,
    REQUEST,
    injection_view,
)
from tests.facility.served_tree import in_process_config

T0 = 1_760_000_000.0
TICK_S = 0.25
FAST_S = 0.1

CHARGE_SP = "INJ:GUN:CHARGE:SP"

#: Every channel whose publications are compared.
WATCHED = (REQUEST, *PARAMETERS, *COUNTERS, *CHARGES, *EFFICIENCIES, CURRENT, CURRENT_FAST, BUSY)


@dataclass(frozen=True)
class Write:
    """A client write of ``value`` to ``address`` at the current instant."""

    address: str
    value: float


@dataclass(frozen=True)
class At:
    """Move the clock to ``T0 + offset_s`` and run every pass due then."""

    offset_s: float


#: The script: a parameter write, a shot whose steps fall due over the next
#: tenth of a second, fast periods and periodic ticks between and after them.
SCRIPT: tuple[Write | At, ...] = (
    Write(CHARGE_SP, 2.0),
    At(0.05),
    Write(REQUEST, 1.0),
    At(0.0601),
    At(0.0801),
    At(0.1001),
    At(0.1401),
    At(0.2002),
    At(0.2503),
    At(0.3004),
    At(0.5505),
)

#: What each step of :data:`SCRIPT` publishes, as (channel, value) pairs
#: sorted by channel. A write publishes what it wrote, a timed pass each
#: shot step as it falls due and the fast current at each fast period (at a
#: repeated value too), and a periodic pass what changed since it was last
#: published: the stored current the shot raised, and the busy signal.
EXPECTED: tuple[tuple[tuple[str, float], ...], ...] = (
    ((CHARGE_SP, 2.0),),
    (),
    ((REQUEST, 1.0),),
    ((COUNTERS[0], 1.0),),
    ((CHARGES[0], 1.6), (COUNTERS[1], 1.0)),
    ((CHARGES[1], 0.96), (CURRENT_FAST, 20.0), (EFFICIENCIES[0], 0.8)),
    ((EFFICIENCIES[1], 0.6),),
    ((CURRENT_FAST, 21.92),),
    ((CURRENT, 21.92), ("INJ:RING:CURRENT:SP", 21.92)),
    ((CURRENT_FAST, 21.92),),
    ((CURRENT_FAST, 21.92), (BUSY, 0.0)),
)


class _Clock:
    """The one fake clock both venues and their composites read."""

    def __init__(self) -> None:
        self.t_s = T0

    def __call__(self) -> float:
        return self.t_s


Published = list[tuple[str, Any]]


def _plain(value: Any) -> Any:
    """``value`` as plain Python, so two publications compare whole."""
    return np.asarray(value).tolist()


def _step(published: Published) -> list[tuple[str, Any]]:
    """One step's publications of the watched channels, in a venue-free order."""
    return sorted(
        ((name, _plain(value)) for name, value in published if name in WATCHED),
        key=lambda item: (item[0], repr(item[1])),
    )


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def view(tmp_path: Path) -> Path:
    path = injection_view(tmp_path / "tree")
    (path.parent.parent / "config.yml").write_text(
        f"simulation:\n  tick_s: {TICK_S}\n  fast_tick_s: {FAST_S}\n", "utf-8"
    )
    return path


# -- the in-process venue --------------------------------------------------------


@pytest.fixture
def in_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clock: _Clock
) -> Callable[[Path], list[list[tuple[str, Any]]]]:
    """Run :data:`SCRIPT` through the in-process simulator; each step's publications."""
    arm_switch(monkeypatch, tmp_path / "armed-data")
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)
    real = composite_module.Composite

    def built(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("clock", clock)
        return real(*args, **kwargs)

    monkeypatch.setattr(composite_module, "Composite", built)

    async def run(view: Path) -> list[list[tuple[str, Any]]]:
        clock.t_s = T0
        connector = VAInProcessConnector()
        await connector.connect(in_process_config(view, response_delay_ms=0, evolve=True))
        task = connector._tick_task
        assert task is not None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        told: Published = []
        try:
            for address in WATCHED:

                def on_value(reading: ChannelValue, address: str = address) -> None:
                    told.append((address, reading.value))

                await connector.subscribe(address, on_value)
            steps = []
            for step in SCRIPT:
                told.clear()
                if isinstance(step, Write):
                    result = await connector.write_channel(step.address, step.value)
                    assert result.outcome is WriteOutcome.CONFIRMED, result
                else:
                    clock.t_s = T0 + step.offset_s
                    await connector._run_passes()
                steps.append(_step(told))
            return steps
        finally:
            await connector.disconnect()

    return lambda view: asyncio.run(run(view))


# -- the container venue ---------------------------------------------------------


def _serving() -> tuple[Any, Any]:
    pytest.importorskip(
        "lume_pva_apg", reason="the served VA runs on lume-pva-apg, which ships for Linux only"
    )
    from lume_pva_apg.runner import Runner

    from osprey.services.virtual_accelerator.serving import runner as module

    return Runner, module


class _Surface:
    def record_pass(self, _error: str | None) -> dict[str, Any]:
        return {}


def _runner(module: Any, composite: Any, view: SimulatorView, clock: _Clock) -> Any:
    """A runner over ``composite`` with the state ``__init__`` sets, and no server."""
    from osprey.services.virtual_accelerator.serving.step_clock import StepClock

    roster = PassRoster.of(view, composite.texture_reach())
    runner = object.__new__(module.ModelRunner)
    runner.model = composite
    runner.queue = queue.Queue()
    runner.update_rate = 0.0
    runner.pv_handlers = {}
    runner._udf = frozenset()
    runner._cached_state = {}
    runner._tick_lock = threading.Lock()
    runner._tick_pending = False
    runner._pass_is_tick = False
    runner._tick_interval_s = TICK_S
    runner._fast_interval_s = FAST_S
    runner._step_clock = StepClock(wall=clock)
    runner._put_recorder = None
    runner._view = view
    runner._health_file = None
    runner._surface = _Surface()
    runner._periodic = roster.periodic
    runner._setting_records = roster.writes
    runner._fast = roster.fast
    runner._streams = roster.streams
    runner._timed_names = roster.timed
    runner._needs_timed = bool(roster.timed)
    runner._written = frozenset()
    runner._write_pass = False
    runner._served = {}
    runner._set_landed = False
    runner._pass_started = False
    runner._passes_run = 0
    runner._first_pass_error = None
    runner._forced = frozenset()
    runner._last_ok = None
    runner._deadline = None
    runner._timed_lock = threading.Lock()
    runner._timed_pending = False
    runner._rearm = threading.Event()
    runner._periodic_under_way = False
    runner._periodic_idle = threading.Event()
    runner._periodic_idle.set()
    runner._stopped = frozenset()
    runner._cycle_requested_names = ()
    return runner


@pytest.fixture
def container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clock: _Clock
) -> Iterator[Callable[[Path], list[list[tuple[str, Any]]]]]:
    """Run :data:`SCRIPT` through the container runner's passes; each step's publications.

    The run loop and the pass thread are the test's: each step serves the
    queue to empty, a write as the item a client put queues, an instant as
    the passes the pass thread queues then. The runner's clock is the fake.
    """
    Runner, module = _serving()
    posted: Published = []
    monkeypatch.setattr(
        Runner, "_post_outputs", lambda _self, values, _ts: posted.extend(values.items())
    )
    monkeypatch.setattr(module, "time", SimpleNamespace(time=clock))

    def run(path: Path) -> list[list[tuple[str, Any]]]:
        clock.t_s = T0
        view = simulator_view_dir(path)
        composite = composite_module.Composite(
            view,
            state_dir=tmp_path / "container-state",
            instance="virtual_accelerator",
            evolve=True,
            streams=True,
            clock=clock,
            model_log=False,
        )
        runner = _runner(module, composite, view, clock)
        # The start-up item the base class queues as it starts serving.
        runner._enqueue({})
        assert runner.first_pass() is None
        passes = PassScheduler(TICK_S, FAST_S, timed=runner._needs_timed, now=clock())
        runner._passes = passes

        def serve() -> None:
            while not runner.queue.empty():
                runner._run_cycle(runner.queue.get_nowait())

        steps = []
        for step in SCRIPT:
            posted.clear()
            if isinstance(step, Write):
                verdicts: list[str | None] = []
                runner._enqueue(
                    {step.address: {"value": step.value, "ts": clock()}}, done=verdicts.append
                )
                serve()
                assert verdicts == [None]
            else:
                clock.t_s = T0 + step.offset_s
                runner._queue_due_passes(passes, clock())
                serve()
            steps.append(_step(posted))
        return steps

    yield run


# -- the cases -------------------------------------------------------------------


def _steps(steps: list[list[tuple[str, Any]]]) -> tuple[tuple[tuple[str, Any], ...], ...]:
    return tuple(tuple(step) for step in steps)


def test_the_in_process_passes_publish_what_the_pass_rules_say(
    view: Path, in_process: Callable[[Path], list[list[tuple[str, Any]]]]
) -> None:
    assert _steps(in_process(view)) == EXPECTED


def test_the_container_passes_publish_what_the_in_process_passes_do(
    view: Path,
    in_process: Callable[[Path], list[list[tuple[str, Any]]]],
    container: Callable[[Path], list[list[tuple[str, Any]]]],
) -> None:
    served = container(view)

    assert _steps(served) == EXPECTED
    assert served == in_process(view)
