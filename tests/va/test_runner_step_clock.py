"""The runner ticks the step clock once per periodic pass and stamps its posts with it.

The step clock follows the composite and the runner ticks it. The runner counts
one tick as a periodic pass's first slice starts, and none on a timed pass or
a write pass. While the passes clock is selected every post carries the step
clock's instant as its time stamp; on the wall clock a post carries the
instant the pass took, as it always did.

The tests drive hand-made models through the runner's own pass methods with
the base class's posting step recorded, so they need the serving package but
no transport.
"""

from __future__ import annotations

from typing import Any

import pytest

from osprey.services.virtual_accelerator.serving.step_clock import PASSES, PASSES_EPOCH_S, StepClock
from tests.connectors.test_composite import _stub_engine
from tests.va import test_model_runner_periodic as periodic
from tests.va import test_model_runner_timed as timed

__all__ = ["_stub_engine"]


@pytest.fixture
def stamps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The time stamp of every base-class post."""
    Runner, _ = periodic._serving()
    recorded: list[float] = []
    monkeypatch.setattr(Runner, "_post_outputs", lambda _self, _values, ts: recorded.append(ts))
    return recorded


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The runner module, with a slice of the periodic tests' size."""
    _, runner_module = periodic._serving()
    monkeypatch.setattr(runner_module, "POST_SLICE", periodic.SLICE)
    return runner_module


def _periodic_runner(module: Any, clock: StepClock) -> Any:
    runner = periodic._runner(module, periodic._Model())
    runner._step_clock = clock
    return runner


def _periodic_pass(runner: Any) -> None:
    assert runner._start_periodic() is True
    periodic._serve_queue(runner)


def test_a_periodic_pass_of_several_slices_ticks_once(module: Any, stamps: list[float]) -> None:
    clock = StepClock()
    runner = _periodic_runner(module, clock)

    _periodic_pass(runner)
    assert len(stamps) > 1
    assert clock.passes == 1
    _periodic_pass(runner)
    assert clock.passes == 2


@pytest.mark.usefixtures("stamps")
def test_a_write_pass_does_not_tick(module: Any) -> None:
    clock = StepClock()
    runner = _periodic_runner(module, clock)

    verdicts = periodic._put(runner, 7.0)
    periodic._serve_queue(runner)

    assert verdicts == [None]
    assert clock.passes == 0


def test_a_timed_pass_does_not_tick(stamps: list[float]) -> None:
    _, module = timed._serving()
    clock = StepClock()
    runner = timed._runner(module, timed._Model(emitted=(timed.EVENT,)))
    runner._step_clock = clock
    runner._fast_posted_at = 0.0
    runner._fast_sliced_at = 0.0
    runner._slicing = False
    runner._stopped = frozenset()

    runner._run_timed(True)

    assert stamps
    assert clock.passes == 0


def test_on_the_passes_clock_every_slice_of_a_pass_carries_the_counted_instant(
    module: Any, stamps: list[float]
) -> None:
    clock = StepClock(step_s=0.5)
    clock.select(PASSES)
    runner = _periodic_runner(module, clock)

    _periodic_pass(runner)
    first = list(stamps)
    stamps.clear()
    _periodic_pass(runner)

    assert first and set(first) == {PASSES_EPOCH_S + 0.5}
    assert stamps and set(stamps) == {PASSES_EPOCH_S + 1.0}


def test_on_the_passes_clock_a_write_pass_carries_the_instant_of_the_last_tick(
    module: Any, stamps: list[float]
) -> None:
    clock = StepClock()
    clock.select(PASSES)
    runner = _periodic_runner(module, clock)
    _periodic_pass(runner)
    stamps.clear()

    periodic._put(runner, 7.0)
    periodic._serve_queue(runner)

    assert stamps and set(stamps) == {PASSES_EPOCH_S + 1.0}


def test_on_the_wall_clock_a_post_carries_the_instant_the_pass_took(
    module: Any, stamps: list[float]
) -> None:
    clock = StepClock(wall=lambda: 5.0)
    runner = _periodic_runner(module, clock)

    _periodic_pass(runner)

    # The pass's own instant, the wall clock's, never the step clock's.
    assert stamps and all(ts > PASSES_EPOCH_S for ts in stamps)
    assert 5.0 not in stamps


# -- a real composite: where the restart of the count lands ------------------------


def _plain(value: Any) -> Any:
    """``value`` as plain Python, so two posts compare whole."""
    import numpy as np

    return np.asarray(value).tolist()


def _composite_serving(module: Any, root: Any) -> tuple[Any, Any, StepClock]:
    """A runner over a real composite and the step clock that follows it, on a still wall."""
    from tests.va import test_step_clock as composites

    composite, clock = composites._serving(root, composites._Wall(composites.T0, 0.0))
    runner = periodic._runner(module, composite)
    runner._step_clock = clock
    runner._served = {}
    runner._setting_records = {}
    return runner, composite, clock


def _first_periodic_posts(
    module: Any, root: Any, posts: list[tuple[dict[str, Any], float]], *, seen_first_by: str
) -> list[tuple[dict[str, Any], float]]:
    """The posts of the first periodic pass after the passes clock is applied at runtime.

    The serving runs two periodic passes on the wall clock, then the
    ``counted`` scenario is applied. ``seen_first_by`` names the call that
    takes the change up first: ``"deadline"``, the scheduler's look at the
    next deadline between passes, or ``"periodic"``, the periodic pass's own.
    """
    from tests.connectors._view_records import activate

    runner, composite, clock = _composite_serving(module, root)
    _periodic_pass(runner)
    _periodic_pass(runner)
    assert (clock.mode, clock.passes) == ("wall", 2)

    activate(root / "state", "counted")
    if seen_first_by == "deadline":
        composite.next_deadline()
        assert (clock.mode, clock.passes) == (PASSES, 0)
    posts.clear()
    _periodic_pass(runner)
    assert (clock.mode, clock.passes) == (PASSES, 1)
    return [({name: _plain(v) for name, v in values.items()}, ts) for values, ts in posts]


@pytest.fixture
def posts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[dict[str, Any], float]]:
    """The values and time stamp of every base-class post."""
    Runner, _ = periodic._serving()
    recorded: list[tuple[dict[str, Any], float]] = []
    monkeypatch.setattr(
        Runner, "_post_outputs", lambda _self, values, ts: recorded.append((dict(values), ts))
    )
    return recorded


def test_the_restart_lands_before_the_tick_whichever_pass_sees_the_change_first(
    module: Any, posts: list[tuple[dict[str, Any], float]], tmp_path: Any
) -> None:
    (tmp_path / "between").mkdir()
    (tmp_path / "own").mkdir()
    between = _first_periodic_posts(module, tmp_path / "between", posts, seen_first_by="deadline")
    own = _first_periodic_posts(module, tmp_path / "own", posts, seen_first_by="periodic")

    assert between and {ts for _, ts in between} == {PASSES_EPOCH_S + 1.0}
    assert all(value == value for values, _ in between for value in values.values())
    assert own == between


def test_a_post_carries_the_instant_its_values_were_read_at_through_a_restart(
    module: Any, posts: list[tuple[dict[str, Any], float]]
) -> None:
    clock = StepClock()
    clock.select(PASSES)
    runner = _periodic_runner(module, clock)
    _periodic_pass(runner)
    _periodic_pass(runner)
    posts.clear()

    def restart_while_draining() -> frozenset[str]:
        clock.select(PASSES)
        return frozenset()

    runner._drain_emitted = restart_while_draining
    runner._publish({periodic.ROSTER[0]: 1.0}, 0.0, written=None)

    assert posts and {ts for _, ts in posts} == {PASSES_EPOCH_S + 2.0}
