"""When each pass of a simulator is due, on instants the test hands the scheduler.

:class:`~osprey_connectors.simulation.passes.PassScheduler` is the one timing
both venues drive: the runner's pass thread in a container and the tick task
in process. Nothing here sleeps.
"""

from __future__ import annotations

import math

import pytest

from osprey_connectors.simulation.passes import Due, PassScheduler

T0 = 1_000.0
TICK = 1.0
FAST = 0.1


def _scheduler(*, timed: bool = True) -> PassScheduler:
    return PassScheduler(TICK, FAST, timed=timed, now=T0)


def test_nothing_is_due_before_the_first_period() -> None:
    assert _scheduler().due(T0 + FAST / 2) == Due(periodic=False, timed=False, fast=False)


def test_the_first_periodic_pass_is_due_a_tick_after_the_start() -> None:
    scheduler = _scheduler(timed=False)
    assert not scheduler.due(T0 + TICK - 1e-6).periodic
    assert scheduler.due(T0 + TICK).periodic
    assert scheduler.wake(T0) == T0 + TICK


def test_the_next_periodic_pass_counts_its_tick_from_the_end_of_the_last() -> None:
    scheduler = _scheduler(timed=False)
    scheduler.periodic_started()
    # A pass under way is never due again, however long it takes.
    assert not scheduler.due(T0 + 5 * TICK).periodic
    assert scheduler.wake(T0 + 5 * TICK) == math.inf
    scheduler.periodic_ended(T0 + 5 * TICK)
    assert not scheduler.due(T0 + 6 * TICK - 1e-6).periodic
    assert scheduler.due(T0 + 6 * TICK).periodic
    assert scheduler.wake(T0 + 5 * TICK) == T0 + 6 * TICK


def test_fast_passes_fall_on_a_grid_a_fast_period_apart() -> None:
    scheduler = _scheduler()
    assert scheduler.wake(T0) == pytest.approx(T0 + FAST)
    late = T0 + FAST + 0.03
    assert scheduler.due(late) == Due(periodic=False, timed=True, fast=True)
    scheduler.timed_ran(late, fast=True)
    # The grid holds: the next one is due two periods after the start, not a period after the late run.
    assert scheduler.wake(late) == pytest.approx(T0 + 2 * FAST)


def test_a_grid_fallen_a_period_behind_starts_again_from_the_run() -> None:
    scheduler = _scheduler()
    late = T0 + 5 * FAST
    scheduler.timed_ran(late, fast=True)
    assert scheduler.wake(late) == pytest.approx(late + FAST)


def test_a_deadline_makes_a_timed_pass_due_without_the_fast_period() -> None:
    scheduler = _scheduler()
    now = T0 + FAST / 2
    assert scheduler.wake(now, deadline=T0 + FAST / 4) == now
    due = scheduler.due(now, deadline=T0 + FAST / 4)
    assert due == Due(periodic=False, timed=True, fast=False)
    # A timed pass for a deadline alone leaves the grid where it was.
    scheduler.timed_ran(now, fast=False)
    assert scheduler.wake(now) == pytest.approx(T0 + FAST)


def test_a_later_deadline_waits_for_the_fast_period() -> None:
    assert _scheduler().wake(T0, deadline=T0 + 0.5) == pytest.approx(T0 + FAST)


def test_without_timed_channels_no_timed_pass_is_ever_due() -> None:
    scheduler = _scheduler(timed=False)
    now = T0 + 0.5
    assert scheduler.due(now, deadline=T0) == Due(periodic=False, timed=False, fast=False)
    assert scheduler.wake(now, deadline=T0 + 0.2) == T0 + TICK


def test_a_wake_is_never_before_now() -> None:
    assert _scheduler(timed=False).wake(T0 + 10 * TICK) == T0 + 10 * TICK


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, True, "1"])
@pytest.mark.parametrize("which", ["tick_s", "fast_tick_s"])
def test_a_period_not_a_finite_number_above_zero_is_refused(which: str, value: object) -> None:
    periods: dict[str, object] = {"tick_s": TICK, "fast_tick_s": FAST, which: value}
    with pytest.raises(ValueError, match=which):
        PassScheduler(periods["tick_s"], periods["fast_tick_s"], timed=True, now=T0)  # type: ignore[arg-type]


def test_the_scheduler_states_its_periods() -> None:
    scheduler = _scheduler()
    assert (scheduler.tick_s, scheduler.fast_tick_s, scheduler.timed) == (TICK, FAST, True)


def test_no_tick_runs_no_periodic_pass() -> None:
    scheduler = PassScheduler(None, FAST, timed=False, now=T0)
    assert scheduler.due(T0 + 1e6).periodic is False
    assert scheduler.wake(T0) == math.inf


def test_a_wake_with_a_timed_pass_pending_waits_for_the_periodic_pass_alone() -> None:
    scheduler = _scheduler()
    assert scheduler.wake(T0, T0 + FAST / 2) == T0 + FAST / 2
    assert scheduler.wake(T0, T0 + FAST / 2, timed=False) == T0 + TICK


def test_a_periodic_pass_under_way_is_not_due_again() -> None:
    scheduler = _scheduler(timed=False)
    scheduler.periodic_started()
    assert scheduler.due(T0 + 10 * TICK).periodic is False
