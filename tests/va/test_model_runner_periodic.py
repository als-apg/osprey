"""A periodic pass is a chain of slices, and a put never waits for a whole one.

The run loop serves one queue item at a time. A periodic pass over a large
view takes longer than a client should wait for its put, so the runner reads
and posts it a slice at a time, each slice a queue item of its own: whatever
was queued during a slice is served before the next one. A put is therefore
completed by its own write pass after at most one slice, the pass is recorded
once, by its last slice, and the pass thread starts the next pass one tick
after the last one ended.

Nothing here is timed but the pass thread's start. The tests assert the order the model was called in and
how many passes were recorded, on a hand-made model with the base class's
publishing step recorded, so they need the serving package but no transport.
"""

from __future__ import annotations

import queue
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from osprey.services.virtual_accelerator.serving.step_clock import StepClock

SLICE = 3
READINGS = tuple(f"ZZ:RB{index:02d}" for index in range(10))
SETTING = "ZZ:SP"
ROSTER = (*READINGS, SETTING)
# Every test records the base class's posts in place of a transport.
pytestmark = pytest.mark.usefixtures("posts")

SLICES = [list(ROSTER[start : start + SLICE]) for start in range(0, len(ROSTER), SLICE)]


def _serving() -> Any:
    pytest.importorskip(
        "lume_pva_apg", reason="the served VA runs on lume-pva-apg, which ships for Linux only"
    )
    from lume_pva_apg.runner import Runner

    from osprey.services.virtual_accelerator.serving import runner as module

    return Runner, module


class _Model:
    """Readings and one setting; logs every call in order, fails a read on request."""

    def __init__(self) -> None:
        self.supported_variables = {
            **{name: SimpleNamespace(read_only=True) for name in READINGS},
            SETTING: SimpleNamespace(read_only=False),
        }
        self.values: dict[str, Any] = dict.fromkeys(ROSTER, 0.0)
        self.log: list[tuple[str, Any]] = []
        self.failing: set[str] = set()

    def get(self, names: list[str]) -> dict[str, Any]:
        self.log.append(("get", list(names)))
        if self.failing.intersection(names):
            raise RuntimeError("the read failed")
        return {name: self.values[name] for name in names}

    def set(self, values: dict[str, Any]) -> None:
        self.log.append(("set", dict(values)))
        self.values.update(values)

    def restore(self, values: dict[str, Any]) -> None:
        self.values.update(values)

    def reads(self) -> list[list[str]]:
        """The reads a periodic slice made: those of readings alone or of a whole slice."""
        return [names for kind, names in self.log if kind == "get" and names in SLICES]


class _Surface:
    def __init__(self) -> None:
        self.recorded: list[str | None] = []

    def record_pass(self, error: str | None) -> dict[str, Any]:
        self.recorded.append(error)
        return {}


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The runner module, with a slice of :data:`SLICE` channels."""
    _, runner_module = _serving()
    monkeypatch.setattr(runner_module, "POST_SLICE", SLICE)
    return runner_module


@pytest.fixture
def posts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every base-class post's values."""
    Runner, _ = _serving()
    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        Runner, "_post_outputs", lambda _self, out_values, _ts: recorded.append(dict(out_values))
    )
    return recorded


def _runner(module: Any, model: _Model) -> Any:
    """A runner over ``model`` with the state ``__init__`` and the base class would set."""
    runner = object.__new__(module.ModelRunner)
    runner._step_clock = StepClock()
    runner.model = model
    runner.queue = queue.Queue()
    runner.update_rate = 0.0
    runner.pv_handlers = {}
    runner._udf = frozenset()
    runner._tick_interval_s = None
    runner._tick_lock = threading.Lock()
    runner._passes = module.PassScheduler(None, 0.1, timed=False, now=0.0)
    runner._rearm = threading.Event()
    runner._periodic_idle = threading.Event()
    runner._periodic_idle.set()
    runner._cycle_requested_names = ()
    runner._periodic = frozenset()
    runner._setting_records = {SETTING: frozenset({SETTING})}
    runner._fast = frozenset()
    runner._timed_names = frozenset()
    runner._needs_timed = False
    runner._forced = frozenset()
    runner._last_ok = True
    runner._served = dict.fromkeys(ROSTER, 0.0)
    runner._written = frozenset()
    runner._write_pass = False
    runner._set_landed = False
    runner._pass_started = False
    runner._passes_run = 0
    runner._first_pass_error = None
    runner._health_file = None
    runner._surface = _Surface()
    return runner


def _put(runner: Any, value: float) -> list[str | None]:
    """Queue one client put of the setting; the verdicts its completion was called with."""
    verdicts: list[str | None] = []
    runner._enqueue({SETTING: {"value": value, "ts": 1.0}}, done=verdicts.append)
    return verdicts


def _serve_one(runner: Any) -> None:
    runner._run_cycle(runner.queue.get_nowait())


def _serve_queue(runner: Any) -> None:
    while not runner.queue.empty():
        _serve_one(runner)


def test_a_periodic_pass_reads_every_channel_once_a_slice_per_queue_item(module: Any) -> None:
    model = _Model()
    runner = _runner(module, model)

    assert runner._start_periodic() is True
    items = 0
    while not runner.queue.empty():
        _serve_one(runner)
        items += 1

    assert model.reads() == SLICES
    assert items == len(SLICES)
    assert [kind for kind, _ in model.log] == ["get"] * len(SLICES)


def test_a_put_queued_during_a_periodic_pass_is_completed_before_the_next_slice(
    module: Any,
) -> None:
    model = _Model()
    runner = _runner(module, model)
    order: list[str] = []
    model_get, model_set = model.get, model.set

    def get(names: list[str]) -> dict[str, Any]:
        if names in SLICES:
            order.append("slice")
        return model_get(names)

    model.get = get  # type: ignore[method-assign]
    model.set = lambda values: (order.append("set"), model_set(values))[1]  # type: ignore[method-assign]
    runner._start_periodic()
    _serve_one(runner)

    # The second slice is already queued; the put waits for it and no longer.
    runner._enqueue(
        {SETTING: {"value": 2.5, "ts": 1.0}}, done=lambda error: order.append(f"put:{error}")
    )
    _serve_queue(runner)

    assert order == ["slice", "slice", "set", "put:None", "slice", "slice"]
    assert model.reads() == SLICES
    assert model.values[SETTING] == 2.5


def test_a_slice_after_a_write_posts_what_the_write_changed_from_a_fresh_read(
    module: Any, posts: list[Any]
) -> None:
    model = _Model()
    runner = _runner(module, model)
    late = SLICES[-1][0]
    runner._start_periodic()
    _serve_one(runner)

    model.values[late] = 7.0
    _serve_queue(runner)

    assert [post for post in posts if post] == [{late: 7.0}]
    assert runner._served[late] == 7.0


def test_a_periodic_pass_is_recorded_once_by_its_last_slice(module: Any) -> None:
    runner = _runner(module, _Model())
    runner._start_periodic()

    for _ in SLICES[:-1]:
        _serve_one(runner)
        assert runner._surface.recorded == []
        assert not runner._periodic_idle.is_set()
    _serve_one(runner)

    assert runner._surface.recorded == [None]
    assert runner._passes_run == 1
    assert runner._passes.periodic_running is False
    assert runner._periodic_idle.is_set()


def test_a_put_served_during_a_periodic_pass_records_its_own_pass(module: Any) -> None:
    runner = _runner(module, _Model())
    runner._start_periodic()
    _serve_one(runner)
    _put(runner, 1.0)

    _serve_queue(runner)

    assert runner._surface.recorded == [None, None]
    assert runner._passes_run == 2


def test_a_slice_that_fails_ends_the_pass_as_failed_and_the_next_pass_starts_over(
    module: Any,
) -> None:
    model = _Model()
    runner = _runner(module, model)
    model.failing = {SLICES[1][0]}
    runner._start_periodic()

    _serve_queue(runner)

    assert runner._surface.recorded == ["the read failed"]
    assert model.reads() == SLICES[:2]
    assert runner._passes.periodic_running is False
    assert runner._periodic_idle.is_set()

    model.failing = set()
    del model.log[:]
    assert runner._start_periodic() is True
    _serve_queue(runner)

    assert model.reads() == SLICES
    assert runner._surface.recorded == ["the read failed", None]


def test_a_pass_whose_outcome_cannot_be_recorded_still_frees_the_next(module: Any) -> None:
    runner = _runner(module, _Model())

    def unwritable(_error: str | None) -> dict[str, Any]:
        raise OSError("the health file cannot be written")

    runner._surface.record_pass = unwritable
    runner._start_periodic()

    _serve_queue(runner)

    assert runner._passes.periodic_running is False
    assert runner._periodic_idle.is_set()


def test_a_health_file_that_cannot_be_written_costs_a_pass_one_line_and_no_traceback(
    module: Any, tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Each pass shares the run loop: what one logs there, every queued pass waits for."""
    runner = _runner(module, _Model())
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    runner._health_file = blocker / "health.json"
    verdicts = _put(runner, 1.0)

    with caplog.at_level("ERROR"):
        _serve_queue(runner)
        runner._start_periodic()
        _serve_queue(runner)

    assert verdicts == [None]
    assert runner._periodic_idle.is_set()
    assert runner._surface.recorded == [None, None]
    lines = [record for record in caplog.records if "Health record not written" in record.message]
    assert len(lines) == 2
    assert all(record.exc_info is None for record in lines)
    assert not [record for record in caplog.records if record not in lines]


def test_no_second_periodic_pass_starts_while_one_is_under_way(module: Any) -> None:
    model = _Model()
    runner = _runner(module, model)

    assert runner._start_periodic() is True
    assert runner._start_periodic() is False
    _serve_one(runner)
    assert runner._start_periodic() is False
    _serve_queue(runner)

    assert model.reads() == SLICES
    assert runner._start_periodic() is True


def test_the_end_of_a_pass_tells_the_scheduler_and_wakes_the_pass_thread(module: Any) -> None:
    runner = _runner(module, _Model())
    runner._rearm = threading.Event()
    runner._passes = module.PassScheduler(60.0, 0.1, timed=False, now=0.0)

    assert runner._start_periodic() is True
    assert runner._passes.periodic_running is True
    _serve_queue(runner)

    # The next pass counts its tick from the end of this one, not from the start.
    assert runner._passes.due(1.0).periodic is False
    assert runner._passes.wake(1.0) > 60.0
    assert runner._rearm.is_set()


def test_the_pass_thread_queues_a_periodic_pass_a_tick_after_the_start(module: Any) -> None:
    runner = _runner(module, _Model())
    runner._tick_interval_s = 0.05
    runner._fast_interval_s = 0.1
    runner._rearm = threading.Event()
    runner._timed_lock = threading.Lock()
    runner._timed_pending = False
    runner._deadline = None
    runner._scheduler = None
    runner._scheduler_stop = None

    runner._start_ticker()
    try:
        item = runner.queue.get(timeout=30)
        time.sleep(0.2)
        queued_while_under_way = runner.queue.qsize()
    finally:
        runner._stop_ticker()

    (job,) = item["jobs"]
    assert job == runner._periodic_slice
    # No second pass is queued while the first is under way.
    assert queued_while_under_way == 0
    assert runner._scheduler is None


class _FakeTime:
    """The runner module's clocks: a wall clock and a monotonic one, set by hand."""

    def __init__(self, wall: float, steady: float) -> None:
        self.wall = wall
        self.steady = steady

    def time(self) -> float:
        return self.wall

    def monotonic(self) -> float:
        return self.steady

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def _scheduled_runner(module: Any, tick_s: float, now: float) -> Any:
    runner = _runner(module, _Model())
    runner._tick_interval_s = tick_s
    runner._fast_interval_s = 0.1
    runner._rearm = threading.Event()
    runner._timed_lock = threading.Lock()
    runner._timed_pending = False
    runner._deadline = None
    runner._scheduler = None
    runner._scheduler_stop = None
    runner._passes = module.PassScheduler(tick_s, 0.1, timed=False, now=now)
    return runner


def test_a_periodic_pass_that_ends_before_its_queueing_returns_frees_the_next(
    module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run loop may end a pass before the pass thread is back from queueing it.

    The queue here runs each job as it is queued, so the whole pass, its end
    included, is over before :meth:`_queue_due_passes` returns; the next pass
    still falls due a tick after that end.
    """
    clock = _FakeTime(wall=1_760_000_000.0, steady=50.0)
    monkeypatch.setattr(module, "time", clock)
    runner = _scheduled_runner(module, 10.0, now=clock.steady)

    def run_at_once(_values: Any, *_args: Any, jobs: Any = (), **_kwargs: Any) -> None:
        for job in jobs:
            job()

    runner._enqueue = run_at_once
    clock.steady += 10.0
    runner._queue_due_passes(clock.steady)

    assert runner._surface.recorded == [None]
    assert runner._passes.periodic_running is False
    assert runner._passes.due(clock.steady + 10.0).periodic is True


def test_the_pass_thread_queues_a_periodic_pass_after_the_wall_clock_steps_back(
    module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pass thread counts the tick on a monotonic clock, not on the wall clock."""
    clock = _FakeTime(wall=1_760_000_000.0, steady=50.0)
    monkeypatch.setattr(module, "time", clock)
    runner = _scheduled_runner(module, 10.0, now=clock.steady)
    _serve_queue(runner)

    clock.steady += 10.0
    runner._queue_due_passes(clock.steady)
    _serve_queue(runner)
    assert runner._surface.recorded == [None]

    clock.wall -= 3600.0
    clock.steady += 10.0
    runner._queue_due_passes(clock.steady)
    _serve_queue(runner)
    assert runner._surface.recorded == [None, None]


def test_a_round_of_the_pass_thread_that_raises_is_logged_and_the_thread_keeps_going(
    module: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One failed round does not end the one thread that queues every periodic and timed pass."""
    monkeypatch.setattr(module, "_PASS_POLL_S", 0.05)
    runner = _scheduled_runner(module, 0.05, now=time.monotonic())
    rounds: list[float] = []
    again = threading.Event()

    def flaky(now: float, _passes: Any = None) -> float:
        rounds.append(now)
        if len(rounds) == 1:
            raise RuntimeError("a round failed")
        again.set()
        return now + 60.0

    runner._queue_due_passes = flaky
    with caplog.at_level("ERROR"):
        runner._start_ticker()
        try:
            assert again.wait(30)
            assert runner._scheduler is not None and runner._scheduler.is_alive()
        finally:
            runner._stop_ticker()

    # The failed round waited before the next: no tight loop of failures.
    assert rounds[1] - rounds[0] >= 0.04
    (line,) = [record for record in caplog.records if "a round failed" in str(record.exc_info)]
    assert line.exc_info is not None


def test_a_periodic_pass_that_cannot_be_queued_frees_the_next(module: Any) -> None:
    """A slice that never reached the queue leaves no pass under way."""
    runner = _scheduled_runner(module, 10.0, now=0.0)
    enqueue = runner._enqueue
    failures = [RuntimeError("the queue refused the slice")]

    def refusing(*args: Any, **kwargs: Any) -> None:
        if failures:
            raise failures.pop()
        enqueue(*args, **kwargs)

    runner._enqueue = refusing
    with pytest.raises(RuntimeError, match="refused"):
        runner._queue_due_passes(10.0)

    assert runner._passes.periodic_running is False
    assert runner._periodic_idle.is_set()
    assert runner.queue.empty()
    runner._queue_due_passes(time.monotonic() + 10.0)
    (job,) = runner.queue.get_nowait()["jobs"]
    assert job == runner._periodic_slice


def test_a_restart_holds_a_pass_under_way_only_while_its_slice_is_queued(module: Any) -> None:
    """The run loop can lose a dequeued item; a restart then starts with no pass under way."""
    runner = _scheduled_runner(module, 60.0, now=time.monotonic())
    assert runner._start_periodic() is True
    runner._start_ticker()
    runner._stop_ticker()
    # The slice is still queued: the pass is under way across the restart.
    assert runner._passes.periodic_running is True

    runner.queue.get_nowait()  # lost, as a run loop left by an interrupt loses it
    runner._start_ticker()
    runner._stop_ticker()

    assert runner._passes.periodic_running is False
    assert runner._periodic_idle.is_set()


def test_a_superseded_pass_thread_drives_no_scheduler_and_ends(module: Any) -> None:
    runner = _scheduled_runner(module, 0.05, now=time.monotonic())
    old = runner._passes

    runner._passes = module.PassScheduler(0.05, 0.1, timed=False, now=0.0)
    assert runner._queue_due_passes(time.monotonic() + 60.0, old) is None
    assert runner.queue.empty()

    runner._passes = old
    runner._start_ticker()
    thread = runner._scheduler
    assert thread is not None
    with runner._tick_lock:
        runner._passes = module.PassScheduler(None, 0.1, timed=False, now=0.0)
    runner._rearm.set()
    thread.join(30)
    assert not thread.is_alive()


def _failing_rounds(
    module: Any, monkeypatch: pytest.MonkeyPatch, failures: int
) -> tuple[Any, threading.Event]:
    monkeypatch.setattr(module, "_PASS_POLL_S", 0.005)
    runner = _scheduled_runner(module, 60.0, now=time.monotonic())
    rounds: list[float] = []
    recovered = threading.Event()

    def flaky(now: float, _passes: Any = None) -> float:
        rounds.append(now)
        if len(rounds) <= failures:
            raise RuntimeError("the round failed")
        recovered.set()
        return now + 60.0

    runner._queue_due_passes = flaky
    return runner, recovered


def test_a_recurring_pass_thread_failure_is_logged_once_with_its_traceback(
    module: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    runner, recovered = _failing_rounds(module, monkeypatch, failures=20)
    with caplog.at_level("INFO"):
        runner._start_ticker()
        try:
            assert recovered.wait(30)
        finally:
            runner._stop_ticker()

    failed = [record for record in caplog.records if "the round failed" in record.getMessage()]
    assert len(failed) == 1
    assert failed[0].exc_info is not None
    (back,) = [record for record in caplog.records if "succeed again" in record.getMessage()]
    assert "20" in back.getMessage()


def test_a_recurring_pass_thread_failure_is_counted_at_each_repeat_interval(
    module: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(module, "_REPEAT_LOG_S", 0.0)
    runner, recovered = _failing_rounds(module, monkeypatch, failures=3)
    with caplog.at_level("INFO"):
        runner._start_ticker()
        try:
            assert recovered.wait(30)
        finally:
            runner._stop_ticker()

    failed = [record for record in caplog.records if "the round failed" in record.getMessage()]
    assert len(failed) == 3
    assert failed[0].exc_info is not None
    assert all(record.exc_info is None for record in failed[1:])
    assert all("1 more" in record.getMessage() for record in failed[1:])
