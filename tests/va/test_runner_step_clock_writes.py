"""The runner counts client puts for a step clock that counts writes.

While the active scenarios have the step clock count writes, the runner counts
every client put that reaches its run loop, as the put's pass starts and
whether the model then takes the write or refuses it. When the count moves
the step, the runner reads every served name at the new step and posts what
changed before it runs the put's pass, so a put completes with every reading
of its step posted, and no periodic pass moves the step after it.

The tests drive a hand-made model, whose readings read the step, through the
runner's own cycle with the base class's posting step recorded, so they need
the serving package but no transport.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from osprey.services.virtual_accelerator.serving.step_clock import PASSES, PASSES_EPOCH_S, StepClock
from tests.va import test_model_runner_periodic as periodic
from tests.va.test_step_clock import _Sets

READINGS = periodic.READINGS
SETTING = periodic.SETTING
OTHER = "ZZ:SP2"
# Every test records the base class's posts in place of a transport.
pytestmark = pytest.mark.usefixtures("posts")


class _Model(periodic._Model):
    """The periodic tests' model with a second setting; a reading reads the clock's step."""

    def __init__(self, clock: StepClock) -> None:
        super().__init__()
        self.supported_variables[OTHER] = SimpleNamespace(read_only=False)
        self.values[OTHER] = 0.0
        self.clock = clock
        self.refused: set[str] = set()

    def get(self, names: list[str]) -> dict[str, Any]:
        self.values.update(dict.fromkeys(READINGS, float(self.clock.step)))
        return super().get(names)

    def set(self, values: dict[str, Any]) -> None:
        if self.refused.intersection(values):
            raise ValueError("the write was refused")
        super().set(values)

    def gets(self) -> list[list[str]]:
        return [names for kind, names in self.log if kind == "get"]


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The runner module, with a slice of the periodic tests' size."""
    _, runner_module = periodic._serving()
    monkeypatch.setattr(runner_module, "POST_SLICE", periodic.SLICE)
    return runner_module


@pytest.fixture
def posts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every base-class post's values."""
    Runner, _ = periodic._serving()
    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        Runner, "_post_outputs", lambda _self, out_values, _ts: recorded.append(dict(out_values))
    )
    return recorded


@pytest.fixture
def stamps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The time stamp of every base-class post."""
    Runner, _ = periodic._serving()
    recorded: list[float] = []
    monkeypatch.setattr(Runner, "_post_outputs", lambda _self, _values, ts: recorded.append(ts))
    return recorded


def _clock(per_step: int | None) -> StepClock:
    clock = StepClock()
    clock.select(PASSES, writes_per_step=per_step)
    return clock


def _runner(module: Any, clock: StepClock) -> tuple[Any, _Model]:
    model = _Model(clock)
    runner = periodic._runner(module, model)
    runner._step_clock = clock
    runner._setting_records = {SETTING: frozenset({SETTING}), OTHER: frozenset({OTHER})}
    runner._served[OTHER] = 0.0
    return runner, model


def _put(runner: Any, value: float, name: str = SETTING) -> list[tuple[str | None, int, set[Any]]]:
    """Queue one client put; at its completion: the verdict, the step, the readings a client holds."""
    seen: list[tuple[str | None, int, set[Any]]] = []

    def done(error: str | None) -> None:
        held = {runner._served[reading] for reading in READINGS}
        seen.append((error, runner._step_clock.step, held))

    runner._enqueue({name: {"value": value, "ts": 1.0}}, done=done)
    return seen


def _periodic_pass(runner: Any) -> None:
    assert runner._start_periodic() is True
    periodic._serve_queue(runner)


def _held(runner: Any) -> set[Any]:
    return {runner._served[reading] for reading in READINGS}


@pytest.mark.parametrize("per_step", [1, 2, 3])
def test_the_step_is_a_function_of_the_puts_served(module: Any, per_step: int) -> None:
    clock = _clock(per_step)
    runner, _ = _runner(module, clock)

    for count in range(1, 8):
        seen = _put(runner, float(count))
        periodic._serve_queue(runner)

        # The put completes with its step counted and every reading of it posted.
        assert seen == [(None, count // per_step, {float(count // per_step)})]
        assert clock.writes == count


def test_every_reading_between_two_puts_is_of_one_step(module: Any, posts: list[Any]) -> None:
    clock = _clock(1)
    runner, _ = _runner(module, clock)
    _put(runner, 1.0)
    periodic._serve_queue(runner)
    assert _held(runner) == {1.0}
    posted = len(posts)

    for _ in range(3):
        _periodic_pass(runner)

    # The passes read the step the put left and post nothing a client holds already.
    assert clock.step == 1
    assert _held(runner) == {1.0}
    assert all(not post for post in posts[posted:])


def test_a_periodic_pass_does_not_move_a_clock_that_counts_writes(module: Any) -> None:
    clock = _clock(2)
    runner, _ = _runner(module, clock)

    for _ in range(4):
        _periodic_pass(runner)

    assert (clock.passes, clock.writes, clock.step) == (0, 0, 0)
    assert clock() == PASSES_EPOCH_S


def test_a_put_the_model_refuses_is_counted(module: Any) -> None:
    clock = _clock(1)
    runner, model = _runner(module, clock)
    model.refused = {SETTING}

    seen = _put(runner, 1.0)
    periodic._serve_queue(runner)

    # Refused, and still the client's first write: the step is one and posted.
    assert len(seen) == 1
    error, step, held = seen[0]
    assert error is not None and "refused" in error
    assert (step, held) == (1, {1.0})
    assert model.values[SETTING] == 0.0


def test_puts_taken_into_one_pass_are_each_counted_once(module: Any) -> None:
    clock = _clock(1)
    runner, model = _runner(module, clock)

    first = _put(runner, 1.0)
    second = _put(runner, 2.0, OTHER)
    periodic._serve_queue(runner)

    assert [kind for kind, _ in model.log].count("set") == 1
    assert first == second == [(None, 2, {2.0})]
    assert clock.writes == 2


def test_a_merged_pass_that_fails_counts_its_puts_once(module: Any) -> None:
    clock = _clock(1)
    runner, model = _runner(module, clock)
    model.refused = {OTHER}

    first = _put(runner, 1.0)
    second = _put(runner, 2.0, OTHER)
    periodic._serve_queue(runner)

    # Served again one cycle each after the merged pass failed; counted twice in all.
    assert clock.writes == 2
    assert [(error is None, step, held) for error, step, held in first] == [(True, 2, {2.0})]
    assert [(error is None, step, held) for error, step, held in second] == [(False, 2, {2.0})]


def test_a_put_that_moves_the_step_reads_every_served_name_before_its_pass(module: Any) -> None:
    clock = _clock(2)
    runner, model = _runner(module, clock)

    _put(runner, 1.0)
    periodic._serve_queue(runner)
    # No new step: the put's own narrowed readback and nothing else.
    assert model.gets() == [[SETTING], [SETTING]]

    model.log.clear()
    _put(runner, 2.0)
    periodic._serve_queue(runner)
    assert model.log[0] == ("get", [*READINGS, SETTING, OTHER])
    assert model.log[1:] == [("get", [SETTING]), ("set", {SETTING: 2.0}), ("get", [SETTING])]


def test_a_put_on_a_clock_that_counts_ticks_runs_its_pass_alone(module: Any) -> None:
    clock = _clock(None)
    runner, model = _runner(module, clock)

    seen = _put(runner, 1.0)
    periodic._serve_queue(runner)

    assert model.log == [("get", [SETTING]), ("set", {SETTING: 1.0}), ("get", [SETTING])]
    assert [(error, step) for error, step, _ in seen] == [(None, 0)]
    assert clock.writes == 0


def test_a_read_of_the_new_step_that_fails_is_recorded_and_the_put_still_served(
    module: Any,
) -> None:
    clock = _clock(1)
    runner, model = _runner(module, clock)
    model.failing = {READINGS[0]}

    seen = _put(runner, 1.0)
    periodic._serve_queue(runner)

    assert [(error, step) for error, step, _ in seen] == [(None, 1)]
    assert runner._surface.recorded == ["the read failed", None]
    assert model.values[SETTING] == 1.0


def test_a_change_of_the_active_set_starts_the_count_at_zero(module: Any) -> None:
    sets = _Sets("written")
    clock = StepClock()
    clock.follow(sets, [{"name": "written", "clock": PASSES, "writes_per_step": 1}, {"name": "b"}])
    runner, _ = _runner(module, clock)
    for value in (1.0, 2.0, 3.0):
        _put(runner, value)
        periodic._serve_queue(runner)
    assert clock.step == 3

    sets.active = ["written", "b"]
    seen = _put(runner, 4.0)
    periodic._serve_queue(runner)

    assert seen == [(None, 1, {1.0})]


def test_a_post_carries_the_instant_of_the_step_the_puts_counted(
    module: Any, stamps: list[float]
) -> None:
    clock = _clock(1)
    runner, _ = _runner(module, clock)

    _put(runner, 1.0)
    periodic._serve_queue(runner)
    _periodic_pass(runner)

    assert stamps and set(stamps) == {PASSES_EPOCH_S + 1.0}
