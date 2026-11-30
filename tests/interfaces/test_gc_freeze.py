"""Long-lived data is frozen at start-up and after a slow full collection, and only then.

The collector is process-wide and other tests of a worker freeze and collect
too, so all but one test here hand the module a collector of their own and
drive its callbacks by hand.
"""

from __future__ import annotations

import gc
import inspect
import logging
from collections.abc import Callable
from typing import Any

import pytest

from osprey.interfaces import _gc_freeze
from osprey.interfaces._gc_freeze import (
    freeze_after_slow_collections,
    freeze_long_lived,
    release_frozen,
)
from osprey.interfaces.web_terminal import app as web_terminal_app

FULL = {"generation": 2}
YOUNG = {"generation": 0}


class _Collector:
    """The part of :mod:`gc` the module uses, counting what it is asked to do."""

    def __init__(self, live: int = 1000) -> None:
        self.callbacks: list[Callable[[str, dict[str, Any]], None]] = []
        self.live = live
        self.frozen = 0
        self.freezes = 0

    def freeze(self) -> None:
        self.freezes += 1
        self.frozen += self.live
        self.live = 0

    def unfreeze(self) -> None:
        self.live += self.frozen
        self.frozen = 0

    def get_freeze_count(self) -> int:
        return self.frozen

    def collect(self, info: dict[str, Any]) -> None:
        """Run one collection as the interpreter does: every callback before and after."""
        for phase in ("start", "stop"):
            for callback in list(self.callbacks):
                callback(phase, info)


class _Clock:
    """A clock that advances ``step_s`` each time it is read."""

    def __init__(self, step_s: float) -> None:
        self._now = 0.0
        self._step_s = step_s

    def __call__(self) -> float:
        self._now += self._step_s
        return self._now


@pytest.fixture
def collector(monkeypatch: pytest.MonkeyPatch) -> _Collector:
    own = _Collector()
    monkeypatch.setattr(_gc_freeze, "gc", own)
    return own


def test_freezing_puts_live_objects_out_of_the_collectors_reach(
    collector: _Collector, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger=_gc_freeze.__name__):
        frozen = freeze_long_lived("hub", "start-up data")

    assert (frozen, collector.frozen, collector.freezes) == (1000, 1000, 1)
    assert [record.getMessage() for record in caplog.records] == [
        "hub: start-up data kept out of garbage collection (1000 objects frozen)"
    ]


def test_a_slow_full_collection_is_logged_and_its_survivors_frozen(
    collector: _Collector, caplog: pytest.LogCaptureFixture
) -> None:
    freeze_after_slow_collections("hub", threshold_s=0.5, clock=_Clock(2.0))

    with caplog.at_level(logging.WARNING, logger=_gc_freeze.__name__):
        collector.collect(FULL)

    assert collector.freezes == 1
    assert [record.getMessage() for record in caplog.records] == [
        "hub: a full garbage collection held the interpreter for 2.0 s; "
        "every thread waited that long. Its survivors are now kept out of "
        "collection (1000 objects frozen)"
    ]


def test_a_quick_full_collection_freezes_nothing(
    collector: _Collector, caplog: pytest.LogCaptureFixture
) -> None:
    freeze_after_slow_collections("hub", threshold_s=0.5, clock=_Clock(0.1))

    with caplog.at_level(logging.WARNING, logger=_gc_freeze.__name__):
        collector.collect(FULL)

    assert collector.freezes == 0
    assert caplog.records == []


def test_a_young_collection_is_not_timed(collector: _Collector) -> None:
    freeze_after_slow_collections("hub", threshold_s=0.5, clock=_Clock(2.0))

    collector.collect(YOUNG)

    assert collector.freezes == 0


def test_a_collection_whose_start_was_not_seen_is_left_alone(collector: _Collector) -> None:
    freeze_after_slow_collections("hub", threshold_s=0.5, clock=_Clock(2.0))

    collector.callbacks[0]("stop", FULL)

    assert collector.freezes == 0


def test_the_watch_is_gone_once_removed(collector: _Collector) -> None:
    remove = freeze_after_slow_collections("hub")
    assert len(collector.callbacks) == 1

    remove()
    remove()

    assert collector.callbacks == []


def test_releasing_gives_the_frozen_objects_back(collector: _Collector) -> None:
    freeze_long_lived("hub", "start-up data")

    release_frozen()

    assert (collector.frozen, collector.live) == (0, 1000)


def test_the_interpreter_calls_the_watch_on_a_full_collection() -> None:
    """The one test on the real collector: it reads the clock, and freezes nothing."""
    clock = _Clock(0.0)
    reads: list[float] = []

    def read() -> float:
        reads.append(clock())
        return reads[-1]

    remove = freeze_after_slow_collections("hub", threshold_s=30.0, clock=read)
    try:
        gc.collect()
    finally:
        remove()

    assert len(reads) >= 2


def test_the_web_terminal_freezes_its_start_up_data_before_it_is_ready() -> None:
    source = inspect.getsource(web_terminal_app._create_lifespan)

    watch = source.index("freeze_after_slow_collections(")
    warm = source.index("await _warm_simulator_view_within()")
    freeze = source.rindex("freeze_long_lived(")
    ready = source.index("_host_start.done()")
    stopped = source.index("stop_freezing()\n        release_frozen()")
    assert watch < warm < freeze < ready < source.index("\n        yield\n") < stopped
