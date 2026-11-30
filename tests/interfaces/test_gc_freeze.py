"""Long-lived data is frozen at start-up and after a slow full collection, and only then."""

from __future__ import annotations

import gc
import inspect
import logging
from collections.abc import Iterator

import pytest

from osprey.interfaces import _gc_freeze
from osprey.interfaces._gc_freeze import (
    freeze_after_slow_collections,
    freeze_long_lived,
    release_frozen,
)
from osprey.interfaces.web_terminal import app as web_terminal_app


@pytest.fixture(autouse=True)
def a_collector_of_its_own() -> Iterator[None]:
    """Start with nothing frozen and no other watch, and give back what a test froze.

    A server another test left running in this process keeps its own watch on
    the collector, which would freeze objects during a collection made here.
    """
    others = list(gc.callbacks)
    gc.callbacks.clear()
    gc.unfreeze()
    yield
    gc.unfreeze()
    gc.callbacks[:] = others


class _Clock:
    """A clock that advances ``step_s`` each time it is read."""

    def __init__(self, step_s: float) -> None:
        self._now = 0.0
        self._step_s = step_s

    def __call__(self) -> float:
        self._now += self._step_s
        return self._now


def test_freezing_puts_live_objects_out_of_the_collectors_reach(
    caplog: pytest.LogCaptureFixture,
) -> None:
    kept = [{"row": [index]} for index in range(1000)]

    with caplog.at_level(logging.INFO, logger=_gc_freeze.__name__):
        frozen = freeze_long_lived("hub", "start-up data")

    assert frozen >= 2 * len(kept)
    assert (
        caplog.records[0]
        .getMessage()
        .startswith("hub: start-up data kept out of garbage collection (")
    )


def test_a_slow_full_collection_is_logged_and_its_survivors_frozen(
    caplog: pytest.LogCaptureFixture,
) -> None:
    kept = [{"row": [index]} for index in range(1000)]
    remove = freeze_after_slow_collections("hub", threshold_s=0.5, clock=_Clock(2.0))
    try:
        with caplog.at_level(logging.WARNING, logger=_gc_freeze.__name__):
            gc.collect()
    finally:
        remove()

    assert gc.get_freeze_count() >= 2 * len(kept)
    assert [record.getMessage()[:62] for record in caplog.records] == [
        "hub: a full garbage collection held the interpreter for 2.0 s;"
    ]


def test_a_quick_full_collection_freezes_nothing(caplog: pytest.LogCaptureFixture) -> None:
    remove = freeze_after_slow_collections("hub", threshold_s=0.5, clock=_Clock(0.1))
    try:
        with caplog.at_level(logging.WARNING, logger=_gc_freeze.__name__):
            gc.collect()
    finally:
        remove()

    assert gc.get_freeze_count() == 0
    assert caplog.records == []


def test_a_young_collection_is_not_timed() -> None:
    remove = freeze_after_slow_collections("hub", threshold_s=0.5, clock=_Clock(2.0))
    try:
        gc.collect(0)
    finally:
        remove()

    assert gc.get_freeze_count() == 0


def test_the_watch_is_gone_once_removed() -> None:
    remove = freeze_after_slow_collections("hub")
    assert len(gc.callbacks) == 1

    remove()
    remove()

    assert gc.callbacks == []


def test_the_web_terminal_freezes_its_start_up_data_before_it_is_ready() -> None:
    source = inspect.getsource(web_terminal_app._create_lifespan)

    watch = source.index("freeze_after_slow_collections(")
    warm = source.index("await _warm_simulator_view_within()")
    freeze = source.rindex("freeze_long_lived(")
    ready = source.index("_host_start.done()")
    stopped = source.index("stop_freezing()\n        release_frozen()")
    assert watch < warm < freeze < ready < source.index("\n        yield\n") < stopped


def test_releasing_gives_the_frozen_objects_back() -> None:
    freeze_long_lived("hub", "start-up data")
    assert gc.get_freeze_count() > 0

    release_frozen()

    assert gc.get_freeze_count() == 0
