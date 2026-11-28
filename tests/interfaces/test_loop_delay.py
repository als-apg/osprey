"""The event-loop watch logs and counts a held loop, stays quiet otherwise, and ends when cancelled."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from contextlib import suppress

import pytest

from osprey.interfaces import _loop_delay
from osprey.interfaces._loop_delay import StallSummary, recent_stalls, watch_loop_delay
from osprey.interfaces.web_terminal import app as web_terminal_app


async def _watched(
    held_s: float, threshold_s: float, caplog: pytest.LogCaptureFixture
) -> list[str]:
    """The warnings of a watch over a loop that is held once for ``held_s``."""
    with caplog.at_level(logging.WARNING, logger=_loop_delay.__name__):
        task = asyncio.create_task(
            watch_loop_delay("hub", interval_s=0.01, threshold_s=threshold_s)
        )
        await asyncio.sleep(0.03)
        time.sleep(held_s)  # the loop is held: nothing else runs
        await asyncio.sleep(0.03)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    assert task.cancelled()
    return [record.getMessage() for record in caplog.records]


async def test_a_held_loop_is_logged_with_its_length(caplog: pytest.LogCaptureFixture) -> None:
    messages = await _watched(0.3, 0.1, caplog)

    assert messages
    assert messages[0].startswith("hub: the event loop was held for 0.")


async def test_a_delay_under_the_threshold_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    assert await _watched(0.1, 30.0, caplog) == []


@pytest.fixture
def no_kept_stalls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start from a process that has seen no stall."""
    monkeypatch.setattr(_loop_delay, "_stalls", type(_loop_delay._stalls)())


@pytest.mark.usefixtures("no_kept_stalls")
def test_without_a_running_watch_there_is_no_summary() -> None:
    assert recent_stalls() is None


@pytest.mark.usefixtures("no_kept_stalls")
async def test_a_running_watch_counts_its_stalls_and_keeps_the_longest() -> None:
    task = asyncio.create_task(watch_loop_delay("hub", interval_s=0.01, threshold_s=0.1))
    await asyncio.sleep(0.03)
    assert recent_stalls() == StallSummary(0, 0.0)

    for held_s in (0.2, 0.4):
        time.sleep(held_s)
        await asyncio.sleep(0.03)
    summary = recent_stalls()

    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

    assert summary is not None
    assert summary.total == 2
    assert 0.3 < summary.longest_s < 1.0
    assert recent_stalls() is None  # the watch ended


@pytest.mark.usefixtures("no_kept_stalls")
async def test_a_stall_older_than_the_window_is_not_counted() -> None:
    task = asyncio.create_task(watch_loop_delay("hub", interval_s=0.01, threshold_s=0.1))
    await asyncio.sleep(0.03)
    time.sleep(0.2)
    await asyncio.sleep(0.03)

    assert recent_stalls(window_s=60.0) is not None
    assert recent_stalls(window_s=60.0).total == 1  # type: ignore[union-attr]
    assert recent_stalls(window_s=0.0) == StallSummary(0, 0.0)

    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


def test_the_web_terminal_starts_the_watch_and_cancels_it() -> None:
    lifespan = inspect.getsource(web_terminal_app._create_lifespan)
    started, _, shutdown = lifespan.partition("\n        yield\n")

    assert 'asyncio.create_task(watch_loop_delay("web terminal"))' in started
    assert "loop_watch_task" in shutdown
