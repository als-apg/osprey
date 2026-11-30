"""A watch on an event loop: it says so when something held the loop.

Every request of an interface server, and of each panel application served on a
thread of the same process, waits while one piece of work holds the event loop
or the interpreter. :func:`watch_loop_delay` sleeps a fixed step and measures
how late it woke; a wake later than the threshold is logged as a warning with
the delay, so a stall that users feel as a frozen page has a line in the log
with its time and its length.

Each stall is also kept in this process, and :func:`recent_stalls` counts the
ones of the last hour, so the health report of the same process can show them.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import NamedTuple

__all__ = [
    "DEFAULT_INTERVAL_S",
    "DEFAULT_THRESHOLD_S",
    "DEFAULT_WINDOW_S",
    "StallSummary",
    "recent_stalls",
    "watch_loop_delay",
]

logger = logging.getLogger(__name__)

#: Seconds between two wakes of the watch.
DEFAULT_INTERVAL_S = 0.5
#: Seconds a wake may be late before it is logged.
DEFAULT_THRESHOLD_S = 0.5
#: Seconds back that :func:`recent_stalls` counts.
DEFAULT_WINDOW_S = 3600.0

#: Stalls kept per process. A loop held without pause for the whole window
#: yields fewer entries than this at the default interval and threshold.
_KEPT_STALLS = 4096


class StallSummary(NamedTuple):
    """The stalls the watches of this process saw in a window.

    Attributes:
        total: How many stalls.
        longest_s: Length of the longest one in seconds, ``0.0`` when none.
    """

    total: int
    longest_s: float


# (monotonic time the stall ended, its length). Written on the watched loop's
# thread, read from whichever thread asks, hence the lock.
_stalls: deque[tuple[float, float]] = deque(maxlen=_KEPT_STALLS)
_running_watches = 0
_lock = threading.Lock()


def recent_stalls(window_s: float = DEFAULT_WINDOW_S) -> StallSummary | None:
    """Summarise the stalls of the last *window_s* seconds in this process.

    Args:
        window_s: Seconds back from now that count.

    Returns:
        The summary, or ``None`` when no watch is running in this process, so
        "nothing stalled" and "nothing was watching" stay apart.
    """
    since = time.monotonic() - window_s
    with _lock:
        if not _running_watches:
            return None
        lengths = [length for ended, length in _stalls if ended >= since]
    return StallSummary(len(lengths), max(lengths, default=0.0))


async def watch_loop_delay(
    name: str,
    *,
    interval_s: float = DEFAULT_INTERVAL_S,
    threshold_s: float = DEFAULT_THRESHOLD_S,
    clock: Callable[[], float] | None = None,
) -> None:
    """Log a warning each time the running loop woke this task late; runs until cancelled.

    Args:
        name: The server the loop belongs to, named in each warning.
        interval_s: Seconds slept between two measurements.
        threshold_s: Seconds a wake may be late before it is logged.
        clock: The monotonic clock read; the running loop's when ``None``.
    """
    global _running_watches
    now = clock or asyncio.get_running_loop().time
    with _lock:
        _running_watches += 1
    try:
        while True:
            due = now() + interval_s
            await asyncio.sleep(interval_s)
            late_s = now() - due
            if late_s > threshold_s:
                with _lock:
                    _stalls.append((time.monotonic(), late_s))
                logger.warning(
                    "%s: the event loop was held for %.1f s; every request waited that long",
                    name,
                    late_s,
                )
    finally:
        with _lock:
            _running_watches -= 1
