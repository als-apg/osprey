"""Whether the process that hosts panel servers is still starting.

A web terminal launches its panel servers as threads of its own process, and
each of them starts while the terminal is still starting: other servers are
being imported, sidecars are being spawned, and nothing is served yet. Work a
panel server would rather do once that is over (a first run of the health
suite, whose probes time out when they compete for the interpreter, and whose
rows describe a terminal that is not up yet) asks here.

The host calls :func:`begin` as its start-up begins and :func:`done` as it
ends. A server calls :func:`wait` and goes on when the host is ready, at once
in a process that hosts nothing. The wait is bounded: a host that never
reports the end of its start-up holds nobody for longer than
:data:`DEFAULT_BOUND_S`.
"""

from __future__ import annotations

import asyncio
import threading
import time

__all__ = ["DEFAULT_BOUND_S", "begin", "done", "in_progress", "wait"]

#: Seconds after :func:`begin` at which a start-up counts as over, reported or not.
DEFAULT_BOUND_S = 60.0

#: Seconds between two looks at the host's start-up while waiting for it.
_POLL_S = 0.1

# The monotonic time the start-up in progress is given up on; ``None`` when no
# start-up is in progress. Written on the host's thread, read on the servers'.
_until: float | None = None
_lock = threading.Lock()


def begin(bound_s: float = DEFAULT_BOUND_S) -> None:
    """Record that this process's host has begun to start.

    Args:
        bound_s: Seconds from now after which the start-up counts as over even
            if :func:`done` was never called.
    """
    global _until
    with _lock:
        _until = time.monotonic() + bound_s


def done() -> None:
    """Record that this process's host is ready."""
    global _until
    with _lock:
        _until = None


def in_progress() -> bool:
    """Whether a host of this process has begun to start and is not ready yet."""
    with _lock:
        return _until is not None and time.monotonic() < _until


async def wait() -> None:
    """Return when no host start-up is in progress; at once when none ever was."""
    while in_progress():
        await asyncio.sleep(_POLL_S)
