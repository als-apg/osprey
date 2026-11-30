"""Keep the garbage collector off the data a server holds for its whole life.

An interface server reads its facility's data once and keeps it: millions of
objects that never become garbage. A full collection still walks every one of
them, and it holds the interpreter while it does, so every thread of the
process, the event loop and each panel application with it, waits for seconds.

:func:`gc.freeze` moves every object alive at that moment out of the
collector's reach. :func:`freeze_long_lived` does that once start-up has read
its data. :func:`freeze_after_slow_collections` covers data read later: a full
collection that took long is logged with its length, and what survived it is
frozen, so the same objects are not walked again.

Frozen objects are still freed when their last reference goes. Only a
reference cycle among them is kept, until :func:`release_frozen` gives them
back at shutdown.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

__all__ = [
    "DEFAULT_THRESHOLD_S",
    "freeze_after_slow_collections",
    "freeze_long_lived",
    "release_frozen",
]

logger = logging.getLogger(__name__)

#: Seconds a full collection may take before its survivors are frozen. The
#: same length the event-loop watch logs a stall at.
DEFAULT_THRESHOLD_S = 0.5

#: The oldest generation: a collection of it is a full collection.
_FULL = 2


def freeze_long_lived(name: str, what: str) -> int:
    """Freeze every object alive now, so no later collection walks it.

    No collection runs first: one over a large heap is the stall this module
    exists to prevent.

    Args:
        name: The server, named in the log line.
        what: What was just read, e.g. ``"start-up data"``.

    Returns:
        How many objects are frozen in this process after the call.
    """
    gc.freeze()
    frozen = gc.get_freeze_count()
    logger.info("%s: %s kept out of garbage collection (%d objects frozen)", name, what, frozen)
    return frozen


def release_frozen() -> None:
    """Give every frozen object back to the collector, as a server does when it shuts down."""
    gc.unfreeze()


def freeze_after_slow_collections(
    name: str,
    *,
    threshold_s: float = DEFAULT_THRESHOLD_S,
    clock: Callable[[], float] = time.perf_counter,
) -> Callable[[], None]:
    """Log each full collection longer than *threshold_s* and freeze its survivors.

    Args:
        name: The server, named in each warning.
        threshold_s: Seconds a full collection may take before it counts as slow.
        clock: The clock a collection is timed with.

    Returns:
        A call that removes the watch again.
    """
    started: dict[int, float] = {}

    def on_collection(phase: str, info: dict[str, Any]) -> None:
        if info.get("generation") != _FULL:
            return
        thread = threading.get_ident()
        if phase == "start":
            started[thread] = clock()
            return
        began = started.pop(thread, None)
        if began is None:
            return
        took_s = clock() - began
        if took_s <= threshold_s:
            return
        gc.freeze()
        logger.warning(
            "%s: a full garbage collection held the interpreter for %.1f s; "
            "every thread waited that long. Its survivors are now kept out of "
            "collection (%d objects frozen)",
            name,
            took_s,
            gc.get_freeze_count(),
        )

    gc.callbacks.append(on_collection)

    def remove() -> None:
        if on_collection in gc.callbacks:
            gc.callbacks.remove(on_collection)

    return remove
