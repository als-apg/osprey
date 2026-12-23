"""Blocking work in a worker thread that a cancelled task waits for.

``asyncio.to_thread`` ends at a cancel while its thread runs on. The record's
loops use the backend from such threads, and the service closes the backend
once its tasks have ended, so each loop runs its work through
:func:`in_thread`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

__all__ = ["in_thread"]


async def in_thread(job: Callable[[], object]) -> None:
    """Run *job* in a worker thread; on cancel, wait for the thread first.

    Raises:
        Exception: Whatever *job* raises.
    """
    future = asyncio.get_running_loop().run_in_executor(None, job)
    try:
        await asyncio.shield(future)
    except asyncio.CancelledError:
        await asyncio.wait({future})
        raise
