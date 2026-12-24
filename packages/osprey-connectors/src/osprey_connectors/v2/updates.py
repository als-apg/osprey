"""The updates of a watched channel, from the thread of a client to a caller's loop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator

from typing_extensions import override

from osprey_connectors.v2.channels import Reading, Update
from osprey_connectors.v2.service import Unavailable

__all__ = ["Updates"]


class Updates(AsyncIterator[Update]):
    """The updates of one channel: put in on any thread, read on the loop that made this.

    It holds one loss and one reading that followed it, so it stays small.
    """

    def __init__(self) -> None:
        self._caller = asyncio.get_running_loop()
        self._filled = asyncio.Event()
        self._lock = threading.Lock()
        self._loss: Unavailable | None = None
        self._reading: Reading | None = None
        self._skipped = 0
        self._ended = False
        self._closed = False

    def put(self, now: Reading | Unavailable, *, ended: bool = False) -> None:
        """Add what the channel says now; ``ended`` when it is the last."""
        with self._lock:
            if self._closed:  # and the caller's loop may be closed too
                return
            self._skipped += self._reading is not None
            self._reading = None
            if isinstance(now, Reading):
                self._reading = now
            else:
                self._loss = now
            self._ended = ended
            self._caller.call_soon_threadsafe(self._filled.set)

    def close(self) -> None:
        """Take no more: the caller has left."""
        with self._lock:
            self._closed = True

    @override
    async def __anext__(self) -> Update:
        while True:
            with self._lock:
                now = self._loss or self._reading
                if now is not None:
                    if self._loss is not None:
                        self._loss = None
                    else:
                        self._reading = None
                    skipped, self._skipped = self._skipped, 0
                    return Update(now=now, skipped=skipped)
                if self._ended:
                    raise StopAsyncIteration
                self._filled.clear()
            await self._filled.wait()
