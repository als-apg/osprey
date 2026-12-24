"""``osprey_connectors.v2.updates``: from a client's thread to a caller's loop."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from osprey_connectors.v2.channels import Reading, Update
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.updates import Updates

LOST = Unavailable(reason="lost")


def _reading(value: int) -> Reading:
    at = datetime(2026, 12, 23, tzinfo=UTC)
    return Reading(at=at, value=value, severity=0, alarm="NO_ALARM")


async def test_the_newest_reading_is_given_with_how_many_it_replaced():
    updates = Updates()
    for value in (1, 2, 3):
        updates.put(_reading(value))
    assert await anext(updates) == Update(now=_reading(3), skipped=2)
    updates.put(_reading(4))
    assert await anext(updates) == Update(now=_reading(4), skipped=0)


async def test_a_loss_comes_before_the_reading_that_followed_it():
    updates = Updates()
    for now in (_reading(1), LOST, _reading(2), _reading(3)):
        updates.put(now)
    assert await anext(updates) == Update(now=LOST, skipped=2)
    assert await anext(updates) == Update(now=_reading(3), skipped=0)


async def test_the_last_update_is_given_and_then_it_ends():
    updates = Updates()
    updates.put(LOST, ended=True)
    assert [update async for update in updates] == [Update(now=LOST, skipped=0)]


async def test_a_waiting_reader_is_woken_from_another_thread():
    updates = Updates()
    waiting = asyncio.create_task(anext(updates))
    await asyncio.sleep(0)
    await asyncio.to_thread(updates.put, _reading(1))
    assert (await asyncio.wait_for(waiting, 5)).now == _reading(1)


def test_what_comes_after_the_reader_left_is_dropped():
    async def leave() -> Updates:
        updates = Updates()
        updates.close()
        return updates

    asyncio.run(leave()).put(_reading(1))  # its loop is closed, and nothing is raised
