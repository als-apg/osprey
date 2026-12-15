"""A panel server learns from the process whether its host is still starting."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest

from osprey.interfaces import _host_start


@pytest.fixture(autouse=True)
def _no_host_starting() -> Iterator[None]:
    _host_start.done()
    yield
    _host_start.done()


def test_a_process_that_hosts_nothing_is_not_starting() -> None:
    assert _host_start.in_progress() is False


def test_a_start_up_is_in_progress_from_begin_to_done() -> None:
    _host_start.begin()
    assert _host_start.in_progress() is True

    _host_start.done()
    assert _host_start.in_progress() is False


def test_a_start_up_never_reported_done_ends_at_its_bound() -> None:
    _host_start.begin(bound_s=0.0)

    assert _host_start.in_progress() is False


async def test_wait_returns_at_once_without_a_host() -> None:
    await asyncio.wait_for(_host_start.wait(), timeout=0.05)


async def test_wait_returns_when_the_host_is_ready() -> None:
    _host_start.begin()
    waiter = asyncio.create_task(_host_start.wait())
    await asyncio.sleep(0.15)
    assert not waiter.done()

    _host_start.done()

    await asyncio.wait_for(waiter, timeout=1.0)


async def test_wait_returns_at_the_bound_of_a_start_up_never_reported_done() -> None:
    _host_start.begin(bound_s=0.15)

    await asyncio.wait_for(_host_start.wait(), timeout=1.0)
