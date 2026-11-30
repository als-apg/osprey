"""Where a knob has been: a histogram of its archived values, for the panel's knob bars.

``GET /knob-history?target=…&channels=…&days=…`` reads each channel from the
deployment's archiver through its archiver connector
(:meth:`osprey_connectors.factory.ConnectorFactory.create_archiver_connector`)
as ten-minute means over the last ``days`` days, and answers one histogram per
channel: ``min``, ``max``, ``counts`` (equal-width bins from ``min`` to
``max``) and ``samples`` (the ten-minute bins that held a value). Every bin of
time weighs the same, so the histogram says how long the channel sat where,
whatever its recording rate.

The archive is the one the deployment's ``archiver`` block names, and it holds
the history of the targets :func:`osprey_connectors.archive_targets.archive_targets`
lists. A run on any other target has no history here: the answer is
``{"available": false, "reason": …}`` and the panel draws none. An archive that
cannot be read answers the same way, with the connector's error as the reason.
A channel the archive holds nothing for is ``null``.

Reads are cached for ten minutes per target, channel and period: the panel
asks again on every reload, and a month of a channel does not change in that
time by an amount a histogram shows.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

router = APIRouter()

#: The most channels one request may name.
MAX_CHANNELS = 32
#: The longest period one request may ask for, days.
MAX_DAYS = 90
#: The width of one bin of time, milliseconds: the mean of each is one sample.
BIN_MS = 10 * 60 * 1000
#: How many value bins a histogram has, from the channel's minimum to its maximum.
VALUE_BINS = 120
#: How long one channel's histogram is served from memory, seconds.
CACHE_TTL_S = 600.0

#: Reads one period of the named channels: ``(channels, start, end) -> {channel: [means]}``.
Reader = Callable[[list[str], datetime, datetime], Awaitable[dict[str, list[float]]]]

_cache: dict[tuple[str, str, int], tuple[float, dict[str, Any] | None]] = {}
_lock = asyncio.Lock()


def _config() -> Mapping[str, Any]:
    """The rendered config, or an empty mapping when it cannot be read."""
    try:
        from osprey_connectors.workspace import load_osprey_config

        config = load_osprey_config()
    except Exception:
        return {}
    return config if isinstance(config, Mapping) else {}


def archived_targets() -> frozenset[str]:
    """The control targets whose history the deployment's archive holds."""
    from osprey_connectors.archive_targets import archive_targets

    return archive_targets(_config())


async def read_means(channels: list[str], start: datetime, end: datetime) -> dict[str, list[float]]:
    """The ten-minute means of ``channels`` from ``start`` to ``end``, per channel."""
    from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors

    register_builtin_connectors()  # idempotent; a fresh process has none registered
    connector = await ConnectorFactory.create_archiver_connector(
        dict(_config().get("archiver") or {})
    )
    try:
        frame = await connector.get_data(
            channels, start, end, precision_ms=BIN_MS, processing="mean"
        )
    finally:
        await connector.disconnect()
    means: dict[str, list[float]] = {}
    for channel, rows in frame.groupby("channel"):
        means[str(channel)] = [float(v) for v in rows["value"] if isinstance(v, int | float)]
    return means


def histogram(values: list[float]) -> dict[str, Any] | None:
    """``values`` as equal-width counts from their minimum to their maximum.

    ``None`` for no finite value. Values that are all the same are one bin.
    """
    finite = [v for v in values if v == v and abs(v) != float("inf")]
    if not finite:
        return None
    low, high = min(finite), max(finite)
    if high == low:
        return {"min": low, "max": high, "counts": [len(finite)], "samples": len(finite)}
    counts = [0] * VALUE_BINS
    scale = VALUE_BINS / (high - low)
    for value in finite:
        counts[min(VALUE_BINS - 1, int((value - low) * scale))] += 1
    return {"min": low, "max": high, "counts": counts, "samples": len(finite)}


async def histograms(
    target: str, channels: list[str], days: int, *, reader: Reader, now: float | None = None
) -> dict[str, dict[str, Any] | None]:
    """One histogram per channel, from the cache where it is fresh."""
    clock = time.monotonic() if now is None else now
    async with _lock:
        missing = [
            c
            for c in channels
            if (held := _cache.get((target, c, days))) is None or held[0] <= clock
        ]
        if missing:
            end = datetime.now(UTC)
            means = await reader(missing, end - timedelta(days=days), end)
            for channel in missing:
                _cache[(target, channel, days)] = (
                    clock + CACHE_TTL_S,
                    histogram(means.get(channel, [])),
                )
        return {c: _cache[(target, c, days)][1] for c in channels}


def clear_cache() -> None:
    """Forget every cached histogram (tests)."""
    _cache.clear()


@router.get("/knob-history")
async def knob_history(
    target: str,
    channels: list[str] = Query(min_length=1, max_length=MAX_CHANNELS),
    days: int = Query(default=30, ge=1, le=MAX_DAYS),
) -> JSONResponse:
    """The histogram of each of ``channels`` on ``target`` over the last ``days`` days."""
    if target not in archived_targets():
        reason = f"this deployment's archive holds no history of the {target!r} target"
        return JSONResponse({"available": False, "reason": reason})
    try:
        found = await histograms(target, list(dict.fromkeys(channels)), days, reader=read_means)
    except Exception as exc:
        return JSONResponse({"available": False, "reason": f"the archive could not be read: {exc}"})
    return JSONResponse(
        {"available": True, "days": days, "bin_minutes": BIN_MS // 60000, "channels": found}
    )
