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
cannot be read answers the same way, with the connector's error as the reason
and ``"retry": true``: the read may pass the next time (a first read of a cold
archive can pass the archive's own time limit), so the panel asks again.
A channel the archive holds nothing for is ``null``.

Reads are cached for ten minutes per target, channel and period: the panel
asks again on every reload, and a month of a channel does not change in that
time by an amount a histogram shows.

The EPICS appliance and DOOCS connectors fetch the channels of one query one
after the other, so each channel is its own query here, at most
:data:`READS_AT_ONCE` at a time over one connector. A channel another request
is already reading is not read twice: the second request waits for that read,
and a request that goes away does not cancel a read someone else waits for.

At start-up the app runs :func:`warm` once, in a task of its own: it asks the
optimizer service for the current job and the newest stored run, and reads the
setpoint channel of each of their knobs, a stored run's as the run itself
recorded them, into the cache (at most
:data:`WARM_CHANNELS`, within :data:`WARM_TIMEOUT_S`), so the first run page
opened finds its history there. A service or an archive that cannot be read
ends the warm-up with one log line, and nothing is retried. Nothing is read
again before it expires either: the panel keeps what it read for as long as
the page is open, so a refresh would only serve a later reload, at the price
of reading the archive while nobody looks.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from osprey.interfaces.optimizer_web.read_proxy import segment

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

router = APIRouter()

#: The most channels one request may name.
MAX_CHANNELS = 32
#: The longest period one request may ask for, days.
MAX_DAYS = 90
#: The period a request names when it names none, days: the panel's own.
DEFAULT_DAYS = 30
#: The width of one bin of time, milliseconds: the mean of each is one sample.
BIN_MS = 10 * 60 * 1000
#: How many value bins a histogram has, from the channel's minimum to its maximum.
VALUE_BINS = 120
#: How long one channel's histogram is served from memory, seconds.
CACHE_TTL_S = 600.0
#: How many channels one read asks the archive for at a time.
READS_AT_ONCE = 4
#: The most channels the start-up warm-up reads.
WARM_CHANNELS = MAX_CHANNELS
#: How long the start-up warm-up may take, seconds, its service reads included.
WARM_TIMEOUT_S = 60.0

#: Reads one period of the named channels: ``(channels, start, end) -> {channel: [means]}``.
Reader = Callable[[list[str], datetime, datetime], Awaitable[dict[str, list[float]]]]

#: One channel's histogram, as :func:`histogram` draws it; ``None`` for no value.
Histogram = dict[str, Any] | None
_Key = tuple[str, str, int]
_Read = asyncio.Task[dict[str, Histogram]]

_cache: dict[_Key, tuple[float, Histogram]] = {}
#: The read in flight for each target, channel and period, shared by every request.
_reads: dict[_Key, _Read] = {}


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


def _means(frame: pd.DataFrame) -> dict[str, list[float]]:
    """The numeric values of a connector's long frame, per channel."""
    return {
        str(channel): [float(v) for v in rows["value"] if isinstance(v, int | float)]
        for channel, rows in frame.groupby("channel")
    }


async def read_means(channels: list[str], start: datetime, end: datetime) -> dict[str, list[float]]:
    """The ten-minute means of ``channels`` from ``start`` to ``end``, per channel.

    One connector serves the read, and each channel is its own query, at most
    :data:`READS_AT_ONCE` at a time. The first query that fails stops the
    others, and its error is raised.
    """
    from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors

    register_builtin_connectors()  # idempotent; a fresh process has none registered
    connector = await ConnectorFactory.create_archiver_connector(
        dict(_config().get("archiver") or {})
    )
    gate = asyncio.Semaphore(READS_AT_ONCE)

    async def one(channel: str) -> dict[str, list[float]]:
        async with gate:
            frame = await connector.get_data(
                [channel], start, end, precision_ms=BIN_MS, processing="mean"
            )
        return _means(frame)

    queries = [asyncio.create_task(one(channel)) for channel in channels]
    try:
        found = await asyncio.gather(*queries)
    finally:
        for query in queries:
            query.cancel()
        await asyncio.gather(*queries, return_exceptions=True)
        await connector.disconnect()
    return {channel: values for read in found for channel, values in read.items()}


def histogram(values: list[float]) -> Histogram:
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


async def _read(
    target: str, channels: list[str], days: int, reader: Reader, clock: float
) -> dict[str, Histogram]:
    """Read ``channels`` over the last ``days`` days and keep their histograms."""
    end = datetime.now(UTC)
    means = await reader(channels, end - timedelta(days=days), end)
    found = {channel: histogram(means.get(channel, [])) for channel in channels}
    for channel, drawn in found.items():
        _cache[(target, channel, days)] = (clock + CACHE_TTL_S, drawn)
    return found


def _settled(keys: list[_Key], read: _Read) -> None:
    """Forget a finished read; its failure reaches whoever waited for it."""
    for key in keys:
        if _reads.get(key) is read:
            del _reads[key]
    if not read.cancelled():
        read.exception()  # retrieved, so a read nobody waits for any more logs nothing


async def histograms(
    target: str, channels: list[str], days: int, *, reader: Reader, now: float | None = None
) -> dict[str, Histogram]:
    """One histogram per channel, from the cache where it is fresh.

    A channel already being read is waited for, not read again. The others are
    read together in a task of their own, so a request that goes away leaves
    the read to whoever else waits for it, and its answer to the cache.
    """
    clock = time.monotonic() if now is None else now
    found: dict[str, Histogram] = {}
    waits: dict[str, _Read] = {}
    missing: list[str] = []
    for channel in dict.fromkeys(channels):
        key = (target, channel, days)
        held = _cache.get(key)
        if held is not None and held[0] > clock:
            found[channel] = held[1]
        elif (flight := _reads.get(key)) is not None:
            waits[channel] = flight
        else:
            missing.append(channel)
    if missing:
        read = asyncio.create_task(_read(target, missing, days, reader, clock))
        keys = [(target, channel, days) for channel in missing]
        _reads.update(dict.fromkeys(keys, read))
        read.add_done_callback(partial(_settled, keys))
        waits.update(dict.fromkeys(missing, read))
    for channel, flight in waits.items():
        found[channel] = (await asyncio.shield(flight))[channel]
    return {channel: found[channel] for channel in channels}


def clear_cache() -> None:
    """Forget every cached histogram and every read in flight (tests)."""
    _cache.clear()
    _reads.clear()


async def _json(client: httpx.AsyncClient, url: str) -> Any:
    """The service's JSON answer at ``url``; ``None`` for one it does not have.

    Raises:
        httpx.HTTPError: The service could not be reached, or failed (5xx).
    """
    response = await client.get(url)
    if response.is_server_error:
        response.raise_for_status()
    return response.json() if response.is_success else None


async def _runs(
    client: httpx.AsyncClient, service: str
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """The config and the knobs' channels of the current job and of the newest stored run.

    Those the service has, and only while it says which channels they are.
    """
    runs: list[tuple[Any, Mapping[str, Any] | None]] = []
    current = await _json(client, f"{service}/jobs/current")
    job = current.get("job_id") if isinstance(current, Mapping) else None
    if isinstance(job, str) and job:
        config = await _json(client, f"{service}/jobs/{segment(job)}/config")
        runs.append((config, await _channels_of_draft(client, service, config)))
    # The service lists its stored runs newest first.
    stored = await _json(client, f"{service}/results")
    newest = stored[0] if isinstance(stored, list) and stored else None
    if isinstance(newest, Mapping):
        env, stamp = newest.get("environment"), newest.get("timestamp")
        if isinstance(env, str) and isinstance(stamp, str):
            run = await _json(client, f"{service}/results/{segment(env)}/{segment(stamp)}")
            if isinstance(run, Mapping):
                # What the run wrote, whatever its environment's name means by now.
                runs.append((run.get("config"), run.get("channels")))
    return [
        (config, channels)
        for config, channels in runs
        if isinstance(config, Mapping) and isinstance(channels, Mapping)
    ]


async def _channels_of_draft(
    client: httpx.AsyncClient, service: str, config: Any
) -> Mapping[str, Any] | None:
    """The channel of each knob of the environment *config* was made from, while it is served.

    ``None`` once its name is another environment's or its content changed. A
    plugin states no revision, so for one only the id is compared.
    """
    name = config.get("environment_name") if isinstance(config, Mapping) else None
    if not isinstance(name, str) or not name:
        return None
    details = await _json(client, f"{service}/environments/{segment(name)}")
    variables = details.get("variables") if isinstance(details, Mapping) else None
    if not isinstance(variables, Mapping) or details.get("id") != config.get("environment_id"):
        return None
    if details.get("revision") not in (None, config.get("environment_revision")):
        return None
    return {
        knob: meta.get("setpoint_pv") for knob, meta in variables.items() if isinstance(meta, dict)
    }


async def _knob_channels(
    client: httpx.AsyncClient, service: str, targets: frozenset[str]
) -> dict[str, list[str]]:
    """The channel of each knob of :func:`_runs` on ``targets``, by target.

    A config that names no variables tunes every variable of its environment.
    At most :data:`WARM_CHANNELS` in all.
    """
    wanted: dict[str, dict[str, None]] = {}
    room = WARM_CHANNELS
    for config, of_knob in await _runs(client, service):
        target = config.get("control_target")
        if target not in targets:
            continue
        knobs = config.get("variables") or list(of_knob)
        channels = wanted.setdefault(target, {})
        for knob in knobs if isinstance(knobs, list) else []:
            channel = of_knob.get(knob)
            if room and isinstance(channel, str) and channel and channel not in channels:
                channels[channel] = None
                room -= 1
    return {target: list(channels) for target, channels in wanted.items() if channels}


def _said(exc: BaseException) -> str:
    """An error in words, its type's name when it has none."""
    return str(exc) or type(exc).__name__


async def warm(client: httpx.AsyncClient, service: str) -> None:
    """Read the knobs of the runs the panel opens first into the cache, once.

    Those runs are the current job and the newest stored run, each on a target
    the archive holds, read through ``client`` from the optimizer at
    ``service``. Ends with one log line: what it read, or why it read nothing.
    """
    targets = archived_targets()
    if not targets:
        return
    began = time.monotonic()
    try:
        async with asyncio.timeout(WARM_TIMEOUT_S):
            try:
                wanted = await _knob_channels(client, service.rstrip("/"), targets)
            except Exception as exc:
                logger.info(
                    "Knob history not warmed: the optimizer service could not be read: %s",
                    _said(exc),
                )
                return
            try:
                for target, channels in wanted.items():
                    # A few at a time, so a request for some of them waits for
                    # one round of reads at most, not for all of them.
                    for at in range(0, len(channels), READS_AT_ONCE):
                        part = channels[at : at + READS_AT_ONCE]
                        await histograms(target, part, DEFAULT_DAYS, reader=read_means)
            except Exception as exc:
                logger.warning(
                    "Knob history not warmed: the archive could not be read: %s", _said(exc)
                )
                return
    except TimeoutError:
        logger.info("Knob history not warmed: it took longer than %.0f s", WARM_TIMEOUT_S)
        return
    if wanted:
        logger.info(
            "Knob history warmed: %d channels in %.1f s",
            sum(len(channels) for channels in wanted.values()),
            time.monotonic() - began,
        )


async def stop(warming: asyncio.Task[None]) -> None:
    """Cancel the warm-up and every read still in flight, and wait for them to end.

    For the app's shutdown, when no request waits for a read any more.
    """
    pending: set[asyncio.Task[Any]] = {warming, *_reads.values()}
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


@router.get("/knob-history")
async def knob_history(
    target: str,
    channels: list[str] = Query(min_length=1, max_length=MAX_CHANNELS),
    days: int = Query(default=DEFAULT_DAYS, ge=1, le=MAX_DAYS),
) -> JSONResponse:
    """The histogram of each of ``channels`` on ``target`` over the last ``days`` days."""
    if target not in archived_targets():
        reason = f"this deployment's archive holds no history of the {target!r} target"
        return JSONResponse({"available": False, "reason": reason})
    try:
        found = await histograms(target, list(dict.fromkeys(channels)), days, reader=read_means)
    except Exception as exc:
        reason = f"the archive could not be read: {exc}"
        return JSONResponse({"available": False, "reason": reason, "retry": True})
    return JSONResponse(
        {"available": True, "days": days, "bin_minutes": BIN_MS // 60000, "channels": found}
    )
