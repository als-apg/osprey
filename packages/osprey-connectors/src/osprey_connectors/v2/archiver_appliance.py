"""The archive an EPICS Archiver Appliance keeps.

These points were read in its source and seen in a running 2.5.0:

- ``operator_60(PV)`` asks for bins of 60 s, counted from 1970. An operator it does
  not know is skipped, and the samples come as they are.
- ``mean_60`` gives a bin without samples the value of the bin before it.
  ``meanSample_60`` leaves the bin out. So does ``statsSample_60``, which gives the
  mean, deviation, minimum, maximum and count at once, and skips what is not a number.
- A bin is stamped at its middle, in whole seconds and half ones.
- A reply can begin with the last sample from before the period. In bins, that one
  sample is a bin of its own.
- Bins of a waveform hold its first element, and nothing says so. Bins of text are an
  empty reply.
- The first sample after a lost connection says when it was lost and regained. Zero
  is for a time it does not know, as when the appliance itself started.
- A channel that is not archived is HTTP 404, and so is a wrong address. An appliance
  that is starting is HTTP 503.
- ``areWeArchivingPV`` is no help: it leaves out the field of a name, so it says yes to
  a field that is not archived, and no to ``ca://`` names that can be read.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Annotated

from pydantic import Field
from typing_extensions import override

from osprey_connectors.v2.archive import Archive, Bin, Gap, History, Sample
from osprey_connectors.v2.http import HttpReader, HttpService, NotFound
from osprey_connectors.v2.record import ForeignRecord, FrozenTuple
from osprey_connectors.v2.service import Unavailable

__all__ = ["ArchiverAppliance"]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_SECOND = timedelta(seconds=1)
_TICK = timedelta(milliseconds=1)

#: Seconds since 1970, within the years a datetime holds.
_Seconds = Annotated[int, Field(ge=0, le=253_402_300_799)]


class _Fields(ForeignRecord):
    """What a sample says besides its value, all of it as text."""

    lost: Annotated[_Seconds | None, Field(alias="cnxlostepsecs", strict=False)] = None
    regained: Annotated[_Seconds | None, Field(alias="cnxregainedepsecs", strict=False)] = None
    changed: str | None = Field(alias="connectionChange", default=None)


class _Stamped(ForeignRecord):
    secs: _Seconds
    nanos: Annotated[int, Field(ge=0, lt=1_000_000_000)]
    severity: int
    fields: _Fields = _Fields()


class _Sample(_Stamped):
    val: int | float | str | FrozenTuple[int | float | str]


class _Bin(_Stamped):
    val: Annotated[FrozenTuple[float], Field(min_length=5, max_length=5)]


class _Samples(ForeignRecord):
    data: FrozenTuple[_Sample]


class _Bins(ForeignRecord):
    data: FrozenTuple[_Bin]


class _Version(ForeignRecord):
    version: str


class ArchiverAppliance(Archive):
    """Read an appliance's retrieval service, at the address that ends in ``/retrieval``."""

    def __init__(self, service: HttpService) -> None:
        self._http = HttpReader(service)

    @override
    async def history(
        self, channel: str, *, since: datetime, until: datetime, deadline: float
    ) -> History | None | Unavailable:
        _check(channel, since, until)
        found = await self._samples(channel, since, until, deadline)
        if found is None or isinstance(found, Unavailable):
            return found
        # A long history takes a while: the event loop gets its turns.
        return await asyncio.to_thread(_history, found, since, until)

    @override
    async def bins(
        self,
        channel: str,
        *,
        since: datetime,
        until: datetime,
        width: timedelta,
        deadline: float,
    ) -> tuple[Bin, ...] | None | Unavailable:
        _check(channel, since, until)
        seconds = width // _SECOND
        if seconds < 1 or width % _SECOND:
            raise ValueError("width must be a whole number of seconds")
        first = _EPOCH + (since - _EPOCH) // width * width
        last = _EPOCH + (until - _EPOCH) // width * width + width - _TICK
        reply, newest = await asyncio.gather(
            self._http.get(
                "data",
                "getData.json",
                params=_query(f"statsSample_{seconds}({channel})", first, last),
                reply=tuple[_Bins, ...],
                deadline=deadline,
            ),
            # Only a sample as it is shows that a channel holds text or arrays.
            self._samples(channel, last, last, deadline),
        )
        if newest is None or isinstance(newest, Unavailable):
            return newest
        if any(isinstance(sample.val, str | tuple) for sample in newest):
            return Unavailable(reason="the channel holds text or arrays, which have no bins")
        if isinstance(reply, Unavailable):
            return reply
        if len(reply) > 1:
            return _more_than_one(len(reply))
        found = [_bin(entry, seconds) for bins in reply for entry in bins.data]
        return tuple(entry for entry in found if entry.start >= first)

    @override
    async def probe(self, deadline: float) -> str | Unavailable:
        reply = await self._http.get("bpl", "getVersion", reply=_Version, deadline=deadline)
        return reply if isinstance(reply, Unavailable) else f"{reply.version} answered"

    async def _samples(
        self, channel: str, since: datetime, until: datetime, deadline: float
    ) -> tuple[_Sample, ...] | None | Unavailable:
        clock = asyncio.get_running_loop().time
        end = clock() + deadline
        reply = await self._http.get(
            "data",
            "getData.json",
            params=_query(channel, since, until),
            reply=tuple[_Samples, ...],
            deadline=deadline,
        )
        if isinstance(reply, NotFound):
            # At a wrong address there is no version either.
            version = await self.probe(end - clock())
            return version if isinstance(version, Unavailable) else None
        if isinstance(reply, Unavailable):
            return reply
        if len(reply) > 1:
            return _more_than_one(len(reply))
        return reply[0].data if reply else ()


def _check(channel: str, since: datetime, until: datetime) -> None:
    if not channel or "(" in channel:
        raise ValueError(f"{channel!r} is not a channel: the appliance reads name(...) as a sum")
    if since.utcoffset() is None or until.utcoffset() is None:
        raise ValueError("since or until states no zone")
    if until < since:
        raise ValueError("until is before since")


def _more_than_one(count: int) -> Unavailable:
    return Unavailable(reason=f"answered with {count} channels for one")


def _query(pv: str, since: datetime, until: datetime) -> dict[str, str]:
    """The period to ask for: the appliance reads milliseconds, so it is up to one longer."""
    return {"pv": pv, "from": _text(since), "to": _text(until + _TICK - _TICK / 1000)}


def _text(moment: datetime) -> str:
    text = moment.astimezone(UTC).isoformat(timespec="milliseconds")
    return text.replace("+00:00", "Z")


def _at(stamped: _Stamped) -> datetime:
    return _EPOCH + timedelta(seconds=stamped.secs, microseconds=stamped.nanos // 1000)


def _history(found: tuple[_Sample, ...], since: datetime, until: datetime) -> History:
    samples = [
        Sample(at=_at(entry), value=entry.val, severity=entry.severity, gap=_gap(entry.fields))
        for entry in found
    ]
    earlier = [sample for sample in samples if sample.at < since]
    return History(
        before=earlier[-1] if earlier else None,
        samples=tuple(sample for sample in samples if since <= sample.at <= until),
    )


def _gap(fields: _Fields) -> Gap | None:
    if fields.lost is None and fields.regained is None:
        return None
    return Gap(start=_moment(fields.lost), end=_moment(fields.regained))


def _moment(seconds: int | None) -> datetime | None:
    return _EPOCH + timedelta(seconds=seconds) if seconds else None


def _bin(entry: _Bin, seconds: int) -> Bin:
    mean, deviation, minimum, maximum, count = entry.val
    return Bin(
        start=_EPOCH + timedelta(seconds=entry.secs // seconds * seconds),
        count=int(count),
        mean=mean,
        deviation=deviation,
        minimum=minimum,
        maximum=maximum,
        severity=entry.severity,
        gap=entry.fields.changed == "true",
    )
