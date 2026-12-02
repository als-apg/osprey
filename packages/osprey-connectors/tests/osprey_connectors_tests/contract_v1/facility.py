# ruff: noqa: ARG002 - each method's signature is the public base's (or client library's), which fixes parameters a fake does not read
"""What a facility writes against the V1 extension points: one class per public base.

Each class subclasses a public base and implements only its public abstract
methods (no ``_``-prefixed member is defined or overridden), holding its data in
plain attributes so a test can see what reached it. They live in one module so
the factory can name them by dotted path, as a facility's own package would be
named in its ``config.yml``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from osprey_connectors.alarm_log import AlarmHistoryRow, AlarmLog
from osprey_connectors.alarm_state import (
    AlarmConfigRecord,
    AlarmState,
    AlarmStateRecord,
    AlarmStateRow,
    AlarmStates,
)
from osprey_connectors.archiver import ArchiverConnector, ArchiverMetadata
from osprey_connectors.control_system import (
    ChannelMetadata,
    ChannelValue,
    ChannelWriteResult,
    ControlSystemConnector,
    WriteOutcome,
    values_match,
)
from osprey_connectors.directory import (
    ChannelDirectory,
    DirectoryPage,
    DirectoryQuery,
    DirectoryRecord,
    DirectoryRow,
)
from osprey_connectors.put_log import PutLog, PutRow
from osprey_connectors.service_answers import BackendSpec, HistoryPage, Outcome, Unavailable

# -- control system ----------------------------------------------------------------

FIRST = "CV1:MAG:A:SP"
SECOND = "CV1:MAG:B:SP"
CLAMPED = "CV1:MAG:CLAMPED:SP"
CLAMP = 5.0

#: Not a channel: reading it answers the ``timeout`` each write was given, in order.
WRITE_TIMEOUTS = "CV1:FACILITY:WRITE_TIMEOUTS"


class FacilityConnector(ControlSystemConnector):
    """A facility's own control-system connector, implementing only the public abstract methods.

    It holds one value per channel; a write stores the value (``CLAMPED`` stores
    at most :data:`CLAMP`) and records the put with the ``confirm`` it was given
    (and, in :attr:`timeouts`, the ``timeout``), so a test sees exactly which
    writes reached the connector past the base class's guard, and with what. A
    read of :data:`WRITE_TIMEOUTS` answers :attr:`timeouts`, for a test that
    sees the connector only across a process boundary.
    """

    def __init__(self) -> None:
        self.held: dict[str, Any] = {FIRST: 1.0, SECOND: 2.0, CLAMPED: 0.0}
        self.puts: list[tuple[str, Any, bool | None]] = []
        self.timeouts: list[float | None] = []
        self.connected_with: dict[str, Any] | None = None

    async def connect(self, config: dict[str, Any]) -> None:
        self.connected_with = config

    async def disconnect(self) -> None:
        self.connected_with = None

    async def read_channel(
        self, channel_address: str, timeout: float | None = None
    ) -> ChannelValue:
        if channel_address == WRITE_TIMEOUTS:
            return ChannelValue(value=list(self.timeouts), timestamp=datetime.now(UTC))
        return ChannelValue(value=self.held[channel_address], timestamp=datetime.now(UTC))

    async def write_channel(
        self,
        channel_address: str,
        value: Any,
        timeout: float | None = None,
        confirm: bool | None = None,
    ) -> ChannelWriteResult:
        self.puts.append((channel_address, value, confirm))
        self.timeouts.append(timeout)
        self.held[channel_address] = min(value, CLAMP) if channel_address == CLAMPED else value
        if confirm is False:
            return ChannelWriteResult(channel_address, value, WriteOutcome.UNREQUESTED)
        observed = self.held[channel_address]
        matched = values_match(value, observed)
        return ChannelWriteResult(
            channel_address,
            value,
            WriteOutcome.CONFIRMED if matched else WriteOutcome.MISMATCH,
            observed_value=observed,
        )

    async def read_multiple_channels(
        self, channel_addresses: list[str], timeout: float | None = None
    ) -> dict[str, ChannelValue]:
        return {address: await self.read_channel(address) for address in channel_addresses}

    async def subscribe(
        self,
        channel_address: str,
        callback: Callable[[ChannelValue], None],
        *,
        on_connection: Callable[[bool], None] | None = None,
    ) -> str:
        return channel_address

    async def unsubscribe(self, subscription_id: str) -> None:
        pass

    async def get_metadata(self, channel_address: str) -> ChannelMetadata:
        return ChannelMetadata(units="A")

    async def validate_channel(self, channel_address: str) -> bool:
        return channel_address in self.held


# -- archiver ------------------------------------------------------------------------

#: The samples the facility archiver holds: channel -> [(UTC timestamp, value)].
SAMPLES: dict[str, list[tuple[datetime, float]]] = {
    "CV1:BEAM:CURRENT": [
        (datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC), 500.0),
        (datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC), 499.5),
        (datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC), 499.0),
    ],
    "CV1:BEAM:LIFETIME": [(datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC), 8.5)],
}


class FacilityArchiver(ArchiverConnector):
    """A facility's own archiver, serving :data:`SAMPLES` raw."""

    def __init__(self) -> None:
        self.settings: dict[str, Any] | None = None

    async def connect(self, config: dict[str, Any]) -> None:
        self.settings = config

    async def disconnect(self) -> None:
        self.settings = None

    async def get_data(
        self,
        channels: list[str],
        start_date: datetime,
        end_date: datetime,
        precision_ms: int = 1000,
        timeout: int | None = None,
        processing: str = "raw",
    ) -> pd.DataFrame:
        if processing != "raw":
            raise ValueError(f"processing {processing!r} is not served here")
        rows = [
            {"timestamp": at, "channel": channel, "value": value}
            for channel in sorted(channels)
            for at, value in SAMPLES.get(channel, [])
            if start_date <= at <= end_date
        ]
        frame = pd.DataFrame(rows, columns=["timestamp", "channel", "value"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame["value"] = frame["value"].astype("float64")
        return frame

    async def get_metadata(self, channel: str) -> ArchiverMetadata:
        samples = SAMPLES.get(channel)
        if not samples:
            return ArchiverMetadata(channel=channel, is_archived=False)
        return ArchiverMetadata(
            channel=channel,
            is_archived=True,
            archival_start=samples[0][0],
            archival_end=samples[-1][0],
            sampling_period=1.0,
        )

    async def check_availability(self, channels: list[str]) -> dict[str, bool | None]:
        if self.settings is None:
            raise RuntimeError("not connected")
        return {channel: channel in SAMPLES for channel in channels}


# -- channel directory ------------------------------------------------------------------

#: The rows the facility directory lists.
DIRECTORY_ROWS: tuple[DirectoryRow, ...] = (
    DirectoryRow(name="CV1:MAG:A:SP", status="Active", server="ioc-mag", channel_type="ao"),
    DirectoryRow(name="CV1:MAG:B:SP", status="Active", server="ioc-mag", channel_type="ao"),
    DirectoryRow(name="CV1:BEAM:CURRENT", status="Inactive", server="ioc-diag", channel_type="ai"),
)


def matching_rows(query: DirectoryQuery) -> list[DirectoryRow]:
    """The rows of :data:`DIRECTORY_ROWS` *query* matches, in order."""
    return [
        row
        for row in DIRECTORY_ROWS
        if query.words.upper() in row.name
        and (query.status is None or row.status == query.status)
        and (not query.server or row.server in query.server)
    ]


class FacilityDirectory(ChannelDirectory):
    """A facility's own channel directory over :data:`DIRECTORY_ROWS`; records every deadline."""

    def __init__(
        self, spec: BackendSpec, *, project_dir: Path | None = None, **seams: object
    ) -> None:
        super().__init__(spec, project_dir=project_dir, **seams)
        self.deadlines: list[float] = []

    async def search(self, query: DirectoryQuery, deadline: float) -> DirectoryPage:
        self.deadlines.append(deadline)
        rows = matching_rows(query)
        start = query.page * query.page_size
        return DirectoryPage(
            outcome=Outcome.FOUND if rows else Outcome.NO_MATCH,
            searched=query.words,
            request=query.words,
            source=self.source,
            total=len(rows),
            rows=rows[start : start + query.page_size],
        )

    async def count(self, query: DirectoryQuery, deadline: float) -> int | Unavailable:
        self.deadlines.append(deadline)
        return len(matching_rows(query))

    async def describe(
        self, name: str, deadline: float
    ) -> DirectoryRecord | Literal[Outcome.NOT_LISTED] | Unavailable:
        self.deadlines.append(deadline)
        for row in DIRECTORY_ROWS:
            if row.name == name:
                return DirectoryRecord(row=row, properties={"server": row.server or ""})
        return Outcome.NOT_LISTED

    async def property_names(self, deadline: float) -> list[str] | Unavailable:
        return ["server"]

    async def property_values(
        self, name: str, prefix: str | None, deadline: float
    ) -> list[str] | Unavailable:
        if name != "server":
            return Unavailable(f"no property {name!r}")
        values = sorted({row.server for row in DIRECTORY_ROWS if row.server})
        return [value for value in values if prefix is None or value.startswith(prefix)]

    async def probe(self, deadline: float) -> str | Unavailable:
        return f"{len(DIRECTORY_ROWS)} channels listed"


# -- alarm state, alarm log, put log ------------------------------------------------------


#: The alarm states the facility feed holds once started.
ALARM_ROWS: tuple[AlarmStateRow, ...] = (
    AlarmStateRow(
        channel="CV1:BEAM:CURRENT",
        path="/CV1/Beam",
        state=AlarmStateRecord(severity="MAJOR", status="LOLO", latched=True),
    ),
    AlarmStateRow(
        channel="CV1:MAG:A:SP", path="/CV1/Magnets", state=AlarmStateRecord(severity="OK")
    ),
)


class FacilityAlarmState(AlarmState):
    """A facility's own live alarm feed: unavailable until started, then two channels."""

    started = False

    async def start(self) -> None:
        self.started = True

    async def aclose(self) -> None:
        self.started = False

    async def state_for(
        self, channel: str, deadline: float
    ) -> AlarmStateRecord | Unavailable | None:
        if not self.started:
            return Unavailable("alarm feed still loading")
        for row in ALARM_ROWS:
            if row.channel == channel:
                return row.state
        return None

    async def states(self, deadline: float) -> AlarmStates | Unavailable:
        if not self.started:
            return Unavailable("alarm feed still loading")
        return AlarmStates(rows=ALARM_ROWS, stale=False, last_contact="2026-01-01T00:00:00Z")

    async def config_for(self, channel: str, deadline: float) -> AlarmConfigRecord | Unavailable:
        if not self.started:
            return Unavailable("alarm feed still loading")
        for row in ALARM_ROWS:
            if row.channel == channel:
                return AlarmConfigRecord(in_tree="yes", path=row.path, enabled=True, latching=True)
        return AlarmConfigRecord(in_tree="no")

    async def probe(self, deadline: float) -> str | Unavailable:
        return "feed answering" if self.started else Unavailable("not started")


#: The alarm events and puts the facility logs hold, newest first.
ALARM_EVENTS: tuple[AlarmHistoryRow, ...] = (
    AlarmHistoryRow(time="2026-01-01T00:00:02Z", severity="MAJOR", status="LOLO"),
    AlarmHistoryRow(time="2026-01-01T00:00:01Z", severity="MINOR", status="LOW"),
    AlarmHistoryRow(time="2026-01-01T00:00:00Z", kind="config", message="latching on"),
)
PUTS: tuple[PutRow, ...] = (
    PutRow(at="2026-01-01T00:00:02Z", channel="CV1:MAG:A:SP", old=1.0, new=2.0, user="op"),
    PutRow(at="2026-01-01T00:00:01Z", channel="CV1:MAG:A:SP", field=".HIHI", old=5, new=6),
)


def _page(source: Any, rows: Sequence[Any], since: datetime | None, limit: int) -> HistoryPage[Any]:
    """Rows newest first, cut at *limit*; *since* is not applied by these fakes."""
    del since
    return HistoryPage(
        outcome=Outcome.FOUND if rows else Outcome.NO_MATCH,
        source=source,
        rows=list(rows[:limit]),
        truncated=len(rows) > limit,
    )


class FacilityAlarmLog(AlarmLog):
    """A facility's own alarm logger over :data:`ALARM_EVENTS`, for ``CV1:BEAM:CURRENT``."""

    async def history(
        self, channel: str, since: datetime | None, limit: int, deadline: float
    ) -> HistoryPage[AlarmHistoryRow]:
        rows = ALARM_EVENTS if channel == "CV1:BEAM:CURRENT" else ()
        return _page(self.source, rows, since, limit)

    async def config_for(self, channel: str, deadline: float) -> AlarmConfigRecord | Unavailable:
        return AlarmConfigRecord(in_tree="unknown")

    async def probe(self, deadline: float) -> str | Unavailable:
        return Unavailable("the logger is down for maintenance")


class FacilityPutLog(PutLog):
    """A facility's own put log over :data:`PUTS`, for ``CV1:MAG:A:SP``."""

    async def history(
        self, channel: str, since: datetime | None, limit: int, deadline: float
    ) -> HistoryPage[PutRow]:
        rows = PUTS if channel == "CV1:MAG:A:SP" else ()
        return _page(self.source, rows, since, limit)

    async def probe(self, deadline: float) -> str | Unavailable:
        return "put log answering"


# -- signatures ----------------------------------------------------------------------


def signature_of(function: Callable[..., object]) -> list[tuple[str, str, object]]:
    """Each parameter of *function* as ``(name, kind, default)``: what a V1 caller relies on.

    A parameter with no default reads ``"-"``, so a default added or removed shows.
    """
    import inspect

    return [
        (
            parameter.name,
            parameter.kind.name,
            "-" if parameter.default is inspect.Parameter.empty else parameter.default,
        )
        for parameter in inspect.signature(function).parameters.values()
    ]
