"""
EPICS Archiver Appliance connector using direct HTTP calls.

Provides interface to EPICS Archiver Appliance for historical data retrieval.
Refactored from existing archiver integration code.

Samples are read through the appliance's retrieval servlet. What the appliance
holds (whether it archives a channel, whether it still reaches it, the list of
its channels) is a question for its management interface, which the connector
asks only when ``management_url`` names it.
"""

from __future__ import annotations

import asyncio
import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, TypeGuard

from typing_extensions import override

from osprey_connectors.archiver._base import ArchiveExtent, ArchiverConnector, ArchiverMetadata
from osprey_connectors.archiver._timerange import (
    SampleSeries,
    long_frame,
    reject_non_numeric,
    resolve_processing,
    utc_window,
)
from osprey_connectors.connection import read_connection_settings, urllib_opener
from osprey_connectors.errors import ConnectorUnavailableError
from osprey_connectors.logger import get_logger

if TYPE_CHECKING:
    import pandas as pd

logger = get_logger("epics_archiver_connector")

#: The fields of one sample in a ``getData.json`` reply.
_SAMPLE_FIELDS = ("secs", "nanos", "val")

#: The settings key that names the appliance's management interface.
_MANAGEMENT_KEY = "archiver.settings.management_url"

#: Why nothing about the appliance's holdings is known without that key.
_NOT_ASKED = (
    "the EPICS Archiver Appliance connector does not ask the appliance whether this "
    f"channel is archived: `{_MANAGEMENT_KEY}` names no management interface"
)

#: The appliance's ``status`` words for a channel it holds: it records the
#: channel, or holds its history while recording is paused.
_HELD_STATUSES = frozenset({"Being archived", "Paused"})

#: The appliance's ``status`` word for a channel it holds no record of.
_NOT_HELD_STATUS = "Not being archived"

#: How the appliance renders an instant, as in ``Sep/08/2026 19:19:17 -07:00``.
_APPLIANCE_TIME = "%b/%d/%Y %H:%M:%S %z"

#: The most channel names one ``getPVStatus`` request carries.
_STATUS_BATCH = 100


def _is_json_array(value: object) -> TypeGuard[list[object]]:
    """Whether a decoded JSON value is an array."""
    return isinstance(value, list)


def _is_json_object(value: object) -> TypeGuard[dict[str, object]]:
    """Whether a decoded JSON value is an object; JSON object keys are strings."""
    return isinstance(value, dict)


def _is_json_number(value: object) -> TypeGuard[int | float]:
    """Whether a decoded JSON value is a number; JSON ``true``/``false`` is not."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _data_points(payload: object, pv: str) -> list[dict[str, object]]:
    """The samples of a ``getData.json`` reply, ``[]`` for an empty one.

    The appliance answers ``[{"meta": {...}, "data": [{"secs", "nanos", "val"}, ...]}]``;
    an empty reply is ``[]`` or a series whose ``data`` is empty.

    Raises:
        ValueError: If the reply is not of that shape, naming the PV.
    """
    if not payload:
        return []
    if not _is_json_array(payload) or not _is_json_object(series := payload[0]):
        raise ValueError(f"Unexpected archiver reply for {pv}: not a list of series objects")
    data_points = series.get("data", [])
    if not data_points:
        return []
    if not _is_json_array(data_points):
        raise ValueError(f"Unexpected archiver reply for {pv}: `data` is not a list")
    samples = [dp for dp in data_points if _is_json_object(dp)]
    if len(samples) != len(data_points):
        raise ValueError(f"Unexpected archiver reply for {pv}: a sample is not an object")
    return samples


def _status_rows(payload: object) -> dict[str, dict[str, object]]:
    """The rows of a ``getPVStatus`` reply, by the channel name each answers for.

    The appliance answers one object per channel asked, every value a string:
    ``pvName`` and ``status`` always, and ``connectionState``, ``lastEvent`` and
    ``samplingPeriod`` among others for a channel it holds.

    Raises:
        ValueError: If the reply is not a list of such objects.
    """
    if not _is_json_array(payload):
        raise ValueError("Unexpected archiver reply to getPVStatus: not a list of rows")
    rows: dict[str, dict[str, object]] = {}
    for row in payload:
        if _is_json_object(row) and isinstance(name := row.get("pvName"), str):
            rows[name] = row
    return rows


def _instance_rows(payload: object) -> list[dict[str, object]]:
    """The instances of a ``getInstanceMetrics`` reply, reduced to what they say of themselves.

    The appliance answers one object per instance of the cluster, every value a
    string and every count thousands-separated: ``instance``, ``status``
    (``Working`` for one that records), ``pvCount`` and ``connectedPVCount``
    among others. A count that is absent or not a number is ``None``.

    Raises:
        ValueError: If the reply is not a non-empty list of such objects.
    """
    if not _is_json_array(payload) or not payload or not all(map(_is_json_object, payload)):
        raise ValueError("Unexpected archiver reply to getInstanceMetrics: not a list of instances")
    return [
        {
            "instance": str(row.get("instance", "")),
            "status": str(row.get("status", "")),
            "channels": _count(row.get("pvCount")),
            "connected": _count(row.get("connectedPVCount")),
        }
        for row in payload
        if _is_json_object(row)
    ]


def _count(value: object) -> int | None:
    """A count as the appliance renders it (``"74,816"``); ``None`` when it is not one."""
    if _is_json_number(value):
        return int(value)
    if not isinstance(value, str):
        return None
    digits = value.replace(",", "").strip()
    return int(digits) if digits.isdigit() else None


def _is_held(row: Mapping[str, object] | None) -> bool | None:
    """Whether the appliance holds the channel of *row*; ``None`` when it does not say.

    A paused channel is held: its history is in the store. A channel the
    appliance is still setting up answers ``None``.
    """
    status = row.get("status") if row is not None else None
    if status in _HELD_STATUSES:
        return True
    return False if status == _NOT_HELD_STATUS else None


def _appliance_time(value: object) -> datetime | None:
    """An instant as the appliance renders it; ``None`` for ``Never`` or another spelling."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, _APPLIANCE_TIME)
    except ValueError:
        return None


def _sampling_period(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _status_words(row: Mapping[str, object]) -> str:
    """The appliance's own status of a channel, and whether it reaches the channel now."""
    words = f"appliance status: {row.get('status')}"
    connected = row.get("connectionState")
    if connected == "true":
        return f"{words}; the appliance is connected to the channel"
    if connected == "false":
        return f"{words}; the appliance is not connected to the channel"
    return words


class EPICSArchiverConnector(ArchiverConnector):
    """
    EPICS Archiver Appliance connector using direct HTTP calls.

    Provides access to historical PV data from EPICS Archiver Appliance
    via direct HTTP requests using Python stdlib.

    The appliance serves its retrieval servlet at ``/retrieval``; a facility
    that fronts the appliance with a reverse proxy may publish it under another
    prefix, named by ``retrieval_path``.

    The appliance's management interface answers what the retrieval servlet
    cannot: whether a channel is archived, and which channels the appliance
    holds. It listens on its own port, so it is named whole by
    ``management_url``; without the key those answers are "unknown".

    Example:
        >>> config = {
        >>>     'url': 'https://archiver.example.org:8443',
        >>>     'timeout_s': 60,
        >>>     'retrieval_path': '/retrieval',  # the default; a proxy may rename it
        >>>     'management_url': 'https://archiver.example.org:17665/mgmt/bpl',
        >>> }
        >>> connector = EPICSArchiverConnector()
        >>> await connector.connect(config)
        >>> df = await connector.get_data(
        >>>     channels=['BEAM:CURRENT'],
        >>>     start_date=datetime(2024, 1, 1),
        >>>     end_date=datetime(2024, 1, 2)
        >>> )
    """

    #: Where a bare Archiver Appliance mounts its retrieval servlet.
    DEFAULT_RETRIEVAL_PATH = "/retrieval"

    def __init__(self) -> None:
        self._connected = False
        self._url: str | None = None
        self._retrieval_path = self.DEFAULT_RETRIEVAL_PATH
        self._management_url: str | None = None
        self._opener: urllib.request.OpenerDirector | None = None
        # The login's key and variable name, for messages; never the secret.
        self._login_key: str | None = None
        self._login_env: str | None = None

    @override
    async def connect(self, config: Mapping[str, object]) -> None:
        """
        Initialize archiver connection.

        Args:
            config: Configuration with keys:
                - url: Archiver URL (required)
                - timeout_s: Default timeout in seconds (default: 60)
                - retrieval_path: Prefix under which the appliance's retrieval
                  servlet is reached (default: ``/retrieval``). Set it when a
                  reverse proxy in front of the appliance publishes the servlet
                  under another name.
                - management_url: The appliance's management URL, the
                  ``mgmtURL`` it reports (``http://host:17665/mgmt/bpl`` on a
                  bare appliance). Optional: with it the connector asks the
                  appliance whether a channel is archived and which channels it
                  holds; without it those answers are unknown.
                - auth: The login a proxy in front of the appliance asks for:
                  ``token_env`` (sent as a bearer token), or ``username`` and
                  ``password_env`` (sent as HTTP Basic). The secret is read from
                  the named environment variable here, at connect, and is sent
                  only to the origin of ``url``: the management interface gets
                  it when a proxy serves both under that origin, and not on a
                  port of its own.
                - tls: ``ca_bundle``, the absolute path of the CA file the
                  appliance's certificate is checked against.

        Raises:
            ValueError: If URL is not provided, or the block breaks the shape
            ConnectionError: If the variable a login names is unset
        """
        settings = read_connection_settings(config, where="archiver.settings")
        if not settings.url:
            raise ValueError("archiver URL is required for EPICS archiver")

        self._url = settings.url.rstrip("/")
        self._timeout = settings.timeout_or(60)
        retrieval_path = config.get("retrieval_path") or self.DEFAULT_RETRIEVAL_PATH
        if not isinstance(retrieval_path, str):
            raise ValueError("`archiver.settings.retrieval_path` must be a string")
        self._retrieval_path = "/" + retrieval_path.strip("/")
        self._management_url = _read_management_url(config.get("management_url"))
        self._opener = urllib_opener(settings)
        if settings.login is not None:
            self._login_key = settings.login.env_key
            (self._login_env,) = settings.login.env_names
        self._connected = True

        logger.debug(
            f"EPICS Archiver connector initialized: {self._url} (retrieval at {self._retrieval_path})"
        )

    @override
    async def disconnect(self) -> None:
        """Cleanup archiver connection."""
        self._url = None
        self._management_url = None
        self._opener = None
        self._login_key = None
        self._login_env = None
        self._connected = False
        logger.debug("EPICS Archiver connector disconnected")

    def _fetch_single_pv(self, pv: str, start_str: str, end_str: str) -> SampleSeries:
        """
        Fetch archived data for a single PV via direct HTTP.

        Args:
            pv: PV name (may include processing operators, e.g. mean_60(SR:DCCT))
            start_str: ISO 8601 UTC start time string
            end_str: ISO 8601 UTC end time string

        Returns:
            pd.Series with DatetimeIndex; empty Series if no data

        Raises:
            ValueError: If PV has array-valued samples (waveform PV), or a
                sample lacks a numeric ``secs``, ``nanos`` or a ``val``
            ConnectorUnavailableError: If the HTTP request fails
        """
        import pandas as pd

        params = urllib.parse.urlencode(
            {"pv": pv, "from": start_str, "to": end_str, "fetchLatestMetadata": "true"}
        )
        payload = self._get_json(
            f"{self._url}{self._retrieval_path}/data/getData.json?{params}", self._url
        )

        # Empty response: [] or [{"meta": ..., "data": []}]
        data_points = _data_points(payload, pv)
        if not data_points:
            return pd.Series(dtype=float, name=pv)

        # Check for waveform PV (array-valued val)
        if isinstance(data_points[0].get("val"), list):
            raise ValueError(f"Waveform PVs not supported: {pv}")
        if any(field not in dp for dp in data_points for field in _SAMPLE_FIELDS):
            raise ValueError(
                f"Unexpected archiver reply for {pv}: a sample lacks secs, nanos or val"
            )

        secs: list[float] = []
        nanos: list[float] = []
        for dp in data_points:
            sec, nano = dp["secs"], dp["nanos"]
            if not _is_json_number(sec) or not _is_json_number(nano):
                raise ValueError(
                    f"Unexpected archiver reply for {pv}: a sample's secs or nanos is not a number"
                )
            secs.append(sec)
            nanos.append(nano)
        timestamps = pd.to_datetime(secs, unit="s", utc=True) + pd.to_timedelta(nanos, unit="ns")
        values = [dp["val"] for dp in data_points]

        return pd.Series(values, index=timestamps, name=pv)

    def _get_json(self, url: str, base: str | None) -> object:
        """GET *url* and decode its JSON body; *base* names the service in an error.

        Every request this connector makes goes through the opener built at
        connect, which carries the login and the CA.

        Raises:
            RuntimeError: If the archiver is not connected.
            ConnectorUnavailableError: If the request fails.
        """
        opener = self._opener
        if opener is None:
            raise RuntimeError("Archiver not connected")
        req = urllib.request.Request(url, method="GET")
        try:
            with opener.open(req, timeout=self._timeout) as resp:
                payload: object = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise ConnectorUnavailableError(self._refused_login_message(e.code, base)) from e
            raise ConnectorUnavailableError(f"Cannot connect to archiver at {base}: {e}") from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, ssl.SSLCertVerificationError):
                raise ConnectorUnavailableError(
                    f"The archiver at {base} presented a certificate this process does "
                    "not trust: name its CA in `archiver.settings.tls.ca_bundle`, or add it "
                    "to the image with `images.site_ca`."
                ) from e
            raise ConnectorUnavailableError(f"Cannot connect to archiver at {base}: {e}") from e
        return payload

    def _refused_login_message(self, code: int, base: str | None) -> str:
        """Name the login the appliance refused, or the keys that would supply one."""
        if self._login_key is not None:
            return (
                f"The archiver at {base} refused the login from "
                f"`archiver.settings.auth.{self._login_key}` (HTTP {code}). "
                f"Check the credential in {self._login_env}."
            )
        return (
            f"The archiver at {base} asks for a login (HTTP {code}) and "
            "`archiver.settings.auth` names none: set `auth.token_env`, or "
            "`auth.username` and `auth.password_env`."
        )

    def _management(self, route: str, **params: str) -> object:
        """One read of the appliance's management interface: *route* with *params*."""
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        return self._get_json(f"{self._management_url}/{route}{query}", self._management_url)

    def _pv_status(self, channels: list[str]) -> dict[str, dict[str, object]]:
        """The appliance's ``getPVStatus`` rows for *channels*, by channel name."""
        rows: dict[str, dict[str, object]] = {}
        for start in range(0, len(channels), _STATUS_BATCH):
            batch = channels[start : start + _STATUS_BATCH]
            rows.update(_status_rows(self._management("getPVStatus", pv=",".join(batch))))
        return rows

    @override
    async def get_data(
        self,
        channels: list[str],
        start_date: datetime,
        end_date: datetime,
        precision_ms: int = 1000,
        timeout: float | None = None,
        processing: str = "raw",
    ) -> pd.DataFrame:
        """
        Retrieve historical data from EPICS archiver.

        Args:
            channels: Channel addresses to retrieve (EPICS PV names)
            start_date: Start of time range
            end_date: End of time range
            precision_ms: Bin width in milliseconds, applied server-side. Must
                be a whole number of seconds (the Archiver Appliance's operator
                syntax takes seconds); a finer width is rejected rather than
                rounded. ``<= 0`` means full resolution.
            timeout: Optional timeout in seconds
            processing: Aggregation applied within each precision_ms bin, pushed
                down to the appliance. One of "raw", "mean", "min", "max",
                "median", "std", "count". Anything else raises ValueError.

        Returns:
            The canonical long frame — see :meth:`ArchiverConnector.get_data`.

        Raises:
            RuntimeError: If archiver not connected
            TimeoutError: If operation times out
            ConnectorUnavailableError: If archiver cannot be reached
            ValueError: If data format is unexpected; if ``precision_ms`` is
                positive but not a multiple of 1000; or if a non-raw
                ``processing`` mode is requested for a channel whose values are
                non-numeric
        """
        timeout = timeout if timeout is not None else self._timeout

        if not self._connected:
            raise RuntimeError("Archiver not connected")

        # The retrieval API's ".000Z" wire format is UTC: convert the bounds
        # rather than relabel them.
        start_utc, end_utc = utc_window(start_date, end_date)
        start_str = start_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        end_str = end_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")

        resolved = resolve_processing(processing, precision_ms, start_utc)

        # A bin width was asked for but the appliance cannot express it. Reject
        # rather than fall through to the bare PV name, which would answer an
        # aggregate query with full-resolution samples.
        if precision_ms > 0 and resolved.epics_operator is None:
            raise ValueError(
                f"precision_ms={precision_ms} is not a whole number of seconds. The EPICS "
                "Archiver Appliance bins server-side in whole seconds only, so this bin "
                "width cannot be requested from it. Use a multiple of 1000, or "
                "precision_ms<=0 with processing='raw' for full resolution."
            )

        # A None operator here can only mean full resolution.
        operator = resolved.epics_operator

        def fetch_all() -> dict[str, SampleSeries]:
            return {
                pv: self._fetch_single_pv(
                    f"{operator}({pv})" if operator else pv, start_str, end_str
                )
                for pv in channels
            }

        try:
            series_dict = await asyncio.wait_for(asyncio.to_thread(fetch_all), timeout=timeout)

            # The appliance already binned server-side, so aggregate_series is
            # skipped — but its non-numeric check must run here: the appliance
            # answers an aggregate query on a string-valued PV with the raw
            # values, which would otherwise be handed back labelled as means.
            for s in series_dict.values():
                reject_non_numeric(s, resolved)

            data = long_frame(series_dict)

            logger.debug(f"Retrieved archiver data: {len(data)} rows across {len(channels)} PVs")
            return data

        except TimeoutError as e:
            raise TimeoutError(f"Archiver request timed out after {timeout}s") from e
        except ConnectionRefusedError as e:
            raise ConnectorUnavailableError(
                "Cannot connect to the archiver. "
                "Please check connectivity and SSH tunnels (if required)."
            ) from e
        except Exception as e:
            error_msg = str(e).lower()
            if "connection" in error_msg:
                raise ConnectorUnavailableError(
                    f"Network connectivity issue with archiver: {e}"
                ) from e
            raise

    @override
    async def get_metadata(self, channel: str) -> ArchiverMetadata:
        """
        Get archiving metadata for a channel.

        With ``management_url`` set, the appliance's management interface is
        asked for the channel's status. ``is_archived`` is ``True`` for a
        channel the appliance holds (it records the channel, or holds its
        history while recording is paused), ``False`` for one it holds no
        record of, and ``None`` while the appliance is still setting the
        channel up. ``archival_end`` is the last event the appliance saw,
        ``sampling_period`` the channel's period in seconds, and
        ``description`` the appliance's own status word and whether it is
        connected to the channel now. A channel that is archived and not
        connected is one the appliance had and lost, which is evidence about
        the channel, not about the archive. ``archival_start`` is not asked.

        Without ``management_url`` the appliance is not asked, so it cannot say
        whether the channel is archived: ``is_archived`` is ``None``.

        Args:
            channel: Channel address (EPICS PV name)

        Returns:
            ArchiverMetadata; with ``is_archived=None``, the reason is in
            ``description``

        Raises:
            RuntimeError: If the archiver is not connected
            TimeoutError: If the appliance does not answer in time
            ConnectorUnavailableError: If the management interface cannot be reached
            ValueError: If its reply is not of the expected shape
        """
        if self._management_url is None:
            return ArchiverMetadata(channel=channel, is_archived=None, description=_NOT_ASKED)
        if not self._connected:
            raise RuntimeError("Archiver not connected")
        try:
            rows = await asyncio.wait_for(
                asyncio.to_thread(self._pv_status, [channel]), timeout=self._timeout
            )
        except TimeoutError as e:
            raise TimeoutError(f"Archiver request timed out after {self._timeout}s") from e
        row = rows.get(channel)
        if row is None:
            return ArchiverMetadata(
                channel=channel,
                is_archived=None,
                description="the appliance's management interface gave no status for this channel",
            )
        return ArchiverMetadata(
            channel=channel,
            is_archived=_is_held(row),
            archival_end=_appliance_time(row.get("lastEvent")),
            sampling_period=_sampling_period(row.get("samplingPeriod")),
            description=_status_words(row),
        )

    @override
    async def check_availability(self, channels: list[str]) -> dict[str, bool | None]:
        """
        Check which PVs are archived.

        With ``management_url`` set, the appliance is asked for the status of
        every channel, up to 100 names per request: ``True`` for a channel it
        holds, ``False`` for one it holds no record of. A channel it gives no
        clear answer for, and every channel when the management interface does
        not answer, is ``None``. Without ``management_url`` the appliance is
        not asked, so every channel answers ``None`` (unknown).

        Args:
            channels: Channel addresses to check (EPICS PV names)

        Returns:
            Dictionary mapping every channel address to its availability

        Raises:
            RuntimeError: If the archiver is not connected.
        """
        if not self._connected:
            raise RuntimeError("Archiver not connected")
        unknown = dict[str, bool | None].fromkeys(channels, None)
        if self._management_url is None or not channels:
            return unknown
        try:
            rows = await asyncio.wait_for(
                asyncio.to_thread(self._pv_status, list(channels)), timeout=self._timeout
            )
        except Exception as e:
            logger.warning(f"Error checking channel availability: {type(e).__name__}")
            return unknown
        return {channel: _is_held(rows.get(channel)) for channel in channels}

    @override
    async def store_extent(self) -> ArchiveExtent:
        """The channels the appliance holds.

        With ``management_url`` set, ``channels`` is every channel name of the
        appliance's ``getAllPVs`` listing: the channels it records and those
        whose recording is paused. The listing is one request for the whole
        set, which is as large as the appliance's channel count. ``oldest`` and
        ``newest`` stay ``None``: the appliance keeps no single oldest or
        newest sample to report. Without ``management_url`` every part is
        unknown.

        Returns:
            The extent; ``channels`` is ``None``, with a ``reason``, when the
            appliance is not asked or does not answer.

        Raises:
            RuntimeError: If the archiver is not connected
        """
        if not self._connected:
            raise RuntimeError("Archiver not connected")
        if self._management_url is None:
            return ArchiveExtent(reason=f"`{_MANAGEMENT_KEY}` names no management interface to ask")
        try:
            payload = await asyncio.wait_for(
                asyncio.to_thread(self._management, "getAllPVs", limit="-1"),
                timeout=self._timeout,
            )
        except Exception as e:
            logger.warning(f"Error listing the appliance's channels: {type(e).__name__}")
            return ArchiveExtent(
                reason=f"the appliance's management interface did not answer ({type(e).__name__})"
            )
        if not _is_json_array(payload):
            return ArchiveExtent(reason="unexpected reply to getAllPVs: not a list of names")
        return ArchiveExtent(channels=frozenset(name for name in payload if isinstance(name, str)))

    async def instance_status(self, timeout: float | None = None) -> list[dict[str, object]]:
        """What each instance of the appliance says of itself, for a health check.

        One request to the management interface, ``getInstanceMetrics``, which
        the appliance answers from memory. Each instance is a mapping with
        ``instance`` (its name), ``status`` (``Working`` for one that records),
        and ``channels`` and ``connected``, the number of channels it holds and
        of those it is connected to (``None`` when the appliance gives no
        number).

        Args:
            timeout: Seconds to wait for the answer; the connector's own
                ``timeout`` when ``None``.

        Returns:
            The instances, one per member of the appliance's cluster.

        Raises:
            RuntimeError: If the archiver is not connected, or
                ``management_url`` names no management interface
            TimeoutError: If the management interface does not answer in time
            ConnectorUnavailableError: If it cannot be reached or refuses the login
            ValueError: If its reply is not of the expected shape
        """
        if not self._connected:
            raise RuntimeError("Archiver not connected")
        if self._management_url is None:
            raise RuntimeError(f"`{_MANAGEMENT_KEY}` names no management interface to ask")
        wait = self._timeout if timeout is None else timeout
        try:
            payload = await asyncio.wait_for(
                asyncio.to_thread(self._management, "getInstanceMetrics"), timeout=wait
            )
        except TimeoutError as e:
            raise TimeoutError(f"Archiver request timed out after {wait}s") from e
        return _instance_rows(payload)


def _read_management_url(value: object) -> str | None:
    """The management URL without its trailing slash; ``None`` when the key is unset.

    Raises:
        ValueError: If the value is not an http or https url.
    """
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or urllib.parse.urlsplit(value).scheme.lower() not in ("http", "https")
        or not urllib.parse.urlsplit(value).netloc
    ):
        raise ValueError(f"`{_MANAGEMENT_KEY}` must be an http or https url")
    return value.rstrip("/")
