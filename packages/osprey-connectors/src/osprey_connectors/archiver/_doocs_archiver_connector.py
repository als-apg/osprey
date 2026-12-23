"""
DOOCS local history connector using doocs4py.

Provides interface to the DOOCS local histories.

Author: Frank Mayet (DESY, MXL)
Date: 2026-07-01
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Protocol, TypedDict

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from osprey_connectors._contract_types import ContractAny
from osprey_connectors.archiver._base import ArchiverConnector, ArchiverMetadata
from osprey_connectors.archiver._timerange import (
    aggregate_long_frame,
    resolve_processing,
    utc_window,
)
from osprey_connectors.connection import read_connection_settings
from osprey_connectors.logger import get_logger

if TYPE_CHECKING:
    import pandas as pd

logger = get_logger("doocs_archiver_connector")


class _HistoryReply(Protocol):
    """What ``doocs4py.get`` answers for a ``.HIST`` address."""

    @property
    def value(self) -> Sequence[Sequence[float]]:
        """The archived entries, each ``(time, _, _, value)``, oldest first."""
        ...


class _Doocs4pyTypes(Protocol):
    """The ``doocs4py.types`` the connector builds a history request from."""

    def TTII(self, start: float, stop: float, mode: int, flags: int, /) -> object: ...


class _Doocs4py(Protocol):
    """The surface of :mod:`doocs4py` the connector calls; doocs4py ships no types."""

    __version__: str
    types: _Doocs4pyTypes

    def names(self, pattern: str) -> Sequence[Sequence[str]]: ...

    def Address(self, address: str) -> object: ...

    def get(self, address: object, request: object, /) -> _HistoryReply: ...


class _History(TypedDict):
    """One property's history: parallel arrays of UNIX timestamps and values."""

    time: npt.NDArray[np.float64]
    data: npt.NDArray[np.float64]


class DOOCSArchiverConnector(ArchiverConnector):
    """
    DOOCS local history connector.

    Provides access to local history data of a given DOOCS property if available.

    A centered moving average can be applied by supplying `avg_window` (seconds).
    It averages over a real time span, so it operates on the archived samples at
    their own irregular timestamps -- no resampling onto a uniform grid.

    Example:
        >>> config = {
        >>>     'avg_window': 20
        >>> }
        >>> connector = DOOCSArchiverConnector()
        >>> await connector.connect(config)
        >>> df = await connector.get_data(
        >>>     channels=['FACILITY/DEVICE/LOCATION/PROPERTY'],
        >>>     start_date=datetime(2026, 7, 1),
        >>>     end_date=datetime(2026, 7, 2)
        >>> )
    """

    def __init__(self) -> None:
        self._connected = False
        self._avg_window: float | None = None
        self._doocs4py: _Doocs4py | None = None
        self._timeout: float = 60

    # The config block is the archiver extension contract; this backend reads its keys unchecked.
    @override
    async def connect(self, config: dict[str, ContractAny]) -> None:
        """
        Configure DOOCS environment and test connection.

        Args:
            config: Configuration with optional keys:
                - avg_window: Centered moving-average window in seconds
                  (default: None, no smoothing)
                - timeout_s: Default request timeout in seconds (default: 60)

        Raises:
            ValueError: If the block names ``auth``, ``tls`` or a flat ``timeout``
            ImportError: If doocs4py is not installed
        """
        connection = read_connection_settings(
            config,
            where="archiver.settings",
            logins=frozenset(),
            tls=False,
            unsupported_because=(
                "the DOOCS archiver reaches the ENS through doocs4py, which takes no "
                "login and no CA"
            ),
        )
        # Import doocs4py here and give clear error if not installed
        try:
            import doocs4py

            library: _Doocs4py = doocs4py
            self._doocs4py = library
            logger.debug(f"DOOCS archiver connector: doocs4py version {library.__version__} loaded")
        except ImportError:
            raise ImportError("doocs4py is required for the DOOCS connector.") from None

        # Test connection using a doocs4py.names call, listing all FACILITYs
        try:
            facilities = [f[1] for f in library.names("*")]
            logger.debug(
                "DOOCS archiver connector: ENS connection successful."
                f"Available FACILITIEs: {len(facilities)}"
            )
        except Exception:
            raise Exception("DOOCS archiver connector failed to connect to the ENS.") from None

        self._avg_window = config.get("avg_window")
        self._timeout = connection.timeout_or(60)

        self._connected = True
        logger.debug("DOOCS archiver connector initialized")

    @override
    async def disconnect(self) -> None:
        """Cleanup archiver."""
        self._connected = False
        self._doocs4py = None
        logger.debug("DOOCS archiver connector disconnected")

    @override
    async def get_data(
        self,
        channels: list[str],
        start_date: datetime,
        end_date: datetime,
        precision_ms: int = 1000,
        timeout: int | None = None,
        processing: str = "raw",
    ) -> pd.DataFrame:
        """
        Retrieve historical data from the DOOCS local histories.

        Args:
            channels: List of DOOCS property addresses
            start_date: Start of time range
            end_date: End of time range
            precision_ms: Time precision (affects downsampling)
            timeout: Timeout in seconds. ``None`` falls back to the connector's
                configured default rather than waiting indefinitely.
            processing: Aggregation applied within each precision_ms bin. One of
                "raw", "mean", "min", "max", "median", "std", "count". Applied
                client-side via pandas resampling. Anything else raises ValueError.

        Returns:
            The canonical long frame — see :meth:`ArchiverConnector.get_data`.

        Raises:
            RuntimeError: If archiver not connected, or a DOOCS property's
                history cannot be read
            TypeError: If start_date or end_date are not datetime objects
            TimeoutError: If the request times out
            ValueError: If a non-raw processing mode is requested for a
                channel that carries non-numeric values
        """

        import pandas as pd

        # asyncio.wait_for(timeout=None) would block indefinitely.
        bound: float = timeout if timeout is not None else self._timeout

        if not self._connected:
            raise RuntimeError("DOOCS archiver not connected")

        # A naive datetime's .timestamp() resolves against the *host* zone;
        # convert explicitly so the window means the same thing on every box.
        start_utc, end_utc = utc_window(start_date, end_date)
        resolved = resolve_processing(processing, precision_ms, start_utc)

        def fetch_all() -> dict[str, pd.Series[float]]:
            data: dict[str, pd.Series[float]] = {}
            for add in channels:
                hist_data_dict = self._read_history(
                    add,
                    start_utc.timestamp(),
                    end_utc.timestamp(),
                    self._avg_window,
                )
                if hist_data_dict is None:
                    raise RuntimeError(f"DOOCS archiver connector: Cannot read history for {add}")
                timestamps = pd.to_datetime(hist_data_dict["time"], unit="s", utc=True)
                data[add] = pd.Series(hist_data_dict["data"], index=timestamps, name=add)
            return data

        try:
            series_dict = await asyncio.wait_for(asyncio.to_thread(fetch_all), timeout=bound)

            data = aggregate_long_frame(series_dict, resolved)

            logger.debug(
                f"Retrieved DOOCS archiver data: {len(data)} rows "
                f"across {len(channels)} DOOCS properties"
            )
            return data

        except TimeoutError as e:
            raise TimeoutError(f"DOOCS archiver request timed out after {bound}s") from e

    @override
    async def get_metadata(self, channel: str) -> ArchiverMetadata:
        """Get archiver metadata; membership is unknown (``None``), nothing is asked."""
        return ArchiverMetadata(
            channel=channel,
            is_archived=None,
            description=(
                "the DOOCS archiver connector does not look up whether this channel "
                "is archived here; check_availability does"
            ),
        )

    @override
    async def check_availability(self, channels: list[str]) -> dict[str, bool | None]:
        """Check availability based on .HIST property name extension.

        A lookup that raises answers ``None``: the archiver could not say.

        Raises:
            RuntimeError: If the archiver is not connected.
        """
        if not self._connected or self._doocs4py is None:
            raise RuntimeError("DOOCS archiver not connected")

        avail: dict[str, bool | None] = {}
        for add in channels:
            hist_address = add
            if not hist_address.endswith(".HIST"):
                hist_address = add + ".HIST"
            try:
                if self._doocs4py.names(hist_address):
                    avail[add] = True
                else:
                    avail[add] = False
            except Exception:
                avail[add] = None

        return avail

    def _read_history(
        self,
        address: str,
        start_time: float,
        end_time: float,
        avg_window: float | None = None,
    ) -> _History | None:
        """Read history data from DOOCS using doocs4py. Timestamps are in UNIX format.

        Parameters
        ----------
        address:
            DOOCS history address. ".HIST" is appended automatically if missing.
        start_time, end_time:
            Time range in UNIX timestamps.
        avg_window:
            Length (in seconds) of a centered moving average over the archived
            samples at their own irregular timestamps.

        Returns
        -------
        A dict with "time" and "data" arrays holding the smoothed series if
        ``avg_window`` asked for one and the raw samples otherwise, or None if
        no data was retrieved. Every timestamp is a real archived one.
        """

        import pandas as pd

        start_ts: int = int(start_time)
        stop_ts: int = int(end_time)

        doocs4py = self._doocs4py
        if doocs4py is None:
            return None

        try:
            if not address.endswith(".HIST"):
                address = address + ".HIST"
            hist_address = doocs4py.Address(address)

            current_stop: float = stop_ts
            all_data: list[Sequence[float]] = []

            while True:
                ttii = doocs4py.types.TTII(start_ts, current_stop, 256, 0)  # 256 means Archiver
                result = doocs4py.get(hist_address, ttii)

                # Check if the newly fetched chunk is empty to prevent infinite loops
                if not result.value:
                    break

                chunk = result.value
                all_data.extend(chunk)

                oldest_in_chunk = chunk[0][0]

                # Failsafe to break if the timestamp stops advancing
                if current_stop == oldest_in_chunk:
                    break

                current_stop = oldest_in_chunk

                if current_stop <= start_ts:
                    break

            if not all_data:
                return None

            n_entries = len(all_data)
            raw_time = np.fromiter(
                (entry[0] for entry in all_data), dtype=np.float64, count=n_entries
            )
            raw_data = np.fromiter(
                (entry[3] for entry in all_data), dtype=np.float64, count=n_entries
            )

            # Remove duplicates and ensure monotonically increasing time.
            # np.unique returns sorted unique values, which the routines below require.
            raw_time, unique_indices = np.unique(raw_time, return_index=True)
            raw_data = raw_data[unique_indices]

            # Optional centered moving average over the real samples. The
            # time-based window handles irregular spacing and keeps the real
            # timestamps, returning exactly one value per input sample.
            out_data: npt.NDArray[np.float64] = (
                pd.Series(raw_data, index=pd.to_datetime(raw_time, unit="s"))
                .rolling(pd.Timedelta(seconds=avg_window), center=True)
                .mean()
                .to_numpy()
                if avg_window is not None and avg_window > 0
                else raw_data
            )

            return {"time": raw_time, "data": out_data}

        except Exception:
            return None
