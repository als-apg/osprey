"""The archiver of a deployment that keeps no history.

``archiver.type: no_archiver`` is a deployment saying it has no archive: no
store is written, so nothing is read back and nothing is made up in its place.
The connector dials nothing and takes no settings. A read answers the empty
frame of the contract, every channel is not archived, and the store's extent is
the empty set, each with :data:`NO_HISTORY_REASON` where the contract has a
place for a reason.

It serves no control target (:func:`osprey_connectors.archive_targets.archive_targets`),
so a reader that asks whether a target has an archive is told it has none
before it opens this connector.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from typing_extensions import override

from osprey_connectors._contract_types import ContractAny
from osprey_connectors.archiver._base import ArchiveExtent, ArchiverConnector, ArchiverMetadata
from osprey_connectors.archiver._timerange import long_frame, resolve_processing, utc_window

if TYPE_CHECKING:
    import pandas as pd

#: Why this archiver holds nothing, in the words every answer of it carries.
NO_HISTORY_REASON = "this control system keeps no history"


class NoArchiverConnector(ArchiverConnector):
    """The archive of a deployment that states it has none: every answer is empty."""

    def __init__(self) -> None:
        self._connected = False

    # The config block is the archiver extension contract; this backend reads no key of it.
    @override
    async def connect(self, config: dict[str, ContractAny]) -> None:
        """Dial nothing: there is no store to reach."""
        self._connected = True

    @override
    async def disconnect(self) -> None:
        self._connected = False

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
        """The empty frame of the contract: no channel has a sample.

        Raises:
            RuntimeError: If the archiver is not connected.
            TypeError: If a bound is not a ``datetime``.
            ValueError: If the processing mode is invalid.
        """
        self._require_connected()
        start_utc, _ = utc_window(start_date, end_date)
        resolve_processing(processing, precision_ms, start_utc)
        return long_frame({})

    @override
    async def get_metadata(self, channel: str) -> ArchiverMetadata:
        """Not archived, with the reason.

        Raises:
            RuntimeError: If the archiver is not connected.
        """
        self._require_connected()
        return ArchiverMetadata(channel=channel, is_archived=False, description=NO_HISTORY_REASON)

    @override
    async def check_availability(self, channels: list[str]) -> dict[str, bool | None]:
        """No channel is archived.

        Raises:
            RuntimeError: If the archiver is not connected.
        """
        self._require_connected()
        return dict.fromkeys(channels, False)

    @override
    async def store_extent(self) -> ArchiveExtent:
        """No channel, no oldest and no newest sample, with the reason."""
        return ArchiveExtent(channels=frozenset(), reason=NO_HISTORY_REASON)

    def _require_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("the archiver is not connected")
