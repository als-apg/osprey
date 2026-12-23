"""A read of a waveform the archive stores as block means reports the reduction.

The archive's size rule stores a waveform above its limit as block means, and
the document states the reduction. ``MongoDBArchiverConnector.get_data``
returns such a channel's traces in the stored shape and names the reduction in
the frame's ``attrs["waveform_reductions"]``, so no caller takes a reduced
trace for the live channel's shape. The stores are stubs; no MongoDB runs.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from osprey_connectors.archiver._mongodb_archiver_connector import MongoDBArchiverConnector
from osprey_connectors.simulation.archive import SeedKnobs, waveform_document

IMAGE = "CAM:image"
LINE = "dev/screen/profile"
T0 = datetime(2024, 1, 1, 6, 0, 0, tzinfo=UTC)
EXPIRES = datetime(2030, 1, 1, tzinfo=UTC)
WINDOW = {"start_date": T0 - timedelta(minutes=1), "end_date": T0 + timedelta(hours=1)}


def _documents(channel: str, shape: list[int], limit: int, count: int, *, start: int = 0):
    """``count`` archived traces of ``shape``, a minute apart, under ``limit``."""
    knobs = SeedKnobs(waveform_max_elements=limit, waveform_oversize="downsample")
    stored = knobs.stored_waveform(channel, shape)
    size = int(np.prod(shape))
    return [
        waveform_document(
            channel,
            T0 + timedelta(minutes=start + i),
            np.arange(size, dtype=np.uint16) + i,
            expire_at=EXPIRES,
            stored=stored,
        )
        for i in range(count)
    ]


class _Store:
    """One collection: ``find`` honours the field test and the date sort."""

    def __init__(self, documents=()) -> None:
        self.documents = list(documents)
        self.projections: list[dict[str, Any]] = []

    def find(self, query, projection):
        self.projections.append(dict(projection))
        fields = [next(iter(clause)) for clause in query.get("$or", [])]
        fields += [key for key in query if key not in ("$or", "date")]
        matching = [doc for doc in self.documents if any(field in doc for field in fields)]

        class _Cursor:
            def sort(self, key, direction):
                return iter(sorted(matching, key=lambda doc: doc[key], reverse=direction < 0))

        return _Cursor()

    def count_documents(self, query, limit):
        fields = [key for key in query if key not in ("$or", "date")]
        return min(sum(any(f in doc for f in fields) for doc in self.documents), limit)


def _connector(scalars=(), waveforms=()) -> MongoDBArchiverConnector:
    connector = MongoDBArchiverConnector()
    connector._connected = True
    connector._collection = _Store(scalars)
    connector._waveforms = _Store(waveforms)
    connector._timeout = 10
    return connector


def _scalars():
    return [{"date": T0 + timedelta(minutes=m), "BEAM:CURRENT": 100.0 + m} for m in range(3)]


@pytest.mark.asyncio
async def test_the_frame_states_the_reduction_of_a_reduced_channel() -> None:
    connector = _connector(waveforms=_documents(IMAGE, [3, 5], 6, 2) + _documents(LINE, [4], 6, 2))

    frame = await connector.get_data(channels=[IMAGE, LINE], **WINDOW)

    assert frame.attrs["waveform_reductions"] == {
        IMAGE: {"shape": [3, 5], "stored_shape": [2, 3], "factors": [2, 2], "values": "mean"}
    }
    assert list(frame[frame["channel"] == IMAGE]["value"]) == [
        [3.0, 5.0, 6.5, 10.5, 12.5, 14.0],
        [4.0, 6.0, 7.5, 11.5, 13.5, 15.0],
    ]
    assert [len(trace) for trace in frame[frame["channel"] == LINE]["value"]] == [4, 4]


@pytest.mark.asyncio
async def test_a_read_of_whole_traces_states_no_reduction() -> None:
    connector = _connector(scalars=_scalars(), waveforms=_documents(IMAGE, [3, 5], 15, 2))

    frame = await connector.get_data(channels=[IMAGE, "BEAM:CURRENT"], **WINDOW)

    assert frame.attrs["waveform_reductions"] == {}
    assert [len(trace) for trace in frame[frame["channel"] == IMAGE]["value"]] == [15, 15]


@pytest.mark.asyncio
async def test_a_window_holding_one_channel_under_two_reductions_is_refused() -> None:
    documents = _documents(IMAGE, [3, 5], 6, 2) + _documents(IMAGE, [3, 5], 15, 2, start=10)
    connector = _connector(waveforms=documents)

    with pytest.raises(ValueError, match="more than one reduction") as refused:
        await connector.get_data(channels=[IMAGE], **WINDOW)

    assert IMAGE in str(refused.value)
    assert "[2, 3]" in str(refused.value) and "whole" in str(refused.value)


@pytest.mark.asyncio
async def test_the_reduction_is_asked_of_the_waveform_store_only() -> None:
    connector = _connector(scalars=_scalars(), waveforms=_documents(IMAGE, [3, 5], 6, 1))

    await connector.get_data(channels=[IMAGE, "BEAM:CURRENT"], **WINDOW)

    assert all(asked.get("reduction") == 1 for asked in connector._waveforms.projections)
    assert connector._waveforms.projections
    assert all("reduction" not in asked for asked in connector._collection.projections)
