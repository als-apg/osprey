"""``ArchiverConnector``: the V1 subclassing contract and the calls a reader makes.

A facility archiver (:class:`~.facility.FacilityArchiver`) implements the five
abstract methods and nothing else; the factory builds it from a dotted type and
hands ``connect()`` its ``settings`` block. Pinned: the abstract set and each
method's signature as V1 spells it, the long-format frame ``get_data`` answers,
the optional ``store_extent`` default, and the public model types.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from osprey_connectors.archiver import (
    PROCESSING_MODES,
    ArchiveExtent,
    ArchiverConnector,
    ArchiverMetadata,
)
from osprey_connectors.factory import ConnectorFactory

from .facility import SAMPLES, FacilityArchiver, signature_of

DOTTED = f"{FacilityArchiver.__module__}.{FacilityArchiver.__qualname__}"
CURRENT, LIFETIME = SAMPLES
WINDOW = (datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 2, tzinfo=UTC))


def test_no_abstract_method_beyond_the_five_a_v1_backend_implements() -> None:
    assert ArchiverConnector.__abstractmethods__ <= {
        "connect",
        "disconnect",
        "get_data",
        "get_metadata",
        "check_availability",
    }


def test_the_v1_signatures() -> None:
    assert signature_of(ArchiverConnector.get_data) == [
        ("self", "POSITIONAL_OR_KEYWORD", "-"),
        ("channels", "POSITIONAL_OR_KEYWORD", "-"),
        ("start_date", "POSITIONAL_OR_KEYWORD", "-"),
        ("end_date", "POSITIONAL_OR_KEYWORD", "-"),
        ("precision_ms", "POSITIONAL_OR_KEYWORD", 1000),
        ("timeout", "POSITIONAL_OR_KEYWORD", None),
        ("processing", "POSITIONAL_OR_KEYWORD", "raw"),
    ]
    assert signature_of(ArchiverConnector.connect) == [
        ("self", "POSITIONAL_OR_KEYWORD", "-"),
        ("config", "POSITIONAL_OR_KEYWORD", "-"),
    ]
    assert signature_of(ArchiverConnector.get_metadata) == [
        ("self", "POSITIONAL_OR_KEYWORD", "-"),
        ("channel", "POSITIONAL_OR_KEYWORD", "-"),
    ]
    assert signature_of(ArchiverConnector.check_availability) == [
        ("self", "POSITIONAL_OR_KEYWORD", "-"),
        ("channels", "POSITIONAL_OR_KEYWORD", "-"),
    ]
    assert signature_of(ArchiverConnector.store_extent) == [("self", "POSITIONAL_OR_KEYWORD", "-")]


def test_a_subclass_missing_an_abstract_method_cannot_be_built() -> None:
    class Incomplete(ArchiverConnector):
        async def connect(self, config: dict[str, object]) -> None:
            pass

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]


async def test_the_factory_builds_the_subclass_and_a_reader_uses_it() -> None:
    archiver = await ConnectorFactory.create_archiver_connector(
        {"type": DOTTED, "settings": {"server": "history.facility.example"}}
    )
    assert isinstance(archiver, FacilityArchiver)
    try:
        frame = await archiver.get_data([LIFETIME, CURRENT], *WINDOW, 0, None, "raw")

        assert list(frame.columns) == ["timestamp", "channel", "value"]
        assert list(frame["channel"]) == [CURRENT, CURRENT, CURRENT, LIFETIME]
        assert list(frame["value"]) == [500.0, 499.5, 499.0, 8.5]

        assert await archiver.check_availability([CURRENT, "CV1:NOT:ARCHIVED"]) == {
            CURRENT: True,
            "CV1:NOT:ARCHIVED": False,
        }
        metadata = await archiver.get_metadata(CURRENT)
        assert metadata == ArchiverMetadata(
            channel=CURRENT,
            is_archived=True,
            archival_start=SAMPLES[CURRENT][0][0],
            archival_end=SAMPLES[CURRENT][-1][0],
            sampling_period=1.0,
        )
    finally:
        await archiver.disconnect()
    with pytest.raises(RuntimeError):
        await archiver.check_availability([CURRENT])


async def test_store_extent_is_optional_and_answers_every_part_unknown() -> None:
    archiver = FacilityArchiver()

    extent = await archiver.store_extent()

    assert isinstance(extent, ArchiveExtent)
    assert (extent.channels, extent.oldest, extent.newest) == (None, None, None)
    assert extent.reason


def test_the_model_types_and_the_processing_modes() -> None:
    assert ArchiverMetadata(channel="C", is_archived=None).description is None
    assert ArchiveExtent() == ArchiveExtent(channels=None, oldest=None, newest=None, reason=None)
    assert PROCESSING_MODES == ("raw", "mean", "min", "max", "median", "std", "count")
