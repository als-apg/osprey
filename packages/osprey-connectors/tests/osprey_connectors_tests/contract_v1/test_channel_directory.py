"""``ChannelDirectory``: the V1 subclassing contract and the calls a reader makes.

A facility directory (:class:`~.facility.FacilityDirectory`) implements the
abstract methods and is built by the factory from a ``BackendSpec`` naming it by
dotted path. Pinned: the abstract set, each method's signature with the
``deadline`` it takes positionally, the defaults a backend may keep
(``list_servers``, ``field_properties``), the ``source`` every answer carries,
and the query and page types' own rules.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from osprey_connectors.directory import (
    ChannelDirectory,
    DirectoryPage,
    DirectoryQuery,
    DirectoryRecord,
    ServerRow,
)
from osprey_connectors.factory import ConnectorFactory
from osprey_connectors.service_answers import BackendSpec, Outcome, Source, Unavailable

from .facility import DIRECTORY_ROWS, FacilityDirectory, signature_of

DOTTED = f"{FacilityDirectory.__module__}.{FacilityDirectory.__qualname__}"
SPEC = BackendSpec(
    kind="directory", type=DOTTED, target="live", settings={"url": "x"}, rehearsal=False
)


def test_no_abstract_method_beyond_the_six_a_v1_backend_implements() -> None:
    assert ChannelDirectory.__abstractmethods__ <= {
        "search",
        "count",
        "describe",
        "property_names",
        "property_values",
        "probe",
    }


def test_the_v1_signatures_take_the_deadline_positionally() -> None:
    self_ = ("self", "POSITIONAL_OR_KEYWORD", "-")
    deadline = ("deadline", "POSITIONAL_OR_KEYWORD", "-")
    query = ("query", "POSITIONAL_OR_KEYWORD", "-")
    name = ("name", "POSITIONAL_OR_KEYWORD", "-")
    assert signature_of(ChannelDirectory.search) == [self_, query, deadline]
    assert signature_of(ChannelDirectory.count) == [self_, query, deadline]
    assert signature_of(ChannelDirectory.describe) == [self_, name, deadline]
    assert signature_of(ChannelDirectory.property_names) == [self_, deadline]
    assert signature_of(ChannelDirectory.property_values) == [
        self_,
        name,
        ("prefix", "POSITIONAL_OR_KEYWORD", "-"),
        deadline,
    ]
    assert signature_of(ChannelDirectory.list_servers) == [self_, deadline]
    assert signature_of(ChannelDirectory.probe) == [self_, deadline]


async def _directory() -> FacilityDirectory:
    backend = await ConnectorFactory.create_service(SPEC)
    assert isinstance(backend, FacilityDirectory)
    return backend


async def test_a_reader_searches_counts_and_describes_with_a_positional_deadline() -> None:
    directory = await _directory()

    page = await directory.search(DirectoryQuery(words="mag", page_size=1), 2.5)
    assert isinstance(page, DirectoryPage)
    assert page.outcome is Outcome.FOUND
    assert page.total == 2
    assert [row.name for row in page.rows] == ["CV1:MAG:A:SP"]
    assert page.source == Source(kind="directory", target="live", service=DOTTED, rehearsal=False)

    assert await directory.count(DirectoryQuery(status="Inactive"), 1.0) == 1
    record = await directory.describe("CV1:BEAM:CURRENT", 1.5)
    assert isinstance(record, DirectoryRecord)
    assert record.row == DIRECTORY_ROWS[2]
    assert await directory.describe("CV1:NOT:LISTED", 1.5) is Outcome.NOT_LISTED
    assert await directory.property_values("server", "ioc-m", 1.0) == ["ioc-mag"]
    assert isinstance(await directory.property_values("tags", None, 1.0), Unavailable)

    assert directory.deadlines == [2.5, 1.0, 1.5, 1.5]


async def test_the_defaults_a_backend_keeps() -> None:
    directory = await _directory()

    assert await directory.list_servers(1.0) == Unavailable(
        "this directory cannot list its servers"
    )
    assert isinstance(directory.field_properties, Mapping)
    assert dict(directory.field_properties) == {}


def test_the_query_and_answer_types_keep_their_rules() -> None:
    query = DirectoryQuery(server="ioc-mag", channel_type=["ao", "ai"])
    assert query.server == ("ioc-mag",)
    assert query.channel_type == ("ao", "ai")
    assert hash(query) == hash(DirectoryQuery(server=("ioc-mag",), channel_type=("ao", "ai")))
    assert (query.page, query.page_size, query.words) == (0, 50, "")

    source = Source(kind="directory", target="live", service="x", rehearsal=False)
    with pytest.raises(ValueError):
        DirectoryPage(outcome=Outcome.UNAVAILABLE, searched="", request="", source=source)
    assert ServerRow(name="ioc", host=None, channel_count=2, inactive_count=0).name == "ioc"
