"""``PutLog``: the V1 subclassing contract and the calls a reader makes.

A facility put log (:class:`~.facility.FacilityPutLog`) implements the two
abstract methods and is built by the factory from a ``BackendSpec`` naming it by
dotted path. Pinned: the abstract set and signatures,
``history(channel, since, limit, deadline)`` all positional as V1 has it, the
rows of the :class:`HistoryPage` it answers, and a page's own rule that an
unavailable answer carries its reason.
"""

from __future__ import annotations

import pytest

from osprey_connectors.factory import ConnectorFactory
from osprey_connectors.put_log import PutLog, PutRow
from osprey_connectors.service_answers import BackendSpec, HistoryPage, Outcome, Source

from .facility import PUTS, FacilityPutLog, signature_of

SELF = ("self", "POSITIONAL_OR_KEYWORD", "-")
DEADLINE = ("deadline", "POSITIONAL_OR_KEYWORD", "-")
HISTORY = [
    SELF,
    ("channel", "POSITIONAL_OR_KEYWORD", "-"),
    ("since", "POSITIONAL_OR_KEYWORD", "-"),
    ("limit", "POSITIONAL_OR_KEYWORD", "-"),
    DEADLINE,
]


def _dotted(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _spec(kind: str, cls: type) -> BackendSpec:
    return BackendSpec(kind=kind, type=_dotted(cls), target="standin", settings={}, rehearsal=True)  # type: ignore[arg-type]


def test_put_log_abstract_methods_and_signatures() -> None:
    assert PutLog.__abstractmethods__ <= {"history", "probe"}
    assert signature_of(PutLog.history) == HISTORY
    assert signature_of(PutLog.probe) == [SELF, DEADLINE]


async def test_a_reader_pages_a_put_logs_history() -> None:
    log = await ConnectorFactory.create_service(_spec("put_log", FacilityPutLog))
    assert isinstance(log, FacilityPutLog)

    page = await log.history("CV1:MAG:A:SP", None, 10, 1.0)

    assert page.outcome is Outcome.FOUND
    assert list(page.rows) == list(PUTS)
    assert page.truncated is False
    assert [row.field for row in page.rows] == [None, ".HIHI"]
    assert await log.probe(1.0) == "put log answering"
    assert PutRow() == PutRow(at=None, channel=None, field=None, old=None, new=None)


def test_an_unavailable_page_carries_its_reason() -> None:
    source = Source(kind="put_log", target="live", service="x", rehearsal=False)
    with pytest.raises(ValueError):
        HistoryPage(outcome=Outcome.UNAVAILABLE, source=source)
    page = HistoryPage(outcome=Outcome.UNAVAILABLE, source=source, reason="down")
    assert (page.rows, page.truncated, page.retention_known) == ([], False, False)
