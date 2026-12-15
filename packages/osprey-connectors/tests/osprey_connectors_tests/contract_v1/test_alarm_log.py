"""``AlarmLog``: the V1 subclassing contract and the calls a reader makes.

A facility alarm logger (:class:`~.facility.FacilityAlarmLog`) implements the
three abstract methods and is built by the factory from a ``BackendSpec`` naming
it by dotted path. Pinned: the abstract set and signatures,
``history(channel, since, limit, deadline)`` all positional as V1 has it, and
the rows, truncation and ``source`` of the :class:`HistoryPage` it answers.
"""

from __future__ import annotations

from osprey_connectors.alarm_log import AlarmHistoryRow, AlarmLog
from osprey_connectors.factory import ConnectorFactory
from osprey_connectors.service_answers import (
    BackendSpec,
    HistoryPage,
    Outcome,
    Source,
    Unavailable,
)

from .facility import ALARM_EVENTS, FacilityAlarmLog, signature_of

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


def test_alarm_log_abstract_methods_and_signatures() -> None:
    assert AlarmLog.__abstractmethods__ <= {"history", "config_for", "probe"}
    assert signature_of(AlarmLog.history) == HISTORY
    assert signature_of(AlarmLog.config_for) == [
        SELF,
        ("channel", "POSITIONAL_OR_KEYWORD", "-"),
        DEADLINE,
    ]
    assert signature_of(AlarmLog.probe) == [SELF, DEADLINE]


async def test_a_reader_pages_an_alarm_logs_history() -> None:
    log = await ConnectorFactory.create_service(_spec("alarm_log", FacilityAlarmLog))
    assert isinstance(log, FacilityAlarmLog)

    page = await log.history("CV1:BEAM:CURRENT", None, 2, 1.0)

    assert isinstance(page, HistoryPage)
    assert page.outcome is Outcome.FOUND
    assert list(page.rows) == list(ALARM_EVENTS[:2])
    assert page.truncated is True
    assert page.source == Source(
        kind="alarm_log", target="standin", service=_dotted(FacilityAlarmLog), rehearsal=True
    )
    assert (await log.history("CV1:QUIET", None, 10, 1.0)).outcome is Outcome.NO_MATCH
    assert isinstance(await log.probe(1.0), Unavailable)
    assert AlarmHistoryRow().kind == "state"
