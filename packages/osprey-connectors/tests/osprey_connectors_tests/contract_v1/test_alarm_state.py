"""``AlarmState``: the V1 subclassing contract and the calls a reader makes.

A facility feed (:class:`~.facility.FacilityAlarmState`) implements the six
abstract methods and is built by the factory from a ``BackendSpec`` naming it
by dotted path. Pinned: the abstract set and signatures (``deadline``
positional), a feed that answers ``Unavailable`` until started, the counts
:class:`AlarmStates` derives from its rows, and :func:`severity_rank`.
"""

from __future__ import annotations

from osprey_connectors.alarm_state import (
    AlarmConfigRecord,
    AlarmState,
    AlarmStateRecord,
    AlarmStateRow,
    AlarmStates,
    severity_rank,
)
from osprey_connectors.factory import ConnectorFactory
from osprey_connectors.service_answers import BackendSpec, Source, Unavailable

from .facility import FacilityAlarmState, signature_of

DOTTED = f"{FacilityAlarmState.__module__}.{FacilityAlarmState.__qualname__}"
SPEC = BackendSpec(kind="alarm_state", type=DOTTED, target="va", settings={}, rehearsal=False)


def test_no_abstract_method_beyond_the_six_a_v1_backend_implements() -> None:
    assert AlarmState.__abstractmethods__ <= {
        "start",
        "aclose",
        "state_for",
        "states",
        "config_for",
        "probe",
    }


def test_the_v1_signatures_take_the_deadline_positionally() -> None:
    self_ = ("self", "POSITIONAL_OR_KEYWORD", "-")
    channel = ("channel", "POSITIONAL_OR_KEYWORD", "-")
    deadline = ("deadline", "POSITIONAL_OR_KEYWORD", "-")
    assert signature_of(AlarmState.start) == [self_]
    assert signature_of(AlarmState.aclose) == [self_]
    assert signature_of(AlarmState.state_for) == [self_, channel, deadline]
    assert signature_of(AlarmState.states) == [self_, deadline]
    assert signature_of(AlarmState.config_for) == [self_, channel, deadline]
    assert signature_of(AlarmState.probe) == [self_, deadline]


async def test_a_reader_follows_the_feed_from_start_to_close() -> None:
    feed = await ConnectorFactory.create_service(SPEC)
    assert isinstance(feed, FacilityAlarmState)
    assert feed.source == Source(kind="alarm_state", target="va", service=DOTTED, rehearsal=False)
    assert isinstance(await feed.states(0.5), Unavailable)

    await feed.start()
    try:
        snapshot = await feed.states(0.5)
        assert isinstance(snapshot, AlarmStates)
        assert snapshot.counts == {"MAJOR": 1, "OK": 1}
        assert (snapshot.stale, snapshot.last_contact) == (False, "2026-01-01T00:00:00Z")

        state = await feed.state_for("CV1:BEAM:CURRENT", 0.5)
        assert state == AlarmStateRecord(severity="MAJOR", status="LOLO", latched=True)
        assert await feed.state_for("CV1:NOT:IN:FEED", 0.5) is None
        config = await feed.config_for("CV1:BEAM:CURRENT", 0.5)
        assert config == AlarmConfigRecord(
            in_tree="yes", path="/CV1/Beam", enabled=True, latching=True
        )
        assert await feed.probe(0.5) == "feed answering"
    finally:
        await feed.aclose()
    assert isinstance(await feed.probe(0.5), Unavailable)


def test_states_counts_every_reported_severity_and_skips_none() -> None:
    rows = (
        AlarmStateRow(channel="A", path=None, state=AlarmStateRecord(severity="MINOR")),
        AlarmStateRow(channel="B", path=None, state=AlarmStateRecord(severity="MINOR")),
        AlarmStateRow(channel="C", path=None, state=AlarmStateRecord()),
    )

    assert AlarmStates(rows=rows, stale=True, last_contact=None).counts == {"MINOR": 2}


def test_severity_rank_orders_worse_higher_and_an_unknown_highest() -> None:
    ranks = [severity_rank(s) for s in ("OK", "MINOR", "MAJOR", "INVALID", "UNDEFINED")]
    assert ranks == sorted(ranks)
    assert len(set(ranks)) == len(ranks)
    assert severity_rank("NOT_A_SEVERITY") > ranks[-1]
    assert severity_rank(None) == severity_rank("NOT_A_SEVERITY")
