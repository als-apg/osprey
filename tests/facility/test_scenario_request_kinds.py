"""A scenario's request kinds and the framework's request kinds are one list.

The facility package validates a scenario's ``requests`` block against
``osprey_facility.scenarios.REQUEST_KINDS``; the framework folds and seeds
requests by ``osprey.requests.state.KINDS``. A kind one side accepts and the
other does not would let a scenario build a request the framework cannot show,
or refuse one it can. Pinned here so the two cannot drift apart, and so a
scenario outcome is always a close cause the framework writes.
"""

from __future__ import annotations

from osprey.requests import state
from osprey_facility.scenarios import REQUEST_KINDS


def test_scenario_request_kinds_equal_framework_kinds() -> None:
    """The same kinds, in the same order every surface lists them."""
    assert tuple(REQUEST_KINDS) == state.KINDS


def test_notice_is_a_kind_on_both_sides() -> None:
    """The one kind that is posted rather than answered names the same on both."""
    assert state.KIND_NOTICE in REQUEST_KINDS


def test_every_scenario_outcome_is_a_close_cause_the_framework_writes() -> None:
    """A scenario's outcome is written as a ``closed`` event with that cause."""
    from osprey_facility.scenario_requests import OUTCOME_STATES

    assert set(OUTCOME_STATES) <= set(state.WRITTEN_CAUSES)
    assert state.CAUSE_EXPIRED not in OUTCOME_STATES


def test_every_scenario_subject_is_a_subject_the_framework_checks() -> None:
    """A scenario's ``subject`` is written as the filing's subject key unchanged."""
    from osprey_facility.scenario_requests import REQUEST_SUBJECTS

    assert REQUEST_SUBJECTS == (state.SUBJECT_WRITE_ACCESS,)
