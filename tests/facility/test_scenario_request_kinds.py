"""A scenario's request kinds and the framework's request kinds are one list.

The facility package validates a scenario's ``requests`` block against
``osprey_facility.scenarios.REQUEST_KINDS``; the framework folds and seeds
requests by ``osprey.requests.state.KINDS``. A kind one side accepts and the
other does not would let a scenario build a request the framework cannot show,
or refuse one it can. Pinned here so the two cannot drift apart.
"""

from __future__ import annotations

from osprey.requests import state
from osprey_facility.scenarios import REQUEST_KINDS


def test_scenario_request_kinds_equal_framework_kinds() -> None:
    """The same kinds, in the same order every surface lists them."""
    assert tuple(REQUEST_KINDS) == state.KINDS


def test_notice_is_a_kind_on_both_sides() -> None:
    """The one kind that is posted rather than decided names the same on both."""
    assert state.KIND_NOTICE in REQUEST_KINDS
