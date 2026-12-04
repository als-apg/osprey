"""Who may read a request.

Pins D6: a request is visible to its sender, a Notice to every person, and
everything to a caller the record service maps to ``receiver=True`` (a
``request_receiver`` grant or an ``All`` reader). Receiver standing is judged
now, never at filing time: a former receiver keeps only their own requests and
the Notices.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from osprey.requests import access
from osprey.requests import state as st

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)

ALICE = "alice"  # a person, the sender
BOB = "bob"  # another person, never a receiver
CAROL = "carol"  # a receiver
ERIN = "erin"  # a former receiver: receiver=False now


def _request(kind: str = "access", sender: str = ALICE) -> st.Request:
    return st.Request(
        id="sp:alice:e1",
        kind=kind,
        title="Read the RF archive",
        text="for the lifetime study",
        sender=sender,
        filed_at=T0,
        origin="form",
        facts={},
        subject_key=None,
        client_token=None,
        state=st.STATE_WAITING,
        decided_by=None,
        decided_at=None,
        reason=None,
        closed_at=None,
        thread=(),
        mirror=None,
        seeded=False,
    )


# -- a request (not a Notice) ---------------------------------------------------


@pytest.mark.parametrize(
    ("person", "receiver", "expected"),
    [
        (ALICE, False, True),  # the sender
        (ALICE, True, True),  # a sender who is also a receiver
        (BOB, False, False),  # another person
        (CAROL, True, True),  # a receiver
        (ERIN, False, False),  # a former receiver: not someone else's request
    ],
)
@pytest.mark.parametrize("kind", [k for k in st.KINDS if k != st.KIND_NOTICE])
def test_request_visibility(kind: str, person: str, receiver: bool, expected: bool) -> None:
    assert access.visible(_request(kind), person, receiver=receiver) is expected


def test_former_receiver_keeps_own_requests() -> None:
    own = _request(sender=ERIN)
    assert access.visible(own, ERIN, receiver=False) is True
    assert access.visible(_request(sender=ALICE), ERIN, receiver=False) is False


# -- a Notice -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("person", "receiver"),
    [(ALICE, False), (BOB, False), (CAROL, True), (ERIN, False)],
)
def test_notice_is_visible_to_every_person(person: str, receiver: bool) -> None:
    notice = _request(kind=st.KIND_NOTICE, sender=CAROL)
    assert access.visible(notice, person, receiver=receiver) is True


# -- shape ----------------------------------------------------------------------


def test_receiver_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        access.visible(_request(), BOB, True)  # type: ignore[misc]


@pytest.mark.parametrize("state", st.STATES)
def test_state_does_not_change_visibility(state: str) -> None:
    req = replace(_request(), state=state)
    assert access.visible(req, ALICE, receiver=False) is True
    assert access.visible(req, BOB, receiver=False) is False
    assert access.visible(req, CAROL, receiver=True) is True
