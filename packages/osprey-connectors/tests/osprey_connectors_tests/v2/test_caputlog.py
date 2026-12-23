"""``osprey_connectors.v2.caputlog``: what V2 answers that V1's records cannot say.

The query and the reading of a page are covered through the V1 face, in
``put_log/test_caputlog.py``.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from osprey_connectors.v2.caputlog import CaPutLog
from osprey_connectors.v2.put_log import PutPage, PutRow
from osprey_connectors.v2.service import Unavailable

PV = "DEMO:RF1:CAV:TempLimit-SP"


class _Answers:
    def __init__(self, answer: object) -> None:
        self.answer = answer

    async def request(self, *_: object, **__: object) -> object:
        return self.answer


def _log(*stamps: object) -> CaPutLog:
    results = [{"pv": {"raw": PV}, "ioctimestamp": {"raw": stamp}} for stamp in stamps]
    return CaPutLog(_Answers({"results": results, "totalResults": len(results)}))


@pytest.mark.parametrize(
    ("stamp", "at"),
    [
        ("2026-10-28T21:03:11.000Z", datetime(2026, 10, 28, 21, 3, 11, tzinfo=UTC)),
        ("2026-10-28T14:03:11-07:00", datetime(2026, 10, 28, 21, 3, 11, tzinfo=UTC)),
        ("2026-10-28T21:03:11", None),
        ("28-Oct-26 14:03:11", None),
    ],
)
async def test_a_time_is_kept_as_recorded_and_placed_only_when_it_states_its_zone(stamp, at):
    page = await _log(stamp).history(PV, since=None, limit=5, deadline=1.0)
    assert page == PutPage(rows=(PutRow(channel=PV, at=at, at_text=stamp),))


async def test_a_write_that_cannot_be_placed_is_kept_and_comes_last():
    log = _log("2026-10-28T21:03:11", "2026-10-28T20:00:00Z", "2026-10-28T22:00:00Z")
    page = await log.history(
        PV, since=datetime(2026, 10, 28, 21, tzinfo=UTC), limit=5, deadline=1.0
    )
    assert isinstance(page, PutPage)
    assert [row.at_text for row in page.rows] == ["2026-10-28T22:00:00Z", "2026-10-28T21:03:11"]


async def test_no_answer_is_not_a_page_and_nothing_logged_is():
    down = Unavailable(reason="no answer within 1 s")
    assert await CaPutLog(_Answers(down)).history(PV, since=None, limit=5, deadline=1.0) == down
    assert await _log().history(PV, since=None, limit=5, deadline=1.0) == PutPage()


async def test_a_since_with_no_zone_is_refused():
    with pytest.raises(ValueError, match="no zone"):
        await _log().history(PV, since=datetime(2026, 10, 28), limit=5, deadline=1.0)
