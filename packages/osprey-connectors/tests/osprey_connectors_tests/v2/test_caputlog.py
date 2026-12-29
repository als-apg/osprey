"""``osprey_connectors.v2.caputlog``, against the reply shapes a caputlog server answers."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest

from osprey_connectors.v2.caputlog import CaPutLog
from osprey_connectors.v2.http import HttpService
from osprey_connectors.v2.put_log import PutPage, PutRow
from osprey_connectors.v2.service import Unavailable

PV = "DEMO:RF1:CAV:TempLimit-SP"

#: One result as the service boxes it, field for field.
RECORDED_HIT = {
    "id": {"raw": "Xk2q9"},
    "_meta": {"id": "Xk2q9", "rawHit": {"_index": "putlog-2026-10-28", "_score": 1}},
    "pv": {"raw": f"{PV}.HIHI"},
    "old": {"raw": "45"},
    "new": {"raw": "50"},
    "old_float": {"raw": 45.0},
    "user": {"raw": "opsuser"},
    "client": {"raw": "opi-02.demo.lab"},
    "ioctimestamp": {"raw": "2026-10-28T21:03:11.000Z"},
    "@timestamp": {"raw": "2026-10-28T21:03:12.884366304Z"},
    "timestamp": {"raw": "28-Oct-26 14:03:11"},
}


def _hit(minute: int = 0, pv: str = PV, **fields: object) -> dict[str, object]:
    recorded = {"pv": pv, "ioctimestamp": f"2026-10-28T21:{minute:02d}:00.000Z", **fields}
    return {name: {"raw": value} for name, value in recorded.items()}


def _reply(*hits: object, total: object = None) -> dict[str, object]:
    # wasSearched is false on a success, as measured.
    total = len(hits) if total is None else total
    return {"results": list(hits), "totalResults": total, "wasSearched": False}


@pytest.fixture
def history(web):
    """The put log's history of ``PV`` from a service that answers *answer*."""

    async def ask(answer, *, since=None, limit=25):
        web.answer(answer)
        log = CaPutLog(HttpService(url=web.url))
        return await log.history(PV, since=since, limit=limit, deadline=5.0)

    return ask


def _minutes(page: PutPage) -> list[int]:
    return [row.at.minute for row in page.rows]


async def test_the_search_is_the_measured_request(web, history):
    await history(_reply())
    method, path, _, body = web.asked[0]
    assert (method, path) == ("POST", "/search")
    assert json.loads(body) == {
        "state": {"searchTerm": f"{PV}.*", "current": 1, "resultsPerPage": 25},
        "queryConfig": {"search_fields": {"pv": {}}},
    }


async def test_a_recorded_result_is_a_row(history):
    row = PutRow(
        at=datetime(2026, 10, 28, 21, 3, 11, tzinfo=UTC),
        channel=f"{PV}.HIHI",
        field=".HIHI",
        old="45",
        new="50",
        user="opsuser",
        client="opi-02.demo.lab",
    )
    assert await history(_reply(RECORDED_HIT)) == PutPage(rows=(row,))


async def test_what_the_log_does_not_record_is_none(history):
    row = PutRow(at=datetime(2026, 10, 28, 21, tzinfo=UTC), channel=PV)
    assert await history(_reply(_hit())) == PutPage(rows=(row,))


async def test_only_the_channel_and_its_fields_are_its_history(history):
    page = await history(
        _reply(_hit(1), _hit(2, f"{PV}2"), _hit(3, PV.lower()), _hit(4, f"{PV}.HIHI"))
    )
    assert [row.channel for row in page.rows] == [f"{PV}.HIHI", PV]


async def test_rows_are_the_newest_first_from_since_on(history):
    pacific = timezone(timedelta(hours=-7))
    page = await history(
        _reply(_hit(1), _hit(3), _hit(2)), since=datetime(2026, 10, 28, 14, 2, tzinfo=pacific)
    )
    assert _minutes(page) == [3, 2]


@pytest.mark.parametrize(("total", "truncated"), [(1, False), (2, True)])
async def test_a_page_is_truncated_when_the_service_holds_more(history, total, truncated):
    page = await history(_reply(_hit(), total=total))
    assert page.truncated is truncated


async def test_nothing_logged_is_an_empty_page_and_no_answer_is_not_a_page(web, history):
    assert await history(_reply()) == PutPage()
    web.status = 503
    assert await history(_reply()) == Unavailable(reason="answered HTTP 503")


@pytest.mark.parametrize(
    ("answer", "where"),
    [
        ([], "the reply"),
        ({"error": "boom"}, "results"),
        ({"results": []}, "totalResults"),
        (_reply("not a hit"), "results.0"),
        (_reply({"pv": {"raw": PV}}), "results.0.ioctimestamp: Field required"),
        (_reply(_hit(pv=None)), "results.0.pv.raw"),
        (_reply(_hit(), _hit(ioctimestamp="2026-10-28T21:03:11")), "states no UTC offset"),
        (_reply(_hit(ioctimestamp="28-Oct-26 14:03:11")), "results.0.ioctimestamp.raw"),
        (_reply(_hit(user=7)), "results.0.user.raw"),
    ],
)
async def test_a_reply_that_does_not_fit_is_no_answer_and_says_where(history, answer, where):
    page = await history(answer)
    assert isinstance(page, Unavailable)
    assert page.reason.startswith("malformed response: ")
    assert where in page.reason


@pytest.mark.parametrize(
    "asked", [{"since": datetime(2026, 10, 28)}, {"limit": 0}], ids=["zoneless since", "no rows"]
)
async def test_a_question_with_no_answer_is_refused(history, asked):
    with pytest.raises(ValueError, match="no zone|at least 1"):
        await history(_reply(), **asked)


async def test_probe_searches(web):
    log = CaPutLog(HttpService(url=web.url))
    web.answer(_reply(_hit(), total=132))
    assert await log.probe(5.0) == "search answered"
    assert json.loads(web.asked[0][3])["state"]["resultsPerPage"] == 1
    web.status = 503
    assert await log.probe(5.0) == Unavailable(reason="answered HTTP 503")
