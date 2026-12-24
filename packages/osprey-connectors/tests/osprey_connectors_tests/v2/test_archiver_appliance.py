"""``osprey_connectors.v2.archiver_appliance``, against replies a 2.5.0 appliance gave."""

from __future__ import annotations

import asyncio
import json
import math
from datetime import UTC, datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit

import pytest

from osprey_connectors.v2.archive import Bin, Gap, History, Sample
from osprey_connectors.v2.archiver_appliance import ArchiverAppliance
from osprey_connectors.v2.http import HttpService, NotFound
from osprey_connectors.v2.service import Unavailable

PV = "T:COUNT"
DATA = "/retrieval/data/getData.json"
VERSION = "/retrieval/bpl/getVersion"
SINCE = datetime(2026, 12, 23, 21, 53, 33, tzinfo=UTC)
UNTIL = datetime(2026, 12, 23, 21, 54, 19, tzinfo=UTC)
FIVE = timedelta(seconds=5)
LOST = datetime(2026, 12, 23, 21, 53, 41, tzinfo=UTC)
REGAINED = datetime(2026, 12, 23, 21, 54, 6, tzinfo=UTC)

BEFORE = {"secs": 1798062812, "val": 154, "nanos": 534132000, "severity": 0, "status": 0}
INSIDE = {"secs": 1798062813, "val": 155, "nanos": 535314999, "severity": 2, "status": 3}
AGAIN = {
    "secs": 1798062846,
    "val": 4,
    "nanos": 312834000,
    "severity": 0,
    "status": 0,
    "fields": {"cnxlostepsecs": "1798062821", "cnxregainedepsecs": "1798062846", "HIHI": "9"},
}


def _bin(secs: int, *stats: float, severity: int = 0, **fields: str) -> dict[str, object]:
    stamped = {"secs": secs, "val": list(stats), "nanos": 500000000, "severity": severity}
    return {**stamped, "status": 0, **({"fields": fields} if fields else {})}


def _reply(*data: object) -> bytes:
    meta = {"name": PV, "PREC": "0"}
    return json.dumps([{"meta": meta, "data": list(data)}] if data else []).encode()


@pytest.fixture
def archive(web) -> ArchiverAppliance:
    return ArchiverAppliance(HttpService(url=f"{web.url}/retrieval"))


@pytest.fixture
def history(web, archive):
    async def ask(*data: object, since: datetime = SINCE, until: datetime = UNTIL):
        web.body = _reply(*data)
        return await archive.history(PV, since=since, until=until, deadline=5.0)

    return ask


@pytest.fixture
def bins(web, archive, monkeypatch):
    """The bins of a channel whose newest sample is *newest*."""

    async def ask(*data: object, newest: object = INSIDE, since=SINCE, until=UNTIL, width=FIVE):
        get = archive._http.get
        turn = asyncio.Lock()

        async def answer(*path: str, params: dict[str, str], **rest: object):
            async with turn:
                binned = "(" in params["pv"]
                web.body = _reply(*data) if binned else _reply(*([newest] if newest else []))
                return await get(*path, params=params, **rest)

        monkeypatch.setattr(archive._http, "get", answer)
        return await archive.bins(PV, since=since, until=until, width=width, deadline=5.0)

    return ask


def _asked(web) -> list[tuple[str, dict[str, str]]]:
    split = [urlsplit(target) for _, target, _, _ in web.asked]
    return [(url.path, {k: v[0] for k, v in parse_qs(url.query).items()}) for url in split]


# --- samples ------------------------------------------------------------------------


async def test_samples_come_as_recorded_and_the_one_before_the_period_apart(web, history):
    assert await history(BEFORE, INSIDE, AGAIN) == History(
        before=Sample(at=SINCE - timedelta(microseconds=465868), value=154, severity=0),
        samples=(
            Sample(at=SINCE + timedelta(microseconds=535314), value=155, severity=2),
            Sample(
                at=REGAINED + timedelta(microseconds=312834),
                value=4,
                severity=0,
                gap=Gap(start=LOST, end=REGAINED),
            ),
        ),
    )
    asked = {"pv": PV, "from": "2026-12-23T21:53:33.000Z", "to": "2026-12-23T21:54:19.000Z"}
    assert _asked(web) == [(DATA, asked)]


async def test_a_period_without_samples_is_empty(history):
    assert await history() == History()
    assert await history(BEFORE) == History(
        before=Sample(at=SINCE - timedelta(microseconds=465868), value=154, severity=0)
    )


async def test_the_last_of_several_earlier_samples_is_the_one_before(history):
    found = await history({**BEFORE, "secs": 1798062000, "val": 100}, BEFORE, INSIDE)
    assert found.before.value == 154
    assert [sample.value for sample in found.samples] == [155]


async def test_the_period_holds_both_its_ends_and_nothing_after(history):
    at = SINCE + timedelta(microseconds=535314)
    found = await history(BEFORE, INSIDE, AGAIN, since=at, until=at)
    assert [sample.value for sample in found.samples] == [155]
    assert found.before.value == 154


async def test_a_period_is_asked_for_in_utc_and_never_shorter(web, history):
    zone = timezone(timedelta(hours=-8))
    since = SINCE.astimezone(zone) + timedelta(microseconds=1999)
    await history(since=since, until=since + timedelta(microseconds=2))
    asked = _asked(web)[0][1]
    assert asked["from"] == "2026-12-23T21:53:33.001Z"
    assert asked["to"] == "2026-12-23T21:53:33.003Z"


@pytest.mark.parametrize("value", [154, 4.5, "hello", [1.5, 2.0], [1, 2], ["a", "b"], []])
async def test_a_value_keeps_its_kind(history, value):
    found = await history({**INSIDE, "val": value})
    kept = found.samples[0].value
    assert kept == (tuple(value) if isinstance(value, list) else value)
    assert type(kept) is (tuple if isinstance(value, list) else type(value))


async def test_what_is_not_a_number_is_kept(history):
    found = await history(*({**INSIDE, "val": v} for v in (math.nan, math.inf, -math.inf)))
    values = [sample.value for sample in found.samples]
    assert math.isnan(values[0])
    assert values[1:] == [math.inf, -math.inf]


@pytest.mark.parametrize(
    ("fields", "gap"),
    [
        (
            {"cnxlostepsecs": "0", "startup": "true", "cnxregainedepsecs": "1798062846"},
            Gap(start=None, end=REGAINED),
        ),
        ({"cnxlostepsecs": "1798062821"}, Gap(start=LOST, end=None)),
        ({"cnxregainedepsecs": "1798062846"}, Gap(start=None, end=REGAINED)),
        ({"HIHI": "9"}, None),
    ],
)
async def test_a_gap_says_what_the_archive_knows_of_it(history, fields, gap):
    assert (await history({**INSIDE, "fields": fields})).samples[0].gap == gap


@pytest.mark.parametrize(
    "broken",
    [
        {"val": None},
        {"val": {"a": 1}},
        {"secs": "1798062813"},
        {"secs": 10**15},
        {"nanos": 10**9},
        {"nanos": -1},
        {"severity": None},
        {"fields": {"cnxlostepsecs": "yesterday"}},
    ],
)
async def test_a_sample_that_cannot_be_read_is_no_answer(history, broken):
    answer = await history(INSIDE, {**INSIDE, **broken})
    assert isinstance(answer, Unavailable)
    assert "malformed response" in answer.reason


async def test_a_reply_for_more_than_one_channel_is_no_answer(web, archive):
    web.body = json.dumps(json.loads(_reply(INSIDE)) * 2).encode()
    answer = await archive.history(PV, since=SINCE, until=UNTIL, deadline=5.0)
    assert answer == Unavailable(reason="answered with 2 channels for one")
    web.routes = {}
    answer = await archive.bins(PV, since=SINCE, until=UNTIL, width=FIVE, deadline=5.0)
    assert answer == Unavailable(reason="answered with 2 channels for one")


# --- bins ---------------------------------------------------------------------------


async def test_bins_are_what_the_appliance_worked_out(web, bins):
    found = await bins(
        _bin(1798062812, 155.5, 0.5, 155.0, 156.0, 2.0),
        _bin(1798062822, 162.0, 0.0, 162.0, 162.0, 1.0, severity=3),
        _bin(1798062847, 5.5, 1.25, 4.0, 7.0, 4.0, connectionChange="true"),
    )
    first = datetime(2026, 12, 23, 21, 53, 30, tzinfo=UTC)
    names = ("count", "mean", "deviation", "minimum", "maximum", "severity", "gap")
    assert found == tuple(
        Bin(start=first + timedelta(seconds=after), **dict(zip(names, stats, strict=True)))
        for after, stats in (
            (0, (2, 155.5, 0.5, 155.0, 156.0, 0, False)),
            (10, (1, 162.0, 0.0, 162.0, 162.0, 3, False)),
            (35, (4, 5.5, 1.25, 4.0, 7.0, 0, True)),
        )
    )
    asked = {params["pv"]: params for _, params in _asked(web)}
    whole = {"from": "2026-12-23T21:53:30.000Z", "to": "2026-12-23T21:54:19.999Z"}
    assert asked[f"statsSample_5({PV})"] == {"pv": f"statsSample_5({PV})", **whole}
    assert asked[PV] == {"pv": PV, "from": whole["to"], "to": whole["to"]}


async def test_the_sample_before_the_period_is_no_bin(bins):
    found = await bins(
        _bin(1798062807, 154.0, 0.0, 154.0, 154.0, 1.0),
        _bin(1798062812, 155.5, 0.5, 155.0, 156.0, 2.0),
    )
    assert [entry.mean for entry in found] == [155.5]


@pytest.mark.parametrize(
    ("width", "middle", "start"),
    [(1, 1798062813, 33), (2, 1798062815, 34), (5, 1798062817, 35), (60, 1798062810, 0)],
)
async def test_a_bin_is_known_by_its_start(bins, width, middle, start):
    stats = _bin(middle, 1.0, 0.0, 1.0, 1.0, 1.0)
    (found,) = await bins(stats, width=timedelta(seconds=width))
    assert found.start == SINCE.replace(second=start)


async def test_a_bin_without_numbers_counts_none(bins):
    (found,) = await bins(_bin(1798062812, math.nan, math.nan, math.nan, math.nan, 0.0))
    assert found.count == 0
    assert math.isnan(found.mean)


@pytest.mark.parametrize("value", ["hello", [1.0, 2.0], []])
async def test_text_and_arrays_have_no_bins(bins, value):
    answer = await bins(_bin(1798062812, 1.0, 0.0, 1.0, 1.0, 1.0), newest={**INSIDE, "val": value})
    assert isinstance(answer, Unavailable)
    assert "text or arrays" in answer.reason


async def test_a_channel_without_samples_has_no_bins(bins):
    assert await bins(newest=None) == ()


async def test_an_appliance_without_the_operator_is_no_answer(bins):
    assert isinstance(await bins(INSIDE), Unavailable)


@pytest.mark.parametrize("seconds", [0, -5, 0.5, 1.5])
async def test_a_width_is_whole_seconds(web, bins, seconds):
    with pytest.raises(ValueError, match="whole number of seconds"):
        await bins(width=timedelta(seconds=seconds))
    assert web.asked == []


# --- both ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("channel", "since", "until", "why"),
    [
        ("", SINCE, UNTIL, "not a channel"),
        (f"mean_5({PV})", SINCE, UNTIL, "not a channel"),
        (PV, SINCE.replace(tzinfo=None), UNTIL, "no zone"),
        (PV, SINCE, UNTIL.replace(tzinfo=None), "no zone"),
        (PV, UNTIL, SINCE, "before since"),
    ],
)
async def test_a_question_that_makes_no_sense_is_refused(web, archive, channel, since, until, why):
    with pytest.raises(ValueError, match=why):
        await archive.history(channel, since=since, until=until, deadline=5.0)
    with pytest.raises(ValueError, match=why):
        await archive.bins(channel, since=since, until=until, width=FIVE, deadline=5.0)
    assert web.asked == []


async def _both(archive) -> list[object]:
    return [
        await archive.history(PV, since=SINCE, until=UNTIL, deadline=5.0),
        await archive.bins(PV, since=SINCE, until=UNTIL, width=FIVE, deadline=5.0),
    ]


async def test_a_channel_that_is_not_archived_has_none(web, archive):
    web.missing = {DATA}
    web.answer({"version": "Archiver Appliance Version 2.5.0"})
    assert await _both(archive) == [None, None]


async def test_a_wrong_address_does_not_say_a_channel_is_not_archived(web, archive):
    web.missing = {DATA, VERSION}
    assert await _both(archive) == [NotFound(reason="answered HTTP 404")] * 2


@pytest.mark.parametrize("version", [b"<html>Sign in</html>", b"[]", b"{}"])
async def test_something_else_at_the_address_does_not_say_so_either(web, archive, version):
    web.missing, web.body = {DATA}, version
    assert [type(answer) for answer in await _both(archive)] == [Unavailable] * 2


async def test_an_appliance_that_is_starting_does_not_say_so_either(web, archive):
    web.status = 503
    assert await _both(archive) == [Unavailable(reason="answered HTTP 503")] * 2


async def test_a_reply_that_cannot_be_read_does_not_say_so_either(web, archive):
    web.routes = {VERSION: b'{"version": "Archiver Appliance Version 2.5.0"}'}
    web.answer([{"data": "none"}])
    assert [type(answer) for answer in await _both(archive)] == [Unavailable] * 2


async def test_the_deadline_holds_for_both_requests(web, archive, monkeypatch):
    left = []

    async def probe(deadline: float) -> str:
        left.append(deadline)
        return "answered"

    monkeypatch.setattr(archive, "probe", probe)
    web.missing = {DATA}
    assert await _both(archive) == [None, None]
    assert all(0 < deadline < 5.0 for deadline in left)
    assert len(left) == 2


async def test_the_probe_names_the_version(web, archive):
    web.answer({"version": "Archiver Appliance Version 2.5.0"})
    assert await archive.probe(5.0) == "Archiver Appliance Version 2.5.0 answered"
    assert _asked(web)[0][0] == VERSION
    web.answer([])
    assert isinstance(await archive.probe(5.0), Unavailable)
