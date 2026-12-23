"""``osprey_connectors.v2.channelfinder``, against the replies a ChannelFinder service gives."""

from __future__ import annotations

import asyncio
import json
from urllib.parse import parse_qsl, urlsplit

import pytest

from osprey_connectors.v2 import channelfinder
from osprey_connectors.v2.channel_directory import Channel, ChannelPage, ChannelQuery, Server
from osprey_connectors.v2.channelfinder import ChannelFinder
from osprey_connectors.v2.http import HttpService
from osprey_connectors.v2.service import Unavailable

PV = "DEMO:RF1:CAV:Temp-I"

#: One channel as the service answers it, field for field.
RECORDED = {
    "name": PV,
    "owner": "cf-channels",
    "properties": [
        {"name": "hostName", "owner": "cf-properties", "value": "ioc-rf1.demo.lab", "channels": []},
        {"name": "iocName", "owner": "cf-properties", "value": "iocRF1", "channels": []},
        {"name": "pvStatus", "owner": "cf-properties", "value": "Active", "channels": []},
        {"name": "recordDesc", "owner": "cf-properties", "value": "Cavity 1 temp", "channels": []},
        {"name": "recordType", "owner": "cf-properties", "value": "ai", "channels": []},
        {
            "name": "time",
            "owner": "cf-properties",
            "value": "2026-10-28 14:03:11.123456",
            "channels": [],
        },
        {"name": "area", "owner": "cf-properties", "value": None, "channels": []},
    ],
    "tags": [{"name": "archived", "owner": "cf-tags", "channels": []}],
}


def _found(name: str, **properties: object) -> dict[str, object]:
    held = [{"name": key, "value": value} for key, value in properties.items()]
    return {"name": name, "properties": held, "tags": []}


def _reply(*channels: object, count: object = None) -> dict[str, object]:
    return {"channels": list(channels), "count": len(channels) if count is None else count}


@pytest.fixture
def directory(web):
    """A directory whose service gives *answers* in turn, the last one again and again."""

    def serve(*answers: object, **settings: str) -> ChannelFinder:
        *first, last = answers or (_reply(),)
        web.turns[:] = [json.dumps(answer).encode() for answer in first]
        web.answer(last)
        return ChannelFinder(HttpService(url=f"{web.url}/ChannelFinder"), **settings)

    return serve


def _asked(web) -> list[dict[str, str]]:
    """The parameters of each request, which the service was sent once each."""
    asked = []
    for method, path, _, _ in web.asked:
        url = urlsplit(path)
        assert (method, url.path) == ("GET", "/ChannelFinder/resources/channels/combined")
        pairs = parse_qsl(url.query, keep_blank_values=True)
        assert len(dict(pairs)) == len(pairs)
        asked.append(dict(pairs))
    return asked


# --- search -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "asked"),
    [
        ({}, {}),
        ({"name": "SR*"}, {"~name": "SR*"}),
        ({"description": "*temp*"}, {"recordDesc": "*temp*"}),
        (
            {"channel_type": ["ai", "ao"], "server": ["iocRF1"]},
            {"recordType": "ai|ao", "iocName": "iocRF1"},
        ),
        ({"active": True}, {"pvStatus": "Active"}),
        ({"active": False}, {"pvStatus": "Inactive"}),
        ({"name": "SR*", "properties": {"area": "R?"}}, {"~name": "SR*", "area": "R?"}),
    ],
)
async def test_a_search_is_one_request_that_states_the_query(web, directory, query, asked):
    await directory().search(ChannelQuery(**query), limit=25, deadline=5.0)
    assert _asked(web) == [{**asked, "~size": "26", "~track_total_hits": "true"}]


async def test_a_search_continues_after_a_name(web, directory):
    await directory().search(ChannelQuery(), after=PV, limit=25, deadline=5.0)
    assert _asked(web)[0]["~search_after"] == PV


@pytest.mark.parametrize(
    ("query", "why"),
    [
        ({"name": "A,B"}, "splits on"),
        ({"description": "a|b"}, "splits on"),
        ({"server": ["a;b"]}, "splits on"),
        ({"properties": {"area": "a,b"}}, "splits on"),
        ({"properties": {"~size": "1"}}, "does not name"),
        ({"properties": {"area!": "R1"}}, "does not name"),
        ({"properties": {"a*": "R1"}}, "does not name"),
        ({"properties": {" area": "R1"}}, "does not name"),
        ({"properties": {"": "R1"}}, "does not name"),
        ({"properties": {"iocName": "iocRF1"}}, "a field of the query"),
        ({"properties": {"recordDesc": "a"}}, "a field of the query"),
    ],
)
async def test_a_query_the_service_would_read_otherwise_is_refused(web, directory, query, why):
    with pytest.raises(ValueError, match=why):
        await directory().search(ChannelQuery(**query), limit=25, deadline=5.0)
    assert web.asked == []


async def test_a_page_has_at_least_one_channel(directory):
    with pytest.raises(ValueError, match="at least 1"):
        await directory().search(ChannelQuery(), limit=0, deadline=5.0)


async def test_a_recorded_channel_is_a_channel(directory):
    page = await directory(_reply(RECORDED)).search(ChannelQuery(), limit=25, deadline=5.0)
    channel = Channel(
        name=PV,
        description="Cavity 1 temp",
        channel_type="ai",
        server="iocRF1",
        host="ioc-rf1.demo.lab",
        active=True,
        properties={"time": "2026-10-28 14:03:11.123456"},
        tags=("archived",),
    )
    assert page == ChannelPage(channels=(channel,), total=1)


@pytest.mark.parametrize(
    ("properties", "channel"),
    [
        ({}, Channel(name=PV)),
        ({"pvStatus": "Inactive"}, Channel(name=PV, active=False)),
        ({"pvStatus": "Parked"}, Channel(name=PV, properties={"pvStatus": "Parked"})),
    ],
)
async def test_what_the_directory_does_not_state_is_none(directory, properties, channel):
    reply = _reply(_found(PV, **properties))
    assert await directory(reply).find(PV, deadline=5.0) == channel


async def test_the_description_is_in_the_property_the_facility_names(web, directory):
    finder = directory(
        _reply(_found(PV, DESC="Cavity", recordDesc="x")), description_property="DESC"
    )
    page = await finder.search(ChannelQuery(description="Cav*"), limit=5, deadline=5.0)
    assert _asked(web)[0]["DESC"] == "Cav*"
    assert page.channels == (
        Channel(name=PV, description="Cavity", properties={"recordDesc": "x"}),
    )


@pytest.mark.parametrize(
    ("limit", "names", "truncated"), [(2, ["A", "B"], True), (3, ["A", "B", "C"], False)]
)
async def test_a_page_is_truncated_when_more_channels_follow(directory, limit, names, truncated):
    reply = _reply(_found("A"), _found("B"), _found("C"), count=9)
    page = await directory(reply).search(ChannelQuery(), limit=limit, deadline=5.0)
    assert ([found.name for found in page.channels], page.truncated) == (names, truncated)
    assert page.total == 9


@pytest.mark.parametrize(
    ("answer", "where"),
    [
        ([], "the reply"),
        ({"channels": []}, "count"),
        (_reply({"properties": []}), "channels.0.name"),
        (_reply(_found(PV, area=7)), "channels.0.properties.0.value"),
    ],
)
async def test_a_reply_that_does_not_fit_is_no_answer_and_says_where(directory, answer, where):
    page = await directory(answer).search(ChannelQuery(), limit=5, deadline=5.0)
    assert isinstance(page, Unavailable)
    assert page.reason.startswith(f"malformed response: {where}: ")


# --- find ---------------------------------------------------------------------------


async def test_find_is_the_exact_name_alone(web, directory):
    reply = _reply(_found("A:b"), _found("A:B"))
    assert await directory(reply).find("A:B", deadline=5.0) == Channel(name="A:B")
    assert await directory(reply).find("A:*", deadline=5.0) is None
    assert _asked(web)[0]["~name"] == "A:B"


async def test_find_asks_for_a_separator_as_any_character(web, directory):
    reply = _reply(_found("A-B|C;D"), _found("A,B|C;D"))
    assert await directory(reply).find("A,B|C;D", deadline=5.0) == Channel(name="A,B|C;D")
    assert _asked(web)[0]["~name"] == "A?B?C?D"


# --- reading every channel ----------------------------------------------------------


def _ioc(name: str, ioc: str, host: str | None = None, status: str = "Active"):
    held = {"iocName": ioc, "pvStatus": status} | ({"hostName": host} if host else {})
    return _found(name, **held)


async def test_the_servers_are_read_to_the_last_page(web, directory, monkeypatch):
    monkeypatch.setattr(channelfinder, "_SWEEP", 2)
    finder = directory(
        _reply(_ioc("A", "ioc2", "old", "Inactive"), _ioc("B", "ioc2", "old", "Inactive")),
        _reply(_ioc("C", "ioc2", "new"), _ioc("D", "ioc1")),
        _reply(_found("E", IOCNAME="ioc3")),
    )
    assert await finder.servers(deadline=5.0) == (
        Server(name="ioc1", channels=1, inactive=0),
        Server(name="ioc2", hosts=("new",), channels=3, inactive=2),
    )
    asked = _asked(web)
    assert [request.get("~search_after") for request in asked] == [None, "B", "D"]
    assert {(request["iocName"], request["~size"]) for request in asked} == {("*", "2")}


@pytest.mark.parametrize(
    ("channels", "hosts", "inactive"),
    [
        ([("b", "Active"), ("a", "Active"), ("b", "Active")], ("a", "b"), 0),
        ([("new", "Active"), ("old", "Inactive"), ("old", "Inactive")], ("new",), 2),
        ([("old", "Inactive")], (), 1),
        ([("a", "Parked")], (), 0),
        ([(None, "Active")], (), 0),
    ],
    ids=["two hosts", "moved", "stopped", "unknown status", "no host"],
)
async def test_a_server_is_on_every_host_its_active_channels_name(
    directory, channels, hosts, inactive
):
    found = [_ioc(str(n), "ioc", host, status) for n, (host, status) in enumerate(channels)]
    (server,) = await directory(_reply(*found)).servers(deadline=5.0)
    assert (server.hosts, server.inactive) == (hosts, inactive)


async def test_property_values_are_every_value_once(web, directory, monkeypatch):
    monkeypatch.setattr(channelfinder, "_SWEEP", 2)
    finder = directory(
        _reply(_found("A", area="R2"), _found("B", area="R1")),
        _reply(_found("C", area="R2", other="R9"), _found("D", AREA="R3")),
        _reply(),
    )
    assert await finder.property_values("area", matching="R*", deadline=5.0) == ("R1", "R2")
    assert [request["area"] for request in _asked(web)] == ["R*"] * 3


@pytest.mark.parametrize(("name", "matching"), [("~name", "*"), ("area", "a,b")])
async def test_values_that_cannot_be_asked_for_are_refused(directory, name, matching):
    with pytest.raises(ValueError, match="does not name|splits on"):
        await directory().property_values(name, matching=matching, deadline=5.0)


@pytest.mark.parametrize(
    "ask",
    [
        lambda finder: finder.servers(deadline=5.0),
        lambda finder: finder.property_values("iocName", deadline=5.0),
    ],
    ids=["servers", "values"],
)
async def test_a_list_cut_short_is_no_list(directory, monkeypatch, ask):
    monkeypatch.setattr(channelfinder, "_SWEEP", 2)
    first = _reply(_ioc("A", "ioc1"), _ioc("B", "ioc2"))
    assert await ask(directory(first, {"channels": []})) == Unavailable(
        reason="only 2 channels were read: malformed response: count: Field required"
    )


async def test_reading_every_channel_ends_at_one_deadline(directory, monkeypatch):
    monkeypatch.setattr(channelfinder, "_SWEEP", 1)
    endless = directory(_reply(_ioc("A", "ioc1")))
    async with asyncio.timeout(5.0):
        cut = await endless.servers(deadline=0.3)
    assert isinstance(cut, Unavailable)
    assert "no answer within" in cut.reason


# --- probe --------------------------------------------------------------------------


async def test_probe_says_how_many_channels_the_directory_holds(web, directory):
    finder = directory(_reply(_found("A"), _found("B"), count=12034))
    assert await finder.probe(5.0) == "search answered: 12034 channels"
    web.status = 503
    assert await finder.probe(5.0) == Unavailable(reason="answered HTTP 503")
