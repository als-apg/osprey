"""``osprey_connectors.v2.http``, against a web service on the loopback."""

from __future__ import annotations

import asyncio
import base64
import json
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from pydantic import ValidationError

from osprey_connectors.v2 import http
from osprey_connectors.v2.http import HttpReader, HttpService, NotFound
from osprey_connectors.v2.record import ForeignRecord
from osprey_connectors.v2.service import Unavailable
from osprey_connectors_tests._loopback_https import Reply, loopback_pair


class Count(ForeignRecord):
    count: int = 0


def _reader(url: str, **settings: object) -> HttpReader:
    return HttpReader(HttpService.model_validate({"url": url, **settings}))


async def _get(url: str, *path: str, deadline: float = 5.0, **settings: object):
    return await _reader(url, **settings).get(*path, reply=Count, deadline=deadline)


async def _ask(url: str, deadline: float = 5.0):
    return await _reader(url).ask(
        "data/getDataAtTime", ["SR:A"], reply=dict[str, Count], deadline=deadline
    )


# --- what a service may be ----------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "",
        "logger.example.org",
        "ftp://logger.example.org",
        "https://",
        "https://reader:hunter2@logger.example.org",
        "https://logger.example.org/?a=1",
        "https://logger.example.org/#a",
        "http://logger.example.org:port",
        "http://logger.example.org:65536",
    ],
)
def test_a_url_that_is_not_the_address_of_a_web_service_is_refused(url):
    with pytest.raises(ValidationError, match="url") as refused:
        HttpService(url=url)
    assert "hunter2" not in str(refused.value)


@pytest.mark.parametrize(
    "auth",
    [
        {},
        {"token": "hunter2"},
        {"token_env": "not a name"},
        {"token_env": "NAME\n"},
        {"username": "reader"},
        {"password_env": "PASSWORD"},
        {"username": "a:b", "password_env": "PASSWORD"},
        {"token_env": "TOKEN", "username": "reader", "password_env": "PASSWORD"},
    ],
)
def test_a_login_is_one_complete_login_and_never_a_secret(auth):
    with pytest.raises(ValidationError, match="auth") as refused:
        HttpService.model_validate({"url": "https://logger.example.org", "auth": auth})
    assert "hunter2" not in str(refused.value)


@pytest.mark.parametrize("path", ["ca.pem", "~/ca.pem"])
def test_a_ca_bundle_is_an_absolute_path(path):
    with pytest.raises(ValidationError, match="absolute"):
        HttpService.model_validate({"url": "https://logger.example.org", "ca_bundle": path})


# --- what is sent -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("base", "path", "asked"),
    [
        ("", (), "/"),
        ("/logger/", (), "/logger/"),
        ("/logger", ("search", "alarm"), "/logger/search/alarm"),
        ("", ("scroll", "SR:PV %41?x#y"), "/scroll/SR:PV %41?x#y"),
    ],
)
async def test_get_asks_for_each_segment_as_given(web, base, path, asked):
    assert await _get(web.url + base, *path) == Count()
    method, target, _, body = web.asked[0]
    assert (method, unquote(target), body) == ("GET", asked, b"")
    assert urlsplit(target).query == ""


@pytest.mark.parametrize("segment", ["", ".", "..", "a/b", "a\\b", "a\0", "a\n"])
async def test_a_segment_that_would_name_another_path_is_refused(web, segment):
    with pytest.raises(ValueError, match="not one path segment"):
        await _get(web.url, "search", segment)
    assert web.asked == []


async def test_params_arrive_as_given_and_may_repeat(web):
    params = {"~name": ["SR:*", "a b+c"], "q": "x&y=z"}
    await _reader(web.url).get("channels", reply=Count, params=params, deadline=5.0)
    assert parse_qs(urlsplit(web.asked[0][1]).query) == {"~name": ["SR:*", "a b+c"], "q": ["x&y=z"]}


async def test_search_posts_its_query_to_search(web):
    web.answer({"count": 3, "took": 1})
    found = await _reader(web.url + "/logs").search({"pv": "A"}, reply=Count, deadline=5.0)
    assert found == Count(count=3)
    method, target, headers, body = web.asked[0]
    assert (method, target, headers["content-type"]) == ("POST", "/logs/search", "application/json")
    assert json.loads(body) == {"pv": "A"}


@pytest.mark.parametrize("route", ["data/getDataAtTime", "bpl/filterArchivedPVs"])
@pytest.mark.parametrize("names", [["SR:B", "SR:A.VAL"], ("a b/ü",), []])
async def test_ask_posts_the_names_as_a_list_and_the_params_in_the_address(web, route, names):
    params = {"at": "2027-01-05T08:00:00.000Z", "searchPeriod": "P30D"}
    reader = _reader(web.url + "/retrieval")
    await reader.ask(route, names, reply=dict[str, Count], params=params, deadline=5.0)
    [(method, target, headers, body)] = web.asked
    assert (method, urlsplit(target).path) == ("POST", f"/retrieval/{route}")
    assert headers["content-type"] == "application/json"
    assert parse_qs(urlsplit(target).query) == {name: [value] for name, value in params.items()}
    assert json.loads(body) == list(names)


@pytest.mark.parametrize(
    "route",
    [
        "",
        "search",
        "bpl/archivePV",
        "bpl/filterArchivedPVs/",
        "/bpl/filterArchivedPVs",
        "bpl/../bpl/filterArchivedPVs",
        "bpl/filterArchivedPVs?a=1",
        "bpl/filterarchivedpvs",
        "data/getDataAtTimeForAppliance",
    ],
)
async def test_ask_posts_to_no_other_route(web, route):
    with pytest.raises(ValueError, match="not a route that only reads"):
        await _reader(web.url).ask(route, ["SR:A"], reply=dict[str, Count], deadline=5.0)
    assert web.asked == []


@pytest.mark.parametrize(
    ("auth", "sent"),
    [
        (None, None),
        ({"token_env": "SECRET"}, "Bearer hunter2"),
        (
            {"username": "reader", "password_env": "SECRET"},
            f"Basic {base64.b64encode(b'reader:hunter2').decode()}",
        ),
    ],
    ids=["none", "token", "password"],
)
async def test_the_login_is_sent_from_the_variable_it_names(web, monkeypatch, auth, sent):
    monkeypatch.setenv("SECRET", "hunter2")
    await _get(web.url, auth=auth)
    assert web.asked[0][2].get("authorization") == sent


# --- what fails when the reader is built --------------------------------------------


@pytest.mark.parametrize("secret", [None, " ", "hunter2\n", "hünter2"])
def test_a_variable_with_no_usable_token_is_named_without_its_value(monkeypatch, secret):
    monkeypatch.delenv("SECRET", raising=False)
    if secret is not None:
        monkeypatch.setenv("SECRET", secret)
    with pytest.raises(ValueError, match="SECRET") as refused:
        _reader("https://logger.example.org", auth={"token_env": "SECRET"})
    assert "nter2" not in str(refused.value)


@pytest.mark.parametrize("content", [None, "not a certificate"])
def test_a_ca_bundle_that_cannot_be_loaded_is_named(tmp_path, content):
    ca = tmp_path / "ca.pem"
    if content is not None:
        ca.write_text(content)
    with pytest.raises(ValueError, match="ca.pem cannot be loaded"):
        _reader("https://logger.example.org", ca_bundle=str(ca))


# --- how an answer is read ----------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "headers", "body", "reason"),
    [
        (503, {}, b"{}", "answered HTTP 503"),
        (404, {}, b"<html>no such page</html>", "answered HTTP 404"),
        (200, {}, b"\n<html>Sign in</html>", "answered with a login page"),
        (302, {"Location": "/login"}, b"", "answered with a login page"),
        (200, {}, b"", "malformed response: the reply: "),
        (200, {}, b"[]", "malformed response: the reply: "),
        (200, {}, b'{"count": "3"}', "malformed response: count: "),
    ],
)
async def test_an_answer_that_is_not_the_reply_is_unavailable(web, status, headers, body, reason):
    web.status, web.headers, web.body = status, headers, body
    got = await _get(web.url)
    assert isinstance(got, Unavailable)
    assert got.reason.startswith(reason)
    assert isinstance(got, NotFound) == (status == 404)
    assert len(web.asked) == 1


async def test_a_list_is_a_tuple_of_the_record_and_nothing_else_is(web):
    async def ask(answer):
        web.answer(answer)
        return await _reader(web.url).get(reply=tuple[Count, ...], deadline=5.0)

    assert await ask([{"count": 1, "more": 2}, {}]) == (Count(count=1), Count())
    assert await ask([]) == ()
    for answer, where in [
        ({"count": 1}, "the reply"),
        ([{}, {"count": "1"}], "1.count"),
        ([None], "0"),
    ]:
        refused = await ask(answer)
        assert isinstance(refused, Unavailable)
        assert refused.reason.startswith(f"malformed response: {where}: ")


async def test_a_mapping_is_a_dict_of_the_record_and_nothing_else_is(web):
    async def ask(answer):
        web.answer(answer)
        return await _ask(web.url)

    assert await ask({"SR:A": {"count": 1, "more": 2}, "SR:B": {}}) == {
        "SR:A": Count(count=1),
        "SR:B": Count(),
    }
    assert await ask({}) == {}
    for answer, where in [
        ([], "the reply"),
        ({"SR:A": {}, "SR:B": {"count": "1"}}, "SR:B.count"),
        ({"SR:A": None}, "SR:A"),
    ]:
        refused = await ask(answer)
        assert isinstance(refused, Unavailable)
        assert refused.reason.startswith(f"malformed response: {where}: ")


async def test_a_list_of_names_is_a_tuple_of_text_and_nothing_else_is(web):
    async def ask(answer):
        web.answer(answer)
        return await _reader(web.url).ask(
            "bpl/filterArchivedPVs", ["SR:A", "SR:B"], reply=tuple[str, ...], deadline=5.0
        )

    assert await ask(["SR:B", "SR:A"]) == ("SR:B", "SR:A")
    assert await ask([]) == ()
    for answer, where in [({"SR:A": 1}, "the reply"), (["SR:A", 1], "1"), ([None], "0")]:
        refused = await ask(answer)
        assert isinstance(refused, Unavailable)
        assert refused.reason.startswith(f"malformed response: {where}: ")


@pytest.mark.parametrize(
    ("status", "headers", "body", "reason"),
    [
        (503, {}, b"{}", "answered HTTP 503"),
        (404, {}, b"<html>no such page</html>", "answered HTTP 404"),
        (200, {}, b"\n<html>Sign in</html>", "answered with a login page"),
        (302, {"Location": "/login"}, b"", "answered with a login page"),
        (307, {"Location": "/bpl/archivePV"}, b"", "answered with a login page"),
    ],
)
async def test_ask_reads_an_answer_as_get_does(web, status, headers, body, reason):
    web.status, web.headers, web.body = status, headers, body
    got = await _ask(web.url)
    assert isinstance(got, Unavailable)
    assert got.reason.startswith(reason)
    assert isinstance(got, NotFound) == (status == 404)
    assert len(web.asked) == 1


async def test_a_reply_cut_short_is_no_answer(web):
    web.cut = 1
    got = await _get(web.url)
    assert isinstance(got, Unavailable)
    assert got.reason.startswith("could not reach the service: ")


@pytest.mark.parametrize(("size", "read"), [(20, True), (21, False)])
async def test_a_reply_is_read_up_to_the_largest_size(web, monkeypatch, size, read):
    monkeypatch.setattr(http, "_MAX_REPLY_BYTES", 20)
    web.body = b"{}".ljust(size)
    assert (await _get(web.url) == Count()) is read
    assert (await _ask(web.url) == {}) is read


async def test_a_service_that_hangs_is_unavailable_at_the_deadline(web):
    web.release.clear()
    async with asyncio.timeout(2):
        got = await _get(web.url, deadline=0.2)
        asked = await _ask(web.url, deadline=0.2)
    assert got == asked == Unavailable(reason="no answer within 0.2 s")


async def test_a_service_that_is_not_there_is_unavailable(unused_tcp_port):
    got = await _get(f"http://127.0.0.1:{unused_tcp_port}")
    assert isinstance(got, Unavailable)
    assert got.reason.startswith("could not reach the service: ")


async def test_only_the_named_ca_is_trusted(tmp_path):
    with loopback_pair(tmp_path) as pair:
        pair.https.routes["/"] = Reply(body={"count": 1})
        assert await _get(pair.https.url, ca_bundle=str(pair.ca_pem)) == Count(count=1)
        untrusted = await _get(pair.https.url)
    assert isinstance(untrusted, Unavailable)
    assert "CERTIFICATE_VERIFY_FAILED" in untrusted.reason
