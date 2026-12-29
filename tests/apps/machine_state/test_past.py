"""The reader of a past moment, against a web service on loopback that answers as an appliance."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlsplit

import pytest
import yaml
from machine_state_app import past
from machine_state_app.past import PastReader, PastReadError
from machine_state_app.shapes import Cell

from osprey_connectors_tests.v2 import conftest as service

#: A web service on loopback that records what it is asked.
web = service.web

AT_TIME = "/data/getDataAtTime"
ARCHIVED = "/bpl/filterArchivedPVs"
AT = datetime(2026, 12, 23, 21, 54, 19, 123000, tzinfo=UTC)
SAMPLED = datetime(2026, 12, 23, 21, 53, 33, 535314, tzinfo=UTC)
NOT_HERE = "Past moments are not available here: "


def _value(val: object, severity: int = 0) -> dict[str, object]:
    return {"secs": 1798062813, "nanos": 535314999, "val": val, "severity": severity, "status": 0}


@pytest.fixture(autouse=True)
def no_ambient_deployment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CONFIG_FILE", raising=False)


@pytest.fixture
def deploy(tmp_path, monkeypatch):
    """The reader of a deployment with the ``archiver`` section given, or without one."""

    def build(section: object = None) -> PastReader:
        config = tmp_path / "config.yml"
        config.write_text(yaml.safe_dump({} if section is None else {"archiver": section}))
        monkeypatch.setenv("OSPREY_CONFIG", str(config))
        return PastReader()

    return build


@pytest.fixture
def appliance(web, deploy):
    """The reader of an appliance that answers *found*, and says *archived* of the rest."""

    def build(found=None, archived=(), root="/retrieval", **settings) -> PastReader:
        web.routes[root + AT_TIME] = json.dumps(found or {}).encode()
        web.routes[root + ARCHIVED] = json.dumps(list(archived)).encode()
        return deploy({"type": "epics_archiver", "settings": {"url": web.url, **settings}})

    return build


def _paths(web) -> list[str]:
    return [urlsplit(target).path for _, target, _, _ in web.asked]


# --- the cells ------------------------------------------------------------------------


async def test_every_answer_of_the_archive_is_a_cell_of_its_own(appliance):
    found = {
        "T:NUMBER": _value(1.5),
        "T:COUNT": _value(155, severity=2),
        "T:TEXT": _value("ramping"),
        "T:NAN": _value(None, severity=3),
        "T:ARRAY": _value([1.0, 2.0]),
    }
    reader = appliance(found, archived=["T:SILENT"])
    channels = ["T:GONE", *found, "T:SILENT"]

    cells = await reader.read([*channels, "T:GONE"], AT)

    assert reader.availability.available
    assert cells == {
        "T:GONE": Cell(missing="not_archived"),
        "T:NUMBER": Cell(value=1.5, at=SAMPLED, severity=0),
        "T:COUNT": Cell(value=155, at=SAMPLED, severity=2),
        "T:TEXT": Cell(value="ramping", at=SAMPLED, severity=0),
        "T:NAN": Cell(missing="not_a_value", at=SAMPLED, severity=3),
        "T:ARRAY": Cell(missing="not_a_value", at=SAMPLED, severity=0),
        "T:SILENT": Cell(missing="no_value_then"),
    }
    assert list(cells) == channels


async def test_a_channel_the_archive_is_unclear_about_leaves_the_others_alone(
    web, appliance, caplog
):
    reader = appliance({"T:A": _value(7)})
    web.missing = {"/retrieval" + ARCHIVED}

    cells = await reader.read(["T:A", "T:B"], AT)

    assert cells["T:A"].value == 7
    assert cells["T:B"] == Cell(missing="archive_unclear")
    (line,) = [r.getMessage() for r in caplog.records if r.name == past.__name__]
    assert "1 of 2 channels" in line and "T:B" in line and "HTTP 404" in line


async def test_the_moment_and_a_year_before_it_are_asked_for_within_the_deadline(
    web, appliance, monkeypatch
):
    reader = appliance({"T:A": _value(7)})
    bounds = []
    real = reader._archive.values_at

    async def noting(*args, lookback, deadline):
        bounds.append((lookback, deadline))
        return await real(*args, lookback=lookback, deadline=deadline)

    monkeypatch.setattr(reader._archive, "values_at", noting)
    await reader.read(["T:A"], AT.astimezone(timezone(timedelta(hours=-8))))

    assert bounds == [(timedelta(days=366), 25.0)]
    asked = dict(parse_qsl(urlsplit(web.asked[0][1]).query))
    assert (asked["at"], asked["searchPeriod"]) == ("2026-12-23T21:54:19.123Z", "P366D")


async def test_no_channels_are_no_cells(web, appliance):
    assert await appliance().read([], AT) == {}
    assert web.asked == []


# --- a read that fails ----------------------------------------------------------------


async def test_an_archive_that_does_not_answer_fails_the_read(web, appliance):
    reader = appliance()
    web.status = 503

    with pytest.raises(PastReadError, match="^The archive could not be read: .*HTTP 503"):
        await reader.read(["T:A"], AT)
    # That is a failure of this read. The next one asks again.
    assert reader.availability.available


async def test_an_archive_that_hangs_fails_the_read_at_the_deadline(web, appliance, monkeypatch):
    monkeypatch.setattr(past, "DEADLINE_S", 0.2)
    reader = appliance()
    web.release.clear()

    with pytest.raises(PastReadError, match="no answer within 0.2 s"):
        await reader.read(["T:A"], AT)


async def test_an_archive_unclear_about_every_channel_gives_nothing_to_save(web, appliance):
    reader = appliance()
    web.missing = {"/retrieval" + ARCHIVED}

    with pytest.raises(PastReadError, match="for none of the 2 channels: .*HTTP 404"):
        await reader.read(["T:A", "T:B"], AT)


async def test_an_address_the_archive_cannot_be_asked_for_is_named(web, appliance):
    with pytest.raises(PastReadError, match=r"could not be read: 'mean\(T:A\)' is not a channel"):
        await appliance().read(["mean(T:A)", "T:B"], AT)
    assert web.asked == []


# --- the address and the login --------------------------------------------------------


@pytest.mark.parametrize(
    ("slash", "path", "root"),
    [
        ("", None, "/retrieval"),
        ("/", None, "/retrieval"),
        ("", "/renamed", "/renamed"),
        ("/", "renamed/", "/renamed"),
        ("", "/archive/read", "/archive/read"),
    ],
)
async def test_the_address_is_the_url_and_the_retrieval_path(web, appliance, slash, path, root):
    named = {} if path is None else {"retrieval_path": path}
    reader = appliance({"T:A": _value(7)}, root=root, url=web.url + slash, **named)

    cells = await reader.read(["T:A", "T:B"], AT)

    assert cells["T:A"].value == 7
    assert _paths(web) == [root + AT_TIME, root + ARCHIVED]


async def test_the_block_under_the_archivers_own_name_is_read(web, appliance, deploy):
    appliance({"T:A": _value(7)})  # sets the answers
    reader = deploy({"type": "epics_archiver", "epics_archiver": {"url": web.url}})

    assert (await reader.read(["T:A"], AT))["T:A"].value == 7


@pytest.mark.parametrize(
    ("auth", "sent"),
    [
        ({"token_env": "ARCHIVE_SECRET"}, "Bearer s3cret"),
        (
            {"username": "reader", "password_env": "ARCHIVE_SECRET"},
            "Basic " + base64.b64encode(b"reader:s3cret").decode(),
        ),
    ],
)
async def test_the_login_of_the_block_is_sent(web, appliance, monkeypatch, auth, sent):
    monkeypatch.setenv("ARCHIVE_SECRET", "s3cret")

    await appliance({"T:A": _value(7)}, auth=auth).read(["T:A"], AT)

    assert web.asked[0][2]["authorization"] == sent


# --- where there are no past moments --------------------------------------------------


async def _reason(reader: PastReader) -> str:
    """Why *reader* reads no past moment, which its refusal says as well."""
    assert reader.availability.available is False
    reason = reader.availability.reason
    with pytest.raises(PastReadError) as refused:
        await reader.read(["T:A"], AT)
    assert str(refused.value) == reason
    assert reason.startswith(NOT_HERE) and "\n" not in reason
    return reason.removeprefix(NOT_HERE)


@pytest.mark.parametrize(
    "archiver", ["mongodb_archiver", "mock_archiver", "doocs_archiver", "site.archive.Connector"]
)
async def test_another_archiver_has_no_past_moments(deploy, archiver):
    reader = deploy({"type": archiver, "settings": {"url": "http://127.0.0.1:1"}})
    reason = await _reason(reader)

    assert reason.startswith(f"the archiver is {archiver}, and only epics_archiver can be read")


@pytest.mark.parametrize("section", [None, {"type": "no_archiver"}])
async def test_a_deployment_without_an_archiver_has_no_past_moments(deploy, section):
    assert await _reason(deploy(section)) == "this deployment has no archiver"


@pytest.mark.parametrize("settings", [None, {}, {"url": None}, {"url": " "}])
async def test_an_archiver_without_an_address_has_no_past_moments(deploy, settings):
    reader = deploy({"type": "epics_archiver", "settings": settings})

    assert "`archiver.settings.url` is not set" in await _reason(reader)


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        ({"auth": {"token_env": "ARCHIVE_SECRET"}}, "variable ARCHIVE_SECRET is not set"),
        ({"tls": {"ca_bundle": "/absent/ca.pem"}}, "/absent/ca.pem cannot be loaded"),
        ({"tls": {"ca_bundle": "ca.pem"}}, "`archiver.settings.tls.ca_bundle` must be an absolute"),
        ({"retrieval_path": 7}, "`archiver.settings.retrieval_path` must be a string"),
        ({"url": "ftp://archive"}, "`archiver.settings`: url: must be an http or https url"),
        ({"url": "http://archive?site=1"}, "url: must not carry a query or fragment"),
        ({"url": "http://user@archive"}, "url: a url carries no login"),
        ({"auth": {"username": "a:b", "password_env": "X"}}, "`archiver.settings`: username: "),
    ],
)
async def test_a_block_that_is_refused_is_the_reason(deploy, monkeypatch, settings, reason):
    monkeypatch.delenv("ARCHIVE_SECRET", raising=False)
    block = {"url": "http://127.0.0.1:1", **settings}

    assert reason in await _reason(deploy({"type": "epics_archiver", "settings": block}))


async def test_two_blocks_for_one_archiver_are_the_reason(deploy):
    block = {"url": "http://127.0.0.1:1"}
    reader = deploy({"type": "epics_archiver", "settings": block, "epics_archiver": block})

    assert "keep one" in await _reason(reader)


async def test_a_deployment_without_a_configuration_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "absent.yml"))

    assert "absent.yml" in await _reason(PastReader())
