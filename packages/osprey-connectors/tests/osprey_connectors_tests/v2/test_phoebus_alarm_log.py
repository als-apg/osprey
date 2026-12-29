"""``osprey_connectors.v2.phoebus_alarm_log``, against the rows a Phoebus alarm logger keeps.

The configuration texts are what the logger's own classes wrote, in 4.7.1, 4.7.3
and 5.0.5 alike.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit

import pytest

from osprey_connectors.v2.alarm_log import AlarmConfig, AlarmDetail, AlarmPage, AlarmRow
from osprey_connectors.v2.http import HttpService
from osprey_connectors.v2.phoebus_alarm_log import PhoebusAlarmLog
from osprey_connectors.v2.service import Unavailable

PV = "DEMO:RF1:CAV:Temp-I"
PATH = f"/Demo/RF/{PV}"
DAY = datetime(2026, 10, 29, tzinfo=UTC)

ROOT = {
    "name": "Alarm logging Service",
    "version": "4.7.3",
    "elastic": {"status": "Connected", "clusterName": "docker-cluster", "version": "8.2.0"},
}
LOST = {"name": "Alarm logging Service", "version": "4.7.3"} | {
    "elastic": {"status": "Failed to connect to elastic Connection refused"}
}


def _state(minute: int = 0, path: str = PATH, **fields: object) -> dict[str, object]:
    return {
        "severity": "MAJOR",
        "message": "HIHI_ALARM",
        "value": "48.7",
        "time": "2026-10-28T23:59:58.120Z",
        "current_severity": "OK",
        "current_message": "NO_ALARM",
        "message_time": f"2026-10-29T00:{minute:02d}:00.402Z",
        "config": f"state:{path}",
        "pv": path.rpartition("/")[2],
        "enabled": False,
        **fields,
    }


def _config(minute: int = 0, path: str = PATH, **body: object) -> dict[str, object]:
    """An edit of the item at *path*; with no *body*, its deletion."""
    kept = {
        "user": "opsuser",
        "host": "opi-02",
        **{"enabled": True, "latching": True, "annunciating": True, "delay": 0, "count": 0},
        **body,
        "config": f"config:{path}",
        "message_time": 1793243580.0,
    }
    return {
        "message_time": f"2026-10-29T00:{minute:02d}:00.000Z",
        "config": f"config:{path}",
        "config_msg": json.dumps(kept),
        "user": "opsuser",
        "host": "opi-02",
        "enabled": True,
    }


@pytest.fixture
def log(web):
    """The alarm log of a service that answers a search with the rows given, its root with ROOT."""

    def serve(*rows: object, root: object = ROOT) -> PhoebusAlarmLog:
        web.answer(list(rows))
        web.routes["/"] = json.dumps(root).encode()
        return PhoebusAlarmLog(HttpService(url=web.url))

    return serve


async def _history(log: PhoebusAlarmLog, *, since: datetime | None = None, limit: int = 25):
    return await log.history(PV, since=since, limit=limit, deadline=5.0)


async def _configs(log: PhoebusAlarmLog):
    return await log.configs(PV, deadline=5.0)


def _asked(web) -> list[tuple[str, dict[str, list[str]]]]:
    urls = [urlsplit(path) for _, path, _, _ in web.asked]
    return [(url.path, parse_qs(url.query)) for url in urls]


# --- history ------------------------------------------------------------------------


async def test_history_asks_for_the_alarms_alone_and_one_row_more(web, log):
    await _history(log(_state()), since=DAY)
    assert _asked(web) == [("/search/alarm", {"pv": [f"state:*/{PV}"], "size": ["26"]})]


async def test_a_logged_alarm_is_a_row_at_the_time_it_was_logged(log):
    row = AlarmRow(
        at=datetime(2026, 10, 29, 0, 0, 0, 402000, tzinfo=UTC),
        severity="MAJOR",
        status="NO_ALARM",
        message="HIHI_ALARM",
    )
    assert await _history(log(_state())) == AlarmPage(rows=(row,))


@pytest.mark.parametrize(
    ("path", "its_own"),
    [
        (f"/Demo/ca://{PV}", True),
        (f"{PATH}2", False),
        (f"/Demo/X{PV}", False),
        (f"{PATH}/other", False),
        (f"/Demo/{PV.lower()}", False),
    ],
)
async def test_only_a_path_that_ends_in_the_name_is_its_history(log, path, its_own):
    page = await _history(log(_state(path=path)))
    assert len(page.rows) == its_own


async def test_history_is_from_since_on(log):
    pacific = timezone(timedelta(hours=-7))
    since = datetime(2026, 10, 28, 17, 2, 0, 402000, tzinfo=pacific)
    page = await _history(log(_state(3), _state(2), _state(1)), since=since)
    assert [row.at.minute for row in page.rows] == [3, 2]


@pytest.mark.parametrize(
    ("rows", "since", "kept", "truncated"),
    [
        ([_state(3), _state(2)], None, 2, False),
        ([_state(3), _state(2), _state(1)], None, 2, True),
        ([_state(3), _state(2), _state(1)], DAY + timedelta(minutes=2), 2, False),
        ([_state(3, f"{PATH}2"), _state(2), _state(1)], None, 2, True),
        ([_state(m, f"{PATH}2") for m in (3, 2, 1)], None, 0, True),
    ],
    ids=["all of it", "one more", "one more, too old", "another PV's", "only another PV's"],
)
async def test_a_page_is_truncated_when_the_log_may_hold_more(log, rows, since, kept, truncated):
    page = await _history(log(*rows), since=since, limit=2)
    assert (len(page.rows), page.truncated) == (kept, truncated)


async def test_a_page_the_service_cut_at_its_maximum_is_truncated(web, log):
    page = await _history(log(*[_state()] * 1000), limit=5000)
    assert _asked(web)[0][1]["size"] == ["1000"]
    assert (len(page.rows), page.truncated) == (1000, True)


@pytest.mark.parametrize(
    "asked", [{"since": datetime(2026, 10, 28)}, {"limit": 0}], ids=["zoneless since", "no rows"]
)
async def test_a_question_with_no_answer_is_refused(log, asked):
    with pytest.raises(ValueError, match="no zone|at least 1"):
        await _history(log(), **asked)


# --- nothing found, and no answer ---------------------------------------------------


@pytest.mark.parametrize(("ask", "nothing"), [(_history, AlarmPage()), (_configs, ())])
async def test_nothing_found_counts_only_while_the_database_is_connected(web, log, ask, nothing):
    assert await ask(log()) == nothing
    assert [path for path, _ in _asked(web)] == ["/search/alarm", "/"]
    refused = await ask(log(root=LOST))
    assert refused == Unavailable(
        reason="found nothing, and may not have looked: "
        "its database: Failed to connect to elastic Connection refused"
    )


@pytest.mark.parametrize("ask", [_history, _configs])
async def test_a_service_that_fails_is_no_answer(web, log, ask):
    web.status = 503
    assert await ask(log()) == Unavailable(reason="answered HTTP 503")


@pytest.mark.parametrize(
    ("ask", "row", "where"),
    [
        (_history, None, "0: "),
        (_history, _state(message_time="2026-10-29T00:00:00"), "0.message_time: "),
        (_history, _state(severity=None), "0.severity: "),
        (_history, {"severity": "OK", "message_time": "2026-10-29T00:00:00Z"}, "0.config: "),
        (_configs, _config() | {"config_msg": "{not json"}, "0.config_msg: "),
        (_configs, _config(description="d", enabled="yes"), "0.config_msg.enabled: "),
        (_configs, _config(description="d", guidance=[{}]), "0.config_msg.guidance.0.title: "),
    ],
)
async def test_a_row_that_does_not_fit_is_no_answer_and_says_where(log, ask, row, where):
    refused = await ask(log(row))
    assert isinstance(refused, Unavailable)
    assert refused.reason.startswith(f"malformed response: {where}")


# --- the configuration --------------------------------------------------------------


async def test_the_configuration_is_the_last_one_logged(web, log):
    newest = _config(
        5,
        description="Cavity 1 over-temperature",
        enabled=False,
        latching=False,
        guidance=[{"title": "Action", "details": "Check water", "delay": 0}],
        displays=[{"title": "Cavity", "details": "/opi/cavity.bob", "delay": 0}],
        actions=[{"title": "Mail", "details": "mailto:someone@demo.lab", "delay": 0}],
    )
    (config,) = await _configs(log(newest, _config(1, description="before")))
    assert config == AlarmConfig(
        at=datetime(2026, 10, 29, 0, 5, tzinfo=UTC),
        user="opsuser",
        path=PATH,
        description="Cavity 1 over-temperature",
        enabled=False,
        latching=False,
        guidance=(AlarmDetail(title="Action", details="Check water"),),
        displays=(AlarmDetail(title="Cavity", details="/opi/cavity.bob"),),
    )
    assert _asked(web) == [("/search/alarm", {"pv": [f"config:*/{PV}"], "size": ["1000"]})]


OLD = f"/Demo/Old/{PV}"


@pytest.mark.parametrize(
    ("rows", "paths"),
    [
        ([_config(2), _config(1, description="d")], []),
        ([_config(3, description="d"), _config(2), _config(1, description="d")], [PATH]),
        ([_config(3, OLD), _config(2, description="d"), _config(1, OLD, description="d")], [PATH]),
        (
            [_config(m, at, description="d") for m, at in ((3, OLD), (2, PATH), (1, OLD))],
            [OLD, PATH],
        ),
        ([_config(2, f"{PATH}2", description="d"), _config(1, description="d")], [PATH]),
    ],
    ids=["deleted", "deleted and back", "moved", "at two places", "another PV's newer"],
)
async def test_the_configurations_in_force_are_the_last_of_each_path_not_deleted(log, rows, paths):
    assert [config.path for config in await _configs(log(*rows))] == paths


async def test_an_answer_the_service_may_have_cut_is_no_list(log):
    rows = [_config(description="d")] * 1000
    refused = await _configs(log(*rows))
    assert refused == Unavailable(reason="the log holds 1000 or more rows for such a name")
    assert len(await _configs(log(*rows[1:]))) == 1


# --- probe --------------------------------------------------------------------------


async def test_probe_asks_the_root(web, log):
    answer = await log().probe(5.0)
    assert answer == (
        "Alarm logging Service 4.7.3 answered; this does not prove alarms are being logged"
    )
    assert _asked(web) == [("/", {})]
    lost = "its database: Failed to connect to elastic Connection refused"
    assert await log(root=LOST).probe(5.0) == Unavailable(reason=lost)
