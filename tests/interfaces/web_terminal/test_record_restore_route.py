"""What the viewer opens again of a logged screen or tool view, answered by its host.

The terminal reads the record from the logbook as the caller. The logbook here
is its real record route behind an ASGI transport, so every record the terminal
gets is one the logbook has checked against the record's schema.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from osprey.integrations.canopy import value_sets
from osprey.interfaces.web_terminal.routes import proxy
from osprey.interfaces.web_terminal.routes.proxy import _PANEL_STATE_MAP
from osprey.profiles.sidecar_panels import CANOPY_PANEL_ID
from osprey.services.ariel_search.screen_record import digest, parse_record, write_record_list
from tests.interfaces.ariel._attachments import ATT_ID, attachment_entry
from tests.interfaces.ariel._routes_app import routes_app
from tests.services.ariel_search import test_screen_record
from tests.services.ariel_search.test_screen_record import _bytes, _widget
from tests.services.ariel_search.test_screen_record import _record as record_document

from ._proxy_fakes import _lower, panel_app
from .test_screen_log_route import CONFIG, LOGBOOK, VIEWER, _upstream

ROUTE = "/panel/canopy/record-restore"
ENTRY = "2026-12-21-a"
TARGET = {"label": "Virtual accelerator", "binding": "va@3"}
ELSEWHERE = {"label": "Storage ring", "binding": "live@1"}
TOOL_RECORDS = Path(test_screen_record.__file__).parent / "fixtures" / "tool-records"


def _channel(name: str, **changes: Any) -> dict[str, Any]:
    """A setpoint channel of a whole-value widget; it holds a value only when it can."""
    kind = changes.get("kind", "scalar")
    raw = changes.get("raw", 1.5)
    channel = {
        "prop": "channel",
        "name": name,
        "local": False,
        "write": "setpoint",
        "connected": True,
        "kind": kind,
        "raw": raw,
        "display": str(raw),
        "opened": raw,
        **changes,
    }
    if channel["connected"] is not True or kind in ("waveform", "image"):
        for key in ("raw", "display", "opened"):
            del channel[key]
    return channel


def _record(*channels: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """A record with one widget per channel."""
    widgets = [_widget(f"w{i}", channel) for i, channel in enumerate(channels)]
    return record_document(**{"target": TARGET, "screen": _screen(), "widgets": widgets} | changes)


def _screen(category: str = "library") -> dict[str, Any]:
    return {
        "category": category,
        "id": "sr/rf-overview",
        "rev": "3f2a9c1",
        "title": "RF overview",
        "macros": {"SECTOR": "4"},
        "source": None,
    }


def _tool_record(*taken_on: Any, **changes: Any) -> dict[str, Any]:
    """A Waveform record taken on ``TARGET`` with one curve per item of *taken_on*.

    ``"here"`` is a curve measured in the view; anything else is the target of a
    curve that came from an earlier record.
    """
    record = json.loads((TOOL_RECORDS / "waveform.json").read_text(encoding="utf-8"))
    measured = record["curves"][0]
    earlier = {
        "source": "2-2026-12-20-b",
        "valueSource": "live",
        "capturedAt": "2026-12-20T11:20:05.250Z",
    }
    record["curves"] = [
        measured
        | {"id": f"c{i}", "recorded": None if where == "here" else earlier | {"target": where}}
        for i, where in enumerate(taken_on or ("here",))
    ]
    return record | {"target": TARGET, "statistics": []} | changes


#: What the viewer's own server says of its tools.
VIEWER_CONFIG = {
    "apiUrl": "api",
    "waveform": {
        "path": "trace/waveform.html",
        "query": "",
        "records": {"settingsVersions": [1]},
    },
}

#: Configurations that cannot open the record above, each with the reason.
CANNOT_OPEN = {
    "no such tool": ({"apiUrl": "api"}, "tool_missing"),
    "a tool that is off": ({"waveform": None, "apiUrl": "api"}, "tool_missing"),
    "a tool without records": (
        {"waveform": {"path": "trace/waveform.html", "query": ""}},
        "tool_missing",
    ),
    "records of another tool": (
        {"trace": VIEWER_CONFIG["waveform"], "waveform": {"path": "trace/waveform.html"}},
        "tool_missing",
    ),
    "another settings version": (
        {"waveform": {"path": "trace/waveform.html", "records": {"settingsVersions": [2, 3]}}},
        "settings_version",
    ),
}

#: Answers of the viewer that say nothing about its tools.
NO_CONFIG = {
    "unreachable": httpx.ConnectError("down"),
    "failing": httpx.Response(500),
    "no JSON": httpx.Response(200, content=b"<html>"),
    "no object": httpx.Response(200, json=["no configuration"]),
}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The terminal on target ``va`` with the viewer and the logbook behind it, driven by alice."""
    monkeypatch.setattr(value_sets, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(proxy, "served_target", lambda: "va")
    monkeypatch.setattr(proxy, "acting_identity", lambda: "alice")
    workspace = tmp_path / "_agent_data"
    workspace.mkdir()
    entries: dict[str, Any] = {}
    files: dict[str, Any] = {}
    repository = SimpleNamespace(
        get_entry=AsyncMock(side_effect=entries.get),
        get_attachment_original=AsyncMock(side_effect=files.get),
    )
    logbook = routes_app(SimpleNamespace(repository=repository))

    def log(*records: dict[str, Any], entry: str = ENTRY) -> None:
        parsed = [parse_record(_bytes(record)) for record in records]
        assert None not in parsed, "the logbook would not keep this record"
        digests = [digest(r, n=n, attachment=ATT_ID) for n, r in enumerate(parsed, 1)]
        entries[entry] = attachment_entry([], metadata={"screen_records": digests})
        files[ATT_ID] = {"filename": "screen-records.json", "data": write_record_list(parsed)}

    for app, test_client in panel_app(workspace, []):
        setattr(app.state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], VIEWER)
        setattr(app.state, _PANEL_STATE_MAP["ariel"], LOGBOOK)
        test_client.state = app.state
        test_client.upstream = _upstream(app, logbook)
        test_client.config = httpx.Response(200, json=VIEWER_CONFIG)
        test_client.upstream.side_effect = _with_config(test_client)
        test_client.log = log
        _serve(monkeypatch, "va")
        yield test_client


def _with_config(client):
    """The upstream of *client*, with a viewer that answers only its configuration."""
    to_logbook = client.upstream.side_effect

    async def request(**kwargs):
        if not kwargs["url"].startswith(VIEWER):
            return await to_logbook(**kwargs)
        assert kwargs["url"] == f"{VIEWER}/config.json"
        if isinstance(client.config, Exception):
            raise client.config
        return client.config

    return request


def _serve(monkeypatch: pytest.MonkeyPatch, target: str | None) -> None:
    """Point the terminal's control context at *target*; ``None`` is no context."""
    context = None if target is None else SimpleNamespace(target=target, generation=7)
    monkeypatch.setattr(proxy.control_context, "read_record", lambda: context)


def _ask(client, source: str = f"1-{ENTRY}") -> dict[str, Any]:
    response = client.get(f"{ROUTE}/{source}")
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def _values(client, *channels: dict[str, Any]) -> dict[str, Any]:
    client.log(_record(*channels))
    return _ask(client)["values"]


def test_a_logged_screen_gives_its_setpoint_values(client) -> None:
    client.log(
        _record(
            _channel("RF:AMP", raw=0.25, display="0.250 MV"),
            _channel("RF:MODE", kind="enum", raw=2, display="Tuned"),
            _channel("RF:NOTE", kind="string", raw="ok", display="ok"),
            _channel("RF:GATES", raw=5, display="On", bit=2),
            _channel("RF:GATES", raw=5, display="On", bit=0),
            _channel("RF:GATES", raw=5, display="On", bit=2),
        )
    )

    # The record was taken at generation 3; the terminal is at 7.
    assert _ask(client) == {
        "source": f"1-{ENTRY}",
        "target": TARGET,
        "screen": {"category": "library", "id": "sr/rf-overview"},
        "macros": {"SECTOR": "4"},
        "values": {
            "RF:AMP": {"kind": "scalar", "raw": 0.25, "display": "0.250 MV", "bits": None},
            "RF:MODE": {"kind": "enum", "raw": 2, "display": "Tuned", "bits": None},
            "RF:NOTE": {"kind": "string", "raw": "ok", "display": "ok", "bits": None},
            "RF:GATES": {"kind": "scalar", "raw": 5, "display": "On", "bits": [0, 2]},
        },
        "truncated": False,
    }


def test_one_whole_value_widget_makes_the_channel_whole(client) -> None:
    values = _values(
        client,
        _channel("A", raw=5, display="5", bit=0),
        _channel("A", raw=5, display="5"),
    )

    assert values == {"A": {"kind": "scalar", "raw": 5, "display": "5", "bits": None}}


def test_a_display_the_widgets_do_not_agree_on_is_left_out(client) -> None:
    values = _values(
        client,
        _channel("A", raw=5, display="On", bit=0),
        _channel("A", raw=5, display="Off", bit=1),
    )

    assert values == {"A": {"kind": "scalar", "raw": 5, "bits": [0, 1]}}


def test_command_and_readback_entries_never_count(client) -> None:
    values = _values(
        client,
        _channel("A", raw=5, display="On", bit=1),
        _channel("A", raw=5, display="Reset", write="command", bit=7),
        _channel("A", raw=5, display="5.0", write=None),
        _channel("PRESS", write="command"),
        _channel("READBACK", write=None),
    )

    assert values == {"A": {"kind": "scalar", "raw": 5, "display": "On", "bits": [1]}}


@pytest.mark.parametrize(
    "changes",
    [
        {"raw": "NaN"},
        {"raw": "Infinity"},
        {"raw": "-Infinity"},
        {"raw": True},
        {"local": True},
        {"connected": False},
        {"connected": None},
        {"kind": "waveform", "shape": [8], "connected": False},
    ],
    ids=str,
)
def test_a_value_that_cannot_be_put_back_is_left_out(client, changes) -> None:
    assert _values(client, _channel("A", **changes), _channel("B")).keys() == {"B"}


@pytest.mark.parametrize("kind", ["waveform", "image"])
def test_an_array_setpoint_is_named_without_a_value(client, kind) -> None:
    table = _channel("TABLE", kind=kind, shape=[8])

    values = _values(client, table, _channel("A"), table)

    assert values.keys() == {"TABLE", "A"}
    assert values["TABLE"] == {"kind": kind}


def test_an_array_that_is_only_read_is_not_named(client) -> None:
    trace = _channel("TRACE", kind="waveform", shape=[8], write=None)

    assert _values(client, trace, _channel("A")).keys() == {"A"}


def test_a_logged_write_gives_no_value(client) -> None:
    head = {"at": "2026-12-21T16:01:00.000Z", "outcome": "confirmed"}
    array = {"length": 8, "changed": [{"index": 3, "old": 1, "new": 2}], "more": 0}
    writes = [
        head | {"channel": "TABLE", "array": array},
        head | {"channel": "A", "old": 1, "new": 2},
    ]
    table = _channel("TABLE", kind="waveform", shape=[8])
    client.log(_record(table, _channel("A", raw=3), writes=writes))

    values = _ask(client)["values"]

    assert values["TABLE"] == {"kind": "waveform"}
    assert values["A"]["raw"] == 3


def test_a_number_beyond_the_finite_range_is_left_out(client) -> None:
    assert _values(client, _channel("A", raw=10**400), _channel("B")).keys() == {"B"}


def test_widgets_that_recorded_different_values_give_none(client) -> None:
    values = _values(client, _channel("A", raw=1), _channel("A", raw=2), _channel("B"))

    assert values.keys() == {"B"}


def test_each_record_of_an_entry_is_its_own_source(client) -> None:
    client.log(_record(_channel("A", raw=1)), _record(_channel("B", raw=2)))

    assert _ask(client, f"1-{ENTRY}")["values"].keys() == {"A"}
    second = _ask(client, f"2-{ENTRY}")
    assert second["source"] == f"2-{ENTRY}"
    assert second["values"].keys() == {"B"}


def test_a_cut_record_says_so(client) -> None:
    cut = {"maxBytes": 1048576, "stages": [1], "droppedWidgets": 3, "droppedWrites": 0}
    client.log(_record(_channel("A"), truncated=cut))

    assert _ask(client)["truncated"] is True


@pytest.mark.parametrize("source", [f"3-{ENTRY}", "1-missing", f"0-{ENTRY}", ENTRY[4:], "1-", "x"])
def test_a_source_that_names_no_record_is_not_found(client, source: str) -> None:
    client.log(_record(_channel("A")))

    assert _ask(client, source) == {"source": source, "refused": "not_found"}


def test_an_entry_id_stays_one_segment_of_the_logbooks_path(client) -> None:
    source = "1-a/b?c#d"

    assert _ask(client, "1-a%2Fb%3Fc%23d") == {"source": source, "refused": "not_found"}
    (call,) = client.upstream.await_args_list
    assert call.kwargs["url"] == f"{LOGBOOK}/api/entries/a%2Fb%3Fc%23d/screen-records/1"

    client.upstream.reset_mock()
    assert _ask(client, "1-%2E%2E")["refused"] == "not_found"
    assert client.upstream.await_count == 0


@pytest.mark.parametrize("value_source", ["mock", "fixture"])
def test_a_record_without_live_values_is_refused(client, value_source: str) -> None:
    client.log(_record(_channel("A"), valueSource=value_source, target=None))

    assert _ask(client) == {"source": f"1-{ENTRY}", "refused": "not_live"}


def test_a_draft_screen_is_refused(client) -> None:
    client.log(_record(_channel("A"), screen=_screen("drafts")))

    assert _ask(client) == {
        "source": f"1-{ENTRY}",
        "target": TARGET,
        "refused": "draft_screen",
    }


@pytest.mark.parametrize("binding", ["live@7", "va", "fallback", "unservable", "va@", "@3", None])
def test_a_record_of_another_target_or_without_one_is_refused(client, binding) -> None:
    target = {"label": "Elsewhere", "binding": binding}
    client.log(_record(_channel("A"), target=target))

    assert _ask(client) == {
        "source": f"1-{ENTRY}",
        "target": target,
        "refused": "other_target",
    }


def test_a_live_record_without_a_target_is_refused(client) -> None:
    client.log(_record(_channel("A"), target=None))

    assert _ask(client) == {"source": f"1-{ENTRY}", "refused": "other_target"}


@pytest.mark.parametrize("served", [None, "live"])
def test_a_terminal_on_another_target_or_on_none_refuses(client, monkeypatch, served) -> None:
    client.log(_record(_channel("A")))
    _serve(monkeypatch, served)

    assert _ask(client)["refused"] == "other_target"


def test_the_logbook_is_asked_as_the_caller(client) -> None:
    client.log(_record(_channel("A")))
    client.get(f"{ROUTE}/1-{ENTRY}", headers={"X-Osprey-Owner": "mallory"})

    (call,) = client.upstream.await_args_list
    sent = _lower(call.kwargs["headers"])
    assert call.kwargs["method"] == "GET"
    assert sent["x-osprey-owner"] == "alice"
    assert sent["x-osprey-caller"] == "panel"
    assert "cookie" not in sent


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ConnectError("down"),
        httpx.Response(500, json={"detail": "database down"}),
        httpx.Response(302, headers={"location": "/login"}),
        httpx.Response(200, json=["no record"]),
        httpx.Response(200, json={"format": "something-else"}),
    ],
    ids=["unreachable", "failing", "redirect", "no object", "no record"],
)
def test_a_logbook_without_a_usable_answer_is_an_error(client, reply) -> None:
    client.upstream.reply = reply
    response = client.get(f"{ROUTE}/1-{ENTRY}")

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "logbook_unavailable"


def test_a_refusal_of_the_logbook_keeps_its_reason(client) -> None:
    client.upstream.reply = httpx.Response(403, json={"detail": "Not yours.", "code": "forbidden"})
    response = client.get(f"{ROUTE}/1-{ENTRY}")

    assert response.status_code == 403
    assert response.json() == {"detail": {"code": "forbidden", "detail": "Not yours."}}


def test_the_viewer_is_told_the_route(client) -> None:
    assert client.get(CONFIG).json()["recordRestore"] == {"path": "record-restore"}


@pytest.mark.parametrize("without", ["no logbook", "withheld logbook"])
def test_without_the_logbook_panel_there_is_neither_key_nor_route(client, without: str) -> None:
    client.log(_record(_channel("A")))
    if without == "no logbook":
        setattr(client.state, _PANEL_STATE_MAP["ariel"], None)
    else:
        client.state.custom_panels = [{"id": "ariel", "url": LOGBOOK, "access": ["user:bob"]}]

    assert "recordRestore" not in client.get(CONFIG).json()
    client.upstream.reset_mock()
    assert client.get(f"{ROUTE}/1-{ENTRY}").status_code == 404
    assert client.upstream.await_count == 0


def test_without_the_viewer_there_is_no_route(client) -> None:
    setattr(client.state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], None)

    assert client.get(f"{ROUTE}/1-{ENTRY}").status_code == 404


def _asked(client) -> list[str]:
    return [call.kwargs["url"] for call in client.upstream.await_args_list]


def test_a_logged_tool_view_gives_its_whole_record(client) -> None:
    record = _tool_record()
    client.log(record)

    # The record was taken at generation 3; the terminal is at 7. There are no
    # setpoint values beside it.
    assert _ask(client) == {
        "source": f"1-{ENTRY}",
        "targets": [TARGET],
        "sameTarget": True,
        "record": record,
    }


VA_LATER = {"label": "Virtual accelerator", "binding": "va@7"}
UNKNOWN = {"label": None, "binding": None}


@pytest.mark.parametrize(
    ("taken_on", "target", "targets", "same_target"),
    [
        (["here"], TARGET, [TARGET], True),
        (["here"], ELSEWHERE, [ELSEWHERE], False),
        (["here"], None, [UNKNOWN], False),
        (["here"], {"label": "va", "binding": "va"}, [{"label": "va", "binding": "va"}], False),
        # The record's own target describes none of the data.
        ([TARGET, TARGET], ELSEWHERE, [TARGET], True),
        ([ELSEWHERE, ELSEWHERE], TARGET, [ELSEWHERE], False),
        ([TARGET, ELSEWHERE], TARGET, [TARGET, ELSEWHERE], False),
        ([None], TARGET, [UNKNOWN], False),
        (["here", ELSEWHERE], TARGET, [TARGET, ELSEWHERE], False),
        (["here", TARGET], ELSEWHERE, [ELSEWHERE, TARGET], False),
        (["here", None], TARGET, [TARGET, UNKNOWN], False),
        # Another generation is the same target.
        (["here", VA_LATER], TARGET, [TARGET], True),
    ],
    ids=[
        "measured here",
        "measured elsewhere",
        "measured without a target",
        "measured on a target without a generation",
        "all recorded here",
        "all recorded elsewhere",
        "all recorded on two targets",
        "recorded without a target",
        "measured here and recorded elsewhere",
        "measured elsewhere and recorded here",
        "measured here and recorded without a target",
        "two generations of one target",
    ],
)
def test_a_tool_record_names_every_target_of_its_data(
    client, taken_on, target, targets, same_target
) -> None:
    record = _tool_record(*taken_on, target=target)
    client.log(record)

    answer = _ask(client)

    assert (answer["targets"], answer["sameTarget"]) == (targets, same_target)
    assert answer["record"] == record


def test_a_tool_view_without_curves_was_taken_on_no_target(client) -> None:
    client.log(_tool_record(curves=[]))

    answer = _ask(client)

    assert (answer["targets"], answer["sameTarget"]) == ([], True)


@pytest.mark.parametrize("served", [None, "live"])
def test_a_tool_record_is_handed_over_on_any_target(client, monkeypatch, served) -> None:
    record = _tool_record()
    client.log(record)
    _serve(monkeypatch, served)

    answer = _ask(client)

    assert answer["sameTarget"] is False
    assert answer["record"] == record


@pytest.mark.parametrize("value_source", ["mock", "fixture"])
def test_a_tool_record_without_live_values_is_handed_over(client, value_source: str) -> None:
    client.log(_tool_record(valueSource=value_source, target=None))

    assert _ask(client)["record"]["valueSource"] == value_source


@pytest.mark.parametrize(("config", "reason"), CANNOT_OPEN.values(), ids=CANNOT_OPEN)
def test_a_tool_record_the_viewer_cannot_open_is_refused(client, config, reason) -> None:
    client.log(_tool_record("here", ELSEWHERE))
    client.config = httpx.Response(200, json=config)

    assert _ask(client) == {
        "source": f"1-{ENTRY}",
        "targets": [TARGET, ELSEWHERE],
        "refused": reason,
    }


@pytest.mark.parametrize("reply", NO_CONFIG.values(), ids=NO_CONFIG)
def test_a_viewer_that_does_not_answer_is_an_error_not_a_missing_tool(client, reply) -> None:
    client.log(_tool_record())
    client.config = reply
    response = client.get(f"{ROUTE}/1-{ENTRY}")

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "viewer_unavailable"


def test_half_a_character_pair_in_a_recorded_text_is_handed_over(client) -> None:
    record = _tool_record(summary=["\ud83d"])
    client.upstream.side_effect = [
        httpx.Response(200, content=json.dumps(record)),
        client.config,
    ]

    assert _ask(client)["record"]["summary"] == ["\ud83d"]


def test_the_viewer_is_asked_only_about_a_tool_record(client) -> None:
    client.log(_record(_channel("A")), _tool_record())
    records = f"{LOGBOOK}/api/entries/{ENTRY}/screen-records"

    _ask(client, f"1-{ENTRY}")
    assert _asked(client) == [f"{records}/1"]

    client.upstream.reset_mock()
    _ask(client, f"2-{ENTRY}")
    assert _asked(client) == [f"{records}/2", f"{VIEWER}/config.json"]
