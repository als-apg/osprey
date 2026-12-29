"""Whether a logged screen or tool view can be opened again, answered to the logbook's reader.

The terminal reads the record from the logbook as the caller. It looks a screen
up in the viewer's manifest and a tool in the viewer's configuration. The
logbook is its real record route; the viewer here answers only those two.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import httpx
import pytest

from osprey.interfaces.web_terminal.routes import proxy
from osprey.interfaces.web_terminal.routes.proxy import _PANEL_STATE_MAP
from osprey.profiles.sidecar_panels import CANOPY_PANEL_ID

from ._proxy_fakes import _lower
from .test_record_restore_route import (
    CANNOT_OPEN,
    ELSEWHERE,
    ENTRY,
    LOGBOOK,
    NO_CONFIG,
    TARGET,
    VIEWER,
    _asked,
    _channel,
    _record,
    _screen,
    _serve,
    _tool_record,
)
from .test_record_restore_route import client as terminal  # noqa: F401

ROUTE = "/panel/ariel/api/screen-status"
SOURCE = f"1-{ENTRY}"
SCREEN_PATH = "/panel/canopy/embed/library/sr/rf-overview"
TOOL_PATH = "/panel/canopy/embed/@waveform"


def _listed(category: str = "library", screen_id: str = "sr/rf-overview", **changes: Any) -> dict:
    """A manifest entry, by default the recorded screen at its recorded revision."""
    return {"id": screen_id, "kind": "ir", "category": category, "rev": "3f2a9c1", **changes}


@pytest.fixture
def client(terminal):  # noqa: F811
    """The terminal, with a viewer that lists the recorded screen."""
    others = terminal.upstream.side_effect
    terminal.manifest = httpx.Response(200, json={"screens": [_listed()]})

    async def request(**kwargs):
        if kwargs["url"] != f"{VIEWER}/drafts/manifest.json":
            return await others(**kwargs)
        if isinstance(terminal.manifest, Exception):
            raise terminal.manifest
        return terminal.manifest

    terminal.upstream.side_effect = request
    return terminal


def _list(client, *entries: Any) -> None:
    client.manifest = httpx.Response(200, json={"screens": list(entries)})


def _ask(client, source: str = SOURCE) -> dict[str, Any]:
    response = client.get(f"{ROUTE}/{source}")
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def _query(url: str) -> list[tuple[str, str]]:
    """The URL's parameters as the viewer's URLSearchParams reads them."""
    return parse_qsl(urlsplit(url).query, keep_blank_values=True, strict_parsing=True)


def _asked_viewer(client) -> bool:
    return any(url.startswith(VIEWER) for url in _asked(client))


def test_a_library_screen_can_be_reopened_and_restored(client) -> None:
    client.log(_record(_channel("A")))

    view = "_canopyView=%7B%22tabs%22%3A%7B%7D%7D"
    assert _ask(client) == {
        "source": SOURCE,
        "panel": True,
        "screen": "library",
        "changed": False,
        "sameTarget": True,
        "reopenUrl": f"{SCREEN_PATH}?SECTOR=4&{view}",
        "restoreUrl": f"{SCREEN_PATH}?SECTOR=4&{view}&_canopyRestore={SOURCE}",
    }
    assert f"{VIEWER}/config.json" not in _asked(client)


def test_macros_and_view_are_encoded_as_the_viewer_reads_them(client) -> None:
    macros = {"P": "SR:C01-MG{Q:1}", "a b": "1+1=2&x#%41", "é": "", "SECTOR": "4"}
    view = {"tabs": {"#tabs": 2, "/0:emb&ed é#t+1": 0}}
    screen = _screen() | {"id": "sr/rf overview?#1", "macros": macros}
    client.log(_record(_channel("A"), screen=screen, view=view))
    _list(client, _listed(screen_id=screen["id"]))

    answer = _ask(client)

    for url in (answer["reopenUrl"], answer["restoreUrl"]):
        assert url.isascii()
        parts = urlsplit(url)
        assert parts.path == "/panel/canopy/embed/library/sr/rf%20overview%3F%231"
        assert parts.fragment == ""
        query = dict(_query(url))
        assert json.loads(query.pop("_canopyView")) == view
        assert query.pop("_canopyRestore", None) == (
            SOURCE if url == answer["restoreUrl"] else None
        )
        assert query == macros


def test_the_view_keeps_the_tabs_of_screens_drawn_by_a_rule_or_on_hover(client) -> None:
    view = {"tabs": {"/-:detail#tabs": 1, "/0:cav/hover:lamp#tabs": 2}}
    client.log(_record(_channel("A"), view=view))

    assert json.loads(dict(_query(_ask(client)["restoreUrl"]))["_canopyView"]) == view


def test_a_macro_cannot_stand_in_for_the_viewers_own_parameters(client) -> None:
    macros = {"_canopyRestore": "9-other", "_canopyView": "{}", "_canopyChrome": "0", "S": "4"}
    client.log(_record(_channel("A"), screen=_screen() | {"macros": macros}))

    answer = _ask(client)

    view = ("_canopyView", '{"tabs":{}}')
    assert _query(answer["reopenUrl"]) == [("S", "4"), view]
    assert _query(answer["restoreUrl"]) == [("S", "4"), view, ("_canopyRestore", SOURCE)]


def test_a_macro_that_is_no_valid_text_still_gives_a_url(client) -> None:
    macros = {"S": "\ud800"}
    record = _record(_channel("A"), screen=_screen() | {"macros": macros})
    client.upstream.reply = httpx.Response(200, content=json.dumps(record))

    assert _query(_ask(client)["reopenUrl"])[0] == ("S", "?")


def test_the_urls_carry_the_terminals_prefix(client, monkeypatch) -> None:
    client.log(_record(_channel("A")))
    monkeypatch.setattr(proxy, "compute_url_prefix", lambda: "/u/alice")

    answer = _ask(client)

    assert answer["reopenUrl"].startswith(f"/u/alice{SCREEN_PATH}?")
    assert answer["restoreUrl"].startswith(f"/u/alice{SCREEN_PATH}?")


@pytest.mark.parametrize(
    ("recorded", "current", "changed"),
    [("a", "a", False), ("a", "b", True), (None, "b", None), ("a", None, None)],
)
def test_a_changed_screen_is_told_when_both_revisions_are_known(
    client, recorded, current, changed
) -> None:
    client.log(_record(_channel("A"), screen=_screen() | {"rev": recorded}))
    _list(client, _listed(rev=current))

    answer = _ask(client)

    assert answer["changed"] is changed
    assert answer["reopenUrl"] and answer["restoreUrl"]


def test_a_screen_no_longer_in_the_library_gets_no_url(client) -> None:
    client.log(_record(_channel("A")))
    _list(client, "x", {}, _listed("drafts"), _listed(screen_id="sr/other"))

    assert _ask(client) == {
        "source": SOURCE,
        "panel": True,
        "screen": "missing",
        "changed": None,
        "sameTarget": True,
        "reopenUrl": None,
        "restoreUrl": None,
    }


def test_a_draft_screen_gets_no_url(client) -> None:
    client.log(_record(_channel("A"), screen=_screen("drafts")))
    _list(client, _listed("drafts"))

    answer = _ask(client)

    assert (answer["panel"], answer["screen"], answer["changed"]) == (True, "draft", None)
    assert answer["reopenUrl"] is None
    assert answer["restoreUrl"] is None


@pytest.mark.parametrize("served", [None, "live"])
def test_on_another_target_the_screen_is_only_reopened(client, monkeypatch, served) -> None:
    client.log(_record(_channel("A")))
    _serve(monkeypatch, served)

    answer = _ask(client)

    assert answer["sameTarget"] is False
    assert answer["reopenUrl"]
    assert answer["restoreUrl"] is None


@pytest.mark.parametrize(
    ("changes", "same_target"),
    [
        ({"valueSource": "mock", "target": None}, False),
        ({"valueSource": "fixture", "target": TARGET}, True),
        ({"target": {"label": "Elsewhere", "binding": "fallback"}}, False),
    ],
)
def test_a_record_that_cannot_be_restored_is_only_reopened(client, changes, same_target) -> None:
    client.log(_record(_channel("A"), **changes))

    answer = _ask(client)

    assert answer["sameTarget"] is same_target
    assert answer["reopenUrl"]
    assert answer["restoreUrl"] is None


def _without_viewer(client, how: str) -> None:
    if how == "no viewer":
        setattr(client.state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], None)
    else:
        client.state.custom_panels = [
            {"id": CANOPY_PANEL_ID, "url": VIEWER, "access": ["user:bob"]}
        ]


@pytest.mark.parametrize("without", ["no viewer", "withheld viewer"])
@pytest.mark.parametrize(("category", "screen"), [("library", None), ("drafts", "draft")])
def test_a_caller_without_the_canopy_panel_gets_no_url(client, without, category, screen) -> None:
    client.log(_record(_channel("A"), screen=_screen(category)))
    _without_viewer(client, without)

    assert _ask(client) == {
        "source": SOURCE,
        "panel": False,
        "screen": screen,
        "changed": None,
        "sameTarget": True,
        "reopenUrl": None,
        "restoreUrl": None,
    }
    assert not _asked_viewer(client)


def test_each_record_of_an_entry_has_its_own_answer(client) -> None:
    other = _screen() | {"id": "sr/other"}
    client.log(_record(_channel("A")), _record(_channel("B"), screen=other))

    assert _ask(client)["screen"] == "library"
    assert _ask(client, f"2-{ENTRY}")["screen"] == "missing"


@pytest.mark.parametrize("source", [f"3-{ENTRY}", "1-missing", "x"])
def test_a_source_that_names_no_record_is_not_found(client, source: str) -> None:
    client.log(_record(_channel("A")))
    response = client.get(f"{ROUTE}/{source}")

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "not_found"


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ConnectError("down"),
        httpx.Response(500),
        httpx.Response(200, json=["no manifest"]),
        httpx.Response(200, json={"screens": None}),
    ],
    ids=["unreachable", "failing", "no object", "no screens"],
)
def test_a_library_that_does_not_answer_is_an_error_not_a_missing_screen(client, reply) -> None:
    client.log(_record(_channel("A")))
    client.manifest = reply
    response = client.get(f"{ROUTE}/{SOURCE}")

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "viewer_unavailable"


def test_a_logbook_that_does_not_answer_is_an_error(client) -> None:
    client.upstream.reply = httpx.ConnectError("down")
    response = client.get(f"{ROUTE}/{SOURCE}")

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "logbook_unavailable"


def test_both_panels_are_asked_as_the_caller(client) -> None:
    client.log(_record(_channel("A")))
    client.get(f"{ROUTE}/{SOURCE}", headers={"X-Osprey-Owner": "mallory", "If-None-Match": '"x"'})

    calls = [call.kwargs for call in client.upstream.await_args_list]
    assert [call["url"].startswith(LOGBOOK) for call in calls] == [True, False]
    for call in calls:
        sent = _lower(call["headers"])
        assert call["method"] == "GET"
        assert sent["x-osprey-owner"] == "alice"
        assert sent["x-osprey-caller"] == "panel"
        assert "if-none-match" not in sent


@pytest.mark.parametrize("without", ["no logbook", "withheld logbook"])
def test_without_the_logbook_panel_there_is_no_route(client, without: str) -> None:
    client.log(_record(_channel("A")))
    if without == "no logbook":
        setattr(client.state, _PANEL_STATE_MAP["ariel"], None)
    else:
        client.state.custom_panels = [{"id": "ariel", "url": LOGBOOK, "access": ["user:bob"]}]

    assert client.get(f"{ROUTE}/{SOURCE}").status_code == 404
    assert client.upstream.await_count == 0


def test_a_tool_view_can_be_reopened_and_shown(client) -> None:
    client.log(_tool_record())

    assert _ask(client) == {
        "source": SOURCE,
        "panel": True,
        "kind": "tool",
        "sameTarget": True,
        "reason": None,
        "reopenUrl": f"{TOOL_PATH}?_canopyRecord={SOURCE}&_canopyShow=live",
        "showUrl": f"{TOOL_PATH}?_canopyRecord={SOURCE}&_canopyShow=recorded",
    }
    # The library is not asked about a tool.
    assert f"{VIEWER}/drafts/manifest.json" not in _asked(client)


def test_a_screen_of_an_entry_id_with_a_slash_can_be_reopened(client) -> None:
    client.upstream.reply = httpx.Response(200, json=_record(_channel("A")))

    answer = _ask(client, "1-a%2Fb")

    assert answer["source"] == "1-a/b"
    assert dict(_query(answer["restoreUrl"]))["_canopyRestore"] == "1-a/b"


def test_a_tools_urls_carry_the_prefix_and_any_entry_id(client, monkeypatch) -> None:
    entry = "a/b?c#d&e f"
    client.upstream.reply = httpx.Response(200, json=_tool_record())
    monkeypatch.setattr(proxy, "compute_url_prefix", lambda: "/u/alice")

    answer = _ask(client, "1-a%2Fb%3Fc%23d%26e%20f")

    for key, show in (("reopenUrl", "live"), ("showUrl", "recorded")):
        assert answer[key].startswith(f"/u/alice{TOOL_PATH}?")
        assert _query(answer[key]) == [("_canopyRecord", f"1-{entry}"), ("_canopyShow", show)]


@pytest.mark.parametrize(("config", "reason"), CANNOT_OPEN.values(), ids=CANNOT_OPEN)
def test_a_tool_view_the_viewer_cannot_open_gets_the_reason(client, config, reason) -> None:
    client.log(_tool_record())
    client.config = httpx.Response(200, json=config)

    assert _ask(client) == {
        "source": SOURCE,
        "panel": True,
        "kind": "tool",
        "sameTarget": True,
        "reason": reason,
        "reopenUrl": None,
        "showUrl": None,
    }


@pytest.mark.parametrize("without", ["no viewer", "withheld viewer"])
def test_a_caller_without_the_canopy_panel_gets_no_url_of_a_tool(client, without) -> None:
    client.log(_tool_record())
    _without_viewer(client, without)

    assert _ask(client) == {
        "source": SOURCE,
        "panel": False,
        "kind": "tool",
        "sameTarget": True,
        "reason": None,
        "reopenUrl": None,
        "showUrl": None,
    }
    assert not _asked_viewer(client)


@pytest.mark.parametrize(
    ("taken_on", "target", "same_target"),
    [
        (["here"], TARGET, True),
        (["here"], ELSEWHERE, False),
        (["here"], None, False),
        ([TARGET], ELSEWHERE, True),
        ([TARGET, ELSEWHERE], TARGET, False),
        (["here", ELSEWHERE], TARGET, False),
    ],
)
def test_a_tool_view_can_be_opened_on_any_target(client, taken_on, target, same_target) -> None:
    client.log(_tool_record(*taken_on, target=target))

    answer = _ask(client)

    assert answer["sameTarget"] is same_target
    assert answer["reopenUrl"] and answer["showUrl"]


@pytest.mark.parametrize("reply", NO_CONFIG.values(), ids=NO_CONFIG)
def test_a_viewer_that_does_not_answer_is_an_error_not_a_missing_tool(client, reply) -> None:
    client.log(_tool_record())
    client.config = reply
    response = client.get(f"{ROUTE}/{SOURCE}")

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "viewer_unavailable"
