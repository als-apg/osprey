"""Whether a logged screen can be opened again, answered to the logbook's reader.

The terminal reads the record from the logbook as the caller and looks the
screen up in the viewer's manifest. The logbook is its real record route; the
viewer here answers only its manifest.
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
    ENTRY,
    LOGBOOK,
    TARGET,
    VIEWER,
    _channel,
    _record,
    _screen,
    _serve,
)
from .test_record_restore_route import client as terminal  # noqa: F401

ROUTE = "/panel/ariel/api/screen-status"
SOURCE = f"1-{ENTRY}"
SCREEN_PATH = "/panel/canopy/embed/library/sr/rf-overview"


def _listed(category: str = "library", screen_id: str = "sr/rf-overview", **changes: Any) -> dict:
    """A manifest entry, by default the recorded screen at its recorded revision."""
    return {"id": screen_id, "kind": "ir", "category": category, "rev": "3f2a9c1", **changes}


@pytest.fixture
def client(terminal):  # noqa: F811
    """The terminal, with a viewer that lists the recorded screen."""
    to_logbook = terminal.upstream.side_effect
    terminal.manifest = httpx.Response(200, json={"screens": [_listed()]})

    async def request(**kwargs):
        if not kwargs["url"].startswith(VIEWER):
            return await to_logbook(**kwargs)
        assert kwargs["url"] == f"{VIEWER}/drafts/manifest.json"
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
    return any(c.kwargs["url"].startswith(VIEWER) for c in client.upstream.await_args_list)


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


@pytest.mark.parametrize("without", ["no viewer", "withheld viewer"])
@pytest.mark.parametrize(("category", "screen"), [("library", None), ("drafts", "draft")])
def test_a_caller_without_the_canopy_panel_gets_no_url(client, without, category, screen) -> None:
    client.log(_record(_channel("A"), screen=_screen(category)))
    if without == "no viewer":
        setattr(client.state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], None)
    else:
        client.state.custom_panels = [
            {"id": CANOPY_PANEL_ID, "url": VIEWER, "access": ["user:bob"]}
        ]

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
