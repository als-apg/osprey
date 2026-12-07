"""A door-only application panel: proxied at ``/panel/<id>/``, offered to nobody.

``web.panels.<id>.door_only`` is what the build projects for an application
whose manifest says ``panel.door_only``. The terminal forwards requests to the
panel's backend exactly as for any application panel, and names the panel in
no list a person or the agent picks a panel from.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from tests.interfaces.web_terminal._started_app import terminal_client

BACKEND = "http://127.0.0.1:9300"
SECTION = "/sections/proposals"


def _config(**door: object) -> dict:
    return {
        "web": {
            "panels": {
                "proposals": {
                    "label": "Proposals",
                    "url": BACKEND,
                    "app": "proposals",
                    "icon": "share",
                    "agent_routes": [{"method": "GET", "path": "/api/proposals"}],
                    **door,
                },
                "plots": {"label": "Plots", "url": "http://127.0.0.1:9301"},
            },
            "presets": {
                "Review": {"tabs": ["proposals"]},
                "Plots": {"tabs": ["plots"]},
            },
        }
    }


@pytest.fixture(params=[True, False], ids=["door-only", "offered"])
def terminal(request, workspace_dir):
    door = {"door_only": True} if request.param else {}
    with terminal_client(
        workspace_dir,
        patch("osprey_connectors.workspace.load_osprey_config", return_value=_config(**door)),
    ) as client:
        sent: list[tuple[str, str]] = []

        async def fake_request(*, method, url, headers, content, follow_redirects=True):  # noqa: ARG001
            sent.append((method, url))
            return httpx.Response(200, json={"items": []})

        client.app.state.proxy_client.request = AsyncMock(side_effect=fake_request)
        yield request.param, client, sent


def test_the_panel_list_offers_a_door_only_panel_nowhere(terminal):
    door_only, client, _sent = terminal
    listed = client.get("/api/panels").json()
    offered = not door_only
    assert ("proposals" in [cp["id"] for cp in listed["custom"]]) is offered
    assert ("proposals" in listed["visible"]) is offered
    assert ("proposals" in listed["loopback_ports"]) is offered
    assert ("Review" in [preset["name"] for preset in listed["presets"]]) is offered
    assert "plots" in listed["visible"]
    assert "Plots" in [preset["name"] for preset in listed["presets"]]


def test_the_page_names_a_door_only_panel_in_no_stamp(terminal):
    door_only, client, _sent = terminal
    page = client.get("/").text
    assert ("Proposals" in page) is not door_only
    assert "Plots" in page


def test_a_door_only_panel_cannot_be_focused_or_shown(terminal):
    door_only, client, _sent = terminal
    expected = 422 if door_only else 200
    assert client.post("/api/panel-focus", json={"panel": "proposals"}).status_code == expected
    shown = client.post("/api/panel-visibility", json={"panel": "proposals", "visible": True})
    assert shown.status_code == expected


def test_the_door_stays_open(terminal):
    _door_only, client, sent = terminal
    answer = client.get(f"/panel/proposals{SECTION}")
    assert answer.status_code == 200
    assert answer.json() == {"items": []}
    assert sent == [("GET", f"{BACKEND}{SECTION}")]
