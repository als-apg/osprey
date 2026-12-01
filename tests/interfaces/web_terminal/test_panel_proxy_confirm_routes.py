"""Confirm routes on the panel proxy.

A confirm route (``web.panels.<id>.confirm_routes``) is the write route of an
application tool that a person confirms on every call. The agent reaches it
with the panel token on every login that shows the application, whatever the
login's write tier. Nobody else gains anything: the operator's browser on an
unarmed login stays read-only, and the panel token reaches no other write
route.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from osprey.interfaces import web_auth
from osprey.interfaces.web_auth import WebCredentials
from osprey.interfaces.web_terminal.app import _load_panel_config
from osprey.interfaces.web_terminal.routes.proxy import application_panels
from osprey.profiles.sidecar_panels import ApplicationPanel, PanelRegistry
from tests.interfaces._asgi import OPERATOR_SECRET, PANEL_TOKEN
from tests.interfaces.web_terminal._proxy_fakes import panel_app

APP_NAME = "share"
PANEL_ID = "share"
STATUS = "/api/status"
PROPOSE = "/api/proposals"
OTHER_WRITE = "/api/settings"
LOGIN = "alice"
BACKEND = "http://127.0.0.1:9300"
BEARER = {"authorization": f"Bearer {PANEL_TOKEN}"}


def _panel() -> dict:
    """The application panel as ``_load_panel_config`` forwards it."""
    return {
        "id": PANEL_ID,
        "label": "SHARE",
        "url": BACKEND,
        "configDefined": True,
        "app": APP_NAME,
        "agentRoutes": [{"method": "GET", "path": STATUS}],
        "confirmRoutes": [{"method": "POST", "path": PROPOSE}],
    }


@pytest.fixture(autouse=True)
def _login(monkeypatch):
    monkeypatch.setenv("OSPREY_TERMINAL_USER", LOGIN)


@pytest.fixture(params=["never", "unreadable", "allowed"])
def terminal(request, workspace_dir, tmp_path):
    """The whole app on a login of each tier, with real credentials."""
    config = None
    if request.param != "unreadable":
        config = tmp_path / "config.yml"
        config.write_text(yaml.safe_dump({"control_system": {"writes": request.param}}))
    for app, _client in panel_app(workspace_dir, [_panel()]):
        app.state.config_path = config
        app.state.web_credentials = WebCredentials(
            operator_secret=OPERATOR_SECRET, panel_token=PANEL_TOKEN
        )
        sent: list[tuple[str, str]] = []

        async def fake_request(*, method, url, headers, content, follow_redirects=True, _s=sent):  # noqa: ARG001
            _s.append((method, url))
            return httpx.Response(200, json={"ok": True})

        app.state.proxy_client.request = AsyncMock(side_effect=fake_request)
        yield request.param, TestClient(app, client=("127.0.0.1", 54321)), sent


# --- the panel spec -------------------------------------------------------------


def _load(block: dict) -> dict:
    config = {"web": {"panels": {PANEL_ID: {"url": BACKEND, "app": APP_NAME, **block}}}}
    with patch("osprey_connectors.workspace.load_osprey_config", return_value=config):
        _enabled, (panel,), _default = _load_panel_config()
    return panel


def test_confirm_routes_are_forwarded_beside_the_agent_routes():
    panel = _load(
        {
            "agent_routes": [{"method": "GET", "path": STATUS}],
            "confirm_routes": [{"method": "post", "path": PROPOSE}],
        }
    )

    assert panel["agentRoutes"] == [{"method": "GET", "path": STATUS}]
    assert panel["confirmRoutes"] == [{"method": "POST", "path": PROPOSE}]
    assert "launchTokenEnv" not in panel


def test_a_panel_without_confirm_routes_declares_none():
    assert _load({})["confirmRoutes"] == []


@pytest.mark.parametrize(
    "routes",
    [
        [{"method": "GET", "path": PROPOSE}],
        [{"method": "HEAD", "path": PROPOSE}],
        [{"method": "POST", "path": "api/proposals"}],
        [{"method": "POST", "path": PROPOSE, "tool": "propose"}],
        "POST /api/proposals",
    ],
)
def test_a_confirm_route_that_is_not_a_write_route_refuses_at_boot(routes):
    with pytest.raises(ValueError, match=f"web.panels.{PANEL_ID}.confirm_routes"):
        _load({"confirm_routes": routes})


def test_confirm_routes_on_a_panel_naming_no_application_refuse_at_boot():
    config = {
        "web": {
            "panels": {
                PANEL_ID: {
                    "url": BACKEND,
                    "confirm_routes": [{"method": "POST", "path": PROPOSE}],
                }
            }
        }
    }
    with (
        patch("osprey_connectors.workspace.load_osprey_config", return_value=config),
        pytest.raises(ValueError, match="confirm_routes needs"),
    ):
        _load_panel_config()


# --- the panel token's table ------------------------------------------------------


def test_the_registry_holds_each_panels_confirm_routes():
    assert application_panels([_panel()]) == {
        PANEL_ID: ApplicationPanel(
            APP_NAME, (("GET", STATUS),), confirm_routes=(("POST", PROPOSE),)
        )
    }


def test_the_panel_token_is_admitted_to_exactly_the_declared_pairs():
    panels = PanelRegistry({}, application_panels([_panel()]))

    def tier(method: str, path: str):
        return web_auth.classify(method, f"/panel/{PANEL_ID}{path}", False, panels=panels)

    assert tier("POST", PROPOSE) is web_auth.Tier.PANEL
    assert tier("GET", STATUS) is web_auth.Tier.PANEL
    for method, path in [
        ("PUT", PROPOSE),
        ("DELETE", PROPOSE),
        ("GET", PROPOSE),
        ("POST", PROPOSE + "/1"),
        ("POST", PROPOSE + "/"),
        ("POST", OTHER_WRITE),
        ("POST", STATUS),
    ]:
        assert tier(method, path) is web_auth.Tier.OPERATOR, (method, path)


def test_a_registered_or_off_box_panel_declares_no_confirm_route():
    declared = {k: v for k, v in _panel().items() if k not in ("url", "configDefined")}
    panels = application_panels(
        [
            {**declared, "id": "registered", "url": BACKEND},
            {**declared, "id": "remote", "url": "http://forge.lan:3000", "configDefined": True},
        ]
    )
    assert panels == {}


# --- the hop --------------------------------------------------------------------


@pytest.mark.no_auth_seam
def test_the_agent_reaches_the_confirm_route_on_every_tier(terminal):
    _tier, client, sent = terminal

    response = client.post(f"/panel/{PANEL_ID}{PROPOSE}", headers=BEARER, json={"draft": "x"})

    assert response.status_code == 200
    assert sent == [("POST", f"{BACKEND}{PROPOSE}")]


@pytest.mark.no_auth_seam
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", OTHER_WRITE),
        ("PUT", PROPOSE),
        ("DELETE", PROPOSE),
        ("POST", PROPOSE + "/1"),
        ("POST", STATUS),
    ],
)
def test_the_agent_reaches_no_other_write_route(terminal, method, path):
    _tier, client, sent = terminal

    response = client.request(method, f"/panel/{PANEL_ID}{path}", headers=BEARER)

    assert response.status_code == 401
    assert sent == []


def test_the_operators_browser_gains_nothing_on_an_unarmed_login(terminal):
    """Admitted as the operator (the suite's auth seam), not on the panel token."""
    tier, client, sent = terminal

    response = client.post(f"/panel/{PANEL_ID}{PROPOSE}")

    if tier == "allowed":
        assert response.status_code == 200
        return
    assert response.status_code == 403
    assert f"'{APP_NAME}'" in response.text
    assert sent == []


@pytest.mark.no_auth_seam
def test_a_caller_with_no_credential_is_not_admitted(terminal):
    _tier, client, sent = terminal

    assert client.post(f"/panel/{PANEL_ID}{PROPOSE}").status_code == 401
    assert sent == []
