"""The web terminal no longer writes its own configuration.

The deployment's files are the one place a setting is changed; the running
terminal only reads what was built from them. So the routes that edited the
render in place — ``/api/config``, ``/api/claude-setup`` and the hook debug
feed that shipped beside them — are gone, and every verb they answered now
answers 404, on the admin login as on any other. A 403 here would mean a route
still exists behind a gate; only a 404 says it is gone.
"""

from __future__ import annotations

import pytest

#: Every verb the retired routes answered, as ``(METHOD, path)``.
RETIRED_ROUTES = [
    ("GET", "/api/config"),
    ("PUT", "/api/config"),
    ("PATCH", "/api/config"),
    ("GET", "/api/claude-setup"),
    ("PUT", "/api/claude-setup"),
    ("POST", "/api/claude-setup"),
    ("GET", "/api/hooks/debug-status"),
    ("GET", "/api/hooks/debug-log"),
]

#: The path prefixes the retired routes lived under; nothing is served there.
RETIRED_PREFIXES = ("/api/config", "/api/claude-setup", "/api/hooks")


@pytest.fixture
def admin_client(isolated_app):
    """The whole app, on the admin login, so no gate can be what answers."""
    with isolated_app() as client:
        client.app.state.config_panel_enabled = True
        yield client


@pytest.mark.parametrize(("method", "path"), RETIRED_ROUTES)
def test_a_retired_route_answers_404(admin_client, method, path):
    response = admin_client.request(method, path, json={})

    assert response.status_code == 404, f"{method} {path} answered {response.status_code}"


def test_the_schema_serves_nothing_under_a_retired_prefix(admin_client):
    paths = admin_client.app.openapi()["paths"]

    served = sorted(path for path in paths if path.startswith(RETIRED_PREFIXES))

    assert served == []


def test_the_admin_gate_lets_this_login_through(admin_client):
    """A control: the app is up and on the admin login, so no gate answers above.

    An admin-only write that clears the gate reaches the handler, which then
    refuses a switch this process does not run -- with its own 404 detail,
    never the gate's 403.
    """
    response = admin_client.post("/api/safety-switches/no-such-switch", json={"state": "on"})

    assert response.status_code != 403
    assert response.json()["detail"] == "unknown_switch"
