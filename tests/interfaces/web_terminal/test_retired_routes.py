"""The web terminal no longer writes its own configuration.

The deployment's files are the one place a setting is changed; the running
terminal only reads what was built from them. So the routes that edited the
render in place — ``/api/config``, ``/api/claude-setup`` and the hook debug
feed that shipped beside them — are gone, and every verb they answered now
answers 404, on the admin login as on any other. A 403 here would mean a route
still exists behind a gate; only a 404 says it is gone.
"""

from __future__ import annotations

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


def test_the_retired_routes_answer_404_on_the_admin_login(isolated_app):
    """Every retired verb answers 404 and the schema serves nothing under its prefix.

    The control: the app is up and on the admin login, so an admin-only write
    clears the gate and reaches its handler, which refuses a switch this process
    does not run with its own 404 detail, never the gate's 403. No gate can be
    what answers the retired routes.
    """
    with isolated_app() as client:
        client.app.state.config_panel_enabled = True
        control = client.post("/api/safety-switches/no-such-switch", json={"state": "on"})
        assert control.status_code != 403
        assert control.json()["detail"] == "unknown_switch"

        answered = {
            (method, path): client.request(method, path, json={}).status_code
            for method, path in RETIRED_ROUTES
        }
        assert answered == dict.fromkeys(RETIRED_ROUTES, 404)

        paths = client.app.openapi()["paths"]
        assert sorted(path for path in paths if path.startswith(RETIRED_PREFIXES)) == []
