"""Unit tests for the bluesky-web sidecar app shell.

Exercises the assembled FastAPI app (`bluesky_web/app.py`) rather than its
helpers directly: the healthcheck route, the two panel static mounts, and
import-cleanliness (no `bluesky`/`ophyd`/`tiled` at module scope).
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from osprey.interfaces.bluesky_web.app import _PANEL_MOUNTS, app

_HEAVY_MODULES = ("bluesky", "ophyd", "tiled")


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_every_mounted_panel_actually_serves(client: TestClient) -> None:
    """Each mount must return a real HTML shell, not the 404 an empty bundle
    directory yields (``app.py`` creates the directory before mounting it)."""
    for mount_path, bundle_dir in _PANEL_MOUNTS:
        response = client.get(f"{mount_path}/")
        assert response.status_code == 200, (
            f"bundle {bundle_dir!r} at {mount_path}/ returned {response.status_code}"
        )
        assert "text/html" in response.headers["content-type"], mount_path


def test_import_is_clean_of_heavy_control_system_deps() -> None:
    # Must run in a FRESH interpreter: an in-process ``sys.modules`` check is
    # polluted by any other test in the session that imported bluesky/ophyd/
    # tiled (e.g. the bluesky_bridge suite in a full ``pytest tests/`` run), so
    # proving bluesky_web.app's OWN import graph is clean requires isolation.
    check = (
        "import sys, osprey.interfaces.bluesky_web.app; "
        f"leaked=[m for m in {_HEAVY_MODULES!r} if m in sys.modules]; "
        "sys.exit('leaked: ' + ','.join(leaked) if leaked else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", check], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, (
        "osprey.interfaces.bluesky_web.app must not import a heavy control-system "
        f"dependency at module scope: {result.stdout}{result.stderr}"
    )
