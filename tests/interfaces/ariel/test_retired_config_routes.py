"""ARIEL serves no settings editor: its config routes are gone, not gated."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from tests.interfaces.ariel._routes_app import routes_app


@pytest.mark.parametrize(
    ("method", "body"),
    [("GET", None), ("PUT", {"content": "project_name: replaced\n"})],
)
def test_config_route_answers_404(method, body, tmp_path):
    """``GET`` and ``PUT /api/config`` are not routes, so the app answers 404.

    The config file the app loaded is left as it was: nothing reads it out and
    nothing replaces it.
    """
    config_path = tmp_path / "config.yml"
    config_path.write_text("project_name: original\n")
    app = routes_app(MagicMock())
    app.state.config_path = config_path

    response = TestClient(app).request(method, "/api/config", json=body)

    assert response.status_code == 404
    assert config_path.read_text() == "project_name: original\n"


def test_no_config_path_is_registered():
    """No method of ``/api/config`` is left in the route table."""
    paths = routes_app(MagicMock()).openapi()["paths"]

    assert "/api/config" not in paths
