"""Tests for the shared interface app-setup helper."""

from __future__ import annotations

from fastapi import FastAPI

from osprey.interfaces._app_setup import configure_interface_app


def _configure(static_dir) -> FastAPI:
    app = FastAPI()
    configure_interface_app(app, static_dir=static_dir)
    return app


class TestStaticMounts:
    def test_static_mount_registered_last(self, tmp_path):
        # The /static catch-all must come after the more specific mounts so
        # Starlette (declaration-order matching) resolves /static/fonts first.
        app = _configure(tmp_path)
        mount_paths = [route.path for route in app.routes if hasattr(route, "app")]
        assert mount_paths.index("/static/fonts") < mount_paths.index("/static")
        assert mount_paths.index("/design-system") < mount_paths.index("/static")

    def test_accepts_str_static_dir(self, tmp_path):
        app = _configure(str(tmp_path))
        mount_paths = {route.path for route in app.routes if hasattr(route, "app")}
        assert "/static" in mount_paths
