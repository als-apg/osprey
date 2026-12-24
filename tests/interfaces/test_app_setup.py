"""Tests for the shared interface app-setup helper."""

from __future__ import annotations

from fastapi import FastAPI

from osprey.interfaces._app_setup import configure_interface_app
from osprey.interfaces.common_middleware import WebAuthMiddleware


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


class TestMiddleware:
    def test_web_auth_middleware_present(self, tmp_path):
        # The auth gate must be installed on every interface app.
        app = _configure(tmp_path)
        classes = {mw.cls for mw in app.user_middleware}
        assert WebAuthMiddleware in classes

    def test_web_auth_middleware_is_outermost(self, tmp_path):
        # Added last => outermost => runs first, so it authenticates before any
        # other middleware or route sees the request. Starlette stores
        # user_middleware outermost-first.
        app = _configure(tmp_path)
        assert app.user_middleware[0].cls is WebAuthMiddleware
