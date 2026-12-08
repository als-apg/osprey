"""ARIEL's API router on a bare app, serving a given search service."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

from osprey.interfaces.ariel.api import routes


def routes_app(service: Any) -> FastAPI:
    """A routes-only app serving ``service``."""
    app = FastAPI()
    app.include_router(routes.router)
    app.state.ariel_service = service
    return app
