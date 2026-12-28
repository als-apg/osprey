"""The application's backend: it reads the machine and holds the saved states.

There is no page: the panel is door-only and its view is in the Channels tab.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from machine_state_app import APP_NAME
from osprey.apps.sdk import configure_app

from .channels import read_list
from .compare import ListedChannel
from .live import LiveReader
from .past import PastReader
from .routes import add_routes


def create_app(listed: Sequence[ListedChannel] = ()) -> FastAPI:
    """Build the backend.

    Args:
        listed: The facility's list. Without one it says so and saves nothing.
    """
    live = LiveReader()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await live.close()

    app = FastAPI(title=APP_NAME, lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    add_routes(app, listed=listed, live=live, past=PastReader())
    # The application serves no page, so the static mount has no directory.
    configure_app(app, static_dir=Path(__file__).resolve().parent / "static")
    return app


def main() -> None:
    """Serve the application on the address the deployment hands it."""
    uvicorn.run(
        create_app(read_list()),
        host=os.environ.get("OSPREY_APP_BIND", "127.0.0.1"),
        port=int(os.environ["OSPREY_APP_PORT"]),
    )


if __name__ == "__main__":
    main()
