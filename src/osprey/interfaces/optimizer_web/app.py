"""The optimizer-web sidecar's FastAPI app: the OPTIMIZER panel bundle plus a
shared HTTP client onto the optimizer service.

Shaped like ``osprey.interfaces.bluesky_web.app``. What the app owns is serving
and plumbing: its container healthcheck, a default no-cache header, one
``httpx.AsyncClient`` and the resolved service URL on ``app.state`` for every
router to use, the start-up task that warms the knob-history cache, and the
mount that serves the panel bundle verbatim (its ``index.html`` included) plus
the shared design-system assets.

What it does NOT own is policy, with one exception: the relay lets only an
admin, from the panel, create, change, copy or delete an environment. Apart from
that the read proxy and the write relay pass the service's answers through
verbatim, and the service decides what a request may do. The relay adds the two
things only this process can: the owner the auth gate matched, and the launch
token on the routes the service asks it for.

The one state the sidecar keeps of its own is, per account, the stored runs
removed from the panel's history of runs (``hidden_runs``), in a file in its
``OSPREY_STATE_DIR``. The service has no delete: those runs stay there, and
only the panel's history leaves them out.

Panel mounts: ``panels/optimizer`` -> ``/optimizer``.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from osprey.interfaces._app_setup import configure_interface_app
from osprey.interfaces._media_types import PinnedTypeStaticFiles
from osprey.interfaces.optimizer_web import channels, hidden_runs, knob_history, read_proxy, relay
from osprey.optimizer_connection import OPTIMIZER_TIMEOUT_S, optimizer_url
from osprey.utils.direct_httpx import DirectAsyncClient

_PANELS_ROOT = Path(__file__).parent / "panels"

#: The bundle directory behind the OPTIMIZER panel.
_OPTIMIZER_PANEL_DIR = "optimizer"

# (mount path, bundle directory).
_PANEL_MOUNTS: tuple[tuple[str, str], ...] = (("/optimizer", _OPTIMIZER_PANEL_DIR),)

#: Timeout for every relayed call: the MCP server's, since a start or a status
#: read waits on machine reads the service itself cuts off only at 60-75 s.
_CLIENT_TIMEOUT = httpx.Timeout(OPTIMIZER_TIMEOUT_S, connect=5.0)

#: An idle connection is dropped before the service closes it. The service
#: (uvicorn) closes a connection idle for 5 s, and the panel polls every 5 s:
#: a request sent on a connection the service is closing gets no response.
_CLIENT_LIMITS = httpx.Limits(keepalive_expiry=2.0)


def resolve_service_url() -> str:
    """The optimizer base URL this sidecar relays to.

    ``OPTIMIZER_URL`` (the compose file sets it to the in-network service key)
    wins; otherwise the rendered config's ``services.optimizer.port``, through
    the same resolver the optimizer MCP server uses. An unreadable config reads
    as no config, so a dev checkout still starts.
    """
    config: dict[str, Any] | None
    try:
        from osprey_connectors.workspace import load_osprey_config

        config = load_osprey_config()
    except Exception:
        config = None
    return optimizer_url(config)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    from osprey_connectors.logger import configure_logging

    # Launched as `uvicorn ...:app`, bypassing every Osprey entry point.
    configure_logging()

    client = DirectAsyncClient(timeout=_CLIENT_TIMEOUT, limits=_CLIENT_LIMITS)
    _app.state.client = client
    _app.state.optimizer_url = resolve_service_url()
    # The knob histories of the runs the panel opens first, read in a task of
    # their own: a slow or unreadable archive or service never delays or fails
    # the start-up. Shutdown cancels it with any read it left in flight.
    warming = asyncio.create_task(
        knob_history.warm(client, _app.state.optimizer_url), name="knob-history-warm"
    )
    try:
        yield
    finally:
        await knob_history.stop(warming)
        await client.aclose()


app = FastAPI(title="OSPREY Optimizer", lifespan=_lifespan)


@app.middleware("http")
async def _no_cache(request, call_next):
    """Forbid browser caching on everything this sidecar serves.

    The bundle ships unversioned filenames and everything else is live JSON;
    see ``osprey.interfaces.bluesky_web.app._no_cache``. Filled in with
    ``setdefault``, so a route that set its own caching keeps it.
    """
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache, no-store, must-revalidate")
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


app.include_router(read_proxy.router)
app.include_router(relay.router)
app.include_router(channels.router)
app.include_router(hidden_runs.router)
app.include_router(knob_history.router)


for _mount_path, _panel_name in _PANEL_MOUNTS:
    _panel_dir = _PANELS_ROOT / _panel_name
    os.makedirs(_panel_dir, exist_ok=True)
    # ``html=True`` answers the bundle root (``/optimizer/``) with its
    # ``index.html``; the bare mount path redirects to the slash form, so the
    # page's relative ``css/`` and ``js/`` references resolve inside the bundle.
    app.mount(
        _mount_path,
        PinnedTypeStaticFiles(directory=_panel_dir, html=True),
        name=f"panel{_mount_path.replace('/', '-')}",
    )

# The shared design-system assets (/design-system, /static/fonts), served here
# because the panel proxy rewrites a panel's root-absolute references back to
# this service, exactly as for the Bluesky sidecar. Also installs the auth gate
# that stamps the owner the relay forwards.
configure_interface_app(app, static_dir=Path(__file__).parent / "static")
