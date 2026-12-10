"""The change-proposals service's routes, behind the deployment's gate.

The caller is the owner the gate stamped on the request
(``request.state[OWNER_STATE_KEY]``, from the credential-matched card), never a
header or a body field; the service is declared only in admin renders, so an
admitted owner is an admin. When the deployment names its admins, an owner
outside them is refused too. The request store is read, never written.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

import osprey.interfaces.change_proposals as package
from osprey.apps.sdk.forge import Forge, ForgeError, ForgeNotConfigured, from_env
from osprey.interfaces.change_proposals import (
    BASE_BRANCH_ENV,
    FORGE_PREFIX,
    NOT_SET_UP_STATUS,
    PREVIEW_ROUTE,
    PROFILE_DIR_ENV,
    PROPOSALS_ROUTE,
    SERVICE_NAME,
)
from osprey.interfaces.change_proposals.base import Place, fetch_tree
from osprey.interfaces.change_proposals.prepare import (
    Budget,
    Refused,
    locate,
    prepare,
    preview,
)
from osprey.interfaces.common_middleware import OWNER_STATE_KEY
from osprey.settings_changes.store import ADMINS_ENV, RequestStore, admins_from, store_root
from osprey.settings_registry import registry
from osprey.utils.owner_header import owner_from_header

__all__ = ["create_app"]

#: The branch pull requests are opened against when the deployment names none.
DEFAULT_BASE_BRANCH = "main"
#: What a deployment that names no forge is told.
NOT_SET_UP = "pull requests are not set up for this deployment"


def forge_from_env(env: Mapping[str, str]) -> Forge:
    """The forge the container's ``CHANGE_PROPOSALS_*`` variables name.

    Raises:
        ForgeNotConfigured: The variables name no forge, or name one wrongly.
    """
    return from_env(env, prefix=FORGE_PREFIX, profile_env_key=None, not_set_up=NOT_SET_UP)


def _stated(env: Mapping[str, str], name: str, default: str) -> str:
    # A variable the host leaves unset reaches the container empty.
    return env.get(name, "").strip() or default


def create_app(
    *,
    env: Mapping[str, str] | None = None,
    forge: Callable[[], Forge] | None = None,
    secure: bool = True,
) -> FastAPI:
    """Build the service.

    Args:
        env: The container's environment; the process's own when ``None``.
        forge: Answers the forge; the one ``env`` names when ``None``. Tests
            and the walk launcher hand a fake here; a deployment never does.
        secure: ``False`` leaves out the deployment's gate, for a run with no
            deployment around it (no owner is admitted then).
    """
    environment = os.environ if env is None else env
    base = _stated(environment, BASE_BRANCH_ENV, DEFAULT_BASE_BRANCH)
    place = Place.of(_stated(environment, PROFILE_DIR_ENV, "."))

    def the_forge() -> Forge:
        try:
            return forge() if forge is not None else forge_from_env(environment)
        except ForgeNotConfigured as exc:
            raise HTTPException(status_code=NOT_SET_UP_STATUS, detail=str(exc)) from exc

    def configured() -> bool:
        if forge is not None:
            return True
        try:
            forge_from_env(environment)
        except ForgeNotConfigured:
            return False
        return True

    def the_owner(request: Request) -> str:
        owner = owner_from_header(getattr(request.state, OWNER_STATE_KEY, None))
        if owner is None:
            raise HTTPException(
                status_code=403, detail="the terminal named no admin; nothing was read"
            )
        admins = admins_from(environment)
        if environment.get(ADMINS_ENV, "").strip() and owner not in admins:
            raise HTTPException(status_code=403, detail="only an admin prepares pull requests")
        return owner

    def the_store(owner: str) -> RequestStore:
        root = store_root(environment)
        if not root or not Path(root).is_dir():
            raise HTTPException(
                status_code=NOT_SET_UP_STATUS, detail="the request store is not available"
            )
        return RequestStore(root, owner, admin=True)

    async def the_body(request: Request) -> Any:
        try:
            return await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail="the request is not JSON") from None

    def refused(exc: Refused) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"detail": exc.detail()})

    def forge_refused(target: Forge, exc: ForgeError) -> HTTPException:
        return HTTPException(
            status_code=502, detail=f"{target.name} refused the request: {exc.error_message}"
        )

    app = FastAPI(title=SERVICE_NAME)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "forge_configured": configured(), "base_branch": base}

    @app.post(PREVIEW_ROUTE, response_model=None)
    async def preview_lines(request: Request) -> dict[str, Any] | JSONResponse:
        """What the named lines would change at base; reads, never writes."""
        owner = the_owner(request)
        body = await the_body(request)
        store = the_store(owner)
        target = the_forge()

        def run() -> list[dict[str, Any]]:
            located = locate(store, owner, body)
            with tempfile.TemporaryDirectory(prefix="change-proposals-") as scratch:
                tree = fetch_tree(target, base, place, Path(scratch))
                return preview(registry(), located, owner, tree)

        try:
            lines = await run_in_threadpool(run)
        except Refused as exc:
            return refused(exc)
        except ForgeError as exc:
            raise forge_refused(target, exc) from exc
        return {"base_branch": base, "lines": lines}

    @app.post(PROPOSALS_ROUTE, response_model=None)
    async def propose(request: Request) -> dict[str, Any] | JSONResponse:
        """Open one pull request for the named lines being prepared."""
        budget = Budget(package.PREPARE_BUDGET_S)
        owner = the_owner(request)
        body = await the_body(request)
        store = the_store(owner)
        target = the_forge()

        def run() -> dict[str, Any]:
            located = locate(store, owner, body)
            with tempfile.TemporaryDirectory(prefix="change-proposals-") as scratch:
                return prepare(
                    reg=registry(),
                    forge=target,
                    base=base,
                    place=place,
                    located=located,
                    fetch=lambda: fetch_tree(target, base, place, Path(scratch)),
                    budget=budget,
                )

        try:
            return await run_in_threadpool(run)
        except Refused as exc:
            return refused(exc)
        except ForgeError as exc:
            raise forge_refused(target, exc) from exc

    if secure:
        from osprey.interfaces._app_setup import configure_interface_app

        # The service serves no page, so the static mount has no directory.
        configure_interface_app(app, static_dir=Path(__file__).resolve().parent / "static")
    return app
