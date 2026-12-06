"""The application's backend: it holds the forge token and opens the merge request.

Two routes behind the panel door. ``GET /api/proposals`` lists the open
proposals for the panel and the read tool. ``POST /api/proposals`` takes one
draft the tool server read in the caller's terminal, with the drafts it refers
to, and proposes it; it is the confirm tool's route, so it is reached on every
login, whatever its write tier, and writes nothing to the control system.

The forge is a GitLab project or a GitHub repository, named by the container's
environment (:mod:`proposals_app.forge`).

The author is the login the terminal named on the request, never an argument.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from osprey.apps.sdk import OWNER_STATE_KEY, configure_app, owner_from_header
from proposals_app import APP_NAME, PROPOSALS_ROUTE
from proposals_app.forge import Forge, ForgeError, ForgeNotConfigured, from_env
from proposals_app.proposal import (
    ProposalError,
    Settings,
    build_proposal,
    clean_line,
    propose,
)

logger = logging.getLogger(__name__)

#: The largest request body read. The draft reader hands over 32 MiB at most; base64
#: adds a third.
MAX_BODY_BYTES = 48 * 2**20


def panel_dir() -> Path:
    """The panel's files: inside the installed package, else beside it in the source tree."""
    package = Path(__file__).resolve().parent
    installed = package / "panel"
    return installed if installed.is_dir() else package.parent / "panel"


def _decoded(value: Any, what: str) -> bytes:
    if not isinstance(value, str):
        raise ProposalError(f"{what} is missing from the request")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ProposalError(f"{what} is not base64") from None


def _files(value: Any, what: str) -> dict[str, bytes]:
    if value is None:
        return {}
    if not isinstance(value, dict) or len(value) > 256:
        raise ProposalError(f"{what}s must be a mapping of the draft store's own paths")
    return {str(path): _decoded(data, f"a {what}") for path, data in value.items()}


def create_app(
    *,
    env: Mapping[str, str] | None = None,
    forge: Callable[[], Forge] | None = None,
    secure: bool = True,
) -> FastAPI:
    """Build the application.

    Args:
        env: The container's environment; the process's own when ``None``.
        forge: Answers the forge; the one *env* names when ``None``.
        secure: ``False`` leaves out the deployment's gate and static mounts, for a run
            with no deployment around it.
    """
    environment = os.environ if env is None else env
    settings = Settings.from_env(environment)

    def the_forge() -> Forge:
        try:
            return forge() if forge is not None else from_env(environment)
        except ForgeNotConfigured as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    def configured() -> bool:
        try:
            from_env(environment)
        except ForgeNotConfigured:
            return forge is not None
        return True

    app = FastAPI(title=APP_NAME)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(panel_dir() / "index.html")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "forge_configured": configured(),
            "target": settings.target,
            "base_branch": settings.base_branch,
        }

    @app.get(PROPOSALS_ROUTE)
    def proposals() -> dict[str, Any]:
        """The forge's open requests whose branch is a proposal's, newest first."""
        prefix = f"{settings.branch_prefix}/"
        target = the_forge()
        try:
            rows = target.open_requests()
        except ForgeError as exc:
            raise HTTPException(
                status_code=502, detail=f"{target.name}: {exc.error_message}"
            ) from exc
        listed = []
        for row in rows:
            if not row.branch.startswith(prefix):
                continue
            parts = row.branch.split("/")
            listed.append(
                {
                    "title": clean_line(row.title, 200),
                    "web_url": row.web_url,
                    "branch": row.branch,
                    "author": parts[1] if len(parts) == 3 else None,
                    "created_at": row.created_at,
                }
            )
        return {
            "proposals": listed,
            "target": settings.target,
            "base_branch": settings.base_branch,
            "request_noun": target.request_noun,
        }

    @app.post(PROPOSALS_ROUTE)
    async def propose_one(request: Request) -> dict[str, Any]:
        """Propose one draft: a branch, a commit and a request to merge it.

        The author is the login the terminal named. A request that names none
        (a call that did not come through a terminal) is refused.
        """
        owner = owner_from_header(getattr(request.state, OWNER_STATE_KEY, None))
        if owner is None:
            raise HTTPException(
                status_code=403, detail="the terminal named no login; nothing was proposed"
            )
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="the draft is too large to propose")
        # Counted while it arrives: a body sent in chunks declares no length.
        received = bytearray()
        async for chunk in request.stream():
            received += chunk
            if len(received) > MAX_BODY_BYTES:
                raise HTTPException(status_code=413, detail="the draft is too large to propose")
        try:
            body = json.loads(bytes(received))
        except ValueError:
            raise HTTPException(status_code=400, detail="the request is not JSON") from None
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="the request is not a JSON object")
        try:
            proposal = build_proposal(
                settings,
                author=owner,
                draft_id=body.get("draft_id"),
                area=body.get("area"),
                title=body.get("title"),
                note=body.get("note") or "",
                screen=_decoded(body.get("screen"), "the screen"),
                images=_files(body.get("images"), "image"),
                parts=_files(body.get("parts"), "screen"),
            )
        except ProposalError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = the_forge()
        try:
            result = propose(target, settings, proposal)
        except ProposalError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ForgeError as exc:
            logger.warning("proposal refused by the forge: %s", exc.response_code)
            raise HTTPException(
                status_code=502,
                detail=f"{target.name} refused the proposal: {exc.error_message}",
            ) from exc
        logger.info("proposed %s on branch %s", proposal.screen_path, proposal.branch)
        return result

    if secure:
        configure_app(app, static_dir=panel_dir())
    return app


def main() -> None:
    """Serve the application on the address the deployment hands it."""
    uvicorn.run(
        create_app(),
        host=os.environ.get("OSPREY_APP_BIND", "127.0.0.1"),
        port=int(os.environ["OSPREY_APP_PORT"]),
    )


if __name__ == "__main__":
    main()
