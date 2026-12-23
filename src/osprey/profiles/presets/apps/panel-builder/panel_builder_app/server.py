"""The application's backend: it holds the forge token and opens the merge request.

Three routes behind the panel door, and no page: the panel is door-only.
``GET /api/proposals`` lists the open proposals for the read tool.
``GET /sections/drafts`` answers which drafts of the calling terminal are in
review, in the shape CANOPY's viewer shows on the rows of its Drafts section.
``POST /api/proposals``
takes one draft the tool server read in the caller's terminal, with the drafts
it refers to, and proposes it; it is the confirm tool's route, so it is reached
on every login, whatever its write tier, and writes nothing to the control
system.

The forge is a GitLab project or a GitHub repository, named by the container's
``PANEL_BUILDER_*`` environment and answered by the SDK's client
(:mod:`osprey.apps.sdk.forge`).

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

from osprey.apps.sdk import OWNER_STATE_KEY, configure_app, owner_from_header
from osprey.apps.sdk.forge import (
    Forge,
    ForgeError,
    ForgeNotConfigured,
    OpenRequest,
    clean_line,
    from_env,
)
from panel_builder_app import APP_NAME, DRAFTS_ROUTE, NOT_SET_UP_STATUS, PROPOSALS_ROUTE
from panel_builder_app.proposal import (
    ProposalError,
    Recorded,
    Settings,
    build_proposal,
    propose,
    recorded,
)

logger = logging.getLogger(__name__)

#: The prefix of the variables that name the forge: ``PANEL_BUILDER_FORGE``,
#: ``PANEL_BUILDER_FORGE_URL``, ``PANEL_BUILDER_PROJECT`` and ``PANEL_BUILDER_TOKEN``.
FORGE_PREFIX = "PANEL_BUILDER"
#: Where a deployment names the variables it hands the container.
PROFILE_ENV_KEY = f"apps.{APP_NAME}.services.{APP_NAME}.env"
#: What a deployment that names no forge is told.
NOT_SET_UP = "sharing a screen is not set up on this deployment"


def forge_from_env(env: Mapping[str, str]) -> Forge:
    """The forge the container's ``PANEL_BUILDER_*`` variables name.

    Raises:
        ForgeNotConfigured: The variables name no forge, or name one wrongly.
    """
    return from_env(
        env, prefix=FORGE_PREFIX, profile_env_key=PROFILE_ENV_KEY, not_set_up=NOT_SET_UP
    )


#: The largest request body read. The draft reader hands over 32 MiB at most; base64
#: adds a third.
MAX_BODY_BYTES = 48 * 2**20


#: How many drafts in review are answered.
DRAFT_ITEMS_MAX = 200
#: What a draft in review is called on its row.
IN_REVIEW = "In review"
#: What a draft that is not in review says.
PROPOSE_HINT = "Ask the agent to propose it when it is ready for the library."


def _author(branch: str) -> str | None:
    """The login in a proposal's branch ``<prefix>/<login>/<screen>``."""
    parts = branch.split("/")
    return parts[1] if len(parts) == 3 else None


def draft_screen(draft_id: str) -> str:
    """The screen id CANOPY's viewer addresses the draft *draft_id* by.

    The one place that form is spelled: the viewer matches an item to a row of
    its Drafts section by this id.
    """
    return f"drafts/{draft_id}"


def destination(settings: Settings, area: str) -> str:
    """Where a proposed screen goes, as the library's menu shows it.

    The menu group and its subgroup for *area*; a deployment that leaves the
    menu alone has no group, and the folder under the library's screens stands
    in its place.
    """
    return f"{settings.menu_group or settings.target_dir} › {area}"


def draft_item(
    row: OpenRequest, record: Recorded, settings: Settings, target: Forge
) -> dict[str, str]:
    """One open proposal as what the viewer shows on its draft's row."""
    where = destination(settings, record.area)
    item = {
        "screen": draft_screen(record.draft),
        "state": IN_REVIEW,
        "detail": where,
        "summary": (
            f"Proposed by {record.author} for {where}. It joins the library when a "
            "maintainer merges the request."
        ),
    }
    if row.web_url and row.web_url.lower().startswith(("http://", "https://")):
        item["href"] = row.web_url
        number = f" {target.request_mark}{row.number}" if row.number is not None else ""
        item["hrefLabel"] = f"Open request{number}"
    return item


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
        secure: ``False`` leaves out the deployment's gate, for a run
            with no deployment around it.
    """
    environment = os.environ if env is None else env
    settings = Settings.from_env(environment)

    def the_forge() -> Forge:
        try:
            return forge() if forge is not None else forge_from_env(environment)
        except ForgeNotConfigured as exc:
            raise HTTPException(status_code=NOT_SET_UP_STATUS, detail=str(exc)) from exc

    def open_proposals(target: Forge) -> list[OpenRequest]:
        """The forge's open requests whose branch is a proposal's, newest first."""
        prefix = f"{settings.branch_prefix}/"
        return [row for row in target.open_requests() if row.branch.startswith(prefix)]

    #: The forge account the token acts as, once the forge has named it.
    known_account: list[str] = []

    def own_account(target: Forge) -> str:
        """The account this application opens its requests as; asked of the forge once."""
        if not known_account:
            known_account.append(target.account())
        return known_account[0]

    def configured() -> bool:
        try:
            forge_from_env(environment)
        except ForgeNotConfigured:
            return forge is not None
        return True

    app = FastAPI(title=APP_NAME)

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
        target = the_forge()
        try:
            rows = open_proposals(target)
        except ForgeError as exc:
            raise HTTPException(
                status_code=502, detail=f"{target.name}: {exc.error_message}"
            ) from exc
        return {
            "proposals": [
                {
                    "title": clean_line(row.title, 200),
                    "web_url": row.web_url,
                    "branch": row.branch,
                    "author": _author(row.branch),
                    "created_at": row.created_at,
                }
                for row in rows
            ],
            "target": settings.target,
            "base_branch": settings.base_branch,
            "request_noun": target.request_noun,
        }

    @app.get(DRAFTS_ROUTE)
    def drafts(request: Request) -> dict[str, Any]:
        """The calling terminal's drafts that are in review, for the Screens tab's Drafts section.

        One item per open request this application opened from a draft of the
        calling terminal's store, whoever proposed it there: a personal login
        has a store of its own and a shared card one store for everyone on it,
        so another terminal's proposal of a draft with the same id is not a
        draft of this one. The door names the terminal; a call that names
        none marks no draft. A request with no record of its draft (opened by hand,
        or its description rewritten) is not answered. Newest first; of two
        requests for one draft the newer is kept.

        A record is believed only on a request the token's own account opened
        from a branch of the project itself: anyone who may open a request
        could otherwise write one and put their words on a colleague's draft.
        When the forge does not name that account, no draft is marked.

        Always a 200 the viewer can show. A deployment that names no forge
        answers an empty list and nothing else: every draft stays a plain
        draft, with no mark and no sentence about sharing. A forge that is set
        up and does not answer is an empty list too, and ``draftSummary`` says
        that whether the draft is in review is not known.
        """
        owner = owner_from_header(getattr(request.state, OWNER_STATE_KEY, None))
        try:
            target = the_forge()
        except HTTPException:
            return {"items": []}
        try:
            account = own_account(target)
            rows = open_proposals(target)
        except ForgeError as exc:
            logger.warning("the open proposals could not be read: %s", exc.response_code)
            return {
                "items": [],
                "draftSummary": (
                    f"{target.name} is not answering, so whether this draft is in review "
                    "is not known."
                ),
            }
        items: dict[str, dict[str, str]] = {}
        for row in rows:
            if row.from_fork or row.opened_by != account:
                continue
            record = recorded(row.description, row.branch, settings)
            if record is None or owner is None or record.store != owner:
                continue
            item = draft_item(row, record, settings, target)
            items.setdefault(item["screen"], item)
            if len(items) == DRAFT_ITEMS_MAX:
                break
        return {"items": list(items.values()), "draftSummary": PROPOSE_HINT}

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
        target = the_forge()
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
        # The application serves no page, so the static mount has no directory.
        configure_app(app, static_dir=Path(__file__).resolve().parent / "static")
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
