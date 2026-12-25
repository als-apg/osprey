"""Write relay onto the optimizer service for the optimizer-web sidecar.

Bodies and outcomes pass through verbatim: the service owns every rule about
what a write may do, and its refusals reach the panel untouched. The forwarded
header set is built from scratch, so nothing credential-shaped is taken from
the browser. Two headers are added: ``X-Osprey-Owner`` (the account the auth
gate matched, through the service's own allowlist) on every write, and
``X-Launch-Token`` (this container's ``OPTIMIZER_LAUNCH_TOKEN``) on start,
resume and the four changes of an environment only.

Those four, create, change, copy and delete, reach the service only when an
admin sends them from the panel (:func:`require_panel_admin`): the service
cannot tell who is an admin.

Start forwards nothing but the ``config_revision`` the panel rendered the draft
under, refused 400 here without one; the sidecar never fetches a revision
itself, so Start approves what the operator read.
``GET /relay/session`` reports that same owner to the panel, so it can say
before Start that a session naming no account may have its run's writes refused,
and whether that owner may change environments.
"""

from __future__ import annotations

import os

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from osprey.interfaces.common_middleware import OWNER_STATE_KEY, admin_owner
from osprey.interfaces.optimizer_web.read_proxy import (
    failure_response,
    forwarded_params,
    relay_response,
    segment,
    service_url,
)
from osprey.optimizer_connection import OPTIMIZER_LAUNCH_TOKEN_ENV_VAR
from osprey.utils.owner_header import (
    CALLER_HEADER,
    OWNER_HEADER,
    caller_from_header,
    owner_from_header,
)

router = APIRouter(prefix="/relay")

LAUNCH_TOKEN_HEADER = "X-Launch-Token"  # noqa: S105 -- names a header, holds no secret

#: The query parameter a start names the displayed draft revision by.
CONFIG_REVISION_PARAM = "config_revision"

#: The 400 body for a start that names no revision.
MISSING_REVISION_BODY: dict[str, str] = {
    "detail": (
        "config_revision is required: Start must name the draft revision the panel "
        "displayed (the X-Config-Revision of GET /jobs/{job_id}/config)"
    )
}


def request_owner(request: Request) -> str | None:
    """The account the auth gate matched for this request, or ``None`` when it named nobody."""
    return owner_from_header(getattr(request.state, OWNER_STATE_KEY, None))


def require_panel_admin(request: Request) -> None:
    """Admit a change of an environment only from the panel, and only for an admin.

    The terminal's proxy marks who sent a request. The assistant is refused in
    an admin's session too, and so is a request that came past the proxy and
    carries no mark.

    Raises:
        HTTPException: 403 for any caller but the panel, or an owner who is no admin.
    """
    if caller_from_header(request.headers.get(CALLER_HEADER)) != "panel":
        raise HTTPException(
            status_code=403,
            detail="environments are changed from the OPTIMIZER panel only; nothing was changed",
        )
    admin_owner(
        request,
        os.environ,
        untouched="changed",
        refused="only an admin can create, change, copy or delete an environment",
    )


def no_admin_reason() -> str | None:
    """Why this deployment has no admin, or ``None`` when its config does not say.

    To be asked only when the admin list is blank. The cases are those in which
    ``osprey.deployment.compose_generator.settings_admins`` names nobody.
    """
    from osprey.deployment.qmd_service import is_loopback_bind, resolve_bind_address
    from osprey.deployment.web_terminals.roster import as_dict, has_web_terminal_roster
    from osprey_connectors.workspace import load_osprey_config

    config = load_osprey_config()
    if has_web_terminal_roster(config):
        return "no login on the roster is an admin"
    address = resolve_bind_address(config)
    if not is_loopback_bind(address):
        setting = f"deployment.bind_address is {address}"
    else:
        host = as_dict(config.get("web_terminal")).get("host")
        if not host or is_loopback_bind(str(host)):
            return None
        setting = f"web_terminal.host is {host}"
    return (
        f"the deployment is reachable from the network ({setting}) and has no roster to name "
        "an admin"
    )


async def _forward_write(
    request: Request,
    method: str,
    path: str,
    *,
    arm: bool = False,
    params: httpx.QueryParams | None = None,
) -> Response:
    """Relay ``method path`` to the service and return its answer verbatim.

    The raw body is forwarded byte for byte, with its content type only when
    there is a body. ``params`` replaces the incoming query string when given.
    ``arm`` adds the launch token; the owner rides every call.
    """
    client: httpx.AsyncClient = request.app.state.client

    content = await request.body()
    headers: dict[str, str] = {}
    if content:
        headers["content-type"] = request.headers.get("content-type", "application/json")
    owner = request_owner(request)
    if owner:
        headers[OWNER_HEADER] = owner
    if arm:
        token = os.environ.get(OPTIMIZER_LAUNCH_TOKEN_ENV_VAR)
        if token:
            headers[LAUNCH_TOKEN_HEADER] = token

    try:
        response = await client.request(
            method,
            f"{service_url(request)}{path}",
            params=forwarded_params(request) if params is None else params,
            content=content or None,
            headers=headers,
        )
    except httpx.RequestError as exc:
        return failure_response(exc)
    return relay_response(response)


class Session(BaseModel):
    """Who the panel's writes are sent as, and who may change environments.

    ``owner`` is ``None`` when the credential named no account. ``admins`` lists
    the logins that may change environments; when it is empty,
    ``no_admin_reason`` says why, or is ``None`` when the config does not say.
    """

    owner: str | None
    admin: bool
    admins: list[str]
    no_admin_reason: str | None


@router.get("/session")
def session(request: Request) -> Session:
    """This session as the relay sees it: the owner is only what the gate minted.

    Behind the gate like every relay route; an inbound ``X-Osprey-Owner`` is
    never read.
    """
    # Deferred, as in admin_owner: the store pulls in the settings registry.
    from osprey.settings_changes.store import admins_from

    owner = request_owner(request)
    admins = admins_from(os.environ)
    return Session(
        owner=owner,
        admin=owner in admins,
        admins=sorted(admins),
        no_admin_reason=None if admins else no_admin_reason(),
    )


@router.post("/environments", dependencies=[Depends(require_panel_admin)])
async def create_environment(request: Request) -> Response:
    """Relay a new environment, armed; the service checks it against ``target``."""
    return await _forward_write(request, "POST", "/environments", arm=True)


@router.put("/environments/{environment_id}", dependencies=[Depends(require_panel_admin)])
async def change_environment(request: Request, environment_id: str) -> Response:
    """Relay a stored environment's new content, armed.

    The service answers 409 when it changed since the ``revision`` named.
    """
    return await _forward_write(
        request, "PUT", f"/environments/{segment(environment_id)}", arm=True
    )


@router.post("/environments/{name}/copy", dependencies=[Depends(require_panel_admin)])
async def copy_environment(request: Request, name: str) -> Response:
    """Relay a copy of an environment of any origin under a new name, armed."""
    return await _forward_write(request, "POST", f"/environments/{segment(name)}/copy", arm=True)


@router.delete("/environments/{environment_id}", dependencies=[Depends(require_panel_admin)])
async def delete_environment(request: Request, environment_id: str) -> Response:
    """Relay a delete, armed; the service answers 409 while a job on it is active."""
    return await _forward_write(
        request, "DELETE", f"/environments/{segment(environment_id)}", arm=True
    )


@router.post("/optimizations")
async def create_draft(request: Request) -> Response:
    """Relay a new draft. Ungated on the service: a draft writes no setpoint."""
    return await _forward_write(request, "POST", "/optimizations")


@router.put("/jobs/{job_id}/config")
async def put_job_config(request: Request, job_id: str) -> Response:
    """Relay a draft edit; the service answers 409 once the job has left CREATED."""
    return await _forward_write(request, "PUT", f"/jobs/{segment(job_id)}/config")


@router.post("/jobs/{job_id}/start")
async def start_job(request: Request, job_id: str) -> Response:
    """Relay a start, armed, at the revision the browser names.

    400 without calling the service when no ``config_revision`` was sent; the
    service answers 409 when the draft changed since that revision. No other
    query parameter is forwarded, so a browser cannot add a flag (such as
    ``override_unhealthy``) the panel never showed.
    """
    revision = request.query_params.get(CONFIG_REVISION_PARAM)
    if not revision:
        return JSONResponse(content=MISSING_REVISION_BODY, status_code=400)
    return await _forward_write(
        request,
        "POST",
        f"/jobs/{segment(job_id)}/start",
        arm=True,
        params=httpx.QueryParams({CONFIG_REVISION_PARAM: revision}),
    )


@router.post("/jobs/{job_id}/resume")
async def resume_job(request: Request, job_id: str) -> Response:
    """Relay a resume, armed: resuming moves the machine again."""
    return await _forward_write(request, "POST", f"/jobs/{segment(job_id)}/resume", arm=True)


@router.post("/jobs/{job_id}/pause")
async def pause_job(request: Request, job_id: str) -> Response:
    """Relay a pause. Never armed: stopping motion must not wait on a credential."""
    return await _forward_write(request, "POST", f"/jobs/{segment(job_id)}/pause")


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(request: Request, job_id: str) -> Response:
    """Relay a cancel. Never armed, for the same reason as pause."""
    return await _forward_write(request, "POST", f"/jobs/{segment(job_id)}/cancel")
