"""The application's tool server: runs beside the assistant in the caller's terminal.

Two tools. ``panel_proposals`` reads the open proposals. ``propose_panel`` is
the confirm tool: the person at the terminal is asked on every call, on every
login, and no dispatch job runs it. It reads the caller's own draft from the
login's CANOPY draft store, with the drafts it embeds or opens, and hands the
bytes to the backend, which holds the forge token and opens the request. Nothing here holds a token, and the
backend is never handed a login's store.
"""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING, Any

import httpx

from osprey.apps.sdk import (
    ApprovalRefused,
    CanopyDraft,
    CanopyDraftUnavailable,
    agent_panel_headers,
    check_approved_call,
    make_error,
    read_canopy_draft,
    serve_tools,
    web_terminal_url,
)
from panel_builder_app import (
    APP_NAME,
    APPROVED_FIELD,
    NOT_SET_UP_STATUS,
    PROPOSALS_ROUTE,
    PROPOSE_TOOL,
)
from panel_builder_app.proposal import MAX_PARTS, find_writes, referred_draft

if TYPE_CHECKING:
    from fastmcp import FastMCP

#: A panel call's bound, in seconds: one proposal is a handful of forge requests.
TIMEOUT_S = 120.0
#: The reason a call is refused with when the deployment names no forge.
NOT_SET_UP = "sharing_not_set_up"
#: The transport panel calls go over; ``None`` is the network. Tests route it to the backend.
TRANSPORT: httpx.AsyncBaseTransport | None = None


#: What the server tells the assistant before any tool description.
INSTRUCTIONS = (
    "Propose a CANOPY screen draft of this login for the shared screen library, as a request "
    "on the deployment's forge that a maintainer reviews. propose_panel asks the person "
    "first, on every call. Nothing is in the library until the request is merged."
)


async def _panel_call(method: str, route: str, body: dict[str, Any] | None = None) -> Any:
    """Call one backend route through the panel door and answer its JSON."""
    url = f"{web_terminal_url()}/panel/{APP_NAME}{route}"
    try:
        async with httpx.AsyncClient(
            timeout=TIMEOUT_S, transport=TRANSPORT, trust_env=False
        ) as client:
            response = await client.request(method, url, headers=agent_panel_headers(), json=body)
    except httpx.HTTPError as exc:
        make_error("unreachable", f"{route} could not be reached: {type(exc).__name__}")
    if response.status_code == NOT_SET_UP_STATUS:
        raise ApprovalRefused(NOT_SET_UP, f"{_detail(response)}. Nothing was proposed.")
    if response.status_code in (502, 503) or response.status_code >= 504:
        make_error("unreachable", f"{route} answered {response.status_code}: {_detail(response)}")
    if response.is_error:
        raise ApprovalRefused("backend_refused", _detail(response))
    return response.json()


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    detail = body.get("detail", body.get("error")) if isinstance(body, dict) else None
    return str(detail if detail is not None else response.text)[:300]


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _referred(draft: CanopyDraft) -> tuple[dict[str, bytes], dict[str, bytes], list[str]]:
    """The drafts *draft* reaches below its own folder: ``(screens, images, missing images)``.

    A screen names another as ``<id>.screen.json``, relative to its own folder,
    in an embedded display or an open-display action. Each such draft of this
    login is read, and the ones it names in turn. A name the store holds no
    draft for is left to the backend: the screen may be in the library already.
    The images are those of the draft and of every screen read.
    """
    main = tuple(draft.draft_id.split("/"))
    home = main[:-1]
    screens: dict[str, bytes] = {}
    images = dict(draft.images)
    missing = list(draft.missing)
    seen = {main}
    queue = [(home, draft.screen)]
    while queue:
        folder, raw = queue.pop(0)
        try:
            document = json.loads(raw)
        except (ValueError, RecursionError):
            continue
        if not isinstance(document, dict):
            continue
        for ref in find_writes(document)[1]:
            target = referred_draft(folder, ref)
            if target is None or target[: len(home)] != home or target in seen:
                continue
            seen.add(target)
            try:
                part = read_canopy_draft("/".join(target))
            except CanopyDraftUnavailable as unavailable:
                if unavailable.reason == "draft_not_found":
                    continue
                raise ApprovalRefused(unavailable.reason, unavailable.message) from unavailable
            if len(screens) >= MAX_PARTS:
                raise ApprovalRefused(
                    "too_many_screens",
                    f"the draft refers to more than {MAX_PARTS} other drafts; propose them in parts",
                )
            screens[part.draft_id] = part.screen
            images.update(part.images)
            missing += [name for name in part.missing if name not in missing]
            queue.append((target[:-1], part.screen))
    return screens, images, missing


async def panel_proposals() -> dict[str, Any]:
    """List the screens proposed for the library that are still open for review.

    Each row is one open request on the forge: its title, address, branch
    and the login that proposed it. Read it before proposing, to see whether the screen
    is already waiting for review. A person sees their own in the Screens tab: a
    draft that is in review says so on its row of the Drafts section.
    """
    answer: dict[str, Any] = await _panel_call("GET", PROPOSALS_ROUTE)
    return answer


async def propose_panel(
    draft_id: str, area: str, title: str, note: str = "", approved_request: str = ""
) -> dict[str, Any]:
    """Propose one CANOPY draft of this login for the shared screen library.

    Where this tool is offered it is how a screen is shared, proposed or
    pushed to the library from a chat: use it, not ``request_push``.

    Reads the draft as it is saved now and opens a request on the forge (a
    merge request or a pull request) that adds it to the library, in the
    folder for *area* under the deployment's proposals folder. The drafts
    it embeds or opens below its own folder go with it, at the same places
    below it, and the screen is added to the library's menu. Nothing else
    is written. The request is the review: nothing is in the library until
    a maintainer merges it. The person is asked before every call; say
    plainly what will be proposed.

    Args:
        draft_id: The draft's id in this login's draft store, as the CANOPY
            authoring tools return it.
        area: The library folder the screen goes in: a plain lower-case
            name such as ``rf`` or ``vacuum-sr``.
        title: One line saying what the screen is.
        note: What the screen is for and what it can write, in the author's words.
        approved_request: Filled in by the approval; leave it empty.

    Returns:
        The request's ``web_url``, the branch, the files committed, how
        many channels they can write, the references that lead nowhere
        and what was done about the menu.
    """
    check_approved_call(
        PROPOSE_TOOL,
        {
            "draft_id": draft_id,
            "area": area,
            "title": title,
            "note": note,
            APPROVED_FIELD: approved_request,
        },
    )
    try:
        draft = read_canopy_draft(draft_id)
    except CanopyDraftUnavailable as unavailable:
        raise ApprovalRefused(unavailable.reason, unavailable.message) from unavailable
    parts, images, missing = _referred(draft)
    body = {
        "draft_id": draft.draft_id,
        "area": area,
        "title": title,
        "note": note,
        "screen": _b64(draft.screen),
        "images": {path: _b64(data) for path, data in images.items()},
        "parts": {part_id: _b64(data) for part_id, data in parts.items()},
    }
    answer: dict[str, Any] = await _panel_call("POST", PROPOSALS_ROUTE, body)
    if missing:
        answer["images_missing_from_the_draft"] = missing
    return answer


TOOLS = (panel_proposals, propose_panel)


def register(server: FastMCP) -> None:
    """Register the application's tools on the server the SDK built for it."""
    server.instructions = INSTRUCTIONS
    for tool in TOOLS:
        server.tool()(tool)


if __name__ == "__main__":
    serve_tools(register)
