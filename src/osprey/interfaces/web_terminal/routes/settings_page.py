"""The settings page routes: what the deployment sets for this login, read only.

``GET /api/settings`` answers the first screen: the five rows with their values,
``admin`` (whether this is the admin login, the one ``web.config_panel.enabled``
marks) and ``search``, the index the page's search box and the command palette
answer from. ``GET /api/settings/{section}`` answers one section's detail, and
``GET /api/settings/channel-limits/not-listed`` pages through the database
channels the limits table does not list, :data:`NOT_LISTED_PAGE` at a time.

Every login may read these: the page shows a person what governs their own
session, and nothing here writes. They are not in ``PANEL_TIER_ROUTES``, so the
panel token an agent holds reaches none of them. The render is read afresh on
every request, so the page always shows the files as they are on disk; the
payload refuses to carry a value the registry marks secret, and such a refusal
answers 500 without the value.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from osprey.interfaces.web_terminal.claude_memory_service import ClaudeMemoryService
from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.payload import (
    NOT_LISTED_PAGE,
    SecretValueRefused,
)
from osprey.interfaces.web_terminal.settings_page.render_reader import RenderFacts, read_render

__all__ = ["NOT_LISTED_PAGE", "router"]

router = APIRouter()

#: The section details served from the render, by section id. Notes live in the
#: notes store, outside the render: their detail is the count and the empty-state
#: sentence, and the page edits them through ``/api/claude-memory``.
_DETAILS: dict[str, Callable[[RenderFacts], dict[str, Any]]] = {
    "channel-limits": payload.channel_limits,
    "permissions": payload.permissions,
    "checks": payload.checks,
    "assistant": payload.assistant,
}

_NOTES = "notes"


def _facts(request: Request) -> RenderFacts:
    return read_render(Path(request.app.state.project_cwd))


def _notes_count(request: Request) -> int:
    return len(ClaudeMemoryService(request.app.state.project_cwd).list_files())


def _refused() -> HTTPException:
    return HTTPException(
        status_code=500, detail="This setting holds a secret and is not shown on the page."
    )


@router.get("/api/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    """The first screen: the five rows, the admin flag and the search index."""
    facts = _facts(request)
    try:
        first = payload.overview(facts, notes_count=_notes_count(request))
        search = payload.search_index(facts)
    except SecretValueRefused:
        raise _refused() from None
    return {
        "admin": bool(getattr(request.app.state, "config_panel_enabled", False)),
        "rows": first["rows"],
        "search": search,
    }


@router.get("/api/settings/channel-limits/not-listed")
async def get_not_listed(
    request: Request,
    q: str = "",
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    """One page of the database channels the limits table does not list."""
    try:
        return payload.not_listed(_facts(request), query=q, offset=offset)
    except SecretValueRefused:
        raise _refused() from None


@router.get("/api/settings/{section}")
async def get_section(section: str, request: Request) -> dict[str, Any]:
    """One section's detail; an id that names no section answers 404."""
    if section == _NOTES:
        return payload.notes(_notes_count(request))
    detail = _DETAILS.get(section)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"No settings section is named {section!r}.")
    try:
        return detail(_facts(request))
    except SecretValueRefused:
        raise _refused() from None
