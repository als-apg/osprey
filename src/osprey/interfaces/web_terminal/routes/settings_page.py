"""The settings page routes: what the deployment sets for this login, read only.

``GET /api/settings`` answers the first screen: its rows with their values,
``admin`` (whether this is the admin login, the one ``web.config_panel.enabled``
marks), ``banner`` (the admin's own-login banner, from this process's live
switches; ``None`` for every other login and whenever nothing is off and the
switch store was read), ``live`` (the admin's own switches and their words, which
the banner and the Checks screen draw; ``None`` for every other login),
``frame`` (the panel's own words: its header, tree, text view and in-place
editor), ``changes`` (whether this login can stage and send proposed changes,
and the words of that flow) and ``search``, the index the page's search box and
the command palette answer from. ``GET /api/settings/{section}`` answers one
section's detail, and ``GET /api/settings/channel-limits/not-listed`` pages
through the database channels the limits table does not list,
:data:`NOT_LISTED_PAGE` at a time.

Every login may read these: the page shows a person what governs their own
session, and nothing here writes. They are not in ``PANEL_TIER_ROUTES``, so the
panel token an agent holds reaches none of them. Each payload is built for the
terminal's own login (``app.state.terminal_user``) and environment, which name
its tray and the deployment's admins. The render is read afresh on every
request, so the page always shows the files as they are on disk; the payload
refuses to carry a value the registry marks secret, and such a refusal answers
500 without the value.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from osprey.interfaces.web_terminal.claude_memory_service import ClaudeMemoryService
from osprey.interfaces.web_terminal.safety_switches import switches_of
from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.payload import (
    NOT_LISTED_PAGE,
    SecretValueRefused,
)
from osprey.interfaces.web_terminal.settings_page.render_reader import RenderFacts, read_render

__all__ = ["NOT_LISTED_PAGE", "router"]

router = APIRouter()

#: The section details served from the render, by section id. Notes live in the
#: notes store, outside the render: their detail is read from the store, and the
#: page edits them through ``/api/claude-memory``.
#: The Checks detail also reads this terminal's live switches: a check its
#: switch holds off reads so.
_CHECKS = "checks"
_DETAILS: dict[str, Callable[..., dict[str, Any]]] = {
    "channel-limits": payload.channel_limits,
    "permissions": payload.permissions,
    _CHECKS: payload.checks,
    "assistant": payload.assistant,
}

_NOTES = "notes"


def _facts(request: Request) -> RenderFacts:
    return read_render(Path(request.app.state.project_cwd), _login(request))


def _login(request: Request) -> str:
    return getattr(request.app.state, "terminal_user", "") or ""


def _admin(request: Request) -> bool:
    return bool(getattr(request.app.state, "config_panel_enabled", False))


def _declared_panels(request: Request) -> list[str]:
    """The ids of the panel entries this terminal's config declares.

    Runtime registrations carry no ``configDefined`` marker, so one squatting a
    declared id never reads as the deployment's own entry.
    """
    return [
        str(cp.get("id"))
        for cp in getattr(request.app.state, "custom_panels", [])
        if cp.get("configDefined")
    ]


def _notes(request: Request) -> dict[str, Any]:
    """The login's notes, as the notes store lists them."""
    return ClaudeMemoryService(request.app.state.project_cwd).list_notes()


def _notes_count(request: Request) -> int:
    return len(_notes(request)["items"])


def _refused() -> HTTPException:
    return HTTPException(
        status_code=500, detail="This setting holds a secret and is not shown on the page."
    )


@router.get("/api/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    """The first screen: rows, admin flag, own-login banner, frame words, change facts, search."""
    facts = _facts(request)
    login, admin = _login(request), _admin(request)
    try:
        first = payload.overview(
            facts,
            notes_count=_notes_count(request),
            login=login,
            environ=os.environ,
            admin=admin,
            switches=switches_of(request.app),
        )
        search = payload.search_index(facts, login=login, environ=os.environ)
    except SecretValueRefused:
        raise _refused() from None
    return {
        "admin": admin,
        "rows": first["rows"],
        "banner": first.get("banner"),
        "live": first.get("live"),
        "frame": first["frame"],
        "changes": payload.changes(
            login=login, environ=os.environ, admin=admin, panels=_declared_panels(request)
        ),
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
        return payload.not_listed(
            _facts(request), query=q, offset=offset, login=_login(request), environ=os.environ
        )
    except SecretValueRefused:
        raise _refused() from None


@router.get("/api/settings/{section}")
async def get_section(section: str, request: Request) -> dict[str, Any]:
    """One section's detail; an id that names no section answers 404."""
    if section == _NOTES:
        return payload.notes(_notes(request))
    detail = _DETAILS.get(section)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"No settings section is named {section!r}.")
    try:
        live = {"switches": switches_of(request.app)} if section == _CHECKS else {}
        return detail(_facts(request), login=_login(request), environ=os.environ, **live)
    except SecretValueRefused:
        raise _refused() from None
