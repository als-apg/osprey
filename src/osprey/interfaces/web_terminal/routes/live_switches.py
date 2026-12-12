"""The live-switch history: the admin's own switch moves, as the settings page lists them.

``GET /api/live-switches/history`` answers ``{"entries": [...]}``, oldest first,
from this process's switch store: the login's history file the live-switches
service writes (read through the read-only bind), or the memory store's list on
a bare launch.

Only the admin's own terminal process (the one ``web.config_panel.enabled``
marks) serves the list; every other process answers it empty. That is the
isolation: a terminal reads only its own login's store, and only the admin's
terminal holds one worth listing. The route is therefore not behind the admin
gate, so a regular login's page reads an empty history rather than a refusal.

Each entry names its switch by the manifest word, never by the switch's id, and
says what happened in the manifest's words: turned off, turned back on, or came
back on by itself (an expiry, which names no mover). An entry whose switch has
no word is left out. ``at`` and ``until`` stay epochs; the page formats them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, Request

from osprey.interfaces.live_switches.store import read_history
from osprey.interfaces.web_terminal.safety_switches import (
    SafetySwitches,
    ServiceStore,
    switches_of,
)
from osprey.interfaces.web_terminal.settings_page.payload import live_switch_words

router = APIRouter()

_MOVE = "move"
_EXPIRY = "expiry"


def _raw_history(switches: SafetySwitches) -> list[dict[str, Any]]:
    store = switches.store
    if isinstance(store, ServiceStore):
        return read_history(store.login_dir)
    return list(getattr(store, "history", []))


def _label(name: Any, switches: SafetySwitches, words: Mapping[str, Any]) -> str | None:
    if not isinstance(name, str):
        return None
    word = words.get("switches", {}).get(name)
    if isinstance(word, str) and word:
        return word
    row = switches.row(name)
    return row["label"] if row is not None and row.get("label") else None


def _says(entry: Mapping[str, Any], history_words: Mapping[str, Any]) -> str | None:
    kind, state = entry.get("kind"), entry.get("state")
    said: str | None = None
    if kind == _EXPIRY:
        said = history_words["came_back"]
    elif kind == _MOVE and state == "off":
        said = history_words["turned_off"]
    elif kind == _MOVE and state == "on":
        said = history_words["turned_on"]
    return said


def history_entries(switches: SafetySwitches) -> list[dict[str, Any]]:
    """The store's history as served: labelled, worded, and free of switch ids."""
    words = live_switch_words()
    history_words = words["history"]
    entries: list[dict[str, Any]] = []
    for raw in _raw_history(switches):
        if not isinstance(raw, Mapping):
            continue
        label = _label(raw.get("name"), switches, words)
        says = _says(raw, history_words)
        if label is None or says is None:
            continue
        expiry = raw.get("kind") == _EXPIRY
        entries.append(
            {
                "label": label,
                "kind": raw.get("kind"),
                "says": says,
                "state": raw.get("state"),
                "by": None if expiry else raw.get("by"),
                "at": raw.get("at"),
                "reason": raw.get("reason"),
                "until": raw.get("until"),
            }
        )
    return entries


@router.get("/api/live-switches/history")
async def get_history(request: Request) -> dict[str, Any]:
    """This login's switch moves, oldest first; empty off the admin's own process."""
    if not getattr(request.app.state, "config_panel_enabled", False):
        return {"entries": []}
    switches = switches_of(request.app)
    if switches is None:
        return {"entries": []}
    return {"entries": history_entries(switches)}
