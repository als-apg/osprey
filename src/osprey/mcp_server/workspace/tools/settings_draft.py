"""MCP tool: draft_setting_change.

Puts one proposed settings change into this login's own tray on the settings
page, tagged as drafted by the assistant. The tool writes no file and no
setting and never sends: the person reviews the line on the page and sends it,
the admin accepts it, and a person merges the resulting pull request.

The tool is registered only where a tray exists
(:func:`~osprey.settings_changes.store.tray_available`): a terminal login and a
request store on disk. Both of its calls go to the terminal's settings-changes
routes on the panel token, the credential the terminal reads as the
assistant's, so every line it stages is marked drafted by the assistant.
"""

from __future__ import annotations

import contextlib
import json
import logging
import urllib.error
import urllib.request
from typing import Any

import anyio

from osprey.mcp_server.errors import make_error
from osprey.mcp_server.http import _panel_auth_headers, web_terminal_url

logger = logging.getLogger("osprey.mcp_server.tools.settings_draft")

TOOL_NAME = "draft_setting_change"

#: The terminal routes the tool reaches; the only two the panel token opens.
DRAFT_LINE_ROUTE = "/api/settings-changes/draft-line"
DRAFTABLE_ROUTE = "/api/settings-changes/draftable"

#: Seconds one call waits for the terminal.
TIMEOUT_S = 10

_DRAFTED = (
    "The line is in the person's tray on the settings page, marked as drafted by "
    "the assistant. Nothing changes until the person sends it and the admin accepts it."
)


def _request(method: str, path: str, payload: dict | None = None) -> tuple[int, Any]:
    """One call to the terminal; ``(status, parsed body)``.

    Raises:
        urllib.error.URLError: The terminal is unreachable.
        OSError: Another socket-level failure.
    """
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {**_panel_auth_headers()}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        f"{web_terminal_url()}{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        body: Any = {}
        with contextlib.suppress(Exception):
            body = json.loads(exc.read())
        return exc.code, body


def _call(method: str, path: str, payload: dict | None = None) -> dict:
    """The route's answer as a dict, or a tool error naming why there is none."""
    try:
        status, body = _request(method, path, payload)
    except (urllib.error.URLError, OSError) as exc:
        make_error(
            "connection_error",
            "The web terminal is not reachable, so no change can be drafted.",
            ["Ask the person to open the settings page and propose the change there."],
            details={"reason": str(exc)},
        )
    detail = body.get("detail") if isinstance(body, dict) else None
    sentence = detail if isinstance(detail, str) else "The settings page refused the draft."
    if status == 200 and isinstance(body, dict):
        return body
    if status in (401, 403):
        make_error(
            "write_refused",
            sentence,
            ["Ask the person to propose the change on the settings page."],
        )
    if 400 <= status < 500:
        make_error(
            "validation_error",
            sentence,
            [
                "Call this tool with no handle to list the rows this login may propose, "
                "with their allowed values and current values."
            ],
        )
    return make_error(
        "service_unavailable", sentence, ["Try again, or ask the person to use the page."]
    )


async def draft_setting_change(handle: str | None = None, value: Any = None) -> str:
    """Draft one settings change into this person's tray on the settings page.

    Use this when the person asks for a setting to be changed: a permission
    (whether an action asks first), a check, a watchdog on or off, a channel's
    limits entry, or a skill. The line lands in the person's own tray, marked as
    drafted by the assistant. It changes nothing: the person reviews it on the
    settings page and sends it, the admin accepts it, and a person merges the
    change. Never describe a drafted line as applied or sent.

    Call with no arguments first to list the rows this login may propose. Each
    row has a ``handle``, a ``label``, a ``type``, its allowed ``values`` and
    its ``current`` value. Then call again with one ``handle`` and the new
    ``value``:

    - a permission or check: one of the row's ``values`` (or true/false);
    - a watchdog (``watchdogs.<name>.enabled``) or a skill
      (``person-skill:<name>``, ``skills:<name>``): true to turn on, false to
      turn off;
    - a channel's limits (``limits:<channel>``): the whole entry as an object,
      for example ``{"min_value": 0, "max_value": 10, "writable": true}``, or
      null to remove it. A channel not listed by discovery may still be named.

    Drafting the value the person currently has removes the line from the tray.
    A line is marked when it loosens or tightens a protection or acts outside
    OSPREY; the person may add a reason on the page before sending, but none is
    required.

    Args:
        handle: The row to change, as discovery lists it. Omit to discover.
        value: The value proposed for ``handle``.

    Returns:
        JSON: with no handle, ``{"rows": [...]}``; with a handle, the drafted
        ``line`` (old and new value, marks, drafted by the assistant) or ``removed: true``, and a ``next`` sentence.
    """
    if handle is None or not str(handle).strip():
        body = await anyio.to_thread.run_sync(_call, "GET", DRAFTABLE_ROUTE)
        return json.dumps({"rows": body.get("rows", [])}, default=str)
    payload = {"handle": str(handle).strip(), "new": value, "reason": ""}
    body = await anyio.to_thread.run_sync(_call, "POST", DRAFT_LINE_ROUTE, payload)
    result = {"line": body.get("line"), "removed": bool(body.get("removed"))}
    result["next"] = (
        "The line was removed from the person's tray." if result["line"] is None else _DRAFTED
    )
    return json.dumps(result, default=str)


def register(server: Any) -> None:
    """Add :func:`draft_setting_change` to ``server``; nothing else is touched."""
    server.tool(draft_setting_change, name=TOOL_NAME)
