#!/usr/bin/env python3
"""
---
name: Panels Context
description: Injects the signed-in user, the web surface (chat/terminal), panel inventory and open tiles (one panel each) into the agent context at session start
summary: Agent learns who it works for, which web UX it serves, what panels exist and what is on screen without a list_panels round-trip
event: SessionStart
---

## Flow

```
SessionStart ──► read OSPREY_TERMINAL_PERSON / _DESCRIPTION / _USER (the container's),
                 OSPREY_SIGNED_IN (stamped on a shared login per session)
                 and OSPREY_WEB_UX (set by the web terminal per surface)
                     │
                     ▼
                 read stdin JSON ──► session_id (absent/malformed ─► None)
                     │
                     ▼
                 GET /api/panels (web terminal)
                     │
                     ├──► build [user line?] + [ux line?] + [inventory?] + [tile line?]
                     │         │
                     │         ▼
                     │    emit additionalContext JSON (any part present) ─► exit 0
                     │    (no env var AND web terminal down/empty) ─► silent ─► exit 0
                     │
                     └──► session_id known? ─► overwrite the workspace snapshot
                                                (tempdir/osprey-workspace-<id>.json)
```

## Details

Injects four independent pieces of session context as ``additionalContext``:

1. **User** — ``User: Ada Lovelace (alovelace), accelerator physicist.``: the
   person this session runs for. On a person's own terminal the deployment
   sets ``OSPREY_TERMINAL_PERSON`` (the roster ``display_name``, else the login
   name) and, when the roster sets one, ``OSPREY_TERMINAL_DESCRIPTION`` (the
   roster ``description``). The login comes from ``OSPREY_TERMINAL_USER`` and
   is shown only when it differs. On a shared login the web terminal stamps
   ``OSPREY_SIGNED_IN`` at spawn instead
   (``osprey.interfaces.web_terminal.signed_in``): the roster person whose
   sign-in started the session, named the same way and followed by
   ``, who started this session on the shared login Operations (ops).``, or
   ``User: not known from the roster; this session runs on the shared login
   Operations (ops).`` A dispatch worker, an app and a plain CLI session get no
   line. Never an email or an identity-provider subject. Emitted even when the
   panel inventory is unavailable.
2. **Web surface** — ``OSPREY_WEB_UX`` (``chat`` | ``terminal``) marks which web
   UI surface launched this session (see the web terminal's session launchers).
   The chat line instructs the agent to ``open_panel("artifacts")`` once, when it
   produces something the operator should see and the workspace is not
   already on screen. Emitted even when the panel inventory is unavailable —
   the surface is known from the env alone.
3. **Panel inventory** — fetched from the web terminal so the agent knows which
   panels exist, their labels, rail membership, and the active panel — without
   a ``list_panels`` tool round-trip.
4. **Open tiles** — every tile on screen in spatial reading order, each named
   by the one panel it shows, the terminal's included, e.g.
   ``Open tiles: [terminal], [okf], [artifacts]; active artifacts.``
   Tiles are reported by the browser, so the line is omitted entirely whenever
   occupancy is *unknown* rather than empty (see below) — an unobserved
   workspace is never described as an empty one.

## Terminal-API authorization

The ``GET /api/panels`` call carries ``Authorization: Bearer
<OSPREY_PANEL_TOKEN>`` whenever that variable holds a non-blank value in the
environment the hook inherits — the web terminal exports it into the agent it
launches.  When it is unset, empty or whitespace-only the header is omitted
entirely rather than sent blank, matching how the server-side
``mcp_server.http._panel_auth_headers`` reads the same carrier.  Either way the call stays fail-open: a refused fetch (401
included) drops the live-state parts and leaves the session unblocked.

## Workspace snapshot

Besides the context lines, this hook seeds the *workspace snapshot* — the file
``osprey_workspace_delta.py`` (UserPromptSubmit) diffs against to report what
moved between turns.  It is JSON at::

    os.path.join(tempfile.gettempdir(), f"osprey-workspace-{session_id}.json")

with these keys::

    {
      "tiles": [                                   # on-screen, reading order;
        {"tile": "t1", "panel": "terminal"},       # each tile shows one panel
        {"tile": "t2", "panel": "artifacts"}
      ] | null,                                    # null = occupancy UNKNOWN
      "popouts": ["ariel"],                        # panels in their own windows
      "active":  "artifacts" | null,               # active panel id
      "visible": ["okf", "artifacts", "bluesky"]  # launcher-rail membership
    }

``tiles`` is the server's ``layout`` (the current dock client's dock layout tree)
flattened depth-first, each tile reduced to its id and the panel it shows; sizes
and split directions are dropped.  It is null whenever the server's
answer does not actually describe what is on screen — ``layout`` null or absent
(no dock client has reported), ``layout_dock`` false (the reporting client
has no dock, so it knows the rail but not the tiles), or a layout of the wrong
shape (a tile listing anything but one panel included).  Unknown and empty are
different claims, and only one of them is honest.
Both hooks apply this rule identically — see :func:`_occupancy_is_known` and
:func:`_layout_tiles`.

The seed is **unconditional**: SessionStart re-fires on a resume under the same
session id, and a snapshot left from before it would make the first delta line
of the resumed session describe changes the agent already knows about.  A
``/clear`` is the other case — it opens a *new* Claude Code session id, and so
a new snapshot path, while the OSPREY session key in the environment stays what
it was — and seeding there is a first write rather than an overwrite.  It is
written only when a ``session_id`` is available *and* the live state was
fetched — with no live state there is nothing honest to record, and the delta
hook reseeds from a missing snapshot on its own.

``session_id`` comes from the hook's stdin JSON and is restricted to
``[A-Za-z0-9_-]`` before it reaches a path join; anything else is treated as
absent.  ``osprey_workspace_delta.py`` applies the same rule, so both hooks
agree on the file name.

stdlib-only — must NOT import osprey, yaml, requests, or any third-party lib.
Uses only ``json``, ``os``, ``pathlib``, ``sys``, ``tempfile``,
``urllib.request``, ``urllib.error`` and the sibling stdlib-only helper
``osprey_safety_file``.  The SessionStart hook runs under ``python3`` (possibly system
Python 3.9, not the venv interpreter), so this file must be 3.9-safe.

That contract is why the web terminal's port is the one number written out
here rather than looked up: ``osprey.port_layout`` is where every framework
port lives, and this file may not import it.  The literal is the ``web`` slot
at the layout's default base — what ``default_port('web', 0)`` returns — and it
is a *fallback*, reached only when ``OSPREY_WEB_PORT`` is unset, which is the
plain ``claude`` session run beside a default-base ``osprey web``.  A
deployment that moved its block exports the variable, so the literal is never
what such a deployment dials.  It carries the ``osprey:not-a-port`` marker so
the retired-number lint reads it as the stated exception it is; move it if the
layout's ``web`` offset or default base ever moves.

Fails open on any error — stays silent and exits 0.  A down web terminal is not
a session-blocking condition.
"""

import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The stdlib-only file helper the snapshot is written through, a sibling script.
# Without it no snapshot is written; the snapshot is an optimization only.
try:
    import osprey_safety_file as _safety_file
except Exception:  # pragma: no cover - render without the helper
    _safety_file = None  # type: ignore[assignment]  # the sibling is absent

#: Characters a session id may contain before it is joined into a file name.
_SESSION_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")

#: The web terminal's port when ``OSPREY_WEB_PORT`` names none.  Written out
#: rather than looked up because this file may not import osprey; the module
#: docstring states the contract and why the literal is the honest fallback.
_DEFAULT_WEB_PORT = "10100"  # osprey:not-a-port — stdlib-only hook contract (see module docstring); equals default_port('web', 0)


def _read_session_id(stream=None):
    """Pull ``session_id`` out of the hook's stdin JSON payload.

    Args:
        stream: Text stream to read the payload from. Defaults to ``sys.stdin``.

    Returns:
        The session id, or None when stdin is unreadable, is not a JSON object,
        carries no session id, or carries one with characters that have no
        business in a file name. The caller then skips all snapshot work and
        still emits whatever context the environment alone supports.
    """
    try:
        raw = (stream if stream is not None else sys.stdin).read()
    except Exception:
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    session_id = payload.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return None
    if not set(session_id) <= _SESSION_ID_CHARS:
        return None
    return session_id


def _snapshot_path(session_id):
    """Return the workspace-snapshot path for ``session_id``.

    Both this hook and ``osprey_workspace_delta.py`` derive the path this way;
    changing it here without changing it there breaks the delta line.
    """
    return os.path.join(tempfile.gettempdir(), f"osprey-workspace-{session_id}.json")


#: Deepest split nesting the hook will walk. A real dock is a few levels deep;
#: anything past this is a payload of the wrong shape, read as unknown.
_MAX_LAYOUT_DEPTH = 32


def _layout_tiles(layout):
    """Flatten a dock layout tree into its tiles in reading order.

    A layout node is a tile ``{tile, tabs, showing, ...}`` or a split ``{split,
    items, ...}``; tiles are read depth-first, each split's items in order — the
    order ``dock_engine.layout_keys`` uses on the server. A tile shows one
    panel, the one its ``tabs`` lists; the terminal's tile (key ``"terminal"``)
    is kept like any other.

    Args:
        layout: The ``layout`` value of a ``GET /api/panels`` response.

    Returns:
        A list of ``{"tile": id|None, "panel": key}`` dicts, or None when
        ``layout`` is not a well-formed tree (a non-dict, a tile whose ``tabs``
        is not a list of one non-empty string, a split without items, nesting past
        :data:`_MAX_LAYOUT_DEPTH`). The server refuses a tile listing several
        panels, so such a tile is a payload of the wrong shape as well. Sizes,
        split directions and ``showing`` are dropped: the context lines name
        what is where, not how big it is. The tile id is kept for the delta
        hook, which reads a tile that kept its id while its panel changed as a
        replacement; ids are reused after a close, so it is never shown.
    """
    tiles = []

    def walk(node, depth):
        if depth > _MAX_LAYOUT_DEPTH or not isinstance(node, dict):
            return False
        if "split" in node:
            items = node.get("items")
            if not isinstance(items, list) or not items:
                return False
            return all(walk(item, depth + 1) for item in items)
        tabs = node.get("tabs")
        if not isinstance(tabs, list) or len(tabs) != 1:
            return False
        panel = tabs[0]
        if not isinstance(panel, str) or not panel:
            return False
        tile = node.get("tile")
        tiles.append({"tile": tile if isinstance(tile, str) else None, "panel": panel})
        return True

    return tiles if walk(layout, 0) else None


def _occupancy_is_known(data):
    """True when the payload's layout really describes what is on screen.

    The web terminal publishes the current dock client's dock layout as
    ``layout`` (None when no dock reports). Occupancy is unknown, and must never
    be reported as an empty workspace, when:

    * ``layout`` is absent or not an object — nobody has reported a dock layout,
      or a web terminal predating the field answered.
    * ``layout_dock`` is false — the reporting client has no dock, so it
      knows the launcher rail but cannot see tiles.

    A missing or null ``layout_dock`` says nothing either way; only an
    explicit ``false`` forces unknown. A layout that is present but malformed is
    caught one step later, by :func:`_layout_tiles` returning None.

    One null layout is known: a ``layout_dock: true`` report. That dock said it
    is empty (its panes in windows of their own, named by ``popouts``, or
    closed), which is a workspace, not silence.
    """
    layout = data.get("layout")
    if layout is None:
        return data.get("layout_dock") is True
    if not isinstance(layout, dict):
        return False
    return data.get("layout_dock") is not False


def _workspace_state(data):
    """Reduce a ``/api/panels`` payload to the three snapshot facets.

    Args:
        data: Decoded ``GET /api/panels`` response.

    Returns:
        A dict with ``tiles`` (each tile's id and the panel it shows, in
        reading order, terminal included — see :func:`_layout_tiles` — or None
        when occupancy is unknown per :func:`_occupancy_is_known`), ``popouts``
        (the panels in windows of their own, sorted), ``active`` (the active
        panel id or None) and ``visible`` (launcher-rail membership). Every
        field is defended against a payload of the wrong shape.
    """
    tiles = None
    if _occupancy_is_known(data):
        tiles = [] if data.get("layout") is None else _layout_tiles(data.get("layout"))
    popouts = _popout_list(data.get("popouts")) if tiles is not None else []

    visible = data.get("visible")
    visible = [v for v in visible if isinstance(v, str)] if isinstance(visible, list) else []

    active = data.get("active")
    if not isinstance(active, str):
        active = None

    return {"tiles": tiles, "popouts": popouts, "active": active, "visible": visible}


def _popout_list(popouts):
    """The pop-out panel ids a payload names, sorted; anything else is none."""
    if not isinstance(popouts, list):
        return []
    return sorted({key for key in popouts if isinstance(key, str) and key})


def _write_snapshot(path, state):
    """Overwrite the snapshot at ``path`` with ``state``.

    Replaced whole through ``osprey_safety_file`` so the delta hook can never
    read a half-written file. Returns True on success, False on any failure or a
    missing helper — the snapshot is an optimization, never a reason to disturb
    a session start.
    """
    if _safety_file is None:
        return False
    try:
        _safety_file.atomic_replace(
            Path(path), json.dumps(state).encode("utf-8"), mode=0o644, sync="best_effort"
        )
    except Exception:
        return False
    return True


def _render_tile(tile):
    """One tile as ``[panel]``: the one panel it shows."""
    return f"[{tile['panel']}]"


def _render_tiles(tiles):
    """Every tile in reading order, comma-separated (see :func:`_render_tile`)."""
    return ", ".join(_render_tile(tile) for tile in tiles)


def _build_tile_line(state):
    """Describe what is on screen, or None when no client has reported tiles.

    One line naming every tile in reading order by the panel it shows — the
    terminal's included — and the panels the operator moved into windows of
    their own::

        Open tiles: [terminal], [okf], [artifacts]; pop-outs: ariel; active artifacts.

    Silence is the honest answer for an unreported workspace: the browser may
    not have connected yet, and "no tiles are open" would be a claim the server
    cannot back up.
    """
    tiles = state.get("tiles")
    if tiles is None:
        return None
    popouts = state.get("popouts") or []
    if not tiles and not popouts:
        return "Open tiles: none (nothing on screen)."
    active = state.get("active")
    active_part = f"active {active}" if active else "no active panel"
    popout_part = f"pop-outs: {', '.join(popouts)}; " if popouts else ""
    rendered = _render_tiles(tiles) if tiles else "none"
    return f"Open tiles: {rendered}; {popout_part}{active_part}."


def _build_ux_context(ux):
    """Describe the web surface this session serves, from OSPREY_WEB_UX.

    Returns None for absent/unknown values (fail-open: sessions launched
    outside the web terminal carry no marker and get no surface line).
    """
    if ux == "chat":
        return (
            "This session serves the web UI's operator chat: the operator sees "
            "the chat, and the Artifacts panel beside it once there is something "
            "in it. When you produce an artifact the operator should see (a plot, "
            "report, page, or other file) and the Artifacts panel (artifacts) is not "
            'among the open tiles, call open_panel("artifacts") once to bring it up '
            "next to the chat. When it is already on screen, do not call it: the "
            "Artifacts panel shows the artifact you focus."
        )
    if ux == "terminal":
        return "This session serves the web UI's terminal on the Agent tile."
    return None


#: The longest roster value said to the agent; a longer one is cut there.
_MAX_FACT_CHARS = 200


def _fact(value):
    """A roster value on one line and bounded, or None when it is empty."""
    if not isinstance(value, str):
        return None
    return " ".join(value.split())[:_MAX_FACT_CHARS] or None


def _who(person, login, description):
    """``Ada Lovelace (alovelace), accelerator physicist``, or None without a person."""
    person = _fact(person) or _fact(login)
    if person is None:
        return None
    login = _fact(login)
    text = f"{person} ({login})" if login and login != person else person
    description = _fact(description)
    return f"{text}, {description}" if description else text


def _build_shared_user_line(raw):
    """Name who started a session on a shared login, from ``OSPREY_SIGNED_IN``.

    The web terminal stamps the value at spawn on a shared login only: the
    login, and the roster person whose sign-in started the session or null.
    None when the value is absent or unusable.
    """
    try:
        value = json.loads(raw) if raw else None
    except ValueError:
        return None
    if not isinstance(value, dict) or not isinstance(value.get("login"), dict):
        return None
    login = value["login"]
    shared = _who(login.get("display_name"), login.get("name"), None)
    if shared is None:
        return None
    person = value.get("person")
    who = (
        _who(person.get("display_name"), person.get("name"), person.get("description"))
        if isinstance(person, dict)
        else None
    )
    if who is None:
        return f"User: not known from the roster; this session runs on the shared login {shared}."
    return f"User: {who}, who started this session on the shared login {shared}."


def _build_user_line(environ):
    """Name the person this session runs for, or None when it runs for no one.

    On a shared login, ``OSPREY_SIGNED_IN`` names who started the session
    (:func:`_build_shared_user_line`). Otherwise ``OSPREY_TERMINAL_PERSON`` is
    set by the deployment on a person's terminal only: the roster
    ``display_name``, else the login name, with the roster ``description`` in
    ``OSPREY_TERMINAL_DESCRIPTION``. An app, a dispatch worker and a plain CLI
    session carry neither, and get no line. The login comes from
    ``OSPREY_TERMINAL_USER`` and is shown only when it differs from the
    person. Whitespace runs fold to one space so a value can never break the
    line.
    """
    shared = _build_shared_user_line(environ.get("OSPREY_SIGNED_IN"))
    if shared is not None:
        return shared
    if not _fact(environ.get("OSPREY_TERMINAL_PERSON")):
        return None
    who = _who(
        environ.get("OSPREY_TERMINAL_PERSON"),
        environ.get("OSPREY_TERMINAL_USER"),
        environ.get("OSPREY_TERMINAL_DESCRIPTION"),
    )
    return f"User: {who}."


def _build_inventory(data):
    """Build a concise human-readable inventory string from /api/panels response.

    Returns None when there are no panels to report.
    """
    labels = data.get("labels", {})
    visible_ids = set(data.get("visible", []))
    active = data.get("active")

    parts = []
    for pid in data.get("enabled", []):
        label = labels.get(pid, pid.upper())
        membership = "on rail" if pid in visible_ids else "off rail"
        parts.append(f"{label} (id={pid}, {membership})")
    for cp in data.get("custom", []):
        cid = cp.get("id", "")
        if not cid:
            continue
        label = cp.get("label", cid.upper())
        membership = "on rail" if cid in visible_ids else "off rail"
        parts.append(f"{label} (id={cid}, {membership})")

    if not parts:
        return None

    panel_list = ", ".join(parts)
    active_part = f"Active panel: {active}." if active else "No active panel."
    return (
        f"Web terminal panels: {panel_list}. "
        f"{active_part} "
        "Each tile shows one panel. open_panel(id) puts one on screen and on the "
        "rail in one step, by default in a new tile split off the service tile "
        "used last; place='replace' takes that tile instead, and tile/edge pick "
        "where. Prefer a new tile: replace only a panel the operator is clearly "
        "done with, or when asked. close_panel(id) takes a panel off screen; "
        "add_panel_to_rail(id)/remove_panel_from_rail(id) move only whether it "
        "is one click away, and register_panel(...) adds an ad-hoc URL panel. "
        "Those three ask the operator to approve the call unless the deployment "
        "says otherwise."
    )


def _panels_target(url):
    """Build what ``urlopen`` should be handed for a terminal-API GET.

    The web terminal exports ``OSPREY_PANEL_TOKEN`` into the environment of the
    agent it launches, so a hook running under that agent inherits the token
    without reading any file or importing anything.

    Args:
        url: Absolute URL of the terminal-API endpoint to fetch.

    Returns:
        A ``urllib.request.Request`` carrying ``Authorization: Bearer <token>``
        when the variable holds a non-blank value; otherwise *url* unchanged,
        so no ``Authorization`` header is sent at all. A blank bearer would be
        a credential claim this hook cannot back, and the token being absent is
        exactly the unauthenticated read every caller here already expected.
        Whitespace-only counts as absent for the same reason the empty string
        does — an uninterpolated compose variable arrives as ``""`` and a
        hand-edited one can arrive as ``"   "`` — and it is how
        ``mcp_server.http._panel_auth_headers`` reads the same carrier, so both
        sides agree on what "no token" means.
    """
    token = (os.environ.get("OSPREY_PANEL_TOKEN") or "").strip()
    if not token:
        return url
    return urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})


def main():
    try:
        user_line = _build_user_line(os.environ)
        ux_context = _build_ux_context(os.environ.get("OSPREY_WEB_UX"))
        session_id = _read_session_id()

        port = os.environ.get("OSPREY_WEB_PORT", _DEFAULT_WEB_PORT)
        host = "127.0.0.1"
        base = f"http://{host}:{port}"

        inventory = None
        tile_line = None
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = opener.open(_panels_target(f"{base}/api/panels"), timeout=2)
            data = json.loads(req.read())
            inventory = _build_inventory(data)
            state = _workspace_state(data)
            tile_line = _build_tile_line(state)
            if session_id:
                # Unconditional: SessionStart re-fires on a resume under the
                # same id, and the delta hook must start from what is on screen
                # now, not from what was there before the resume. A /clear
                # opens a new id and so a new snapshot, though the OSPREY
                # session key in the environment is unchanged.
                _write_snapshot(_snapshot_path(session_id), state)
        except Exception:
            # Web terminal down or unreachable — the user and surface lines
            # (env-only) still apply; only the live-state parts are dropped.
            pass

        parts = [p for p in (user_line, ux_context, inventory, tile_line) if p]
        if not parts:
            return 0

        sys.stdout.write(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "SessionStart",
                        "additionalContext": " ".join(parts),
                    }
                }
            )
        )
        return 0
    except Exception:
        # Last-resort fail-open: never block a session start.
        return 0


if __name__ == "__main__":
    sys.exit(main())
