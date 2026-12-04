#!/usr/bin/env python3
"""
---
name: CANOPY Publish Request
description: Files a Publish request for a CANOPY push a person confirmed
summary: Files the Publish request of a confirmed CANOPY push in the login's spool
event: PostToolUse
tools: mcp__canopy__request_push
safety_layer: 99
timeout: 5
---

## Flow

```
stdin ──► Parse JSON
              │
              ▼
         PostToolUse of mcp__canopy__request_push? ──NO──► EXIT
              │
             YES
              │
              ▼
         Confirmed by a person?  ──NO──► EXIT (nothing filed)
         (the push's confirm declared in hook_config.json,
          a prompted permission mode, not a dispatch job)
              │
             YES
              │
              ▼
         Result names a push id (rid)? ──NO──► EXIT (refused or unreadable)
              │
             YES
              │
              ▼
         File a Publish request through this login's spool:
         subject key = the push id, fact = the panel
              │
              ▼
         EXIT (never a decision, never output)
```

## Details

Where Requests are on, the render declares CANOPY's ``request_push`` as a
confirm tool (``app_confirms`` in ``hook_config.json``), so the approval hook
puts every push to the person at this terminal and refuses it in a dispatch job
or under a permission mode that shows no prompt. A push that reached
``PostToolUse`` under those conditions is one a person confirmed. The approval
hook's own ask stamp is not read: Claude Code runs the ``PostToolUse`` hooks of
one call in parallel, and the approval hook removes that stamp as it files the
answer.

The request is the ``filed`` event of kind ``publish``, origin ``canopy``,
titled ``Panel: <id>``, with the push's note as its text, ``{"panel": <id>}``
as its fact and the push id as its subject key, so a second push of the same
request is read as a duplicate and the host review finds the request by the
sender and the push id. It is written with ``osprey_hook_log``'s spool emitter
into the spool of the login this container runs as.

A refused push (``{refused: true, ...}``), a result with no well-formed push
id, and every failure on the way file nothing and never touch the tool call.

stdlib-only — the sibling ``osprey_hook_log`` aside, this file must NOT import
osprey or any third-party lib.
"""

import json
import os
import re
import sys
from collections.abc import Mapping

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from osprey_hook_log import (
    emit_request_filed,
    get_hook_input,
    load_hook_config,
    log_hook,
)

#: The CANOPY push tool, as the render's confirm declaration keys it.
CANOPY_PUSH_TOOL = "mcp__canopy__request_push"
#: The ``hook_config.json`` key of the confirm declarations.
APP_CONFIRMS_KEY = "app_confirms"
#: The permission modes in which the CLI puts the approval hook's ask in front
#: of a person, restated from ``osprey_approval._PROMPTED_PERMISSION_MODES``.
PROMPTED_PERMISSION_MODES = frozenset({"default"})
#: The variable a dispatch job runs under, restated from the approval hook.
DISPATCH_RUN_ENV = "OSPREY_DISPATCH_RUN"
#: A push id, restated from ``osprey.integrations.canopy.push.verbs.RID_RE``.
PUSH_ID = re.compile(r"[0-9a-f]{16}\Z")

#: The request this step files.
PUBLISH_KIND = "publish"
CANOPY_ORIGIN = "canopy"
PANEL_FACT = "panel"
TITLE_PREFIX = "Panel: "

_HOOK_NAME = "canopy-request"


def push_confirmed(hook_input) -> bool:
    """Whether this ``PostToolUse`` is of a push a person confirmed."""
    if hook_input.get("hook_event_name") != "PostToolUse":
        return False
    if hook_input.get("tool_name") != CANOPY_PUSH_TOOL:
        return False
    if os.environ.get(DISPATCH_RUN_ENV) == "1":
        return False
    if hook_input.get("permission_mode") not in PROMPTED_PERMISSION_MODES:
        return False
    confirms = load_hook_config().get(APP_CONFIRMS_KEY)
    return isinstance(confirms, Mapping) and CANOPY_PUSH_TOOL in confirms


def _as_result(value):
    """The tool's result as a mapping, from any shape the harness hands it in."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if isinstance(value, Mapping):
        structured = value.get("structuredContent")
        if isinstance(structured, Mapping):
            return structured
        if "content" in value and "rid" not in value:
            return _as_result(value.get("content"))
        return value
    if isinstance(value, list):
        for block in value:
            if isinstance(block, Mapping) and block.get("type") == "text":
                found = _as_result(block.get("text"))
                if found is not None:
                    return found
    return None


def push_id(tool_response):
    """The push id a successful push answered, else ``None``."""
    result = _as_result(tool_response)
    if result is None or result.get("refused"):
        return None
    rid = result.get("rid")
    return rid if isinstance(rid, str) and PUSH_ID.match(rid) else None


def main() -> None:
    hook_input = get_hook_input()
    if not push_confirmed(hook_input):
        sys.exit(0)
    rid = push_id(hook_input.get("tool_response"))
    tool_input = hook_input.get("tool_input")
    panel = tool_input.get("id") if isinstance(tool_input, Mapping) else None
    if rid is None or not isinstance(panel, str) or not panel.strip():
        log_hook(_HOOK_NAME, hook_input, status="skip", detail="no push id or panel")
        sys.exit(0)
    note = tool_input.get("note")
    entry_id = emit_request_filed(
        hook_input,
        PUBLISH_KIND,
        TITLE_PREFIX + panel,
        note if isinstance(note, str) else "",
        origin=CANOPY_ORIGIN,
        facts={PANEL_FACT: panel},
        subject_key=rid,
    )
    status = "filed" if entry_id else "not_filed"
    log_hook(_HOOK_NAME, hook_input, status=status, detail=f"rid={rid}")
    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:  # pragma: no cover - a hook never breaks the tool call
        sys.exit(0)
