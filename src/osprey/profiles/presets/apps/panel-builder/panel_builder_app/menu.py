"""The library's menu: add one proposed screen to ``navigation.json``.

A screen library may hold a ``navigation.json``, the menu the viewer draws: a
JSON list of entries, where a leaf is ``{"screen": "library/<id>", "label":
"..."}`` and a group is ``{"label": "...", "children": [...]}``. A screen that
is in the library and not in that file is not in the menu. :func:`add_entry`
puts a proposed screen there, in one group for proposed screens with one
subgroup per area, so the request that adds the screen also makes it visible.

The file is changed only when the result is one the viewer will draw: the
limits CANOPY states for it are restated here, and a file that is not a list of
entries is left as it is.
"""

from __future__ import annotations

import json
import re
from typing import Any

#: The file, at the library's root.
NAVIGATION_NAME = "navigation.json"
#: How a menu entry names a library screen.
SCREEN_PREFIX = "library/"
#: CANOPY's limits for the file.
MAX_BYTES = 256 * 2**10
MAX_ENTRIES = 2000
MAX_LABEL = 120
MAX_SCREEN = 512

_INDENT = re.compile(r"\n([ \t]+)\S")


def _entries(document: Any) -> int:
    """How many entries *document* holds, groups included."""
    count = 0
    stack = [document]
    while stack:
        level = stack.pop()
        if not isinstance(level, list):
            continue
        for entry in level:
            count += 1
            if isinstance(entry, dict):
                stack.append(entry.get("children"))
    return count


def _names(document: Any, screen: str) -> bool:
    """Whether an entry of *document* already names *screen*."""
    stack = [document]
    while stack:
        level = stack.pop()
        if not isinstance(level, list):
            continue
        for entry in level:
            if isinstance(entry, dict):
                if entry.get("screen") == screen:
                    return True
                stack.append(entry.get("children"))
    return False


def _group(level: list[Any], label: str) -> list[Any]:
    """The children of the group *label* in *level*, which is added when it is not there."""
    for entry in level:
        if isinstance(entry, dict) and entry.get("label") == label:
            children = entry.get("children")
            if isinstance(children, list):
                return children
            if children is None:
                made: list[Any] = []
                entry["children"] = made
                return made
    created: list[Any] = []
    level.append({"label": label, "children": created})
    return created


def _dumped(document: Any, like: str) -> bytes:
    """*document* as JSON text, indented and ended as the text *like* is."""
    found = _INDENT.search(like)
    indent: int | str = 2
    if found:
        indent = "\t" if "\t" in found.group(1) else len(found.group(1))
    text = json.dumps(document, indent=indent, ensure_ascii=False)
    return (text + ("\n" if like.endswith("\n") else "")).encode("utf-8")


def add_entry(
    raw: bytes, *, group: str, area: str, screen_id: str, label: str
) -> tuple[bytes | None, str]:
    """The menu file *raw* with the screen *screen_id* in it, and one sentence on what was done.

    The screen becomes a leaf of the group *group*, in its subgroup *area*; both
    are added when the file does not have them. An entry that already names the
    screen is left where it is.

    Args:
        raw: The bytes of the library's ``navigation.json``.
        group: The label of the top-level group proposed screens go under.
        area: The label of the subgroup.
        screen_id: The screen's id in the library, such as ``panels/rf/overview``.
        label: The entry's label; cut to the menu's limit.

    Returns:
        ``(new bytes, what was done)``; the bytes are ``None`` when the file is
        not to be changed, and the sentence says why.
    """
    screen = SCREEN_PREFIX + screen_id
    try:
        text = raw.decode("utf-8")
        document = json.loads(text)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, "the library's navigation.json is not JSON, so the menu was left as it is"
    if not isinstance(document, list):
        return None, "the library's navigation.json is not a list, so the menu was left as it is"
    if _names(document, screen):
        return None, "the menu already lists this screen"
    if len(screen) > MAX_SCREEN:
        return None, "the screen's name is longer than a menu entry holds; add it by hand"
    leaf = {"screen": screen, "label": label[:MAX_LABEL].rstrip() or screen_id}
    _group(_group(document, group[:MAX_LABEL]), area).append(leaf)
    changed = _dumped(document, text)
    if _entries(document) > MAX_ENTRIES or len(changed) > MAX_BYTES:
        return None, "the menu is at its size limit, so the screen was not added to it"
    return changed, f"added to the menu under {group} / {area}"
