"""Delete the keys of the removed Phoebus bridge, in every spelling, with their comments.

Each key is deleted on its own, in the file's own text, so every other byte
stays. A deletion is kept only when the text then parses to exactly the document
without that key, so a key another block needs through a YAML anchor stays, and
so does one a merge brings in. A mapping the deletion empties goes with the key.
"""

from __future__ import annotations

import os
import re
from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, LookupError, AttributeError)

#: The bridge's server, which is also the ``config:`` section it read.
_BRIDGE = "phoebus"
_SERVERS = ("claude_code", "servers")
_POLICIES = ("approval", "tools")
_TOOLS = frozenset(
    {
        "phoebus_list_displays",
        "phoebus_perceive",
        "phoebus_perceive_region",
        "phoebus_snapshot",
        "phoebus_open_panel",
        "phoebus_open_databrowser",
        "phoebus_panel_lookup",
        "phoebus_drive",
    }
)
#: The keys that say what a server is; any other key only sets one up.
_ORIGINS = ("extends", "command", "url")

_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")

_COMMA = re.compile(r"\s*,")

_Path = tuple[str, ...]
_Span = tuple[int, int]


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    texts = _profile_texts(root)
    documents = {path: yaml.safe_load(text) for path, text in texts.items()}
    stated = {path: _stated_servers(document) for path, document in documents.items()}
    # A file may set up a server another file declares; a name with two origins is not certain.
    shared = {name for bridge, _ in stated.values() for name in bridge}
    shared -= {name for _, other in stated.values() for name in other}
    changes: dict[str, bytes | None] = {}
    for path, text in texts.items():
        if not _is_own_file(path, root):
            continue
        edited = _edited(text, documents[path], {_BRIDGE} | shared | stated[path][0])
        if edited != text:
            changes[path.relative_to(root).as_posix()] = edited.encode("utf-8")
    return changes


# --- which keys --------------------------------------------------------------


def _config(document: Any) -> dict:
    config = document.get("config") if isinstance(document, dict) else None
    return config if isinstance(config, dict) else {}


def _keys(node: dict, depth: int, path: _Path = (), full: _Path = ()) -> Iterator[tuple]:
    """``(path, full, value)`` of every key down to *depth* names below *node*.

    *path* holds the keys as they are written, *full* the names they spell.
    """
    for key, value in node.items():
        if not isinstance(key, str):
            continue
        names = (*full, *key.split("."))
        yield (*path, key), names, value
        if isinstance(value, dict) and len(names) < depth:
            yield from _keys(value, depth, (*path, key), names)


def _stated_servers(document: Any) -> tuple[set[str], set[str]]:
    """The servers *document* declares as a second bridge, and those it declares otherwise."""
    bridge: set[str] = set()
    other: set[str] = set()
    for _path, full, value in _keys(_config(document), 4):
        if len(full) == 4 and full[:2] == _SERVERS and full[3] in _ORIGINS:
            second = full[3] == "extends" and value == _BRIDGE
            (bridge if second else other).add(full[2])
    return bridge, other


def _bridge_keys(document: Any, servers: set[str]) -> list[_Path]:
    """Each key of the bridge under ``config:``, as the keys that lead to it."""
    found: list[_Path] = []
    for path, full, _value in _keys(_config(document), 3):
        name = full[2] if len(full) > 2 else None
        doomed = (
            full[0] == _BRIDGE
            or (full[:2] == _SERVERS and name in servers)
            or (full[:2] == _POLICIES and name in _TOOLS)
        )
        if doomed and not any(path[: len(above)] == above for above in found):
            found.append(path)
    return found


# --- one key at a time -------------------------------------------------------


def _edited(text: str, document: Any, servers: set[str]) -> str:
    """*text* without every key of the bridge that can go."""
    gone = True
    while gone:  # a key can go once the last block that used its anchor is gone
        gone = False
        for path in _bridge_keys(document, servers):
            path = ("config", *path)
            while len(path) > 2 and len(_value_at(document, path[:-1])) == 1:
                path = path[:-1]
            shorter = _text_without(text, path)
            wanted = _document_without(document, path)
            if shorter is not None and _parses_to(shorter, wanted):
                text, document, gone = shorter, wanted, True
    return text


def _value_at(document: Any, path: _Path) -> Any:
    for key in path:
        document = document[key]
    return document


def _document_without(document: dict, path: _Path) -> dict:
    key, *rest = path
    if not rest:
        return {name: value for name, value in document.items() if name != key}
    return {**document, key: _document_without(document[key], tuple(rest))}


def _parses_to(text: str, wanted: dict) -> bool:
    try:
        return bool(yaml.safe_load(text) == wanted)
    except (*_UNREADABLE, RecursionError):  # a block that holds itself has no end to compare
        return False


def _text_without(text: str, path: _Path) -> str | None:
    """*text* without the key at *path*, ``None`` when that key is not written there."""
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    above = None
    for depth, name in enumerate(path):
        pairs = node.value if isinstance(node, yaml.MappingNode) else []
        at = [index for index, (key, _value) in enumerate(pairs) if key.value == name]
        if not at:
            return None
        if depth < len(path) - 1:
            above, node = pairs[at[-1]]
            if node.start_mark.index < above.start_mark.index:  # an alias: the block is shared
                return None
    spans = _spans(text, node)
    if node.flow_style:
        cuts = _flow_cuts(text, spans, at[-1], node)
    else:
        follower = spans[at[-1] + 1][0] if at[-1] + 1 < len(spans) else None
        cuts = [_line_cut(text, spans[at[-1]], follower)]
    for start, end in sorted(cuts, reverse=True):
        text = text[:start] + text[end:]
    if len(spans) == 1 and not node.flow_style and above is not None:
        text = _with_empty_mapping(text, above)
    return text


def _with_empty_mapping(text: str, key: yaml.Node) -> str:
    """*text* with ``{}`` for the block that stood under *key*, before the line's comment."""
    colon = text.index(":", key.end_mark.index) + 1
    line = text[colon : _next_line(text, colon)]
    at = colon + len(line.split(" #")[0].rstrip())
    return f"{text[:at]} {{}}{text[at:]}"


def _spans(text: str, node: yaml.MappingNode) -> list[_Span]:
    """Where each entry of *node* starts and where its last character stands.

    A block node's own end is the token after it, and an alias's marks are those
    of the block it names, so the end is read from the parser's events.
    """
    ends = sorted(_ends(text))
    starts = [key.start_mark.index for key, _value in node.value]
    limits = [*starts[1:], node.end_mark.index - (1 if node.flow_style else 0)]
    return [
        (start, ends[bisect_right(ends, limit) - 1])
        for start, limit in zip(starts, limits, strict=True)
    ]


def _ends(text: str) -> Iterator[int]:
    """Where each value of *text* ends that has characters of its own; a block has none."""
    for event in yaml.parse(text, Loader=yaml.SafeLoader):
        start, end = event.start_mark, event.end_mark
        if start is None or end is None:
            continue
        if isinstance(event, (yaml.ScalarEvent, yaml.AliasEvent)) or (
            isinstance(event, yaml.CollectionEndEvent)
            and text[start.index : end.index] in ("}", "]")
        ):
            yield end.index


def _flow_cuts(text: str, spans: list[_Span], at: int, node: yaml.MappingNode) -> list[_Span]:
    """The cuts that take entry *at* out of the flow mapping *node*, with one comma."""
    if len(spans) == 1:
        return [(text.index("{", node.start_mark.index) + 1, node.end_mark.index - 1)]
    start, end = spans[at]
    last = at + 1 == len(spans)
    comma = _COMMA.match(text, end)
    stop = comma.end() if comma else end
    rest = text[stop : _next_line(text, stop)].strip()
    if not text[_line_start(text, start) : start].strip() and (not rest or rest[0] == "#"):
        cut = _line_cut(text, (start, stop), None if last else spans[at + 1][0])
    elif not last:
        return [(start, spans[at + 1][0])]
    elif "\n" not in text[spans[at - 1][1] : start]:
        return [(spans[at - 1][1], end)]
    else:
        cut = (start, stop)
    before = _COMMA.match(text, spans[at - 1][1]) if last and not comma else None
    return [cut, before.span()] if before else [cut]


def _line_cut(text: str, span: _Span, follower: int | None) -> _Span:
    """The whole lines of one entry, with the comments that are its own."""
    start = _line_start(text, span[0])
    column = span[0] - start
    end = _line_after(text, span[1])
    while end < len(text) and _comment_column(text, end) > column:
        end = _next_line(text, end)
    # A comment over two keys may speak of the one that stays.
    if follower is None or _line_start(text, follower) != end:
        while start > 0:
            above = _line_start(text, start - 1)
            if _comment_column(text, above) != column or "──" in text[above:start]:
                break
            start = above
    return start, end


def _comment_column(text: str, line: int) -> int:
    """The column of the comment that fills the line at *line*, ``-1`` for any other line."""
    content = text[line : _next_line(text, line)]
    stripped = content.lstrip(" ")
    return len(content) - len(stripped) if stripped.startswith("#") else -1


def _line_start(text: str, index: int) -> int:
    return text.rfind("\n", 0, index) + 1


def _next_line(text: str, index: int) -> int:
    newline = text.find("\n", index)
    return len(text) if newline < 0 else newline + 1


def _line_after(text: str, end: int) -> int:
    """The line after a value ending at *end*; a block scalar already ends at that line."""
    start = _line_start(text, end)
    return start if not text[start:end].strip() else _next_line(text, end)


# --- the files ---------------------------------------------------------------


def _profile_texts(root: Path) -> dict[Path, str]:
    """The text of ``profile.yml``, its ``extends`` chain, and every login and variant file."""
    pending = [root / "profile.yml"]
    for dirname in _LAYER_DIRS:
        layer_dir = root / dirname
        if layer_dir.is_dir():
            pending.extend(
                path
                for path in sorted(layer_dir.iterdir())
                if path.suffix in _YAML_SUFFIXES and not path.name.startswith(".")
            )
    texts: dict[Path, str] = {}
    while pending:
        path = pending.pop(0)
        if path in texts or not path.is_file():
            continue
        try:
            text = path.read_bytes().decode("utf-8")
            document = yaml.safe_load(text)
        except _UNREADABLE:
            continue
        texts[path] = text
        base = document.get("extends") if isinstance(document, dict) else None
        if isinstance(base, str):
            pending.extend(Path(os.path.normpath(at / base)) for at in _anchors(path, root))
    return texts


def _anchors(path: Path, root: Path) -> list[Path]:
    """The directories an ``extends`` of *path* is looked up from.

    A build lays a variant over ``profile.yml`` before it follows ``extends``, so
    a variant names its base from the root.
    """
    return [path.parent, root] if path.parent == root / "profiles" else [path.parent]


def _is_own_file(path: Path, root: Path) -> bool:
    """Whether *path* is a real file of this repository: no link, and no nested repository."""
    if not path.is_relative_to(root) or path.is_symlink():
        return False
    parents = path.relative_to(root).parents
    return not any(
        (root / parent).is_symlink() or os.path.lexists(root / parent / ".git")
        for parent in parents
        if parent != Path(".")
    )
