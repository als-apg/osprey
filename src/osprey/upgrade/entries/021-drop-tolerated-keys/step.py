"""Delete the profile keys nothing reads, in every spelling, with their comments.

The deletion is made in the file's own text, so every other byte stays, and is
kept only when the edited text parses to exactly the document without those
keys. A mapping the deletion empties goes with it.

The comment a release shipped about ``control_system.write_tools``, a key the
build refuses, is deleted where nobody edited it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, LookupError, AttributeError)

#: The keys under ``config:``, with everything below them.
_CONFIG_KEYS = (
    ("web", "bar_items"),
    ("web", "ui_mode"),
    ("artifact_server", "example_artifact"),
    ("web", "panels", "lattice"),
    ("lattice_dashboard",),
)
#: The retired panel's name, which the application of the same name still gives its own panel.
_PANEL = "lattice"

#: The comment ``osprey init`` wrote about a key the build refuses, as whole lines at one indent.
_SHIPPED_COMMENT = re.compile(
    r"^( *)# Extra tools the kill switch refuses while writes are off\. Framework write\r?\n"
    r"\1# tools are covered automatically; list your own servers' write tools here\.\r?\n"
    r"\1# control_system\.write_tools: \[mcp__my_server__dangerous_write\](?:\r?\n|\Z)",
    re.MULTILINE,
)

_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")

_Edit = tuple[int, int, str]


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    texts = _profile_texts(root)
    documents = {path: yaml.safe_load(text) for path, text in texts.items()}
    app = any(_names_the_app(document) for document in documents.values())
    changes: dict[str, bytes | None] = {}
    for path, text in texts.items():
        if not _is_own_file(path, root):
            continue
        kept, document = text, documents[path]
        wanted = _without_keys(document, keep_default=app)
        if wanted != document:
            edited = _edited(text, keep_default=app)
            if _parses_to(edited, wanted):
                kept, document = edited, wanted
        uncommented = _SHIPPED_COMMENT.sub("", kept)
        if uncommented != kept and _parses_to(uncommented, document):
            kept = uncommented
        if kept != text:
            changes[path.relative_to(root).as_posix()] = kept.encode("utf-8")
    return changes


def _names_the_app(document: Any) -> bool:
    apps = document.get("apps") if isinstance(document, dict) else None
    return isinstance(apps, dict) and _PANEL in apps


def _parses_to(text: str, wanted: Any) -> bool:
    try:
        return bool(yaml.safe_load(text) == wanted)
    except (yaml.YAMLError, RecursionError):  # a block that holds itself has no end to compare
        return False


# --- the document without the keys -------------------------------------------


def _without_keys(document: Any, *, keep_default: bool) -> Any:
    if not isinstance(document, dict):
        return document
    wanted = dict(document)
    if wanted.get("default_panel") == _PANEL and not keep_default:
        del wanted["default_panel"]
    if isinstance(wanted.get("web_panels"), list):
        wanted["web_panels"] = [panel for panel in wanted["web_panels"] if panel != _PANEL]
    if isinstance(wanted.get("config"), dict):
        wanted["config"] = _pruned(wanted["config"], ())
    return wanted


def _pruned(node: dict, path: tuple[str, ...]) -> dict:
    kept: dict = {}
    for key, value in node.items():
        full = _full(path, key)
        if _is_retired(full):
            continue
        if _leads_to_retired(full) and isinstance(value, dict) and value:
            value = _pruned(value, full)
            if not value:
                continue
        kept[key] = value
    return kept


def _full(path: tuple[str, ...], key: object) -> tuple[str, ...]:
    return (*path, *(key.split(".") if isinstance(key, str) else [""]))


def _is_retired(full: tuple[str, ...]) -> bool:
    return any(full[: len(key)] == key for key in _CONFIG_KEYS)


def _leads_to_retired(full: tuple[str, ...]) -> bool:
    return any(full == key[: len(full)] for key in _CONFIG_KEYS)


# --- the text without the keys -----------------------------------------------


def _edited(text: str, *, keep_default: bool) -> str:
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    edits: list[_Edit] = []
    doomed: list[bool] = []
    for key, value in root.value:
        doomed.append(key.value == "default_panel" and value.value == _PANEL and not keep_default)
        if key.value == "web_panels" and isinstance(value, yaml.SequenceNode):
            gone = [item.value == _PANEL for item in value.value]
            if gone and all(gone):
                edits.append(_emptied(text, key, value, "[]"))
            else:
                edits.extend(_cuts(text, value, gone))
        elif key.value == "config" and isinstance(value, yaml.MappingNode):
            inner, emptied = _config_cuts(text, value, ())
            edits.extend([_emptied(text, key, value, "{}")] if emptied else inner)
    edits.extend(_cuts(text, root, doomed))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    if all(doomed):
        text += "{}\n"
    return text


def _config_cuts(
    text: str, node: yaml.MappingNode, path: tuple[str, ...]
) -> tuple[list[_Edit], bool]:
    """The cuts that take the keys out of *node*, and whether they leave nothing in it."""
    edits: list[_Edit] = []
    doomed: list[bool] = []
    for key, value in node.value:
        full = _full(path, key.value)
        gone = _is_retired(full)
        if not gone and _leads_to_retired(full) and isinstance(value, yaml.MappingNode):
            inner, gone = _config_cuts(text, value, full)
            edits.extend([] if gone else inner)
        doomed.append(gone)
    return edits + _cuts(text, node, doomed), bool(doomed) and all(doomed)


def _emptied(text: str, key: yaml.Node, value: yaml.CollectionNode, empty: str) -> _Edit:
    """*value* replaced by the *empty* collection, which no document can leave out."""
    if value.flow_style:
        return value.start_mark.index, value.end_mark.index, empty
    colon = text.index(":", key.end_mark.index) + 1
    comment = text[colon : _next_line(text, colon)].rstrip("\r\n")
    end = _line_after(text, _end(value))
    newline = "\n" if text[:end].endswith("\n") else ""
    return colon, end, f" {empty}{comment.rstrip()}{newline}"


def _cuts(text: str, node: yaml.CollectionNode, doomed: Sequence[bool]) -> list[_Edit]:
    """One cut per run of *doomed* entries of *node*."""
    spans = _spans(node)
    edits: list[_Edit] = []
    first = 0
    while first < len(spans):
        if not doomed[first]:
            first += 1
            continue
        last = first
        while last + 1 < len(spans) and doomed[last + 1]:
            last += 1
        if not node.flow_style:
            follower = spans[last + 1][0] if last + 1 < len(spans) else None
            edits.append(_line_cut(text, spans[first : last + 1], follower, node))
        elif last + 1 < len(spans):
            edits.append((spans[first][0], spans[last + 1][0], ""))
        elif first:
            edits.append((spans[first - 1][1], spans[last][1], ""))
        first = last + 1
    return edits


def _spans(node: yaml.CollectionNode) -> list[tuple[int, int]]:
    if isinstance(node, yaml.SequenceNode):
        return [(item.start_mark.index, _end(item)) for item in node.value]
    return [
        (
            key.start_mark.index,
            # An alias stands before its key, and ends on the key's line.
            max(key.end_mark.index, _end(value)),
        )
        for key, value in node.value
    ]


def _end(node: yaml.Node, inside: tuple[int, ...] = ()) -> int:
    """Where *node*'s last character stands: PyYAML ends a block at the token after it.

    An alias to a block it stands in, one of those *inside* names by id, ends
    with its key.
    """
    if id(node) in inside:
        return int(node.start_mark.index)
    if isinstance(node, yaml.CollectionNode) and not node.flow_style and node.value:
        inside = (*inside, id(node))
        last = node.value[-1]
        if isinstance(last, tuple):
            return max(int(last[0].end_mark.index), _end(last[1], inside))
        return _end(last, inside)
    return int(node.end_mark.index)


def _line_cut(
    text: str,
    run: Sequence[tuple[int, int]],
    follower: int | None,
    node: yaml.CollectionNode,
) -> _Edit:
    """The whole lines of a run of block entries, with the comments that are theirs."""
    start = _line_start(text, run[0][0])
    column = run[0][0] - start
    end = _line_after(text, run[-1][1])
    while end < len(text) and _comment_column(text, end) > column:
        end = _next_line(text, end)
    # A comment over two keys may speak of the one that stays.
    if isinstance(node, yaml.MappingNode) and (
        follower is None or _line_start(text, follower) != end
    ):
        while start > 0:
            above = _line_start(text, start - 1)
            if _comment_column(text, above) != column or "──" in text[above:start]:
                break
            start = above
    return start, end, ""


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
