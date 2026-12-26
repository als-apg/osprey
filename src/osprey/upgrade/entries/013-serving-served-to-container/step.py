"""Write the simulator's venue as ``serving: container``, and drop the stand-in's.

``control_system.connector.virtual_accelerator.serving: served`` becomes
``container``. A ``serving`` key under the stand-in's connector block is
deleted, because the stand-in always runs in its container: it goes with the
comment right above it, and a mapping the deletion empties goes with it. Every
other byte is kept. A document that cannot be read stops the step when its text
seems to hold a retired venue, and so does one the step cannot rewrite.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_CONNECTOR = ("config", "control_system", "connector")
_SERVING = (*_CONNECTOR, "virtual_accelerator", "serving")
#: The stand-in's block under its name, and under the retired one a document
#: left to a person may still hold.
_STANDIN_SERVING = tuple((*_CONNECTOR, name, "serving") for name in ("standin", "live_standin"))
_OLD = "served"
_NEW = "container"
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")
#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
#: An alias as a flow pair's value, from the end of its key.
_ALIAS = re.compile(r"\s*:\s*\*[^\s,\]}]+")

#: A replacement in a text: start, end, new text.
_Edit = tuple[int, int, str]


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    changes: dict[str, bytes | None] = {}
    unread: list[str] = []
    left: list[str] = []
    for path in _profile_files(root):
        rel, data = path.relative_to(root).as_posix(), path.read_bytes()
        try:
            text = data.decode("utf-8")
            if "serving" not in text and "\0" not in text:
                continue
            if not _has_shape(yaml.safe_load(text)):
                raise ValueError
            own = _writable(path, root)
            rewritten = _rewrite(text) if own else text
        except _UNREADABLE:
            held = _venue_in(data.replace(b"\0", b"").decode("utf-8", errors="ignore"))
            if held is not None:
                unread.append(f"`{rel}` cannot be read and seems to hold `{held}`")
            continue
        old = _old_venues(yaml.compose(rewritten)) or _merged_venues(yaml.safe_load(rewritten))
        if old:
            left.append(_left(rel, old[0], own))
        elif rewritten != text:
            changes[rel] = rewritten.encode("utf-8")
    if unread or left:
        raise ValueError(_refusal(unread, left))
    return changes


def _left(rel: str, held: str, own: bool) -> str:
    """The sentence about the key *held*, which the step cannot change in *rel*."""
    where = (
        "in a block an anchor or a merge (`<<`) shares"
        if own
        else "and is a link or a file of another repository"
    )
    return f"`{rel}` holds `{held}` {where}; correct it there by hand"


def _refusal(unread: list[str], left: list[str]) -> str:
    return "; ".join([*unread, *(["repair the file first"] if unread else []), *left])


def _in_shape(node: Any, target: tuple[str, ...], path: tuple[str, ...] = ()) -> bool:
    """Whether every block of *node* on the way to *target* is a mapping."""
    if not isinstance(node, dict):
        return node is None
    below = [((*path, *key.split(".")), value) for key, value in node.items() if type(key) is str]
    return all(
        _in_shape(value, target, full)
        for full, value in below
        if len(full) < len(target) and target[: len(full)] == full
    )


def _has_shape(document: Any) -> bool:
    """Whether every block that leads to a venue is a mapping, and the venue one word."""
    if not all(_in_shape(document, target) for target in (_SERVING, *_STANDIN_SERVING)):
        return False
    return not any(isinstance(value, dict | list) for value in _values_at(document, _SERVING))


def _values_at(node: Any, target: tuple[str, ...]) -> list[Any]:
    """Every value *node* states at the path *target*, however its keys are spelled."""
    if not target or not isinstance(node, dict):
        return [] if target else [node]
    found: list[Any] = []
    for key, value in node.items():
        names = tuple(key.split(".")) if isinstance(key, str) else ("",)
        if target[: len(names)] == names:
            found += _values_at(value, target[len(names) :])
    return found


def _venue_in(text: str) -> str | None:
    """The retired venue *text*, which no reader takes, seems to hold; comments do not count."""
    text = _COMMENT.sub(r"\1", text)
    keys = set(re.findall(r"""(?<![\w/-])(\w+)["']?\s*[:.]""", text))
    if "serving" not in keys:
        return None
    if re.search(rf"(?<![\w/-]){_OLD}(?![\w/-])", text):
        return f"serving: {_OLD}"
    for target in _STANDIN_SERVING:
        name = target[-2]
        if name in keys:
            return f"{name}.serving"
    return None


def _old_venues(document: yaml.Node | None) -> list[str]:
    """Each retired venue *document* states."""
    standin = [
        ".".join(target[-2:])
        for target in _STANDIN_SERVING
        for _key, _value, path in _spelled(document, target)
        if path == target
    ]
    return standin + [
        f"serving: {_OLD}"
        for _key, value, path in _spelled(document, _SERVING)
        if path == _SERVING and isinstance(value, yaml.ScalarNode) and value.value == _OLD
    ]


def _merged_venues(document: Any) -> list[str]:
    """Each retired venue *document* holds, one a merge (``<<``) brings in included."""
    standin = [".".join(t[-2:]) for t in _STANDIN_SERVING if _values_at(document, t)]
    return standin + [f"serving: {_OLD}"] * (_OLD in _values_at(document, _SERVING))


def _rewrite(text: str) -> str:
    if "serving" not in text:
        return text
    document = yaml.compose(text)
    if not isinstance(document, yaml.MappingNode):
        return text
    doomed = {
        id(key)
        for target in _STANDIN_SERVING
        for key, _value, path in _spelled(document, target)
        if path == target
    }
    edits = [
        _respelled(text, value, _NEW)
        for _key, value, path in _spelled(document, _SERVING)
        if path == _SERVING and isinstance(value, yaml.ScalarNode) and value.value == _OLD
    ]
    if doomed:
        edits.extend(_document_removal(text, document, doomed))
    rewritten = _edited(text, edits)
    try:
        yaml.compose(rewritten)
    except (yaml.YAMLError, ValueError, OverflowError):
        return text  # an anchor inside a deleted pair is used elsewhere
    return rewritten


# ── Which files ──────────────────────────────────────────────────────────────


def _profile_files(root: Path) -> list[Path]:
    """``profile.yml``, every layer and variant file, and the ``extends`` bases inside *root*."""
    pending = [root / "profile.yml"]
    for name in _LAYER_DIRS:
        directory = root / name
        if directory.is_dir():
            pending.extend(
                child
                for child in sorted(directory.iterdir())
                if child.suffix in _YAML_SUFFIXES and not child.name.startswith(".")
            )
    found: list[Path] = []
    while pending:
        path = pending.pop(0)
        if path in found or not path.is_relative_to(root) or not path.is_file():
            continue
        found.append(path)
        pending.extend(
            Path(os.path.normpath(at / base))
            for base in _extends(path)
            for at in _anchors(path, root)
        )
    return found


def _anchors(path: Path, root: Path) -> list[Path]:
    """The directories an ``extends`` of *path* is looked up from.

    A build lays a variant over ``profile.yml`` before it follows ``extends``, so
    a variant names its base from the root.
    """
    return [path.parent, root] if path.parent == root / "profiles" else [path.parent]


def _extends(path: Path) -> list[str]:
    try:
        document = yaml.safe_load(path.read_bytes().decode("utf-8"))
    except (OSError, *_UNREADABLE):
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
        return [base.strip() for base in _EXTENDS.findall(text) if base]
    bases = document.get("extends") if isinstance(document, dict) else None
    return _texts(bases)


def _texts(value: Any, depth: int = 4) -> list[str]:
    """Every text in *value*, whatever its shape."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list) and depth:
        return [text for item in value for text in _texts(item, depth - 1)]
    return [value] if isinstance(value, str) else []


def _writable(path: Path, root: Path) -> bool:
    """Whether *path* is a plain file of this repository, reached through no link."""
    step = root
    for part in path.relative_to(root).parts:
        step = step / part
        if step.is_symlink() or (step / ".git").exists():
            return False
    return True


# ── Keys, however they are spelled ───────────────────────────────────────────


def _spelled(
    node: yaml.Node | None, target: tuple[str, ...], prefix: tuple[str, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node, tuple[str, ...]]]:
    """Every pair under *node* stating *target* or a key below it: its key, value and path.

    A key may hold one segment of the path or several, dotted.
    """
    if not isinstance(node, yaml.MappingNode):
        return
    for key, value in node.value:
        if not isinstance(key, yaml.ScalarNode):
            continue
        path = (*prefix, *key.value.split("."))
        if path[: len(target)] == target:
            yield key, value, path
        elif target[: len(path)] == path:
            yield from _spelled(value, target, path)


# ── Edits of the text ────────────────────────────────────────────────────────


def _respelled(text: str, node: yaml.ScalarNode, new: str) -> _Edit:
    """*node* rewritten to say *new*, keeping its quotes."""
    start, end = node.start_mark.index, node.end_mark.index
    return start, end, text[start:end].replace(node.value, new, 1)


def _edited(text: str, edits: Iterable[_Edit]) -> str:
    for start, end, new in sorted(set(edits), reverse=True):
        text = text[:start] + new + text[end:]
    return text


# ── Deleting a key ───────────────────────────────────────────────────────────


def _removal(
    text: str, mapping: yaml.MappingNode, doomed: set[int], inside: tuple[int, ...] = ()
) -> list[_Edit] | None:
    """The edits deleting the *doomed* keys (by id) at and below *mapping*.

    A mapping the deletion empties goes with its key; None when that is
    *mapping* itself. A mapping that holds itself, one of those *inside* names
    by id, is cut where it stands and not again where it is named.
    """
    inside = (*inside, id(mapping))
    gone: list[int] = []
    edits: list[_Edit] = []
    for index, (key, value) in enumerate(mapping.value):
        if id(key) in doomed:
            gone.append(index)
        elif isinstance(value, yaml.MappingNode) and value.value and id(value) not in inside:
            below = _removal(text, value, doomed, inside)
            if below is None:
                gone.append(index)
            else:
                edits.extend(below)
    if len(gone) == len(mapping.value):
        return None
    return edits + _cut(text, mapping, gone)


def _document_removal(text: str, document: yaml.MappingNode, doomed: set[int]) -> list[_Edit]:
    """:func:`_removal` over a whole document, whose ``config:`` stays, as ``{}`` when emptied."""
    edits: list[_Edit] = []
    gone: list[int] = []
    for index, (key, value) in enumerate(document.value):
        if id(key) in doomed:
            gone.append(index)
        elif key.value == "config" and isinstance(value, yaml.MappingNode) and value.value:
            below = _removal(text, value, doomed)
            if below is None:
                below = _cut(text, value, list(range(len(value.value))))
                if not value.flow_style:
                    colon = text.index(":", key.end_mark.index) + 1
                    below.append((colon, colon, " {}"))
            edits.extend(below)
    return edits + _cut(text, document, gone)


def _cut(text: str, mapping: yaml.MappingNode, gone: list[int]) -> list[_Edit]:
    """The edits deleting the pairs at the positions *gone* of *mapping*."""
    pairs = mapping.value
    if not mapping.flow_style:
        return [_cut_lines(text, *pairs[index]) for index in gone]
    kept = [index for index in range(len(pairs)) if index not in gone]
    if not kept:
        return [(mapping.start_mark.index, mapping.end_mark.index, "{}")]
    edits = [
        (pairs[index][0].start_mark.index, pairs[index + 1][0].start_mark.index, "")
        for index in gone
        if index < kept[-1]
    ]
    if gone and gone[-1] > kept[-1]:
        edits.append((_flow_end(text, *pairs[kept[-1]]), _flow_end(text, *pairs[-1]), ""))
    return edits


def _flow_end(text: str, key: yaml.Node, value: yaml.Node) -> int:
    if value.start_mark.index >= key.end_mark.index:
        return value.end_mark.index
    # An alias: the node's marks are those of its anchor.
    alias = _ALIAS.match(text, key.end_mark.index)
    return alias.end() if alias else key.end_mark.index


def _cut_lines(text: str, key: yaml.Node, value: yaml.Node) -> _Edit:
    """The lines of one block pair, the comment block right above it and the comments inside it."""
    column = key.start_mark.column
    start = key.start_mark.index - column
    end = max(key.end_mark.index, value.end_mark.index)
    # A block collection ends where the next key starts: step back over what lies between.
    while True:
        end = len(text[:end].rstrip())
        line = text.rfind("\n", 0, end) + 1
        if line <= key.start_mark.index or not text[line:end].lstrip().startswith("#"):
            break
        end = line
    end = _line_end(text, end)
    while (indent := _comment_column(text, end)) is not None and indent > column:
        end = _line_end(text, end)
    while start and _comment_column(text, above := _line_start(text, start - 1)) == column:
        start = above
    if start and not text[end : _line_end(text, end)].strip():
        above = _line_start(text, start - 1)
        if not text[above:start].strip():
            start = above
    return start, end, ""


def _line_start(text: str, index: int) -> int:
    return text.rfind("\n", 0, index) + 1


def _line_end(text: str, index: int) -> int:
    newline = text.find("\n", index)
    return len(text) if newline < 0 else newline + 1


def _comment_column(text: str, start: int) -> int | None:
    """The column of the comment filling the line at *start*, or None."""
    line = text[start : _line_end(text, start)]
    stripped = line.lstrip(" ")
    return len(line) - len(stripped) if stripped.startswith("#") else None
