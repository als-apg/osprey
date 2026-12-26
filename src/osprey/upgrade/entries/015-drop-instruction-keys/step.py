"""Delete the keys that selected OSPREY's instruction texts from every profile document.

``rules:`` and ``claude_md_template:`` go, and so does the ``rules:`` entry of
``exclude:``, with ``exclude:`` itself when it held nothing else. Each key goes
with the comment right above it; every other byte is kept. The deletion is kept
only when the edited text reads as exactly the document without those keys. A
document that cannot be read stops the step when its text seems to hold such a
key, and so does a key the step cannot delete where it stands.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_KEYS = ("rules", "claude_md_template")
_EXCLUDE = "exclude"
_EXCLUDED = "rules"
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
            document = yaml.safe_load(text)
            if not _in_shape(document, (_EXCLUDE, _EXCLUDED)):
                raise ValueError
        except _UNREADABLE:
            key = _key_in(data.replace(b"\0", b"").decode("utf-8", errors="ignore"))
            if key is not None:
                unread.append(f"`{rel}` cannot be read and seems to hold `{key}`")
            continue
        own = _writable(path, root)
        rewritten = _rewrite(text, document) if own else text
        if rewritten != text:
            changes[rel] = rewritten.encode("utf-8")
        elif (key := _retired_in(document)) is not None:
            left.append(_left(rel, key, own))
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


def _retired_in(document: Any) -> str | None:
    """The first retired key *document* states."""
    if not isinstance(document, dict):
        return None
    held = [key for key in _KEYS if key in document]
    exclude = document.get(_EXCLUDE)
    if isinstance(exclude, dict) and _EXCLUDED in exclude:
        held.append(f"{_EXCLUDE}: {_EXCLUDED}")
    return held[0] if held else None


def _rewrite(text: str, document: Any) -> str:
    """*text*, which loads as *document*, without the retired keys.

    *text* itself when they cannot be cut out of it.
    """
    tree = yaml.compose(text, Loader=yaml.SafeLoader)
    if not isinstance(document, dict) or not isinstance(tree, yaml.MappingNode):
        return text
    wanted = _without_keys(document)
    try:
        if wanted == document:
            return text
        rewritten = _edited(text, _removal(text, tree))
        if not wanted and not tree.flow_style:
            rewritten += "{}\n"
        return rewritten if yaml.safe_load(rewritten) == wanted else text
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):  # a block that holds itself has no end to compare
        return text


def _key_in(text: str) -> str | None:
    """The retired key *text*, which no reader takes, seems to hold; comments do not count."""
    text = _COMMENT.sub(r"\1", text)
    keys = set(re.findall(r"""(?<![\w/-])(\w+)["']?\s*:""", text))
    if _EXCLUDED in keys and _EXCLUDE in keys:
        return f"{_EXCLUDE}: {_EXCLUDED}"
    return next((key for key in _KEYS if key in keys), None)


def _without_keys(document: dict[Any, Any]) -> dict[Any, Any]:
    wanted = {key: value for key, value in document.items() if key not in _KEYS}
    exclude = wanted.get(_EXCLUDE)
    if isinstance(exclude, dict) and _EXCLUDED in exclude:
        kept = {key: value for key, value in exclude.items() if key != _EXCLUDED}
        if kept:
            wanted[_EXCLUDE] = kept
        else:
            del wanted[_EXCLUDE]
    return wanted


def _removal(text: str, tree: yaml.MappingNode) -> list[_Edit]:
    """The edits deleting the retired keys of the document *tree*."""
    edits: list[_Edit] = []
    gone: list[int] = []
    for index, (key, value) in enumerate(tree.value):
        if key.value in _KEYS:
            gone.append(index)
        elif key.value == _EXCLUDE and isinstance(value, yaml.MappingNode) and value.value:
            inner = [i for i, (name, _node) in enumerate(value.value) if name.value == _EXCLUDED]
            if len(inner) == len(value.value):
                gone.append(index)
            else:
                edits.extend(_cut(text, value, inner))
    return edits + _cut(text, tree, gone)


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
    data = path.read_bytes()
    try:
        document = yaml.safe_load(data.decode("utf-8"))
    except _UNREADABLE:
        text = data.replace(b"\0", b"").decode("utf-8", errors="ignore")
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


# ── Edits of the text ────────────────────────────────────────────────────────


def _edited(text: str, edits: Iterable[_Edit]) -> str:
    for start, end, new in sorted(set(edits), reverse=True):
        text = text[:start] + new + text[end:]
    return text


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
