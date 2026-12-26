"""State both endings where one block alone sets ``display.server_health_suffixes``.

A role the block leaves out used to have no ending and now has the default one.
The step writes ``null`` for ``heartbeat`` and ``uptime`` where the block states an
ending and leaves the role out or gives it an unusable value. A block with ``null``
and no ending used to mean both defaults, which the step writes out. ``engineer``
has no default and is never written.

What a block means depends on what is laid over it, so the step edits only where
one block in one file of this repository states the key over all builds. The
builds are ``profile.yml`` alone and ``profile.yml`` with each ``profiles/*.yml``
laid over it, each over the ``extends`` base the two state together. A login file
cannot state the key and is not read.

An edit is kept only when the text then parses to exactly the document with the new
values, so a block that another one shares through a YAML anchor stays as it is.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read, a block that holds itself.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError, RecursionError)

_KEY = ("channel_directory", "display", "server_health_suffixes")
_ROLES = ("heartbeat", "uptime", "engineer")
_DEFAULTS = {"heartbeat": "HEARTBEAT", "uptime": "UPTIME"}

#: What each preset states of the section to a profile that extends it. The place of the
#: section among the keys decides which spelling of a key below it is written last.
_DEMO: dict[str, Any] = {"config": {_KEY[0]: {}}}
_PRESETS: dict[str, dict[str, Any]] = {
    "hello-world": {},
    "demo": _DEMO,
    "control-assistant": _DEMO,
}

#: The base a file names, read from one that does not load.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")

_Path = tuple[str, ...]


class _File(NamedTuple):
    """One profile document. ``unclear`` says that it holds the key in a form no reader takes."""

    path: Path
    text: str
    content: dict[str, Any]
    unclear: bool


class _Build(NamedTuple):
    """One build: its files, the endings it resolves to, and whether each base was found."""

    files: list[_File]
    endings: Any
    complete: bool


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.realpath(root))
    builds = _builds(root)
    files = {file.path: file for build in builds for file in build.files}
    blocks = {
        (file.path, block, prefix)
        for file in files.values()
        for block, prefix in _blocks(file.content)
    }
    if len(blocks) != 1 or any(file.unclear for file in files.values()):
        return {}
    [(path, block, prefix)] = blocks
    readers = [build for build in builds if any(file.path == path for file in build.files)]
    owed = next((owed for owed in (_owed(build.endings) for build in readers) if owed), None)
    if owed is None or not all(build.complete for build in readers) or not _is_own(root, path):
        return {}
    edited = _edited(files[path], block, prefix, owed)
    if edited is None:
        return {}
    return {path.relative_to(root).as_posix(): edited.encode("utf-8")}


def _owed(endings: Any) -> dict[str, str | None]:
    """What *endings* has to state to mean what it used to mean; empty when it does."""
    if not isinstance(endings, dict):
        return {}
    texts = [role for role in _ROLES if isinstance(endings.get(role), str) and endings[role]]
    if texts:
        return {r: None for r in _DEFAULTS if r not in texts and endings.get(r, "") is not None}
    return dict(_DEFAULTS) if any(endings.get(role, "") is None for role in _DEFAULTS) else {}


def _blocks(document: dict[str, Any]) -> Iterator[tuple[_Path, str]]:
    """Each block of *document* that states the key: the keys that lead to it below
    ``config:``, and what stands before the role in each of its own keys.
    """
    config = document.get("config")
    for key, value in config.items() if isinstance(config, dict) else ():
        names = tuple(key.split(".")) if isinstance(key, str) else ()
        if len(names) > len(_KEY) and names[: len(_KEY)] == _KEY:
            yield (), ".".join(_KEY) + "."
        elif names and names == _KEY[: len(names)]:
            rest = _KEY[len(names) :]
            for name in rest:
                if not isinstance(value, dict) or name not in value:
                    break
                value = value[name]
            else:
                yield (key, *rest), ""


# --- the builds --------------------------------------------------------------


def _builds(root: Path) -> list[_Build]:
    """The build of ``profile.yml`` alone, and one with each variant over it."""
    profile, folder = root / "profile.yml", root / "profiles"
    if not profile.is_file():
        return []
    variants = [
        path
        for path in (sorted(folder.iterdir()) if folder.is_dir() else [])
        if path.suffix == ".yml" and not path.name.startswith(".") and path.is_file()
    ]
    return [_build(root, [profile]), *(_build(root, [profile, path]) for path in variants)]


def _build(root: Path, named: list[Path]) -> _Build:
    """The build of the files *named*, laid over each other and then over their base."""
    files = [_load(path) for path in named]
    try:
        top: dict[str, Any] = {}
        for file in files:
            top = _union(top, file.content)
        layers, base, folder, complete = [top], top.get("extends"), root, True
        while base is not None:
            preset = _PRESETS.get(base.replace("_", "-")) if isinstance(base, str) else None
            if preset is not None:
                layers.append(preset)
                break
            below = _base(folder, base)
            if below is None or below.path in [
                file.path for file in (files[0], *files[len(named) :])
            ]:
                complete = False
                break
            files.append(below)
            layers.append(below.content)
            folder, base = below.path.parent, below.content.get("extends")
        merged: dict[str, Any] = {}
        for layer in reversed(layers):
            merged = _union(merged, layer)
        return _Build(files, _endings(merged.get("config")), complete)
    except RecursionError:
        return _Build(files, None, False)


def _base(folder: Path, base: Any) -> _File | None:
    """The file *base* names from *folder*, ``None`` when none is there."""
    try:
        path = folder / base
        return _load(path) if path.is_file() else None
    except (TypeError, ValueError):  # no name, or one no path can hold
        return None


def _load(named: Path) -> _File:
    """The profile document at *named*, with nothing but its base where it cannot be read."""
    path = Path(os.path.realpath(named))
    data = path.read_bytes()
    text = data.replace(b"\0", b"").decode("utf-8", errors="ignore")
    holds = _KEY[-1] in _COMMENT.sub(r"\1", text)
    try:
        content = yaml.safe_load(data.decode("utf-8"))
        if not isinstance(content, dict | None):
            raise ValueError("no mapping")
    except _UNREADABLE:
        named = [base.strip() for base in _EXTENDS.findall(text) if base]
        # A server states an `extends` too, which names no file.
        base = max(named, key=lambda base: base.endswith((".yml", ".yaml")), default="")
        return _File(path, text, {} if base in ("", "~", "null") else {"extends": base}, holds)
    return _File(path, text, content or {}, holds and _is_misshapen(content or {}))


def _is_misshapen(document: dict[str, Any]) -> bool:
    """Whether a list stands for a block on the way to an ending, or a block for an ending."""
    config = document.get("config")
    if not isinstance(config, dict):
        return isinstance(config, list)
    for key, value in config.items():
        names = tuple(key.split(".")) if isinstance(key, str) else ()
        if not names or names[: len(_KEY)] != _KEY[: len(names)]:
            continue
        for name in _KEY[len(names) :]:
            if not isinstance(value, dict):
                break
            value = value.get(name)
        endings = [value]
        if len(names) <= len(_KEY):
            if isinstance(value, list) and value:
                return True
            endings = [value.get(role) for role in _ROLES] if isinstance(value, dict) else []
        if len(names) > len(_KEY) + 1 or any(isinstance(e, dict | list) for e in endings):
            return True
    return False


def _union(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """The build's merge as far as the endings need it: mappings join, else the child wins."""
    merged = dict(base)
    for key, value in child.items():
        below = merged.get(key)
        if isinstance(below, dict) and isinstance(value, dict):
            value = _union(below, value)
        merged[key] = value
    return merged


def _endings(config: Any) -> Any:
    """What a build of *config* writes at the key: each entry of ``config:`` in order, in
    the place of what stood there.
    """
    tree: dict[str, Any] = {}
    for key, value in config.items() if isinstance(config, dict) else ():
        *above, leaf = str(key).split(".")
        node = tree
        for part in above:
            held = node.get(part)
            node[part] = dict(held) if isinstance(held, dict) else {}
            node = node[part]
        node[leaf] = value
    found: Any = tree
    for name in _KEY:
        found = found.get(name) if isinstance(found, dict) else None
    return found


def _is_own(root: Path, path: Path) -> bool:
    """Whether *path* lies in the repository at *root* and in no repository nested in it."""
    if not path.is_relative_to(root):
        return False
    parents = list(path.relative_to(root).parents)[:-1]
    return not any(os.path.lexists(root / parent / ".git") for parent in parents)


# --- the edit ----------------------------------------------------------------


def _edited(file: _File, block: _Path, prefix: str, owed: dict[str, str | None]) -> str | None:
    """The text of *file* with *owed* in the block, ``None`` when it cannot be written there."""
    text = _with_endings(file.text, ("config", *block), prefix, owed)
    if text is None:
        return None
    stated = {f"{prefix}{role}": ending for role, ending in owed.items()}
    try:
        wanted = _document_with(file.content, ("config", *block), stated)
        return text if yaml.safe_load(text) == wanted else None
    except _UNREADABLE:
        return None


def _document_with(document: dict[str, Any], path: _Path, stated: dict[str, Any]) -> dict[str, Any]:
    """*document* with *stated* in the block at *path*."""
    if not path:
        return {**document, **stated}
    return {**document, path[0]: _document_with(document[path[0]], path[1:], stated)}


def _with_endings(text: str, path: _Path, prefix: str, owed: dict[str, str | None]) -> str | None:
    """*text* with *owed* in the block at *path*: a stated role gets the new value, and any
    other follows the last one stated. ``None`` when the block is not written there.
    """
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    for name in path:
        pairs = node.value if isinstance(node, yaml.MappingNode) else []
        found = [pair for pair in pairs if pair[0].value == name]
        if not found or _is_alias(*found[-1]):
            return None
        node = found[-1][1]
    if not isinstance(node, yaml.MappingNode):
        return None
    written = {
        key.value.removeprefix(prefix): (key, value)
        for key, value in node.value
        if isinstance(key, yaml.ScalarNode) and key.value.startswith(prefix)
    }
    written = {role: written[role] for role in _ROLES if role in written}
    if not written or any(_is_alias(*pair) for pair in written.values()):
        return None
    added = [
        f"{prefix}{role}: {_word(ending)}" for role, ending in owed.items() if role not in written
    ]
    cuts = []  # at one place, the later part of the text comes first
    if added:
        last = max(written.values(), key=lambda pair: pair[0].start_mark.index)
        cuts.append(_insertion(text, last, added, bool(node.flow_style)))
    for role, ending in owed.items():
        if role in written:
            cuts.append(_replacement(text, written[role][1], _word(ending)))
    for start, end, word in sorted(cuts, key=lambda cut: cut[0], reverse=True):
        text = text[:start] + word + text[end:]
    return text


def _is_alias(key: yaml.Node, value: yaml.Node) -> bool:
    """Whether *value* is written somewhere above its key, and only named here."""
    return bool(value.start_mark.index < key.start_mark.index)


def _word(ending: str | None) -> str:
    return "null" if ending is None else ending


def _replacement(text: str, value: yaml.Node, word: str) -> tuple[int, int, str]:
    start, end = value.start_mark.index, value.end_mark.index
    if start < end:
        return start, end, word
    return start, end, f" {word}" if text[start - 1] == ":" else f": {word}"


def _insertion(
    text: str, last: tuple[yaml.Node, yaml.Node], added: list[str], flow: bool
) -> tuple[int, int, str]:
    """*added* behind the entry *last*: on its line in a flow block, else on lines of their own."""
    key, value = last
    end = value.end_mark.index
    if flow:
        return end, end, "".join(f", {entry}" for entry in added)
    newline = "\r\n" if "\r\n" in text else "\n"
    indent = text[text.rfind("\n", 0, key.start_mark.index) + 1 : key.start_mark.index]
    lines = "".join(f"{indent}{entry}{newline}" for entry in added)
    following = end if text[end - 1] == "\n" else text.find("\n", end) + 1
    if following == 0:  # the file ends without a line break
        return len(text), len(text), newline + lines.removesuffix(newline)
    return following, following, lines
