"""Each build whose ``display.server_health_suffixes`` leaves ``heartbeat`` or ``uptime`` out.

A role that is left out used to have no ending and now has the default one, so such
a build looks up other channels than before. A sentence names the file and the line
of the block, what to write there, and the builds that need it. A build is done when
each of the two is stated, as a text that is not empty or as ``null``.

The builds of a repository are ``profile.yml`` alone and ``profile.yml`` with each
``profiles/*.yml`` laid over it, each over the ``extends`` base the two state
together. A login file cannot state the key and is not read. A file that cannot be
read, or that holds a list where a block or an ending belongs, is named where its
text holds the key.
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


class _Text(str):
    """A text of a YAML file, with the line it is written on."""

    line: int


class _Loader(yaml.SafeLoader):
    """Loads what the build loads; each text keeps its line."""


def _placed(loader: _Loader, node: yaml.ScalarNode) -> _Text:
    text = _Text(loader.construct_scalar(node))
    text.line = node.start_mark.line + 1
    return text


_Loader.add_constructor("tag:yaml.org,2002:str", _placed)


class _File(NamedTuple):
    """One profile document. ``faults`` says, by line, why it does not state the key as it
    should.
    """

    path: Path
    name: str
    content: dict[str, Any]
    faults: list[tuple[int, str]]


class _Build(NamedTuple):
    """One build: how a sentence names it, its files, highest first, the endings it
    resolves to, and why a base of it was not found, empty when each was.
    """

    name: str
    files: list[_File]
    endings: Any
    missing: str


def remaining(root: Path) -> list[str]:
    root = Path(os.path.realpath(root))
    # The builds of each place, what to write there, and the base that is missing.
    needs: dict[tuple[str, int, tuple[str, ...], str], list[str]] = {}
    left: set[tuple[str, int, str]] = set()
    for build in _builds(root):
        faults = {(file.name, *fault) for file in build.files for fault in file.faults}
        left |= faults
        place = next(((f.name, line) for f in build.files for line in _lines(f.content)), None)
        if faults or place is None:
            continue
        owed = _owed(build.endings)
        if owed or (build.missing and _unstated(build.endings)):
            words = [f"`{role}: {ending or 'null'}`" for role, ending in owed.items()]
            needs.setdefault((*place, tuple(words), build.missing), []).append(build.name)
    for (name, line, words, missing), builds in needs.items():
        if missing:
            says = (
                f"leaves `heartbeat` or `uptime` out, and {missing}. Put the base in place, or "
                "state both here, each as an ending or `null`."
            )
        else:
            says = (
                f"needs {_and([*words])} there: without it, the build of {_and(builds)} looks up "
                "other channels than before."
            )
        left.add((name, line, f"sets `{'.'.join(_KEY)}`, which {says}"))
    return [f"`{name}` line {line} {says}" for name, line, says in sorted(left)]


def _and(parts: list[str]) -> str:
    return " and ".join([*([", ".join(parts[:-1])] if parts[:-1] else []), parts[-1]])


def _unstated(endings: Any) -> list[str]:
    """Which of the two roles *endings* does not state, where it states any role at all."""
    if not isinstance(endings, dict) or not any(role in endings for role in _ROLES):
        return []
    return [
        role for role in _DEFAULTS if endings.get(role, "") is not None and not _text(endings, role)
    ]


def _text(endings: dict[str, Any], role: str) -> bool:
    ending = endings.get(role)
    return isinstance(ending, str) and ending != ""


def _owed(endings: Any) -> dict[str, str | None]:
    """What *endings* has to state to mean what it used to mean; empty when it states both.

    Two roles that are ``null`` may be meant so, whatever they used to mean.
    """
    unstated = _unstated(endings)
    if unstated and any(_text(endings, role) for role in _ROLES):
        return dict.fromkeys(unstated)
    return dict(_DEFAULTS) if len(unstated) == 1 else {}


# --- what a file states ------------------------------------------------------


def _lines(document: dict[str, Any]) -> Iterator[int]:
    """The line of each block of *document* that states endings."""
    for key, below, value in _spellings(document):
        if below or isinstance(value, dict):
            yield key.line


def _spellings(document: dict[str, Any]) -> Iterator[tuple[_Text, _Path, Any]]:
    """Each key below ``config:`` that spells the setting or a role of it, the names it
    spells below the setting, and its value.

    Where a value on the way is no block, its own key is given.
    """
    config = document.get("config")
    for key, value in config.items() if isinstance(config, dict) else ():
        if not isinstance(key, _Text):
            continue
        names = tuple(key.split("."))
        if names[: len(_KEY)] != _KEY[: len(names)]:
            continue
        for name in _KEY[len(names) :]:
            inner = [k for k in value if k == name] if isinstance(value, dict) else []
            if not inner:
                break
            key, value = inner[0], value[inner[0]]
        else:
            yield key, names[len(_KEY) :], value
            continue
        if isinstance(value, list):
            yield key, (), value


def _faults(document: dict[str, Any]) -> Iterator[tuple[int, str]]:
    """The line and the fault of each list that stands for a block, and each block or list
    that stands for an ending.
    """
    for key, below, value in _spellings(document):
        if isinstance(value, list) and value and not below:
            yield key.line, f"sets `{key}` to a list: write it as a block."
            continue
        roles = {".".join(below): (key, value)} if below else {}
        if not below and isinstance(value, dict):
            roles = {role: (role, value[role]) for role in value if role in _ROLES}
        for role, (at, ending) in roles.items():
            if "." in role or isinstance(ending, dict | list):
                kind = "a list" if isinstance(ending, list) else "a block"
                says = f"sets the `{role.split('.')[0]}` of `{'.'.join(_KEY)}` to {kind}: write "
                yield at.line, says + "the ending as text, or `null`."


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
    return [
        _build(root, "`profile.yml` alone", [profile]),
        *(_build(root, f"`profiles/{path.name}`", [path, profile]) for path in variants),
    ]


def _build(root: Path, name: str, named: list[Path]) -> _Build:
    """The build of the files *named*, highest first: laid over each other, and then over
    their base.
    """
    files = [_load(root, path) for path in named]
    by = next((file for file in files if "extends" in file.content), files[-1])
    missing = ""
    try:
        top: dict[str, Any] = {}
        for file in reversed(files):
            top = _union(top, file.content)
        layers, base, folder = [top], top.get("extends"), root
        while base is not None:
            preset = _PRESETS.get(base.replace("_", "-")) if isinstance(base, str) else None
            if preset is not None:
                layers.append(preset)
                break
            below = _base(root, folder, base)
            if below is None:
                missing = f"`{by.name}` extends a base that is not here"
                break
            if below.path in [file.path for file in files[len(named) - 1 :]]:
                missing = f"`{by.name}` extends a base that leads back to itself"
                break
            files.append(below)
            layers.append(below.content)
            by, folder, base = below, below.path.parent, below.content.get("extends")
        merged: dict[str, Any] = {}
        for layer in reversed(layers):
            merged = _union(merged, layer)
        return _Build(name, files, _endings(merged.get("config")), missing)
    except RecursionError:
        return _Build(name, files, None, "")


def _base(root: Path, folder: Path, base: Any) -> _File | None:
    """The file *base* names from *folder*, ``None`` when none is there."""
    try:
        path = folder / base
        return _load(root, path) if path.is_file() else None
    except (TypeError, ValueError):  # no name, or one no path can hold
        return None


def _load(root: Path, named: Path) -> _File:
    """The profile document at *named*, with nothing but its base where it cannot be read."""
    path, name = Path(os.path.realpath(named)), Path(os.path.relpath(named, root)).as_posix()
    data = path.read_bytes()
    text = data.replace(b"\0", b"").decode("utf-8", errors="ignore")
    lines = _COMMENT.sub(r"\1", text).split("\n")
    holding = [number for number, line in enumerate(lines, start=1) if _KEY[-1] in line]
    fault = "is not valid YAML"
    try:
        content = yaml.load(data.decode("utf-8"), Loader=_Loader)
        if isinstance(content, dict | None) and not isinstance((content or {}).get("config"), list):
            return _File(path, name, content or {}, [*_faults(content or {})] if holding else [])
        fault = "holds a list where a block belongs"
    except UnicodeDecodeError:
        fault = "is not UTF-8 text"
    except _UNREADABLE:
        pass
    named = [base.strip() for base in _EXTENDS.findall(text) if base]
    # A server states an `extends` too, which names no file.
    base = max(named, key=lambda base: base.endswith((".yml", ".yaml")), default="")
    content = {} if base in ("", "~", "null") else {"extends": base}
    says = f"names `{_KEY[-1]}`, and the file {fault}: repair the file first."
    return _File(path, name, content, [(line, says) for line in holding])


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
