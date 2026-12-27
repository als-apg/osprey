"""Each ``response_delay_ms`` in a profile document that a build refuses, or may refuse.

The simulator in process alone reads the key. A sentence names the file and the
line, and says which builds run the simulator in process, which run it in its
container, and what is missing where that cannot be told. A key every build that
inherits it reads in process is right and is not named.

The builds of a repository are ``profile.yml`` alone and ``profile.yml`` with
each ``profiles/*.yml`` laid over it, each over the ``extends`` base the two
state together. A login file states neither the key nor where the simulator runs;
the key in one is another entry's to name.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_DELAY = "response_delay_ms"
_CONNECTOR = ("control_system", "connector")
_VA_DELAY = (*_CONNECTOR, "virtual_accelerator", _DELAY)
_STANDIN_DELAY = (*_CONNECTOR, "standin", _DELAY)
_DELAYS = (_VA_DELAY, _STANDIN_DELAY)
_SERVING = (*_CONNECTOR, "virtual_accelerator", "serving")
_IN_PROCESS = "in_process"
_TYPE = ("control_system", "type")
#: The top-level key that is short for :data:`_TYPE`.
_TYPE_SHORT = "connector"

_VENUE_KEYS = (_TYPE_SHORT, "config")

#: What each preset says of the venue to a profile that extends it.
_DEMO = {"config": {"control_system.type": "virtual_accelerator"}}
_PRESETS: dict[str, dict[str, Any]] = {
    "hello-world": {
        "config": {
            "control_system.type": "virtual_accelerator",
            "control_system.connector.virtual_accelerator.serving": _IN_PROCESS,
        }
    },
    "demo": _DEMO,
    "control-assistant": _DEMO,
}

#: The base a file names, read from one that does not load.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_NULLS = ("", "~", "null")
_DELAY_WORD = re.compile(rf"\b{_DELAY}\b")
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_MERGE_TAG = "tag:yaml.org,2002:merge"

_KEEP = "keep the key only where the simulator runs in process"

_Path = tuple[str, ...]


class _File(NamedTuple):
    """One profile document. ``fault`` says why it cannot be read; its ``content`` is then empty."""

    path: Path
    name: str
    text: str
    content: dict[str, Any]
    fault: str | None

    def extends(self) -> Any:
        """The base this file names, also when it does not load; ``None`` for none."""
        if self.fault is None:
            return self.content.get("extends")
        named = [base.strip() for base in _EXTENDS.findall(self.text) if base]
        # A server states an `extends` too, which names no file.
        base = max(named, key=lambda base: base.endswith((".yml", ".yaml")), default="")
        return None if base in _NULLS else base

    def venue(self) -> dict[str, Any]:
        """What this file says that can decide where the simulator runs."""
        return {key: value for key, value in self.content.items() if key in _VENUE_KEYS}


class _Build(NamedTuple):
    """One build: the files it reads, and where it runs the simulator.

    ``above`` holds, for each file, what is laid over it, one mapping for each
    merge. ``in_process`` is ``None`` when it cannot be told, and ``missing`` then
    says why.
    """

    name: str
    above: dict[Path, list[dict[str, Any]]]
    in_process: bool | None
    missing: str

    def inherits(self, path: Path, written: _Path) -> bool:
        """Whether this build reads the key *written* in the file at *path*."""
        return path in self.above and not any(_drops(over, written) for over in self.above[path])


def remaining(root: Path) -> list[str]:
    root = Path(os.path.realpath(root))
    files = _Files(root)
    builds = _builds(files, root)
    left: list[tuple[str, int, str]] = []
    for file in files.read.values():
        for line, says in _places(file, builds):
            left.append((file.name, line, f"`{file.name}` line {line} states {says}."))
    return [sentence for _name, _line, sentence in sorted(set(left))]


def _places(file: _File, builds: list[_Build]) -> Iterator[tuple[int, str]]:
    """The line of each key of *file* that has to change, and what to say of it."""
    if file.fault is not None:
        for number, text in enumerate(file.text.splitlines(), start=1):
            if _DELAY_WORD.search(_COMMENT.sub(r"\1", text)):
                yield number, f"`{_DELAY}`, and the file {file.fault}: repair the file, and {_KEEP}"
        return
    for name, config in _pairs(yaml.compose(file.text, Loader=yaml.SafeLoader)):
        for line, key, written in _delays(config) if name.value == "config" else ():
            readers = [build for build in builds if build.inherits(file.path, written)]
            says = _judged(key, readers)
            if says is not None:
                yield line, f"`{'.'.join(key)}`{says}"


def _judged(key: _Path, readers: list[_Build]) -> str | None:
    """What is wrong with *key* in the builds *readers*; ``None`` when nothing is."""
    if not readers:
        return None
    if key == _STANDIN_DELAY:
        return ", and the stand-in always runs in its container: delete it"
    if all(build.in_process for build in readers):
        return None
    if all(build.in_process is False for build in readers):
        return ", and every build that reads it runs the simulator in its container: delete it"
    clauses = []
    for in_process, venue in ((True, "in process"), (False, "in its container")):
        names = [build.name for build in readers if build.in_process is in_process]
        if names:
            clauses.append(f"{_and(names)} {'runs' if len(names) == 1 else 'run'} it {venue}")
    unknown = [build for build in readers if build.in_process is None]
    for missing in dict.fromkeys(build.missing for build in unknown):
        names = [build.name for build in unknown if build.missing == missing]
        clauses.append(f"where {_and(names)} runs it is not known, because {missing}")
    return (
        f", which only the simulator in process reads: {'; '.join(clauses)}. {_KEEP.capitalize()}"
    )


def _and(parts: list[str]) -> str:
    return " and ".join([*([", ".join(parts[:-1])] if parts[:-1] else []), parts[-1]])


# ── The builds ───────────────────────────────────────────────────────────────


class _Files:
    """The profile documents read so far, each by its real path."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.read: dict[Path, _File] = {}

    def at(self, named: Path) -> _File | None:
        """The document at *named*, ``None`` when no file is there."""
        try:
            path = Path(os.path.realpath(named))
            if not path.is_file():
                return None
        except ValueError:  # a name no path can hold
            return None
        if path not in self.read:
            text, content, fault = _load(path.read_bytes())
            name = Path(os.path.relpath(named, self.root)).as_posix()
            self.read[path] = _File(path, name, text, content, fault)
        return self.read[path]


def _load(data: bytes) -> tuple[str, dict[str, Any], str | None]:
    """The text of a document, what it holds, and why it cannot be read."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data.replace(b"\0", b"").decode("utf-8", errors="ignore"), {}, "is not UTF-8 text"
    try:
        content = yaml.safe_load(text)
    except _UNREADABLE:
        return text.replace("\0", ""), {}, "is not valid YAML"
    if content is not None and not isinstance(content, dict):
        return text, {}, "holds no mapping"
    if not _has_shape(content or {}):
        return text, {}, "states the simulator's keys in a form no build reads"
    return text, content or {}, None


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
    """Whether each key that is read stands in blocks, and the venue is one word."""
    config = (document or {}).get("config") if isinstance(document, dict) else None
    return all(_in_shape(document, ("config", *key)) for key in (*_DELAYS, _SERVING, _TYPE)) and all(
        isinstance(value, str | None) for names, value in _keys(config if isinstance(config, dict) else {}) if names == _SERVING
    )


def _builds(files: _Files, root: Path) -> list[_Build]:
    """The build of ``profile.yml`` alone, and one with each variant over it."""
    profile, variants = files.at(root / "profile.yml"), root / "profiles"
    if profile is None:
        return []
    overlays = [
        files.at(path)
        for path in (sorted(variants.iterdir()) if variants.is_dir() else [])
        if path.suffix == ".yml" and not path.name.startswith(".")
    ]
    return [
        _build(files, root, f"`{profile.name}` alone", [profile]),
        *(
            _build(files, root, f"`{overlay.name}`", [overlay, profile])
            for overlay in overlays
            if overlay is not None
        ),
    ]


def _build(files: _Files, root: Path, name: str, top: list[_File]) -> _Build:
    """The build of *top*, highest first: laid over each other, and then over their base."""
    bases, preset, missing = _bases(files, root, top)
    above: dict[Path, list[dict[str, Any]]] = {}
    over: list[dict[str, Any]] = []  # highest first
    known: list[dict[str, Any]] | None = None  # what lies over the first file with a fault
    try:
        for at, file in enumerate((*top, *bases)):
            above.setdefault(file.path, over)
            if file.fault is not None and known is None:
                known, preset, missing = over, {}, f"`{file.name}` {file.fault}"
            venue = file.venue()
            over = [_union(venue, *over)] if at < len(top) else [*over, venue]
        merged = preset
        for layer in reversed(over if known is None else known):
            merged = _union(merged, layer)
        return _Build(name, above, _in_process(merged, not missing), missing)
    except RecursionError:
        above = {file.path: [] for file in (*top, *bases)}
        return _Build(name, above, None, "a YAML block in its files holds itself")


def _bases(files: _Files, root: Path, top: list[_File]) -> tuple[list[_File], dict[str, Any], str]:
    """The bases under *top*, nearest first, what the preset below them says, and which
    base is missing, empty for none.
    """
    by = next((file for file in top if "extends" in file.content or file.extends()), top[-1])
    base, folder = by.extends(), root
    bases: list[_File] = []
    while base is not None:
        if not isinstance(base, str):
            return bases, {}, f"the `extends` of `{by.name}` is not one name"
        preset = _PRESETS.get(base.replace("_", "-"))
        if preset is not None:
            return bases, preset, ""
        file = files.at(folder / base)
        if file is None:
            return bases, {}, f"`{by.name}` extends `{base}`, which is not here"
        if file.path in [known.path for known in (top[-1], *bases)]:
            return bases, {}, f"`{by.name}` extends `{base}`, which leads back to itself"
        bases.append(file)
        by, folder, base = file, file.path.parent, file.extends()
    return bases, {}, ""


def _union(base: dict[str, Any], *children: dict[str, Any]) -> dict[str, Any]:
    """The build's merge as far as the venue needs it: mappings join, else the child wins."""
    merged = dict(base)
    for child in children:
        for key, value in child.items():
            below = merged.get(key)
            if isinstance(below, dict) and isinstance(value, dict):
                value = _union(below, value)
            merged[key] = value
    return merged


def _drops(over: dict[str, Any], written: _Path) -> bool:
    """Whether *over* states something else in the place of a block that leads to *written*."""
    node = over
    for name in ("config", *written[:-1]):
        if name not in node:
            return False
        node = node[name]
        if not isinstance(node, dict):
            return True
    return False


def _in_process(merged: dict[str, Any], complete: bool) -> bool | None:
    """Whether the build of *merged* runs the simulator in process.

    It does when any spelling of ``serving`` says so, and when no type is stated.
    Without the whole document, a venue stated in what was read still holds.
    """
    stated = merged.get("config")
    keys = list(_keys(stated if isinstance(stated, dict) else {}))
    servings = [value for names, value in keys if names == _SERVING]
    if _IN_PROCESS in servings:
        return True
    typed = _TYPE_SHORT in merged or any(names == _TYPE for names, _value in keys)
    if complete:
        return not typed
    return False if typed and servings else None


def _keys(node: dict, names: _Path = ()) -> Iterator[tuple[_Path, Any]]:
    """The dotted name and the value of every key below *node*, as deep as ``serving`` lies."""
    for key, value in node.items():
        if isinstance(key, str):
            full = (*names, *key.split("."))
            yield full, value
            if isinstance(value, dict) and len(full) < len(_SERVING):
                yield from _keys(value, full)


# ── The keys and their lines ─────────────────────────────────────────────────


def _delays(
    node: yaml.Node, written: _Path = (), names: _Path = ()
) -> Iterator[tuple[int, _Path, _Path]]:
    """The line of each delay key below *node*, the name it spells, and the keys as written."""
    for key, value in _pairs(node):
        full, path = (*names, *key.value.split(".")), (*written, key.value)
        if full in _DELAYS:
            yield key.start_mark.line + 1, full, path
        elif any(delay[: len(full)] == full for delay in _DELAYS):
            yield from _delays(value, path, full)


def _pairs(
    node: yaml.Node | None, inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The key and value nodes of a mapping, those a ``<<`` merges in included.

    A mapping that merges itself, one of those *inside* names by id, adds nothing.
    """
    if not isinstance(node, yaml.MappingNode) or id(node) in inside:
        return
    for key, value in node.value:
        if not isinstance(key, yaml.ScalarNode):
            continue
        if key.tag == _MERGE_TAG:
            for source in value.value if isinstance(value, yaml.SequenceNode) else (value,):
                yield from _pairs(source, (*inside, id(node)))
        else:
            yield key, value
