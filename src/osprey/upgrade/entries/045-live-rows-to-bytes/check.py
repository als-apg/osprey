"""Each ``live_max_rows_per_run`` in a profile document, which the build refuses.

The key is named by file and line where a build reads it, whatever its value: in the
``bluesky:`` block, and in the block of a plan lane under ``services`` in ``config:``.
In a login file only the ``bluesky:`` block is read here. What a login states under
``config:`` is another entry's to name.

The builds of a repository are ``profile.yml`` alone and ``profile.yml`` with each
``profiles/*.yml`` laid over it, each over the ``extends`` base the two state
together. A key is not read by a build that puts something else, such as ``null``, in
the place of the block around it. A file that does not load is named where its text
holds the key.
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

_Path = tuple[str, ...]

_ROWS = "live_max_rows_per_run"
_BYTES = "bluesky.live_max_bytes_per_run"
_IN_BLOCK: _Path = ("bluesky", _ROWS)
#: Where a profile states the limit: the block, and each plan lane under ``config:``.
_PLACES = (
    _IN_BLOCK,
    *(
        ("config", "services", lane, _ROWS)
        for lane in ("bluesky", "bluesky_va", "bluesky_live", "bluesky_standin")
    ),
)

#: The bundled presets, by every name a profile may extend. None states the key.
_PRESETS = frozenset({"hello-world", "demo", "control-assistant"})

#: The key in a file that does not load, outside a comment.
_SPELLED = re.compile(rf"\b{_ROWS}\b")
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")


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
    """One YAML file. ``fault`` says why it cannot be read as it stands."""

    path: Path
    name: str
    text: str
    content: dict[str, Any]
    fault: str | None


class _Build(NamedTuple):
    """One build: how a sentence names it, and what is laid over each file it reads,
    one mapping for each merge.
    """

    name: str
    above: dict[Path, list[dict[str, Any]]]

    def reads(self, path: Path, written: _Path) -> bool:
        """Whether this build gets the key *written* from the file at *path*."""
        return path in self.above and not any(_drops(over, written) for over in self.above[path])


#: A place and what to say of it: file, line, sentence.
_Finding = tuple[str, int, str]


def remaining(root: Path) -> list[str]:
    root = Path(os.path.realpath(root))
    files = _Files(root)
    builds = _builds(files, root)
    left: set[_Finding] = set()
    for file in files.read.values():
        left.update(_in_text(file))
        for line, key, written in _stated(file.content, _PLACES):
            readers = [build.name for build in builds if build.reads(file.path, written)]
            if readers:
                says = (
                    f"sets `{key}`, a limit in rows, which the build refuses: delete the line, "
                    f"or set the limit in bytes with `{_BYTES}`."
                )
                left.add((file.name, line, says + _read_by(readers, file, len(builds))))
    for path in _listed(root / "tiers"):
        login = _load(path, f"tiers/{path.name}")
        left.update(_in_text(login))
        for line, key, _written in _stated(login.content, (_IN_BLOCK,)):
            says = (
                f"sets `{key}`, a limit in rows, and a login states no `bluesky:` block: delete "
                f"it here. A limit you need goes into `profile.yml`, as `{_BYTES}`."
            )
            left.add((login.name, line, says))
    return [f"`{name}` line {line} {says}" for name, line, says in sorted(left)]


def _read_by(readers: list[str], file: _File, builds: int) -> str:
    """Which builds read a key of *file*; empty when all do, or only the file's own."""
    if len(readers) == builds or readers == [f"`{file.name}`"]:
        return ""
    named = " and ".join([*([", ".join(readers[:-1])] if readers[:-1] else []), readers[-1]])
    return f" Read by the build of {named}."


def _in_text(file: _File) -> Iterator[_Finding]:
    """The lines of a file that does not load that spell the key."""
    for number, line in enumerate(file.text.splitlines(), start=1) if file.fault else ():
        if _SPELLED.search(_COMMENT.sub(r"\1", line)):
            says = f"sets `{_ROWS}`, and the file {file.fault}: repair the file first."
            yield file.name, number, says


def _stated(
    node: dict[Any, Any], places: tuple[_Path, ...], names: _Path = (), written: _Path = ()
) -> Iterator[tuple[int, str, _Path]]:
    """The line of each key below *node* that is one of *places*, its dotted name, and the
    keys as written. A key below the first may be dotted.
    """
    for key, value in node.items():
        if not isinstance(key, _Text):
            continue
        full, path = (*names, *(key.split(".") if names else (key,))), (*written, key)
        if full in places:
            yield key.line, ".".join(full).removeprefix("config."), path
        elif isinstance(value, dict) and any(place[: len(full)] == full for place in places):
            yield from _stated(value, places, full, path)


def _drops(over: dict[str, Any], written: _Path) -> bool:
    """Whether *over* states something else in the place of a block that leads to *written*."""
    node = over
    for name in written[:-1]:
        if name not in node:
            return False
        node = node[name]
        if not isinstance(node, dict):
            return True
    return False


# --- the files and the builds ------------------------------------------------


class _Files:
    """The profile documents the builds read, each by its real path."""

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
            self.read[path] = _load(path, Path(os.path.relpath(named, self.root)).as_posix())
        return self.read[path]


def _load(path: Path, name: str) -> _File:
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.replace(b"\0", b"").decode("utf-8", errors="ignore")
        return _File(path, name, text, {}, "is not UTF-8 text")
    try:
        content = yaml.load(text, Loader=_Loader)
    except _UNREADABLE:
        return _File(path, name, text.replace("\0", ""), {}, "is not valid YAML")
    if content is not None and not isinstance(content, dict):
        return _File(path, name, text, {}, "holds no mapping")
    fault = "holds a list where a block belongs" if _lists_a_block(content, ()) else None
    return _File(path, name, text, content or {}, fault)


def _lists_a_block(node: Any, names: _Path) -> bool:
    """Whether a list stands in place of a block that leads to one of the places."""
    if isinstance(node, list):
        return True
    below = node.items() if isinstance(node, dict) else ()
    return any(
        _lists_a_block(value, full)
        for key, value in below
        if isinstance(key, str)
        for full in ((*names, *(key.split(".") if names else (key,))),)
        if any(len(full) < len(place) and place[: len(full)] == full for place in _PLACES)
    )


def _listed(folder: Path) -> list[Path]:
    return [
        path
        for path in (sorted(folder.iterdir()) if folder.is_dir() else [])
        if path.suffix == ".yml" and not path.name.startswith(".") and path.is_file()
    ]


def _builds(files: _Files, root: Path) -> list[_Build]:
    """The build of ``profile.yml`` alone, and one with each variant over it."""
    profile = files.at(root / "profile.yml")
    if profile is None:
        return []
    builds = [_build(files, root, "`profile.yml` alone", [profile])]
    for path in _listed(root / "profiles"):
        variant = files.at(path)
        if variant is not None:
            builds.append(_build(files, root, f"`{variant.name}`", [variant, profile]))
    return builds


def _build(files: _Files, root: Path, name: str, top: list[_File]) -> _Build:
    """The build of *top*, highest first: laid over each other, and then over their base."""
    above: dict[Path, list[dict[str, Any]]] = {}
    merged: dict[str, Any] = {}
    for file in top:
        above.setdefault(file.path, [merged])
        merged = _over(merged, file.content)
    over, base, folder = [merged], merged.get("extends"), root
    while isinstance(base, str) and base.replace("_", "-") not in _PRESETS:
        below = files.at(folder / base)
        if below is None or below.path in above:
            break
        above[below.path] = over
        over = [*over, below.content]
        base, folder = below.content.get("extends"), below.path.parent
    return _Build(name, above)


def _over(child: dict[str, Any], base: dict[str, Any], depth: int = len(_PLACES[-1])) -> Any:
    """*child* laid over *base* as the build does it, as far down as the key can lie:
    mappings join, else the child wins.
    """
    merged = dict(base)
    for key, value in child.items():
        below = merged.get(key)
        if depth and isinstance(below, dict) and isinstance(value, dict):
            value = _over(value, below, depth - 1)
        merged[key] = value
    return merged
