"""Each build whose host now gets its images from somewhere else than before.

Two things are listed. A ``deploy:`` block that pulls images fills each of
``prebuilt_images``, ``images.registry`` and ``images.tag`` the build does not state,
so the host pulls OSPREY's own service images too and builds none. Web terminals that
are pulled follow ``images.tag`` where ``modules.web_terminals.image_tag`` is not
stated. A key that is stated keeps its value, also as ``null``.

The builds of a repository are ``profile.yml`` alone and ``profile.yml`` with each
``profiles/*.yml`` laid over it, each over the ``extends`` base the two state
together. A login file cannot state these keys and is not read. A file that cannot be
read, or that holds a list where a block belongs, is named where its text holds one of
the keys; a base that is not here, where the build does not state every answer itself.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read, a block that holds itself.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError, RecursionError)

_TAG = "images.tag"
_FILLED = ("prebuilt_images", "images.registry", _TAG)
_WEB = "modules.web_terminals"
_WEB_TAG = f"{_WEB}.image_tag"

#: What each preset states of these keys to a profile that extends it.
_DEMO: dict[str, Any] = {"config": {_WEB: {"enabled": True, "image_source": "local"}}}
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
#: A key the answer depends on, in the text of a file that does not load.
_HOLDS = re.compile(r"(?<![\w/-])(deploy|images|prebuilt_images|web_terminals)(?=[\"']?\s*(?:[:.]|$))")


class _Text(str):
    """A text of a YAML file, with the line it is written on."""

    line = 1


class _Loader(yaml.SafeLoader):
    """Loads what the build loads, less a block that holds itself; each text keeps its line."""

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self.deep_construct = True


def _placed(loader: _Loader, node: yaml.ScalarNode) -> _Text:
    text = _Text(loader.construct_scalar(node))
    text.line = node.start_mark.line + 1
    return text


_Loader.add_constructor("tag:yaml.org,2002:str", _placed)


class _File(NamedTuple):
    """One profile document. ``faults`` says, by line, why it is not judged."""

    path: Path
    name: str
    content: dict[str, Any]
    faults: list[tuple[int, str]]


class _Build(NamedTuple):
    """One build: how a sentence names it, its files, lowest base first, what a preset
    states below them, and the file and line that name a base that was not found.
    """

    name: str
    files: list[_File]
    preset: dict[str, Any]
    missing: tuple[str, int] | None

    def document(self, files: int | None = None) -> dict[str, Any]:
        """What the build, or its lowest *files*, resolve to."""
        merged = self.preset
        for file in self.files[:files]:
            merged = _union(merged, file.content)
        return merged


def remaining(root: Path) -> list[str]:
    root = Path(os.path.realpath(root))
    builds = _builds(root)
    left: set[tuple[str, int, str]] = set()
    # By the place of a `deploy:` block, the keys that are not stated and the builds.
    unstated: dict[tuple[str, int], tuple[set[str], list[str]]] = {}
    # By the place, the key there and the tag that web terminals now follow, the builds.
    following: dict[tuple[str, int, str, str], list[str]] = {}
    for build in builds:
        faults = {(file.name, *fault) for file in build.files for fault in file.faults}
        left |= faults
        if faults:
            continue
        document = build.document()
        config, tag = _config(document), _followed(document)
        missing = [key for key in _FILLED if not _stated(config, key)]
        if missing and _pulls(document):
            file = _place(build, _pulls)
            place = (file.name, _line(file.content, "deploy"))
            keys, names = unstated.setdefault(place, (set(), []))
            keys.update(missing)
            names.append(build.name)
        if tag:
            file = _place(build, lambda document, tag=tag: _followed(document) == tag)
            line, key = _tag_place(file.content)
            following.setdefault((file.name, line, key, tag), []).append(build.name)
        if build.missing and _open(document, missing):
            says = "extends a base that is not here, and it may say how this host gets its images: "
            left.add((*build.missing, says + "put the base in place first."))
    for (name, line), (keys, names) in unstated.items():
        owed = _and([f"`{key}`" for key in _FILLED if key in keys])
        says = f"states a `deploy:` block that pulls images and leaves {owed} out"
        says += f"{_in(names, builds)}: state {'each' if len(keys) > 1 else 'it'} under `config:`."
        left.add((name, line, says))
    for (name, line, key, tag), names in following.items():
        says = f"states `{key}`, and the web terminals are now pulled at `{tag}`, no longer at "
        says += f"`latest`{_in(names, builds)}: state `{_WEB_TAG}` under `config:`."
        left.add((name, line, says))
    return [f"`{name}` line {line} {says}" for name, line, says in sorted(left)]


def _in(names: list[str], builds: list[_Build]) -> str:
    """The builds a sentence is about, unless it is about every one."""
    return "" if len(names) == len(builds) else f" in the build of {_and(names)}"


def _and(parts: list[str]) -> str:
    return " and ".join([*([", ".join(parts[:-1])] if parts[:-1] else []), parts[-1]])


# --- what a document says about the images -----------------------------------


def _pulls(document: dict[str, Any]) -> bool:
    """Whether the ``deploy:`` block of *document* pulls images."""
    deploy = document.get("deploy")
    return isinstance(deploy, dict) and deploy.get("image_source") != "local"


def _followed(document: dict[str, Any]) -> str:
    """The tag pulled web terminals take from ``images.tag`` in place of ``latest``, if any."""
    config, deploy = _config(document), document.get("deploy")
    source = "" if _pulls(document) else "local"
    if not isinstance(deploy, dict):
        source = _value(config, f"{_WEB}.image_source")
    web = any(key == _WEB or key.startswith(f"{_WEB}.") for key in config if isinstance(key, str))
    nested = config.get("modules")
    web = web or isinstance(nested, dict) and "web_terminals" in nested
    if not web or source == "local" or _value(config, f"{_WEB}.enabled") is False:
        return ""
    return "" if _stated(config, _WEB_TAG) else _other_tag(config)


def _other_tag(config: dict[str, Any]) -> str:
    """The tag ``images.tag`` states, empty when it is none or ``latest``."""
    tag = _value(config, _TAG)
    if isinstance(tag, bool) or not isinstance(tag, str | int | float):
        return ""
    return "" if str(tag).strip() == "latest" else str(tag).strip()


def _open(document: dict[str, Any], missing: list[str]) -> bool:
    """Whether nothing is listed for *document* yet, and a base below it can change that."""
    deploy = document.get("deploy")
    if isinstance(deploy, dict) and (missing or not _pulls(document)) or _followed(document):
        return False
    config = _config(document)
    return bool(missing or _other_tag(config) and not _stated(config, _WEB_TAG))


def _place(build: _Build, holds: Callable[[dict[str, Any]], bool]) -> _File:
    """The file from which on *holds* is true of what *build* resolves to."""
    number = len(build.files)
    while number > 1 and holds(build.document(number - 1)):
        number -= 1
    return build.files[number - 1]


def _line(document: dict[str, Any], name: str) -> int:
    return next((key.line for key in document if key == name), 1)


def _tag_place(document: dict[str, Any]) -> tuple[int, str]:
    """The line and the name of what makes the web terminals follow a tag in *document*."""
    config = _config(document)
    for name in (_TAG, _WEB):
        for key, _ in _spellings(config, name.split(".")):
            return key.line, name
    for key in config:
        if isinstance(key, _Text) and key.startswith(f"{_WEB}."):
            return key.line, key
    return _line(document, "deploy"), "deploy"


def _config(document: dict[str, Any]) -> dict[str, Any]:
    config = document.get("config")
    return config if isinstance(config, dict) else {}


def _stated(config: dict[str, Any], key: str) -> bool:
    return any(True for _ in _spellings(config, key.split(".")))


def _value(config: dict[str, Any], key: str) -> Any:
    """What *config* states at *key*: of several spellings the one with the longest dotted key."""
    return next((value for _, value in reversed([*_spellings(config, key.split("."))])), None)


def _spellings(node: Any, names: list[str]) -> Iterator[tuple[Any, Any]]:
    """Each way *node* spells the key of *names*, dotted or nested: its last key and value."""
    for cut in range(1, len(names) + 1) if isinstance(node, dict) else ():
        for key in [key for key in node if key == ".".join(names[:cut])]:
            if cut == len(names):
                yield key, node[key]
            else:
                yield from _spellings(node[key], names[cut:])


def _faults(document: dict[str, Any]) -> Iterator[tuple[int, str]]:
    """The line and the fault of each list that stands for a block, and of each block or list
    that stands for a tag or an image source.
    """
    config = _config(document)
    blocks = [(key, value) for key, value in document.items() if key == "deploy"]
    for name in ("images", "modules", _WEB):
        blocks += _spellings(config, name.split("."))
    for key, value in blocks:
        if isinstance(value, list) and value:
            yield key.line, f"sets `{key}` to a list: write it as a block."
    words = [(key, _TAG, "it as text, or `null`") for key in _wrong(config, _TAG)]
    for name, stated in ((f"{_WEB}.image_source", config), ("deploy.image_source", document)):
        words += [(key, name, "`registry` or `local`") for key in _wrong(stated, name)]
    for key, name, wanted in words:
        yield key.line, f"sets `{name}` to a block or a list: write {wanted}."


def _wrong(config: dict[str, Any], name: str) -> Iterator[Any]:
    for key, value in _spellings(config, name.split(".")):
        if isinstance(value, dict | list):
            yield key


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
        *(_build(root, f"`profiles/{path.name}`", [profile, path]) for path in variants),
    ]


def _build(root: Path, name: str, named: list[Path]) -> _Build:
    """The build of the files *named*, each laid over the one before, and all over their base."""
    files = [_load(root, path) for path in named]
    by = next((file for file in reversed(files) if "extends" in file.content), files[0])
    preset: dict[str, Any] = {}
    missing = None
    seen, folder, base = [files[0].path], root, by.content.get("extends")
    while base is not None:
        known = _PRESETS.get(base.replace("_", "-")) if isinstance(base, str) else None
        if known is not None:
            preset = known
            break
        below = _base(root, folder, base)
        if below is None or below.path in seen:
            missing = (by.name, _line(by.content, "extends"))
            break
        files.insert(0, below)
        seen.append(below.path)
        by, folder, base = below, below.path.parent, below.content.get("extends")
    return _Build(name, files, preset, missing)


def _base(root: Path, folder: Path, base: Any) -> _File | None:
    """The file *base* names from *folder*, ``None`` when none is there."""
    try:
        path = folder / base
        return _load(root, path) if path.is_file() else None
    except (TypeError, ValueError):  # no name, or one no path can hold
        return None


def _load(root: Path, named: Path) -> _File:
    """What the document at *named* says about the images and its base, with nothing but
    the base where it cannot be read.
    """
    path, name = Path(os.path.realpath(named)), Path(os.path.relpath(named, root)).as_posix()
    data = path.read_bytes()
    text = data.replace(b"\0", b"").decode("utf-8", errors="ignore")
    fault = "cannot be read"
    try:
        content = yaml.load(data.decode("utf-8"), Loader=_Loader)
        if isinstance(content, dict | None) and not isinstance((content or {}).get("config"), list):
            return _File(path, name, content or {}, [*_faults(content or {})])
        fault = "holds a list where a block belongs"
    except _UNREADABLE:
        pass
    bases = [found for found in _EXTENDS.finditer(text) if found.group(1)]
    # A server states an `extends` too, which names no file.
    found = max(bases, key=lambda at: at.group(1).strip().endswith((".yml", ".yaml")), default=None)
    base = found.group(1).strip() if found else ""
    key = _Text("extends")
    key.line = text.count("\n", 0, found.start()) + 1 if found else 1
    content = {} if base in ("", "~", "null") else {key: base}
    for number, line in enumerate(_COMMENT.sub(r"\1", text).split("\n"), start=1):
        if held := _HOLDS.search(line):
            says = f"names `{held.group(1)}`, and the file {fault}: repair the file first."
            return _File(path, name, content, [(number, says)])
    return _File(path, name, content, [])


def _union(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """The build's merge as far as these keys need it: mappings join, else the child wins."""
    merged = dict(base)
    for key, value in child.items():
        below = merged.get(key)
        if isinstance(below, dict) and isinstance(value, dict):
            value = _union(below, value)
        merged[key] = value
    return merged
