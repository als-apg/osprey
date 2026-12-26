"""The retired ``writes_enabled`` keys the automatic step left, one sentence for each place.

Read are ``profile.yml``, the files in ``tiers/`` and ``profiles/`` and every
``extends`` base of them inside the deployment. Every retired key counts,
however it is spelled, and so does every comment that still names it; the word
inside a value does not. A login that may be shared, because a file that can say
so is missing, linked or unreadable, is told that file and no value.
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

_SECTION = "control_system"
_CONNECTOR = (_SECTION, "connector")
_OLD = "writes_enabled"
_NEW = "writes"
_NEW_KEY = "control_system.writes"
_NEVER = "never"
_ALLOWED = "allowed"
_SHARED = ("modules", "web_terminals", "shared")
#: What each preset says of the shared logins to a profile that extends it.
_DEMO = {
    "config": {"modules.web_terminals": {"shared": ["logbook", "knowledge", "channel-finder"]}}
}
_PRESETS: dict[str, dict[str, Any]] = {
    "demo": _DEMO,
    "control-assistant": _DEMO,
    "hello-world": {},
}
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")
#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)

#: The overlay ``.env.variant`` selects.
_SELECTED = re.compile(
    r"""^[ \t]*(?:export[ \t]+)?OSPREY_PROFILE_VARIANT[ \t]*=[ \t]*["']?([\w.-]+)""", re.MULTILINE
)
_WORD = re.compile(r"\bwrites_enabled\b")

#: A commented example of a retired key, in any spelling.
_EXAMPLE = re.compile(r"\s*#\s*(?:[^\s#:]+\.)?writes_enabled\s*:")

#: A commented-out key line, as the words after its ``#``.
_COMMENTED_KEY = re.compile(r"[\w\-]*[._][\w.\-]*:(\s|$)")


class _Leaf(NamedTuple):
    """One retired key: its line, its dotted path, and whether its mapping holds nothing else."""

    line: int
    label: str
    alone: bool


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    shared, reasons = _shared_logins(root)
    left: list[str] = []
    for path in _profile_files(root):
        rel = path.relative_to(root)
        try:
            data = path.read_bytes()
        except OSError:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            left.extend(_named_in(data.replace(b"\0", b"").decode("utf-8", errors="ignore"), rel.as_posix(), "is not UTF-8 text"))
            continue
        login = rel.stem if rel.parts[0] == "tiers" else None
        doubt = "" if login is None or login in shared else _and(reasons)
        left.extend(_left_in(text, rel.as_posix(), login in shared, doubt))
    return left


def _and(parts: list[str]) -> str:
    return " and ".join([*([", ".join(parts[:-1])] if parts[:-1] else []), *parts[-1:]])


def _left_in(text: str, name: str, shared: bool, doubt: str) -> list[str]:
    """What is left in one file; *doubt* is why a login may be shared, empty when that is known."""
    try:
        document = yaml.safe_load(text)
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
        comments = _comment_lines(text)
    except _UNREADABLE:
        return _named_in(text.replace("\0", ""), name, "is not valid YAML")
    if _lists_a_block(document):
        return _named_in(text, name, "holds a list where a block belongs")
    return [
        *_left_keys(document, tree, name, shared, doubt),
        *(_said_of_comment(text.split("\n"), line, name) for line in comments),
    ]


def _lists_a_block(node: Any, path: tuple[str, ...] = ()) -> bool:
    """Whether a list stands in place of a block a retired key is stated in."""
    if isinstance(node, list):
        return True
    way = ("config", _SECTION, "connector", "", "")
    return isinstance(node, dict) and any(
        _lists_a_block(value, full)
        for key, value in node.items()
        if isinstance(key, str)
        for full in ((*path, *((key,) if path == way[:3] else key.split("."))),)
        if len(full) < 5 and full[:3] == way[: min(3, len(full))]
    )


def _named_in(text: str, name: str, fault: str) -> list[str]:
    """The lines of a file no reader takes that name the retired key."""
    return [
        f"`{name}` {fault} and names the retired `{_OLD}` on line {line}; fix the "
        f"file, then state `{_NEW_KEY}` in its place"
        for line, content in enumerate(text.split("\n"), start=1)
        if _WORD.search(content)
    ]


def _said_of_comment(lines: list[str], line: int, name: str) -> str:
    """The sentence for the comment on *line*, with the prose above when it is an example of the key."""
    index = line - 2
    while index >= 0 and (_EXAMPLE.match(lines[index]) or lines[index].strip() == "#"):
        index -= 1  # one comment explains every example of the block below it
    above = lines[index].strip() if index >= 0 else ""
    words = above.lstrip("#").strip()
    prose = above.startswith("#") and bool(words) and not _COMMENTED_KEY.match(words)
    if _EXAMPLE.match(lines[line - 1]) and prose:
        where = "right above" if index == line - 2 else "above"
        return (
            f"`{name}` line {line} is a commented example of the retired `{_OLD}`; delete it, and "
            f"reword the comment {where} it, `{above}`, for `{_NEW_KEY}` or delete that too"
        )
    return (
        f"`{name}` line {line} has a comment about the retired `{_OLD}`; reword it for "
        f"`{_NEW_KEY}`, or delete it"
    )


def _left_keys(
    document: Any, tree: yaml.Node | None, name: str, shared: bool, doubt: str
) -> list[str]:
    config = document.get("config") if isinstance(document, dict) else None
    if not isinstance(config, dict) or not isinstance(tree, yaml.MappingNode):
        return []
    leaves: list[_Leaf] = []
    current: list[Any] = []
    for key, value in tree.value:
        if isinstance(key, yaml.ScalarNode) and key.value == "config":
            _scan(value, (), leaves, current)
    current.extend(_stated_ceilings(config))  # a merge key brings one no node spells
    answers = _retired_answers(_expanded(config).get(_SECTION))
    answer = _ALLOWED if any(value is True for value in answers) and not shared else _NEVER
    if any(value != _NEVER for value in (answer, *current)) and doubt:
        first = (
            f"`{'.'.join(_SHARED)}` may name this login, and one it names is always `{_NEVER}`, "
            f"but {doubt}; settle that first, then "
        )
    else:
        first = doubt = ""
    if not leaves and answers:
        return [
            f"`{name}` takes a retired `{_OLD}` in `{_SECTION}` from a YAML alias; {first}delete "
            f"it where the alias is defined and state `{_NEW_KEY}{f': {_NEVER}' if shared else ''}`"
        ]
    if doubt:
        ask = f"{first}state `{_NEW_KEY}` once in this file and delete"
    elif not current:
        ask = f"write `{_NEW_KEY}: {answer}` once in this file and delete"
    elif all(value == answer for value in current):
        ask = f"`{_NEW_KEY}` already says the same, so delete"
    elif shared:
        ask = (
            f"`{'.'.join(_SHARED)}` names this login, so set `{_NEW_KEY}: {_NEVER}` once in this "
            "file and delete"
        )
    else:
        ask = (
            f"the retired keys say `{answer}` and `{_NEW_KEY}` does not, so keep `{_NEW_KEY}` at the "
            "value you mean and delete"
        )
    return [
        f"`{name}` line {leaf.line} spells the retired `{leaf.label}`; {ask} this key"
        + (" with the block it leaves empty" if leaf.alone else "")
        for leaf in leaves
    ]


def _scan(
    mapping: yaml.Node, prefix: tuple[str, ...], leaves: list[_Leaf], current: list[Any]
) -> None:
    """Record every write-posture key under *mapping*, whose path from ``config:`` is *prefix*.

    A key is split on its dots, except a direct child of the connector table,
    which is one connector type whole (``mypkg.Mod``).
    """
    for key, value in mapping.value if isinstance(mapping, yaml.MappingNode) else ():
        if not isinstance(key, yaml.ScalarNode):
            continue
        path = prefix + ((key.value,) if prefix == _CONNECTOR else tuple(key.value.split(".")))
        per_type = path[:2] == _CONNECTOR
        if path == (_SECTION, _NEW):
            current.append(getattr(value, "value", None))
        elif path == (_SECTION, _OLD) or (per_type and len(path) == 4 and path[3] == _OLD):
            alone = bool(prefix) and len(mapping.value) == 1
            leaves.append(_Leaf(key.start_mark.line + 1, ".".join(path), alone))
        elif path == (_SECTION,) or (per_type and len(path) < 4):
            _scan(value, path, leaves, current)


def _comment_lines(text: str) -> list[int]:
    """The number of every line whose comment names the retired key."""
    masked = list(text)
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        if isinstance(token, yaml.ScalarToken):
            for index in range(token.start_mark.index, token.end_mark.index):
                if masked[index] != "\n":
                    masked[index] = "_"
    return [
        number
        for number, line in enumerate("".join(masked).split("\n"), start=1)
        if _WORD.search(line.partition("#")[2])
    ]


def _expanded(
    mapping: dict, prefix: tuple[str, ...] = (), inside: tuple[int, ...] = ()
) -> dict[str, Any]:
    """The nested tree *mapping* addresses, dotted keys folded in, the last spelling winning.

    A mapping that holds itself, one of those *inside* names by id, adds nothing.
    """
    if id(mapping) in inside:
        return {}
    inside = (*inside, id(mapping))
    tree: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        parts = (key,) if prefix == _CONNECTOR else tuple(key.split("."))
        node = tree
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        leaf = parts[-1]
        if isinstance(value, dict):
            inner = _expanded(value, prefix + parts, inside)
            known = node.get(leaf)
            node[leaf] = {**known, **inner} if isinstance(known, dict) else inner
        else:
            node[leaf] = value
    return tree


def _stated_ceilings(mapping: dict, prefix: tuple[str, ...] = ()) -> Iterator[Any]:
    """Every value the loaded *mapping* gives the new key, a merged (``<<``) one included."""
    for key, value in mapping.items():
        path = (*prefix, *key.split(".")) if isinstance(key, str) else ()
        if path == (_SECTION, _NEW):
            yield value
        elif path == (_SECTION,) and isinstance(value, dict):
            yield from _stated_ceilings(value, path)


def _retired_answers(section: Any) -> list[Any]:
    """The value of every retired leaf of an expanded ``control_system``, each as read."""
    if not isinstance(section, dict):
        return []
    connector = section.get("connector")
    blocks = connector.values() if isinstance(connector, dict) else ()
    return [
        block[_OLD] for block in (section, *blocks) if isinstance(block, dict) and _OLD in block
    ]


# ── Which files ──────────────────────────────────────────────────────────────


def _profile_files(root: Path) -> list[Path]:
    """``profile.yml``, every layer and variant file, and their ``extends`` bases inside *root*."""
    pending = [root / "profile.yml"]
    for name in _LAYER_DIRS:
        directory = root / name
        if directory.is_dir():
            pending.extend(
                child
                for child in sorted(directory.iterdir())
                if child.suffix in _YAML_SUFFIXES and not child.name.startswith(".")
            )
    return _with_bases(pending, root)


def _with_bases(pending: list[Path], root: Path) -> list[Path]:
    """*pending* and every file inside *root* they reach through ``extends``, each once."""
    found: list[Path] = []
    pending = list(pending)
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
    """What *path* extends, read also from a file that is not valid YAML."""
    try:
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    except OSError:
        return []
    try:
        document = yaml.safe_load(text)
    except _UNREADABLE:
        return [base.strip() for base in _EXTENDS.findall(text) if base]
    bases = document.get("extends") if isinstance(document, dict) else None
    return [b for b in (bases if isinstance(bases, list) else [bases]) if isinstance(b, str)]


# ── Which logins are shared ──────────────────────────────────────────────────


class _NotKnown(Exception):
    """Why a build's list of shared logins cannot be told, naming the file at fault."""


def _shared_logins(root: Path) -> tuple[set[str], list[str]]:
    """The logins a build shares, and each reason a build may share more.

    The builds are ``profile.yml`` alone and with each ``profiles/*.yml`` laid over
    it, each over the bases it extends. A login the files above the one at fault
    name is shared, whatever that one says.
    """
    root = Path(os.path.realpath(root))
    shared: set[str] = set()
    reasons: dict[str, None] = {}
    for overlay in (None, *_overlays(root)):
        layers: list[dict[str, Any]] = []
        try:
            _read_build(root, overlay, layers)
        except _NotKnown as why:
            reasons[str(why)] = None
        whole: dict[str, Any] = {}
        for layer in reversed(layers):
            whole = _without_excluded(_union(whole, layer))
        shared |= _named(whole)
    return shared, [*reasons]


def _overlays(root: Path) -> list[Path]:
    """The overlays a build may select, or the folder itself when it is a link to nothing.

    The one ``.env.variant`` selects counts also when it is missing; with no overlay
    at all, a build ignores the selection.
    """
    folder = root / "profiles"
    if not folder.is_dir():
        return [folder] if folder.is_symlink() else []
    found = [
        path
        for path in sorted(folder.iterdir())
        if path.suffix == ".yml"
        and not path.name.startswith(".")
        and (path.is_file() or path.is_symlink())
    ]
    selected = _selected_overlay(root)
    if found and selected is not None and selected not in found:
        found.append(selected)
    return found


def _selected_overlay(root: Path) -> Path | None:
    """The overlay this host's ``.env.variant`` selects, whether or not it is there."""
    try:
        text = (root / ".env.variant").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    named = _SELECTED.findall(text)
    return root / "profiles" / f"{named[-1]}.yml" if named else None


def _read_build(root: Path, overlay: Path | None, layers: list[dict[str, Any]]) -> None:
    """Add to *layers* the profile with *overlay* laid over it, then each base, nearest first."""
    path = root / "profile.yml"
    above = [path]
    layers.append(_layer(root, path))
    if overlay is not None:
        layers[0] = _union(layers[0], _layer(root, overlay))
    while (base := layers[-1].get("extends")) is not None:
        preset = _PRESETS.get(base.replace("_", "-"))
        if preset is not None:
            layers.append(preset)
            return
        path = path.parent / base
        layers.append(_layer(root, path))
        path = Path(os.path.normpath(path))
        if path in above:
            raise _NotKnown(f"`{_name(root, path)}` extends itself")
        above.append(path)


def _layer(root: Path, path: Path) -> dict[str, Any]:
    """What the document at *path* says of its base and of the shared logins."""
    name = _name(root, path)
    try:
        if os.path.realpath(path) != os.path.normpath(path):
            raise _NotKnown(f"`{name}` is behind a link")
        if not path.exists():
            raise _NotKnown(f"`{name}` is missing")
        document = yaml.safe_load(path.read_bytes().decode("utf-8"))
    except (OSError, RecursionError, *_UNREADABLE):
        document = ()
    if document is None:
        return {}
    if not isinstance(document, dict):
        raise _NotKnown(f"`{name}` cannot be read")
    if not isinstance(document.get("extends"), str | None):
        raise _NotKnown(f"`{name}` states `extends` in a form that cannot be read")
    layer = {"extends": document["extends"]} if "extends" in document else {}
    excluded = document.get("exclude")
    for key in ("config", ".".join(_SHARED)):
        excluded = excluded.get(key) if isinstance(excluded, dict) else None
    if isinstance(excluded, list):
        layer["exclude"] = excluded
    if "config" in document:
        try:
            layer["config"] = _leading_to(document["config"], _SHARED)
        except ValueError:
            raise _NotKnown(
                f"`{name}` states `{'.'.join(_SHARED)}` in a form that cannot be read"
            ) from None
    return layer


def _name(root: Path, path: Path) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def _leading_to(value: Any, target: tuple[str, ...]) -> Any:
    """The part of *value* on the way to the list at the path *target*, each key as spelled.

    Raises :class:`ValueError` when something else stands there.
    """
    if value is None:
        return None
    if not target:
        if not isinstance(value, list) or not all(map(_login, value)):
            raise ValueError("not a list of logins")
        return value
    if not isinstance(value, dict):
        raise ValueError("not a mapping")
    kept: dict[str, Any] = {}
    for key, inner in value.items():
        path = tuple(key.split(".")) if isinstance(key, str) else ()
        if path and target[: len(path)] == path:
            kept[key] = _leading_to(inner, target[len(path) :])
    return kept


def _login(item: Any) -> str | None:
    """The login an item of the list names, or ``None`` when it names none."""
    name = item.get("name") if isinstance(item, dict) else item
    return name if isinstance(name, str) and name else None


def _union(below: dict[str, Any], above: dict[str, Any]) -> dict[str, Any]:
    """The build's merge: mappings join, lists add up, else *above* wins."""
    merged = dict(below)
    for key, value in above.items():
        known = merged.get(key)
        if isinstance(known, dict) and isinstance(value, dict):
            value = _union(known, value)
        elif isinstance(known, list) and isinstance(value, list):
            value = [*known, *value]
        merged[key] = value
    return merged


def _without_excluded(layer: dict[str, Any]) -> dict[str, Any]:
    """*layer* less the shared logins it excludes, by the dotted key alone."""
    key = ".".join(_SHARED)
    config, excluded = layer.get("config"), layer.get("exclude", ())
    held = {name: value for name, value in layer.items() if name != "exclude"}
    if isinstance(config, dict) and isinstance(config.get(key), list):
        items = [item for item in config[key] if item not in excluded]
        held["config"] = {**config, key: items}
    return held


def _named(layer: dict[str, Any]) -> set[str]:
    """The logins every list of *layer* names, in any spelling of its key."""
    lists = _values_at(layer.get("config"), _SHARED)
    return {name for items in lists for name in map(_login, items or ()) if name}


def _values_at(mapping: Any, target: tuple[str, ...]) -> Iterator[Any]:
    """Every value *mapping* gives the dotted path *target*, however it is nested."""
    if not isinstance(mapping, dict):
        return
    for key, value in mapping.items():
        path = tuple(key.split(".")) if isinstance(key, str) else ()
        if path == target:
            yield value
        elif path and target[: len(path)] == path:
            yield from _values_at(value, target[len(path) :])
