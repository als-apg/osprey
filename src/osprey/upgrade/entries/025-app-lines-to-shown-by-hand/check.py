"""The retired answers about apps the automatic step left, one sentence for each.

Read are ``profile.yml``, the variant overlays in ``profiles/``, every
``extends:`` base of them inside the deployment, and the login files in
``tiers/``. In the first three a ``shown``, ``panel_hidden`` or ``access`` that
gives one answer for every render counts; in a login file its whole ``apps:``.

While an app is left, so is an ``exclude:`` that keeps a line from being written:
one a build refuses, and one that makes a login shared in one build and a
person's in another.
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
_UNREADABLE = (yaml.YAMLError, ValueError, LookupError, AttributeError)

_PROFILE = "profile.yml"
_VARIANTS = "profiles"
_TIERS = "tiers"
_TIER_SUFFIXES = (".yml", ".yaml")
_LINE_KEYS = ("shown", "panel_hidden", "access")

_WEB_TERMINALS = ("modules", "web_terminals")
_SHARED_KEY = "modules.web_terminals.shared"

#: The presets a profile may extend, each with what it says of the shared
#: logins. A preset passes on no ``apps:``.
_DEMO = {
    "config": {
        "modules.web_terminals": {
            "enabled": True,
            "shared": ["logbook", "knowledge", "channel-finder"],
        }
    }
}
_PRESETS: dict[str, dict[str, Any]] = {
    "hello-world": {},
    "demo": _DEMO,
    "control-assistant": _DEMO,
}


class _Unread(Exception):
    """A build this check cannot follow, because a file of it is not here or cannot be read."""


class _Refused(Exception):
    """An ``exclude:`` a build refuses: the files that share it, the key, and why."""

    def __init__(self, layers: list[Path], key: tuple[str, ...], why: str) -> None:
        super().__init__(why)
        self.layers, self.key, self.why = layers, key, why


class _Build(NamedTuple):
    """What one build says, and the shared logins its last ``exclude:`` lists."""

    merged: dict[str, Any]
    excluded: set[str]


#: A line of a file that cannot be read as YAML and holds an ``apps:`` key.
_APPS_KEY = re.compile(r"""^\s*\{?\s*(["']?)apps\1\s*:(\s|$)""")


#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(r"""^\ufeff?(["']?)extends\1\s*:[ \t]*["']?([^"'#\r\n]+)""", re.MULTILINE)


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    roots = _root_files(root)
    tiers = _children(root / _TIERS, _TIER_SUFFIXES)
    listed = _listed(root)
    left: list[str] = []
    for path in [*roots, *tiers]:
        name = path.relative_to(root).as_posix()
        text = _text(path)
        if text is None:
            # Latin-1 reads any bytes, and the key looked for is plain ASCII.
            readable = path.read_bytes().decode("latin-1")
            left.extend(_unread(readable, name, "UTF-8 text"))
            continue
        try:
            document = yaml.safe_load(text)
            tree = yaml.compose(text, Loader=yaml.SafeLoader)
        except _UNREADABLE:
            left.extend(_unread(text, name, "valid YAML"))
            continue
        if not isinstance(document, dict) or "apps" not in document:
            continue
        if path in roots:
            left.extend(_left_in_root(document["apps"], tree, name))
        else:
            left.extend(_left_in_tier(document["apps"], tree, name, listed))
    return [*left, *_exclusions(root)] if left else []


def _unread(text: str, name: str, wanted: str) -> list[str]:
    return [
        f"`{name}` is not {wanted} and has `apps:` on line {number}; fix the file, then write "
        f"each app's line in `{_PROFILE}` by member"
        for number, line in enumerate(text.split("\n"), start=1)
        if _APPS_KEY.match(line)
    ]


def _left_in_root(apps: Any, tree: yaml.Node | None, name: str) -> list[str]:
    left: list[tuple[int, str]] = []
    for app, entry in apps.items() if isinstance(apps, dict) else ():
        for key, value in entry.items() if isinstance(entry, dict) else ():
            ask = _ask(key, value)
            if ask is not None:
                line = _line(tree, "apps", str(app), key)
                left.append(
                    (line, f"`{name}` line {line} spells the retired `apps.{app}.{key}{ask}")
                )
    return [sentence for _line_number, sentence in sorted(left)]


def _ask(key: str, value: Any) -> str | None:
    """What is retired about *value*, and what to write; ``None`` for a current value."""
    if key == "shown" and isinstance(value, bool):
        return (
            f": {str(value).lower()}`; list the members that see the app, such as "
            "`[host, roster]`, or `[]` for nobody"
        )
    if key == "panel_hidden" and isinstance(value, bool):
        return f": {str(value).lower()}`; key it by member, such as `{{host: true}}`"
    if key == "access" and isinstance(value, (list, str)):
        return "` with one value for every render; key it by member, such as `{roster: [self]}`"
    return None


def _left_in_tier(
    apps: Any, tree: yaml.Node | None, name: str, listed: set[str] | None
) -> list[str]:
    if not isinstance(apps, dict) or not apps:
        return [f"`{name}` line {_line(tree, 'apps')} has an `apps:` key; delete it"]
    left = []
    for app, entry in apps.items():
        keys = entry if isinstance(entry, dict) else ()
        extra = sorted(str(key) for key in keys if key not in _LINE_KEYS)
        if listed is not None and str(app) not in listed:
            ask = (
                f"`{_PROFILE}` does not list that app; list it there if you want it, "
                "and delete the entry here"
            )
        elif extra:
            ask = (
                f"move `{'`, `'.join(extra)}` and who sees it to its entry in `{_PROFILE}`, "
                "and delete the entry here"
            )
        else:
            ask = f"say who sees it on its line in `{_PROFILE}`, and delete the entry here"
        line = _line(tree, "apps", str(app))
        left.append(f"`{name}` line {line} still selects `apps.{app}`; {ask}")
    return left


def _line(tree: yaml.Node | None, *path: str) -> int:
    """The line of the key at *path*, or of the nearest key above it that is spelled."""
    line, node = 1, tree
    for part in path:
        pairs = node.value if isinstance(node, yaml.MappingNode) else []
        found = [pair for pair in pairs if pair[0].value == part]
        if not found:
            break
        key, node = found[-1]
        line = key.start_mark.line + 1
    return line


# ── What an exclusion leaves undecided ───────────────────────────────────────


def _exclusions(root: Path) -> list[str]:
    """One sentence for each ``exclude:`` that keeps an app's line from being written."""
    profile, found = root / _PROFILE, []
    alone: _Build | None = None
    for overlay in (None, *_children(root / _VARIANTS, (".yml",))):
        layers = [profile] if overlay is None else [profile, overlay]
        try:
            build = _build(layers, root)
        except (_Unread, RecursionError):
            continue
        except _Refused as refused:
            place = _place(refused.layers, refused.key, root)
            found.append(f"{place} has {refused.why}, which the build refuses; correct it first")
            continue
        if overlay is None:
            alone = build
        elif alone is not None:
            gone = _shared(alone.merged) - _shared(build.merged)
            persons = sorted(gone & build.excluded)
            if persons:
                place = _place(layers, ("exclude", "config", _SHARED_KEY), root)
                found.append(_split(place, persons, overlay.relative_to(root).as_posix()))
    return list(dict.fromkeys(found))


def _split(place: str, persons: list[str], overlay: str) -> str:
    logins = ", ".join(f"`{login}`" for login in persons)
    tiers = ", ".join(f"`tier:{login}`" for login in persons)
    return (
        f"{place} takes {logins} out of `{_SHARED_KEY}` where `{overlay}` is built; an app's line "
        f"says {tiers} there and {logins} in `{_PROFILE}`; to give a `panel_hidden` or `access` "
        "value, exclude the login in every build or in none"
    )


def _place(layers: list[Path], key: tuple[str, ...], root: Path) -> str:
    """The file, of those that share one ``exclude:``, whose spelling of *key* counts, and the line."""
    path = next((path for path in reversed(layers) if _spells(_load(path), key)), layers[-1])
    try:
        tree = yaml.compose(_text(path) or "", Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        tree = None
    return f"`{path.relative_to(root).as_posix()}` line {_line(tree, *key)}"


def _spells(node: Any, key: tuple[str, ...]) -> bool:
    for part in key:
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def _build(layers: list[Path], root: Path, beneath: tuple[Path, ...] = ()) -> _Build:
    """The documents *layers* as one, over the bases it extends, its ``exclude:`` applied last.

    A base an overlay names is looked up from the folder of ``profile.yml``.
    """
    document: dict[str, Any] = {}
    for path in layers:
        document = _union(document, _read(path))
    base, merged = document.get("extends"), document
    if isinstance(base, str) and base.replace("_", "-") in _PRESETS:
        merged = _union(_PRESETS[base.replace("_", "-")], document)
    elif base is not None:
        path = Path(os.path.normpath(layers[0].parent / base)) if isinstance(base, str) else root
        if not path.is_relative_to(root) or not path.is_file() or path in beneath:
            raise _Unread
        merged = _union(_build([path], root, (*beneath, path)).merged, document)
    return _without_excluded(merged, layers)


def _read(path: Path) -> dict[str, Any]:
    text = _text(path)
    try:
        document = yaml.safe_load(text) if text is not None else ""
    except _UNREADABLE as unreadable:
        raise _Unread from unreadable
    if document is not None and not isinstance(document, dict):
        raise _Unread
    return document or {}


def _union(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """The merge of two layers: the child wins, lists are joined."""
    merged = dict(base)
    for key, value in child.items():
        below = merged.get(key)
        if isinstance(below, dict) and isinstance(value, dict):
            merged[key] = _union(below, value)
        elif isinstance(below, list) and isinstance(value, list):
            joined = [*below, *value]
            plain = all(isinstance(item, str) for item in joined)
            merged[key] = list(dict.fromkeys(joined)) if plain else joined
        else:
            merged[key] = value
    return merged


def _without_excluded(merged: dict[str, Any], layers: list[Path]) -> _Build:
    """*merged* without its ``exclude:``, and without the list items of ``config:`` that names.

    The key it names is compared letter by letter.
    """
    exclude, config = merged.get("exclude"), merged.get("config")
    merged = {key: value for key, value in merged.items() if key != "exclude"}
    if exclude is None:
        return _Build(merged, set())
    if not isinstance(exclude, dict):
        raise _Refused(layers, ("exclude",), "an `exclude:` that is no mapping")
    removals = exclude.get("config", {})
    if not isinstance(removals, dict):
        raise _Refused(
            layers, ("exclude", "config"), "an `exclude.config` that is no mapping of keys to lists"
        )
    for key, removal in removals.items():
        spelled = ("exclude", "config", key)
        if not isinstance(removal, list):
            raise _Refused(layers, spelled, f"an `exclude.config.{key}` that is no list")
        if isinstance(config, dict) and key in config:
            if not isinstance(config[key], list):
                raise _Refused(
                    layers, spelled, f"an `exclude.config.{key}` where `config.{key}` is no list"
                )
            config = {**config, key: [item for item in config[key] if item not in removal]}
            merged["config"] = config
    return _Build(merged, _names(removals.get(_SHARED_KEY)))


def _shared(merged: dict[str, Any]) -> set[str]:
    """The logins ``modules.web_terminals.shared`` names, none while the module is off."""
    config = merged.get("config")
    if not _setting(config, (*_WEB_TERMINALS, "enabled")):
        return set()
    return _names(_setting(config, (*_WEB_TERMINALS, "shared")))


def _names(shared: Any) -> set[str]:
    names = (
        item.get("name") if isinstance(item, dict) else item
        for item in (shared if isinstance(shared, list) else [])
    )
    return {name for name in names if isinstance(name, str) and name}


def _setting(mapping: Any, target: tuple[str, ...]) -> Any:
    """The value *mapping* gives the dotted path *target*; the longer of two keys wins."""
    found = None
    if isinstance(mapping, dict):
        spelled = [tuple(key.split(".")) for key in mapping if isinstance(key, str)]
        for path in sorted(spelled, key=len):
            if path == target:
                found = mapping[".".join(path)]
            elif target[: len(path)] == path:
                value = _setting(mapping[".".join(path)], target[len(path) :])
                found = found if value is None else value
    return found


# ── Which files ──────────────────────────────────────────────────────────────


def _root_files(root: Path) -> list[Path]:
    """``profile.yml``, the variant overlays, and every file of the deployment they extend."""
    found: list[Path] = []
    for path in (root / _PROFILE, *_children(root / _VARIANTS, (".yml",))):
        found.extend(step for step in _with_bases(path, root) if step not in found)
    return found


def _with_bases(path: Path, root: Path) -> Iterator[Path]:
    """*path* and the files it extends; an overlay's base is named from the root."""
    seen: set[Path] = set()
    anchor = root if path.parent == root / _VARIANTS else None
    while path not in seen and path.is_relative_to(root) and path.is_file():
        seen.add(path)
        yield path
        base = _load(path).get("extends")
        if not isinstance(base, str):
            return
        path = Path(os.path.normpath((anchor or path.parent) / base))
        anchor = None


def _children(directory: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if not directory.is_dir():
        return []
    return [
        path
        for path in sorted(directory.iterdir())
        if path.suffix in suffixes and not path.name.startswith(".") and path.is_file()
    ]


def _listed(root: Path) -> set[str] | None:
    """The apps ``profile.yml`` lists, itself or through a base; ``None`` if a base is not here."""
    names: set[str] = set()
    base = None
    for path in _with_bases(root / _PROFILE, root):
        document = _load(path)
        apps, base = document.get("apps"), document.get("extends")
        names.update(map(str, apps) if isinstance(apps, dict) else ())
    preset = isinstance(base, str) and base.replace("_", "-") in _PRESETS
    return names if base is None or preset else None


def _load(path: Path) -> dict[str, Any]:
    """The document of *path*; of a file that is not valid YAML, only what it extends."""
    text = _text(path)
    try:
        document = yaml.safe_load(text) if text is not None else None
    except _UNREADABLE:
        named = _EXTENDS.search(text or "")
        return {"extends": named.group(2).strip()} if named else {}
    return document if isinstance(document, dict) else {}


def _text(path: Path) -> str | None:
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
