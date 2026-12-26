"""The retired answers about apps the automatic step left, one sentence for each.

Read are ``profile.yml``, the variant overlays in ``profiles/``, every
``extends:`` base of them inside the deployment, and the login files in
``tiers/``. In the first three a ``shown``, ``panel_hidden`` or ``access`` that
gives one answer for every render counts; in a login file its whole ``apps:``.

While an app is left, so is every file that could not be read, and every base
that is not here, because either may say who sees it. So is an ``exclude:`` that
keeps a line from being written: one a build refuses, and one that makes a login
shared in one build and a person's in another.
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


#: A line of a file that cannot be read as YAML and holds an ``apps:`` key, its comment cut.
_APPS_KEY = re.compile(r"""(?<![\w./-])apps(?=["']?\s*(?::|$))""")
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")

#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    roots = _root_files(root)
    tiers = _children(root / _TIERS, _TIER_SUFFIXES)
    listed = _listed(root)
    left: list[str] = []
    silent: list[str] = []
    unsaid: list[str] = []
    for path in [*roots, *tiers]:
        name = path.relative_to(root).as_posix()
        text = _text(path)
        try:
            document = yaml.safe_load(text) if text is not None else None
            tree = yaml.compose(text or "", Loader=yaml.SafeLoader)
        except _UNREADABLE:
            document = tree = None
            unread = True
        else:
            unread = text is None or not isinstance(document, (dict, type(None)))
        if unread:
            named = _unread(_raw(path), name, "UTF-8 text" if text is None else "valid YAML")
            left.extend(named)
            silent.extend([] if named else [name])
            continue
        key = _misstated(document or {}, path in tiers)
        if key is not None and key.startswith("apps"):
            line = _line(tree, *key.split("."))
            left.append(
                f"`{name}` line {line} states `{key}` in a form no build reads; correct it, then "
                f"write the app's line in `{_PROFILE}` by member"
            )
        elif key is not None:
            unsaid.append(f"`{name}` states `{key}` in a form no build reads")
        if not isinstance(document, dict) or "apps" not in document or key == "apps":
            continue
        if path in roots:
            left.extend(_left_in_root(document["apps"], tree, name))
        else:
            left.extend(_left_in_tier(document["apps"], tree, name, listed))
    if not left:
        return []
    left.extend(
        f"`{name}` cannot be read, so what it says of these apps is not known; repair it first"
        for name in silent
    )
    left.extend(f"{said}, so who sees these apps is not known; correct it first" for said in unsaid)
    return [*left, *_bases_not_read(roots, root), *_exclusions(root)]


def _unread(text: str, name: str, wanted: str) -> list[str]:
    return [
        f"`{name}` is not {wanted} and has `apps:` on line {number}; fix the file, then write "
        f"each app's line in `{_PROFILE}` by member"
        for number, line in enumerate(text.split("\n"), start=1)
        if _APPS_KEY.search(_COMMENT.sub(r"\1", line))
    ]


def _misstated(document: dict[str, Any], tier: bool) -> str | None:
    """The first key that says who sees an app, or lists the apps, and has the wrong form."""
    apps = document.get("apps")
    if not isinstance(apps, dict | None):
        return "apps"
    for name, entry in (apps or {}).items():
        if not isinstance(entry, dict | None):
            return f"apps.{name}"
        shown, hidden, access = ((entry or {}).get(key) for key in _LINE_KEYS)
        if not isinstance(shown, bool | None) and not _are_words(shown):
            return f"apps.{name}.shown"
        if isinstance(hidden, list):
            return f"apps.{name}.panel_hidden"
        if isinstance(access, list) and not _are_words(access):
            return f"apps.{name}.access"
    if tier and document.get("lists") not in (None, "add", "own"):
        return "lists"
    config = document.get("config")
    block = _no_block(config, _WEB_TERMINALS)
    if block is not None:
        return ".".join(("config", *block))
    if isinstance(_setting(config, (*_WEB_TERMINALS, "enabled")), dict | list):
        return ".".join((*_WEB_TERMINALS, "enabled"))
    exclude = document.get("exclude")
    removals = exclude.get("config") if isinstance(exclude, dict) else None
    shared = ".".join((*_WEB_TERMINALS, "shared"))
    removed = removals.get(shared) if isinstance(removals, dict) else None
    if not _names_logins(_setting(config, (*_WEB_TERMINALS, "shared"))):
        return shared
    return None if _names_logins(removed) else f"exclude.config.{shared}"


def _are_words(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _no_block(
    node: Any, target: tuple[str, ...], path: tuple[str, ...] = ()
) -> tuple[str, ...] | None:
    """The path of the first value on the way to *target*, or at it, that is no mapping."""
    if not isinstance(node, dict):
        return None if node is None else path
    for key, value in node.items():
        full = (*path, *key.split(".")) if isinstance(key, str) else ()
        if full and target[: len(full)] == full:
            found = _no_block(value, target, full)
            if found is not None:
                return found
    return None


def _names_logins(shared: Any) -> bool:
    """Whether *shared* is a list of logins, each a name or a mapping with one."""
    return shared is None or (
        isinstance(shared, list)
        and all(
            isinstance(item.get("name") if isinstance(item, dict) else item, str)
            for item in shared
        )
    )


def _bases_not_read(roots: list[Path], root: Path) -> list[str]:
    """One sentence for each ``extends:`` of *roots* that names no file read here."""
    found = []
    for path in roots:
        base, name = _load(path).get("extends"), path.relative_to(root).as_posix()
        if base is None:
            continue
        if not isinstance(base, str):
            found.append(f"`{name}` has an `extends:` that names no file; correct it first")
            continue
        named_from = [path.parent, root] if path.parent == root / _VARIANTS else [path.parent]
        read = any(Path(os.path.normpath(at / base)) in roots for at in named_from)
        if not read and base.replace("_", "-") not in _PRESETS:
            found.append(
                f"`{name}` extends `{base}`, which is not read here; look there for what it says "
                "of these apps"
            )
    return found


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
    except (yaml.YAMLError, ValueError, OverflowError):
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
        # A link that leads nowhere is a file that cannot be read.
        if path.suffix in suffixes
        and not path.name.startswith(".")
        and (path.is_file() or path.is_symlink())
    ]


def _listed(root: Path) -> set[str] | None:
    """The apps ``profile.yml`` lists, itself or through a base.

    ``None`` if a base is not here, or if one of these files cannot be read.
    """
    names: set[str] = set()
    base = None
    for path in _with_bases(root / _PROFILE, root):
        try:
            document = _read(path)
        except _Unread:
            return None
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
        text = document = None
    if text is None:
        named = [base.strip() for base in _EXTENDS.findall(_raw(path)) if base]
        # A server states an `extends` too, which names no file.
        base = max(named, key=lambda base: base.endswith((".yml", ".yaml")), default=None)
        return {} if base is None else {"extends": base}
    return document if isinstance(document, dict) else {}


def _raw(path: Path) -> str:
    """What *path* holds, a byte no UTF-8 text has replaced; ``""`` when it is not there."""
    try:
        return path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    except OSError:
        return ""


def _text(path: Path) -> str | None:
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
