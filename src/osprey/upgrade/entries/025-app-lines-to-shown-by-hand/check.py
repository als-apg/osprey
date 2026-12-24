"""The retired answers about apps the automatic step left, one sentence for each.

Read are ``profile.yml``, the variant overlays in ``profiles/``, every
``extends:`` base of them inside the deployment, and the login files in
``tiers/``. In the first three a ``shown``, ``panel_hidden`` or ``access`` that
gives one answer for every render counts; in a login file its whole ``apps:``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

_PROFILE = "profile.yml"
_VARIANTS = "profiles"
_TIERS = "tiers"
_TIER_SUFFIXES = (".yml", ".yaml")
_LINE_KEYS = ("shown", "panel_hidden", "access")

#: The presets a profile may extend. A preset passes on no ``apps:``.
_PRESETS = ("hello-world", "demo", "control-assistant")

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
        except yaml.YAMLError:
            left.extend(_unread(text, name, "valid YAML"))
            continue
        if not isinstance(document, dict) or "apps" not in document:
            continue
        if path in roots:
            left.extend(_left_in_root(document["apps"], tree, name))
        else:
            left.extend(_left_in_tier(document["apps"], tree, name, listed))
    return left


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
    except yaml.YAMLError:
        named = _EXTENDS.search(text or "")
        return {"extends": named.group(2).strip()} if named else {}
    return document if isinstance(document, dict) else {}


def _text(path: Path) -> str | None:
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
