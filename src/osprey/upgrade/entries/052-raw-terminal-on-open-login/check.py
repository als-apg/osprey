"""Each place that turns the raw terminal on for a login the build now refuses it on.

``web.terminal`` is off unless a file turns it on. It is refused on a login whose card
others than its own user may open while people sign in, on ``default_tier`` when the
profile leaves the terminal off, and on the login ``dispatch.tier`` names. A login the
deployment's ``shared:`` names never has it, whatever its file states.

The builds of a repository are ``profile.yml`` alone and ``profile.yml`` with each
``profiles/*.yml`` laid over it, each over the ``extends`` base the two state together;
``tiers/<login>.yml`` is laid over that. The place is the file whose value the login
gets, or the one that extends the preset it comes from. A file that cannot be read, or
that states one of these keys in the wrong shape, is named where the answer depends on
it, and so is a base that is not here.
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

_KEY = "web.terminal"
#: The words the server reads as off; anything else that is stated counts as on.
_OFF = ("false", "no", "off", "0")

#: What each preset states of these keys to a profile that extends it.
_DEMO: dict[str, Any] = {
    "config": {
        _KEY: False,
        "modules.web_terminals": {
            "enabled": True,
            "default_tier": "readonly",
            "auth": {"method": "password"},
            "shared": ["logbook", "knowledge", "channel-finder"],
        },
    },
    "dispatch": {"tier": "readonly"},
}
_PRESETS: dict[str, dict[str, Any]] = {
    "hello-world": {"config": {_KEY: True}},
    "demo": _DEMO,
    "control-assistant": _DEMO,
}

#: The shape of what the answer is read from: a block with its keys, a list with its
#: items, or one word. ``*`` is every key.
_WORD = "word"
_SHAPE: dict[str, Any] = {
    "config": {
        "web": {"terminal": _WORD},
        "modules": {
            "web_terminals": {
                "enabled": _WORD,
                "default_tier": _WORD,
                "auth": {"method": _WORD},
                "authorization": {"roles": {"*": {"tier": _WORD}}},
                "users": [{"name": _WORD, "tier": _WORD, "role": _WORD, "access": [_WORD]}],
                "shared": [{"name": _WORD}],
            }
        },
    },
    "dispatch": {"tier": _WORD},
}

#: The base a file names, read from one that does not load.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
#: A key the answer depends on, in the text of a file that does not load.
_HOLDS = re.compile(r"(?<![\w/-])(terminal|web_terminals|dispatch)(?=[\"']?\s*(?:[:.]|$))")


class _Text(str):
    """A text of a YAML file, with the line it is written on."""

    line = 1

    @classmethod
    def at(cls, text: str, line: int) -> _Text:
        placed = cls(text)
        placed.line = line
        return placed


class _Loader(yaml.SafeLoader):
    """Loads what the build loads, less a block that holds itself; each text keeps its line."""

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self.deep_construct = True


def _placed(loader: _Loader, node: yaml.ScalarNode) -> _Text:
    return _Text.at(loader.construct_scalar(node), node.start_mark.line + 1)


_Loader.add_constructor("tag:yaml.org,2002:str", _placed)


class _File(NamedTuple):
    """One document. ``faults`` says, by line, why it is not judged; ``may`` is whether one
    with a fault can turn the terminal on.
    """

    path: Path
    name: str
    content: dict[str, Any]
    faults: list[tuple[int, str]]
    may: bool


class _Build(NamedTuple):
    """One build: how a sentence names it, its files, lowest base first, how many of them
    are laid over each other before the base, the preset below them, and the file and line
    that name that preset, or a base that was not found.
    """

    name: str
    files: list[_File]
    own: int
    preset: str | None
    below: tuple[str, int] | None

    def document(self) -> dict[str, Any]:
        """What the build resolves to."""
        merged = _PRESETS[self.preset] if self.preset else {}
        contents = [file.content for file in self.files]
        top = contents[-self.own]
        for content in contents[len(contents) - self.own + 1 :]:
            top = _union(top, content)
        for content in [*contents[: -self.own], top]:
            merged = _less_excluded(_union(merged, content))
        return merged


def remaining(root: Path) -> list[str]:
    root = Path(os.path.realpath(root))
    builds, logins = _builds(root), _logins(root)
    found: dict[tuple[str, int, str, str], list[str]] = {}
    left: set[tuple[str, int, str]] = set()
    for build in builds:
        document = build.document()
        value, place = _of_profile(build, document)
        missing = build.below if build.preset is None else None
        if not (
            _is_on(value)
            or missing
            or any(file.may for file in build.files)
            or any(login.may or _states_on(login) for login in logins.values())
        ):
            continue
        faults = {(file.name, *fault) for file in build.files for fault in file.faults}
        left |= faults
        if faults:
            continue
        if missing:
            says = f"extends a base that is not here, and it may state `{_KEY}` or who opens a "
            left.add((*missing, says + "login: put the base in place first."))
        for name, why in _refused_on(document, _is_on(value)):
            login = logins.get(name)
            if login is None:
                continue
            if login.faults and login.may:
                left |= {(login.name, *fault) for fault in login.faults}
                continue
            runs = why == _DISPATCHED
            stated = _last_stated(login) if runs else _states(login)
            if stated is None:
                on, at = value is True if runs else _is_on(value), place
            else:
                on = stated[1] is True if runs else _states_on(login)
                at = (login.name, stated[0].line)
            if on:
                says, then = f"turns `{_KEY}` on for the login `{name}`, {why}", ""
                if at is None:
                    at = build.below or ("profile.yml", 1)
                    says = f"extends `{build.preset}`, and that preset now {says}"
                    then = f": state `{_KEY}: false` under `config:` in `profile.yml`"
                found.setdefault((*at, says, then), []).append(build.name)
    for (name, line, says, then), names in found.items():
        left.add((name, line, f"{says}{_in(names, builds)}{then}."))
    return [f"`{name}` line {line} {says}" for name, line, says in sorted(left)]


def _in(names: list[str], builds: list[_Build]) -> str:
    """The builds a sentence is about, unless it is about every one."""
    return "" if len(names) == len(builds) else f", in the build of {_and(names)}"


def _and(parts: list[str]) -> str:
    return " and ".join([*([", ".join(parts[:-1])] if parts[:-1] else []), parts[-1]])


# --- the logins the terminal is refused on -----------------------------------

_DISPATCHED = "which `dispatch.tier` names"


def _refused_on(document: dict[str, Any], profile_on: bool) -> Iterator[tuple[str, str]]:
    """Each login of *document* that may not have the terminal, and why."""
    web = _web_terminals(document)
    sealed = {_name_of(item) for item in _list(web, "shared")}
    default, dispatch = _word(web, "default_tier"), _word(_block(document, "dispatch"), "tier")
    if web.get("enabled"):
        if default not in sealed and not profile_on:
            yield default, "which is the `default_tier`"
        opened: dict[str, list[str]] = {}
        for user in _list(web, "users") if _signs_in(web) else ():
            if isinstance(user, dict) and _others_open(user):
                opened.setdefault(_login_of(user, web), []).append(f"`{_name_of(user)}`")
        for login, cards in opened.items():
            if login not in sealed:
                some = f"card{'s' if len(cards) > 1 else ''} {_and(cards)}"
                yield login, f"which others may open through the {some}"
    if dispatch not in sealed:
        yield dispatch, _DISPATCHED


def _web_terminals(document: dict[str, Any]) -> dict[str, Any]:
    """The ``modules.web_terminals`` block of *document*, a deeper dotted key winning."""
    modules = _nested(_block(document, "config")).get("modules")
    return _block(modules if isinstance(modules, dict) else {}, "web_terminals")


def _signs_in(web: dict[str, Any]) -> bool:
    return _block(web, "auth").get("method") not in (None, "", "token", "none")


def _others_open(user: dict[str, Any]) -> bool:
    access = user.get("access")
    if isinstance(access, list):
        return any(member not in ("self", user.get("name")) for member in access)
    return access == "any"


def _login_of(user: dict[str, Any], web: dict[str, Any]) -> str:
    """The login the card of *user* runs: its own, its role's, or the default."""
    roles = _block(_block(web, "authorization"), "roles")
    bound = _word(_block(roles, _word(user, "role")), "tier")
    return _word(user, "tier") or bound or _word(web, "default_tier")


def _name_of(item: Any) -> str:
    return _word(item if isinstance(item, dict) else {"name": item}, "name")


def _block(document: dict[str, Any], name: str) -> dict[str, Any]:
    value = document.get(name)
    return value if isinstance(value, dict) else {}


def _word(document: dict[str, Any], name: str) -> str:
    value = document.get(name)
    return value if isinstance(value, str) else ""


def _list(document: dict[str, Any], name: str) -> list[Any]:
    value = document.get(name)
    return value if isinstance(value, list) else []


# --- who states the key ------------------------------------------------------


def _is_on(value: Any) -> bool:
    """Whether the build counts *value* as on, which it does unless it says off."""
    if isinstance(value, str):
        return value.strip().lower() not in _OFF
    return value is not False


def _of_profile(build: _Build, document: dict[str, Any]) -> tuple[Any, tuple[str, int] | None]:
    """The value the profile gives every login, ``False`` for none, and its place when a
    file states it. Of two spellings the dotted one wins, whichever file it is in.
    """
    stated = _spellings(document)
    if not stated:
        return False, None
    key, value = stated[-1]
    for file in reversed(build.files):
        for spelled, _ in _spellings(file.content):
            if spelled == key:
                return value, (file.name, spelled.line)
    return value, None


def _states(login: _File) -> tuple[Any, Any] | None:
    """The key and value *login* turns the terminal on with, or off when none does."""
    stated = _spellings(login.content)
    on = [spelled for spelled in stated if _is_on(spelled[1])]
    return next(iter(on or stated), None)


def _states_on(login: _File) -> bool:
    stated = _states(login)
    return stated is not None and _is_on(stated[1])


def _last_stated(login: _File) -> tuple[Any, Any] | None:
    """The key and value of *login* that is written last, which the dispatch workers get."""
    return max(_spellings(login.content), key=lambda spelled: spelled[0].line, default=None)


def _spellings(document: dict[str, Any]) -> list[tuple[Any, Any]]:
    """The key and value of each way *document* spells ``web.terminal``, nested, then dotted."""
    config = _block(document, "config")
    blocks = ((_block(config, "web"), "terminal"), (config, _KEY))
    return [(key, block[key]) for block, name in blocks for key in block if key == name]


# --- the files ---------------------------------------------------------------


def _logins(root: Path) -> dict[str, _File]:
    return {path.stem: _load(root, path) for path in _files_in(root / "tiers")}


def _files_in(folder: Path) -> list[Path]:
    return [
        path
        for path in (sorted(folder.iterdir()) if folder.is_dir() else [])
        if path.suffix == ".yml" and not path.name.startswith(".") and path.is_file()
    ]


def _builds(root: Path) -> list[_Build]:
    """The build of ``profile.yml`` alone, and one with each variant over it."""
    profile = root / "profile.yml"
    if not profile.is_file():
        return []
    return [
        _build(root, "`profile.yml` alone", [profile]),
        *(
            _build(root, f"`profiles/{path.name}`", [profile, path])
            for path in _files_in(root / "profiles")
        ),
    ]


def _build(root: Path, name: str, named: list[Path]) -> _Build:
    """The build of the files *named*, each laid over the one before, and all over their base."""
    files = [_load(root, path) for path in named]
    by = next((file for file in reversed(files) if "extends" in file.content), files[0])
    seen, folder, base = [files[0].path], root, by.content.get("extends")
    while base is not None:
        place = (by.name, next(getattr(key, "line", 1) for key in by.content if key == "extends"))
        preset = base.replace("_", "-") if isinstance(base, str) else ""
        if preset in _PRESETS:
            return _Build(name, files, len(named), preset, place)
        below = _base(root, folder, base)
        if below is None or below.path in seen:
            return _Build(name, files, len(named), None, place)
        files.insert(0, below)
        seen.append(below.path)
        by, folder, base = below, below.path.parent, below.content.get("extends")
    return _Build(name, files, len(named), None, None)


def _base(root: Path, folder: Path, base: Any) -> _File | None:
    """The file *base* names from *folder*, ``None`` when none is there."""
    try:
        path = folder / base
        return _load(root, path) if path.is_file() else None
    except (TypeError, ValueError):  # no name, or one no path can hold
        return None


def _load(root: Path, named: Path) -> _File:
    """What the document at *named* states, with nothing but its base where it cannot be read."""
    path, name = Path(os.path.realpath(named)), Path(os.path.relpath(named, root)).as_posix()
    data = path.read_bytes()
    text = data.replace(b"\0", b"").decode("utf-8", errors="ignore")
    lines = [_HOLDS.search(line) for line in _COMMENT.sub(r"\1", text).split("\n")]
    held = [(number, key.group(1)) for number, key in enumerate(lines, start=1) if key]
    may = any(key == "terminal" for _, key in held)
    try:
        content = yaml.load(data.decode("utf-8"), Loader=_Loader)
        if isinstance(content, dict | None):
            content = content or {}
            stated = content.get("config")
            whole = {**content, "config": _nested(stated) if isinstance(stated, dict) else stated}
            faults = [*_faults(whole, _SHAPE, (), 1)]
            if isinstance(stated, list):
                del content["config"]
            return _File(path, name, content, faults, bool(faults) and may)
    except _UNREADABLE:
        pass
    bases = [found for found in _EXTENDS.finditer(text) if found.group(1)]
    # A server states an `extends` too, which names no file.
    found = max(bases, key=lambda at: at.group(1).strip().endswith((".yml", ".yaml")), default=None)
    base = found.group(1).strip() if found else ""
    line = text.count("\n", 0, found.start()) + 1 if found else 1
    content = {} if base in ("", "~", "null") else {_Text.at("extends", line): base}
    says = "names `{}`, and the file cannot be read: repair the file first."
    return _File(path, name, content, [(n, says.format(key)) for n, key in held[:1]], may)


def _faults(node: Any, shape: Any, path: tuple[str, ...], line: int) -> Iterator[tuple[int, str]]:
    """The line and the fault of each block or list that stands where *shape* wants another."""
    if isinstance(node, dict) and isinstance(shape, dict):
        for key, value in node.items():
            if (inner := shape.get(key, shape.get("*"))) is not None:
                yield from _faults(value, inner, (*path, str(key)), getattr(key, "line", line))
    elif isinstance(node, list) and isinstance(shape, list):
        for item in node:
            if isinstance(item, dict | list):
                yield from _faults(item, shape[0], path, line)
    elif isinstance(node, dict | list) and node:
        says = f"states `{'.'.join(path[path[0] == 'config' and len(path) > 1 :])}` in a form that "
        yield line, says + "cannot be read: repair the file first."


# --- the build's merge -------------------------------------------------------


def _nested(config: dict[str, Any]) -> dict[str, Any]:
    """*config* with its dotted keys taken apart, a deeper one laid over the others."""
    tree: dict[str, Any] = {}
    for key in sorted((key for key in config if isinstance(key, str)), key=lambda k: k.count(".")):
        value = config[key]
        for part in reversed(key.split(".")):
            value = {_Text.at(part, getattr(key, "line", 1)): value}
        tree = _union(tree, value, add=False)
    return tree


def _union(base: dict[str, Any], child: dict[str, Any], *, add: bool = True) -> dict[str, Any]:
    """The build's merge: blocks join, lists *add* up, else the child wins."""
    merged = dict(base)
    for key, value in child.items():
        below = merged.get(key)
        if isinstance(below, dict) and isinstance(value, dict):
            value = _union(below, value, add=add)
        elif add and isinstance(below, list) and isinstance(value, list):
            value = [*below, *value]
        merged[key] = value
    return merged


def _less_excluded(document: dict[str, Any]) -> dict[str, Any]:
    """*document* less the items its ``exclude`` takes out of a list of ``config``."""
    config = dict(_block(document, "config"))
    for key, items in _block(_block(document, "exclude"), "config").items():
        if isinstance(config.get(key), list) and isinstance(items, list):
            config[key] = [item for item in config[key] if item not in items]
    kept = {key: value for key, value in document.items() if key != "exclude"}
    return {**kept, "config": config} if config else kept
