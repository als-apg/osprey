"""Which builds have a Bluesky plan lane that the build refuses.

The build has to know the machine a plan lane runs plans on. It refuses four shapes:

* no target: the lane's address comes from the host, or its worker runs outside the
  deployment, and ``services.bluesky.target`` does not say which machine that is;
* no address: a Channel Access lane with no simulator, no stand-in and no address
  from the host;
* two addresses: a host address passed to a lane the build addresses itself;
* a wrong target: ``services.<lane>.target`` names another machine than the build
  wires the lane to.

The builds of a repository are ``profile.yml`` alone and ``profile.yml`` with each
``profiles/*.yml`` laid over it, each over the ``extends`` base the two state
together. A build with a file that cannot be read is left out. Login files state
none of this and are not read.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_LIVE, _VA, _STANDIN = "live", "va", "standin"
_TARGETS = (_LIVE, _VA, _STANDIN)
#: The service key of the one lane, and of each lane a pair adds to it.
_LANE = "bluesky"
_LANES = (_LANE, "bluesky_va", "bluesky_live", "bluesky_standin")

_SIMULATOR = "virtual_accelerator"
_IN_PROCESS = "in_process"
#: The machine behind each control system that speaks Channel Access.
_CHANNEL_ACCESS = {"epics": _LIVE, _SIMULATOR: _VA, "standin": _STANDIN}
_TYPE = "control_system.type"
#: The top-level key that is short for :data:`_TYPE`.
_TYPE_SHORT = "connector"

#: The host variables that hold a Channel Access address.
_ADDRESSES = ("EPICS_CA_NAME_SERVERS", "EPICS_CA_ADDR_LIST")

#: What each preset says of the lane to a profile that extends it.
_DEMO: dict[str, Any] = {
    _LANE: {},
    _SIMULATOR: {"standin": True},
    "config": {_TYPE: _SIMULATOR},
}
_PRESETS: dict[str, dict[str, Any]] = {
    "hello-world": {
        "config": {
            _TYPE: _SIMULATOR,
            f"control_system.connector.{_SIMULATOR}.serving": _IN_PROCESS,
        }
    },
    "demo": _DEMO,
    "control-assistant": _DEMO,
}


#: What says that a build may run a plan lane: its keys, or a base that may state one.
_RUNS_PLANS = re.compile(
    rf"""\b{_LANE}|(?<![\w./-])extends(?![\w./-])(?!["']?\s*:\s*["']?hello[-_]world\b)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")


class _Text(str):
    """A text of a YAML file, with the place it is written at."""

    file: str
    line: int


class _Loader(yaml.SafeLoader):
    """Loads what the build loads; each text keeps its place."""

    file = ""


def _placed(loader: _Loader, node: yaml.ScalarNode) -> _Text:
    text = _Text(loader.construct_scalar(node))
    text.file, text.line = loader.file, node.start_mark.line + 1
    return text


_Loader.add_constructor("tag:yaml.org,2002:str", _placed)

#: The text a sentence points at, and what it says of it.
_Finding = tuple[_Text, str]


def remaining(root: Path) -> list[str]:
    root = Path(os.path.realpath(root))
    builds = _builds(root)
    unread: dict[str, list[str]] = {}
    readers: dict[tuple[str, int, str], list[str]] = {}
    for name, document in builds.items():
        if isinstance(document, _Unread):
            if document.matters:
                unread.setdefault(f"{document}", []).append(name)
            continue
        for place, says in dict.fromkeys(_refused(document)):
            readers.setdefault((place.file, place.line, says), []).append(name)
    waiting = [
        f"{fault}, and what the build of {_and(found)} makes of the plan lane depends on it: "
        "repair it first."
        for fault, found in sorted(unread.items())
    ]
    refused = [
        f"`{file}` line {line} {says}{_in_builds(file, found, len(builds))}"
        for (file, line, says), found in sorted(readers.items())
    ]
    return [*waiting, *refused]


def _in_builds(file: str, found: list[str], builds: int) -> str:
    """Which builds a sentence holds for; empty when it is all, or only the file's own."""
    if len(found) == builds or found == [f"`{file}`"]:
        return ""
    return f" This is so in the build of {_and(found)}."


def _and(parts: list[str]) -> str:
    return " and ".join([*([", ".join(parts[:-1])] if parts[:-1] else []), parts[-1]])


# --- the lane ----------------------------------------------------------------


def _refused(document: dict[str, Any]) -> Iterator[_Finding]:
    """What the build refuses in the plan lanes of *document*."""
    lane = document.get(_LANE)
    if not isinstance(lane, dict) or not document.get("deploy_services", True):
        return
    config = _folded(_config(document))
    blocks = {name: _mapping(_mapping(config.get("services")).get(name)) for name in _LANES}
    targets = {name: block.get("target") for name, block in blocks.items()}
    if any(target is not None and target not in _TARGETS for target in targets.values()):
        return  # no release built it
    control = _mapping(config.get("control_system"))
    kind = str(control.get("type") or _SIMULATOR)
    machine = _CHANNEL_ACCESS.get(kind) if _dials(control, kind) else None
    simulator = document.get(_SIMULATOR)
    simulated = simulator is not None

    wired: dict[str, str] = {}
    if lane.get("second_lane"):
        second = _LIVE if machine == _VA else _VA
        if machine is None or (second == _VA and not simulated) or _no_standin(machine, simulator):
            return  # no release built it
        wired = {_LANE: machine, f"{_LANE}_{second}": second}
    elif lane.get("external") is not None:
        if targets[_LANE] is None:
            yield (
                _key(lane, "external"),
                "runs the plans on a worker outside this deployment, and no "
                "`services.bluesky.target` says which machine that worker drives.",
            )
    elif kind == "standin":
        if _no_standin(_STANDIN, simulator):
            return  # no release built it
        wired = {_LANE: _STANDIN}
    elif machine is None:
        wired = {_LANE: _VA if kind == _SIMULATOR else _LIVE}
    elif simulated:
        wired = {_LANE: _VA}
    else:
        passed = _host_addresses(blocks[_LANE])
        if not passed:
            stated = _key(document, _LANE)
            yield (
                stated if isinstance(stated, _Text) else _key(document, _SIMULATOR),
                "leaves the plan lane without a Channel Access address: there is no simulator "
                "to reach, and `services.bluesky.env` passes no address from the host.",
            )
        elif targets[_LANE] is None:
            yield (
                passed[0],
                f"passes `{passed[0]}` from the host to the plan lane, and no "
                "`services.bluesky.target` says which machine that address reaches.",
            )
        return

    for name in wired or (_LANE,):
        if simulated or wired.get(name) == _STANDIN or (len(wired) > 1 and wired[name] == _LIVE):
            for passed_on in _host_addresses(blocks[name]):
                yield (
                    passed_on,
                    f"passes `{passed_on}` from the host under `services.{name}.env`, and the "
                    "build gives that lane an address of its own.",
                )
    for name, reaches in wired.items():
        target = targets[name]
        if target is not None and target != reaches:
            yield (
                target,
                f"names `{target}` under `services.{name}.target`, and the build wires that "
                f"lane to `{reaches}`.",
            )


def _dials(control: dict[str, Any], kind: str) -> bool:
    """Whether the control system is reached over a network. The simulator is when a type is
    stated and its ``serving`` is unset or ``container``.
    """
    if kind != _SIMULATOR:
        return True
    serving = _mapping(_mapping(control.get("connector")).get(_SIMULATOR)).get("serving")
    return bool(control.get("type")) and serving in (None, "container")


def _no_standin(machine: str, simulator: Any) -> bool:
    return machine == _STANDIN and _mapping(simulator).get("standin") is None


def _host_addresses(block: dict[str, Any]) -> list[Any]:
    """The host addresses the ``env`` list of a lane's *block* passes on."""
    names = block.get("env")
    return [name for name in names if name in _ADDRESSES] if isinstance(names, list) else []


def _key(block: dict[str, Any], name: str) -> Any:
    """The key *name* as *block* holds it, with its place."""
    return next(key for key in block if key == name)


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _config(document: dict[str, Any]) -> dict[str, Any]:
    """The ``config:`` of *document*, with the short key for the type written into it."""
    config = _mapping(document.get("config"))
    short = document.get(_TYPE_SHORT)
    return {**config, _TYPE: short.strip()} if isinstance(short, str) else config


def _folded(config: dict[str, Any]) -> dict[str, Any]:
    """*config* with its dotted keys folded in, as the build writes them: in order, each
    in the place of what stood there.
    """
    tree: dict[str, Any] = {}
    for key, value in config.items():
        *above, leaf = str(key).split(".")
        node = tree
        for part in above:
            held = node.get(part)
            node[part] = dict(held) if isinstance(held, dict) else {}
            node = node[part]
        node[leaf] = value
    return tree


# --- the builds --------------------------------------------------------------


class _Unread(ValueError):
    """Why a file of a build cannot be read, and whether the build may run a plan lane."""

    matters = True


def _builds(root: Path) -> dict[str, dict[str, Any] | _Unread]:
    """Each build by the name a sentence gives it, and the document it resolves to."""
    profile, folder = root / "profile.yml", root / "profiles"
    if not profile.is_file():
        return {}
    builds = {"`profile.yml` alone": _build(root, [profile])}
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if path.suffix == ".yml" and not path.name.startswith(".") and path.is_file():
            builds[f"`profiles/{path.name}`"] = _build(root, [profile, path])
    return builds


def _build(root: Path, named: list[Path]) -> dict[str, Any] | _Unread:
    read: list[Path] = []
    try:
        top: dict[str, Any] = {}
        for path in named:
            top = _union(top, _load(root, path, read))
        return _over_its_base(root, named[0], top, [], read)
    except _Unread as unread:
        fault = unread
    except RecursionError:  # a block that holds itself is laid over another, which has no end
        fault = _Unread(f"`{_name(root, read[-1])}` holds a YAML block that holds itself")
    fault.matters = any(
        _RUNS_PLANS.search(_COMMENT.sub(r"\1", _text(path))) for path in {*named, *read}
    )
    return fault


def _name(root: Path, path: Path) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def _text(path: Path) -> str:
    return path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore") if path.is_file() else ""


def _load(root: Path, path: Path, read: list[Path]) -> dict[str, Any]:
    """The profile document at *path*; raises when the build could not read it."""
    read.append(path)
    name = _name(root, path)
    try:
        loader = _Loader(path.read_bytes().decode("utf-8"))
        loader.file = name
        try:
            document = loader.get_single_data()
        finally:
            loader.dispose()
    except OSError:
        raise _Unread(f"`{name}` is not here") from None
    except _UNREADABLE:
        raise _Unread(f"`{name}` cannot be read") from None
    if not isinstance(document, dict | None):
        raise _Unread(f"`{name}` holds no profile")
    key = _misstated(document or {})
    if key is not None:
        raise _Unread(f"`{name}` states `{key}` in a form no build reads")
    return document or {}


def _misstated(document: dict[str, Any]) -> str | None:
    """The first key a plan lane is judged by whose value has the wrong form."""
    for key in (_LANE, _SIMULATOR):
        if isinstance(document.get(key), list):
            return key
    if isinstance(document.get(_TYPE_SHORT), dict | list):
        return _TYPE_SHORT
    if not isinstance(document.get("config"), dict | None):
        return "config"
    config = _folded(document.get("config") or {})
    blocks = [("services",), *(("services", name) for name in _LANES), ("control_system",)]
    blocks += [("control_system", "connector"), ("control_system", "connector", _SIMULATOR)]
    for block in blocks:
        if not isinstance(_at(config, block), dict | None):
            return ".".join(block)
    words = [*(("services", name, "target") for name in _LANES), ("control_system", "type")]
    words.append(("control_system", "connector", _SIMULATOR, "serving"))
    for word in words:
        if isinstance(_at(config, word), dict | list):
            return ".".join(word)
    for name in _LANES:
        names = _at(config, ("services", name, "env"))
        if not isinstance(names, list | None) or any(
            isinstance(passed, dict | list) for passed in names or ()
        ):
            return f"services.{name}.env"
    return None


def _at(node: Any, path: tuple[str, ...]) -> Any:
    """What *node* holds at *path*, ``None`` when it holds nothing there."""
    for key in path:
        node = node.get(key) if isinstance(node, dict) else None
    return node


def _over_its_base(
    root: Path, path: Path, document: dict[str, Any], above: list[Path], read: list[Path]
) -> dict[str, Any]:
    """*document*, read at *path*, laid over the bases it extends, less what it excludes.

    Raises when a base cannot be read, or is one of those *above* it.
    """
    above = [*above, Path(os.path.realpath(path))]
    base = document.get("extends")
    if base is None:
        return _excluded(document)
    if not isinstance(base, str):
        raise _Unread(f"`{_name(root, path)}` states `extends` in a form no build reads")
    below = _PRESETS.get(base.replace("_", "-"))
    if below is None:
        try:
            named = Path(os.path.realpath(path.parent / base))
        except ValueError:  # a name no path can hold
            raise _Unread(f"`{_name(root, path)}` extends a file that is not here") from None
        if named in above:
            raise _Unread(f"`{_name(root, path)}` extends a file that leads back to itself")
        below = _over_its_base(root, named, _load(root, named, read), above, read)
    return _excluded(_union(below, document))


def _union(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """The build's merge: mappings join, lists of texts unite, other lists add up, else
    the child wins. A key both state keeps its position in *base* and its place in *child*.
    """
    stated = {key: key for key in child}
    merged = {stated.get(key, key): value for key, value in base.items()}
    for key, value in child.items():
        below = merged.get(key)
        if isinstance(below, dict) and isinstance(value, dict):
            value = _union(below, value)
        elif isinstance(below, list) and isinstance(value, list):
            value = [*below, *value]
            if all(isinstance(item, str) for item in value):
                value = [*dict.fromkeys(value)]
        merged[key] = value
    return merged


def _excluded(document: dict[str, Any]) -> dict[str, Any]:
    """*document* without the ``config:`` list items its own ``exclude`` takes out, and
    without its merge keys. Nothing else ``exclude`` can name concerns a lane.
    """
    held = {key: value for key, value in document.items() if key not in ("exclude", "extends")}
    names = _mapping(_mapping(document.get("exclude")).get("config"))
    if isinstance(held.get("config"), dict):
        held["config"] = {
            key: [item for item in value if item not in names[key]]
            if isinstance(value, list) and isinstance(names.get(key), list)
            else value
            for key, value in held["config"].items()
        }
    return held
