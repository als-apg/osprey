"""What still names the provider ``amsc-i2``, or one of its models where ``amsc-mag`` answers.

Three kinds of place are named, each by file and line:

* a value ``amsc-i2``, under any key, in a profile document. Those are
  ``profile.yml``, every login in ``tiers/``, every variant in ``profiles/`` and
  every ``extends`` base they reach;
* the block of ``amsc-i2`` in ``providers.yml``;
* a value ``claude-haiku``, ``claude-sonnet`` or ``claude-opus`` that a build or a
  login over it asks ``amsc-i2`` or ``amsc-mag`` for. The provider is the one
  stated nearest above the value, else the deployment's. An agent file a build
  selects counts, and so does the block of ``amsc-mag`` in ``providers.yml``.

The builds of a repository are ``profile.yml`` alone and ``profile.yml`` with each
``profiles/*.yml`` laid over it, each over the ``extends`` base the two state
together. A file no reader can load is named where its text holds such a name.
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

_CATALOG = "providers.yml"
_OLD = "amsc-i2"
_NEW = "amsc-mag"
#: The three models ``amsc-i2`` served, each with the one to name for ``amsc-mag``.
_MODELS = {
    "claude-haiku": "claude-haiku-5-5",
    "claude-sonnet": "claude-sonnet-5-5",
    "claude-opus": "claude-opus-5-5",
}
#: The keys that say which provider the block around them calls.
_PROVIDER_KEYS = ("provider", "subagent_provider")

#: The block as 2026.11.0 and 2026.11.1 both wrote it.
_STOCK = {
    "api_key": "${AMSC_I2_API_KEY}",
    "base_url": "https://api.i2-core.american-science-cloud.org/v1",
    "default_model": "claude-sonnet",
    "models": ["claude-haiku", "claude-sonnet", "claude-opus"],
}

#: The bundled presets, by every name a profile may extend. None states a provider or
#: one of these models.
_PRESETS = frozenset({"hello-world", "demo", "control-assistant"})

#: How a build's ``agents:`` list names a file of the deployment, and where that file is.
_AGENT = "agents/"
_AGENT_FILES = "agent/agents"

#: One of the names in a file that does not load, outside a comment.
_NAMED = re.compile(
    rf"(?<![\w./-])({'|'.join(map(re.escape, (_OLD, *_MODELS)))})(?![\w./@-])"
)

_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")

_Path = tuple[str, ...]


class _Text(str):
    """A text of a YAML file, with the place it is written at."""

    file: str
    line: int


class _Loader(yaml.SafeLoader):
    """Loads what the build loads; each text keeps its place."""

    file = ""
    above = 0  # lines of the file before the document


def _placed(loader: _Loader, node: yaml.ScalarNode) -> _Text:
    text = _Text(loader.construct_scalar(node))
    text.file, text.line = loader.file, loader.above + node.start_mark.line + 1
    return text


_Loader.add_constructor("tag:yaml.org,2002:str", _placed)


class _File(NamedTuple):
    """One YAML file. ``fault`` says why it cannot be read; its ``content`` is then empty."""

    path: Path
    name: str
    text: str
    content: dict[str, Any]
    fault: str | None


class _Build(NamedTuple):
    """One build: how a sentence names it, and the document it resolves to."""

    name: str
    document: dict[str, Any]


#: A place that states an old model name: file, line, the keys above it, the name.
_Place = tuple[str, int, str, str]


def remaining(root: Path) -> list[str]:
    root = Path(os.path.realpath(root))
    files = _Files(root)
    logins, faults = _documents(files, root)
    builds = _builds(files, root)
    read = list(files.read.values())
    uses = [
        (text.file, text.line, f"names `{_OLD}` under `{keys}`, a provider that is gone.")
        for file in read
        for keys, _provider, text in _texts(file.content)
        if text == _OLD
    ]
    left = [*uses, *_catalog(root, [] if uses else faults)]
    left += [place for file in read for place in _names_in_text(file)]
    for (name, line, keys, model), readers in _asked(root, builds, logins).items():
        left.append((name, line, _old_model(keys, model) + readers))
    said = [f"`{name}` line {line} {says}" for name, line, says in sorted(set(left))]
    return [*said, *_undecided(read, {(name, line) for name, line, _says in left})]


def _undecided(read: list[_File], said: set[tuple[str, int]]) -> Iterator[str]:
    """Each file that cannot be read and may name the provider of an old model elsewhere."""
    waiting = {
        f"`{text.file}`": None
        for file in read
        for _keys, provider, text in _texts(file.content)
        if text in _MODELS and provider is None and (text.file, text.line) not in said
    }
    for file in read if waiting else ():
        fault = file.fault or _misstated(file)
        if fault is not None and not file.name.startswith("tiers/"):
            yield (
                f"`{file.name}` {fault}, and may name the provider of the old models in "
                f"{_and([*waiting])}: repair the file first."
            )


def _old_model(keys: str, model: str) -> str:
    return (
        f"names `{model}` under `{keys}`, a model `{_NEW}` does not serve: "
        f"name `{_MODELS[model]}` or another model of its list."
    )


def _and(parts: list[str]) -> str:
    return " and ".join([*([", ".join(parts[:-1])] if parts[:-1] else []), parts[-1]])


# --- the files ---------------------------------------------------------------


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
            self.read[path] = _load(path, Path(os.path.relpath(named, self.root)).as_posix())
        return self.read[path]

    def bases(self, by: str, base: Any, folder: Path) -> tuple[list[_File], str]:
        """The files below *base*, which *by* extends, nearest first.

        The second value says why the last one cannot be read, and is empty when
        all were.
        """
        found: list[_File] = []
        while base is not None:
            if not isinstance(base, str):
                return found, f"the `extends` of `{by}` is not one name"
            if base.replace("_", "-") in _PRESETS:
                break
            file = self.at(folder / base)
            if file is None:
                return found, f"`{by}` extends `{base}`, which is not here"
            if file.fault is not None:
                return found, f"`{file.name}` {file.fault}"
            if file in found:
                break
            found.append(file)
            by, base, folder = file.name, file.content.get("extends"), file.path.parent
        return found, ""


def _load(path: Path, name: str) -> _File:
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.replace(b"\0", b"").decode("utf-8", errors="ignore")
        return _File(path, name, text, {}, "is not UTF-8 text")
    try:
        content = _parsed(text, name)
    except _UNREADABLE:
        return _File(path, name, text.replace("\0", ""), {}, "is not valid YAML")
    if content is not None and not isinstance(content, dict):
        return _File(path, name, text, {}, "holds no mapping")
    return _File(path, name, text, content or {}, None)


def _parsed(text: str, name: str, above: int = 0) -> Any:
    loader = _Loader(text)
    loader.file, loader.above = name, above
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def _listed(files: _Files, folder: Path, suffixes: tuple[str, ...]) -> list[_File]:
    named = sorted(folder.iterdir()) if folder.is_dir() else []
    found = [
        files.at(path)
        for path in named
        if path.suffix in suffixes and not path.name.startswith(".")
    ]
    return [file for file in found if file is not None]


def _documents(files: _Files, root: Path) -> tuple[list[_File], list[str]]:
    """Read every profile document; the logins that load, and what cannot be read."""
    profile = files.at(root / "profile.yml")
    faults = [] if profile else ["`profile.yml` is not here"]
    logins = _listed(files, root / "tiers", (".yml", ".yaml"))
    holders = [*([profile] if profile else []), *_listed(files, root / "profiles", (".yml",))]
    for file in (*holders, *logins):
        if file.fault is not None:
            faults.append(f"`{file.name}` {file.fault}")
        base, folders = file.content.get("extends"), [root]
        # No build takes a login that states a base, so either folder may be the one it means.
        if file in logins and isinstance(base, str) and files.at(root / "tiers" / base):
            folders = [root / "tiers", *([root] if files.at(root / base) else [])]
        faults += [files.bases(file.name, base, folder)[1] for folder in folders]
    faults += [f"`{file.name}` {why}" for file in files.read.values() if (why := _misstated(file))]
    return [file for file in logins if file.fault is None], [*dict.fromkeys(filter(None, faults))]


def _misstated(file: _File) -> str | None:
    """Why *file*, which loads, may still name a provider no reader sees."""
    if not isinstance(file.content.get("config"), dict | None):
        return "states a `config` that is no block"
    pending: list[Any] = [file.content]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if not isinstance(value, dict | list) or id(value) in seen:
            continue
        seen.add(id(value))
        pending.extend(value.values() if isinstance(value, dict) else value)
        for key, named in value.items() if isinstance(value, dict) else ():
            if str(key).endswith("provider") and not isinstance(named, str | None):
                return f"states a `{key}` that is no name"
    return None


def _names_in_text(file: _File) -> Iterator[tuple[str, int, str]]:
    """The lines of a file that does not load that hold one of the names."""
    for number, line in enumerate(file.text.splitlines(), start=1) if file.fault else ():
        found = _NAMED.search(_COMMENT.sub(r"\1", line))
        if found:
            says = f"names `{found.group(1)}`, and the file {file.fault}: repair the file first."
            yield file.name, number, says


# --- the catalog -------------------------------------------------------------


def _catalog(root: Path, faults: list[str]) -> Iterator[tuple[str, int, str]]:
    """What ``providers.yml`` still holds. *faults* may be why a stock block was left."""
    path = root / _CATALOG
    if not path.is_file():
        return
    file = _load(path, _CATALOG)
    yield from _names_in_text(file)
    providers = file.content.get("providers")
    if isinstance(providers, list):
        listed = file._replace(fault="lists its providers instead of naming each")
        yield from _names_in_text(listed)
    for name, block in providers.items() if isinstance(providers, dict) else ():
        if name == _OLD:
            says = f"holds the block of `{_OLD}`, a provider that is gone."
            if faults and block == _STOCK:
                says += f" It was left because {_and(faults)}."
            yield _CATALOG, name.line, says
        elif name == _NEW:
            for keys, _provider, text in _texts({name: block}):
                if text in _MODELS:
                    yield text.file, text.line, _old_model(keys, text)


# --- the builds --------------------------------------------------------------


def _builds(files: _Files, root: Path) -> list[_Build]:
    """The build of ``profile.yml`` alone, and one with each variant over it."""
    profile = files.at(root / "profile.yml")
    if profile is None:
        return []
    tops = [("`profile.yml` alone", [profile])]
    tops += [
        (f"`{variant.name}`", [variant, profile])
        for variant in _listed(files, root / "profiles", (".yml",))
    ]
    builds = []
    for name, top in tops:
        try:
            builds.append(_Build(name, _resolved(files, root, top)))
        except RecursionError:  # a block that holds itself is laid over another: no build ends
            continue
    return builds


def _resolved(files: _Files, root: Path, top: list[_File]) -> dict[str, Any]:
    """*top*, highest first, laid over each other and then over their base.

    What lies below a file that cannot be read is not known, and is left out.
    """
    merged: dict[str, Any] = {}
    faulty = [at for at, file in enumerate(top) if file.fault is not None]
    for file in reversed(top[: faulty[0]] if faulty else top):
        merged = _union(merged, file.content)
    below: dict[str, Any] = {}
    if not faulty:
        for file in reversed(files.bases(top[0].name, merged.get("extends"), root)[0]):
            below = _excluded(_union(below, file.content))
    return _excluded(_union(below, merged))


def _union(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """The build's merge: mappings join, lists of texts unite, other lists add up, else
    the child wins.
    """
    merged = dict(base)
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
    """*document* without what its own ``exclude`` takes out, and without its merge keys."""
    held = {key: value for key, value in document.items() if key not in ("exclude", "extends")}
    exclude = document.get("exclude")
    for field, names in exclude.items() if isinstance(exclude, dict) else ():
        if field == "config" and isinstance(names, dict) and isinstance(held.get(field), dict):
            held[field] = {
                key: _without(value, names.get(key)) if isinstance(value, list) else value
                for key, value in held[field].items()
            }
        elif isinstance(names, list) and field in held:
            bare = [name.removeprefix(f"{field}/") for name in names if isinstance(name, str)]
            value = held[field]
            held[field] = _without(value, bare if isinstance(value, dict) else names)
    return held


def _without(held: Any, names: Any) -> Any:
    if isinstance(held, list) and isinstance(names, list):
        return [item for item in held if item not in names]
    if isinstance(held, dict) and isinstance(names, list):
        return {key: value for key, value in held.items() if key not in names}
    return held


# --- the models --------------------------------------------------------------


def _asked(root: Path, builds: list[_Build], logins: list[_File]) -> dict[_Place, str]:
    """Each place that asks the provider for an old model, with who reads it.

    Who reads it is empty when every build does, or only the file's own.
    """
    readers: dict[_Place, dict[str, None]] = {}
    over: dict[_Place, dict[str, None]] = {}
    for build in builds:
        for place in _old_names(root, build.document):
            readers.setdefault(place, {})[build.name] = None
        for login in logins:
            stated = dict(login.content)
            if stated.get("model") is None:  # the build's model runs
                stated.pop("model", None)
            try:
                document = _excluded(_union(build.document, stated))
            except RecursionError:
                continue
            for place in _old_names(root, document):
                if place[0] == login.name:
                    readers.setdefault(place, {})[build.name] = None
                else:
                    over.setdefault(place, {})[f"`{login.name}`"] = None
    says = {}
    for place, names in readers.items():
        if len(names) == len(builds) or list(names) == [f"`{place[0]}`"]:
            says[place] = ""
        else:
            says[place] = f" Read by the build of {_and([*names])}."
    for place, names in over.items():
        says.setdefault(place, f" Read by the login {_and([*names])}.")
    return says


def _old_names(root: Path, document: dict[str, Any]) -> Iterator[_Place]:
    """The places that state an old model name in what one build or login resolves to."""
    config = document.get("config")
    if isinstance(config, dict):
        document = {**document, "config": _folded(config)}
    for keys, provider, text in _texts(document):
        if text in _MODELS and provider in (_OLD, _NEW):
            yield text.file, text.line, keys, str(text)
    agents = document.get("agents")
    if _provider(document) in (_OLD, _NEW):
        for agent in agents if isinstance(agents, list) else ():
            if isinstance(agent, str) and agent.startswith(_AGENT):
                model = _agent_model(root, agent.removeprefix(_AGENT))
                if isinstance(model, _Text) and model in _MODELS:
                    yield model.file, model.line, "model", str(model)


def _agent_model(root: Path, agent: str) -> Any:
    """The ``model`` the frontmatter of one of the deployment's agent files states."""
    name = f"{_AGENT_FILES}/{agent}.md"
    try:
        lines = (root / name).read_text(encoding="utf-8").split("\n")
        if lines[0].strip() != "---":
            return None
        end = [line.strip() for line in lines].index("---", 1)
        stated = _parsed("\n".join(lines[1:end]), name, above=1)
    except (*_UNREADABLE, OSError):
        return None
    return stated.get("model") if isinstance(stated, dict) else None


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


def _texts(
    node: Any, provider: str | None = None, keys: _Path = (), inside: tuple[int, ...] = ()
) -> Iterator[tuple[str, str | None, _Text]]:
    """Every text below *node*: the keys that lead to it, and the provider stated nearest
    above it.

    A block that holds itself, one of those *inside* names by id, adds nothing.
    """
    if isinstance(node, _Text):
        named = keys[1:] if keys[0] == "config" and len(keys) > 1 else keys
        yield ".".join(named), provider, node
    elif isinstance(node, (dict, list, tuple, set)) and id(node) not in inside:
        inside = (*inside, id(node))
        if isinstance(node, dict):
            provider = _provider(node) or provider
            for key, value in node.items():
                yield from _texts(value, provider, (*keys, str(key)), inside)
        else:
            for value in node:
                yield from _texts(value, provider, keys, inside)


def _provider(block: dict[str, Any]) -> str | None:
    """The provider *block* names, itself or as the ``name`` of an inline one."""
    for key in _PROVIDER_KEYS:
        value = block.get(key)
        name = value.get("name") if isinstance(value, dict) else value
        if isinstance(name, str) and name:
            return name
    return None
