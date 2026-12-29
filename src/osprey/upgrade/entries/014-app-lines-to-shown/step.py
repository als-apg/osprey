"""Carry who sees each app to its one line in ``profile.yml``.

A login file used to choose its apps in an ``apps:`` block, and the
root entry gave one answer for every render. For each app the step
works out what every render saw, writes the member-keyed ``shown``,
``panel_hidden`` and ``access`` that say the same in ``profile.yml``, in a
variant overlay or in an ``extends:`` base, and deletes the login files' answers.
Every byte outside the rewritten keys is kept.

An app is carried in every file or in none. One that cannot be carried
is left as it is, and so is every app while a profile document cannot
be read, or while ``extends:`` names a file that is not in this deployment:
that file may name shared logins and apps of its own.
``app-lines-to-shown-by-hand`` lists what is left.
"""

from __future__ import annotations

import os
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
_WEB_TERMINALS = ("modules", "web_terminals")
_LINE_KEYS = ("shown", "panel_hidden", "access")
_HOST = "host"

#: What each preset gives a profile that extends it, as far as this step reads
#: it. A preset passes on no ``apps:``.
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

#: What one render had of an app: whether it is shown, whether its
#: panel is hidden, and its access set.
_Answer = tuple[bool, bool, Any]


class _Undecided(Exception):
    """The app is left for a person."""


class _Render(NamedTuple):
    """One render: the member that selects it, whether ``roster`` covers it, its default."""

    member: str
    person: bool
    add: bool


class _Repo(NamedTuple):
    """The profile documents of one deployment, each by its path relative to the root.

    ``presets`` holds what a document that extends a preset has beneath it.
    """

    roots: dict[str, dict[str, Any]]
    tiers: dict[str, dict[str, Any]]
    chains: dict[str, list[str]]
    presets: dict[str, dict[str, Any]]


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    try:
        repo, original = _read(root)
        texts = dict(original)
        for name in _candidates(repo):
            try:
                carried = _carry(name, repo, texts)
                if all(carried[rel] == texts[rel] or _writable(root / rel, root) for rel in texts):
                    texts = carried
            except (_Undecided, RecursionError):  # a block that holds itself has no end
                pass
        for rel in repo.tiers:
            texts[rel] = _without_empty_block(texts[rel], _writable(root / rel, root))
    except (_Undecided, OSError, yaml.YAMLError, ValueError, OverflowError, RecursionError):
        return {}
    return {rel: text.encode("utf-8") for rel, text in texts.items() if text != original[rel]}


# ── Which files ──────────────────────────────────────────────────────────────


def _read(root: Path) -> tuple[_Repo, dict[str, str]]:
    """Every profile document and its text, a base before what extends it."""
    texts: dict[str, str] = {}

    def load(path: Path) -> dict[str, Any]:
        rel = path.relative_to(root).as_posix()
        texts[rel] = path.read_bytes().decode("utf-8")
        try:
            document = yaml.safe_load(texts[rel])
        except _UNREADABLE as unreadable:
            raise _Undecided from unreadable
        if document is not None and not isinstance(document, dict):
            raise _Undecided
        if _misstated(document or {}, path.parent == root / _TIERS) is not None:
            raise _Undecided
        return document or {}

    if not (root / _PROFILE).is_file():
        raise _Undecided
    roots = {_PROFILE: load(root / _PROFILE)}
    variants = _children(root / _VARIANTS, (".yml",))
    for path in variants:
        rel = path.relative_to(root).as_posix()
        roots[rel] = load(path)
        if "extends" in roots[rel]:
            raise _Undecided  # an overlay's base takes the place of the one profile.yml extends
    pending = [_PROFILE]
    while pending:
        rel = pending.pop(0)
        base = _base(rel, roots[rel], root)
        if base is not None and base not in roots:
            roots[base] = load(root / base)
            pending.append(base)
    tiers = {
        path.relative_to(root).as_posix(): load(path)
        for path in _children(root / _TIERS, _TIER_SUFFIXES)
    }

    chains = {rel: _chain(rel, roots, root) for rel in roots}
    for path in variants:
        rel = path.relative_to(root).as_posix()
        if rel not in chains[_PROFILE]:
            chains[rel] = [*chains[_PROFILE], rel]
    ordered = sorted(chains, key=lambda rel: len(chains[rel]))
    presets = {rel: preset for rel in roots if (preset := _preset(roots[rel])) is not None}
    return _Repo({rel: roots[rel] for rel in ordered}, tiers, chains, presets), texts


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


def _preset(document: dict[str, Any]) -> dict[str, Any] | None:
    """What the preset *document* extends gives it, or ``None`` when it extends none."""
    base = document.get("extends")
    return _PRESETS.get(base.replace("_", "-")) if isinstance(base, str) else None


def _base(rel: str, document: dict[str, Any], root: Path) -> str | None:
    """The file of this deployment *document* extends, or ``None`` for a preset or no base.

    A file outside the deployment and a missing one are undecided.
    """
    base = document.get("extends")
    if base is None or _preset(document) is not None:
        return None
    if not isinstance(base, str):
        raise _Undecided
    path = Path(os.path.normpath((root / rel).parent / base))
    if not path.is_relative_to(root) or not path.is_file():
        raise _Undecided
    return path.relative_to(root).as_posix()


def _chain(rel: str, roots: dict[str, dict[str, Any]], root: Path) -> list[str]:
    """*rel* and the bases it extends, the deepest first."""
    chain = [rel]
    while (base := _base(chain[0], roots[chain[0]], root)) is not None and base not in chain:
        chain.insert(0, base)
    return chain


def _writable(path: Path, root: Path) -> bool:
    """Whether *path* is a plain file of this repository, reached through no link."""
    step = root
    for part in path.relative_to(root).parts:
        step = step / part
        if step.is_symlink() or (step / ".git").exists():
            return False
    return True


# ── What every render saw ────────────────────────────────────────────────────


def _apps(document: dict[str, Any]) -> dict[str, Any]:
    apps = document.get("apps")
    return {str(name): entry for name, entry in apps.items()} if isinstance(apps, dict) else {}


def _candidates(repo: _Repo) -> list[str]:
    """Every app a login file selects or a root entry spells the retired way."""
    names = {name for document in repo.tiers.values() for name in _apps(document)}
    for document in repo.roots.values():
        for name, entry in _apps(document).items():
            if isinstance(entry, dict) and (
                isinstance(entry.get("shown"), bool)
                or isinstance(entry.get("panel_hidden"), bool)
                or isinstance(entry.get("access"), (list, str))
            ):
                names.add(name)
    return sorted(names)


def _carry(name: str, repo: _Repo, texts: dict[str, str]) -> dict[str, str]:
    """*texts* with the app *name* carried in every document, or :class:`_Undecided`."""
    for document in repo.roots.values():
        _check_entry(_apps(document).get(name))
    for document in repo.tiers.values():
        entry = _apps(document).get(name)
        _check_entry(entry)
        if not set(entry or {}) <= set(_LINE_KEYS):
            raise _Undecided
    profile = _merged(repo, _PROFILE)
    if name not in _apps(profile) and any(
        name in _apps(document) for document in repo.tiers.values()
    ):
        raise _Undecided

    texts = dict(texts)
    lines: dict[str, dict[str, Any]] = {}
    for rel, document in repo.roots.items():
        merged = _merged(repo, rel)
        if name not in _apps(merged):
            continue
        # A base is built only beneath `profile.yml`, which says who is shared.
        build = profile if rel in repo.chains[_PROFILE] else merged
        shared = _shared_logins(build.get("config"))
        target = _line(*_answers(name, merged, repo.tiers, shared))
        below = next((lines[b] for b in reversed(repo.chains[rel][:-1]) if b in lines), {})
        lines[rel] = target
        spelled = any(key in (_apps(document).get(name) or {}) for key in _LINE_KEYS)
        if _same(target, below) and not spelled:
            continue
        written = {} if _same(target, below) else target
        if not _same(_layered(below, written), target):
            raise _Undecided
        edited = _write_line(texts[rel], name, written)
        _check_edit(texts[rel], edited, name, written)
        texts[rel] = edited
    for rel, document in repo.tiers.items():
        if name in _apps(document):
            edited = _drop_entry(texts[rel], name)
            _check_edit(texts[rel], edited, name, None)
            texts[rel] = edited
    return texts


def _check_entry(entry: Any) -> None:
    """Refuse an entry that holds anything but one answer for every render."""
    if entry is None:
        return
    if not isinstance(entry, dict):
        raise _Undecided
    shown, hidden, access = (entry.get(key) for key in _LINE_KEYS)
    if not (
        (shown is None or isinstance(shown, bool))
        and (hidden is None or isinstance(hidden, bool))
        and (access is None or isinstance(access, (list, str)))
    ):
        raise _Undecided


def _merged(repo: _Repo, rel: str) -> dict[str, Any]:
    """What *rel* and everything beneath it say together, each ``exclude:`` applied.

    An overlay and ``profile.yml`` are one document before a base counts: their
    exclusions join, and apply after the lists of both.
    """
    chain = repo.chains[rel]
    bases, top = chain[:-1], [rel]
    if rel != _PROFILE and _PROFILE in bases:
        bases, top = bases[:-1], [_PROFILE, rel]
    merged = repo.presets.get(chain[0], {})
    for base in bases:
        merged = _without_excluded(_union(merged, repo.roots[base]))
    document: dict[str, Any] = {}
    for layer in top:
        document = _union(document, repo.roots[layer])
    return _without_excluded(_union(merged, document))


def _without_excluded(merged: dict[str, Any]) -> dict[str, Any]:
    """*merged* without its ``exclude:``, and without the list items of ``config:`` that names.

    The key it names is compared letter by letter. What a build refuses is undecided.
    """
    exclude, config = merged.get("exclude"), merged.get("config")
    merged = {key: value for key, value in merged.items() if key != "exclude"}
    if exclude is None:
        return merged
    removals = exclude.get("config", {}) if isinstance(exclude, dict) else None
    if not isinstance(removals, dict):
        raise _Undecided
    for key, removal in removals.items():
        if not isinstance(removal, list):
            raise _Undecided
        if isinstance(config, dict) and key in config:
            if not isinstance(config[key], list):
                raise _Undecided
            config = {**config, key: [item for item in config[key] if item not in removal]}
            merged["config"] = config
    return merged


def _union(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """The merge a layer went through: the child wins, lists are joined."""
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


def _answers(
    name: str, merged: dict[str, Any], tiers: dict[str, dict[str, Any]], shared: set[str]
) -> tuple[list[_Render], dict[str, _Answer]]:
    """Every render, and what each had of the app under the root *merged*.

    The logins *shared* names are selected by name, every other by its tier.
    """
    entry = _apps(merged).get(name) or {}
    host = _Render(_HOST, False, True)
    renders, answers = [host], {_HOST: _answer(entry, host)}
    for rel, document in sorted(tiers.items()):
        stem = Path(rel).stem
        add = (document.get("lists") or "add") == "add"
        person = stem not in shared
        render = _Render(f"tier:{stem}" if person else stem, person, add)
        if render.member in answers:
            raise _Undecided
        renders.append(render)
        own = _apps(document).get(name) or {}
        answers[render.member] = _answer(_union(entry, own), render)
    return renders, answers


def _answer(entry: dict[str, Any], render: _Render) -> _Answer:
    shown = entry.get("shown")
    if not (render.add if shown is None else shown):
        return (False, False, None)
    return (True, entry.get("panel_hidden") is True, entry.get("access"))


def _shared_logins(config: Any) -> set[str]:
    """The logins ``modules.web_terminals.shared`` names, none while the module is off."""
    if not _setting(config, (*_WEB_TERMINALS, "enabled")):
        return set()
    shared = _setting(config, (*_WEB_TERMINALS, "shared"))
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


# ── The line ─────────────────────────────────────────────────────────────────


def _line(renders: list[_Render], answers: dict[str, _Answer]) -> dict[str, Any]:
    """The shortest line that gives every render its answer.

    One member selects each render, so no answer depends on which of two
    members wins, and a key names only renders the line shows.
    """
    line: dict[str, Any] = {}
    shown = [render for render in renders if answers[render.member][0]]
    if any(answers[render.member][0] != render.add for render in renders):
        line["shown"] = list(_by_member(renders, shown, {r.member: True for r in shown}))
    for key, index, default in (("panel_hidden", 1, False), ("access", 2, None)):
        # `roster` may also cover a tier that does not see the app.
        persons = [render for render in shown if render.person]
        values = {render.member: answers[render.member][index] for render in shown}
        members = _by_member(persons, shown, values)
        mapping = {member: value for member, value in members.items() if value != default}
        if mapping:
            line[key] = mapping
    return line


def _by_member(
    renders: list[_Render], shown: list[_Render], values: dict[str, Any]
) -> dict[str, Any]:
    """The *values* of the renders *shown*, by member: the host, the people, the shared logins.

    The people are ``roster`` when every person tier of *renders* is in *shown*
    with one value.
    """
    persons = [render.member for render in shown if render.person]
    shared = [render.member for render in shown if not render.person and render.member != _HOST]
    members = {_HOST: values[_HOST]} if _HOST in values else {}
    everyone = len(persons) == sum(render.person for render in renders)
    if persons and everyone and all(values[m] == values[persons[0]] for m in persons):
        members["roster"] = values[persons[0]]
    else:
        members |= {member: values[member] for member in persons}
    return members | {member: values[member] for member in shared}


def _layered(below: dict[str, Any], line: dict[str, Any]) -> dict[str, Any]:
    """*line* over *below* as two root layers merge: ``shown`` replaces, the mappings merge."""
    merged = {**below, **line}
    for key in ("panel_hidden", "access"):
        if key in merged:
            merged[key] = {**below.get(key, {}), **line.get(key, {})}
    return merged


def _same(one: dict[str, Any], other: dict[str, Any]) -> bool:
    return one.keys() == other.keys() and all(
        sorted(one[key]) == sorted(other[key]) if key == "shown" else one[key] == other[key]
        for key in one
    )


# ── Text edits by position ───────────────────────────────────────────────────


def _check_edit(text: str, edited: str, name: str, line: dict[str, Any] | None) -> None:
    """Refuse *edited* unless it is *text* with *line* for *name*, or for ``None`` without it."""
    try:
        got = yaml.safe_load(edited) or {}
    except (yaml.YAMLError, ValueError, OverflowError) as unreadable:
        raise _Undecided from unreadable
    want = yaml.safe_load(text) or {}
    apps = _apps(want)
    if line is None:
        del apps[name]
    else:
        kept = {key: v for key, v in (apps.get(name) or {}).items() if key not in _LINE_KEYS}
        apps[name] = {**kept, **line}
    if not isinstance(got, dict) or {**got, "apps": _apps(got)} != {**want, "apps": apps}:
        raise _Undecided


def _write_line(text: str, name: str, line: dict[str, Any]) -> str:
    """*text*, its last line ended, with the line keys of the entry *name* replaced by *line*."""
    eol = "\r\n" if "\r\n" in text else "\n"
    if text and not text.endswith("\n"):
        text += eol
    tree = yaml.compose(text, Loader=yaml.SafeLoader)
    pair = _pair(tree, "apps")
    if pair is None:
        if isinstance(tree, yaml.MappingNode) and tree.flow_style:
            raise _Undecided
        return text + f"apps:{eol}  {_flat(name)}:{eol}" + _spelled(line, 4, eol)
    key, apps = pair
    if apps.start_mark.index < key.end_mark.index:
        raise _Undecided  # an alias: the block stands somewhere else
    if _bare(apps):
        text, at = _emptied(text, key, apps)
        column = key.start_mark.column + 2
        lead = f"{' ' * column}{_flat(name)}:{eol}"
        return text[:at] + lead + _spelled(line, column + 2, eol) + text[at:]
    if not isinstance(apps, yaml.MappingNode):
        raise _Undecided
    entry = _pair(apps, name)
    if entry is None:
        if apps.flow_style:
            at = text.index("{", apps.start_mark.index) + 1
            comma = ", " if apps.value else ""
            return f"{text[:at]}{_flat(name)}: {_flat(line)}{comma}{text[at:]}"
        column = apps.value[0][0].start_mark.column
        lead = f"{' ' * column}{_flat(name)}:{eol}"
        at = _after(text, _end(text, key, apps), column)
        return text[:at] + lead + _spelled(line, column + 2, eol) + text[at:]
    key, value = entry
    if value.start_mark.index < key.end_mark.index:
        raise _Undecided
    if apps.flow_style or getattr(value, "flow_style", False):
        return _write_in_flow(text, value, line)
    if _bare(value):
        text, at = _emptied(text, key, value)
        return text[:at] + _spelled(line, key.start_mark.column + 2, eol) + text[at:]
    if not isinstance(value, yaml.MappingNode):
        raise _Undecided
    return _write_in_block(text, key, value, line, eol)


def _write_in_block(
    text: str, key: yaml.Node, entry: yaml.MappingNode, line: dict[str, Any], eol: str
) -> str:
    column = entry.value[0][0].start_mark.column
    old = {name: _pair(entry, name) for name in _LINE_KEYS}
    added = {name: line[name] for name in _LINE_KEYS if name in line and old[name] is None}
    edits: list[tuple[int, int, str]] = []
    if added:
        at = _after(text, _end(text, key, entry), column)
        edits.append((at, at, _spelled(added, column, eol)))
    for name, pair in old.items():
        if pair is None:
            continue
        if name in line:
            edits.append(_replaced(text, *pair, line[name], eol))
        else:
            edits.append((*_block_span(text, *pair), ""))
    if not line and all(k.value in _LINE_KEYS for k, _value in entry.value):
        # A layer's bare `name:` would take away what the layers beneath it say.
        colon = text.index(":", key.end_mark.index) + 1
        edits.append((colon, colon, " {}"))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    return text


def _replaced(
    text: str, key: yaml.Node, value: yaml.Node, new: Any, eol: str
) -> tuple[int, int, str]:
    """The edit that gives *key* the value *new*, keeping every comment the old value carried.

    The comment of a one-line value stays on the line; the comments of a longer
    value go above the key.
    """
    start, column = _line_start(text, key.start_mark.index), key.start_mark.column
    colon, end = text.index(":", key.end_mark.index) + 1, _end(text, key, value)
    if text[key.end_mark.index : colon].strip() != ":" or text[start : start + column].strip():
        raise _Undecided
    _refuse_shared_nodes(text, start, end)
    last = _line_end(text, end)
    spelled = _spelled({"x": new}, column, eol)[column + 2 :]
    if "\n" not in text[colon:end]:
        trailing = text[end:last].rstrip("\r\n")
        first, _, rest = spelled.partition(eol)
        return colon, last, first + trailing + eol + rest
    comments = "".join(f"{' ' * column}{c}{eol}" for c in _comments(text, colon, last))
    return start, last, comments + text[start:colon] + spelled


def _write_in_flow(text: str, value: yaml.Node, line: dict[str, Any]) -> str:
    """The entry whose value stands in braces, or is one, written again in braces."""
    start, end = value.start_mark.index, value.end_mark.index
    _refuse_shared_nodes(text, start, end)
    if _comments(text, start, end):
        raise _Undecided
    old = yaml.safe_load(text[start:end]) or {}
    kept = {key: v for key, v in old.items() if key not in _LINE_KEYS}
    lead = "" if text[start - 1].isspace() else " "
    return text[:start] + lead + _flat({**kept, **line}) + text[end:]


def _drop_entry(text: str, name: str) -> str:
    """*text* without the entry *name*, and without ``apps:`` when it was the only one."""
    tree = yaml.compose(text, Loader=yaml.SafeLoader)
    pair = _pair(tree, "apps")
    if pair is None:
        raise _Undecided
    apps = pair[1]
    entry = _pair(apps, name)
    if entry is None or not isinstance(apps, yaml.MappingNode):
        raise _Undecided
    if len(apps.value) == 1:
        return _drop_pair(text, tree, *pair)
    return _drop_pair(text, apps, *entry)


def _without_empty_block(text: str, writable: bool) -> str:
    """The login file *text* without an ``apps:`` that names no app."""
    tree = yaml.compose(text, Loader=yaml.SafeLoader)
    try:
        pair = _pair(tree, "apps")
        if pair is None or not writable or not (_bare(pair[1]) or pair[1].value == []):
            return text
        dropped = _drop_pair(text, tree, *pair)
        want = yaml.safe_load(text)
        del want["apps"]
        return dropped if (yaml.safe_load(dropped) or {}) == want else text
    except (_Undecided, yaml.YAMLError, ValueError, OverflowError):
        return text


def _drop_pair(text: str, holder: yaml.Node, key: yaml.Node, value: yaml.Node) -> str:
    if value.start_mark.index < key.end_mark.index:
        raise _Undecided
    if not getattr(holder, "flow_style", False):
        start, end = _block_span(text, key, value)
        eol = "\r\n" if "\r\n" in text else "\n"
        if len(holder.value) == 1:
            return text[:start] + "{}" + eol + text[end:]
        above, below = text[:start], text[end:]
        if not below.strip():
            return above.rstrip() + eol
        if above.endswith(eol * 2) and below.startswith(eol):
            below = below.removeprefix(eol)
        return above + below
    pairs = holder.value
    index = next(i for i, (other, _value) in enumerate(pairs) if other is key)
    start, end = key.start_mark.index, value.end_mark.index
    if index + 1 < len(pairs):
        end = pairs[index + 1][0].start_mark.index
    elif index:
        start = pairs[index - 1][1].end_mark.index
    _refuse_shared_nodes(text, start, end)
    if _comments(text, start, end):
        raise _Undecided
    return text[:start] + text[end:]


def _pair(mapping: yaml.Node | None, name: str) -> tuple[yaml.Node, yaml.Node] | None:
    """The key and value of *name* in *mapping*, which may state it once."""
    if not isinstance(mapping, yaml.MappingNode):
        return None
    found = [pair for pair in mapping.value if pair[0].value == name]
    if len(found) > 1:
        raise _Undecided
    return found[0] if found else None


def _bare(value: yaml.Node) -> bool:
    return isinstance(value, yaml.ScalarNode) and value.tag == "tag:yaml.org,2002:null"


def _emptied(text: str, key: yaml.Node, value: yaml.Node) -> tuple[str, int]:
    """*text* without the word that spells the null *value*, and where the line below starts."""
    start, end = value.start_mark.index, value.end_mark.index
    if "\n" in text[key.start_mark.index : end]:
        raise _Undecided
    _refuse_shared_nodes(text, start, end)
    if start < end:
        text = text[:start].rstrip(" ") + text[end:]
    return text, _after(text, key.end_mark.index, key.start_mark.column + 2)


def _block_span(text: str, key: yaml.Node, value: yaml.Node) -> tuple[int, int]:
    """The lines of one pair, with the comment above it and the comments indented below it.

    A comment that opens the file is the file's own and stays.
    """
    column = key.start_mark.column
    start = _line_start(text, key.start_mark.index)
    indent = text[start : key.start_mark.index]
    if indent.strip():
        raise _Undecided
    end = _end(text, key, value)
    _refuse_shared_nodes(text, start, end)
    above = start
    while above and text[_line_start(text, above - 1) : above].startswith(f"{indent}#"):
        above = _line_start(text, above - 1)
    return above or start, _after(text, end, column)


def _after(text: str, end: int, column: int) -> int:
    """The start of the line below *end* and below the comments there that are indented past *column*."""
    at = _line_end(text, end)
    while at < len(text):
        line = text[at : _line_end(text, at)]
        bare = line.lstrip(" ")
        if not bare.startswith("#") or len(line) - len(bare) <= column:
            break
        at += len(line)
    return at


def _end(text: str, key: yaml.Node, value: yaml.Node) -> int:
    """Where the last character of *value* stands; a block's own mark is past the comments below."""
    if value.start_mark.index < key.end_mark.index:
        raise _Undecided  # an alias
    ends = [
        token.end_mark.index
        for token in yaml.scan(text, Loader=yaml.SafeLoader)
        if key.start_mark.index
        <= token.start_mark.index
        < token.end_mark.index
        <= value.end_mark.index
    ]
    return len(text[: max(ends)].rstrip())


def _line_start(text: str, index: int) -> int:
    return text.rfind("\n", 0, index) + 1


def _line_end(text: str, index: int) -> int:
    end = text.find("\n", index)
    return len(text) if end < 0 else end + 1


def _refuse_shared_nodes(text: str, start: int, end: int) -> None:
    """Refuse to rewrite an anchor, an alias or a tag: another place may read it."""
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        if (
            isinstance(token, (yaml.AnchorToken, yaml.AliasToken, yaml.TagToken))
            and start <= token.start_mark.index < end
        ):
            raise _Undecided


def _comments(text: str, start: int, end: int) -> list[str]:
    """Every comment between *start* and *end*, in order."""
    masked = list(text)
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        if isinstance(token, yaml.ScalarToken):
            for index in range(token.start_mark.index, token.end_mark.index):
                if masked[index] != "\n":
                    masked[index] = "_"
    found, at = [], start
    for line in "".join(masked[start:end]).split("\n"):
        if "#" in line:
            found.append(text[at + line.index("#") : at + len(line)].rstrip())
        at += len(line) + 1
    return found


def _spelled(line: dict[str, Any], column: int, eol: str) -> str:
    """*line* as block lines at *column*: a list on its key's line, a mapping below it."""
    pad, rows = " " * column, []
    for key, value in line.items():
        if isinstance(value, dict):
            rows.append(f"{pad}{key}:")
            rows.extend(f"{pad}  {_flat(member)}: {_flat(v)}" for member, v in value.items())
        else:
            rows.append(f"{pad}{key}: {_flat(value)}")
    return "".join(row + eol for row in rows)


def _flat(value: Any) -> str:
    """*value* on one line, a word quoted only where YAML needs it."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_flat(key)}: {_flat(v)}" for key, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_flat, value)) + "]"
    if isinstance(value, str) and _reads_plain(value):
        return value
    dumped = yaml.safe_dump(value, default_flow_style=True, allow_unicode=True, width=float("inf"))
    return dumped.removesuffix("\n").removesuffix("\n...")


def _reads_plain(word: str) -> bool:
    try:
        return "\n" not in word and yaml.safe_load(f"{{{word}: [{word}]}}") == {word: [word]}
    except _UNREADABLE:
        return False
