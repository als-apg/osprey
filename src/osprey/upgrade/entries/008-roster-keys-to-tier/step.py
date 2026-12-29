"""Respell the roster's retired tier keys and dissolve its render catalog.

Under ``config.modules.web_terminals``, in every profile document,
``default_persona`` becomes ``default_tier``, and ``persona`` becomes ``tier``
for a user and for a role. A retired key beside its successor with the same
value is deleted.

The ``personas`` catalog goes. What a render derives from its own file
(``build_profile``, ``project``, ``project_path``) is deleted; ``extra_mounts``,
``seed_base`` and ``image`` in ``profile.yml`` move to the top of the login file
``tiers/<name>.yml``. Every other byte is kept.

Left as they are, and listed by ``roster-keys-to-tier-by-hand``: a key spelled
both ways with two values, also when a ``<<`` merges one of them in; a retired
key only a ``<<`` brings in; a catalog field no login file can take; a whole
catalog entry built from another file than ``tiers/<name>.yml``; a whole catalog
that uses ``<<``; and a document that is not valid YAML or lies in another
repository.
"""

from __future__ import annotations

import contextlib
import copy
import os
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

#: What leaves a file as it is: a value that cannot be read, and a block that
#: holds itself, which has no end to compare.
_LEFT = (yaml.YAMLError, ValueError, OverflowError, RecursionError)

_PROFILE = "profile.yml"
_TIERS = "tiers"
_VARIANTS = "profiles"
_LAYER_DIRS = (_TIERS, _VARIANTS)
#: The directories a catalog entry's ``build_profile`` can name: today's and the retired one.
_LOGIN_DIRS = (_TIERS, "personas")
_YAML_SUFFIXES = (".yml", ".yaml")
_MERGE = "<<"
_MERGE_TAG = "tag:yaml.org,2002:merge"

_ROSTER = ("config", "modules", "web_terminals")
_USERS = (*_ROSTER, "users")
_CATALOG = (*_ROSTER, "personas")
_ANY = "*"
#: Each key renamed where it stands: its path and its new last segment.
_RENAMED = (
    ((*_ROSTER, "default_persona"), "default_tier"),
    ((*_ROSTER, "authorization", "roles", _ANY, "persona"), "tier"),
)
_USER_OLD, _USER_NEW = "persona", "tier"

#: What a render derives from the login file itself.
_DERIVED = frozenset({"build_profile", "project", "project_path"})
#: What a login file states at its top.
_CARRIED = frozenset({"extra_mounts", "seed_base", "image"})

#: The base a file that cannot be read as YAML names.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)

#: A replacement in a text: start, end, new text.
_Edit = tuple[int, int, str]


class _Pair(NamedTuple):
    """One ``key: value`` and the mappings around it, outermost first, each with its open pair."""

    around: tuple[tuple[yaml.MappingNode, yaml.ScalarNode, yaml.Node], ...]
    path: tuple[str, ...]

    @property
    def key(self) -> yaml.ScalarNode:
        return self.around[-1][1]

    @property
    def value(self) -> yaml.Node:
        return self.around[-1][2]


class _Move(NamedTuple):
    """One catalog field and the login file that takes it."""

    pair: _Pair
    rel: str
    knob: str


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    texts: dict[str, str] = {}
    after: dict[str, str] = {}
    for path in _profile_files(root):
        if not _writable(path, root):
            continue
        rel = path.relative_to(root).as_posix()
        try:
            texts[rel] = path.read_bytes().decode("utf-8")
            after[rel] = _rewritten(texts[rel], moved=())
        except _LEFT:
            after[rel] = texts.get(rel, "")
    if _PROFILE in texts:
        with contextlib.suppress(*_LEFT):
            after.update(_with_moves(texts[_PROFILE], after))
    return {
        rel: text.encode("utf-8")
        for rel, text in after.items()
        if rel in texts and text != texts[rel]
    }


# ── One document ─────────────────────────────────────────────────────────────


def _rewritten(text: str, moved: Sequence[_Move]) -> str:
    """*text* with its roster keys respelled and its catalog cut, *moved* fields included.

    The edited text is used only when it reads back as exactly the wanted document.
    """
    document = yaml.compose(text, Loader=yaml.SafeLoader)
    disputed = _disputed(document)
    doomed: list[_Pair] = []
    renamed: list[tuple[yaml.ScalarNode, str]] = []
    for target, new in _RENAMED:
        current = {pair.path[:-1] for pair in _exactly(document, (*target[:-1], new))}
        for pair in _exactly(document, target):
            if id(pair.key) in disputed:
                continue
            if pair.path[:-1] in current:
                doomed.append(pair)
            else:
                renamed.append((pair.key, new))
    for pair in _user_pairs(document):
        if id(pair.key) in disputed:
            continue
        if any(key.value == _USER_NEW for key, _value in pair.around[-1][0].value):
            doomed.append(pair)
        else:
            renamed.append((pair.key, _USER_NEW))
    fields = {move.pair.key.start_mark.index for move in moved}
    doomed.extend(_spent(document, fields))
    if not renamed and not doomed:
        return text

    edits = _deletions(text, doomed) + [_respelled(text, key, new) for key, new in renamed]
    for key, new in renamed:
        key.value = ".".join((*key.value.split(".")[:-1], new))
    _delete(doomed)
    edited = _edited(text, edits)
    try:
        return edited if yaml.safe_load(edited) == _data(document) else text
    except _UNREADABLE:
        return text


def _disputed(document: yaml.Node | None) -> set[int]:
    """The retired key nodes, by id, that stand beside a successor of another value.

    Judged wherever the key is read: in its own mapping and in each one merging it.
    """
    beside: list[tuple[yaml.ScalarNode, yaml.Node, list[yaml.Node]]] = []
    for target, new in _RENAMED:
        current = _exactly(document, (*target[:-1], new), merged=True)
        beside.extend(
            (
                pair.key,
                pair.value,
                [other.value for other in current if other.path[:-1] == pair.path[:-1]],
            )
            for pair in _exactly(document, target, merged=True)
        )
    for users in _exactly(document, _USERS, merged=True):
        for user in users.value.value if isinstance(users.value, yaml.SequenceNode) else ():
            pairs = _in_force(user)
            tiers = [value for key, value in pairs if key.value == _USER_NEW]
            beside.extend((key, value, tiers) for key, value in pairs if key.value == _USER_OLD)
    return {
        id(key)
        for key, value, current in beside
        if any(_data(other) != _data(value) for other in current)
    }


def _data(node: yaml.Node) -> Any:
    """What *node* loads to; ``ValueError`` when it holds a value that cannot be read."""
    # Constructing folds a mapping's merge keys into the node itself.
    try:
        return yaml.constructor.SafeConstructor().construct_document(copy.deepcopy(node))
    except _UNREADABLE as unreadable:
        raise ValueError(f"{unreadable}") from unreadable


def _user_pairs(document: yaml.Node | None) -> Iterator[_Pair]:
    for users in _exactly(document, _USERS):
        if not isinstance(users.value, yaml.SequenceNode):
            continue
        for user in users.value.value:
            if not isinstance(user, yaml.MappingNode):
                continue
            for key, value in user.value:
                if key.value == _USER_OLD:
                    yield _Pair(((user, key, value),), (_USER_OLD,))


# ── The catalog ──────────────────────────────────────────────────────────────


def _entries(document: yaml.Node | None) -> tuple[list[_Pair], dict[str, list[_Pair]]]:
    """The catalog's pairs that hold nothing, and every field of each entry by name.

    A field's path starts at the catalog. An entry of a shape no catalog had is
    its own only field.
    """
    empty: list[_Pair] = []
    entries: dict[str, list[_Pair]] = {}
    for pair in _spelled(document, _CATALOG):
        below = _Pair(pair.around, pair.path[len(_CATALOG) :])
        for leaf in _leaves(below):
            if len(leaf.path) < 2 and _data(leaf.value) in (None, {}):
                empty.append(leaf)
            else:
                entries.setdefault(leaf.path[0] if leaf.path else "", []).append(leaf)
    return empty, entries


def _leaves(pair: _Pair) -> Iterator[_Pair]:
    if len(pair.path) >= 2 or not isinstance(pair.value, yaml.MappingNode) or not pair.value.value:
        yield pair
        return
    for key, value in pair.value.value:
        path = (*pair.path, *str(key.value).split("."))
        yield from _leaves(_Pair((*pair.around, (pair.value, key, value)), path))


def _settled(entries: dict[str, list[_Pair]]) -> dict[str, list[_Pair]]:
    """The entries built from ``<name>.yml`` of a login directory that share no text by alias.

    None in a catalog that uses ``<<``: an entry may take fields from another one.
    """
    if any(_MERGE in field.path for fields in entries.values() for field in fields):
        return {}
    uses = Counter(field.key.start_mark.index for fields in entries.values() for field in fields)
    return {
        name: fields
        for name, fields in entries.items()
        if all(uses[field.key.start_mark.index] == 1 for field in fields)
        and all(
            _login_of(_data(field.value)) == name
            for field in fields
            if field.path[1:] == ("build_profile",)
        )
    }


def _login_of(build_profile: Any) -> str | None:
    if not isinstance(build_profile, str):
        return None
    path = PurePosixPath(os.path.normpath(build_profile))
    if path.parent.as_posix() in _LOGIN_DIRS and path.suffix == ".yml":
        return path.stem
    return None


def _spent(document: yaml.Node | None, moved: set[int]) -> list[_Pair]:
    """The catalog pairs that go: empty ones, derived fields, and those at *moved*."""
    empty, entries = _entries(document)
    spent = list(empty)
    for fields in _settled(entries).values():
        spent.extend(
            field
            for field in fields
            if field.key.start_mark.index in moved
            or (len(field.path) == 2 and field.path[1] in _DERIVED)
        )
    return spent


def _with_moves(profile: str, after: dict[str, str]) -> dict[str, str]:
    """``profile.yml`` and the login files once the catalog's fields have moved, or nothing."""
    _empty, entries = _entries(yaml.compose(profile, Loader=yaml.SafeLoader))
    logins: dict[str, str] = {}
    moves: list[_Move] = []
    for name, fields in _settled(entries).items():
        rel = f"{_TIERS}/{name}.yml"
        if rel not in after:
            continue
        # Each goes right under `name:`, so the last one first.
        for field in reversed(fields):
            knob = field.path[-1]
            stated = sum(other.path[1:] == field.path[1:] for other in fields)
            if len(field.path) != 2 or knob not in _CARRIED or stated > 1:
                continue
            if not _in_form(knob, _data(field.value)):
                continue
            taken = _with_knob(logins.get(rel, after[rel]), profile, field)
            if taken is not None:
                logins[rel] = taken
                moves.append(_Move(field, rel, knob))
    if not moves:
        return {}
    rewritten = _rewritten(profile, moves)
    return {} if rewritten == profile else {**logins, _PROFILE: rewritten}


def _in_form(knob: str, value: Any) -> bool:
    """Whether *value* is what a login file may state for *knob*."""
    if knob == "seed_base":
        return isinstance(value, bool)
    if knob == "image":
        return isinstance(value, str)
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _with_knob(login: str, profile: str, field: _Pair) -> str | None:
    """*login* stating the catalog *field* right under its ``name:``, or None when it cannot."""
    knob, value = field.path[-1], _data(field.value)
    try:
        document = yaml.compose(login, Loader=yaml.SafeLoader)
        stated = yaml.safe_load(login)
    except _UNREADABLE:
        return None
    if not isinstance(document, yaml.MappingNode) or document.flow_style or not document.value:
        return None
    if knob in stated:
        return login if stated[knob] == value else None
    first = next((pair for pair in document.value if pair[0].value == "name"), document.value[0])
    at = _line_after(login, max(first[0].end_mark.index, _end(first[1])))
    newline = "\r\n" if "\r\n" in login else "\n"
    dumped = yaml.safe_dump({knob: value}, sort_keys=False, allow_unicode=True)
    for block in (_lifted(profile, field), dumped):
        lead = "" if login[:at].endswith("\n") else newline
        block = newline.join(block.splitlines()) + newline
        edited = login[:at] + lead + block + login[at:]
        try:
            if yaml.safe_load(edited) == {**stated, knob: value}:
                return edited
        except _UNREADABLE:
            continue
    return None


def _lifted(text: str, field: _Pair) -> str:
    """The *field*'s own lines and comments, written as a top-level key."""
    knob, key, value = field.path[-1], field.key, field.value
    if field.around[-1][0].flow_style:
        return f"{knob}: {text[value.start_mark.index : value.end_mark.index]}\n"
    start = _line_start(text, key.start_mark.index)
    column = key.start_mark.index - start
    top = start
    while top > 0 and _comment_column(text, _line_start(text, top - 1)) == column:
        top = _line_start(text, top - 1)
    end = _line_after(text, max(key.end_mark.index, _end(value)))
    lines = (text[top:start] + " " * column + knob + text[key.end_mark.index : end]).splitlines()
    return "".join(line[min(column, _indent(line)) :] + "\n" for line in lines)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


# ── Which files ──────────────────────────────────────────────────────────────


def _profile_files(root: Path) -> list[Path]:
    """``profile.yml``, every layer and variant file, and the ``extends`` bases inside *root*."""
    pending = [root / _PROFILE]
    for name in _LAYER_DIRS:
        directory = root / name
        if directory.is_dir():
            pending.extend(
                child
                for child in sorted(directory.iterdir())
                if child.suffix in _YAML_SUFFIXES and not child.name.startswith(".")
            )
    found: list[Path] = []
    while pending:
        path = pending.pop(0)
        if path in found or not path.is_relative_to(root) or not path.is_file():
            continue
        found.append(path)
        anchors = _anchors(path, root)
        pending.extend(_inside(root, at / base) for base in _extends(path) for at in anchors)
    return found


def _anchors(path: Path, root: Path) -> list[Path]:
    """The directories an ``extends`` of *path* is looked up from.

    A build lays a variant over ``profile.yml`` before it follows ``extends``, so
    a variant names its base from the root. Any other file names it from its own
    directory, for a link the one it leads to.
    """
    readers = [path]
    if path.parent == root / _VARIANTS:
        readers.append(root / _PROFILE)
    return [
        at for reader in readers for at in (reader.parent, Path(os.path.realpath(reader)).parent)
    ]


def _inside(root: Path, path: Path) -> Path:
    """*path* as a path under *root*: the file a link leads to, or the link when that is outside."""
    real_root = Path(os.path.realpath(root))
    plain = Path(os.path.normpath(path))
    try:
        real = Path(os.path.realpath(path))
    except ValueError:  # no path holds a NUL, so nothing is there
        real = plain
    for target in (real, plain):
        for top in (real_root, root):
            if target.is_relative_to(top):
                return root / target.relative_to(top)
    return plain


def _extends(path: Path) -> list[str]:
    try:
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    except OSError:
        return []
    try:
        document = yaml.compose(text, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, ValueError, OverflowError):
        return [base.strip() for base in _EXTENDS.findall(text) if base]
    return [
        base.value
        for key, value in _in_force(document)
        if key.value == "extends"
        for base in (value.value if isinstance(value, yaml.SequenceNode) else (value,))
        if isinstance(base, yaml.ScalarNode)
    ]


def _writable(path: Path, root: Path) -> bool:
    """Whether *path* is a plain file of this repository, reached through no link."""
    step = root
    for part in path.relative_to(root).parts:
        step = step / part
        if step.is_symlink() or (step / ".git").exists():
            return False
    return True


# ── Keys, however they are spelled ───────────────────────────────────────────


def _exactly(
    document: yaml.Node | None, target: tuple[str, ...], *, merged: bool = False
) -> list[_Pair]:
    pairs = _spelled(document, target, merged=merged)
    return [pair for pair in pairs if len(pair.path) == len(target)]


def _spelled(
    node: yaml.Node | None,
    target: tuple[str, ...],
    outer: _Pair = _Pair((), ()),
    *,
    merged: bool = False,
) -> Iterator[_Pair]:
    """Every pair under *node* stating *target* or a key below it.

    A key may hold one segment of the path or several, dotted; ``*`` in
    *target* stands for any one segment. With *merged*, what a ``<<`` brings in
    counts where it is merged.
    """
    if not isinstance(node, yaml.MappingNode):
        return
    for key, value in _in_force(node) if merged else node.value:
        if not isinstance(key, yaml.ScalarNode):
            continue
        path = (*outer.path, *key.value.split("."))
        if not all(want in (_ANY, have) for want, have in zip(target, path, strict=False)):
            continue
        pair = _Pair((*outer.around, (node, key, value)), path)
        if len(path) >= len(target):
            yield pair
        else:
            yield from _spelled(value, target, pair, merged=merged)


def _in_force(
    node: yaml.Node, inside: tuple[int, ...] = ()
) -> list[tuple[yaml.ScalarNode, yaml.Node]]:
    """The pairs of a mapping, then those a ``<<`` merges in that no earlier one overrides."""
    if not isinstance(node, yaml.MappingNode) or id(node) in inside:
        return []
    scalar = [(key, value) for key, value in node.value if isinstance(key, yaml.ScalarNode)]
    pairs = [(key, value) for key, value in scalar if key.tag != _MERGE_TAG]
    for merge, value in scalar:
        if merge.tag != _MERGE_TAG:
            continue
        for source in value.value if isinstance(value, yaml.SequenceNode) else (value,):
            stated = {key.value for key, _value in pairs}
            brought = _in_force(source, (*inside, id(node)))
            pairs.extend(pair for pair in brought if pair[0].value not in stated)
    return pairs


# ── Edits of the text ────────────────────────────────────────────────────────


def _respelled(text: str, key: yaml.ScalarNode, new: str) -> _Edit:
    """The last segment of *key* rewritten to *new*, keeping its quotes."""
    old = key.value.rsplit(".", 1)[-1]
    start = text.rindex(old, key.start_mark.index, key.end_mark.index)
    return start, start + len(old), new


def _edited(text: str, edits: Sequence[_Edit]) -> str:
    for start, end, new in sorted(set(edits), reverse=True):
        text = text[:start] + new + text[end:]
    return text


def _gone(doomed: Sequence[_Pair]) -> set[int]:
    """The key nodes, by id, of *doomed* and of each mapping they leave empty below ``config``."""
    gone = {id(pair.key) for pair in doomed}
    for pair in doomed:
        for _mapping, key, value in reversed(pair.around[1:-1]):
            if all(id(child) in gone for child, _value in value.value):
                gone.add(id(key))
    return gone


def _deletions(text: str, doomed: Sequence[_Pair]) -> list[_Edit]:
    gone = _gone(doomed)
    edits: list[_Edit] = []
    for pair in doomed:
        for depth, (mapping, key, _value) in enumerate(pair.around):
            if id(key) not in gone:
                continue
            flags = [id(sibling) in gone for sibling, _value in mapping.value]
            if depth == 1 and all(flags):
                _, config, value = pair.around[0]
                edits.append(_emptied(text, config, value))
            else:
                edits.extend(_cuts(text, mapping, flags))
            break
    return edits


def _delete(doomed: Sequence[_Pair]) -> None:
    gone = _gone(doomed)
    for pair in doomed:
        for mapping, _key, _value in pair.around:
            mapping.value = [entry for entry in mapping.value if id(entry[0]) not in gone]


def _emptied(text: str, key: yaml.Node, value: yaml.Node) -> _Edit:
    """The mapping *value* replaced by ``{}``."""
    if isinstance(value, yaml.CollectionNode) and value.flow_style:
        return value.start_mark.index, value.end_mark.index, "{}"
    colon = text.index(":", key.end_mark.index) + 1
    comment = text[colon : _next_line(text, colon)].rstrip("\r\n")
    end = _line_after(text, _end(value))
    newline = "\r\n" if text[:end].endswith("\r\n") else "\n" if text[:end].endswith("\n") else ""
    return colon, end, f" {{}}{comment.rstrip()}{newline}"


def _cuts(text: str, node: yaml.MappingNode, doomed: Sequence[bool]) -> list[_Edit]:
    """One cut per run of *doomed* pairs of *node*."""
    spans = [
        (key.start_mark.index, max(key.end_mark.index, _end(value))) for key, value in node.value
    ]
    edits: list[_Edit] = []
    first = 0
    while first < len(spans):
        if not doomed[first]:
            first += 1
            continue
        last = first
        while last + 1 < len(spans) and doomed[last + 1]:
            last += 1
        follower = spans[last + 1][0] if last + 1 < len(spans) else None
        start = spans[first][0]
        # The first key of a list item stands behind the item's dash.
        behind_dash = bool(text[_line_start(text, start) : start].strip())
        if not node.flow_style and not behind_dash:
            edits.append(_line_cut(text, spans[first : last + 1], follower))
        elif follower is not None:
            edits.append((start, follower, ""))
        elif first:
            edits.append((spans[first - 1][1], spans[last][1], ""))
        first = last + 1
    return edits


def _end(node: yaml.Node, inside: tuple[int, ...] = ()) -> int:
    """Where *node*'s last character stands: PyYAML ends a block at the token after it.

    An alias to a block it stands in, one of those *inside* names by id, ends
    with its key.
    """
    if id(node) in inside:
        return int(node.start_mark.index)
    if isinstance(node, yaml.CollectionNode) and not node.flow_style and node.value:
        inside = (*inside, id(node))
        last = node.value[-1]
        if isinstance(last, tuple):
            return max(int(last[0].end_mark.index), _end(last[1], inside))
        return _end(last, inside)
    return int(node.end_mark.index)


def _line_cut(text: str, run: Sequence[tuple[int, int]], follower: int | None) -> _Edit:
    """The whole lines of a run of block pairs, with the comments that are theirs."""
    start = _line_start(text, run[0][0])
    column = run[0][0] - start
    end = _line_after(text, run[-1][1])
    while end < len(text) and _comment_column(text, end) > column:
        end = _next_line(text, end)
    # A comment over two keys may speak of the one that stays.
    if follower is None or _line_start(text, follower) != end:
        while start > 0:
            above = _line_start(text, start - 1)
            if _comment_column(text, above) != column or "──" in text[above:start]:
                break
            start = above
    return start, end, ""


def _comment_column(text: str, line: int) -> int:
    """The column of the comment that fills the line at *line*, ``-1`` for any other line."""
    content = text[line : _next_line(text, line)]
    stripped = content.lstrip(" ")
    return len(content) - len(stripped) if stripped.startswith("#") else -1


def _line_start(text: str, index: int) -> int:
    return text.rfind("\n", 0, index) + 1


def _next_line(text: str, index: int) -> int:
    newline = text.find("\n", index)
    return len(text) if newline < 0 else newline + 1


def _line_after(text: str, end: int) -> int:
    """The line after a value ending at *end*; a block scalar already ends at that line."""
    start = _line_start(text, end)
    return start if not text[start:end].strip() else _next_line(text, end)
