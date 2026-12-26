"""Every retired roster key in a profile document, and every key a login file may not hold.

One sentence per place, whatever the reason it was left: a key beside its
successor, a key a ``<<`` merges in, a field of the ``personas`` catalog, a file
reached through a link or in another repository, or a file that is not valid YAML.
A login file may not take anything away from the deployment, nor say how the
login is attached to it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import yaml

_PROFILE = "profile.yml"
_TIERS = "tiers"
_VARIANTS = "profiles"
_LAYER_DIRS = (_TIERS, _VARIANTS)
#: The directories a catalog entry's ``build_profile`` can name: today's and the retired one.
_LOGIN_DIRS = (_TIERS, "personas")
_YAML_SUFFIXES = (".yml", ".yaml")
_MERGE_TAG = "tag:yaml.org,2002:merge"

_ROSTER = ("config", "modules", "web_terminals")
_USERS = (*_ROSTER, "users")
_CATALOG = (*_ROSTER, "personas")
_ANY = "*"
#: Each renamed key: its path and its new last segment.
_RENAMED = (
    ((*_ROSTER, "default_persona"), "default_tier"),
    ((*_ROSTER, "authorization", "roles", _ANY, "persona"), "tier"),
)
_USER_OLD, _USER_NEW = "persona", "tier"
_DERIVED = frozenset({"build_profile", "project", "project_path"})
_CARRIED = frozenset({"extra_mounts", "seed_base", "image"})

_CONFIG = "config"
#: The key that takes entries out of the lists of the deployment.
_EXCLUDE = "exclude"
#: How a login is attached to its deployment, which the build sets: the
#: top-level keys, and the path below ``config:``.
_ATTACHMENT = ("deploy_services", "services")
_OWN_TERMINALS = ("modules", "web_terminals", "enabled")

#: A key a login file may not hold, in a file that cannot be read as YAML.
_REFUSED_WORD = re.compile(
    r"(?<![\w./-])(?:exclude|deploy_services|services)[\"']?\s*:"
    r"|\bweb_terminals\b[\s\S]*\benabled[\"']?\s*:|\benabled[\"']?\s*:[\s\S]*\bweb_terminals\b"
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")

#: A retired key in a file that cannot be read as YAML.
_WORD = re.compile(r"(?<![\w/-])(?:default_persona|personas?)[\"']?\s*[:.]")

#: The base a file that cannot be read as YAML names.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)

#: A pair of a document: its key, its value and its whole path.
_Pair = tuple[yaml.ScalarNode, yaml.Node, tuple[str, ...]]


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    left: list[str] = []
    for path in _profile_files(root):
        left.extend(_places(path, root))
    return left


def _places(path: Path, root: Path) -> list[str]:
    text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    rel = path.relative_to(root).as_posix()
    try:
        document = _tree(text, *(target for target, _new in _RENAMED), _USERS, (*_CATALOG, _ANY), (_ANY, _ANY))
    except (yaml.YAMLError, ValueError, OverflowError) as fault:
        code = _COMMENT.sub(r"\1", text)
        if _WORD.search(code):
            return [
                f"`{rel}` {_why(fault)} and uses a retired roster key: "
                "repair it and write `tier` or `default_tier`."
            ]
        if _is_login(path, root) and _REFUSED_WORD.search(code):
            return [
                f"`{rel}` {_why(fault)} and seems to state a key a login file may not: "
                "repair it, then run the upgrade again."
            ]
        return []
    found = _roster(document, root)
    if _is_login(path, root):
        found.extend(_refused(document))
    return [f"`{rel}` line {line} {sentence}" for line, sentence in sorted(set(found))]


# ── The roster ───────────────────────────────────────────────────────────────


def _roster(document: yaml.Node | None, root: Path) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for target, new in _RENAMED:
        beside = {path[:-1] for _key, _value, path in _exactly(document, (*target[:-1], new))}
        for key, _value, path in _exactly(document, target):
            found.append(_renaming(key, ".".join(path[1:]), new, path[:-1] in beside))
    for _key, users, _path in _exactly(document, _USERS):
        for user in users.value if isinstance(users, yaml.SequenceNode) else ():
            if not isinstance(user, yaml.MappingNode):
                continue
            pairs = list(_pairs(user))
            stated = {key.value: value for key, value in reversed(pairs)}
            named = stated.get("name")
            who = f" for user `{named.value}`" if isinstance(named, yaml.ScalarNode) else ""
            found.extend(
                _renaming(key, f"users[].{_USER_OLD}", _USER_NEW, _USER_NEW in stated, who)
                for key, _value in pairs
                if key.value == _USER_OLD
            )
    for pair in _spelled(document, _CATALOG):
        found.extend(_catalog(root, *pair))
    return found


def _line(node: yaml.Node) -> int:
    return int(node.start_mark.line) + 1


def _renaming(key: yaml.Node, shown: str, new: str, both: bool, who: str = "") -> tuple[int, str]:
    old = shown.rpartition(".")[2]
    if both:
        return _line(key), f"states both `{shown}` and `{new}`{who}: keep one value, as `{new}`."
    return _line(key), f"states `{shown}`{who}: rename `{old}` to `{new}`."


# ── The catalog ──────────────────────────────────────────────────────────────


def _catalog(
    root: Path, key: yaml.ScalarNode, value: yaml.Node, path: tuple[str, ...]
) -> list[tuple[int, str]]:
    """One sentence per field that says something, or one for the whole catalog."""
    found = [
        (_line(field), sentence)
        for field, stated, rel in _leaves(key, value, path[len(_CATALOG) :])
        if (sentence := _field(root, rel, stated)) is not None
    ]
    whole = "states the retired catalog `modules.web_terminals.personas`: delete it."
    return found or [(_line(key), whole)]


def _leaves(key: yaml.ScalarNode, value: yaml.Node, rel: tuple[str, ...]) -> Iterator[_Pair]:
    if len(rel) >= 2 or not isinstance(value, yaml.MappingNode):
        yield key, value, rel
        return
    for inner, stated in _pairs(value):
        yield from _leaves(inner, stated, (*rel, *inner.value.split(".")))


def _field(root: Path, rel: tuple[str, ...], value: yaml.Node) -> str | None:
    if len(rel) < 2:
        return None
    name, knob = rel[0], ".".join(rel[1:])
    stated = f"states `personas.{name}.{knob}`"
    login = f"{_TIERS}/{name}.yml"
    if knob in _CARRIED and knob in _top_keys(root / login):
        return f"{stated}, and `{login}` states its own `{knob}`: delete it here."
    if knob in _CARRIED:
        return f"{stated}: set `{knob}` at the top of `{login}` and delete it here."
    if knob == "landing_group":
        return (
            f"{stated}: group the cards under `modules.web_terminals.landing.groups` "
            "and delete it here."
        )
    if knob == "build_profile" and _login_of(value) != name:
        return (
            f"{stated}, which is not `{login}`: rename that login file or point "
            f"the users of `{name}` to it, then delete this line."
        )
    return None if knob in _DERIVED else f"{stated}, which nothing reads: delete it."


def _top_keys(login: Path) -> set[str]:
    try:
        document = yaml.compose(login.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, ValueError, OverflowError):
        return set()
    return {key.value for key, _value in _pairs(document)}


def _login_of(build_profile: yaml.Node) -> str | None:
    if not isinstance(build_profile, yaml.ScalarNode):
        return None
    path = PurePosixPath(os.path.normpath(build_profile.value))
    if path.parent.as_posix() in _LOGIN_DIRS and path.suffix == ".yml":
        return path.stem
    return None


# ── What a login file may not hold ───────────────────────────────────────────


def _is_login(path: Path, root: Path) -> bool:
    """Whether the build reads *path* as a login file."""
    return path.parent == root / _TIERS and path.suffix == ".yml" and not path.name.startswith(".")


def _refused(document: yaml.Node | None) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for key, value in _pairs(document):
        if key.value == _EXCLUDE:
            found.append(
                (
                    _line(key),
                    f"states `{_EXCLUDE}`, but a login cannot take anything away from the "
                    "deployment: keep the entries out as the guide shows, then delete it.",
                )
            )
        elif key.value in _ATTACHMENT:
            found.append(_attached(key, key.value))
        elif key.value == _CONFIG:
            found.extend(
                _attached(inner, ".".join(path))
                for inner, _value, path in _exactly(value, _OWN_TERMINALS)
            )
    return found


def _attached(key: yaml.Node, shown: str) -> tuple[int, str]:
    return _line(key), (
        f"states `{shown}`, which the build sets for every login: "
        f"delete it here and leave `{_PROFILE}` as it is."
    )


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
        for key, value in _pairs(document)
        if key.value == "extends"
        for base in (value.value if isinstance(value, yaml.SequenceNode) else (value,))
        if isinstance(base, yaml.ScalarNode)
    ]


# ── Keys, however they are spelled ───────────────────────────────────────────


def _exactly(document: yaml.Node | None, target: tuple[str, ...]) -> list[_Pair]:
    return [pair for pair in _spelled(document, target) if len(pair[2]) == len(target)]


def _spelled(
    node: yaml.Node | None, target: tuple[str, ...], prefix: tuple[str, ...] = ()
) -> Iterator[_Pair]:
    """Every pair under *node* stating *target* or a key below it.

    A key may hold one segment of the path or several, dotted; ``*`` in
    *target* stands for any one segment, and a merged (``<<``) mapping counts
    where it is merged.
    """
    for key, value in _pairs(node):
        path = (*prefix, *key.value.split("."))
        if not all(want in (_ANY, have) for want, have in zip(target, path, strict=False)):
            continue
        if len(path) >= len(target):
            yield key, value, path
        else:
            yield from _spelled(value, target, path)


class _Listed(yaml.YAMLError):
    """A list stands where a document has a block."""


def _tree(text: str, *targets: tuple[str, ...]) -> yaml.Node | None:
    """The nodes of *text*; raises when it does not parse, or a list hides one of *targets*."""
    tree = yaml.compose(text, Loader=yaml.SafeLoader)
    if any(_lists_a_block(tree, target) for target in targets):
        raise _Listed("holds a list where a block belongs")
    return tree


def _why(fault: Exception) -> str:
    return str(fault) if isinstance(fault, _Listed) else "is not valid YAML"


def _lists_a_block(
    node: yaml.Node | None, target: tuple[str, ...], prefix: tuple[str, ...] = ()
) -> bool:
    """Whether a list stands in place of a block of *node* on the way to *target*."""
    if isinstance(node, yaml.SequenceNode):
        return bool(node.value)
    below = [((*prefix, *key.value.split(".")), value) for key, value in _pairs(node)]
    return any(
        _lists_a_block(value, target, path)
        for path, value in below
        if len(path) < len(target) and target[: len(path)] == path
    )


def _pairs(
    node: yaml.Node | None, inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The pairs of a mapping: its own, then those a ``<<`` merges in, overridden ones too."""
    if not isinstance(node, yaml.MappingNode) or id(node) in inside:
        return
    pairs = [(key, value) for key, value in node.value if isinstance(key, yaml.ScalarNode)]
    yield from ((key, value) for key, value in pairs if key.tag != _MERGE_TAG)
    for key, value in pairs:
        if key.tag == _MERGE_TAG:
            for source in value.value if isinstance(value, yaml.SequenceNode) else (value,):
                yield from _pairs(source, (*inside, id(node)))
