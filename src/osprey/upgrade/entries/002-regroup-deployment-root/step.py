"""Move the deployment root's sources to their format-2 paths and rewrite the paths that name them.

Moved: every row of the tables below that holds a file, whole when nothing
stands at its new path, else file by file. Rewritten: the path values of the
profile documents, each ``extends:`` value whose base or whose own file moves,
each ``machine:`` value whose tree moves, and the patterns of
``.dockerignore``. Deleted: the ``data:`` line, the ``data/README.md`` OSPREY
shipped, Finder files, and the canopy copies an older build left at the root.

Left untouched, for the by-hand entry that follows to name: a path that is, or
holds, another git repository; a file present at its old and its new path; a
relative link that would no longer reach its target; everything else in
``data/``; a ``data:`` value that names a link or no single directory of this
repository, or stands in a file that cannot be read; every value naming a path
that stays; and a file that cannot be read. The pipeline file is
never written.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import yaml

#: Each old path at the root and where it goes, relative to the deployment root.
_ROOT_MOVES = (
    ("rules", "agent/rules"),
    ("skills", "agent/skills"),
    ("agents", "agent/agents"),
    ("commands", "agent/commands"),
    ("output-styles", "agent/output-styles"),
    ("hooks", "agent/hooks"),
    ("web-terminal-context", "agent/context"),
    ("watchdogs", "agent/watchdogs"),
    ("data/code_review", "agent/code_review"),
    ("mcp_servers", "agent/mcp_servers"),
    ("services", "ops/services"),
    ("project", "ops/project"),
    ("scripts", "ops/scripts"),
    ("osprey.service", "ops/osprey.service"),
    ("ci-extra.yml", "ops/ci-extra.yml"),
    ("data/.runtime", "var/runtime"),
    ("data/bluesky_curve", "var/runtime/bluesky_curve"),
    ("data/bluesky_va_curve", "var/runtime/bluesky_va_curve"),
    ("data/bluesky_live_curve", "var/runtime/bluesky_live_curve"),
    ("data/bluesky_standin_curve", "var/runtime/bluesky_standin_curve"),
)

#: What the build rendered from the directory ``data:`` names, and where it goes.
_RENDERED_MOVES = (
    ("facility", "facility"),
    ("canopy/library", "web/canopy/library"),
    ("canopy/collections", "web/canopy/collections"),
    ("canopy/theme", "web/canopy/theme"),
    ("landing", "web/landing"),
)

#: Moved whole or not at all: a certificate set split over two directories is no set.
_RUNTIME = "var/runtime"

_DATA = "data"
_FINDER_FILE = ".DS_Store"

#: The entries of a format-2 root; a ``data:`` value at, above or below one
#: names no directory the rendered sources can be told apart in.
_LIVE = (
    "profile.yml",
    "providers.yml",
    "triggers.yml",
    "README.md",
    "CLAUDE.md",
    "CLAUDE.local.md",
    "facility",
    "web",
    "tiers",
    "users",
    "apps",
    "agent",
    "ops",
    "profiles",
    "var",
    "build",
    ".osprey",
    ".git",
    ".claude",
)

#: The profile keys whose values are paths relative to the deployment root;
#: ``*`` stands for any one key or list item. A key spelled with dots reads as
#: its nested spelling. The later lifecycle phases run in the rendered tree,
#: whose paths did not change, so only ``pre_build`` names root paths.
_PATH_KEYS = (
    "services.*.template",
    "config.code_review.prompt",
    "config.facility_knowledge.bundle_path",
    "config.modules.web_terminals.landing.notices.*",
    "config.services.optimizer.environments_dir",
    "config.services.bluesky.plan_dir",
    "config.services.qmd.models_dir",
    "config.web.panels.canopy.theme_file",
    "dispatch.triggers",
    "optimizer.environments_dir",
    "lifecycle.pre_build.*.cwd",
)

#: The comment `osprey init` wrote above the ``data:`` line; it goes with the line.
_DATA_COMMENT = """\
# --- Facility data tree ------------------------------------------------------
# Path (relative to this profile) of the data tree the build copies. `osprey
# init` materializes it from the preset's packaged tree and sets this key; a
# layer under tiers/ inherits it and resolves it against this
# profile's directory. Full replacement, not a fallback.
"""

_LAYER_DIRS = ("tiers", "personas", "profiles")  # retired-spelling
_STR_TAG = "tag:yaml.org,2002:str"
_MERGE_TAG = "tag:yaml.org,2002:merge"

#: The sha256 of each ``data/README.md`` OSPREY shipped as a file.
_SHIPPED_READMES = frozenset(
    {
        "4359e5deb4a2ff1fb3831a7fb0174d8b0efda4f2bbda8b53f5f802ed293e5e55",
        "23b51928f24bebc3fddd23df1c9e7a4cc62cd10bcb772ef5d4b18b4f23d1ec1c",
        "e617bd1a41b3ab5ad360e469151bc71088b7870f8de9683922b112d688404510",
        "efc60ba4e8e16949f84458517e9196ff1bb7d1d12f322285aafed5d0e2ca7f02",
        "6c3966eca0951444f1af328235a1a62976a5af92c8cd46a9f8d16cb2823b81a9",
        "1bd84dfdfbb8be5ff74b93d56580bb2882bf5a25cde5304597642f1156286e50",
    }
)

#: The canopy payload and wheels an older build staged at the root.
_CANOPY_PAYLOAD = "canopy_payload"
_CANOPY_WHEELS = ("canopy-", "pydmconverter-")

#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
#: What may state ``data:`` in a file no reader takes: the word outside a path and
#: a comment, a base named by an alias, or an escape, which may spell either.
_DATA_WORD = re.compile(
    r"""(?<![\w/-])data(?![\w/-])|(?<![\w./-])extends["']?\s*:[\s\[-]*\*|\\(?:[xuU]|\s*\n)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_IGNORE_LINE = re.compile(r"(?P<lead>\s*!?(?:\./|/)?)(?P<body>[^\s#]\S*?)(?P<tail>/?\s*)")


def plan(root: Path) -> dict[str, bytes | str | None]:
    """The moves, rewrites and deletes that bring *root* to format 2; ``{}`` when none is due."""
    root = Path(os.path.abspath(root))
    documents = _documents(root)
    keys = [
        value if _read(root, rel) is not None else None
        for rel, text in documents.items()
        for value in _data_values(text)
    ]
    anchor = _anchor(root, keys)
    table = list(_ROOT_MOVES)
    if anchor is not None:
        table += [(f"{anchor}/{old}", new) for old, new in _RENDERED_MOVES]

    moves, dropped, left = _place(root, table)
    changes: dict[str, bytes | str | None] = {new: old for old, new in moves}
    changes.update(dict.fromkeys(dropped))
    leftovers = _dissolve(root, anchor, table, changes, left)

    keep_line = anchor is None or (anchor != _DATA and leftovers)
    for rel, text in documents.items():
        bases = _moved_bases(root, rel, text, moves)
        machines = _moved_machines(root, text, table, left)
        edited = _edit_document(text, table, left, bases, machines, delete_data=not keep_line)
        if edited != text and _read(root, rel) is not None:
            target = _after(rel, moves)
            if target in changes:  # the file itself moves: write it there, delete it here
                changes[rel] = None
            changes[target] = edited.encode("utf-8")
    ignore = _read(root, ".dockerignore")
    if ignore is not None:
        edited = _edit_ignore(ignore, table, left)
        if edited != ignore:
            changes[".dockerignore"] = edited.encode("utf-8")

    if changes:
        changes.update(dict.fromkeys(_canopy(root)))
    return changes


# --- moves ---------------------------------------------------------------------


def _place(
    root: Path, table: list[tuple[str, str]]
) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """How each row of *table* moves.

    Returns:
        The ``(old, new)`` moves, no path of one inside a path of another; the
        Finder files to delete; and the old paths that stay.
    """
    left: list[str] = []
    active = []
    for old, new in table:
        if not _lexists(root / old):
            continue
        if not _reachable(root, old) or not _reachable(root, new) or _holds_git(root / old):
            left.append(old)
        elif _holds_content(root / old) or not (root / old).is_dir():
            active.append((old, new))

    whole: list[tuple[str, str]] = []
    files: list[tuple[str, str]] = []
    dropped: list[str] = []
    for old, new in active:
        nested = any(other != new and other.startswith(f"{new}/") for _, other in active)
        inner = _leaves(root / old)
        stuck = any(_loose_link(root / old, name) for name in inner)
        if not nested and not stuck and not _lexists(root / new):
            whole.append((old, new))
            continue
        for name in inner:
            source = f"{old}/{name}" if name else old
            if name.rpartition("/")[2] == _FINDER_FILE:
                dropped.append(source)
            elif _loose_link(root / old, name):
                left.append(source)
            else:
                files.append((source, f"{new}/{name}" if name else new))

    # Two files for one place, a file where a directory is needed, a file that is there.
    targets = Counter(new for _, new in (*whole, *files))
    directories = {parent for new in targets for parent in _parents(new)}
    moves = list(whole)
    for old, new in files:
        taken = (
            targets[new] > 1
            or new in directories
            or any(parent in targets for parent in _parents(new))
            or _lexists(root / new)
            or not _reachable(root, new)
        )
        if taken:
            left.append(old)
        else:
            moves.append((old, new))
    split = [old for old, new in table if new == _RUNTIME or new.startswith(f"{_RUNTIME}/")]
    if any(_inside(path, old) for path in left for old in split):
        left += [old for old, _ in moves if any(_inside(old, row) for row in split)]
        moves = [move for move in moves if move[0] not in left]
        dropped = [path for path in dropped if not any(_inside(path, row) for row in split)]
    return moves, dropped, left


def _inside(path: str, directory: str) -> bool:
    """Whether *path* is *directory* or lies below it."""
    return path == directory or path.startswith(f"{directory}/")


def _parents(rel: str) -> list[str]:
    """Every directory above *rel*, relative to the root."""
    parts = rel.split("/")
    return ["/".join(parts[:depth]) for depth in range(1, len(parts))]


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _reachable(root: Path, rel: str) -> bool:
    """Whether every directory above *rel* is, or can become, one of this repository."""
    parent = root
    for part in rel.split("/")[:-1]:
        parent = parent / part
        if not _lexists(parent):
            return True
        if parent.is_symlink() or not parent.is_dir() or _lexists(parent / ".git"):
            return False
    return True


def _holds_git(path: Path) -> bool:
    if path.is_symlink() or not path.is_dir():
        return False
    return any(".git" in subdirs or ".git" in names for _, subdirs, names in os.walk(path))


def _holds_content(path: Path) -> bool:
    """Whether *path* is a directory holding a file or link other than a Finder file."""
    return path.is_dir() and any(name.rpartition("/")[2] != _FINDER_FILE for name in _leaves(path))


def _leaves(path: Path) -> list[str]:
    """Every file and link below *path*, relative to it; ``[""]`` when it is one itself."""
    if path.is_symlink() or not path.is_dir():
        return [""]
    found = []
    for directory, subdirs, names in os.walk(path):
        here = Path(directory)
        links = [name for name in subdirs if (here / name).is_symlink()]
        found += [(here / name).relative_to(path).as_posix() for name in (*links, *names)]
    return sorted(found)


def _loose_link(source: Path, name: str) -> bool:
    """Whether the link *name* below *source* is relative and reaches outside *source*."""
    link = source / name if name else source
    if not link.is_symlink():
        return False
    target = os.readlink(link)
    if os.path.isabs(target):
        return False
    if not name:
        return True
    reached = os.path.normpath(os.path.join(os.path.dirname(name), target))
    return reached == ".." or reached.startswith("../")


def _dissolve(
    root: Path,
    anchor: str | None,
    table: list[tuple[str, str]],
    changes: dict[str, bytes | str | None],
    left: list[str],
) -> bool:
    """Add what goes with ``data/`` and the anchor to *changes*; whether the anchor still holds content.

    The shipped README always goes. Finder files go only along with a change.
    """
    olds = [old for old, _ in table]
    held = False
    finders: list[str] = []
    for container in dict.fromkeys((_DATA, anchor or _DATA)):
        directory = root / container
        if (
            not _reachable(root, f"{container}/x")
            or directory.is_symlink()
            or not directory.is_dir()
        ):
            continue
        for name in _leaves(directory):
            rel = f"{container}/{name}"
            if any(_inside(rel, old) for old in olds):
                held = held or (container == anchor and any(_inside(rel, path) for path in left))
                continue
            if not _reachable(root, rel):
                held = held or container == anchor
            elif name.rpartition("/")[2] == _FINDER_FILE:
                finders.append(rel)
            elif rel == f"{_DATA}/README.md" and _shipped(directory / name):
                changes[rel] = None
            else:
                held = held or container == anchor
    if changes:
        changes.update(dict.fromkeys(finders))
    # A row holding nothing but Finder files holds no source to move, only files to delete.
    changes.update(
        (f"{old}/{name}", None)
        for old, _ in table
        if old not in left
        and _reachable(root, old)
        and (root / old).is_dir()
        and not (root / old).is_symlink()
        and not _holds_content(root / old)
        for name in _leaves(root / old)
    )
    return held


def _shipped(file: Path) -> bool:
    if file.is_symlink():
        return False
    try:
        return hashlib.sha256(file.read_bytes()).hexdigest() in _SHIPPED_READMES
    except OSError:
        return False


def _canopy(root: Path) -> list[str]:
    """The canopy payload's files and the two canopy wheels at the root."""
    found = []
    payload = root / _CANOPY_PAYLOAD
    if _lexists(payload) and not _holds_git(payload):
        found = [f"{_CANOPY_PAYLOAD}/{name}" if name else payload.name for name in _leaves(payload)]
    return found + sorted(
        item.name
        for item in root.iterdir()
        if item.is_file() and item.name.endswith(".whl") and item.name.startswith(_CANOPY_WHEELS)
    )


# --- profile documents -----------------------------------------------------------


def _documents(root: Path) -> dict[str, str]:
    """The text of ``profile.yml``, its in-repository bases, and each layer and variant file.

    A file that is not UTF-8 text stands without the bytes that are not.
    """
    found: dict[str, str] = {}
    waiting = ["profile.yml"]
    for dirname in _LAYER_DIRS:
        directory = root / dirname
        if directory.is_dir():
            waiting += sorted(
                f"{dirname}/{item.name}"
                for item in directory.iterdir()
                if item.suffix in (".yml", ".yaml") and not item.name.startswith(".")
            )
    while waiting:
        rel = waiting.pop(0)
        if rel in found:
            continue
        text = _read(root, rel, errors="ignore")
        if text is None:
            continue
        found[rel] = text
        for base in _bases(text):
            for anchor in _anchors(rel):
                path = os.path.normpath(os.path.join(anchor, base))
                if not os.path.isabs(path) and not path.startswith(".."):
                    waiting.append(Path(path).as_posix())
    return found


def _anchors(rel: str) -> list[str]:
    """The directories an ``extends`` of the document *rel* is looked up from.

    A build lays a variant over ``profile.yml`` before it follows ``extends``, so
    a variant names its base from the root.
    """
    here = os.path.dirname(rel)
    return ["", here] if here == "profiles" else [here]


def _moved_bases(root: Path, rel: str, text: str, moves: list[tuple[str, str]]) -> dict[str, str]:
    """Each relative ``extends`` value of *rel* that *moves* leave pointing elsewhere, with its new one."""
    found: dict[str, str] = {}
    for base in _bases(text):
        for anchor in () if os.path.isabs(base) else _anchors(rel):
            target = os.path.normpath(os.path.join(anchor, base))
            if not (root / target).is_file():
                continue
            here = anchor == os.path.dirname(rel)
            start = os.path.dirname(_after(rel, moves)) if here else anchor
            new = Path(os.path.relpath(root / _after(target, moves), root / start)).as_posix()
            if new != os.path.normpath(base):
                found[base] = ("./" if base.startswith("./") and new[0] != "." else "") + new
            break
    return found


def _moved_machines(
    root: Path, text: str, table: list[tuple[str, str]], left: list[str]
) -> dict[str, str]:
    """The ``machine`` value of *text* with its new path, when the tree it names moves whole.

    A value naming nothing here is kept: the tree may stand at that path on
    another host.
    """
    tree = _compose(text)
    found: dict[str, str] = {}
    for node in _named_nodes(tree, "machine") if tree is not None else ():
        prefix = "./" if node.value.startswith("./") else ""
        bare = node.value[len(prefix) :]
        moved = _moved(bare, table, left)
        if (
            moved is not None
            and os.path.normpath(bare) == bare.rstrip("/")
            and _holds_content(root / bare)
        ):
            found[node.value] = prefix + moved
    return found


def _read(root: Path, rel: str, errors: str = "strict") -> str | None:
    """The text of the file *rel* when this repository owns it and it can be read."""
    path = root / rel
    if not _reachable(root, rel) or path.is_symlink() or not path.is_file():
        return None
    try:
        text = path.read_bytes().decode("utf-8", errors=errors)
    except (OSError, UnicodeDecodeError):
        return None
    # Another encoding of plain letters has a NUL beside each, which no YAML holds.
    if errors == "strict":
        return text if "\0" not in text else None
    return text.replace("\0", "")


def _compose(text: str) -> yaml.MappingNode | None:
    try:
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, ValueError, OverflowError):
        return None
    return tree if isinstance(tree, yaml.MappingNode) else None


def _bases(text: str) -> list[str]:
    tree = _compose(text)
    if tree is not None:
        return [node.value for node in _named_nodes(tree, "extends")]
    return [base.strip() for base in _EXTENDS.findall(text) if base]


def _named_nodes(tree: yaml.MappingNode, name: str) -> list[yaml.ScalarNode]:
    """The scalar, or each scalar of the list, the document's top-level key *name* holds."""
    for key, value in tree.value:
        if isinstance(key, yaml.ScalarNode) and key.value == name:
            items = value.value if isinstance(value, yaml.SequenceNode) else [value]
            return [item for item in items if isinstance(item, yaml.ScalarNode)]
    return []


def _data_nodes(tree: yaml.MappingNode) -> list[tuple[yaml.Node, yaml.Node]]:
    return [
        (key, value)
        for key, value in tree.value
        if isinstance(key, yaml.ScalarNode) and key.value == _DATA
    ]


def _data_values(text: str) -> list[str | None]:
    """What each top-level ``data:`` of a document holds; ``None`` for anything but a string.

    ``None`` too for a document that is not valid YAML and may state one.
    """
    tree = _compose(text)
    if tree is None:
        return [None] if _DATA_WORD.search(_COMMENT.sub(r"\1", text)) else []
    return [
        value.value if isinstance(value, yaml.ScalarNode) and value.tag == _STR_TAG else None
        for _, value in _data_nodes(tree)
    ]


def _anchor(root: Path, values: list[str | None]) -> str | None:
    """The one directory the rendered sources lie in, or ``None`` when it cannot be told."""
    named = {_within(root, value) for value in values} or {_DATA}
    if len(named) != 1:
        return None
    [anchor] = named
    if not anchor or not _reachable(root, f"{anchor}/x"):
        return None
    if anchor == _DATA:
        return _DATA
    taken = [*_LIVE, _DATA, *(old for old, _ in _ROOT_MOVES)]
    if any(_inside(anchor, path) or _inside(path, anchor) for path in taken):
        return None
    return anchor


def _within(root: Path, value: str | None) -> str | None:
    """*value* as a path relative to *root* (``""`` for the root), or ``None`` outside it."""
    if value is None or not value.strip():
        return None
    for base in (root, root.resolve()):
        relative = os.path.relpath(os.path.join(base, value.strip()), base)
        if relative != ".." and not relative.startswith("../"):
            return "" if relative == "." else Path(relative).as_posix()
    return None


def _scalars(
    node: yaml.Node, path: tuple[str, ...] = (), inside: tuple[int, ...] = ()
) -> Iterator[tuple[tuple[str, ...], yaml.ScalarNode]]:
    """Every string under *node* with its key path, ``*`` for a list item.

    A block that holds itself, one of those *inside* names by id, adds nothing.
    """
    if id(node) in inside:
        return
    inside = (*inside, id(node))
    if isinstance(node, yaml.MappingNode):
        for key, value in _merged(node):
            if isinstance(key, yaml.ScalarNode):
                yield from _scalars(value, (*path, *key.value.split(".")), inside)
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            yield from _scalars(item, (*path, "*"), inside)
    elif isinstance(node, yaml.ScalarNode) and node.tag == _STR_TAG:
        yield path, node


def _merged(block: yaml.Node, inside: tuple[int, ...] = ()) -> list[tuple[yaml.Node, yaml.Node]]:
    """The pairs *block* states, then those a merge (``<<``) brings in that it does not state.

    A block that merges itself, one of those *inside* names by id, adds nothing.
    """
    if id(block) in inside or not isinstance(block, yaml.MappingNode):
        return []
    pairs = [(key, value) for key, value in block.value if key.tag != _MERGE_TAG]
    stated = {str(key.value) for key, _value in pairs}
    for key, value in block.value:
        if key.tag != _MERGE_TAG:
            continue
        for merged in value.value if isinstance(value, yaml.SequenceNode) else [value]:
            for pair in _merged(merged, (*inside, id(block))):
                if str(pair[0].value) not in stated:
                    stated.add(str(pair[0].value))
                    pairs.append(pair)
    return pairs


def _holds_path(path: tuple[str, ...]) -> bool:
    return any(
        len(parts) == len(path)
        and all(want in ("*", got) for want, got in zip(parts, path, strict=True))
        for parts in (pattern.split(".") for pattern in _PATH_KEYS)
    )


def _edit_document(
    text: str,
    table: list[tuple[str, str]],
    left: list[str],
    bases: dict[str, str],
    machines: dict[str, str],
    *,
    delete_data: bool,
) -> str:
    """*text* with each path value, base and machine naming its new path.

    When asked, its ``data:`` line goes too.
    """
    tree = _compose(text)
    if tree is None:
        return text
    edits: dict[tuple[int, int], str] = {}
    for path, node in _scalars(tree):
        if not _holds_path(path):
            continue
        value = node.value
        prefix = "./" if value.startswith("./") else ""
        moved = _moved(value[len(prefix) :], table, left)
        start, end = node.start_mark, node.end_mark
        written = text[start.index : end.index]
        if moved is not None and start.line == end.line and value in written:
            edits[(start.index, end.index)] = written.replace(value, prefix + moved, 1)
    for name, respelled in (("extends", bases), ("machine", machines)):
        for node in _named_nodes(tree, name):
            start, end = node.start_mark, node.end_mark
            written = text[start.index : end.index]
            new = respelled.get(node.value)
            # An anchored value is read elsewhere too, where it may mean something else.
            if new is not None and start.line == end.line and not written.startswith("&"):
                edits[(start.index, end.index)] = written.replace(node.value, new, 1)
    for key, value in _data_nodes(tree) if delete_data else ():
        start, end = key.start_mark, value.end_mark
        if start.column == 0 and start.line == end.line:
            stop = text.find("\n", end.index)
            begin, finish = start.index, len(text) if stop < 0 else stop + 1
            if text.endswith(_DATA_COMMENT, 0, begin):
                begin -= len(_DATA_COMMENT)
                if text.endswith("\n\n", 0, begin) and text.startswith("\n", finish):
                    finish += 1  # one blank line stays where the section was
            edits[(begin, finish)] = ""
    edited = text
    for (begin, finish), new in sorted(edits.items(), reverse=True):
        edited = edited[:begin] + new + edited[finish:]
    return edited if _parses(edited) else text


def _parses(text: str) -> bool:
    try:
        yaml.compose(text, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, ValueError, OverflowError):
        return False
    return True


def _moved(path: str, table: list[tuple[str, str]], left: list[str]) -> str | None:
    """Where *path* goes, or ``None`` when no row moves it or part of it stays."""
    bare = path.rstrip("/")
    if any(_inside(bare, stays) or _inside(stays, bare) for stays in left):
        return None
    rows = [row for row in table if _inside(bare, row[0])]
    if not rows:
        return None
    old, new = max(rows, key=lambda row: len(row[0]))
    return new + path[len(old) :]


def _after(rel: str, moves: list[tuple[str, str]]) -> str:
    """Where the file *rel* lies once *moves* are made."""
    return next((new + rel[len(old) :] for old, new in moves if _inside(rel, old)), rel)


def _edit_ignore(text: str, table: list[tuple[str, str]], left: list[str]) -> str:
    """*text* with each ``.dockerignore`` pattern anchored on an old path naming the new one."""
    lines = text.split("\n")
    for number, line in enumerate(lines):
        match = _IGNORE_LINE.fullmatch(line)
        moved = _moved(match["body"], table, left) if match is not None else None
        if match is not None and moved is not None:
            lines[number] = match["lead"] + moved + match["tail"]
    return "\n".join(lines)
