"""Move a facility tree's files to their format-2 paths and rewrite the authored deck paths.

Moved: every row of the table below that holds a source, whole when nothing
stands at its new path, else file by file. A source is a file whose name, and
every directory name between it and the row's path, does not start with ``.``;
hidden files travel with the sources beside them. Rewritten: each top-level
model's ``deck:`` value under the old decks directory.

Left untouched, for the by-hand entry that follows to name: a path that is, or
holds, another git repository; a file present at its old and its new path; a
relative link that would no longer reach its target; and a ``deck:`` value
naming a deck that stays.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import yaml

#: Each old path of the regroup and where it goes, relative to the facility root.
_MOVES = (
    ("classes.yaml", "vocabulary/classes.yaml"),
    ("signals.yaml", "vocabulary/signals.yaml"),
    ("models.yaml", "simulation/models.yaml"),
    ("seeds.yaml", "simulation/seeds.yaml"),
    ("decks", "simulation/decks"),
    ("measurement", "simulation/measurement"),
    ("scenarios", "simulation/scenarios"),
    ("fixes.yaml", "provenance/fixes.yaml"),
    ("documents.yaml", "provenance/documents.yaml"),
    ("policy.yaml", "provenance/policy.yaml"),
    ("benchmarks/cross_paradigm/queries", "benchmarks/channel_finder"),
)

_OLD_MODELS = "models.yaml"
_NEW_MODELS = "simulation/models.yaml"
_OLD_DECKS = "decks/"
_NEW_DECKS = "simulation/decks/"
_FINDER_FILE = ".DS_Store"
_STR_TAG = "tag:yaml.org,2002:str"
_MERGE_TAG = "tag:yaml.org,2002:merge"


def plan(root: Path) -> dict[str, bytes | str | None]:
    """The moves and rewrites that bring the tree at *root* to format 2; ``{}`` when none is due."""
    root = Path(os.path.abspath(root))
    moves, dropped, left = _place(root, _MOVES)
    changes: dict[str, bytes | str | None] = {new: old for old, new in moves}
    changes.update(dict.fromkeys(dropped))

    moving = (_OLD_MODELS, _NEW_MODELS) in moves
    models = _OLD_MODELS if moving else _NEW_MODELS
    text = _read(root, models)
    if text is not None:
        edited = _edit_decks(text, left)
        if edited != text:
            changes[_NEW_MODELS] = edited.encode("utf-8")
            if moving:  # a path is moved or written, never both
                changes[_OLD_MODELS] = None
    return changes


def _edit_decks(text: str, left: list[str]) -> str:
    """*text* with each top-level model's ``deck:`` naming its deck's new path."""
    try:
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, ValueError, OverflowError):
        return text
    spans: dict[tuple[int, int], str] = {}
    for model in tree.value if isinstance(tree, yaml.SequenceNode) else ():
        for key, value in _pairs(model):
            if not (isinstance(key, yaml.ScalarNode) and key.value == "deck"):
                continue
            if not (isinstance(value, yaml.ScalarNode) and value.tag == _STR_TAG):
                continue
            deck = value.value
            if not deck.startswith(_OLD_DECKS) or any(_inside(deck, stays) for stays in left):
                continue
            begin, end = value.start_mark.index, value.end_mark.index
            if deck in text[begin:end]:
                new = _NEW_DECKS + deck[len(_OLD_DECKS) :]
                spans[(begin, end)] = text[begin:end].replace(deck, new, 1)
    for (begin, end), new in sorted(spans.items(), reverse=True):
        text = text[:begin] + new + text[end:]
    return text


def _pairs(block: yaml.Node, inside: tuple[int, ...] = ()) -> list[tuple[yaml.Node, yaml.Node]]:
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
            for pair in _pairs(merged, (*inside, id(block))):
                if str(pair[0].value) not in stated:
                    stated.add(str(pair[0].value))
                    pairs.append(pair)
    return pairs


def _place(
    root: Path, table: tuple[tuple[str, str], ...]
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
        elif _holds_a_source(root / old):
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


def _holds_a_source(path: Path) -> bool:
    """Whether *path* is a file, or a directory holding one no hidden name leads to."""
    if path.is_symlink() or not path.is_dir():
        return path.exists()
    return any(
        not any(part.startswith(".") for part in name.split("/")) and (path / name).exists()
        for name in _leaves(path)
    )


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


def _read(root: Path, rel: str) -> str | None:
    """The text of the file *rel* when this repository owns it and it can be read."""
    path = root / rel
    if not _reachable(root, rel) or path.is_symlink() or not path.is_file():
        return None
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
