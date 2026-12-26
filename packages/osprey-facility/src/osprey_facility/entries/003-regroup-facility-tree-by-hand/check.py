"""What a facility tree still holds in the layout before facility format 2.

Named: each old path of the regroup that still holds a source, and each
authored ``deck:`` value under the old decks directory, one in a models file
that cannot be read or has another shape included. A source is a file
whose name, and every directory name between it and the old path, does not
start with ``.``. Later entries rename some format-2 paths again and check
their own.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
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

#: Where the authored models lie, the file the build reads first.
_MODELS = ("simulation/models.yaml", "models.yaml")
_OLD_DECKS = "decks/"
_NEW_DECKS = "simulation/decks/"
#: An old deck value in a models file that cannot be read.
_MENTION = re.compile(r"(?<![\w./-])decks/")
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_FINDER_FILE = ".DS_Store"
_STR_TAG = "tag:yaml.org,2002:str"
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    """One sentence per old path still holding a source, then per old ``deck:`` value."""
    root = Path(os.path.abspath(root))
    left = [said for old, new in _MOVES for said in _stuck(root, old, new, _holds_a_source)]
    left += [
        f"`{models}` line {line} names the deck `{deck}`; "
        f"change it to `{_NEW_DECKS}{deck[len(_OLD_DECKS) :]}`"
        for models in _MODELS
        for line, deck in _old_decks(root / models)
    ]
    left += [
        f"`{models}` cannot be read as a list of models and names a deck under `{_OLD_DECKS}`; "
        f"correct the file, and write the deck under `{_NEW_DECKS}`"
        for models in _MODELS
        if _hides_a_deck(root / models)
    ]
    return left


def _stuck(root: Path, old: str, new: str, counts: Callable[[Path], bool]) -> list[str]:
    """One sentence per thing keeping *old* from *new*; empty when *old* holds nothing to move."""
    source, target = root / old, root / new
    if not counts(source):
        return []
    git = _git_at(root, old) or _git_below(root, old) or _git_at(root, f"{new}/x")
    if git is not None:
        return [
            f"`{old}` is still at its old path and `{git}` is another git repository; "
            f"move it to `{new}` yourself, with `git mv` when it is a submodule"
        ]
    if source.is_symlink() or not source.is_dir() or not _lexists(target):
        return [_still(source, old, new) if not _lexists(target) else _both(old, new)]
    if target.is_symlink() or not target.is_dir():
        return [_both(old, new)]
    return [
        _both(f"{old}/{name}", f"{new}/{name}")
        if _lexists(target / name)
        else _still(source / name, f"{old}/{name}", f"{new}/{name}")
        for name in _leaves(source)
        if name.rpartition("/")[2] != _FINDER_FILE
    ]


def _still(source: Path, old: str, new: str) -> str:
    said = f"`{old}` is still at its old path; move it to `{new}`"
    if source.is_symlink():
        said += f" and point the link at what `{os.readlink(source)}` names from `{old}`"
    return said


def _both(old: str, new: str) -> str:
    return f"`{old}` and `{new}` both exist; keep the one you mean at `{new}` and delete `{old}`"


def _git_at(root: Path, rel: str) -> str | None:
    """The other git repository *rel* lies in, if any."""
    parts = rel.split("/")
    above = ("/".join(parts[:depth]) for depth in range(1, len(parts)))
    return next((path for path in above if _lexists(root / path / ".git")), None)


def _git_below(root: Path, rel: str) -> str | None:
    """The first other git repository at or below *rel*, if any."""
    if (root / rel).is_symlink():
        return None
    for directory, subdirs, names in os.walk(root / rel):
        if ".git" in subdirs or ".git" in names:
            return Path(directory).relative_to(root).as_posix()
        subdirs.sort()
    return None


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


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)


def _old_decks(models: Path) -> list[tuple[int, str]]:
    """Each top-level model's ``deck:`` value under the old decks directory, with its line.

    A file that is not a YAML sequence holds none.
    """
    try:
        tree = yaml.compose(models.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
    except (OSError, yaml.YAMLError, ValueError, OverflowError):
        return []
    found = {  # a deck merged in twice is met twice
        value.start_mark.index: (value.start_mark.line + 1, value.value)
        for value in _deck_values(tree)
        if value.value.startswith(_OLD_DECKS)
    }
    return list(found.values())


def _deck_values(tree: yaml.Node | None) -> list[yaml.ScalarNode]:
    """The text each top-level model of a models file states under ``deck``."""
    return [
        value
        for model in (tree.value if isinstance(tree, yaml.SequenceNode) else ())
        for key, value in _pairs(model)
        if isinstance(key, yaml.ScalarNode)
        and key.value == "deck"
        and isinstance(value, yaml.ScalarNode)
        and value.tag == _STR_TAG
    ]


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


def _hides_a_deck(models: Path) -> bool:
    """Whether *models* names an old deck where :func:`_old_decks` cannot see it."""
    try:
        text = models.read_bytes().decode("utf-8", errors="strict")
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
    except OSError:
        return False
    except (yaml.YAMLError, ValueError, OverflowError):
        text = models.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
        return _MENTION.search(_COMMENT.sub(r"\1", text)) is not None
    hidden: list[yaml.Node] = []
    if not isinstance(tree, yaml.SequenceNode):
        hidden += _stated_decks(tree)
    else:
        for model in tree.value:
            if isinstance(model, yaml.MappingNode):
                decks = [value for key, value in _pairs(model) if key.value == "deck"]
                hidden += [deck for deck in decks if not isinstance(deck, yaml.ScalarNode)]
            else:
                hidden += _stated_decks(model)
    return any(
        isinstance(node, yaml.ScalarNode) and node.value.startswith(_OLD_DECKS)
        for deck in hidden
        for node in _below(deck)
    )


def _stated_decks(node: yaml.Node | None) -> list[yaml.Node]:
    """What any mapping in *node* states under ``deck``."""
    return [
        value
        for block in _below(node)
        if isinstance(block, yaml.MappingNode)
        for key, value in block.value
        if isinstance(key, yaml.ScalarNode) and key.value == "deck"
    ]


def _below(node: yaml.Node | None) -> list[yaml.Node]:
    """*node* and every value inside it, each once."""
    found: dict[int, yaml.Node] = {}
    waiting = [node] if node is not None else []
    while waiting:
        node = waiting.pop()
        if id(node) in found:
            continue
        found[id(node)] = node
        if isinstance(node, yaml.SequenceNode):
            waiting.extend(node.value)
        elif isinstance(node, yaml.MappingNode):
            waiting.extend(value for _key, value in node.value)
    return list(found.values())
