"""What a deployment root still holds in the layout before deployment format 2.

Named: each old path that still holds a file, what ``data/`` or the directory
``data:`` names holds beside them, each ``data:`` line that names a directory
of this repository, each ``extends:`` value whose base and each ``machine:``
value whose tree lies elsewhere since the move, and each profile path value,
``pre_build`` command and ``.dockerignore`` pattern that names an old path. A
document that is not valid YAML is named when its text holds an old path.
Finder files count as nothing. A ``data:`` value naming another repository, and
the pipeline file, are a later entry's.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator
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

#: The benchmark queries of a deployment's own content while ``machine:`` mounts
#: the facility tree: the facility entry that moves them reads the mounted tree.
_QUERIES = ("facility/benchmarks/cross_paradigm/queries", "facility/benchmarks/channel_finder")

_DATA = "data"
#: The word ``data`` in a file no reader takes, outside a path and a comment, and what it says.
#: What may state ``data:`` in a file no reader takes: the word outside a path and
#: a comment, a base named by an alias, or an escape, which may spell either.
_DATA_WORD = re.compile(
    r"""(?<![\w/-])data(?![\w/-])(?:["']?\s*:(?P<value>.*))?"""
    r"""|(?<![\w./-])extends["']?\s*:[\s\[-]*\*|\\(?:[xuU]|\s*\n)"""
)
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

#: The profile key whose values are shell commands run from the deployment root.
#: The later lifecycle phases run in the rendered tree.
_COMMANDS = ("lifecycle", "pre_build")

#: How a path value spells the deployment root when it is not relative to it.
_PROJECT_ROOT = "{project_root}/"

#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
#: In a document that is not valid YAML, a word with a slash, and the value of a path key.
_SLASHED = re.compile(r"""[^\s;|&<>()"'`=,\[\]{}]*/[^\s;|&<>()"'`=,\[\]{}]*""")
_KEYED = re.compile(
    r"""(?<![\w-])(?:"""
    + "|".join(sorted({key.rpartition(".")[2] for key in _PATH_KEYS} - {"*"}) + ["machine"])
    + r""")["']?\s*:\s*["']?([^\s"',{}\[\]]+)"""
)

_LAYER_DIRS = ("tiers", "personas", "profiles")  # retired-spelling
_STR_TAG = "tag:yaml.org,2002:str"
_MERGE_TAG = "tag:yaml.org,2002:merge"
_IGNORE_LINE = re.compile(r"\s*!?(?:\./|/)?(?P<body>[^\s#]\S*?)/?\s*")


def remaining(root: Path) -> list[str]:
    """One sentence per thing left to move, delete or respell."""
    root = Path(os.path.abspath(root))
    documents = _documents(root)
    lines = [(rel, *line) for rel, text in documents.items() for line in _data_lines(text)]
    anchors = _anchors(root, [value for *_, value in lines])
    table = [
        *_ROOT_MOVES,
        *((f"{anchor}/{old}", new) for anchor in anchors for old, new in _RENDERED_MOVES),
    ]

    left = [said for old, new in table for said in _stuck(root, old, new, _holds_content)]
    if any(_states(text, "machine") for text in documents.values()):
        left += _stuck(root, *_QUERIES, _holds_content)
    for anchor in anchors:
        others = _leftovers(root, anchor, [old for old, _ in table])
        if others:
            names = ", ".join(f"`{name}`" for name in others)
            left.append(
                f"`{anchor}/` still holds {names}; place each outside `{anchor}/` (content the "
                "render must see goes under `facility/`) and delete the directory"
            )
    left += [
        f"`{rel}` line {number} holds `{_DATA}: {said}`{_data_remedy(root, value)}"
        if said is not None
        else f"`{rel}` cannot be read and may state `{_DATA}:` on line {number}, so what the "
        "build read there was not moved; repair the file first"
        for rel, number, said, value in lines
        if not _foreign(root, value)
    ]
    for rel, text in documents.items():
        left += _old_bases(root, rel, text, table)
        left += _old_machines(root, rel, text, table)
        left += _old_values(root, rel, text, table)
    left += _old_patterns(root, table)
    return left


# --- old paths -------------------------------------------------------------------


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


def _holds_content(path: Path) -> bool:
    """Whether *path* is a file, or a directory holding one other than a Finder file."""
    return _lexists(path) and any(
        (name or path.name).rpartition("/")[2] != _FINDER_FILE for name in _leaves(path)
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


def _inside(path: str, directory: str) -> bool:
    """Whether *path* is *directory* or lies below it."""
    return path == directory or path.startswith(f"{directory}/")


def _leftovers(root: Path, container: str, olds: list[str]) -> list[str]:
    """What *container* holds outside *olds*, a directory no old path lies in as one name."""
    if not (root / container).is_dir() or (root / container).is_symlink():
        return []
    found: list[str] = []
    for item in sorted((root / container).iterdir()):
        rel = f"{container}/{item.name}"
        if rel in olds or not _holds_content(item):
            continue
        if any(_inside(old, rel) for old in olds):
            found += _leftovers(root, rel, olds)
        else:
            found.append(f"{rel}/" if item.is_dir() and not item.is_symlink() else rel)
    return found


# --- profile documents -----------------------------------------------------------


def _documents(root: Path) -> dict[str, str]:
    """The text of ``profile.yml``, its in-repository bases, and each layer and variant file."""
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
        text = _read(root, rel)
        if text is None:
            continue
        found[rel] = text
        for _line, base in _bases(text):
            for anchor in _base_anchors(rel):
                path = os.path.normpath(os.path.join(anchor, base))
                if not os.path.isabs(path) and not path.startswith(".."):
                    waiting.append(Path(path).as_posix())
    return found


def _base_anchors(rel: str) -> list[str]:
    """The directories an ``extends`` of the document *rel* is looked up from.

    A build lays a variant over ``profile.yml`` before it follows ``extends``, so
    a variant names its base from the root.
    """
    here = os.path.dirname(rel)
    return ["", here] if here == "profiles" else [here]


def _old_bases(root: Path, rel: str, text: str, table: list[tuple[str, str]]) -> list[str]:
    """Each ``extends`` value of the document *rel* whose base stands at its new path only."""
    found = []
    for line, base in _bases(text):
        new = _new_base(root, rel, base, table)
        if new is not None:
            found.append(
                f"`{rel}` line {line} extends `{base}`, which is not there; change it to `{new}`"
            )
    return found


def _new_base(root: Path, rel: str, base: str, table: list[tuple[str, str]]) -> str | None:
    """How the document *rel* names the base it named *base* before the move, or ``None``."""
    if any((root / anchor / base).exists() for anchor in _base_anchors(rel)):
        return None
    if os.path.isabs(base):
        prefix, bare = _from_root(root, ("extends",), base)
        moved = _moved(bare, table) if bare is not None else None
        return prefix + moved if moved is not None and (root / moved).is_file() else None
    formers = [old + rel[len(new) :] for old, new in table if _inside(rel, new)]
    for named_in in (rel, *formers):
        for anchor in _base_anchors(named_in):
            target = os.path.normpath(os.path.join(anchor, base))
            stands = _moved(target, table) or target
            if (root / stands).is_file():
                here = anchor == os.path.dirname(named_in)
                start = os.path.dirname(rel) if here else anchor
                return Path(os.path.relpath(root / stands, root / start)).as_posix()
    return None


def _old_machines(root: Path, rel: str, text: str, table: list[tuple[str, str]]) -> list[str]:
    """Each ``machine`` value of the document *rel* whose tree stands at its new path only.

    One naming no tree at either path is not named: the tree may stand at the
    old one on another host.
    """
    tree = _compose(text)
    found = []
    for node in _machine_nodes(tree) if tree is not None else ():
        old = _within(root, node.value)
        new = _moved(old, table) if old else None
        if (
            old is not None
            and new is not None
            and not _holds_content(root / old)
            and _holds_content(root / new)
        ):
            prefix, _bare = _from_root(root, ("machine",), node.value)
            found.append(
                f"`{rel}` line {node.start_mark.line + 1} names the machine tree `{node.value}`, "
                f"which is not there; change it to `{prefix}{new}`"
            )
    return found


def _machine_nodes(tree: yaml.Node) -> Iterator[yaml.ScalarNode]:
    """Each string the document's ``machine:`` holds."""
    for key, value in _pairs(tree):
        if key == "machine":
            yield from (node for _path, node in _scalars(value))


def _read(root: Path, rel: str) -> str | None:
    """The text of the file *rel*, or ``None`` when there is none to read.

    In a file that is not UTF-8 text the bytes that are not are left out.
    """
    try:
        return (root / rel).read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    except (OSError, ValueError):  # no path holds a NUL
        return None


def _compose(text: str) -> yaml.MappingNode | None:
    """The document *text* states, each block with what a merge (``<<``) brings into it."""
    try:
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, ValueError, OverflowError):
        return None
    if not isinstance(tree, yaml.MappingNode):
        return None
    waiting: list[yaml.Node] = [tree]
    blocks: dict[int, yaml.CollectionNode] = {}
    while waiting:
        node = waiting.pop()
        if isinstance(node, yaml.CollectionNode) and id(node) not in blocks:
            blocks[id(node)] = node
            for item in node.value:
                waiting.extend(item if isinstance(item, tuple) else (item,))
    merged = [
        (node, _merged(node)) for node in blocks.values() if isinstance(node, yaml.MappingNode)
    ]
    for node, pairs in merged:
        node.value = pairs
    return tree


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


def _bases(text: str) -> list[tuple[int, str]]:
    """Each file the document's ``extends:`` names, with its line."""
    tree = _compose(text)
    if tree is not None:
        return [(node.start_mark.line + 1, node.value) for node in _base_nodes(tree)]
    return [
        (text.count("\n", 0, named.start(1)) + 1, named.group(1).strip())
        for named in _EXTENDS.finditer(text)
        if named.group(1)
    ]


def _base_nodes(tree: yaml.MappingNode) -> list[yaml.ScalarNode]:
    """The scalar of each file the document's ``extends:`` names."""
    for key, value in tree.value:
        if isinstance(key, yaml.ScalarNode) and key.value == "extends":
            return [node for _path, node in _scalars(value)]
    return []


def _states(text: str, name: str) -> bool:
    tree = _compose(text)
    if tree is None:
        return re.search(rf"""(?<![\w/-]){name}["']?\s*:""", _COMMENT.sub(r"\1", text)) is not None
    return any(isinstance(key, yaml.ScalarNode) and key.value == name for key, _ in tree.value)


def _data_lines(text: str) -> list[tuple[int, str | None, str | None]]:
    """Each top-level ``data:`` of a document: its line, what it says, and its string value.

    In a document that is no YAML mapping it is each line that spells the key,
    else the first one that may state it, which then says ``None``.
    """
    tree = _compose(text)
    if tree is None:
        text = _COMMENT.sub(r"\1", text)
        held = [
            (text.count("\n", 0, match.start()) + 1, match["value"] and match["value"].strip(), None)
            for match in _DATA_WORD.finditer(text)
        ]
        return [line for line in held if line[1] is not None] or held[:1]
    found = []
    for key, value in tree.value:
        if isinstance(key, yaml.ScalarNode) and key.value == _DATA:
            string = isinstance(value, yaml.ScalarNode) and value.tag == _STR_TAG
            said = value.value if isinstance(value, yaml.ScalarNode) else "..."
            found.append((key.start_mark.line + 1, said, value.value if string else None))
    return found


def _data_remedy(root: Path, value: str | None) -> str:
    """What a sentence naming a ``data:`` line says to do with it."""
    link = root / _DATA
    if _within(root, value) == _DATA and link.is_symlink():
        return (
            f", and `{_DATA}` is a link to `{os.readlink(link)}`; once what the build read there "
            "stands at its new path here, delete the line and the link"
        )
    return "; once what the build read there has moved, delete the line"


def _anchors(root: Path, values: list[str | None]) -> list[str]:
    """``data``, and each other directory of this repository a ``data:`` value names."""
    taken = [*_LIVE, _DATA, *(old for old, _ in _ROOT_MOVES)]
    named = [_within(root, value) for value in values if not _foreign(root, value)]
    return [
        _DATA,
        *(
            anchor
            for anchor in dict.fromkeys(named)
            if anchor and not any(_inside(anchor, path) or _inside(path, anchor) for path in taken)
        ),
    ]


def _foreign(root: Path, value: str | None) -> bool:
    """Whether a ``data:`` value names a directory of another repository, or none of this one.

    ``data`` itself never counts: what it holds is named here, a link or not.
    """
    if value is None or not value.strip():
        return False
    inside = _within(root, value)
    if inside is None:
        return True
    if inside == _DATA:
        return False
    parent = root
    for part in inside.split("/") if inside else ():
        parent = parent / part
        if parent.is_symlink() or _lexists(parent / ".git"):
            return True
    return False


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
        for key, value in node.value:
            if isinstance(key, yaml.ScalarNode):
                yield from _scalars(value, (*path, *key.value.split(".")), inside)
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            yield from _scalars(item, (*path, "*"), inside)
    elif isinstance(node, yaml.ScalarNode) and node.tag == _STR_TAG:
        yield path, node


def _holds_path(path: tuple[str, ...]) -> bool:
    """Whether a path is stated at *path*, one in a list or a block of its own included."""
    bare = [name for name in path if name != "*"]
    return any(
        len(parts) <= len(stated)
        and all(want in ("*", got) for want, got in zip(parts, stated, strict=False))
        for pattern in _PATH_KEYS
        for parts, stated in (
            (pattern.split("."), path),
            ([part for part in pattern.split(".") if part != "*"], bare),
        )
    )


def _old_values(root: Path, rel: str, text: str, table: list[tuple[str, str]]) -> list[str]:
    """Each path value and ``pre_build`` command of the document *rel* naming an old path."""
    tree = _compose(text)
    if tree is None:
        names = ", ".join(f"`{old}`" for old in _old_words(root, text, table))
        said = f"`{rel}` is not valid YAML and seems to name {names} by its old path"
        return [f"{said}; repair the file first"] if names else []
    found = []
    for path, node in _scalars(tree):
        if not _holds_path(path):
            continue
        prefix, bare = _from_root(root, path, node.value)
        moved = _moved(bare, table) if bare is not None else None
        if moved is not None:
            found.append(
                f"`{rel}` line {node.start_mark.line + 1} names `{node.value}`; "
                f"change it to `{prefix}{moved}`"
            )
    found += [
        f"`{rel}` line {node.start_mark.line + 1} runs a command naming `{old}`; "
        f"change it to `{_moved(old, table)}`"
        for node in _commands(tree)
        for old in dict.fromkeys(_stale_words(root, node.value, table))
    ]
    return found


def _old_words(root: Path, text: str, table: list[tuple[str, str]]) -> list[str]:
    """Each old path *text*, which is not valid YAML, names; its ``extends:`` and comments aside."""
    text = _EXTENDS.sub("", _COMMENT.sub(r"\1", text)).replace(_PROJECT_ROOT, "")
    found = []
    for word in (*_SLASHED.findall(text), *_KEYED.findall(text)):
        bare = _from_root(root, ("",), word)[1]
        if bare is not None and _moved(bare.rstrip("/"), table) is not None:
            found.append(word)
    return list(dict.fromkeys(found))


def _from_root(root: Path, path: tuple[str, ...], value: str) -> tuple[str, str | None]:
    """How *value* spells the deployment root, and the path below it; ``None`` when outside."""
    if value.startswith("./"):
        return "./", value[2:]
    if value.startswith(_PROJECT_ROOT) and path[0] != _COMMANDS[0]:
        return _PROJECT_ROOT, value[len(_PROJECT_ROOT) :]
    if not os.path.isabs(value):
        return "", value
    for base in (root, root.resolve()):
        if value.startswith(f"{base}/"):
            return f"{base}/", value[len(f"{base}/") :]
    return "", None


def _moved(path: str, table: list[tuple[str, str]]) -> str | None:
    """Where *path* goes, or ``None`` when no row moves it."""
    rows = [row for row in table if _inside(path, row[0])]
    if not rows:
        return None
    old, new = max(rows, key=lambda row: len(row[0]))
    return new + path[len(old) :]


def _commands(tree: yaml.MappingNode) -> Iterator[yaml.ScalarNode]:
    """Each ``run:`` of a ``pre_build`` step that states no ``cwd:`` of its own."""
    steps: list[yaml.Node] = [tree]
    for name in _COMMANDS:
        steps = [value for node in steps for key, value in _pairs(node) if key == name]
    for listed in steps:
        for step in listed.value if isinstance(listed, yaml.SequenceNode) else ():
            stated = dict(_pairs(step))
            run = stated.get("run")
            if isinstance(run, yaml.ScalarNode) and "cwd" not in stated:
                yield run


def _pairs(node: yaml.Node) -> list[tuple[str, yaml.Node]]:
    if not isinstance(node, yaml.MappingNode):
        return []
    return [(key.value, value) for key, value in node.value if isinstance(key, yaml.ScalarNode)]


def _stale_words(root: Path, command: str, table: list[tuple[str, str]]) -> Iterator[str]:
    """Each path of *command* that is gone from its old place and stands at its new one."""
    for word in re.split(r"[\s;|&<>()\"'`=]+", command):
        bare = word.removeprefix("./").rstrip("/")
        moved = _moved(bare, table)
        if moved is not None and not _lexists(root / bare) and _lexists(root / moved):
            yield bare


def _old_patterns(root: Path, table: list[tuple[str, str]]) -> list[str]:
    """Each ``.dockerignore`` pattern anchored on an old path."""
    found = []
    for number, line in enumerate((_read(root, ".dockerignore") or "").split("\n"), start=1):
        match = _IGNORE_LINE.fullmatch(line)
        moved = _moved(match["body"], table) if match is not None else None
        if match is not None and moved is not None:
            found.append(
                f"`.dockerignore` line {number} names `{match['body']}`; change it to `{moved}`"
            )
    return found
