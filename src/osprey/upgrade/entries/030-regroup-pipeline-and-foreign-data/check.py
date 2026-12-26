"""What still names an old root path outside the files the regroup rewrote.

Named: each line of the pipeline file that names an old path, and each
``data:`` line whose directory lies in another repository. An old path counts
in the pipeline file where it is spelled as a path: with a directory, after a
prefix that spells the repository root, or as the value of a key that holds
paths. The bare name of a moved file counts anywhere else too, except as the
unit ``systemctl`` or ``journalctl`` is given. A line ending in the comment
``# not <new path>`` was looked at and does not count for that path, and
comment lines do not count.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

#: Each old path at the root and where it went, relative to the deployment root.
_MOVES = (
    ("data/facility", "facility"),
    ("data/canopy/library", "web/canopy/library"),
    ("data/canopy/collections", "web/canopy/collections"),
    ("data/canopy/theme", "web/canopy/theme"),
    ("data/landing", "web/landing"),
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

#: What the build rendered from the directory ``data:`` named, for the sentence.
_RENDERED = "`facility/`, `canopy/` or `landing/`"

_PIPELINE = ".gitlab-ci.yml"
_DATA = "data"
#: The key and its value in a file no reader takes, and the base such a file names.
_DATA_KEY = re.compile(r"""(?<![\w/-])data["']?\s*:\s*(?P<value>[^\n,]*)""")
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_LAYER_DIRS = ("tiers", "personas", "profiles")  # retired-spelling
_STR_TAG = "tag:yaml.org,2002:str"
_MERGE_TAG = "tag:yaml.org,2002:merge"

#: The prefixes that spell the repository root in the pipeline file.
_ROOTS = ("./", "$CI_PROJECT_DIR/", "${CI_PROJECT_DIR}/")

#: A command that takes a unit's name, up to the name it is given.
_UNIT_COMMAND = re.compile(r"\b(?:systemctl|journalctl)\b[^;|&,]*$")


def _pattern() -> re.Pattern[str]:
    """An old path as a word of its own; a bare directory name counts only before a ``/``."""
    end = r"(?![\w.-])"
    olds = sorted((old for old, _ in _MOVES), key=len, reverse=True)
    led = "|".join(re.escape(old) + end for old in olds)
    unled = "|".join(
        re.escape(old) + (end if "/" in old or "." in old else "(?=/)") for old in olds
    )
    roots = "|".join(re.escape(prefix) for prefix in _ROOTS)
    return re.compile(rf"(?<![\w.$/-])(?:(?P<lead>{roots})(?P<led>{led})|(?P<old>{unled}))")


_OLD_PATH = _pattern()


def remaining(root: Path) -> list[str]:
    """One sentence per pipeline line naming old paths, then per ``data:`` line."""
    root = Path(os.path.abspath(root))
    left = _pipeline_lines(root)
    for rel, text in _documents(root).items():
        left += [
            f"`{rel}` line {number} holds `{_DATA}: {said}`, a directory of another repository; "
            f"bring what the build read there ({_RENDERED}) to `facility/`, `web/canopy/` and "
            "`web/landing/` here, then delete the line"
            for number, said, value in _data_lines(text)
            if _foreign(root, value)
        ]
    return left


def _pipeline_lines(root: Path) -> list[str]:
    text = _read(root, _PIPELINE)
    if text is None:
        return []
    spans = _path_spans(text)
    left = []
    for number, line in enumerate(text.split("\n"), start=1):
        if line.lstrip().startswith("#"):
            continue
        spelled: dict[str, str] = {}
        bare: dict[str, str] = {}
        for match in _OLD_PATH.finditer(line):
            old = match["led"] or match["old"]
            new = dict(_MOVES)[old]
            if f"# not {new}" in line:
                continue
            is_path = (
                match["lead"] is not None
                or "/" in old
                or line.startswith("/", match.end())
                or any(
                    begin <= match.start() and match.end() <= end
                    for begin, end in spans.get(number, ())
                )
            )
            if is_path:
                spelled[old] = new
            elif not _UNIT_COMMAND.search(line[: match.start()]):
                bare[old] = new
        left += [
            f"`{_PIPELINE}` line {number} names `{old}`; change it to `{new}`"
            for old, new in spelled.items()
        ]
        left += [
            f"`{_PIPELINE}` line {number} holds the bare name `{old}`; change it to `{new}` where "
            f"it names the file, or end the line with the comment `# not {new}`"
            for old, new in bare.items()
            if old not in spelled
        ]
    return left


def _path_spans(text: str) -> dict[int, list[tuple[int, int]]]:
    """The column spans of the values that hold paths, by line, counted from 1.

    Those are what the pipeline includes from the repository (``include``, as
    a string, a list item or a ``local:`` value) and the files a rule tests
    for (``exists``). Empty when the file does not parse.
    """
    try:
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, ValueError, OverflowError):
        return {}
    spans: dict[int, list[tuple[int, int]]] = {}
    for path, node in _scalars(tree) if tree is not None else ():
        start, end = node.start_mark, node.end_mark
        if start.line == end.line and _holds_path(path):
            spans.setdefault(start.line + 1, []).append((start.column, end.column))
    return spans


def _holds_path(path: tuple[str, ...]) -> bool:
    if path in (("include",), ("include", "*")) or (
        path[:1] == ("include",) and path[-1] == "local"
    ):
        return True
    return path[-1:] == ("exists",) or path[-2:] == ("exists", "*")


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
        for base in _bases(text):
            path = os.path.normpath(os.path.join(os.path.dirname(rel), base))
            if not os.path.isabs(path) and not path.startswith(".."):
                waiting.append(Path(path).as_posix())
    return found


def _read(root: Path, rel: str) -> str | None:
    """The text of the file *rel*, or ``None`` when there is none to read."""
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


def _bases(text: str) -> list[str]:
    tree = _compose(text)
    if tree is None:
        return [base.strip() for base in _EXTENDS.findall(text) if base]
    for key, value in tree.value:
        if isinstance(key, yaml.ScalarNode) and key.value == "extends":
            items = value.value if isinstance(value, yaml.SequenceNode) else [value]
            return [item.value for item in items if isinstance(item, yaml.ScalarNode)]
    return []


def _bare(value: str) -> str:
    """A value as its line spells it, without its quotes and brackets."""
    return value.strip(" \t\r[]{},\"'")


def _data_lines(text: str) -> list[tuple[int, str, str | None]]:
    """Each top-level ``data:`` of a document: its line, what it says, and its string value.

    A document that is no YAML mapping is searched for the key, so it is
    still seen in a file no reader takes.
    """
    tree = _compose(text)
    if tree is None:
        text = _COMMENT.sub(r"\1", text)
        return [
            (text.count("\n", 0, match.start()) + 1, _bare(match["value"]), _bare(match["value"]))
            for match in _DATA_KEY.finditer(text)
        ]
    found = []
    for key, value in tree.value:
        if isinstance(key, yaml.ScalarNode) and key.value == _DATA:
            strings = [node.value for _path, node in _scalars(value)]
            line = key.start_mark.line + 1
            found += [(line, string, string) for string in strings] or [(line, "...", None)]
    return found


def _foreign(root: Path, value: str | None) -> bool:
    """Whether a ``data:`` value names a directory of another repository, or none of this one.

    ``data`` itself never counts: the by-hand regroup names its line, a link or not.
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


def _lexists(path: Path) -> bool:
    return os.path.lexists(path)
