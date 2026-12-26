"""Delete ``response_delay_ms`` where the simulator does not run in process.

Only the simulator in process reads the key. Under the stand-in's block, which
always runs in its container, it goes from every profile document. Under the
virtual accelerator's block it goes from a document when every build that reads
the document runs the simulator in its container, and stays when one of them
runs it in process or cannot be judged.

The builds of a repository are ``profile.yml`` alone and ``profile.yml`` with
each ``profiles/*.yml`` laid over it, each over the ``extends`` base the two
state together. Login files state neither the venue nor the delay and are not
read.

Each key is deleted on its own, in the file's own text, so every other byte
stays. A deletion is kept only when the text then parses to exactly the document
without that key, so a key another block needs through a YAML anchor stays, and
so does one a merge brings in. A mapping the deletion empties goes with the key.
"""

from __future__ import annotations

import os
import re
from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_CONNECTOR = ("control_system", "connector")
_VA_DELAY = (*_CONNECTOR, "virtual_accelerator", "response_delay_ms")
_STANDIN_DELAY = (*_CONNECTOR, "standin", "response_delay_ms")
_SERVING = (*_CONNECTOR, "virtual_accelerator", "serving")
_IN_PROCESS = "in_process"
_TYPE = ("control_system", "type")
#: The top-level key that is short for :data:`_TYPE`.
_TYPE_SHORT = "connector"

_VENUE_KEYS = (_TYPE_SHORT, "config")

#: What each preset says of the venue to a profile that extends it.
_DEMO = {"config": {"control_system.type": "virtual_accelerator"}}
_PRESETS: dict[str, dict[str, Any]] = {
    "hello-world": {
        "config": {
            "control_system.type": "virtual_accelerator",
            "control_system.connector.virtual_accelerator.serving": _IN_PROCESS,
        }
    },
    "demo": _DEMO,
    "control-assistant": _DEMO,
}

#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_COMMA = re.compile(r"\s*,")

_Path = tuple[str, ...]
_Span = tuple[int, int]


class _Build(NamedTuple):
    """One build: the documents it reads, and whether it runs the simulator in process.

    ``in_process`` is ``None`` when a document that may decide it cannot be read.
    """

    files: list[Path]
    in_process: bool | None


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.realpath(root))
    documents = _Documents(root)
    builds = _builds(documents, root)
    changes: dict[str, bytes | None] = {}
    for path in sorted(documents.own):
        doomed: set[_Path] = {_STANDIN_DELAY}
        if all(build.in_process is False for build in builds if path in build.files):
            doomed.add(_VA_DELAY)
        text = documents.texts[path]
        edited = _edited(text, documents.loaded[path], doomed)
        if edited != text:
            changes[path.relative_to(root).as_posix()] = edited.encode("utf-8")
    return changes


# --- the builds --------------------------------------------------------------


class _Documents:
    """The profile documents read so far, each by its real path.

    ``own`` holds those that are files of this repository, named without a link.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.texts: dict[Path, str] = {}
        self.loaded: dict[Path, dict[str, Any]] = {}
        self.own: set[Path] = set()

    def read(self, named: Path) -> Path | None:
        """The real path of the document at *named*, ``None`` when it cannot be read."""
        try:
            path = Path(os.path.realpath(named))
            if path not in self.loaded:
                if not path.is_file():
                    return None
                text = path.read_bytes().decode("utf-8")
                document = yaml.safe_load(text)
                if not _has_shape(document):
                    return None
                self.texts[path], self.loaded[path] = text, document or {}
        except _UNREADABLE:
            return None
        if path == Path(os.path.normpath(named)) and self._is_own(path):
            self.own.add(path)
        return path

    def venue_keys(self, path: Path) -> dict[str, Any]:
        """What the document at *path* says that can decide where the simulator runs."""
        return {key: value for key, value in self.loaded[path].items() if key in _VENUE_KEYS}

    def _is_own(self, path: Path) -> bool:
        """Whether *path* lies in this repository and in no repository nested in it."""
        if not path.is_relative_to(self.root):
            return False
        parents = list(path.relative_to(self.root).parents)[:-1]
        return not any(os.path.lexists(self.root / parent / ".git") for parent in parents)


def _in_shape(node: Any, target: tuple[str, ...], path: tuple[str, ...] = ()) -> bool:
    """Whether every block of *node* on the way to *target* is a mapping."""
    if not isinstance(node, dict):
        return node is None
    below = [((*path, *key.split(".")), value) for key, value in node.items() if type(key) is str]
    return all(
        _in_shape(value, target, full)
        for full, value in below
        if len(full) < len(target) and target[: len(full)] == full
    )


def _has_shape(document: Any) -> bool:
    """Whether each key that is read stands in blocks, and the venue is one word."""
    config = _config(document)
    return all(_in_shape(document, ("config", *key)) for key in (_VA_DELAY, _STANDIN_DELAY, _SERVING, _TYPE)) and all(
        isinstance(value, str | None) for _path, names, value in _keys(config, 4) if names == _SERVING
    )


def _builds(documents: _Documents, root: Path) -> list[_Build]:
    """The build of ``profile.yml`` alone, and one with each variant over it."""
    profile, variants = root / "profile.yml", root / "profiles"
    if not profile.is_file():
        return []
    overlays = [
        path
        for path in (sorted(variants.iterdir()) if variants.is_dir() else [])
        if path.suffix == ".yml" and not path.name.startswith(".") and path.is_file()
    ]
    return [
        _build(documents, root, [profile]),
        *(_build(documents, root, [profile, overlay]) for overlay in overlays),
    ]


def _build(documents: _Documents, root: Path, named: list[Path]) -> _Build:
    """The build of the documents *named*, laid over each other and then over their base."""
    top = [path for path in map(documents.read, named) if path is not None]
    unread = _base_in_text(named[-1]) if documents.read(named[-1]) is None else None
    bases, preset, complete = _bases(documents, root, top, unread)
    files = [*top, *bases]
    if len(top) < len(named):  # the one that cannot be read has the last word
        return _Build(files, None)
    try:
        above: dict[str, Any] = {}
        for path in top:
            above = _union(above, documents.venue_keys(path))
        below = preset
        for path in reversed(bases):
            below = _union(below, documents.venue_keys(path))
        return _Build(files, _in_process(_union(below, above), complete))
    except RecursionError:  # a block that holds itself has no end
        return _Build(files, None)


def _base_in_text(path: Path) -> str | None:
    """The base the document at *path*, which cannot be read, names; ``None`` for none."""
    text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    named = [base.strip() for base in _EXTENDS.findall(text) if base]
    # A server states an `extends` too, which names no file.
    base = max(named, key=lambda base: base.endswith((".yml", ".yaml")), default="")
    return None if base in ("", "~", "null") else base


def _bases(
    documents: _Documents, root: Path, top: list[Path], unread: str | None
) -> tuple[list[Path], dict[str, Any], bool]:
    """The bases under *top*, nearest first, what the preset below them says, and whether
    every base could be read. *unread* is the base a document of *top* that cannot be
    read names, which has the last word.
    """
    stated = [documents.loaded[path] for path in top if "extends" in documents.loaded[path]]
    base = unread or (stated[-1]["extends"] if stated else None)
    bases: list[Path] = []
    folder = root
    while base is not None:
        if not isinstance(base, str):
            return bases, {}, False
        preset = _PRESETS.get(base.replace("_", "-"))
        if preset is not None:
            return bases, preset, True
        path = documents.read(folder / base)
        if path is None or path in bases or path == root / "profile.yml":
            return bases, {}, False
        bases.append(path)
        folder, base = path.parent, documents.loaded[path].get("extends")
    return bases, {}, True


def _union(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """The build's merge as far as the venue needs it: mappings join, else the child wins."""
    merged = dict(base)
    for key, value in child.items():
        below = merged.get(key)
        if isinstance(below, dict) and isinstance(value, dict):
            value = _union(below, value)
        merged[key] = value
    return merged


def _in_process(merged: dict[str, Any], complete: bool) -> bool | None:
    """Whether the build of *merged* runs the simulator in process.

    It does when any spelling of ``serving`` says so, and when no type is stated.
    Without the whole document, a venue stated in what was read still holds.
    """
    servings = [value for _path, full, value in _keys(_config(merged), 4) if full == _SERVING]
    if _IN_PROCESS in servings:
        return True
    typed = _TYPE_SHORT in merged or any(
        full == _TYPE for _path, full, _value in _keys(_config(merged), 2)
    )
    if complete:
        return not typed
    return False if typed and servings else None


# --- which keys --------------------------------------------------------------


def _config(document: Any) -> dict:
    config = document.get("config") if isinstance(document, dict) else None
    return config if isinstance(config, dict) else {}


def _keys(node: dict, depth: int, path: _Path = (), full: _Path = ()) -> Iterator[tuple]:
    """``(path, full, value)`` of every key down to *depth* names below *node*.

    *path* holds the keys as they are written, *full* the names they spell.
    """
    for key, value in node.items():
        if not isinstance(key, str):
            continue
        names = (*full, *key.split("."))
        yield (*path, key), names, value
        if isinstance(value, dict) and len(names) < depth:
            yield from _keys(value, depth, (*path, key), names)


def _delay_keys(document: Any, doomed: set[_Path]) -> list[_Path]:
    """Each key under ``config:`` that spells one of *doomed*, as the keys that lead to it."""
    return [path for path, full, _value in _keys(_config(document), 4) if full in doomed]


# --- one key at a time -------------------------------------------------------


def _edited(text: str, document: Any, doomed: set[_Path]) -> str:
    """*text* without every spelling of *doomed* that can go."""
    gone = True
    while gone:  # a key can go once the last block that used its anchor is gone
        gone = False
        for path in _delay_keys(document, doomed):
            path = ("config", *path)
            while len(path) > 2 and len(_value_at(document, path[:-1])) == 1:
                path = path[:-1]
            shorter = _text_without(text, path)
            wanted = _document_without(document, path)
            if shorter is not None and _parses_to(shorter, wanted):
                text, document, gone = shorter, wanted, True
    return text


def _value_at(document: Any, path: _Path) -> Any:
    for key in path:
        document = document[key]
    return document


def _document_without(document: dict, path: _Path) -> dict:
    key, *rest = path
    if not rest:
        return {name: value for name, value in document.items() if name != key}
    return {**document, key: _document_without(document[key], tuple(rest))}


def _parses_to(text: str, wanted: dict) -> bool:
    try:
        return bool(yaml.safe_load(text) == wanted)
    except (*_UNREADABLE, RecursionError):  # a block that holds itself has no end to compare
        return False


def _text_without(text: str, path: _Path) -> str | None:
    """*text* without the key at *path*, ``None`` when that key is not written there."""
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    above = None
    for depth, name in enumerate(path):
        pairs = node.value if isinstance(node, yaml.MappingNode) else []
        at = [index for index, (key, _value) in enumerate(pairs) if key.value == name]
        if not at:
            return None
        if depth < len(path) - 1:
            above, node = pairs[at[-1]]
            if node.start_mark.index < above.start_mark.index:  # an alias: the block is shared
                return None
    spans = _spans(text, node)
    if node.flow_style:
        cuts = _flow_cuts(text, spans, at[-1], node)
    else:
        follower = spans[at[-1] + 1][0] if at[-1] + 1 < len(spans) else None
        cuts = [_line_cut(text, spans[at[-1]], follower)]
    for start, end in sorted(cuts, reverse=True):
        text = text[:start] + text[end:]
    if len(spans) == 1 and not node.flow_style and above is not None:
        text = _with_empty_mapping(text, above)
    return text


def _with_empty_mapping(text: str, key: yaml.Node) -> str:
    """*text* with ``{}`` for the block that stood under *key*, before the line's comment."""
    colon = text.index(":", key.end_mark.index) + 1
    line = text[colon : _next_line(text, colon)]
    at = colon + len(line.split(" #")[0].rstrip())
    return f"{text[:at]} {{}}{text[at:]}"


def _spans(text: str, node: yaml.MappingNode) -> list[_Span]:
    """Where each entry of *node* starts and where its last character stands.

    A block node's own end is the token after it, and an alias's marks are those
    of the block it names, so the end is read from the parser's events.
    """
    ends = sorted(_ends(text))
    starts = [key.start_mark.index for key, _value in node.value]
    limits = [*starts[1:], node.end_mark.index - (1 if node.flow_style else 0)]
    return [
        (start, ends[bisect_right(ends, limit) - 1])
        for start, limit in zip(starts, limits, strict=True)
    ]


def _ends(text: str) -> Iterator[int]:
    """Where each value of *text* ends that has characters of its own; a block has none."""
    for event in yaml.parse(text, Loader=yaml.SafeLoader):
        start, end = event.start_mark, event.end_mark
        if start is None or end is None:
            continue
        if isinstance(event, (yaml.ScalarEvent, yaml.AliasEvent)) or (
            isinstance(event, yaml.CollectionEndEvent)
            and text[start.index : end.index] in ("}", "]")
        ):
            yield end.index


def _flow_cuts(text: str, spans: list[_Span], at: int, node: yaml.MappingNode) -> list[_Span]:
    """The cuts that take entry *at* out of the flow mapping *node*, with one comma."""
    if len(spans) == 1:
        return [(text.index("{", node.start_mark.index) + 1, node.end_mark.index - 1)]
    start, end = spans[at]
    last = at + 1 == len(spans)
    comma = _COMMA.match(text, end)
    stop = comma.end() if comma else end
    rest = text[stop : _next_line(text, stop)].strip()
    if not text[_line_start(text, start) : start].strip() and (not rest or rest[0] == "#"):
        cut = _line_cut(text, (start, stop), None if last else spans[at + 1][0])
    elif not last:
        return [(start, spans[at + 1][0])]
    elif "\n" not in text[spans[at - 1][1] : start]:
        return [(spans[at - 1][1], end)]
    else:
        cut = (start, stop)
    before = _COMMA.match(text, spans[at - 1][1]) if last and not comma else None
    return [cut, before.span()] if before else [cut]


def _line_cut(text: str, span: _Span, follower: int | None) -> _Span:
    """The whole lines of one entry, with the comments that are its own."""
    start = _line_start(text, span[0])
    column = span[0] - start
    end = _line_after(text, span[1])
    while end < len(text) and _comment_column(text, end) > column:
        end = _next_line(text, end)
    # A comment over two keys may speak of the one that stays.
    if follower is None or _line_start(text, follower) != end:
        while start > 0:
            above = _line_start(text, start - 1)
            if _comment_column(text, above) != column or "──" in text[above:start]:
                break
            start = above
    return start, end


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
