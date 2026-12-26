"""Delete the stock ``amsc-i2`` block from ``providers.yml`` when nothing uses the provider.

The block goes when it holds the values the 2026.11 releases wrote, however it is
written, and when no profile document states the provider. Those documents are
``profile.yml``, every login in ``tiers/``, every variant in ``profiles/`` and
every ``extends`` base they reach. A document that cannot be read may state it, so
the block stays; a bundled preset states no provider of that name.

The block is deleted in the file's own text, so every other byte stays. The
deletion is kept only when the text then parses to exactly the catalog without
the block, so a block another one needs through a YAML anchor stays, and so does
one a merge brings in.
"""

from __future__ import annotations

import os
import re
from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_CATALOG = "providers.yml"
_PROVIDERS = "providers"
_PROVIDER = "amsc-i2"

#: The block as 2026.11.0 and 2026.11.1 both wrote it.
_STOCK = {
    "api_key": "${AMSC_I2_API_KEY}",
    "base_url": "https://api.i2-core.american-science-cloud.org/v1",
    "default_model": "claude-sonnet",
    "models": ["claude-haiku", "claude-sonnet", "claude-opus"],
}

#: The bundled presets, by every name a profile may extend.
_PRESETS = frozenset({"hello-world", "demo", "control-assistant"})

_COMMA = re.compile(r"\s*,")

_Path = tuple[str, ...]
_Span = tuple[int, int]


def plan(root: Path) -> dict[str, bytes | None]:
    catalog = root / _CATALOG
    if catalog.is_symlink() or not catalog.is_file():
        return {}
    try:
        text = catalog.read_bytes().decode("utf-8")
        document = yaml.safe_load(text)
    except _UNREADABLE:
        return {}
    providers = document.get(_PROVIDERS) if isinstance(document, dict) else None
    if not isinstance(providers, dict) or providers.get(_PROVIDER) != _STOCK:
        return {}
    if not _is_unused(root):
        return {}
    shorter = _text_without(text, (_PROVIDERS, _PROVIDER))
    left = {name: entry for name, entry in providers.items() if name != _PROVIDER}
    if shorter is None or not _parses_to(shorter, {**document, _PROVIDERS: left}):
        return {}
    return {_CATALOG: shorter.encode("utf-8")}


# --- the profile documents ---------------------------------------------------


def _is_unused(root: Path) -> bool:
    """Whether every profile document can be read and none states the provider."""
    # A variant is laid over `profile.yml` first, so its base is named from the root. No
    # build takes a login that states a base, so either folder may be the one it means.
    pending = [(root / "profile.yml", [root])]
    pending += [(path, [root]) for path in _files(root / "profiles", (".yml",))]
    pending += [(path, [root, path.parent]) for path in _files(root / "tiers", (".yml", ".yaml"))]
    reached: set[Path] = set()
    try:
        while pending:
            path, folders = pending.pop()
            document = yaml.safe_load(path.read_bytes().decode("utf-8"))
            if document is None:
                continue
            if not _in_form(document) or _states_provider(document):
                return False
            base = document.get("extends")
            if base is None:
                continue
            if not isinstance(base, str):
                return False
            if base.replace("_", "-") in _PRESETS:
                continue
            named = [Path(os.path.realpath(folder / base)) for folder in folders]
            for found in [path for path in named if path.is_file()] or named[:1]:
                if found not in reached:
                    reached.add(found)
                    pending.append((found, [found.parent]))
    except (*_UNREADABLE, OSError):
        return False
    return True


def _files(folder: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if not folder.is_dir():
        return []
    return [
        path
        for path in sorted(folder.iterdir())
        if path.suffix in suffixes and not path.name.startswith(".") and path.is_file()
    ]


def _in_form(document: Any) -> bool:
    """Whether every place of *document* that may name a provider holds one word."""
    if not isinstance(document, dict) or not isinstance(document.get("config"), dict | None):
        return False
    pending, seen = [document], set()
    while pending:
        value = pending.pop()
        if isinstance(value, dict | list) and id(value) not in seen:
            seen.add(id(value))
            pending.extend(value.values() if isinstance(value, dict) else value)
            if isinstance(value, dict) and not all(
                isinstance(named, str | None)
                for key, named in value.items()
                if isinstance(key, str) and key.endswith("provider")
            ):
                return False
    return True


def _states_provider(document: Any) -> bool:
    """Whether any value in *document*, under any key, is the provider's name."""
    pending, seen = [document], set()
    while pending:
        value = pending.pop()
        if value == _PROVIDER:
            return True
        if isinstance(value, (dict, list, tuple, set)) and id(value) not in seen:
            seen.add(id(value))
            pending.extend(value.values() if isinstance(value, dict) else value)
    return False


# --- the text ----------------------------------------------------------------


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
