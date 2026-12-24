"""Move each scenario fault stated on a channel address to ``errors.channels``.

``faults`` keyed every error by model; ``errors`` keys it by where it sits. An
entry of ``faults.<model>`` moves when its key is, verbatim, the ``id`` of a
channel record of the same tree (the facility's own records or an imported
layer's) and its value is a mapping of fields. Everything else stays under
``faults`` for a person: an element, ``lattice``, an engine variable, an
address no record lists, a bare value, a monitor's ``roll`` (which goes on its
device), an address stated under two models or already under
``errors.channels``. A model left empty goes, and so does ``faults``.

An entry moves as its own lines, comments included, shifted to its new depth;
a block written in flow style is first written out in block style. The result
is parsed and compared with what the move means, comments included, and a file
where the two differ is left as it is. A scenario that is a symbolic link, or
lies under one, is never rewritten through the link.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

_SCENARIOS = "simulation/scenarios"
#: The channel records: the facility's own, then each imported layer's.
_CHANNELS = ("records/channels.yaml", "imported/*/channels.yaml")
_NULL_TAG = "tag:yaml.org,2002:null"
#: A field no channel carries: a monitor's roll is stated on its device.
_ROLL = "roll"
_STEP = 2


class _Left(Exception):
    """The file holds a form the step does not rewrite; it is left as it is."""


def plan(root: Path) -> dict[str, bytes | None]:
    changes: dict[str, bytes | None] = {}
    addresses: set[str] | None = None
    directory = root / _SCENARIOS
    if not directory.is_dir():
        return changes
    for path in sorted(directory.glob("*.yaml")):
        if not path.is_file() or _through_link(path, root):
            continue
        try:
            text = path.read_bytes().decode("utf-8")
            document = yaml.safe_load(text)
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if not isinstance(document, dict) or "faults" not in document:
            continue
        if addresses is None:
            addresses = _addresses(root)
        try:
            rewritten = _rewrite(text, document, addresses)
        except (_Left, ValueError, yaml.YAMLError):
            continue
        if rewritten != text:
            changes[path.relative_to(root).as_posix()] = rewritten.encode("utf-8")
    return changes


def _through_link(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    return any(root.joinpath(*parts[:depth]).is_symlink() for depth in range(1, len(parts) + 1))


def _addresses(root: Path) -> set[str]:
    """The ``id`` of every channel record of the tree; a file that does not parse has none."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    found: set[str] = set()
    for pattern in _CHANNELS:
        for path in sorted(root.glob(pattern)):
            try:
                records = yaml.load(path.read_bytes().decode("utf-8"), Loader=loader)
            except (OSError, ValueError, yaml.YAMLError):
                continue
            if isinstance(records, list):
                found.update(
                    record["id"]
                    for record in records
                    if isinstance(record, dict) and isinstance(record.get("id"), str)
                )
    return found


# -- what moves -----------------------------------------------------------------


def _moving(document: dict, addresses: set[str]) -> dict[str, set[str]]:
    """The addresses that move, by the model they are stated under."""
    models = document["faults"]
    if not isinstance(models, dict):
        return {}
    errors = document.get("errors")
    held = errors.get("channels") if isinstance(errors, dict) else None
    taken = set(held) if isinstance(held, dict) else set()
    stated = Counter(key for block in models.values() if isinstance(block, dict) for key in block)
    return {
        model: {
            key
            for key, fields in block.items()
            if isinstance(key, str)
            and key in addresses
            and key not in taken
            and stated[key] == 1
            and isinstance(fields, dict)
            and _ROLL not in fields
        }
        for model, block in models.items()
        if isinstance(block, dict)
    }


def _expected(document: dict, moving: dict[str, set[str]]) -> dict:
    """The document the rewritten text must parse to."""
    after = {key: value for key, value in document.items() if key not in ("faults", "errors")}
    channels: dict = {}
    faults: dict = {}
    for model, block in (document["faults"] or {}).items():
        gone = moving.get(model, set())
        kept = block
        if isinstance(block, dict):
            channels.update((key, block[key]) for key in block if key in gone)
            kept = {key: value for key, value in block.items() if key not in gone}
        if kept not in ({}, None):
            faults[model] = kept
    if faults:
        after["faults"] = faults
    if channels:
        errors = document.get("errors") or {}
        after["errors"] = {**errors, "channels": {**(errors.get("channels") or {}), **channels}}
    elif "errors" in document:
        after["errors"] = document["errors"]
    return after


def _rewrite(text: str, document: dict, addresses: set[str]) -> str:
    faults = document["faults"]
    if faults is not None and not isinstance(faults, dict):
        raise _Left
    moving = _moving(document, addresses)
    count = sum(map(len, moving.values()))
    emptied = [
        model
        for model, block in (faults or {}).items()
        if block is None or (isinstance(block, dict) and len(block) == len(moving.get(model, ())))
    ]
    if faults and not count and not emptied:
        return text
    if count:
        errors = document.get("errors")
        if not isinstance(errors, dict | None):
            raise _Left
        if errors and not isinstance(errors.get("channels"), dict | None):
            raise _Left

    newline = "\r\n" if "\r\n" in text else "\n"
    ended = text.endswith("\n")
    work = text if ended else text + newline
    touched = {str(model) for model in moving if moving[model]} | set(map(str, emptied))
    work = _in_block_style(work, "faults", touched, newline)
    if count:
        work = _in_block_style(work, "errors", {"channels"}, newline)
    work = _move(work, moving, newline)
    if not ended:
        work = work.removesuffix(newline)

    after = yaml.safe_load(work)
    if (after if after is not None else {}) != _expected(document, moving):
        raise _Left
    if _comment_texts(text) != _comment_texts(work):
        raise _Left
    return work


# -- the text -------------------------------------------------------------------


@dataclass
class _Pair:
    """One ``key: value`` of a mapping."""

    key: yaml.ScalarNode
    value: yaml.Node

    @property
    def start(self) -> int:
        return self.key.start_mark.index

    @property
    def end(self) -> int:
        """Where the last character of the pair's content ends."""
        return _content_end(self.value) or self.key.end_mark.index


class _Text:
    """A scenario's text with its nodes, its lines and its comments."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.starts = [0, *(match.end() for match in re.finditer(r"\n", text))]
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        if not isinstance(node, yaml.MappingNode) or node.flow_style:
            raise _Left
        self.top = _pairs(node)
        self.comments = _comments(text, node)

    def line(self, index: int) -> int:
        """The number of the line holding *index*."""
        return bisect_right(self.starts, index) - 1

    def lines(self, first: int, last: int) -> list[str]:
        """Lines *first* up to but not including *last*, each with its ending."""
        return [
            self.text[self.starts[n] : self.starts[n + 1]]
            for n in range(first, min(last, len(self.starts) - 1))
        ]

    def column(self, pair: _Pair) -> int:
        """The indentation of a pair that opens its own line."""
        begin = self.starts[self.line(pair.start)]
        if self.text[begin : pair.start].strip(" "):
            raise _Left
        return pair.start - begin

    def block(self, name: str) -> _Pair | None:
        """The top-level pair *name*, refused when it uses an anchor, alias or tag."""
        pair = next((p for p in self.top if p.key.value == name), None)
        if pair is None:
            return None
        self.column(pair)
        for token in yaml.scan(self.text, Loader=yaml.SafeLoader):
            if (
                isinstance(token, yaml.AnchorToken | yaml.AliasToken | yaml.TagToken)
                and pair.start <= token.start_mark.index < pair.end
            ):
                raise _Left
        return pair

    def comment_on(self, line: int) -> str:
        """The comment that ends *line*, ``""`` without one."""
        return next((body for at, body in self.comments if self.line(at) == line), "")


def _pairs(node: yaml.Node) -> list[_Pair]:
    """The pairs of a mapping whose keys are distinct scalars; an empty value has none."""
    if isinstance(node, yaml.ScalarNode) and node.tag == _NULL_TAG:
        return []
    if not isinstance(node, yaml.MappingNode):
        raise _Left
    pairs = []
    for key, value in node.value:
        if not isinstance(key, yaml.ScalarNode):
            raise _Left
        pairs.append(_Pair(key, value))
    if len({(pair.key.tag, pair.key.value) for pair in pairs}) != len(pairs):
        raise _Left
    return pairs


def _content_end(node: yaml.Node) -> int:
    """Where *node*'s content ends; a block collection's own end mark is the next token's."""
    if isinstance(node, yaml.ScalarNode):
        if node.style in ("|", ">"):
            raise _Left
        return node.end_mark.index if node.end_mark.index > node.start_mark.index else 0
    if node.flow_style:
        return node.end_mark.index
    last = node.value[-1]
    if isinstance(last, tuple):
        return _content_end(last[1]) or last[0].end_mark.index
    return _content_end(last) or node.start_mark.index + 1


def _comments(text: str, node: yaml.Node) -> list[tuple[int, str]]:
    """Every comment as ``(index, text)``: a ``#`` after white space, outside every scalar."""
    spans: list[tuple[int, int]] = []
    pending = [node]
    while pending:
        item = pending.pop()
        if isinstance(item, yaml.ScalarNode):
            spans.append((item.start_mark.index, item.end_mark.index))
        else:
            for child in item.value:
                pending.extend(child if isinstance(child, tuple) else (child,))
    spans.sort()
    found = []
    at = 0
    for match in re.finditer(r"(?:(?<=\s)|(?<=[,\[\]{}])|^)#[^\r\n]*", text, re.MULTILINE):
        while at < len(spans) and spans[at][1] <= match.start():
            at += 1
        if at < len(spans) and spans[at][0] <= match.start():
            continue
        found.append((match.start(), match.group().rstrip()))
    return found


def _comment_texts(text: str) -> Counter[str]:
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    if node is None:
        return Counter(line.strip() for line in text.splitlines() if line.strip().startswith("#"))
    return Counter(body for _, body in _comments(text, node))


def _shifted(lines: list[str], by: int) -> list[str]:
    """*lines* indented *by* more spaces, or fewer; a blank line stays."""
    if by >= 0:
        return [" " * by + line if line.strip() else line for line in lines]
    return [line[min(-by, len(line) - len(line.lstrip(" "))) :] for line in lines]


# -- flow style to block style --------------------------------------------------


def _in_block_style(text: str, name: str, children: set[str], newline: str) -> str:
    """*text* with top-level block *name*, and those of its *children*, in block style.

    Values below are kept as they are written. Text already in block style is
    returned unchanged.
    """
    source = _Text(text)
    top = source.block(name)
    if top is None:
        return text
    wanted = [pair for pair in _pairs(top.value) if pair.key.value in children]
    if not any(_is_flow(value) for value in (top.value, *(pair.value for pair in wanted))):
        return text

    first, last = source.line(top.start), source.line(top.end - 1)
    comments = [(at, body) for at, body in source.comments if first <= source.line(at) <= last]
    # Each written line as (indent, text); a kept value also spans source lines.
    out: list[tuple[int, str]] = []
    # Where each written item ended in the source, to give a comment its line.
    ends: list[tuple[int, int]] = []

    def write(pair: _Pair, indent: int, depth: int) -> None:
        place(pair.start)
        key = text[pair.key.start_mark.index : pair.key.end_mark.index]
        opened = depth == 0 or (depth == 1 and pair.key.value in children)
        if opened and (_is_flow(pair.value) or _pairs_or_none(pair.value)):
            out.append((indent, f"{key}:"))
            ends.append((pair.value.start_mark.index, len(out) - 1))
            for child in _pairs(pair.value):
                write(child, indent + _STEP, depth + 1)
            return
        body = text[pair.key.end_mark.index : pair.end]
        inside = [at for at, _ in comments if pair.start <= at < pair.end]
        comments[:] = [(at, held) for at, held in comments if at not in inside]
        head, *rest = body.splitlines() or [":"]
        if not head.startswith(":"):
            raise _Left
        out.append((indent, f"{key}: {head[1:].strip()}".rstrip()))
        filled = [len(line) - len(line.lstrip(" ")) for line in rest if line.strip()]
        shift = indent + _STEP - min(filled, default=0)
        out.extend(
            (len(line) - len(line.lstrip(" ")) + shift, line.strip()) if line.strip() else (0, "")
            for line in rest
        )
        ends.append((pair.end, len(out) - 1))

    def place(upto: int) -> None:
        """Write the comments that come before source index *upto*."""
        while comments and comments[0][0] < upto:
            at, body = comments.pop(0)
            before = [end for end in ends if end[0] <= at]
            if before and source.line(before[-1][0]) == source.line(at):
                number = before[-1][1]
                out[number] = (out[number][0], f"{out[number][1]}  {body}")
            else:
                out.append((max(out[-1][0], _STEP) if out else 0, body))

    write(top, 0, 0)
    place(len(text))
    written = [(" " * indent + line).rstrip() + newline for indent, line in out]
    return "".join([*source.lines(0, first), *written, *source.lines(last + 1, len(source.starts))])


def _is_flow(node: yaml.Node) -> bool:
    return isinstance(node, yaml.MappingNode) and bool(node.flow_style)


def _pairs_or_none(node: yaml.Node) -> list[_Pair]:
    return _pairs(node) if isinstance(node, yaml.MappingNode) else []


# -- the move -------------------------------------------------------------------


def _move(text: str, moving: dict[str, set[str]], newline: str) -> str:
    """*text*, all touched blocks in block style, with each moving entry's lines moved."""
    source = _Text(text)
    faults = source.block("faults")
    if faults is None:
        raise _Left
    header, last = source.line(faults.start), source.line(faults.end - 1)
    dropped: set[int] = set()
    carried: list[str] = []
    # Each moving entry's lines, already at indentation 0.
    entries: list[list[str]] = []
    models = _pairs(faults.value)
    kept = 0
    previous = header
    for position, model in enumerate(models):
        source.column(model)
        model_line, model_last = source.line(model.start), source.line(model.end - 1)
        bound = (
            source.line(models[position + 1].start)
            if position + 1 < len(models)
            else len(source.starts) - 1
        )
        gone = moving.get(model.key.value, set())
        inside = _pairs(model.value) if gone else []
        empty = _is_empty(model.value) or (bool(gone) and len(gone) == len(inside))
        before = model_line
        for place, pair in enumerate(inside):
            begins, entry_last = before + 1, source.line(pair.end - 1)
            indent = source.column(pair)
            if place == len(inside) - 1:
                entry_last = _with_comments_below(source, entry_last, bound, indent)
            before = entry_last
            if pair.key.value not in gone:
                continue
            dropped.update(range(begins, entry_last + 1))
            lines = _shifted(source.lines(begins, entry_last + 1), -indent)
            entries.append(lines)
        model_last = max(model_last, before)
        if empty:
            dropped.update(range(previous + 1, model_line + 1))
            above = [line.strip() for line in source.lines(previous + 1, model_line)]
            carried.extend(line for line in above if line)
            if comment := source.comment_on(model_line):
                carried.append(comment)
        else:
            kept += 1
        previous = model_last
    last = _with_comments_below(source, max(last, previous), len(source.starts) - 1, 1)

    faults_comment = source.comment_on(header)
    errors = source.block("errors")
    if not kept:
        dropped.add(header)
        if faults_comment and (errors is not None or not entries):
            carried.insert(0, faults_comment)
    # Comments of a dropped line go above the first entry that moved.
    notes = [comment + newline for comment in carried]
    if entries:
        entries[0] = [*notes, *entries[0]]
        notes = []
    moved = [line for lines in entries for line in lines]

    inserts: dict[int, list[str]] = {}
    if not moved:
        if notes:
            inserts[header] = notes
    elif errors is None:
        opening = "errors:" + (f"  {faults_comment}" if faults_comment and not kept else "")
        inserts[last + 1 if kept else header] = [
            opening + newline,
            " " * _STEP + "channels:" + newline,
            *_shifted(moved, 2 * _STEP),
        ]
    else:
        at, lines = _into_errors(source, errors, moved, newline)
        inserts[at] = lines

    out: list[str] = []
    for number in range(len(source.starts)):
        out.extend(inserts.get(number, []))
        if number not in dropped:
            out.extend(source.lines(number, number + 1))
    return "".join(out)


def _into_errors(
    source: _Text, errors: _Pair, moved: list[str], newline: str
) -> tuple[int, list[str]]:
    """The line to insert at, and the lines that add *moved* to an ``errors`` block."""
    blocks = _pairs(errors.value)
    indent = source.column(blocks[0]) if blocks else _STEP
    channels = next((pair for pair in blocks if pair.key.value == "channels"), None)
    if channels is None:
        at = source.line(errors.end - 1) + 1
        return at, [
            " " * indent + "channels:" + newline,
            *_shifted(moved, indent + _STEP),
        ]
    held = _pairs(channels.value)
    depth = source.column(held[0]) if held else source.column(channels) + _STEP
    last = source.line(channels.end - 1)
    last = _with_comments_below(source, last, len(source.starts) - 1, depth)
    return last + 1, _shifted(moved, depth)


def _is_empty(node: yaml.Node) -> bool:
    return (isinstance(node, yaml.ScalarNode) and node.tag == _NULL_TAG) or (
        isinstance(node, yaml.MappingNode) and not node.value
    )


def _with_comments_below(source: _Text, last: int, bound: int, indent: int) -> int:
    """The last of the comment lines directly under *last* that sit at least *indent* deep."""
    for number in range(last + 1, bound):
        [line] = source.lines(number, number + 1) or [""]
        if not line.lstrip(" ").startswith("#") or len(line) - len(line.lstrip(" ")) < indent:
            break
        last = number
    return last
