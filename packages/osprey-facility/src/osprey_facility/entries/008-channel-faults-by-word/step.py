"""Key each scenario's ``channel_faults`` by the fault word, not by the address.

``{<address>: <word>}`` becomes ``{<word>: [<address>, ...]}``, the words and
the addresses under each in the order the file states them. The block is
written in block style, whatever style it had, each address with the comment
that ended its line and the comments directly above it; blank lines in the
block go, and every byte outside it stays. An entry whose word is no fault
word, or whose key is not a string, stays as it is for the by-hand entry to
name.

A whole block is left when it states a fault word as a key already, an address
twice, an anchor, an alias, a tag or a value that is not a single-line scalar,
and so is a file that is a symbolic link, lies under one or lies in another
git repository. A file that does not parse is left for its reader to report.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_SCENARIOS = "simulation/scenarios"
_BLOCK = "channel_faults"
#: The words a channel fault is stated with.
_WORDS = ("stuck", "frozen", "disconnected", "unreachable")
_STR_TAG = "tag:yaml.org,2002:str"
_COMMENT = re.compile(r"#[^\r\n]*")
_STEP = 2


class _Left(Exception):
    """The block holds a form the step does not rewrite; the file is left as it is."""


def plan(root: Path) -> dict[str, bytes | None]:
    changes: dict[str, bytes | None] = {}
    if not _owned(root):
        return changes
    for path in sorted((root / _SCENARIOS).glob("*.yaml")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_bytes().decode("utf-8")
            rewritten = _by_word(text) if _BLOCK in text else text
        except (_Left, OSError, yaml.YAMLError, ValueError, OverflowError, RecursionError):
            # The last: a block that holds itself has no end to compare.
            continue
        if rewritten != text:
            changes[path.relative_to(root).as_posix()] = rewritten.encode("utf-8")
    return changes


def _owned(root: Path) -> bool:
    """Whether the scenario directory belongs to this repository and is reached through no link."""
    directory = root / _SCENARIOS
    return not any(
        path.is_symlink() or os.path.lexists(path / ".git")
        for path in (directory.parent, directory)
    )


def _by_word(text: str) -> str:
    """*text* with its ``channel_faults`` keyed by word."""
    try:
        document = yaml.safe_load(text)
    except _UNREADABLE as unreadable:
        raise _Left from unreadable
    top = yaml.compose(text, Loader=yaml.SafeLoader)
    if not isinstance(top, yaml.MappingNode) or top.flow_style:
        return text
    blocks = [pair for pair in top.value if pair[0].value == _BLOCK]
    if len(blocks) != 1 or not isinstance(blocks[0][1], yaml.MappingNode):
        return text
    [(name, block)] = blocks
    if not any(_moves(key, value) for key, value in block.value):
        return text
    keys = [key.value for key, _value in block.value]
    if len({str(key) for key in keys}) != len(keys) or any(key in _WORDS for key in keys):
        raise _Left

    lines, end = _written(text, name, block)
    newline = "\r\n" if "\r\n" in text else "\n"
    after = text[: name.start_mark.index] + newline.join(lines) + text[end:]
    if yaml.safe_load(after) != _expected(document):
        raise _Left
    return after


def _moves(key: yaml.Node, value: yaml.Node) -> bool:
    return key.tag == value.tag == _STR_TAG and value.value in _WORDS


def _expected(document: dict) -> dict:
    """The document the rewritten text must parse to."""
    faults: dict = {}
    for key, word in document[_BLOCK].items():
        if isinstance(key, str) and word in _WORDS:
            faults.setdefault(word, []).append(key)
        else:
            faults[key] = word
    return {**document, _BLOCK: faults}


def _written(text: str, name: yaml.Node, block: yaml.MappingNode) -> tuple[list[str], int]:
    """The lines of the block keyed by word, and the index in *text* they reach up to."""
    flow = bool(block.flow_style)
    column = name.start_mark.column + _STEP if flow else block.value[0][0].start_mark.column

    # ``above`` holds the comment lines waiting for the entry they stand over.
    head, above = _gap(text, name.end_mark.index, block.value[0][0].start_mark.index, ":{")
    # One group of lines per word or entry left, in the order each first appears.
    groups: dict[str, list[str]] = {}
    for number, (key, value) in enumerate(block.value):
        stated, said = _entry(text, key, value)
        last = number == len(block.value) - 1
        if not last:
            until = block.value[number + 1][0].start_mark.index
        else:
            until = block.end_mark.index if flow else _line_end(text, value.end_mark.index)
        beside, below = _gap(text, value.end_mark.index, until, ",}" if flow else "")
        if _moves(key, value):
            group = groups.setdefault(value.value, [_line(column, f"{value.value}:")])
            indent, line = column + _STEP, f"- {stated}"
        else:
            group = groups.setdefault(f"{stated}:", [])
            indent, line = column, f"{stated}: {said}".rstrip()
        group.extend(_line(indent, comment) for comment in above)
        group.append(_line(indent, line, beside))
        above = below

    end = _line_end(text, block.end_mark.index) if flow else until
    if flow:
        closing, _none = _gap(text, block.end_mark.index, end, "")
        if head and closing:
            above.append(closing)
        head = head or closing
    header = text[name.start_mark.index : name.end_mark.index]
    lines = [_line(0, f"{header}:", head)]
    lines.extend(line for group in groups.values() for line in group)
    lines.extend(_line(column, comment) for comment in above)
    return lines, end


def _entry(text: str, key: yaml.Node, value: yaml.Node) -> tuple[str, str]:
    """An entry's key and value as the file writes them, both on one line."""
    if not isinstance(key, yaml.ScalarNode) or not isinstance(value, yaml.ScalarNode):
        raise _Left
    begin, end = key.start_mark.index, value.end_mark.index
    between = text[key.end_mark.index : value.start_mark.index]
    stated, said = text[begin : key.end_mark.index], text[value.start_mark.index : end]
    if between.strip(" \t") != ":" or "\n" in text[begin:end]:
        raise _Left
    if stated.startswith(("&", "!")) or said.startswith(("&", "!")):
        raise _Left
    return stated, said


def _gap(text: str, begin: int, end: int, marks: str) -> tuple[str, list[str]]:
    """The comment that ends the line at *begin*, and those on the lines below, up to *end*.

    Between two entries stand only white space, comments and the punctuation *marks*.
    """
    gap = text[begin:end]
    if _COMMENT.sub("", gap).translate(str.maketrans("", "", marks)).strip():
        raise _Left
    first, *rest = gap.split("\n")
    beside, *below = [
        match.group().rstrip() if (match := _COMMENT.search(line)) else ""
        for line in (first, *rest)
    ]
    return beside, [comment for comment in below if comment]


def _line_end(text: str, index: int) -> int:
    """Where the line holding *index* ends, before its line ending."""
    match = re.compile(r"[^\r\n]*").match(text, index)
    return match.end() if match else index


def _line(indent: int, body: str, comment: str = "") -> str:
    return " " * indent + body + (f"  {comment}" if comment else "")
