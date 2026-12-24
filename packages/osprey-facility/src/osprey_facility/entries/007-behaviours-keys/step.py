"""Rename a behaviour's ``nominal`` to ``start``.

A behaviour is the mapping under an address in ``simulation/behaviours.yaml``,
or the ``simulation`` mapping of a record in ``records/channels.yaml``. Only
the key's own characters change. Left untouched, for the by-hand entry to name:
a behaviour that states ``start`` as well or ``nominal`` twice, a key written
with an anchor, a tag or an escape, and a file that is a symbolic link, lies
under one, or lies in another git repository. A file that does not parse is
left for its reader to report.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

_BEHAVIOURS = "simulation/behaviours.yaml"
_CHANNELS = "records/channels.yaml"
_OLD = "nominal"
_NEW = "start"
#: Without a match the file states no old key, and is not parsed.
_MENTION = re.compile(rf"\b{_OLD}[\"']?\s*:")


def plan(root: Path) -> dict[str, bytes | None]:
    changes: dict[str, bytes | None] = {}
    for rel in (_BEHAVIOURS, _CHANNELS):
        path = root / rel
        if not path.is_file() or not _owned(path):
            continue
        try:
            text = path.read_bytes().decode("utf-8")
            renamed = _rename(rel, text)
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue
        if renamed != text:
            changes[rel] = renamed.encode("utf-8")
    return changes


def _owned(path: Path) -> bool:
    """Whether *path* is a file of this repository, reached through no link."""
    directory = path.parent
    return not (path.is_symlink() or directory.is_symlink() or os.path.lexists(directory / ".git"))


def _rename(rel: str, text: str) -> str:
    if not _MENTION.search(text):
        return text
    spans = set()  # an aliased behaviour is met more than once
    for behaviour in _behaviours(rel, yaml.compose(text, Loader=yaml.SafeLoader)):
        keys = [key for key, _value in behaviour.value if isinstance(key, yaml.ScalarNode)]
        old = [key for key in keys if key.value == _OLD]
        if len(old) == 1 and not any(key.value == _NEW for key in keys):
            spans.add((old[0].start_mark.index, old[0].end_mark.index))
    for begin, end in sorted(spans, reverse=True):
        written = text[begin:end]
        if written.strip("\"'") == _OLD:
            text = text[:begin] + written.replace(_OLD, _NEW) + text[end:]
    return text


def _behaviours(rel: str, document: yaml.Node | None) -> Iterator[yaml.MappingNode]:
    """Each behaviour the file *rel* states."""
    if rel == _BEHAVIOURS:
        pairs = document.value if isinstance(document, yaml.MappingNode) else []
    else:
        rows = document.value if isinstance(document, yaml.SequenceNode) else []
        pairs = [
            (key, value)
            for row in rows
            if isinstance(row, yaml.MappingNode)
            for key, value in row.value
            if isinstance(key, yaml.ScalarNode) and key.value == "simulation"
        ]
    yield from (value for _key, value in pairs if isinstance(value, yaml.MappingNode))
