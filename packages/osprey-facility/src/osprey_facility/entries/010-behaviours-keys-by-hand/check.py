"""Each behaviour that still states its start value as ``nominal``.

A behaviour is the mapping under an address in ``simulation/behaviours.yaml``,
or the ``simulation`` mapping of a record in ``records/channels.yaml``. A file
that does not parse names none; its reader reports it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

_BEHAVIOURS = "simulation/behaviours.yaml"
_CHANNELS = "records/channels.yaml"
_OLD = "nominal"
_NEW = "start"
#: Without a match the file states no old key, and is not parsed.
_MENTION = re.compile(rf"\b{_OLD}\b")
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    """One sentence per ``nominal`` still stated, in file order."""
    left: list[str] = []
    for rel in (_BEHAVIOURS, _CHANNELS):
        try:
            text = (root / rel).read_bytes().decode("utf-8")
            if not _MENTION.search(text):
                continue
            document = yaml.compose(text, Loader=yaml.SafeLoader)
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue
        said = set()  # an aliased behaviour is met more than once
        for address, behaviour in _behaviours(rel, document):
            keys = list(_keys(behaviour))
            both = any(key.value == _NEW for key in keys)
            for key in keys:
                at = key.start_mark
                if key.value != _OLD or at.index in said:
                    continue
                said.add(at.index)
                left.append(
                    f"`{rel}` line {at.line + 1}: `{address}` states both `{_OLD}` and `{_NEW}`; "
                    f"keep the value you mean as `{_NEW}` and delete `{_OLD}`"
                    if both
                    else f"`{rel}` line {at.line + 1}: `{address}` states `{_OLD}`; "
                    f"rename the key to `{_NEW}`"
                )
    return left


def _keys(behaviour: yaml.Node) -> Iterator[yaml.ScalarNode]:
    """The keys *behaviour* states, those it merges in with ``<<`` included."""
    if isinstance(behaviour, yaml.SequenceNode):
        for merged in behaviour.value:
            yield from _keys(merged)
    elif isinstance(behaviour, yaml.MappingNode):
        for key, value in behaviour.value:
            if key.tag == _MERGE_TAG:
                yield from _keys(value)
            elif isinstance(key, yaml.ScalarNode):
                yield key


def _behaviours(rel: str, document: yaml.Node | None) -> Iterator[tuple[str, yaml.MappingNode]]:
    """Each behaviour the file *rel* states, with its channel's address."""
    if rel == _BEHAVIOURS:
        for key, value in document.value if isinstance(document, yaml.MappingNode) else ():
            if isinstance(value, yaml.MappingNode):
                yield str(key.value), value
        return
    for row in document.value if isinstance(document, yaml.SequenceNode) else ():
        if not isinstance(row, yaml.MappingNode):
            continue
        fields = {key.value: value for key, value in row.value if isinstance(key, yaml.ScalarNode)}
        named, behaviour = fields.get("id"), fields.get("simulation")
        if isinstance(behaviour, yaml.MappingNode):
            address = named.value if isinstance(named, yaml.ScalarNode) else "a record without `id`"
            yield address, behaviour
