"""Each channel selection of a scenario that still names a model.

A selection is a mapping listed under ``still`` or under a word of
``channel_faults``. A file that does not parse names none; its reader reports
it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import yaml

_SCENARIOS = "simulation/scenarios"
_OLD = "model"
#: What a selection names in place of a model.
_NEW = ("place", "group")
_STILL = "still"
_FAULTS = "channel_faults"
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    """One sentence per selection that names a model, in file order."""
    left: list[str] = []
    for path in sorted((root / _SCENARIOS).glob("*.yaml")):
        try:
            text = path.read_bytes().decode("utf-8")
            if _OLD not in text:
                continue
            top = yaml.compose(text, Loader=yaml.SafeLoader)
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue
        rel = path.relative_to(root).as_posix()
        left.extend(
            f"`{rel}` line {at.start_mark.line + 1}: {sentence}" for at, sentence in _stated(top)
        )
    return list(dict.fromkeys(left))  # an aliased block is met more than once


def _stated(top: yaml.Node | None) -> Iterator[tuple[yaml.Node, str]]:
    """The ``model`` key of each selection, with what to do there."""
    for where, selection in _selections(top):
        stated = {key.value: (key, value) for key, value in _entries(selection)}
        if _OLD not in stated:
            continue
        key, value = stated[_OLD]
        model = value.value if isinstance(value, yaml.ScalarNode) else "..."
        beside = [f"`{word}`" for word in _NEW if word in stated]
        yield (
            key,
            f"a selection under `{where}` names model `{model}` beside {' and '.join(beside)}; "
            "delete `model`, and check that what is left selects the channels you mean"
            if beside
            else f"a selection under `{where}` names model `{model}`; name the place or the "
            "group that holds its channels instead, `place: <place>` or `group: <group>`",
        )


def _selections(top: yaml.Node | None) -> Iterator[tuple[str, yaml.MappingNode]]:
    """Each selection the scenario states, with the key it is listed under."""
    for name, value in _top(top):
        if name.value == _STILL:
            lists = [(_STILL, value)]
        elif name.value == _FAULTS:
            lists = [(f"{_FAULTS}.{word.value}", listed) for word, listed in _entries(value)]
        else:
            continue
        for where, listed in lists:
            for item in listed.value if isinstance(listed, yaml.SequenceNode) else [listed]:
                if isinstance(item, yaml.MappingNode):
                    yield where, item


def _entries(
    node: yaml.Node, inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The entries of the mapping *node*, those it merges in with ``<<`` included.

    A mapping that merges itself, one of those *inside* names by id, adds nothing.
    """
    if id(node) in inside:
        return
    inside = (*inside, id(node))
    if isinstance(node, yaml.SequenceNode):
        for merged in node.value:
            yield from _entries(merged, inside)
    elif isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            if key.tag == _MERGE_TAG:
                yield from _entries(value, inside)
            elif isinstance(key, yaml.ScalarNode):
                yield key, value


def _top(node: yaml.Node | None) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The entries of a file's top-level mapping; a file of another shape has none."""
    if isinstance(node, yaml.MappingNode):
        yield from _entries(node)
