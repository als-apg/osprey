"""Each scenario that still states the ``start`` mark.

The start set is the deployment's. Its profile lies outside this tree, so the
check sees the mark alone and the sentence states both halves of the move. A
file that does not parse names none; its reader reports it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import yaml

_SCENARIOS = "simulation/scenarios"
_OLD = "start"
_NEW = "simulation.default_scenarios"
_MERGE_TAG = "tag:yaml.org,2002:merge"
_BOOL_TAG = "tag:yaml.org,2002:bool"
#: How YAML spells the value that marked a scenario; any other marked nothing.
_TRUE = ("true", "yes", "on")


def remaining(root: Path) -> list[str]:
    """One sentence per scenario that states ``start``, in file order."""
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
            f"`{rel}` line {at.start_mark.line + 1}: {sentence}"
            for at, sentence in _stated(top, path.stem)
        )
    return list(dict.fromkeys(left))  # an aliased block is met more than once


def _stated(top: yaml.Node | None, scenario: str) -> Iterator[tuple[yaml.Node, str]]:
    """The top-level ``start`` of the file, with what to do there."""
    for key, value in _top(top):
        if key.value != _OLD:
            continue
        if value.tag == _BOOL_TAG and value.value.lower() in _TRUE:
            yield (
                key,
                f"`{_OLD}` puts the scenario in the start set; list `{scenario}` under "
                f"`{_NEW}` in the profile of each deployment that starts with it, then "
                f"delete `{_OLD}`",
            )
        else:
            yield key, f"`{_OLD}` does not put the scenario in the start set; delete it"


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
