"""Each ``channel_faults`` entry of a scenario that is still keyed by an address.

An entry keyed by a fault word is in the current form, whatever it holds; one
holding a list is a word the scenario reader judges. Every other entry is
named by its file and line. A file that does not parse names none; its reader
reports it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import yaml

_SCENARIOS = "simulation/scenarios"
_BLOCK = "channel_faults"
#: The words a channel fault is stated with.
_WORDS = ("stuck", "frozen", "disconnected", "unreachable")
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    """One sentence per entry still keyed by an address, in file order."""
    left: list[str] = []
    for path in sorted((root / _SCENARIOS).glob("*.yaml")):
        try:
            text = path.read_bytes().decode("utf-8")
            if _BLOCK not in text:
                continue
            top = yaml.compose(text, Loader=yaml.SafeLoader)
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue
        rel = path.relative_to(root).as_posix()
        said = set()  # an entry merged in twice is met twice
        for name, block in top.value if isinstance(top, yaml.MappingNode) else ():
            if name.value != _BLOCK:
                continue
            for key, value in _entries(block):
                at = key.start_mark
                if key.value in _WORDS or at.index in said:
                    continue
                said.add(at.index)
                left.append(
                    f"`{rel}` line {at.line + 1}: `{_BLOCK}` states `{key.value}: {value.value}`; "
                    + (
                        f"list the address under its word, `{value.value}: [{key.value}]`"
                        if value.value in _WORDS
                        else "that is not a fault word, so list the address under the one you "
                        f"mean ({', '.join(f'`{word}`' for word in _WORDS)}), or delete the entry"
                    )
                )
    return left


def _entries(
    block: yaml.Node, inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.ScalarNode]]:
    """The entries of *block* that hold a scalar, those it merges in with ``<<`` included.

    A mapping that merges itself, one of those *inside* names by id, adds nothing.
    """
    if id(block) in inside:
        return
    inside = (*inside, id(block))
    if isinstance(block, yaml.SequenceNode):
        for merged in block.value:
            yield from _entries(merged, inside)
    elif isinstance(block, yaml.MappingNode):
        for key, value in block.value:
            if key.tag == _MERGE_TAG:
                yield from _entries(value, inside)
            elif isinstance(key, yaml.ScalarNode) and isinstance(value, yaml.ScalarNode):
                yield key, value
