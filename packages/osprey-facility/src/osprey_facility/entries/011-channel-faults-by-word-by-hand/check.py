"""Each ``channel_faults`` entry of a scenario that is still keyed by an address.

An entry keyed by a fault word is in the current form, whatever it holds; one
holding a list of channels is a word the scenario reader judges. Every other
entry is named by its file and line, and a scenario that cannot be read by its
file when it seems to hold one.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

_SCENARIOS = "simulation/scenarios"
_BLOCK = "channel_faults"
#: The words a channel fault is stated with.
_WORDS = ("stuck", "frozen", "disconnected", "unreachable")
#: The block's word in a scenario that cannot be read.
_SEEMS = re.compile(rf"(?<![\w/-]){_BLOCK}(?![\w/-])")
#: An entry of such a scenario that is keyed by an address, or a fault word that is no key.
_KEYED = re.compile(
    rf"""(?:[\s{{,"'][^\s{{}},:"']+:[^\s{{}},"']+["']?\s*:(?=[\s,}}"']|$)|(?<![\w/-])(?:{"|".join(_WORDS)})(?![\w/-])(?!["']?\s*:))"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    """One sentence per entry still keyed by an address, in file order."""
    left: list[str] = []
    for path in sorted((root / _SCENARIOS).glob("*.yaml")):
        rel = path.relative_to(root).as_posix()
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        try:
            top = yaml.compose(raw.decode("utf-8"), Loader=yaml.SafeLoader)
        except (yaml.YAMLError, ValueError, OverflowError):
            top = None
        if not isinstance(top, yaml.MappingNode):
            text = _COMMENT.sub(r"\1", raw.replace(b"\0", b"").decode("utf-8", errors="ignore"))
            listed = top.value if isinstance(top, yaml.SequenceNode) else []
            if any(any(_keyed(item)) for item in listed) or (
                _SEEMS.search(text) and _KEYED.search(text)
            ):
                left.append(
                    f"`{rel}` cannot be read and seems to state a channel under `{_BLOCK}` "
                    "that is not listed under a fault word; repair it"
                )
            continue
        said = set()  # an entry merged in twice is met twice
        for key, value in _keyed(top):
            at = key.start_mark
            if at.index in said:
                continue
            said.add(at.index)
            words = ", ".join(f"`{word}`" for word in _WORDS)
            if not isinstance(value, yaml.ScalarNode):
                sentence = (
                    f"`{key.value}` under `{_BLOCK}` is no fault word; list the address under the "
                    f"one you mean ({words}), or delete the entry"
                )
            elif value.value in _WORDS:
                sentence = (
                    f"`{_BLOCK}` states `{key.value}: {value.value}`; "
                    f"list the address under its word, `{value.value}: [{key.value}]`"
                )
            else:
                sentence = (
                    f"`{_BLOCK}` states `{key.value}: {value.value}`; that is not a fault word, so "
                    f"list the address under the one you mean ({words}), or delete the entry"
                )
            left.append(f"`{rel}` line {at.line + 1}: {sentence}")
    return left


def _keyed(top: yaml.Node) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """Each entry of the scenario *top* that is keyed by anything but a fault word."""
    for block in _blocks(top):
        yield from (entry for entry in _entries(block) if entry[0].value not in _WORDS)


def _blocks(top: yaml.Node, inside: tuple[int, ...] = ()) -> list[yaml.Node]:
    """What the scenario *top* states under the block's name; what a merge brings in, if nothing."""
    if id(top) in inside:
        return []
    inside = (*inside, id(top))
    if isinstance(top, yaml.SequenceNode) and len(inside) > 1:
        return next(filter(None, (_blocks(merged, inside) for merged in top.value)), [])
    pairs = top.value if isinstance(top, yaml.MappingNode) else []
    return [value for key, value in pairs if key.value == _BLOCK] or next(
        filter(None, (_blocks(value, inside) for key, value in pairs if key.tag == _MERGE_TAG)), []
    )


def _entries(
    block: yaml.Node, inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The entries of *block*, those it merges in with ``<<`` included, but no list of channels.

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
            elif isinstance(key, yaml.ScalarNode) and not _lists_channels(value):
                yield key, value


def _lists_channels(value: yaml.Node) -> bool:
    """Whether *value* is a list that holds more than fault words."""
    return isinstance(value, yaml.SequenceNode) and not (
        value.value and all(getattr(item, "value", None) in _WORDS for item in value.value)
    )
