"""Each scenario that still states the ``start`` or the ``start_on`` mark.

``start: true`` put a scenario in the start set of every simulator, ``start_on``
in that of the simulators it lists. The start set is the deployment's. Its
profile lies outside this tree, so the check sees the mark alone and the
sentence states both halves of the move. A scenario that cannot be read is named
when it seems to state a mark.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

_SCENARIOS = "simulation/scenarios"
_START = "start"
_START_ON = "start_on"
_NEW = "simulation.default_scenarios"
#: The simulators a deployment can run.
_TARGETS = ("va", "standin")
#: A mark in a scenario that cannot be read, outside a comment.
_MENTION = re.compile(rf"""(?<![\w/-])({_START}|{_START_ON})["']?\s*:""")
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_MERGE_TAG = "tag:yaml.org,2002:merge"
_NULL_TAG = "tag:yaml.org,2002:null"
_BOOL_TAG = "tag:yaml.org,2002:bool"
#: How YAML spells the value that marked a scenario; any other marked nothing.
_TRUE = ("true", "yes", "on")


def remaining(root: Path) -> list[str]:
    """One sentence per mark a scenario states, in file order."""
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
            text = raw.replace(b"\0", b"").decode("utf-8", errors="ignore")
            found = _MENTION.search(_COMMENT.sub(r"\1", text))
            marks = [key.value for item in _listed(top) for key, _ in _top(item)]
            marks = [found[1]] if found else [mark for mark in marks if mark in (_START, _START_ON)]
            left.extend(
                f"`{rel}` cannot be read and seems to state `{mark}`; repair it" for mark in marks[:1]
            )
            continue
        left.extend(
            f"`{rel}` line {at.start_mark.line + 1}: {sentence}"
            for at, sentence in _stated(top, path.stem)
        )
    return list(dict.fromkeys(left))  # an aliased block is met more than once


def _listed(top: yaml.Node | None) -> list[yaml.Node]:
    """The items of a file that holds a list where one scenario belongs."""
    return top.value if isinstance(top, yaml.SequenceNode) else []


def _stated(top: yaml.Node | None, scenario: str) -> Iterator[tuple[yaml.Node, str]]:
    """Each mark at the top of the file, with what to do there."""
    for key, value in _top(top):
        if key.value == _START:
            marked = value.tag == _BOOL_TAG and value.value.lower() in _TRUE
            yield key, _what_to_do(_START, _TARGETS if marked else (), scenario)
        elif key.value == _START_ON:
            named = _named(value)
            if named is None:
                yield (
                    key,
                    f"`{_START_ON}` is no list of `va` and `standin`; list `{scenario}` under "
                    f"`{_NEW}` where you want it started, then delete `{_START_ON}`",
                )
            else:
                yield key, _what_to_do(_START_ON, named, scenario)


def _named(value: yaml.Node) -> tuple[str, ...] | None:
    """The simulators a ``start_on`` lists; ``None`` for one that is no list of simulators."""
    if value.tag == _NULL_TAG:
        return ()
    if not isinstance(value, yaml.SequenceNode):
        return None
    listed = [item.value for item in value.value if isinstance(item, yaml.ScalarNode)]
    if not listed or len(listed) < len(value.value) or not set(listed) <= set(_TARGETS):
        return None
    return tuple(target for target in _TARGETS if target in listed)


def _what_to_do(mark: str, targets: tuple[str, ...], scenario: str) -> str:
    """What the *mark* that names *targets* says, and the change it needs."""
    if not targets:
        return f"`{mark}` does not put the scenario in the start set; delete it"
    if targets == _TARGETS:
        does, where = "in the start set", f"`{_NEW}`"
    else:
        [target] = targets
        does, where = f"in the start set of `{target}` alone", f"`{target}` of `{_NEW}`"
    return (
        f"`{mark}` puts the scenario {does}; list `{scenario}` under {where} in the profile of "
        f"each deployment that starts with it, then delete `{mark}`"
    )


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
