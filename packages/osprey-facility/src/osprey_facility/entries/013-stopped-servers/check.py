"""Each simulated server a scenario still stops with ``stopped_servers``.

A list that names no server is named once, as a key to delete. A file that does
not parse names none; its reader reports it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import yaml

_SCENARIOS = "simulation/scenarios"
_OLD = "stopped_servers"
_NEW = "channel_faults.unreachable"
#: The server of a model was named ``sim-<model>``; one more server, the
#: texture server, held every channel no simulated model owned.
_PREFIX = "sim-"
_TEXTURE = "sim-texture"
_MERGE_TAG = "tag:yaml.org,2002:merge"
_NULL_TAG = "tag:yaml.org,2002:null"


def remaining(root: Path) -> list[str]:
    """One sentence per server a scenario still stops, in file order."""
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
    """Each server under ``stopped_servers``, with what to do there."""
    for name, value in _top(top):
        if name.value != _OLD:
            continue
        listed = value.value if isinstance(value, yaml.SequenceNode) else [value]
        servers = [
            node for node in listed if isinstance(node, yaml.ScalarNode) and node.tag != _NULL_TAG
        ]
        if not servers:
            yield name, f"`{_OLD}` names no server; delete it"
        for server in servers:
            yield server, _server(server.value)


def _server(server: str) -> str:
    if server == _TEXTURE:
        served = "the channels it means, of those no simulated model owns,"
    elif server.startswith(_PREFIX) and server != _PREFIX:
        served = f"the channels it means, of those model `{server.removeprefix(_PREFIX)}` owns,"
    else:
        return (
            f"`{_OLD}` names `{server}`, which is no simulated server; delete it, or list the "
            f"channels it means under `{_NEW}`"
        )
    return (
        f"`{_OLD}` names `{server}`; list {served} under `{_NEW}`, by address or by a "
        "selection such as `{place: <place>}`"
    )


def _entries(node: yaml.Node) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The entries of the mapping *node*, those it merges in with ``<<`` included."""
    if isinstance(node, yaml.SequenceNode):
        for merged in node.value:
            yield from _entries(merged)
    elif isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            if key.tag == _MERGE_TAG:
                yield from _entries(value)
            elif isinstance(key, yaml.ScalarNode):
                yield key, value


def _top(node: yaml.Node | None) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The entries of a file's top-level mapping; a file of another shape has none."""
    if isinstance(node, yaml.MappingNode):
        yield from _entries(node)
