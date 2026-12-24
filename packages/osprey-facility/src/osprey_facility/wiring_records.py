"""A wiring record's channels, node, quantity and id.

A wiring record is one model quantity of a node. Its key is the model, the
node (``on``) and the quantity: the ``element`` or ``slices`` it names and its
``engine`` block. :func:`wiring_id` writes the key as the id fixes and
refusals name a record by, ``<model>/<node>/<quantity>``; nothing reads a
field back out of an id.

The node of a record that states no ``on`` is the node its channels share
(:func:`shared_node`): the ``on`` of every channel under ``inputs`` and
``reads``, when they all name one.

An engine that serves one variable per channel reads a model's records
through :func:`one_input_channels`, and one record through
:func:`described_channel`.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from typing import Any

from osprey_connectors.simulation.engines import BARE_QUANTITY_WORDS, wired_channels
from osprey_facility import source_tree
from osprey_facility.errors import FacilityBuildError

__all__ = [
    "INPUTS",
    "READS",
    "channel_entries",
    "described_channel",
    "is_retired",
    "is_retired_fix",
    "entry_addresses",
    "node_text",
    "one_input_channels",
    "record_channels",
    "same_element_quantity",
    "shared_node",
    "target_key",
    "wiring_id",
]

#: The record key listing the written channels a quantity is set from.
INPUTS = "inputs"
#: The record key listing the channels a quantity is read back on.
READS = "reads"


def channel_entries(record: Mapping[str, Any]) -> Iterator[tuple[str, int, dict[str, Any]]]:
    """Each channel entry of a record as ``(side, position, entry)``.

    ``side`` is :data:`INPUTS` or :data:`READS`; an entry that is no mapping,
    and a side that is no list, are left out.
    """
    for side in (INPUTS, READS):
        stated = record.get(side)
        if not isinstance(stated, list | tuple):
            continue
        for position, entry in enumerate(stated):
            if isinstance(entry, dict):
                yield side, position, entry


def is_retired(entry: Any) -> bool:
    """Whether a wiring record, or what a wiring fix states, is in the form of one record per address."""
    return isinstance(entry, Mapping) and any(key in entry for key in ("address", "also", "sum"))


def is_retired_fix(fix: Any) -> bool:
    """Whether a wiring fix states a record in the form of one record per address.

    A fix that sets or adds ``address``, ``also`` or ``sum`` does, and so does
    an ``add`` whose record states neither ``inputs`` nor ``reads``: the
    earlier form took the one address of such a record from the fix's id.
    """
    if not isinstance(fix, Mapping) or fix.get("kind") != "wiring":
        return False
    if fix.get("op") != "add":
        return fix.get("op") == "set" and is_retired(fix.get("fields"))
    record = fix.get("record")
    return is_retired(record) or (
        isinstance(record, Mapping) and INPUTS not in record and READS not in record
    )


def entry_addresses(entry: Mapping[str, Any]) -> list[str]:
    """The addresses of one channel entry: its ``address``, then each of its ``also``."""
    also = entry.get("also")
    stated = [entry.get("address"), *(also if isinstance(also, list | tuple) else ())]
    return [address for address in stated if isinstance(address, str)]


def record_channels(record: Mapping[str, Any]) -> list[str]:
    """The ``address`` of each input, then of each read, of a record; each once."""
    stated = [entry.get("address") for _side, _position, entry in channel_entries(record)]
    return list(dict.fromkeys(address for address in stated if isinstance(address, str)))


def node_text(on: Any) -> str | None:
    """The id of the device or place an ``on`` names; ``None`` when it names neither or both."""
    if not isinstance(on, Mapping):
        return None
    named = [on.get(kind) for kind in ("device", "place") if on.get(kind) is not None]
    return str(named[0]) if len(named) == 1 else None


def target_key(record: Mapping[str, Any]) -> str:
    """What tells two quantities of one node apart: the elements and the engine block."""
    slices = record.get("slices")
    elements = [
        entry.get("element") if isinstance(entry, Mapping) else entry
        for entry in (slices if isinstance(slices, list | tuple) else ())
    ]
    return json.dumps(
        [record.get("element"), elements, record.get("engine")], sort_keys=True, default=str
    )


def _element_quantity(record: Mapping[str, Any]) -> tuple[frozenset[str], str] | None:
    """The elements a record names and the engine quantity it is on them.

    Returns:
        The names of its ``element`` or of its ``slices``, and what its engine
        block states beside the words a record id writes bare, as text: those
        words name a plane or a signal, and the others name the quantity of
        the element in every engine. ``None`` for a record that names no
        element, and for one whose engine block states a ``signal`` or no
        other word: a held setting is a quantity of its own, however many
        records state the same block.
    """
    block = record.get("engine")
    if not isinstance(block, Mapping) or block.get("signal") is not None:
        return None
    words = {
        word: value
        for word, value in block.items()
        if word not in BARE_QUANTITY_WORDS and value is not None
    }
    if not words:
        return None
    slices = record.get("slices")
    named = [record.get("element")] + [
        entry.get("element") if isinstance(entry, Mapping) else entry
        for entry in (slices if isinstance(slices, list | tuple) else ())
    ]
    elements = frozenset(str(name) for name in named if name is not None)
    if not elements:
        return None
    return elements, _quantity({"engine": words})


def same_element_quantity(first: Mapping[str, Any], second: Mapping[str, Any]) -> str | None:
    """The element quantity two records both name, as ``<elements>.<quantity>``; ``None`` for none.

    Two records name one element quantity when their engine blocks state the
    same words, a plane aside, and an element one names, alone or as a slice,
    is an element the other names.
    """
    one, other = _element_quantity(first), _element_quantity(second)
    if one is None or other is None or one[1] != other[1]:
        return None
    common = sorted(one[0] & other[0])
    return f"{'+'.join(common)}.{one[1]}" if common else None


def _quantity(record: Mapping[str, Any]) -> str:
    """A record's quantity as text: ``<element>.<attribute>[<index>]``, ``<element>.<axis>``, ...

    The element is the record's ``element``, or its first slice's with ``+<n>``
    for the ``n`` further slices. The engine block follows: ``attribute`` with
    its ``index`` in brackets, the ``axis`` and the ``signal`` bare, then every
    other word as ``<key>=<value>``, sorted by key. A record naming neither an
    element nor an engine word is ``value``.
    """
    parts: list[str] = []
    element = record.get("element")
    slices = record.get("slices")
    if isinstance(element, str) and element:
        parts.append(element)
    elif isinstance(slices, list | tuple) and slices:
        first = slices[0].get("element") if isinstance(slices[0], Mapping) else slices[0]
        more = len(slices) - 1
        parts.append(f"{first}+{more}" if more else str(first))
    block = record.get("engine")
    words = dict(block) if isinstance(block, Mapping) else {}
    attribute = words.pop("attribute", None)
    index = words.pop("index", None)
    if attribute is not None:
        parts.append(f"{attribute}[{index}]" if index is not None else str(attribute))
    elif index is not None:
        parts.append(f"[{index}]")
    bare = [words.pop(word, None) for word in BARE_QUANTITY_WORDS]
    parts.extend(str(value) for value in bare if value is not None)
    parts.extend(f"{key}={words[key]}" for key in sorted(words, key=str))
    return ".".join(parts) or "value"


def wiring_id(model: str, node: str, record: Mapping[str, Any]) -> str:
    """The id of a model's record on a node: ``<model>/<node>/<quantity>``."""
    return f"{model}/{node}/{_quantity(record)}"


def shared_node(
    record: Mapping[str, Any], nodes: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """The node a record's quantity is on, and why it has none.

    Args:
        record: A wiring record.
        nodes: The ``on`` each channel states, by address.

    Returns:
        ``(on, None)`` for the record's own ``on`` or the one node every
        channel under ``inputs`` and ``reads`` is on; else ``(None, reason)``,
        the reason naming the channel on no node or the nodes the channels
        are spread over.
    """
    stated = record.get("on")
    if stated is not None:
        return (dict(stated), None) if isinstance(stated, Mapping) else (None, "`on` is no mapping")
    channels = record_channels(record)
    if not channels:
        return None, "it names no channel and states no `on`"
    found: dict[str, dict[str, Any]] = {}
    for address in channels:
        text = node_text(nodes.get(address))
        if text is None:
            return None, f"{address} is on no device or place"
        found.setdefault(text, dict(nodes[address]))
    if len(found) > 1:
        return None, f"its channels are on {', '.join(sorted(found))}"
    return next(iter(found.values())), None


def _attributes(record: Any) -> dict[str, Any]:
    """The fields of a record read by attribute, whether its class or the object states them."""
    dump = getattr(record, "model_dump", None)
    if callable(dump):
        return dict(dump(exclude_none=True))
    fields = {name: getattr(record, name) for name in dir(record) if not name.startswith("_")}
    return {name: value for name, value in fields.items() if not callable(value)}


def described_channel(record: Any) -> dict[str, Any]:
    """The channel entry an engine describes a record by.

    The record's written entry when it has inputs, else its first read, as
    :func:`~osprey_connectors.simulation.engines.wired_channels` lists them.

    Args:
        record: One wiring record, read by key or by attribute.

    Returns:
        The entry; a record naming no channel gives its own fields under its
        ``id`` as ``address``.

    Raises:
        ValueError: ``record`` states ``address``: one channel's entry, or a
            record of the retired form, and no wiring record.
    """
    stated = dict(record) if isinstance(record, Mapping) else _attributes(record)
    listed = wired_channels([stated])
    return listed[0] if listed else {**stated, "address": stated.get("id")}


def one_input_channels(wiring: Any, *, engine: str) -> list[dict[str, Any]]:
    """A model's wiring channel by channel, for an engine that sums no inputs.

    Args:
        wiring: The model's wiring records, each read by key or by attribute.
        engine: The engine's name, for the refusal.

    Returns:
        The entries of
        :func:`~osprey_connectors.simulation.engines.wired_channels`: each
        record's one input, then its reads.

    Raises:
        FacilityBuildError: ``engine-invalid`` naming the first wiring record
            that states more than one input, or an input with a weight.
    """
    channels = wired_channels(wiring or ())
    for entry in channels:
        if entry.get("direction") != "write":
            continue
        inputs = entry.get("inputs") or []
        if entry.get("held") or entry.get("mixed") or len(inputs) > 1:
            names = ", ".join(str(item.get("address")) for item in inputs) or str(entry["address"])
            raise FacilityBuildError(
                "engine-invalid",
                str(entry.get("id")),
                [source_tree.path("models")],
                f"give the record one input of weight 1; the {engine} engine sums no inputs",
                record_kind="wiring",
                detail=f"states the inputs {names}; the {engine} engine takes one, unweighted",
            )
    return channels
