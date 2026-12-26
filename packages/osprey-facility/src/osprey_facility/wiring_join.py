"""Join what each channel of a model names into one wiring record per quantity.

An importer works out, one channel at a time, the element or slices and the
engine block the channel reads or sets. A wiring record is one quantity of a
node, so the channels of one node that name the same quantity are one record:
the setpoint, and the entries of its ``sum``, under ``inputs``, every other
channel under ``reads``. :func:`join_channels` joins them and says where each
part of a record came from; :func:`records_by_quantity` gives the records
alone.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from osprey_facility import DEFAULT_ROLE
from osprey_facility.wiring_records import (
    INPUTS,
    READS,
    node_text,
    same_element_quantity,
    target_key,
    wiring_id,
)

__all__ = ["Joined", "Joining", "join_channels", "names_quantity", "records_by_quantity"]

#: The conversion of a read that serves the model's own value.
_UNCONVERTED = {"curve": {"linear": {"gain": 1.0, "offset": 0.0}}}


@dataclass
class Joined:
    """One wiring record and the channel entries it was joined from.

    Attributes:
        record: The record.
        id: The record's id, ``<model>/<node>/<quantity>``.
        members: The position of each entry the record was joined from; the
            first is the one whose place in the list the record takes.
        sources: Per side, the position of the entry each channel came from;
            ``None`` for an input only a ``sum`` named.
        calibration: The position of the entry whose ``calibration`` is the
            record's; ``None`` when the record states none.
    """

    record: dict[str, Any]
    id: str
    members: list[int]
    sources: dict[str, list[int | None]]
    calibration: int | None = None


@dataclass
class Joining:
    """What :func:`join_channels` made of one model's channel entries.

    Attributes:
        records: The records, in the order their first channel was given.
        problems: What could not be joined, one line each.
        placed: The device given to each channel that was on no node.
        devices: The channels each such device holds, by device id.
    """

    records: list[Joined] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    placed: dict[str, str] = field(default_factory=dict)
    devices: dict[str, list[str]] = field(default_factory=dict)


def _elements(entry: Mapping[str, Any]) -> list[str]:
    """The elements an entry names, by ``element`` or by ``slices``, sorted."""
    slices = entry.get("slices")
    named = [entry.get("element")] + [
        part.get("element") if isinstance(part, Mapping) else part
        for part in (slices if isinstance(slices, list | tuple) else ())
    ]
    return sorted(str(name) for name in named if name is not None)


def join_channels(
    model: str,
    entries: Sequence[Mapping[str, Any]],
    channels: Mapping[str, Mapping[str, Any]],
    *,
    place: bool = False,
    placed: dict[str, str] | None = None,
    reads_unconverted: bool = False,
    shared: Collection[tuple[str, str]] = (),
) -> Joining:
    """Join one model's channel entries into one record per quantity of a node.

    Args:
        model: The model's name.
        entries: One entry per channel: ``address``, the element or slices
            and engine block it names, with ``also``, ``sum`` and
            ``calibration`` where they apply.
        channels: The channel record of each address, for its ``role`` and
            the node it is ``on``.
        place: Whether a channel on no node is given a device named
            ``<model>/<address>`` after the setpoint of its quantity, else
            the quantity's first read.
        placed: The device already given to a channel, by address; devices
            given here are added to it.
        reads_unconverted: Whether a read that states no ``calibration``
            serves the model's own value, so that it states one that
            converts nothing where its record states a calibration.
        shared: Each ``(node, quantity key)`` that another list states too;
            its reads keep their conversion on the read.

    Returns:
        The records, the problems and the devices given.
    """
    out = Joining(placed=placed if placed is not None else {})
    old = list(entries)

    def address_of(position: int) -> str:
        return str(old[position].get("address"))

    def node_of(address: str) -> str | None:
        return out.placed.get(address) or node_text(channels.get(address, {}).get("on"))

    def is_setpoint(address: str) -> bool:
        return bool(channels.get(address, {}).get("role", DEFAULT_ROLE) == "setpoint")

    summed = {
        value
        for entry in old
        for term in entry.get("sum") or []
        if isinstance(term, Mapping)
        for value in (term.get("address"), term.get("weight"))
        if isinstance(value, str)
    }
    held = {
        address_of(position): position
        for position, entry in enumerate(old)
        if address_of(position) in summed and not names_quantity(entry)
    }
    groups: dict[tuple[str, str], list[int]] = {}
    for position, entry in enumerate(old):
        address = address_of(position)
        if address in held:
            continue
        node = node_of(address)
        if node is None and address in channels and place:
            node = _place(model, position, old, channels, is_setpoint, out)
        key = (node if node is not None else f"\0{address}", target_key(entry))
        groups.setdefault(key, []).append(position)
    clashing: set[int] = set()
    written = [
        p for p in range(len(old)) if address_of(p) not in held and is_setpoint(address_of(p))
    ]
    for number, position in enumerate(written):
        if position in clashing:
            continue
        same = [p for p in written[number + 1 :] if same_element_quantity(old[position], old[p])]
        if same:
            clashing.update([position, *same])
            names = ", ".join(address_of(p) for p in [position, *same])
            quantity = same_element_quantity(old[position], old[same[0]])
            spans = {_text(_elements(old[p])) for p in [position, *same]}
            fix = (
                "state that quantity as one record with each of them under `inputs` (a setpoint "
                "may be an input of several records), or keep one"
                if len(spans) == 1
                else "state one record per magnet with both setpoints under `inputs`; the "
                "setpoint that feeds several magnets keeps its `endpoint_of`, or keep one"
            )
            out.problems.append(
                f"model {model}: setpoints {names} set one quantity ({quantity}); {fix}"
            )
    for key, members in groups.items():
        setpoints = [p for p in members if is_setpoint(address_of(p))]
        if clashing.intersection(setpoints):
            continue
        if len(setpoints) > 1:
            names = ", ".join(address_of(p) for p in setpoints)
            out.problems.append(
                f"model {model}: setpoints {names} are on one node and set one quantity; "
                "merge them into one record with both under `inputs`, or keep one"
            )
            continue
        lead = setpoints[0] if setpoints else members[0]
        other = [
            p
            for p in members
            if _text(old[p].get("slices")) != _text(old[lead].get("slices"))
            # A read that weighs nothing itself was served with its setpoint's weights.
            and not (
                setpoints
                and not reads_unconverted
                and _bare_slices_of(old[p].get("slices"), old[lead].get("slices"))
            )
        ]
        if other:
            names = ", ".join(address_of(p) for p in other)
            if setpoints and not reads_unconverted:
                out.problems.append(
                    f"model {model}: {names} states a `weight` or `factor` in its slices that "
                    f"its setpoint {address_of(lead)} does not state for the same elements, "
                    "and a record states one list of slices; state the setpoint's weights "
                    "and factors, or none, or wire it by hand"
                )
            else:
                out.problems.append(
                    f"model {model}: {names} and {address_of(lead)} name the same elements with "
                    "different slices, and a record states one list of slices; give them the "
                    "same slices, or wire one of them by hand"
                )
            continue
        reads = [p for p in members if p != lead] if setpoints else members
        calibration = old[lead].get("calibration")
        differ = any(_text(old[p].get("calibration")) != _text(calibration) for p in reads)
        if not setpoints and (differ or key in shared):
            calibration = None
        sources: dict[str, list[int | None]] = {INPUTS: [], READS: []}
        inputs: list[dict[str, Any]] = []
        used: list[int] = []
        if setpoints:
            inputs.append(_channel(old[lead]))
            sources[INPUTS].append(lead)
            for term in old[lead].get("sum") or []:
                item: dict[str, Any] = {"address": term.get("address")}
                if term.get("weight") is not None:
                    item["weight"] = term["weight"]
                source = held.get(str(term.get("address")))
                extra = old[source].get("also") if source is not None else None
                if extra:
                    item["also"] = list(extra)
                inputs.append(item)
                sources[INPUTS].append(source)
                used.extend([] if source is None else [source])
        read_entries = []
        for position in reads:
            item = _channel(old[position])
            own = old[position].get("calibration")
            if own is not None and _text(own) != _text(calibration):
                item["calibration"] = copy.deepcopy(own)
            elif own is None and calibration is not None and reads_unconverted:
                item["calibration"] = copy.deepcopy(_UNCONVERTED)
            read_entries.append(item)
            sources[READS].append(position)
        record: dict[str, Any] = {}
        nodes = [
            node_of(name)
            for item in inputs
            for name in (item.get("address"), item.get("weight"))
            if isinstance(name, str)
        ]
        apart = (
            bool(nodes)
            and nodes[0] is not None
            and any(node not in (None, nodes[0]) for node in nodes)
        )
        for name, value in old[members[0]].items():
            if name == "address":
                if inputs:
                    record[INPUTS] = inputs
                if len(inputs) > 1:
                    # The summing setpoint stays the quantity's own.
                    record["setpoint"] = inputs[0]["address"]
                if read_entries:
                    record[READS] = read_entries
            elif name not in ("also", "sum", "calibration"):
                record[name] = copy.deepcopy(old[lead][name] if name == "slices" else value)
        if calibration is not None:
            record["calibration"] = copy.deepcopy(calibration)
        if apart and "on" not in record:
            # A sum that takes a channel of another node is its setpoint's quantity.
            placed_on = out.placed.get(address_of(lead))
            record["on"] = (
                {"device": placed_on}
                if placed_on is not None
                else copy.deepcopy(channels[address_of(lead)]["on"])
            )
        out.records.append(
            Joined(
                record,
                wiring_id(model, node_of(address_of(lead)) or address_of(lead), record),
                [*members, *dict.fromkeys(used)],
                sources,
                lead if calibration is not None else None,
            )
        )
    return out


def _bare_slices_of(slices: Any, setpoint: Any) -> bool:
    """Whether ``slices`` is a setpoint's list without its weights and factors.

    An engine that pairs a readback with its setpoint serves the readback
    with the setpoint's weights where the readback states none, so such a
    list says nothing the setpoint's does not.
    """
    if not (
        isinstance(slices, list)
        and isinstance(setpoint, list)
        and all(isinstance(part, Mapping) for part in [*slices, *setpoint])
    ):
        return False
    if any(word in part for part in slices for word in ("weight", "factor")):
        return False
    bare = [{k: v for k, v in part.items() if k not in ("weight", "factor")} for part in setpoint]
    return _text(slices) == _text(bare)


def records_by_quantity(
    model: str,
    entries: Sequence[Mapping[str, Any]],
    channels: Mapping[str, Mapping[str, Any]],
    *,
    placed: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One model's wiring records from one entry per channel.

    Args:
        model: The model's name.
        entries: One entry per channel, as :func:`join_channels` takes them.
        channels: The channel record of each address.
        placed: Where given, a channel on no node is given a device, and this
            takes the device of each such address; the caller writes the
            devices and each channel's ``on``.

    Returns:
        The records, in the order their first channel was given.

    Raises:
        ValueError: A channel is on no node and ``placed`` is not given, or
            the entries do not join.
    """
    joining = join_channels(model, entries, channels, place=placed is not None, placed=placed)
    problems = list(joining.problems)
    if placed is None:
        problems += [
            f"model {model}: wired channel {entry.get('address')} is on no device or place"
            for entry in entries
            if node_text(channels.get(str(entry.get("address")), {}).get("on")) is None
            and str(entry.get("address")) in channels
        ]
    if problems:
        raise ValueError("; ".join(problems))
    return [joined.record for joined in joining.records]


def names_quantity(entry: Mapping[str, Any]) -> bool:
    """Whether a channel entry names an element, slices or an engine block."""
    return "element" in entry or bool(entry.get("slices")) or bool(entry.get("engine"))


def _channel(entry: Mapping[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {"address": entry["address"]}
    if entry.get("also"):
        item["also"] = list(entry["also"])
    return item


def _place(
    model: str,
    position: int,
    old: Sequence[Mapping[str, Any]],
    channels: Mapping[str, Mapping[str, Any]],
    is_setpoint: Any,
    out: Joining,
) -> str:
    """Give a wired channel on no node a device.

    Each setpoint leads a device of its own; a read joins the device of the
    first setpoint of its quantity, else of the quantity's first read.
    """
    address = str(old[position]["address"])
    target = target_key(old[position])
    mates = [
        str(e["address"])
        for e in old
        if target_key(e) == target
        and str(e.get("address")) in channels
        and node_text(channels[str(e["address"])].get("on")) is None
    ]
    setpoints = [a for a in mates if is_setpoint(a)]
    lead = address if is_setpoint(address) else (setpoints or mates)[0]
    device = f"{model}/{lead}"
    out.placed[address] = device
    out.devices.setdefault(device, []).append(address)
    return device


def _text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)
