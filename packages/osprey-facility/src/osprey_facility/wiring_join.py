"""Join what each channel of a model names into one wiring record per quantity.

An importer works out, one channel at a time, the element or slices and the
engine block the channel reads or sets. A wiring record is one quantity of a
node, so the channels of one node that name the same quantity are one record:
the setpoint, and the entries of its ``sum``, under ``inputs``, every other
channel under ``reads``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any

from osprey_facility import DEFAULT_ROLE
from osprey_facility.wiring_records import (
    INPUTS,
    READS,
    node_text,
    same_element_quantity,
    target_key,
)

__all__ = ["records_by_quantity"]


def _elements(entry: Mapping[str, Any]) -> list[str]:
    """The elements an entry names, by ``element`` or by ``slices``, sorted."""
    slices = entry.get("slices")
    named = [entry.get("element")] + [
        part.get("element") if isinstance(part, Mapping) else part
        for part in (slices if isinstance(slices, list | tuple) else ())
    ]
    return sorted(str(name) for name in named if name is not None)


class _Channels:
    """One model's channel entries, and what each channel's record says of it.

    An entry is named by its position in the list; two may share an address.
    The arguments are those of :func:`records_by_quantity`.
    """

    def __init__(
        self,
        model: str,
        entries: Sequence[Mapping[str, Any]],
        channels: Mapping[str, Mapping[str, Any]],
        placed: dict[str, str] | None,
    ) -> None:
        self.model = model
        self.entries = list(entries)
        self.channels = channels
        self.placed = placed
        summed = {
            value
            for entry in self.entries
            for term in entry.get("sum") or []
            if isinstance(term, Mapping)
            for value in (term.get("address"), term.get("weight"))
            if isinstance(value, str)
        }
        #: The entries that only add to a sum, by address; the sum's record takes them in.
        self.held = {
            self.address(position): position
            for position, entry in enumerate(self.entries)
            if self.address(position) in summed and not _names_quantity(entry)
        }

    def joined(self) -> tuple[list[dict[str, Any]], list[str]]:
        """The records the entries join into, and what does not join, a line each."""
        groups = self._groups()
        clashing, problems = self._clashes()
        records: list[dict[str, Any]] = []
        for members in groups:
            setpoints = [p for p in members if self.is_setpoint(self.address(p))]
            if clashing.intersection(setpoints):
                continue
            problem = self._problem(members, setpoints)
            if problem is None:
                records.append(self._record(members, setpoints))
            else:
                problems.append(f"model {self.model}: {problem}")
        return records, problems

    def address(self, position: int) -> str:
        return str(self.entries[position].get("address"))

    def names(self, positions: Sequence[int]) -> str:
        return ", ".join(self.address(position) for position in positions)

    def node(self, address: str) -> str | None:
        return (self.placed or {}).get(address) or node_text(
            self.channels.get(address, {}).get("on")
        )

    def is_setpoint(self, address: str) -> bool:
        return bool(self.channels.get(address, {}).get("role", DEFAULT_ROLE) == "setpoint")

    def _groups(self) -> list[list[int]]:
        """The entries of each quantity of a node.

        A channel on no node is given its device in ``placed`` here, which :meth:`node` reads.
        """
        groups: dict[tuple[str, str], list[int]] = {}
        for position, entry in enumerate(self.entries):
            address = self.address(position)
            if address in self.held:
                continue
            node = self.node(address)
            if node is None and address in self.channels and self.placed is not None:
                node = self.placed[address] = self._device(position)
            key = (node if node is not None else f"\0{address}", target_key(entry))
            groups.setdefault(key, []).append(position)
        return list(groups.values())

    def _device(self, position: int) -> str:
        """The device a wired channel on no node is given.

        Each setpoint leads a device of its own; a read joins the device of the
        first setpoint of its quantity, else of the quantity's first read.
        """
        address = str(self.entries[position]["address"])
        target = target_key(self.entries[position])
        mates = [
            str(e["address"])
            for e in self.entries
            if target_key(e) == target
            and str(e.get("address")) in self.channels
            and node_text(self.channels[str(e["address"])].get("on")) is None
        ]
        setpoints = [a for a in mates if self.is_setpoint(a)]
        lead = address if self.is_setpoint(address) else (setpoints or mates)[0]
        return f"{self.model}/{lead}"

    def _clashes(self) -> tuple[set[int], list[str]]:
        """The setpoints that set one quantity from several nodes, and a line for each such set."""
        old = self.entries
        clashing: set[int] = set()
        problems: list[str] = []
        written = [
            p
            for p in range(len(old))
            if self.address(p) not in self.held and self.is_setpoint(self.address(p))
        ]
        for number, position in enumerate(written):
            if position in clashing:
                continue
            same = [
                p for p in written[number + 1 :] if same_element_quantity(old[position], old[p])
            ]
            if same:
                clashing.update([position, *same])
                quantity = same_element_quantity(old[position], old[same[0]])
                spans = {_text(_elements(old[p])) for p in [position, *same]}
                fix = (
                    "state that quantity as one record with each of them under `inputs` (a "
                    "setpoint may be an input of several records), or keep one"
                    if len(spans) == 1
                    else "state one record per magnet with both setpoints under `inputs`; the "
                    "setpoint that feeds several magnets keeps its `endpoint_of`, or keep one"
                )
                problems.append(
                    f"model {self.model}: setpoints {self.names([position, *same])} set one "
                    f"quantity ({quantity}); {fix}"
                )
        return clashing, problems

    def _problem(self, members: list[int], setpoints: list[int]) -> str | None:
        """Why one record cannot state the entries *members*; ``None`` when it can."""
        if len(setpoints) > 1:
            return (
                f"setpoints {self.names(setpoints)} are on one node and set one quantity; "
                "merge them into one record with both under `inputs`, or keep one"
            )
        lead = (setpoints or members)[0]
        slices = self.entries[lead].get("slices")
        other = [
            p
            for p in members
            if _text(self.entries[p].get("slices")) != _text(slices)
            # A read that weighs nothing itself was served with its setpoint's weights.
            and not (setpoints and _bare_slices_of(self.entries[p].get("slices"), slices))
        ]
        if not other:
            return None
        if setpoints:
            return (
                f"{self.names(other)} states a `weight` or `factor` in its slices that "
                f"its setpoint {self.address(lead)} does not state for the same elements, "
                "and a record states one list of slices; state the setpoint's weights "
                "and factors, or none, or wire it by hand"
            )
        return (
            f"{self.names(other)} and {self.address(lead)} name the same elements with "
            "different slices, and a record states one list of slices; give them the "
            "same slices, or wire one of them by hand"
        )

    def _record(self, members: list[int], setpoints: list[int]) -> dict[str, Any]:
        """The record of the entries *members*, which :meth:`_problem` found nothing against."""
        old = self.entries
        lead = (setpoints or members)[0]
        reads = [p for p in members if p not in setpoints]
        calibration = old[lead].get("calibration")
        differ = any(_text(old[p].get("calibration")) != _text(calibration) for p in reads)
        if not setpoints and differ:
            calibration = None
        inputs = self._inputs(lead) if setpoints else []
        read_entries = []
        for position in reads:
            item = _channel(old[position])
            own = old[position].get("calibration")
            if own is not None and _text(own) != _text(calibration):
                item["calibration"] = copy.deepcopy(own)
            read_entries.append(item)
        record: dict[str, Any] = {}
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
        if self._apart(inputs) and "on" not in record:
            # A sum that takes a channel of another node is its setpoint's quantity.
            device = (self.placed or {}).get(self.address(lead))
            record["on"] = (
                {"device": device}
                if device is not None
                else copy.deepcopy(self.channels[self.address(lead)]["on"])
            )
        return record

    def _inputs(self, lead: int) -> list[dict[str, Any]]:
        """The setpoint at *lead* and the entries of its ``sum``, as a record lists them."""
        inputs = [_channel(self.entries[lead])]
        for term in self.entries[lead].get("sum") or []:
            item: dict[str, Any] = {"address": term.get("address")}
            if term.get("weight") is not None:
                item["weight"] = term["weight"]
            source = self.held.get(str(term.get("address")))
            extra = self.entries[source].get("also") if source is not None else None
            if extra:
                item["also"] = list(extra)
            inputs.append(item)
        return inputs

    def _apart(self, inputs: list[dict[str, Any]]) -> bool:
        """Whether *inputs* take a channel of another node than the first one's."""
        nodes = [
            self.node(name)
            for item in inputs
            for name in (item.get("address"), item.get("weight"))
            if isinstance(name, str)
        ]
        return (
            bool(nodes)
            and nodes[0] is not None
            and any(node not in (None, nodes[0]) for node in nodes)
        )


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
        entries: One entry per channel: ``address``, the element or slices
            and engine block it names, with ``also``, ``sum`` and
            ``calibration`` where they apply.
        channels: The channel record of each address, for its ``role`` and
            the node it is ``on``.
        placed: Where given, a channel on no node is given a device named
            ``<model>/<address>`` after the setpoint of its quantity, else the
            quantity's first read. This takes the device of each such address;
            the caller writes the devices and each channel's ``on``.

    Returns:
        The records, in the order their first channel was given.

    Raises:
        ValueError: A channel is on no node and ``placed`` is not given, or
            the entries do not join.
    """
    records, problems = _Channels(model, entries, channels, placed).joined()
    if placed is None:
        problems += [
            f"model {model}: wired channel {entry.get('address')} is on no device or place"
            for entry in entries
            if node_text(channels.get(str(entry.get("address")), {}).get("on")) is None
            and str(entry.get("address")) in channels
        ]
    if problems:
        raise ValueError("; ".join(problems))
    return records


def _names_quantity(entry: Mapping[str, Any]) -> bool:
    """Whether a channel entry names an element, slices or an engine block."""
    return "element" in entry or bool(entry.get("slices")) or bool(entry.get("engine"))


def _channel(entry: Mapping[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {"address": entry["address"]}
    if entry.get("also"):
        item["also"] = list(entry["also"])
    return item


def _text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)
