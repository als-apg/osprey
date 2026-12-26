"""The records of several inputs that state no ``setpoint``: the form before facility file ``/7``.

A record of several inputs states its own setpoint as ``setpoint``, or null
for none. Before ``/7`` it stated neither, and what it was served under came
from the order of the model's records. The build's stop, the files the stop
names and the rewrite all read such records here, so they agree on which
records they are and on what each had.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from osprey_facility import source_tree
from osprey_facility.wiring_records import INPUTS

__all__ = ["UnstatedSetpoint", "unstated_setpoint_records"]


def _unweighted(entry: Mapping[str, Any]) -> bool:
    """Whether an input has weight 1: none stated, or the number 1."""
    weight = entry.get("weight")
    return weight is None or (not isinstance(weight, bool | str) and weight == 1)


def _unstated_setpoints(
    wiring: Iterable[Mapping[str, Any]],
) -> dict[str, tuple[str | None, str | None]]:
    """The records of one model that are of several inputs and state no ``setpoint``.

    A record of several inputs states its own setpoint as ``setpoint``, or
    states that it has none. Until facility file ``/7`` it stated neither: it
    was served under its first input when that input had weight 1 and no
    earlier record of the model was served under it, and mixed otherwise.

    Args:
        wiring: A model's wiring records, in the order the model lists them.

    Returns:
        Record id to two things. What such a record had for its setpoint in
        that earlier form: the address of its first input, or ``None`` for
        none. And the id of a record that has that address for its own
        setpoint as records state it now, a later record of that one input
        or one whose ``setpoint`` names it; ``None`` where there is none.
    """
    own: set[str] = set()
    found: dict[str, str | None] = {}
    now: dict[str, list[str]] = {}
    for record in wiring:
        stated_inputs = record.get(INPUTS)
        if not isinstance(stated_inputs, list | tuple):
            continue
        inputs = [entry for entry in stated_inputs if isinstance(entry, Mapping)]
        if not inputs:
            continue
        wid = str(record.get("id"))
        stated = len(inputs) > 1 and "setpoint" in record
        named = [entry for entry in inputs if entry.get("address") == record.get("setpoint")]
        entry = (named[0] if len(named) == 1 else None) if stated else inputs[0]
        address = None
        if entry is not None and _unweighted(entry):
            if len(inputs) == 1 or stated:
                now.setdefault(str(entry.get("address")), []).append(wid)
            if str(entry.get("address")) not in own:
                address = str(entry.get("address"))
                own.add(address)
        if len(inputs) > 1 and not stated:
            found[wid] = address
    return {
        wid: (address, next(iter(now.get(address, [])), None) if address is not None else None)
        for wid, address in found.items()
    }


@dataclass(frozen=True)
class UnstatedSetpoint:
    """A record of several inputs that states no ``setpoint``.

    Attributes:
        model: The record's model.
        record: The record's id.
        address: What it had for its setpoint until ``/7``: its first input,
            or ``None`` for none.
        file: The file that states its inputs, relative to the facility
            directory: where ``setpoint`` belongs.
        fix: The position in ``fixes`` of the fix that states its inputs, for
            a record that has them from one; else ``None``.
        shared_with: Another record of the model that has ``address`` for its
            own setpoint as records state it now: its one input, or the input
            its ``setpoint`` names. With the key written, the build stops at
            the two with ``wiring-conflict``. ``None`` where there is none.
    """

    model: str
    record: str
    address: str | None
    file: str
    fix: int | None = None
    shared_with: str | None = None


def unstated_setpoint_records(sources: Any, document: Mapping[str, Any]) -> list[UnstatedSetpoint]:
    """The records of a combined tree that are of several inputs and state no ``setpoint``.

    The key belongs where the record's inputs are stated: in the fix that
    sets or adds them; else in the models file that states the most of them,
    which is the one that adds an input to another layer's record, and of
    several that state as many the first in layer order, the hand-kept file
    before an imported one.

    Args:
        sources: The tree's sources, as ``load_sources`` returns them.
        document: The combined document of those sources.

    Returns:
        One entry per record of several inputs that states no ``setpoint``, by model and
        record id.
    """
    fixes_file = source_tree.path("fixes")
    fixes = sources.fixes.get("fixes") if isinstance(sources.fixes, dict) else None
    by_fix: dict[str, int] = {}
    for position, fix in enumerate(fixes if isinstance(fixes, list) else []):
        stated = None
        if isinstance(fix, dict) and fix.get("kind") == "wiring":
            stated = fix.get("fields") if fix.get("op") == "set" else fix.get("record")
        if isinstance(stated, dict) and INPUTS in stated:
            by_fix.setdefault(str(fix.get("id")), position)
    by_file: dict[str, tuple[int, str]] = {}
    for record in sources.records:
        inputs = record.fields.get(INPUTS) if record.kind == "wiring" else None
        if isinstance(inputs, list) and len(inputs) > by_file.get(record.id, (0, ""))[0]:
            by_file[record.id] = (len(inputs), record.file)
    found = []
    for model in document.get("models") or []:
        wiring = model.get("wiring") if isinstance(model, Mapping) else None
        for wid, (address, other) in _unstated_setpoints(wiring or []).items():
            if wid in by_fix:
                place: tuple[str, int | None] = (fixes_file, by_fix[wid])
            else:
                place = (by_file.get(wid, (0, fixes_file))[1], None)
            found.append(UnstatedSetpoint(str(model.get("name")), wid, address, *place, other))
    return found
