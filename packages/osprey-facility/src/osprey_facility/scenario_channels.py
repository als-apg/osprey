"""A scenario's channel selections, and its ``channel_faults`` resolved to addresses.

A scenario names channels in ``still`` and in ``channel_faults`` by address
or by selection. A selection is a mapping of the facets ``place``,
``group``, ``signal``, ``engine_role`` and ``plane``; it names a place or a
group and never a model, so an author need not know which model simulates a
channel. Its facets AND, as
:meth:`osprey_facility.records.FacilityRecords.select_channels` reads them.

``channel_faults`` is keyed by the fault word, each word listing the
addresses and selections it faults::

    channel_faults:
      unreachable:
        - {place: BTS, signal: current_setpoint}
      stuck:
        - SR:MAG:HCM:01:CURRENT:SP

:func:`channel_fault_stops` is the validator's check of one scenario's block;
:func:`channel_faults` is the resolution the simulator view writes, as
``{<address>: <word>}``. Both read the same resolution, so the view never
carries a block the build would refuse.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from osprey_facility import DEFAULT_ROLE, source_tree
from osprey_facility.errors import FacilityBuildError
from osprey_facility.records import ChannelSelection, FacilityRecords

__all__ = [
    "channel_fault_stops",
    "channel_faults",
    "selection_refusal",
]

#: The facets a scenario's selection may state.
_SELECTION_KEYS = ("place", "group", "signal", "engine_role", "plane")

#: What each fault word faults, for a remedy.
_ROLES_TEXT = (
    "`stuck` faults a setpoint, `frozen` a reading, `disconnected` and `unreachable` any channel"
)


def selection_refusal(entry: Mapping[str, Any]) -> tuple[str, str] | None:
    """Why a scenario's selection is refused, and its remedy; ``None`` when it is well formed.

    Args:
        entry: One selection, as stated.

    Returns:
        ``(why, remedy)``: ``why`` follows "selection <entry> ".
    """
    if "model" in entry:
        return (
            "names a model",
            "a selection names the place or the group that holds the channels, never a "
            "model: write `place: <place>` or `group: <group>` in place of `model`",
        )
    unknown = sorted(str(key) for key in entry if key not in _SELECTION_KEYS)
    if unknown:
        return f"has no key `{unknown[0]}`", f"use only {', '.join(_SELECTION_KEYS)}"
    if entry.get("place") is None and entry.get("group") is None:
        return (
            "names neither a place nor a group",
            "name the place or the group whose channels it selects",
        )
    try:
        ChannelSelection(**entry)
    except ValueError as refusal:
        return f"is refused: {refusal}", "correct this selection"
    return None


def channel_faults(records: FacilityRecords, scenario: Mapping[str, Any]) -> dict[str, str]:
    """A scenario's channel faults by address, as the simulator view writes them.

    Args:
        records: The facility file's records.
        scenario: One of its scenarios.

    Returns:
        ``{<address>: <word>}``, sorted by address; empty when the scenario
        states no ``channel_faults``.

    Raises:
        FacilityBuildError: The first stop of :func:`channel_fault_stops`;
            the build refuses these before any view is written.
    """
    resolved, stops = _resolve(records, scenario)
    if stops:
        raise stops[0]
    return dict(sorted(resolved.items()))


def channel_fault_stops(
    records: FacilityRecords, scenario: Mapping[str, Any]
) -> list[FacilityBuildError]:
    """Every stop of one scenario's ``channel_faults`` once its shape is sound.

    A word whose list names no channel, a selection that matches none, a
    channel of a role its word does not fault, and a channel two words reach,
    through its own address or a further address of its wiring record, each
    stop. The shape (a mapping of known words to lists, each entry an
    address or a well-formed selection) and the named records are checked
    before, by the validator; an entry that fails them is skipped here.

    Args:
        records: The facility file's records.
        scenario: One of its scenarios.

    Returns:
        The stops, in word order and, within a word, in entry order.
    """
    return _resolve(records, scenario)[1]


def _resolve(
    records: FacilityRecords, scenario: Mapping[str, Any]
) -> tuple[dict[str, str], list[FacilityBuildError]]:
    from osprey_connectors.simulation.channel_faults import CHANNEL_FAULTS

    block = scenario.get("channel_faults")
    if not isinstance(block, Mapping):
        return {}, []
    reached: dict[str, str] = {}
    # A wiring record's further addresses (``also``) are one channel with its
    # ``address``: two words on them are two words on one channel.
    by_record: dict[str, tuple[str, str]] = {}
    stops: list[FacilityBuildError] = []
    channels = records.ids("channel")

    def stop(detail: str, remedy: str) -> None:
        stops.append(_error(scenario, detail, remedy))

    for word in [str(word) for word in block if str(word) in CHANNEL_FAULTS]:
        fault = CHANNEL_FAULTS[word]
        entries = block[word]
        slot = f"channel_faults.{word}"
        if not isinstance(entries, list):
            continue
        if not entries:
            stop(f"`{slot}` lists no channel", f"list the channels it faults, or remove `{slot}`")
            continue
        for entry in entries:
            if isinstance(entry, str):
                if entry not in channels:
                    continue
                matched = [entry]
            elif isinstance(entry, Mapping) and selection_refusal(entry) is None:
                selection = ChannelSelection(**entry)
                matched = [str(c["id"]) for c in records.select_channels(selection)]
                if not matched:
                    stop(
                        f"`{slot}` selection {dict(entry)!r} matches no channel",
                        f"correct the selection, or remove it from `{slot}`",
                    )
                    continue
            else:
                continue
            wrong = [
                (address, role)
                for address in matched
                if (
                    role := str(
                        (records.record("channel", address) or {}).get("role", DEFAULT_ROLE)
                    )
                )
                not in fault.roles
            ]
            if wrong:
                address, role = wrong[0]
                named = entry if isinstance(entry, str) else f"selection {dict(entry)!r}"
                reaching = "" if isinstance(entry, str) else f" reaches {address}, which"
                stop(f"`{slot}` {named}{reaching} is a {role} channel", _ROLES_TEXT)
                continue
            for address in matched:
                record = records.record_address(address)
                earlier = by_record.get(record)
                if earlier is not None and earlier[0] != word:
                    reach = (
                        address
                        if earlier[1] == address
                        else f"{earlier[1]} and {address}, addresses of one wiring record"
                    )
                    stop(
                        f"`channel_faults.{earlier[0]}` and `{slot}` both reach {reach}",
                        f"fault {record} under one word",
                    )
                    continue
                by_record.setdefault(record, (word, address))
                reached[address] = word
    return reached, stops


def _error(scenario: Mapping[str, Any], detail: str, remedy: str) -> FacilityBuildError:
    name = str(scenario.get("name"))
    return FacilityBuildError(
        "value-invalid",
        name,
        [source_tree.keyed_file("scenarios", name)],
        remedy,
        record_kind="scenario",
        detail=detail,
    )
