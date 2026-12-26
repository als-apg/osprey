"""The limits of a channel on a control target, told without a write.

:func:`limits_verdicts` reads the configuration it is given and the limits file
that configuration names, and answers what a write to each channel is held to. The
rules are the V1 connectors' own, imported from them and not stated again here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Literal, Self, TypeAlias

from pydantic import model_validator

from osprey_connectors import types
from osprey_connectors.control_system import (
    ChannelLimitsConfig,
    LimitsValidator,
    mapping_config_lookup,
)
from osprey_connectors.control_system._epics_bulk import normalise_address
from osprey_connectors.control_system._epics_connector import (
    _PVA_READ_ONLY,
    _is_pva_routed,
    _listed_name,
    _listed_records,
    _pva_globs,
    _record_key,
)
from osprey_connectors.control_system._opcua_connector import _split_address
from osprey_connectors.v2.record import Record

__all__ = ["LimitsVerdict", "limits_verdicts"]


class LimitsVerdict(Record):
    """What a write to one channel is held to.

    ``state`` is ``known`` for a channel the limits file lists, ``none`` for one it
    does not list and that may be written, ``refused`` for one no write goes to, and
    ``unreadable`` where the limits cannot be told. ``reason`` says why no write goes
    to the channel, and is ``None`` when one may.

    ``low``, ``high`` and ``largest_step`` are what the entry states, ``None`` for a
    limit it does not state. ``writable`` is the entry's own word, ``None`` without
    an entry.
    """

    state: Literal["known", "none", "refused", "unreadable"]
    low: float | None = None
    high: float | None = None
    largest_step: float | None = None
    writable: bool | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _agrees(self) -> Self:
        if (self.writable is not None) != (self.state == "known"):
            raise ValueError("writable is stated for a known channel and no other")
        if self.numeric and self.state != "known":
            raise ValueError("only a known channel has limits")
        if (self.reason is None) != (self.state == "none" or self.writable is True):
            raise ValueError("a reason is given when no write goes to the channel, and only then")
        return self

    @property
    def numeric(self) -> bool:
        """Whether the channel is held to a number: a write of anything else is refused."""
        return any(limit is not None for limit in (self.low, self.high, self.largest_step))


class _Refused(Exception):
    """The connector refuses every write to the channel before it asks the limits."""


class _Unreadable(Exception):
    """Which entry limits the channel cannot be told."""


#: The name the limits file lists a channel under; the name given when it lists none.
_ListedName: TypeAlias = Callable[[str], str]
_Entries: TypeAlias = Mapping[str, ChannelLimitsConfig]


def limits_verdicts(
    channels: Iterable[str], *, target: str, config: object, config_path: str | Path
) -> dict[str, LimitsVerdict]:
    """What a write to each of *channels* on *target* is held to.

    The limits file is read once, so the answers agree with each other. An answer is
    what the target's connector decides at a write, and stricter in three cases:

    * a configuration that cannot be read is ``unreadable``;
    * where limits checking is off but a limits file is configured, the file's
      entries bind, and one that cannot be read is ``unreadable``;
    * where one channel has several spellings that cannot be told apart from here (an
      OPC UA namespace by index and by URI, or a connector class of the facility's
      own), one listed under another spelling is ``unreadable``.

    What only a live connector knows is not in the answer: whether the channel
    exists, and whether this login may write.

    Args:
        channels: The addresses, as a write would name them.
        target: The control target: ``live``, ``va`` or ``standin``.
        config: The loaded configuration. Anything but a mapping is one that could
            not be read.
        config_path: The file *config* was loaded from, which a relative path to the
            limits file starts from.

    Returns:
        A verdict for each of *channels*, by the address given.
    """
    section = config.get("control_system", {}) if isinstance(config, Mapping) else None
    if not isinstance(config, Mapping) or not isinstance(section, dict):
        unread = LimitsVerdict(state="unreadable", reason="the configuration cannot be read")
        return dict.fromkeys(channels, unread)
    try:
        connector_type = types.resolve_target(section, target)
        transport = types.connector_transport(section, connector_type)
        block = _block(section, connector_type)
    except ValueError as exc:
        return dict.fromkeys(channels, LimitsVerdict(state="refused", reason=str(exc)))

    posture = types.type_limits_posture(section, connector_type)
    entries, unreadable = _read_entries(config, config_path, posture)
    if transport == types.TRANSPORT_CA:
        listed_name = _epics_naming(block, entries)
    elif connector_type == types.OPCUA:
        listed_name = _opcua_naming(entries)
    elif transport is None:
        listed_name = _unknown_naming(block, entries)
    else:
        listed_name = str

    unlisted = LimitsVerdict(state="none")
    if unreadable is not None:
        unlisted = LimitsVerdict(state="unreadable", reason=unreadable)
    elif posture.enabled is True and posture.mode != types.LIMITS_MODE_OPTIONAL:
        unlisted = LimitsVerdict(
            state="refused",
            reason=(
                "the limits file does not list this channel, and "
                f"'{posture.key('mode')}' is not '{types.LIMITS_MODE_OPTIONAL}'"
            ),
        )

    def verdict(channel: str) -> LimitsVerdict:
        try:
            entry = entries.get(listed_name(channel))
        except _Refused as exc:
            return LimitsVerdict(state="refused", reason=str(exc))
        except _Unreadable as exc:
            return LimitsVerdict(state="unreadable", reason=str(exc))
        return unlisted if entry is None else _of_entry(entry)

    return {channel: verdict(channel) for channel in channels}


def _block(section: Mapping[str, object], connector_type: str) -> Mapping[str, object]:
    """The settings of *connector_type*, empty when *section* states none.

    Raises:
        ValueError: They are not a block, and no connector is built from them.
    """
    table = section.get("connector", {})
    block = table.get(connector_type, {}) if isinstance(table, dict) else None
    if not isinstance(block, dict):
        raise ValueError(f"'control_system.connector.{connector_type}' is not a block")
    if not isinstance(block.get("pva_channels") or [], str | list):
        raise ValueError(
            f"'control_system.connector.{connector_type}.pva_channels' is not a list of patterns"
        )
    return block


def _read_entries(
    config: Mapping[str, object], config_path: str | Path, posture: types.LimitsPosture
) -> tuple[_Entries, str | None]:
    """The limits file's entries, or none and why they cannot be read.

    A configuration that names no file, and needs none, has no entries.
    """
    if posture.incomplete:
        leaves = ", ".join(posture.incomplete)
        return {}, f"{posture.block_key} does not state {leaves} as a readable value"
    lookup, anchor = mapping_config_lookup(config), str(config_path)
    path = LimitsValidator.configured_database_path(config_lookup=lookup, config_path=anchor)
    if path is None and not types.limits_database_required(posture, path_configured=False):
        return {}, None
    loaded, reason = LimitsValidator.load_configured_database(
        config_lookup=lookup, config_path=anchor
    )
    return ({}, reason) if loaded is None else (loaded[0], None)


def _of_entry(entry: ChannelLimitsConfig) -> LimitsVerdict:
    """The verdict on a listed channel."""
    try:
        low, high, step = (
            None if limit is None else float(limit)
            for limit in (entry.min_value, entry.max_value, entry.max_step)
        )
    except OverflowError:
        low = high = step = math.nan
    if any(limit is not None and math.isnan(limit) for limit in (low, high, step)):
        return LimitsVerdict(
            state="unreadable",
            reason=f"the limits file states a limit of '{entry.channel_address}' that is no number",
        )
    return LimitsVerdict(
        state="known",
        low=low,
        high=high,
        largest_step=step,
        writable=entry.writable,
        reason=None if entry.writable else "the limits file marks this channel not writable",
    )


def _epics_name(channel: str, globs: Iterable[str]) -> str:
    """The name an EPICS write of *channel* goes to; there is none over PV Access."""
    name = normalise_address(channel.strip())
    if _is_pva_routed(channel.strip(), globs) or _is_pva_routed(name, globs):
        raise _Refused(_PVA_READ_ONLY)
    return name


def _epics_naming(block: Mapping[str, object], entries: _Entries) -> _ListedName:
    """One entry for a record, whichever way it is spelled; none for PV Access."""
    globs, records = _pva_globs(block), _listed_records(entries)

    def listed_name(channel: str) -> str:
        try:
            return _listed_name(_epics_name(channel, globs), records)
        except ValueError as exc:
            raise _Refused(str(exc)) from exc

    return listed_name


def _opcua_nodes(entries: _Entries) -> dict[str, list[tuple[int | str, str]]]:
    """The namespace and the listed name of every entry, by the node's identifier."""
    nodes: dict[str, list[tuple[int | str, str]]] = {}
    for name in entries:
        try:
            namespace, identifier = _split_address(name)
        except ValueError:
            continue  # no node: no write reaches it by any name
        nodes.setdefault(identifier, []).append((namespace, name))
    return nodes


def _opcua_naming(entries: _Entries) -> _ListedName:
    """The entry of the node, where the address alone tells it.

    Only a session knows which index a namespace URI has.
    """
    nodes = _opcua_nodes(entries)

    def listed_name(channel: str) -> str:
        try:
            namespace, identifier = _split_address(channel)
        except ValueError as exc:
            raise _Refused(str(exc)) from exc
        if channel in entries:
            return channel
        listed = nodes.get(identifier, [])
        other = [name for space, name in listed if type(space) is not type(namespace)]
        if other:
            raise _Unreadable(_use_the_listed(other))
        return next((name for space, name in listed if space == namespace), channel)

    return listed_name


def _unknown_naming(block: Mapping[str, object], entries: _Entries) -> _ListedName:
    """For a connector class of the facility's own, which may extend any of ours.

    An entry limits the channel spelled as it is listed. One that would be the same
    channel on EPICS or OPC UA may be, so neither answer is safe to give.
    """
    globs, records, nodes = _pva_globs(block), _listed_records(entries), _opcua_nodes(entries)

    def listed_name(channel: str) -> str:
        same = set(records.get(_record_key(_epics_name(channel, globs)), ()))
        try:
            namespace, identifier = _split_address(channel)
        except ValueError:
            pass  # no node
        else:
            same.update(
                listed
                for space, listed in nodes.get(identifier, [])
                if space == namespace or type(space) is not type(namespace)
            )
        if same - {channel}:
            raise _Unreadable(_use_the_listed(sorted(same - {channel})))
        return channel

    return listed_name


def _use_the_listed(names: Iterable[str]) -> str:
    listed = ", ".join(repr(name) for name in names)
    return f"the limits file may list this channel under another spelling, {listed}: use that one"
