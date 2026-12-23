"""The one mapping between OSPREY's addresses and ids and the names a pyAML view uses.

pyAML and pySC address everything by NAME: a magnet, a BPM, an array, the RF plant,
the tune monitor. OSPREY's tools take channel addresses and facility ids. Every name a
pyAML view holds is derived here, and every name is turned back into its address or
id here, so the view writer, the measurement tools and a reader of a pyAML
configuration cannot spell a name two ways.

* A magnet and a BPM are named after their device id, through
  :func:`pyaml_name`. A device steered in both planes by two setpoints is two
  magnets, its name followed by each plane's :data:`PLANE_SUFFIXES` entry; a
  device with any other two strength setpoints is refused. A setpoint several
  devices share is one magnet per device. A magnet's name is turned back into
  its setpoint address here, so a tool that takes and returns channel
  addresses never spells a name itself.
* Each group role is one array: a role naming one group is named after that
  group, a role naming several after the role. One group named as both
  ``hcor`` and ``vcor`` is two arrays, one per plane, its name followed by
  each plane's :data:`PLANE_SUFFIXES` entry; no other two roles may name one
  group. Every other group the view holds an element of is an array named
  after the group.
* The RF plant is :data:`RF_PLANT_NAME`, pyAML's default plant, and stands for the
  one ``instruments.rf`` address of the view.
* The tune monitor is :data:`TUNE_MONITOR_NAME`, pyAML's default betatron tune
  monitor.

A :class:`ViewNames` holds the names of one view. It refuses to be built when two
addresses or ids would share a name, and every lookup of an address or id it does
not hold raises :class:`UnmappedName` naming it. This module imports nothing from
pyAML.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

__all__ = [
    "CHROMATICITY_MONITOR_NAME",
    "NAME_RE",
    "PLANE_SUFFIXES",
    "RF_PLANT_NAME",
    "TUNE_MONITOR_NAME",
    "UnmappedName",
    "ViewNames",
    "pyaml_name",
]

_Key = TypeVar("_Key")

#: A name pyAML can address an element by; matched with ``fullmatch``.
NAME_RE = re.compile(r"[A-Za-z0-9_.:\-]+")

#: The run of characters :func:`pyaml_name` replaces with one underscore.
_OUTSIDE_NAME = re.compile(r"[^A-Za-z0-9_.:\-]+")

#: pyAML's default RF plant, the one ``sr.live.rf`` reads.
RF_PLANT_NAME = "DEFAULT_RF_PLANT"

#: pyAML's default betatron tune monitor.
TUNE_MONITOR_NAME = "BETATRON_TUNE"

#: The chromaticity monitor the chromaticity tools read.
CHROMATICITY_MONITOR_NAME = "CHROMATICITY_MONITOR"

#: Each corrector role and what follows its array's name when one group is
#: named for both planes.
PLANE_SUFFIXES: dict[str, str] = {"hcor": "_h", "vcor": "_v"}

#: The corrector role of each plane a setpoint steers.
_PLANE_ROLES: dict[str, str] = {"x": "hcor", "y": "vcor"}


class UnmappedName(LookupError):
    """An address, id or name the pyAML view has no counterpart for.

    Attributes:
        key: The address, id or name looked up.
    """

    def __init__(self, what: str, key: str) -> None:
        self.key = key
        super().__init__(f"{key} is no {what} of the pyAML view")


def pyaml_name(identifier: str) -> str:
    """The pyAML name of an address or id.

    Each run of characters outside ``[A-Za-z0-9_.:-]`` becomes one ``_``, so
    ``SR/BPM`` is ``SR_BPM`` and ``SR:C02-MG{PS:QH1A}I:Sp1-SP`` is
    ``SR:C02-MG_PS:QH1A_I:Sp1-SP``. An identifier that is already a name is
    its own name.

    Args:
        identifier: The address or id.

    Returns:
        A name :data:`NAME_RE` matches.

    Raises:
        ValueError: ``identifier`` is empty or holds no name character.
    """
    name = _OUTSIDE_NAME.sub("_", identifier)
    if not identifier or not name.strip("_"):
        raise ValueError(f"{identifier!r} holds no character a pyAML name can carry")
    return name


def _listed(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _magnet_table(
    magnets: Iterable[tuple[str, str, str | None]],
) -> dict[tuple[str, str], str]:
    """Each ``(device, setpoint)`` to its magnet name.

    A device with one strength setpoint is named after its id. A device with
    two, one steering each plane, is named per plane. Any other device with
    several is refused: nothing in its id says which strength is which.
    """
    setpoints: dict[str, dict[str, str | None]] = {}
    for device, address, plane in magnets:
        setpoints.setdefault(str(device), {}).setdefault(str(address), plane)
    table: dict[tuple[str, str], str] = {}
    for device, held in setpoints.items():
        if len(held) == 1:
            table[device, next(iter(held))] = pyaml_name(device)
            continue
        if len(held) != 2 or set(held.values()) != set(_PLANE_ROLES):
            raise ValueError(
                f"device {device} has {len(held)} strength setpoints, {_listed(sorted(held))}, "
                "that are not one per corrector plane; pyAML names one magnet per device"
            )
        for address, plane in held.items():
            suffix = PLANE_SUFFIXES[_PLANE_ROLES[str(plane)]]
            table[device, address] = pyaml_name(device) + suffix
    return table


def _device_names(
    magnets: Mapping[tuple[str, str], str], bpms: Iterable[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Each BPM device to its name, and every device name to the device holding it.

    Raises:
        ValueError: Two devices would share one name.
    """
    holders: dict[str, str] = {}

    def hold(name: str, device: str) -> None:
        other = holders.setdefault(name, device)
        if other != device:
            raise ValueError(f"devices {other} and {device} would both be named {name} in pyAML")

    for (device, _), name in magnets.items():
        hold(name, device)
    table: dict[str, str] = {}
    for device in bpms:
        if device in table:
            continue
        table[str(device)] = pyaml_name(str(device))
        hold(table[str(device)], str(device))
    return table, holders


def _array_table(groups: Mapping[str, tuple[str, ...]]) -> dict[str, str]:
    """Each group role to its array name, refusing two arrays sharing one name.

    A role naming one group is named after that group, per plane when ``hcor``
    and ``vcor`` both name that one group; a role naming several groups is
    named after the role. A group plays one role, or ``hcor`` and ``vcor``
    together: named by any other two roles it is refused, since one array
    cannot hold the same magnets as two kinds of magnet.
    """
    roles_of: dict[str, list[str]] = {}
    for role, ids in groups.items():
        for group in dict.fromkeys(ids):
            roles_of.setdefault(group, []).append(role)
    for group, roles in roles_of.items():
        if len(roles) > 1 and set(roles) != set(PLANE_SUFFIXES):
            listed = f"{', '.join(roles[:-1])} and {roles[-1]}"
            raise ValueError(
                f"group {group} is named as {listed}; only hcor and vcor may name one group"
            )
    planes = {groups.get(role) for role in PLANE_SUFFIXES}
    split = len(planes) == 1 and next(iter(planes)) is not None
    table: dict[str, str] = {}
    holders: dict[str, str] = {}
    for role, ids in groups.items():
        if len(ids) == 1:
            suffix = PLANE_SUFFIXES[role] if split and role in PLANE_SUFFIXES else ""
            name = pyaml_name(ids[0]) + suffix
        else:
            name = pyaml_name(role)
        held = ", ".join(ids)
        other = holders.get(name)
        if other is not None:
            raise ValueError(f"groups {other} and {held} would both be named {name} in pyAML")
        table[role] = name
        holders[name] = held
    return table


def _group_array_table(
    groups: Mapping[str, tuple[str, ...]], roles: Mapping[str, str], arrays: Iterable[str]
) -> dict[str, str]:
    """Each group that is an array of its own to its name.

    A group a role names alone already is that role's array, so it has no
    second one.

    Raises:
        ValueError: A group's array would share its name with another array.
    """
    holders = {name: ", ".join(groups[role]) for role, name in roles.items()}
    alone = {ids[0] for role, ids in groups.items() if roles[role] == pyaml_name(ids[0])}
    table: dict[str, str] = {}
    for group in dict.fromkeys(str(group) for group in arrays):
        if group in alone:
            continue
        name = pyaml_name(group)
        other = holders.get(name)
        if other is not None:
            raise ValueError(f"groups {other} and {group} would both be named {name} in pyAML")
        table[group] = name
        holders[name] = group
    return table


def _inverse(table: Mapping[_Key, str]) -> dict[str, _Key]:
    return {name: key for key, name in table.items()}


@dataclass(frozen=True)
class ViewNames:
    """The names of one pyAML view and the addresses and ids they stand for.

    Build one with :meth:`build`; the tables are keyed by address or id, each
    value the name pyAML knows it by.

    Attributes:
        magnets: ``(device id, setpoint address)`` to magnet name.
        bpms: BPM device id to BPM name.
        arrays: Group role to array name, one entry per group role the
            measurement file names.
        groups: Group role to the group ids it names.
        group_arrays: Group id to array name, for each group that is an array
            of its own.
        rf: The ``instruments.rf`` address, or ``None`` when the view has no RF
            plant.
    """

    magnets: Mapping[tuple[str, str], str] = field(default_factory=dict)
    bpms: Mapping[str, str] = field(default_factory=dict)
    arrays: Mapping[str, str] = field(default_factory=dict)
    groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    group_arrays: Mapping[str, str] = field(default_factory=dict)
    rf: str | None = None

    @classmethod
    def build(
        cls,
        *,
        magnets: Iterable[tuple[str, str, str | None]] = (),
        bpms: Iterable[str] = (),
        groups: Mapping[str, Sequence[str]] | None = None,
        arrays: Iterable[str] = (),
        rf: str | None = None,
    ) -> ViewNames:
        """Name every magnet, BPM and array of one view.

        Args:
            magnets: Each magnet as ``(device id, setpoint address, plane)``,
                the plane ``"x"`` or ``"y"`` for a setpoint that steers and
                ``None`` otherwise.
            bpms: Each BPM's device id.
            groups: Each group role and the group ids it names.
            arrays: The id of every group the view holds an element of.
            rf: The ``instruments.rf`` address, or ``None``.

        Returns:
            The view's names.

        Raises:
            ValueError: Two devices or two arrays would share a name, or a name
                is one of the fixed names; the message names both. One device
                has several strength setpoints that are not one per corrector
                plane; the message names the device and the setpoints. One
                group is named by two roles other than ``hcor`` and ``vcor``
                together; the message names the group and the roles.
        """
        magnet_table = _magnet_table(magnets)
        bpm_table, devices = _device_names(magnet_table, bpms)
        group_table = {
            role: tuple(str(group) for group in ids) for role, ids in (groups or {}).items()
        }
        array_table = _array_table(group_table)
        group_array_table = _group_array_table(group_table, array_table, arrays)
        fixed = {RF_PLANT_NAME, TUNE_MONITOR_NAME, CHROMATICITY_MONITOR_NAME}
        held_arrays = {name: ", ".join(group_table[role]) for role, name in array_table.items()}
        held_arrays |= {name: group for group, name in group_array_table.items()}
        for name in sorted(fixed & (set(devices) | set(held_arrays))):
            held = devices.get(name) or held_arrays[name]
            raise ValueError(f"{held} would be named {name}, which pyAML reserves")
        return cls(
            magnets=magnet_table,
            bpms=bpm_table,
            arrays=array_table,
            groups=group_table,
            group_arrays=group_array_table,
            rf=rf,
        )

    # --- address or id to name --------------------------------------------------

    def magnet_name(self, device: str, address: str) -> str:
        """The magnet a device is where ``address`` sets its strength.

        Raises:
            UnmappedName: The view has no magnet of ``device`` on ``address``.
        """
        try:
            return self.magnets[device, address]
        except KeyError:
            raise UnmappedName("magnet device", device) from None

    def magnet_names(self, address: str) -> tuple[str, ...]:
        """Every magnet a setpoint address drives, one per device it supplies.

        Raises:
            UnmappedName: No magnet of the view is on ``address``.
        """
        found = tuple(name for (_, held), name in self.magnets.items() if held == address)
        if not found:
            raise UnmappedName("magnet setpoint", address)
        return found

    def bpm_name(self, device: str) -> str:
        """The BPM a device id is.

        Raises:
            UnmappedName: No BPM of the view is that device.
        """
        try:
            return self.bpms[device]
        except KeyError:
            raise UnmappedName("BPM device", device) from None

    def array_name(self, role: str) -> str:
        """The array a group role is.

        Raises:
            UnmappedName: The view names no group as ``role``.
        """
        try:
            return self.arrays[role]
        except KeyError:
            raise UnmappedName("group role", role) from None

    def rf_plant_name(self, address: str) -> str:
        """The RF plant the ``instruments.rf`` address drives.

        Raises:
            UnmappedName: ``address`` is not the view's RF address.
        """
        if self.rf is None or address != self.rf:
            raise UnmappedName("RF address", address)
        return RF_PLANT_NAME

    # --- name to address or id --------------------------------------------------

    def magnet_address(self, name: str) -> str:
        """The setpoint address a magnet name stands for.

        Raises:
            UnmappedName: No magnet of the view has that name.
        """
        try:
            return _inverse(self.magnets)[name][1]
        except KeyError:
            raise UnmappedName("magnet name", name) from None

    def magnet_device(self, name: str) -> str:
        """The device id a magnet name stands for.

        Raises:
            UnmappedName: No magnet of the view has that name.
        """
        try:
            return _inverse(self.magnets)[name][0]
        except KeyError:
            raise UnmappedName("magnet name", name) from None

    def bpm_device(self, name: str) -> str:
        """The device id a BPM name stands for.

        Raises:
            UnmappedName: No BPM of the view has that name.
        """
        try:
            return _inverse(self.bpms)[name]
        except KeyError:
            raise UnmappedName("BPM name", name) from None

    def array_groups(self, name: str) -> tuple[str, ...]:
        """The group ids an array name stands for.

        Raises:
            UnmappedName: No array of the view has that name.
        """
        group = _inverse(self.group_arrays).get(name)
        if group is not None:
            return (group,)
        try:
            return self.groups[_inverse(self.arrays)[name]]
        except KeyError:
            raise UnmappedName("array name", name) from None

    def rf_address(self, name: str) -> str:
        """The ``instruments.rf`` address the RF plant name stands for.

        Raises:
            UnmappedName: ``name`` is not the RF plant's, or the view has none.
        """
        if self.rf is None or name != RF_PLANT_NAME:
            raise UnmappedName("RF plant name", name)
        return self.rf
