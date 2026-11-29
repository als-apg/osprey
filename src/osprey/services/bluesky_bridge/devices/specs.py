"""Control-room-neutral device specs: plain dataclasses, no CA/ophyd imports.

These describe *what* a device is (a settable setpoint/readback pair, a
command a plan triggers, a detector a plan triggers and records, or a
read-only value) without naming the control
system that backs it. Kept in their own module, free of ``ophyd_async``
imports and any raw Channel Access client library, so consumers that only need
the shape (e.g. env parsing) can import it without pulling in ``ophyd_async``
or the rest of the device stack.
"""

from __future__ import annotations

from dataclasses import dataclass

from osprey_connectors.command import CommandAct


@dataclass(frozen=True)
class SettableSpec:
    """One settable device to build: its device-mapping name and backing PV(s).

    ``readback_pv`` defaults to ``setpoint_pv`` when omitted, for a PV that is
    both read and written (no separate readback record).

    ``settle_tolerance`` is how far the readback may sit from the demand once
    the move has settled, when the device declares one in its unit;
    ``settle_relative`` is the same bound as a fraction of the demand.
    ``motion_band`` is how far the readback's simulated motion carries it,
    which only a simulated lane settles within. With none of the three the
    device settles within the profile's floor.

    ``unit`` is the unit of the value the device reports under its own name
    (its readback, or its setpoint when it reads that back); ``setpoint_unit``
    is the unit of its setpoint channel when that is a separate channel. Each
    is ``None`` when the facility states none. ``value_type`` and
    ``setpoint_value_type`` are the facility value types of the same two
    channels, ``None`` when the facility states none (a float); ``options``
    and ``setpoint_options`` are the words of each that is an enum, in
    option-index order, ``None`` when the facility lists none. ``shape`` is
    the length of a 1-D array reading of the value reported under ``name``,
    ``None`` for a scalar.

    ``started_by`` is the command that starts the move, its status, the
    status's idle value and the act's bound, for a setpoint the facility moves
    only once that command is written; ``None`` for a setpoint that moves on
    its own write. ``stopped_by`` is the command a run writes to stop that
    move while it is unfinished; ``None`` for a positioner without one and for
    every other setpoint. ``start_s`` is how soon the act's status leaves idle;
    ``None`` is the act's ``timeout_s``.
    """

    name: str
    setpoint_pv: str
    readback_pv: str | None = None
    settle_tolerance: float | None = None
    settle_relative: float | None = None
    motion_band: float | None = None
    unit: str | None = None
    setpoint_unit: str | None = None
    started_by: CommandAct | None = None
    stopped_by: str | None = None
    value_type: str | None = None
    setpoint_value_type: str | None = None
    options: tuple[str, ...] | None = None
    setpoint_options: tuple[str, ...] | None = None
    shape: tuple[int] | None = None
    start_s: float | None = None


@dataclass(frozen=True)
class ReadableSpec:
    """One read-only device to build: its device-mapping name and read PV.

    ``unit`` is the unit of the value it reads, ``None`` when the facility
    states none. ``shape`` is the length of a 1-D array reading, ``None`` for
    a scalar. ``value_type`` is the channel's facility value type, ``None``
    when the facility states none (a float); ``options`` are the words of an
    enum channel, in option-index order, ``None`` when the facility lists none.
    """

    name: str
    read_pv: str
    unit: str | None = None
    shape: tuple[int] | None = None
    value_type: str | None = None
    options: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TriggerableSpec:
    """One command a plan triggers: its device-mapping name, command and status.

    ``idle`` is what ``status`` reads while no act runs; ``timeout_s`` is the
    longest one act may take, in seconds. The device records ``status`` under
    ``name``; ``value_type`` is the status's facility value type, ``None`` when
    the facility states none (a float), and ``options`` the words of an enum
    status, ``None`` when the facility lists none. ``start_s`` is how soon the
    act's status leaves idle; ``None`` is the act's ``timeout_s``.
    """

    name: str
    command: str
    status: str
    idle: str | int | float | bool
    timeout_s: float
    value_type: str | None = None
    options: tuple[str, ...] | None = None
    start_s: float | None = None


@dataclass(frozen=True)
class DetectorSpec:
    """One detector a plan triggers and records: its device-mapping name, its act
    and its results.

    ``command``, ``status``, ``idle`` and ``timeout_s`` are the acquire command's
    act, as on a :class:`TriggerableSpec`. ``results`` are the channels the
    detector records, in order, each recorded under its own address; the status
    is not recorded. ``start_s`` is how soon the act's status leaves idle;
    ``None`` is the act's ``timeout_s``.
    """

    name: str
    command: str
    status: str
    idle: str | int | float | bool
    timeout_s: float
    results: tuple[ReadableSpec, ...]
    start_s: float | None = None


@dataclass(frozen=True)
class DeviceSpecs:
    """Every device a device file names, one list per kind."""

    settables: list[SettableSpec]
    readables: list[ReadableSpec]
    triggerables: list[TriggerableSpec]
    detectors: list[DetectorSpec]
