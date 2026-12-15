"""Canonical derivation of the bluesky bridge's EPICS-substrate plan devices.

Single source of truth for turning the facility's channel roster (the
:class:`~osprey.channel_roster.records.ChannelRecord` sequence
:func:`osprey.channel_roster.registered_channels` returns) into the bridge's
device set, in the device-file format the queueserver worker reads
(see ``osprey.services.bluesky_bridge.devices._specs_from_file`` for the schema
and the parser).

Every channel the roster enumerated becomes a device: each write-direction
record a settable -- or, for a command with a completion signal, a triggerable
a plan fires and never sets -- and each read-direction record a readable,
except a channel of more than one dimension, which a run cannot record in
its table and so is no device, a command a setpoint names as ``started_by``,
which that setpoint's settable carries as its start act, or as ``stopped_by``,
which it carries as its stop, and a command a detector names as ``acquire``,
which that detector fires. A detector is named by its device id. One more
channel is no device: one whose address holds ``.`` or ``/`` (an EPICS field
such as ``.RBV``), since a run refuses that name as a data key
(:func:`osprey_facility.plan_names.is_plan_name`). Nothing here filters by
machine, family or field. Which channels exist and which way they point is the
roster's answer, given once per build from the facility's own
knowledge graph or channel-finder database; a second opinion at this seam is
precisely the divergence that had a build report 144 devices for the bundled
demo tree's 2908-channel machine.

Device name == channel address
------------------------------

Each device is keyed by the address it drives or reads -- a settable by its
setpoint address, a readable by its read address -- not by a synthetic
``corrector_01``/``bpm_01`` label. This is deliberate: channel-finder output
IS the worker namespace. The addresses an agent discovers are exactly the
names a plan may reference, so there is no second, agent-invisible namespace
to translate through and no discovery surface that has to be kept in sync
with this derivation. A detector is the one device named otherwise: by the id
of the facility device record that states it, while every column it records
is still a result's address.

The conscious trade-off is in queueserver's device-permission patterns
(``user_group_permissions.yaml``'s ``allowed_devices``/``forbidden_devices``).
``:`` is that mini-language's own component separator and is not escapable,
so an address cannot be written *literally* in a rule. A rule may still
target exactly one address-named device, but only by wildcarding each colon
--- ``:?^SR.MAG.COIL.01.CURRENT.SP$:depth=1`` selects that one device, since
``.`` matches ``:`` --- or by falling back to a catch-all like
``:?.*:depth=5``, which is what this project ships.

Beware the fail-open trap when writing such a rule: a pattern that attempts
a literal (or backslash-escaped) colon address raises inside
``load_allowed_plans_and_devices``, which catches every exception and falls
back to the *unfiltered* device set -- so an operator reaching for a tighter
rule can silently end up with allow-everything.

That is accepted rather than worked around: as ``user_group_permissions.
yaml``'s own header states, the permission layer is not the safety boundary
and must not be mistaken for one. Every write a plan performs still passes
the connector's per-put reference monitor and the bridge's arming + limits
facade, which are the boundary.

Deriving a device set for a live lane is deliberate
---------------------------------------------------

The derived set is the whole machine, and it is staged for a live lane as
readily as for a virtual one. That is a considered position rather than an
oversight: a device in the worker's namespace is a name a plan MAY reference,
never a write that has happened. The gates that decide whether a write lands
sit on the write path -- the connector's per-put reference monitor and the
bridge's arming + limits facade. Withholding the machine's own channels from
the namespace would add no gate; it would only make the channels an agent is
allowed to read invisible to it, and push operators back to hand-authored
device files that nothing keeps in step with the facility.

Its consumer is ``osprey.facility.views.bluesky``, which ``osprey build`` runs
to write ``data/bluesky_devices.yml`` from the facility file in every render
that runs a Bluesky lane; the compose generator stages that file unchanged, so
the worker starts with real channel names, turn-key. Every fact a device
carries is read off the channel roster: each record's own facts and each
command's completion.

There is exactly one producer of the derived document -- ``devices_document``
below -- so nothing that hands the worker a device file can drift from it.

Host/deploy-side only — NOT part of the bridge's own container import
surface. This module consumes :mod:`osprey.channel_roster`, which reads the
build's roster sources off disk during the build window; nothing under
``osprey.services.bluesky_bridge`` that runs *inside* the bridge container
(``app.py``, ``devices/*``) may import this module. It lives alongside the
bridge's device code only because it is conceptually about the bridge's
devices, not because it shares the bridge's runtime import surface. It runs
only from the host-side deploy/CLI process and from tests.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from osprey.channel_roster import ChannelRecord, RosterResult, RosterSource
from osprey.channel_roster.records import CommandCompletion
from osprey.repo_layout import display_path

# Key names of the device-file document the worker parses. Imported rather
# than restated so the host-side producer and the container-side consumer can
# never drift on the schema.
from osprey.services.bluesky_bridge.devices._specs_from_file import (
    COMMAND_KEY,
    IDLE_KEY,
    MOTION_BAND_KEY,
    OPTIONS_KEY,
    READABLES_KEY,
    RELATIVE_KEY,
    RESULTS_KEY,
    SCHEMA_KEY,
    SETPOINT_OPTIONS_KEY,
    SETPOINT_UNIT_KEY,
    SETPOINT_VALUE_TYPE_KEY,
    SETTABLES_KEY,
    SETTLE_TOLERANCE_KEY,
    SHAPE_KEY,
    START_WINDOW_KEY,
    STARTED_BY_KEY,
    STATUS_KEY,
    STOPPED_BY_KEY,
    TIMEOUT_KEY,
    TRIGGERABLES_KEY,
    TRIGGERED_READABLES_KEY,
    UNIT_KEY,
    VALUE_TYPE_KEY,
)
from osprey_connectors import yaml_loader
from osprey_connectors.safety_file import atomic_replace
from osprey_facility.plan_names import is_plan_name


def _act(completion: CommandCompletion) -> dict[str, Any]:
    """A command's completion signal as the device file states it, its start
    window only when the command states one."""
    act: dict[str, Any] = {
        COMMAND_KEY: completion.command,
        STATUS_KEY: completion.status,
        IDLE_KEY: completion.idle,
        TIMEOUT_KEY: float(completion.timeout_s),
    }
    if completion.start_s is not None:
        act[START_WINDOW_KEY] = float(completion.start_s)
    return act


def _value_type(
    record: ChannelRecord | None,
    type_key: str = VALUE_TYPE_KEY,
    options_key: str = OPTIONS_KEY,
) -> dict[str, Any]:
    """The value type ``record`` states, under ``type_key``, and an enum's words
    under ``options_key`` when the record lists them; empty for a record that
    states no value type. A switch's labels are not written: it is recorded as a
    boolean."""
    if record is None or record.value_type is None:
        return {}
    kind: dict[str, Any] = {type_key: record.value_type}
    if record.value_type == "enum" and record.options is not None:
        kind[options_key] = list(record.options)
    return kind


def move_unconfirmable(
    record: ChannelRecord,
    unconfirmed: Collection[str],
    kinds: Mapping[str, ChannelRecord],
) -> bool:
    """Whether ``record`` is a setpoint whose move a run cannot confirm: a 1-D
    waveform setpoint with a separate readback or in ``unconfirmed``, the write
    addresses whose writes are not confirmed, or a scalar setpoint whose
    readback is a 1-D waveform. ``kinds`` maps each address to its record.

    Each such move waits on the settle check, which compares one number. No I/O.
    """
    paired = record.readback is not None and record.readback != record.address
    if record.shape is None:
        readback = kinds.get(record.readback) if record.readback is not None and paired else None
        return readback is not None and readback.shape is not None and len(readback.shape) == 1
    if len(record.shape) != 1:
        return False
    return paired or record.address in unconfirmed


def _beyond_one_dimension(record: ChannelRecord | None) -> bool:
    """Whether ``record`` is a channel of more than one dimension."""
    return record is not None and record.shape is not None and len(record.shape) > 1


def _write_entry(
    record: ChannelRecord,
    completions: Mapping[str, CommandCompletion],
    carried: frozenset[str],
    bands: Mapping[str, float],
    kinds: Mapping[str, ChannelRecord],
    unconfirmed: Collection[str],
) -> tuple[str, dict[str, Any]] | None:
    """The device one write-direction record becomes: its device-file section and
    entry, or ``None`` for no device.

    The one place a write record's device kind is decided: a command another
    device carries (``carried``) -- a positioner's start act or its stop, a
    detector's acquire -- is no device, nor is a record whose address a run
    cannot record (:func:`is_plan_name`) or one of more than one dimension; any
    other command with a completion signal is a triggerable. A setpoint paired
    with a readback of more than one dimension is no device, nor is a setpoint
    whose move cannot be confirmed (:func:`move_unconfirmable`); every
    other write record is a settable. A settable
    whose ``started_by`` command has a completion signal carries it as
    ``started_by``, after its ``readback``, and its ``stopped_by`` right after
    that. A settable reporting a waveform of one dimension under its name
    carries its ``shape`` after its ``unit``.
    """
    if record.address in carried or not is_plan_name(record.address):
        return None
    if _beyond_one_dimension(record):
        return None
    completion = completions.get(record.address)
    if completion is not None:
        return TRIGGERABLES_KEY, {
            "name": record.address,
            **_act(completion),
            **_value_type(kinds.get(completion.status)),
        }
    if _beyond_one_dimension(kinds.get(record.readback or record.address)):
        return None
    if move_unconfirmable(record, unconfirmed, kinds):
        return None
    entry: dict[str, Any] = {"name": record.address, "setpoint": record.address}
    readback = record.address
    if record.readback is not None and record.readback != record.address:
        entry["readback"] = readback = record.readback
    start = completions.get(record.started_by) if record.started_by is not None else None
    if start is not None:
        entry[STARTED_BY_KEY] = _act(start)
        if record.stopped_by is not None:
            entry[STOPPED_BY_KEY] = record.stopped_by
    band = bands.get(readback, 0.0)
    tolerance = record.tolerance
    if tolerance is not None and RELATIVE_KEY in tolerance:
        entry[SETTLE_TOLERANCE_KEY] = {RELATIVE_KEY: float(tolerance[RELATIVE_KEY])}
    elif tolerance is not None:
        entry[SETTLE_TOLERANCE_KEY] = float(tolerance["absolute"])
    elif band > 0:
        entry[MOTION_BAND_KEY] = float(band)
    reported = kinds.get(readback)
    entry.update(_value_type(reported))
    if reported is not None and reported.unit is not None:
        entry[UNIT_KEY] = reported.unit
    if reported is not None and reported.shape is not None:
        entry[SHAPE_KEY] = list(reported.shape)
    if readback != record.address:
        entry.update(_value_type(record, SETPOINT_VALUE_TYPE_KEY, SETPOINT_OPTIONS_KEY))
        if record.unit is not None:
            entry[SETPOINT_UNIT_KEY] = record.unit
    return SETTABLES_KEY, entry


def devices_document(
    roster: RosterResult,
    motion_bands: Mapping[str, float] | None = None,
    detectors: Sequence[tuple[str, str, Sequence[str]]] = (),
    unconfirmed: Collection[str] = (),
) -> dict[str, list[dict[str, Any]]]:
    """Build the worker's device document from the ``roster``'s records.

    Returns the four-list mapping ``_specs_from_file`` parses: one
    ``settables`` entry (``name``/``setpoint``, plus ``readback`` where the
    roster paired one) per write-direction record, one ``triggerables`` entry
    (``name``/``command``/``status``/``idle``/``timeout_s``) per command with a
    completion signal, one ``readables`` entry (``name``/``pv``) per
    read-direction record, in roster order, and one ``triggered_readables`` entry per
    detector. Every key is always present, even when empty, so a caller can
    see *which* kind a facility yielded nothing for rather than inferring it
    from an absent key.

    ``detectors`` holds each detector as ``(device id, acquire address, result
    addresses)``. A detector whose acquire command has a completion signal is
    one ``triggered_readables`` entry named by its id, carrying the act
    (``command``/``status``/``idle``/``timeout_s``) and ``results``, one
    ``{pv, value_type?, options?, unit?, shape?}`` per result in order; its
    acquire command is no device of its own, and each result stays a readable. A
    detector whose acquire command has no completion signal is no entry, and
    its command stays the device it was.

    A command the roster states a completion for
    (:meth:`~osprey.channel_roster.records.RosterResult.completion`) is a
    triggerable a plan fires and waits for, and no settable. A command without
    one stays a settable. A setpoint whose ``started_by``
    names a command with one is a positioner: its settable carries
    ``started_by: {command, status, idle, timeout_s}``, and the command is no
    device of its own. Such a positioner carries its ``stopped_by`` command
    too, and a write record a positioner names as ``stopped_by`` is no device.

    ``readback`` is emitted only for a settable the roster actually paired: an
    unpaired setpoint gets no ``readback`` key at all, which is how the loader
    is told the device reads its setpoint back. Writing ``readback: null`` would
    mean the same thing to the parser but reads as "unset by mistake", and
    restating the setpoint as its own readback would claim a pairing the roster
    did not make.

    A setpoint whose record carries a ``tolerance``, ``{absolute: <x>}`` or
    ``{relative: <f>}``, is a settable that carries it as
    ``settle_tolerance``, a number for an absolute record and ``{relative:
    <f>}`` for a relative one. ``motion_bands`` maps a readback address to the
    band its simulated motion keeps it within: a settable without a declared
    tolerance whose readback (its pair, or its own setpoint when unpaired)
    has a band above zero carries it as ``motion_band``. Either key follows
    ``readback``; with neither no settable carries one.

    Each device carries ``value_type``, the facility value type of the value
    it reports under its name -- a settable's readback, a readable's channel, a
    triggerable's status -- and a paired settable also carries
    ``setpoint_value_type``, its setpoint's; each is written only for a record
    that states one, just before the unit of the same channel. An enum channel
    whose record lists its words carries them right after its value type, as
    ``options`` (``setpoint_options`` for a paired settable's setpoint), so a
    run records the same word on every control system.

    A device carries ``unit``, the ``unit`` of the record of the value it
    reports under its name -- a settable's readback (its pair, or its own
    setpoint when unpaired), a readable's channel -- and a paired settable also
    carries ``setpoint_unit``, its setpoint record's unit. Each key is written
    only for a record that carries a unit, after every other key.

    A settable or readable on a waveform channel of one dimension carries
    ``shape: [n]``, the length the facility states of the value it reports
    under its name, after its ``unit``. A record of more than one dimension,
    read or write, becomes no device, nor does a setpoint paired with such a
    readback: a run records each reading as one cell of its table, which holds
    a 1-D array but not an image.

    A setpoint whose move cannot be confirmed becomes no device
    (:func:`move_unconfirmable`): a waveform setpoint of one dimension with a
    separate readback, or one in ``unconfirmed``, the write addresses whose
    writes are not confirmed, and a scalar setpoint whose readback is a
    waveform of one dimension. A move to it would wait on the settle check,
    which compares one number, until the timeout.

    A record whose address holds ``.`` or ``/`` becomes no device: a run
    records a device under its name, and refuses such a name as a data key. A
    settable whose setpoint is a plan name keeps such a readback: a run
    records the readback's value under the setpoint's name. A positioner whose
    setpoint is refused still carries its commands, so neither becomes a
    device of its own.

    A record whose direction the source could not say (``direction is None``)
    becomes no device. It is not silently demoted to a readable: the honest
    handling of an unknown direction is the build's, which refuses to stage a
    derived file rather than guess which channels are settable.

    Args:
        roster: The channel roster, e.g. ``registered_channels(config)``.
        motion_bands: Each readback address's motion band, or None.
        detectors: Each detector as ``(device id, acquire address, result
            addresses)``.
        unconfirmed: The write addresses whose writes are not confirmed.

    Returns:
        The device document, ready for :func:`write_devices_file` or the
        build's ``validate_device_document``.
    """
    document: dict[str, list[dict[str, Any]]] = {
        SETTABLES_KEY: [],
        TRIGGERABLES_KEY: [],
        READABLES_KEY: [],
        TRIGGERED_READABLES_KEY: [],
    }
    records = roster.records
    bands = motion_bands or {}
    commands = {
        record.address: completion
        for record in roster.write_records
        if (completion := roster.completion(record.address)) is not None
    }
    kinds = {record.address: record for record in records}
    started = frozenset(
        record.started_by
        for record in records
        if record.direction == "write"
        and record.started_by is not None
        and record.started_by in commands
    )
    stops = frozenset(
        record.stopped_by
        for record in records
        if record.direction == "write"
        and record.stopped_by is not None
        and record.started_by in started
    )
    acquired = frozenset(acquire for _id, acquire, _results in detectors if acquire in commands)

    for record in records:
        if record.direction == "write":
            device = _write_entry(
                record,
                commands,
                started | stops | acquired,
                bands,
                kinds,
                unconfirmed,
            )
            if device is not None:
                section, entry = device
                document[section].append(entry)
        elif record.direction == "read":
            beyond_one_dimension = record.shape is not None and len(record.shape) > 1
            if beyond_one_dimension or not is_plan_name(record.address):
                continue
            readable: dict[str, Any] = {"name": record.address, "pv": record.address}
            readable.update(_value_type(record))
            if record.unit is not None:
                readable[UNIT_KEY] = record.unit
            if record.shape is not None:
                readable[SHAPE_KEY] = list(record.shape)
            document[READABLES_KEY].append(readable)

    for device_id, acquire, results in detectors:
        if acquire not in acquired:
            continue
        document[TRIGGERED_READABLES_KEY].append(
            {
                "name": device_id,
                **_act(commands[acquire]),
                RESULTS_KEY: [_result(address, kinds) for address in results],
            }
        )

    return document


def _result(address: str, kinds: Mapping[str, ChannelRecord]) -> dict[str, Any]:
    """One detector result as the device file states it: its address, value type,
    unit and shape, each kind key only where the facility states it."""
    record = kinds.get(address)
    entry: dict[str, Any] = {"pv": address, **_value_type(record)}
    if record is not None and record.unit is not None:
        entry[UNIT_KEY] = record.unit
    if record is not None and record.shape is not None:
        entry[SHAPE_KEY] = list(record.shape)
    return entry


_FILE_MODE = 0o644
"""Mode the staged device file is written with; see ``write_devices_file``."""

_GENERATED_HEADER = f"""\
# Generated by OSPREY from {{provenance}}
# (osprey.services.bluesky_bridge.substrate_devices). `osprey build` rewrites
# this file, so edits here are lost -- change the channels under {display_path("facility")}/
# and run `osprey build` instead.
#
# Every setpoint channel is a settable device, every readback channel a readable
# one, and a settable names a readback only where the facility pairs one.
# A command whose status states `idle` and which states `timeout_s` is a
# triggerable a plan fires and waits for, and no settable.
# A setpoint stating `started_by` carries its start act and its `stopped_by`;
# neither command is a device.
# A device that states `acquire` and `results` is a detector, named by its id,
# that fires its acquire command and records its results; its acquire command
# is no device of its own.
# A setpoint or readback of more than one dimension is no device.
# A channel whose address holds `.` or `/` is no device: a run cannot record it.
"""
"""Header the written file carries, filled with the roster source's
``describe()`` so the file names the artifact it was derived from."""


def write_devices_file(
    path: Path,
    roster: RosterResult,
    *,
    source: RosterSource,
    schema: str,
    motion_bands: Mapping[str, float] | None = None,
    detectors: Sequence[tuple[str, str, Sequence[str]]] = (),
    unconfirmed: Collection[str] = (),
) -> dict[str, list[dict[str, Any]]]:
    """Write the document ``devices_document(roster, motion_bands, detectors,
    unconfirmed)`` builds to ``path`` as YAML, and return it.

    ``source`` is the roster source the records came from; it is named in the
    file's header via :meth:`~osprey.channel_roster.records.RosterSource.describe`,
    so a reader of a staged file can see which corpus or database the device
    set is a projection of. It is passed rather than read off the records
    because an empty roster has to name its provenance too.

    ``schema`` is the file's first line (``schema: <value>``), ahead of the
    header; the returned document does not carry it.

    The write is atomic (same-directory temp file + ``os.replace``): the file is
    staged into a build tree that a running deploy may mount, so a reader must
    never observe a half-written device set, and a failed write must leave the
    previous document intact rather than truncated.

    Returns the document so a caller that also wants to report counts or
    validate what it just wrote does not have to re-derive or re-read it.
    """
    path = Path(path)
    document = devices_document(roster, motion_bands, detectors, unconfirmed)
    body = yaml_loader.safe_dump(
        document, sort_keys=False, default_flow_style=False, allow_unicode=True
    )

    text = (
        f"{SCHEMA_KEY}: {schema}\n" + _GENERATED_HEADER.format(provenance=source.describe()) + body
    )
    # 0644: the file is bind-mounted ``:ro`` into the queueserver worker, which
    # reads it as a container user that is not the host user who rendered it.
    atomic_replace(path, text.encode("utf-8"), mode=_FILE_MODE, sync="best_effort")

    return document
