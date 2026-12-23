"""The mml layer's seed-once files: authored files an import creates when absent.

The layer's records under ``imported/mml/`` are rewritten by every import. The
files here are authored: a person owns them, and the import only writes one
that does not exist yet, opening it with the facility import's header
(:data:`osprey_facility.layers.HEADER`). A file that exists is never rewritten,
whoever wrote it.

What :func:`seed_once` writes, relative to ``facility/``:

* ``limits.yaml``: one record per setpoint whose field states a ``Range``,
  holding the band as stated (:func:`band`). The import writes float
  setpoints only: a write field naming a tune address stops the import. A
  setpoint a model wires carries ``writable`` as
  :func:`~osprey_facility.validate.record_writable` answers for its record
  and its channel's value type; every other setpoint carries its band only.
  The band is never widened to reach a nominal: a nominal outside it is the
  build's ``behaviour-invalid`` stop. A wired setpoint whose record lacks a slot
  carries ``writable: false``, and the import names what it lacks in the
  words of the validate report, ``limits not writable: <address>: <what it
  lacks>``: the channel is refused until a person states it.
* ``simulation/behaviours.yaml``: the nominal the export states for each channel no model
  wires. A wired channel starts from its deck, so its nominal is not written
  and the import says how many it skipped.
* ``simulation/measurement/<model>.yaml``: for each model that carries wiring, the groups
  and instruments its wiring names, every measurement kind they allow
  (:func:`osprey_facility.kinds.builtin_kinds`) and pyAML's step and
  settle keys (:data:`TUNING`). ``quad`` and ``sext`` list the families the
  export tags as tune and chromaticity correctors; the import names the
  wired families each leaves out, and a role it does not write.
* ``vocabulary/classes.yaml``: one row per class of the mapping the vocabulary lacks,
  each declared branch ahead of the classes that extend it.
* ``identity.yaml``: the mapping's ``facility:`` block, which is then removed
  from ``mapping.yaml``; every other line of the mapping stays as written.
* ``simulation/scenarios/readout.yaml``: the readout the export states for each device's
  ``Monitor`` reading, as a scenario a deployer applies by choice (:func:`_readout`).
  A value at its identity (gain 1, offset 0, roll 0, crunch 0, polarity 1) is
  not written. An offset the family's ``monitor_inverse`` is seen to hold is
  served through the wiring's calibration and not written; any other offset,
  and a gain other than 1, is not carried. Every other value is written
  where it sits, where the model's engine declares that error for its wiring:
  a polarity on its reading as ``errors.channels.<readback address>.polarity``,
  a roll on the monitor as ``errors.devices.<device>.roll``. What is not
  carried is named in one line per family,
  ``import mml: readout not carried: <model>: family <family> (<fields>)``.

When ``limits.yaml`` exists, each record whose band differs from the export's
is reported and left as it is.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osprey_connectors.simulation.engines import record_addresses, wired_channels
from osprey_facility import source_tree
from osprey_facility.errors import ImportStop
from osprey_facility.layers import HEADER
from osprey_facility.layers.mml.decks import FREQUENCY, KICK
from osprey_facility.layers.mml.mapping import (
    MAPPING_FILE,
    MONITOR_FIELD,
    PHYSICS_UNITS,
    SETPOINT_ROLE,
    Mapping,
    Model,
    dump_mapping,
    exported_number,
    exported_text,
    field_roles,
)

if TYPE_CHECKING:  # the export services stay out of the import graph
    from osprey_facility.layers.mml.family import FamilyView, FieldView
    from osprey_facility.layers.mml.importer import Exports

__all__ = [
    "CLASSES_FILE",
    "IDENTITY_FILE",
    "LIMITS_FILE",
    "MEASUREMENT_DIR",
    "READOUT_FILE",
    "BEHAVIOURS_FILE",
    "TUNING",
    "Seeded",
    "band",
    "seed_once",
]

#: The files the import seeds once, each where its slot is authored.
LIMITS_FILE = source_tree.path("limits")
READOUT_FILE = source_tree.keyed_file("scenarios", "readout")
BEHAVIOURS_FILE = source_tree.path("behaviours")
CLASSES_FILE = source_tree.path("classes")
IDENTITY_FILE = source_tree.path("identity")

#: The directory of the per-model measurement files.
MEASUREMENT_DIR = source_tree.path("measurement")

#: pyAML's step and settle keys: counts, the fit order, sleeps in s, and the
#: corrector (rad), quadrupole (1/m), sextupole (1/m**2) and RF (Hz) steps.
TUNING: dict[str, int | float] = {
    "n_step": 5,
    "n_avg_meas": 1,
    "fit_order": 2,
    "sleep_between_step": 0.0,
    "sleep_between_meas": 0.0,
    "corrector_delta": 1.0e-5,
    "quad_delta": 1.0e-3,
    "sextu_delta": 1.0e-2,
    "frequency_delta": 100.0,
}

#: The field key a family states its operating band under.
_RANGE_KEY = "Range"

#: Each readout field the export states, at its identity.
_READOUT_IDENTITY: dict[str, float] = {
    "gain": 1.0,
    "offset": 0.0,
    "roll": 0.0,
    "crunch": 0.0,
    "polarity": 1.0,
}

#: The readout fields the Middle Layer corrects a reading by, Gain x (Raw - Offset);
#: the offset is the one the export's conversion can be seen to hold.
_OFFSET = "offset"
_GAIN = "gain"

#: The tolerance an inverse's offset matches a stated offset to.
_OFFSET_REL_TOL = 1.0e-9
_OFFSET_ABS_TOL = 1.0e-12

#: The mapping key that holds the identity block.
_FACILITY_KEY = "facility"

_SINGLE_PASS = "single_pass"  # noqa: S105 -- names a lattice mode, holds no secret

#: Each tuning group role and the MML tag of the families the export lists for it.
_TAGGED_ROLES: tuple[tuple[str, str], ...] = (
    ("quad", "Tune Corrector"),
    ("sext", "Chromaticity Corrector"),
)

#: Measurement group role -> the engine block of the family that fills it.
_GROUP_ENGINES: tuple[tuple[str, tuple[str, int]], ...] = (
    ("hcor", (KICK, 0)),
    ("vcor", (KICK, 1)),
    ("quad", ("PolynomB", 1)),
    ("sext", ("PolynomB", 2)),
)


@dataclass
class Seeded:
    """What one seeding pass did.

    Attributes:
        written: Every file written, in write order.
        lines: What the import prints, one line each.
    """

    written: list[Path] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Claim:
    """The family field an address is a channel of, and its place in it."""

    view: FamilyView
    fld: FieldView
    indices: tuple[int, ...]
    role: str | None


def seed_once(
    exports: Exports,
    mapping: Mapping,
    facility_dir: Path,
    views: Sequence[FamilyView],
) -> Seeded:
    """Write each seed-once file that does not exist yet.

    Runs after the layer's records are written: the wired addresses are read
    from the layer's ``models.yaml``, and the group each family token names
    from its ``groups.yaml``.

    Args:
        exports: What the import read.
        mapping: The layer's mapping, every slot decided.
        facility_dir: The ``facility`` directory.
        views: The judged families that carry channel records, in the order
            the importer wrote their channels.

    Returns:
        The files written and the lines to print.
    """
    models = _load(facility_dir / source_tree.layer_entry("mml", "models")) or []
    group_of = _group_of(_load(facility_dir / source_tree.layer_entry("mml", "groups")) or [])
    wired = {
        address
        for model in models
        for record in model.get("wiring") or ()
        for address in record_addresses(record)
    }
    value_types = {
        str(channel["id"]): str(channel.get("value_type") or "float")
        for channel in _load(facility_dir / source_tree.layer_entry("mml", "channels")) or []
    }
    claims = _claims(views, mapping)
    seeded = Seeded()

    records, not_writable = _limit_records(claims, wired, value_types)
    seeded.lines.extend(_misaligned_tables(claims))
    limits = facility_dir / LIMITS_FILE
    if limits.exists():
        existing = _load(limits)
        seeded.lines.extend(_differences(existing, records, value_types))
        seeded.lines.extend(_unrecorded(existing, records, value_types))
    else:
        if records:
            seeded.written.append(_write(limits, {"records": records}))
        seeded.lines.extend(not_writable)

    seeds = facility_dir / BEHAVIOURS_FILE
    if not seeds.exists():
        golden = _golden(claims, exports)
        skipped = sorted(set(golden) & wired)
        kept = {address: {"start": golden[address]} for address in sorted(set(golden) - wired)}
        if kept:
            seeded.written.append(_write(seeds, kept))
        seeded.lines.append(f"golden skipped: {len(skipped)} wired channels")

    by_name = {model.name: model for model in mapping.models.values()}
    carried: dict[str, set[str]] = {}
    for view in views:
        carried.setdefault(view.system, set()).add(view.raw_name)
    for entry in models:
        model = by_name.get(str(entry.get("name")))
        path = facility_dir / source_tree.keyed_file("measurement", str(entry.get("name")))
        if model is None or not entry.get("wiring") or path.exists():
            continue
        document, lines = _measurement(
            model,
            entry,
            mapping,
            carried.get(model.raw, set()),
            claims,
            group_of,
            exports.correctors.get(model.raw, {}),
        )
        seeded.written.append(_write(path, document))
        seeded.lines.extend(lines)

    readout = facility_dir / READOUT_FILE
    if not readout.exists():
        devices = {
            str(channel["id"]): str(channel["on"]["device"])
            for channel in _load(facility_dir / source_tree.layer_entry("mml", "channels")) or []
            if isinstance(channel.get("on"), dict) and channel["on"].get("device")
        }
        errors, carried_not = _readout(exports, mapping, models, views, devices)
        if errors:
            document = {
                "description": "The monitor readout the MML export states.",
                "errors": errors,
            }
            seeded.written.append(_write(readout, document))
        seeded.lines.extend(carried_not)

    classes = facility_dir / CLASSES_FILE
    rows = _class_rows(mapping)
    if not classes.exists():
        if rows:
            seeded.written.append(_write(classes, rows))
    else:
        held = {str(row.get("class")) for row in _load(classes) or ()}
        missing = [row for row in rows if row["class"] not in held]
        if missing:
            seeded.written.append(_append(classes, missing))

    seeded.written.extend(_identity(mapping, facility_dir, seeded))
    return seeded


# -- channels -----------------------------------------------------------------


def _claims(views: Iterable[FamilyView], mapping: Mapping) -> dict[str, _Claim]:
    """Each address under the family field its channel record takes its role from.

    That is the first field that names it, or, when a ``write`` field names an
    address an earlier field did not write, that ``write`` field.
    """
    roles = field_roles(mapping)
    claims: dict[str, _Claim] = {}
    for view in views:
        for fld in view.fields.values():
            role = roles.get(f"{view.raw_name}.{fld.name}")
            writes = role is not None and role.role == SETPOINT_ROLE
            found: dict[str, list[int]] = {}
            for key in fld.keys:
                for index, slot in enumerate(fld.slots(key)[: view.n_devices]):
                    address = exported_text(slot)
                    if address is None:
                        continue
                    held = claims.get(address)
                    if held is not None and (not writes or held.role == SETPOINT_ROLE):
                        continue
                    positions = found.setdefault(address, [])
                    if index not in positions:
                        positions.append(index)
            for address, positions in found.items():
                claims[address] = _Claim(
                    view, fld, tuple(positions), None if role is None else role.role
                )
    return claims


# -- limits -------------------------------------------------------------------


def band(declared: Any, indices: Sequence[int], devices: int) -> tuple[float | None, float | None]:
    """The band a ``Range`` states for one address, as two finite edges.

    A flat pair is the whole family's band. A table states one row per device,
    and the address takes the rows of the devices it sits at; a supply feeding
    several devices answers the band every one of them takes, the intersection
    of their rows. An edge that is not a finite number is no edge and comes
    back ``None``, as does every edge of a table whose rows do not line up
    with the family's devices.

    Args:
        declared: The field's ``Range`` value.
        indices: The 0-based device positions the address sits at.
        devices: How many devices the family has.

    Returns:
        ``(low, high)``, each ``None`` where the export states no finite edge.
    """
    if not isinstance(declared, (list, tuple)) or not declared:
        return None, None
    pairs: list[Any] = [declared]
    if any(isinstance(row, (list, tuple)) for row in declared):
        if len(declared) != devices:
            return None, None
        pairs = [declared[index] for index in indices]
    lows: list[float] = []
    highs: list[float] = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        low, high = exported_number(pair[0]), exported_number(pair[1])
        if low is not None and high is not None and low > high:
            low, high = high, low
        if low is not None:
            lows.append(low)
        if high is not None:
            highs.append(high)
    return (max(lows) if lows else None), (min(highs) if highs else None)


def _limit_records(
    claims: dict[str, _Claim], wired: set[str], value_types: dict[str, str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """One record per setpoint its field bands or a model wires, and one line per locked one.

    Args:
        claims: The claimed fields by address.
        wired: The addresses a model wires.
        value_types: Each channel's value type by address.

    Returns:
        The records, sorted by address, and a line for each wired setpoint
        whose record lacks a slot to be writable, naming what it lacks.
    """
    from osprey_facility.validate import missing_text, record_missing

    records: list[dict[str, Any]] = []
    not_writable: list[str] = []
    for address in sorted(claims):
        claim = claims[address]
        if claim.role != SETPOINT_ROLE:
            continue
        low, high = band(claim.fld.body.get(_RANGE_KEY), claim.indices, claim.view.n_devices)
        if address not in wired and low is None and high is None:
            continue
        record: dict[str, Any] = {"address": address}
        if low is not None:
            record["min_value"] = low
        if high is not None:
            record["max_value"] = high
        if address in wired:
            missing = record_missing(record, SETPOINT_ROLE, value_types[address])
            record["writable"] = missing == ()
            if missing:
                not_writable.append(
                    f"limits not writable: {address}: {missing_text(record, missing)}"
                )
        records.append(record)
    return records, not_writable


def _record_text(record: dict[str, Any], value_type: str) -> str:
    """What a setpoint's limits record states and lacks, in the validate report's words."""
    from osprey_facility.validate import missing_text, record_missing

    return missing_text(record, record_missing(record, SETPOINT_ROLE, value_type) or ())


def _differences(
    document: Any, records: list[dict[str, Any]], value_types: dict[str, str]
) -> list[str]:
    """One line per record of an existing file whose band is not the export's,
    naming what each side states and lacks."""
    rows = document.get("records") if isinstance(document, dict) else None
    stated = {
        str(row.get("address")): row
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict)
    }
    lines: list[str] = []
    for record in records:
        row = stated.get(record["address"])
        if row is None:
            continue
        ours = (exported_number(record.get("min_value")), exported_number(record.get("max_value")))
        theirs = (exported_number(row.get("min_value")), exported_number(row.get("max_value")))
        if ours != theirs:
            value_type = value_types[record["address"]]
            lines.append(
                f"limits differ: {record['address']}: file {_record_text(row, value_type)}; "
                f"export {_record_text(record, value_type)}"
            )
    return lines


#: How many addresses an import line about limits names before it counts the rest.
NAMED_ADDRESSES = 10


def _unrecorded(
    document: Any, records: list[dict[str, Any]], value_types: dict[str, str]
) -> list[str]:
    """The setpoints the export bands that an existing ``limits.yaml`` has no record
    for, as one count line and the first :data:`NAMED_ADDRESSES` addresses with
    what each record states and lacks. The file is authored, so the import names
    them and writes nothing."""
    rows = document.get("records") if isinstance(document, dict) else None
    stated = {
        str(row.get("address"))
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict)
    }
    missing = [record for record in records if record["address"] not in stated]
    if not missing:
        return []
    lines = [
        f"limits not recorded: {len(missing)} setpoints have a band in the export and no "
        f"record in {LIMITS_FILE}; the import writes none of them"
    ]
    for record in missing[:NAMED_ADDRESSES]:
        address = record["address"]
        lines.append(f"  {address}: {_record_text(record, value_types[address])}")
    if len(missing) > NAMED_ADDRESSES:
        lines.append(f"  and {len(missing) - NAMED_ADDRESSES} more")
    return lines


def _misaligned_tables(claims: dict[str, _Claim]) -> list[str]:
    """One line per setpoint field whose ``Range`` is a per-device table of another
    length than the family's devices: :func:`band` takes no edge from such a
    table, since no row can be matched to a device."""
    lines: list[str] = []
    seen: set[tuple[str, str]] = set()
    for claim in claims.values():
        if claim.role != SETPOINT_ROLE:
            continue
        key = (claim.view.raw_name, claim.fld.name)
        if key in seen:
            continue
        seen.add(key)
        declared = claim.fld.body.get(_RANGE_KEY)
        if not isinstance(declared, (list, tuple)) or not declared:
            continue
        if not any(isinstance(row, (list, tuple)) for row in declared):
            continue
        if len(declared) != claim.view.n_devices:
            lines.append(
                f"limits table skipped: {key[0]}.{key[1]} Range states {len(declared)} rows "
                f"for {claim.view.n_devices} devices; no edge is taken from it"
            )
    return sorted(lines)


# -- seeds --------------------------------------------------------------------


def _golden(claims: dict[str, _Claim], exports: Exports) -> dict[str, float]:
    """The hardware nominal the export states for each address that has one.

    A nominal in physics units is no hardware value, and rows that do not line
    up with the family's devices name no device; neither is a golden value.
    """
    golden: dict[str, float] = {}
    for address, claim in claims.items():
        block = exports.va.get(claim.view.system)
        families = block.get("families") if isinstance(block, dict) else None
        family = families.get(claim.view.raw_name) if isinstance(families, dict) else None
        nominals = family.get("nominals") if isinstance(family, dict) else None
        nominal = nominals.get(claim.fld.name) if isinstance(nominals, dict) else None
        if not isinstance(nominal, dict):
            continue
        units = nominal.get("units")
        if isinstance(units, str) and units.strip().lower() == PHYSICS_UNITS:
            continue
        values = nominal.get("values")
        if isinstance(values, (list, tuple)):
            if len(values) != claim.view.n_devices:
                continue
            values = values[claim.indices[0]]
        value = exported_number(values)
        if value is not None:
            golden[address] = value
    return golden


# -- measurement --------------------------------------------------------------


def _group_of(groups: list[dict[str, Any]]) -> dict[str, str]:
    """Each family token's group id: its own where a group has it, else the group naming it."""
    out: dict[str, str] = {}
    for group in groups:
        for name in group.get("names") or ():
            out.setdefault(str(name), str(group["id"]))
    out.update({str(group["id"]): str(group["id"]) for group in groups})
    return out


def _measurement(
    model: Model,
    entry: dict[str, Any],
    mapping: Mapping,
    carried: set[str],
    claims: dict[str, _Claim],
    group_of: dict[str, str],
    tagged: dict[str, tuple[str, ...]],
) -> tuple[dict[str, Any], list[str]]:
    """One wired model's measurement file, and a line per tuning role it narrows or leaves out.

    ``bpm``, ``hcor`` and ``vcor`` are each the first family of the model's
    wiring whose engine block fills the role. ``quad`` and ``sext`` list the
    families the export tags as tune and chromaticity correctors (``tagged``)
    that the model wires with the role's engine block, as their groups sorted;
    one line names the wired families of that block left out. A role whose
    wired families the export tags none of is not written, and one line says
    so. ``rf`` is the first setpoint wired to the engine's frequency, and
    ``tune`` the tune readback the model's ``tune`` block wires: its ``x``
    plane's address, or its one waveform address. ``kinds`` lists every
    built-in kind (:func:`osprey_facility.kinds.builtin_kinds`) whose members
    the file names, those a single-pass model allows only; an import never
    seeds a kind a deployment package registers. A group role names the
    group that holds the family, which is a fold of plane twins where the
    import folded them.
    """
    from osprey_facility.kinds import builtin_kinds

    groups: dict[str, Any] = {}
    monitors: dict[str, str] = {}
    filling: dict[str, list[tuple[str, str]]] = {}
    for raw, wired in model.wiring.items():
        if raw not in carried or wired.engine is None:
            continue
        engine = wired.engine
        token = mapping.mapped(raw)
        if engine.axis is not None:
            monitors.setdefault(engine.axis, group_of.get(token, token))
        for role, block in _GROUP_ENGINES:
            if (engine.attribute, engine.index) == block:
                groups.setdefault(role, group_of.get(token, token))
                filling.setdefault(role, []).append((raw, token))
    lines: list[str] = []
    for role, tag in _TAGGED_ROLES:
        groups.pop(role, None)
        families = filling.get(role, [])
        listed = [token for raw, token in families if raw in tagged.get(role, ())]
        rest = [token for raw, token in families if raw not in tagged.get(role, ())]
        if listed:
            ids = sorted({group_of.get(token, token) for token in listed})
            groups[role] = ids
            if rest:
                lines.append(
                    f"measurement {model.name}: {role} lists {', '.join(ids)}; "
                    f"also wired: {', '.join(rest)}"
                )
        elif families:
            lines.append(
                f"measurement {model.name}: {role} not seeded: the export tags no {tag}; "
                f"wired: {', '.join(rest)}"
            )
    if monitors:
        groups["bpm"] = monitors.get("x", next(iter(monitors.values())))
    ordered = {
        role: groups[role] for role in ("bpm", "hcor", "vcor", "quad", "sext") if role in groups
    }

    instruments: dict[str, str] = {}
    frequency = sorted(
        str(record["address"])
        for record in wired_channels(entry.get("wiring") or ())
        if (record.get("engine") or {}).get("attribute") == FREQUENCY
        and claims.get(str(record["address"])) is not None
        and claims[str(record["address"])].role == SETPOINT_ROLE
    )
    if frequency:
        instruments["rf"] = frequency[0]
    wired_addresses = {
        address for record in entry.get("wiring") or () for address in record_addresses(record)
    }
    tune = model.tune
    if tune is not None:
        address = tune.address if tune.address is not None else tune.planes.get("x")
        if address is not None and address in wired_addresses:
            instruments["tune"] = address

    settings = (entry.get("settings") or {}).get(entry.get("engine")) or {}
    periodic = settings.get("solve") != _SINGLE_PASS
    kinds = [
        kind
        for kind, declaration in builtin_kinds().items()
        if all(member in ordered or member in instruments for member in declaration.members)
        and (periodic or declaration.single_pass)
    ]

    document: dict[str, Any] = {"kinds": kinds, "groups": ordered}
    if instruments:
        document["instruments"] = dict(sorted(instruments.items()))
    document.update(TUNING)
    return document, lines


# -- readout ------------------------------------------------------------------


def _roster(entry: dict[str, Any]) -> set[tuple[str, str]]:
    """The ``(address, field)`` errors a model's engine declares for its raw wiring.

    The plug-in's ``error_variables`` is called on the wiring and settings as
    written; what it raises propagates. A plug-in without it declares none. A
    monitor's roll is keyed by its element, so it reads ``(<element>, roll)``.

    Raises:
        ImportStop: ``reference-missing`` when no plug-in is registered under
            the model's engine.
    """
    from osprey_connectors.simulation.engine_runtime import lookup_engine
    from osprey_connectors.simulation.engines import ENGINE_GROUP

    engine = str(entry.get("engine"))
    plugin = lookup_engine(engine)
    if plugin is None:
        raise ImportStop(
            "reference-missing",
            [
                f"model {entry.get('name')}: engine {engine} has no plug-in in the "
                f"{ENGINE_GROUP} entry-point group; imported models run on pyat"
            ],
        )
    declare = getattr(plugin, "error_variables", None)
    if declare is None:
        return set()
    slots = declare(entry.get("wiring") or [], entry.get("settings"))
    return {(slot.address, slot.field) for slot in slots.values()}


#: Where a readout value is stated: on the reading, or on the monitor device.
_ON_DEVICE = frozenset({"roll"})


def _readout(
    exports: Exports,
    mapping: Mapping,
    models: list[dict[str, Any]],
    views: Sequence[FamilyView],
    devices: dict[str, str],
) -> tuple[dict[str, dict[str, dict[str, float]]], list[str]]:
    """The export's readout values as scenario errors, and a line per family it cannot carry.

    The Middle Layer corrects a reading as Gain x (Raw - Offset), the offset
    in the reading's hardware units. A served reading is the model's position
    through the family's ``monitor_inverse``, so an offset that inverse is
    seen to hold is applied once already and written nowhere else
    (:func:`_in_conversion`); an offset it is not seen to hold, and any gain
    other than 1, is not carried, since the export gives nothing to check the
    inverse's gain against.

    Every other value is carried where the model's engine declares it (its
    plug-in's ``error_variables``, resolved through
    :func:`~osprey_connectors.simulation.engine_runtime.lookup_engine`): a
    polarity on the readback address of its device's ``Monitor`` field, under
    ``channels``; a roll on that device, under ``devices``, when the engine
    declares a roll for the reading's monitor element. A monitor element
    takes one roll, from the first device that states one for it, even at
    identity: a roll for it from a second device, or a second value from the
    same one, is not carried.

    Args:
        exports: What the import read.
        mapping: The layer's mapping.
        models: The layer's models as written.
        views: The judged families, in import order.
        devices: The device each of the layer's channels is on, by address.

    Returns:
        ``{"channels": {address: {field: value}}, "devices": {device: {field:
        value}}}``, each block present only when it holds a value and every
        level sorted, and the lines, in import order.

    Raises:
        ImportStop: ``reference-missing`` when a model's engine has no
            registered plug-in.
    """
    rosters = {str(entry.get("name")): _roster(entry) for entry in models}
    element_of = {
        str(record["address"]): str(record["element"])
        for entry in models
        for record in wired_channels(entry.get("wiring") or ())
        if record.get("element") is not None and not record.get("mixed")
    }
    found: dict[str, dict[str, dict[str, float]]] = {"channels": {}, "devices": {}}
    # The device each monitor element's roll is stated on, once one is.
    rolled: dict[str, str] = {}
    lines: list[str] = []
    for view in views:
        model = mapping.models.get(view.system)
        block = exports.va.get(view.system)
        families = block.get("families") if isinstance(block, dict) else None
        family = families.get(view.raw_name) if isinstance(families, dict) else None
        stated = (family.get(MONITOR_FIELD) or {}) if isinstance(family, dict) else {}
        values = stated.get("readout") if isinstance(stated, dict) else None
        monitor = view.fields.get(MONITOR_FIELD)
        if model is None or not isinstance(values, dict) or monitor is None:
            continue
        roster = rosters.get(model.name, set())
        converted = _in_conversion(stated, values, view.n_devices)
        dropped: set[str] = set()
        for name, row in values.items():
            identity = _READOUT_IDENTITY.get(name)
            if isinstance(row, (list, tuple)) and len(row) != view.n_devices:
                dropped.add(name)
                continue
            for device in range(view.n_devices):
                value = _per_device(row, device, view.n_devices)
                if value is None:
                    continue
                address = _device_address(monitor, device)
                where = _readout_target(address, name, roster, element_of, devices)
                # The first device to state a roll for an element claims it, at
                # identity too, so another device's roll there is not carried.
                if where is not None and where[0] == "devices":
                    element = element_of[str(address)]
                    if rolled.setdefault(element, where[1]) != where[1]:
                        if value != identity:
                            dropped.add(name)
                        continue
                if value == identity:
                    continue
                if name == _OFFSET:
                    if not converted:
                        dropped.add(name)
                    continue
                if name == _GAIN or where is None:
                    dropped.add(name)
                    continue
                held = found[where[0]].setdefault(where[1], {})
                if held.get(name, value) != value:
                    dropped.add(name)
                    continue
                held[name] = value
        if dropped:
            lines.append(
                f"import mml: readout not carried: {model.name}: family {view.raw_name} "
                f"({', '.join(sorted(dropped))})"
            )
    ordered = {
        block: {target: dict(sorted(by[target].items())) for target in sorted(by)}
        for block, by in found.items()
        if by
    }
    return ordered, lines


def _readout_target(
    address: str | None,
    name: str,
    roster: set[tuple[str, str]],
    element_of: dict[str, str],
    devices: dict[str, str],
) -> tuple[str, str] | None:
    """The ``(block, target)`` one readout value is stated under, or ``None``."""
    if address is None:
        return None
    if name not in _ON_DEVICE:
        return ("channels", address) if (address, name) in roster else None
    element = element_of.get(address)
    device = devices.get(address)
    if element is None or device is None or (element, name) not in roster:
        return None
    return ("devices", device)


def _in_conversion(stated: dict[str, Any], values: dict[str, Any], devices: int) -> bool:
    """Whether a family's ``monitor_inverse`` is seen to hold its stated readout offset.

    It is when the inverse is linear, the family states a non-zero offset, and
    every device's inverse offset is that device's stated offset: the inverse
    then serves Raw = Offset + (position / Gain), the reading the Middle
    Layer's correction turns back into the position. A family stating no
    offset gives no such evidence.
    """
    inverse = stated.get("monitor_inverse")
    offsets = values.get("offset")
    if not isinstance(inverse, dict) or inverse.get("kind") != "linear" or offsets is None:
        return False
    seen = False
    for device in range(devices):
        offset = _per_device(offsets, device, devices)
        held = _per_device(inverse.get("offset"), device, devices)
        if offset is None or held is None:
            return False
        if not math.isclose(held, offset, rel_tol=_OFFSET_REL_TOL, abs_tol=_OFFSET_ABS_TOL):
            return False
        seen = seen or offset != 0.0
    return seen


def _per_device(row: Any, device: int, devices: int) -> float | None:
    """One device's finite value of a per-device row, a scalar broadcast to every device."""
    if isinstance(row, (list, tuple)):
        return exported_number(row[device]) if len(row) == devices else None
    return exported_number(row)


def _device_address(fld: FieldView, device: int) -> str | None:
    """The address one device answers on through a field, or ``None``."""
    for key in fld.keys:
        slots = fld.slots(key)
        address = exported_text(slots[device]) if device < len(slots) else None
        if address is not None:
            return address
    return None


# -- classes ------------------------------------------------------------------


def _class_rows(mapping: Mapping) -> list[dict[str, str]]:
    """A row per class the vocabulary lacks, every parent ahead of its children."""
    from osprey_facility.validate import known_classes

    known = set(known_classes())
    rows: list[dict[str, str]] = []
    pending = {
        name: branch.parent for name, branch in mapping.branches.items() if name not in known
    }
    while pending:
        ready = sorted(name for name, parent in pending.items() if parent not in pending)
        if not ready:  # a cycle the mapping check refuses; state it and let the build stop
            ready = sorted(pending)
        for name in ready:
            rows.append({"class": name, "parent": pending.pop(name)})
            known.add(name)
    classes: dict[str, str] = {}
    for family in mapping.families.values():
        if family.class_ is None or family.branch is None or family.class_ in known:
            continue
        classes.setdefault(family.class_, family.branch)
    rows.extend({"class": name, "parent": classes[name]} for name in sorted(classes))
    return rows


# -- identity -----------------------------------------------------------------


def _identity(mapping: Mapping, facility_dir: Path, seeded: Seeded) -> list[Path]:
    """Seed ``identity.yaml`` from the mapping's ``facility:`` block and remove the block."""
    identity = mapping.identity
    if identity is None:
        return []
    path = facility_dir / IDENTITY_FILE
    if path.exists():
        seeded.lines.append(f"facility: block ignored; {IDENTITY_FILE} exists")
        return []
    document: dict[str, Any] = {"code": identity.code}
    if identity.name is not None:
        document["name"] = identity.name
    if identity.description is not None:
        document["description"] = identity.description
    written = [_write(path, document)]
    source = facility_dir / MAPPING_FILE
    text = source.read_text(encoding="utf-8")
    stated = _parse(text)
    if isinstance(stated, dict) and _FACILITY_KEY in stated:
        del stated[_FACILITY_KEY]
        kept = _without_block(text, _FACILITY_KEY)
        if kept is None or _parse(kept) != stated:
            kept = dump_mapping(stated)
        source.write_text(kept, encoding="utf-8")
        written.append(source)
    return written


def _without_block(text: str, key: str) -> str | None:
    """A block-style document without one top-level key, every other line as written.

    The key's block is its own line and the indented lines under it, through
    the last one that is not blank.

    Returns:
        The remaining text, or ``None`` when no line opens with the key.
    """
    lines = text.splitlines(keepends=True)
    start = next((n for n, line in enumerate(lines) if line.startswith(f"{key}:")), None)
    if start is None:
        return None
    end = start + 1
    for n in range(start + 1, len(lines)):
        if not lines[n].strip():
            continue
        if not lines[n][0].isspace():
            break
        end = n + 1
    return "".join(lines[:start] + lines[end:])


# -- reading and writing ------------------------------------------------------


def _load(path: Path) -> Any:
    return _parse(path.read_text(encoding="utf-8"))


def _parse(text: str) -> Any:
    from osprey_connectors import yaml_loader

    return yaml_loader.safe_load(text)


def _append(path: Path, rows: list[dict[str, str]]) -> Path:
    """Append class rows to an existing ``classes.yaml``, leaving its rows and comments as they are."""
    from osprey_connectors import yaml_loader

    text = yaml_loader.safe_dump(
        rows, sort_keys=False, default_flow_style=False, allow_unicode=True, width=100
    )
    held = path.read_text(encoding="utf-8")
    if held and not held.endswith("\n"):
        held += "\n"
    path.write_text(held + text, encoding="utf-8")
    return path


def _write(path: Path, document: Any) -> Path:
    from osprey_connectors import yaml_loader

    text = yaml_loader.safe_dump(
        document, sort_keys=False, default_flow_style=False, allow_unicode=True, width=100
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{HEADER}\n{text}", encoding="utf-8")
    return path
