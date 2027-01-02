"""The pyAML view: one pyAML configuration per measured model.

Written to ``<render>/data/pyaml/<model>/`` for every model the render serves
that names a deck and has a ``simulation/measurement/<model>.yaml``::

    configuration.yaml   the pyAML accelerator: its design simulator, the
                         ``live`` OSPREY control system, one device per magnet
                         and BPM the model wires and per instrument the
                         measurement file names, each magnet and BPM named
                         after its device and typed by the device's class,
                         one ``cfm_magnet`` per combined-function magnet whose
                         strength devices it can hold (:func:`_combined`), in
                         place of their magnets, one array per group role, named
                         after its group, or after the role when the role
                         names several (one group named as both ``hcor`` and
                         ``vcor`` is two arrays, one per plane; a group role
                         only a registered kind declares has no array), one
                         array per other group the view holds an element of,
                         and each measurement kind's tool section, written by
                         the kind's declaration (:mod:`osprey_facility.kinds`)
    lattice.json         the design simulator's lattice, referenced as
                         ``$path(lattice.json)``: the model's deck with each
                         corrector the view drives carrying its kick as the
                         dipole polynomials pyAML reads, as the model's engine
                         writes it
    <kind files>         each file a kind's declaration adds to the view
                         (``view_files``): the built-in ``trm`` and ``crm`` add
                         ``trm.json`` and ``crm.json``, the tune and
                         chromaticity response matrices of the design optics,
                         for a periodic model whose group has a finite column
                         for every member; the correction tool that loads one
                         is added only when the matrix can drive a two-plane
                         correction (rank two); without it the build notes why

A model whose path does not close (the built ``periodic`` is false) has no
design simulator (``simulators: []``): pyAML's design simulator solves a
periodic orbit. A measured model whose deck pyAT cannot load stops the render
before it writes anything (:func:`check_measured_decks`), and so does one the
view cannot name the elements of (:func:`check_view_elements`). Every other model the
render serves names a note on stderr saying why it has no view. A setpoint pyAML cannot
convert is left out of the view and named in a note.

Every name the configuration holds comes from :mod:`pyaml_cs_osprey.names`, so
the view, the measurement tools and a reader of the configuration cannot spell
one two ways. Nothing in a view depends on where the render sits: references
between its files are relative, and equal sources and configs give equal bytes.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osprey.facility.views import ViewInputs, report_note
from osprey.facility.views.facts import CONFIGURATION_FILE, PYAML_DIR
from osprey_connectors.simulation.engines import wired_channels
from osprey_facility import TEXTURE, source_tree
from osprey_facility.measurement_groups import (
    GROUP_ROLES,
    ROLE_PLANES,
    measurement_groups,
    tune_references,
    wiring,
)
from osprey_facility.records import FacilityRecords
from osprey_facility.sources import group_families

if TYPE_CHECKING:
    from osprey_facility.kinds import ViewContext
    from pyaml_cs_osprey.names import ViewNames

__all__ = [
    "CONFIGURATION_FILE",
    "LATTICE_FILE",
    "PYAML_DIR",
    "check_measured_decks",
    "check_view_elements",
    "kind_records",
    "measured_models",
    "pyaml_view_wanted",
    "view_names",
    "write_pyaml_view",
]

#: The file a model record is named in when no source states it.
_MODELS_FILE = source_tree.path("models")

#: The deck's copy beside the configuration.
LATTICE_FILE = "lattice.json"

#: Each device class the view renders as a magnet and the pyAML magnet it is.
MAGNET_TYPES: dict[str, str] = {
    "HCorrector": "pyaml.magnet.hcorrector",
    "VCorrector": "pyaml.magnet.vcorrector",
    "Quadrupole": "pyaml.magnet.quadrupole",
    "Sextupole": "pyaml.magnet.sextupole",
    "Octupole": "pyaml.magnet.octupole",
    "SkewQuadrupole": "pyaml.magnet.skewquad",
    "SkewSextupole": "pyaml.magnet.skewsext",
    "SkewOctupole": "pyaml.magnet.skewoctu",
}

#: Each of those classes and the unit of the integrated strength pyAML steps it in.
STRENGTH_UNITS: dict[str, str] = {
    "HCorrector": "rad",
    "VCorrector": "rad",
    "Quadrupole": "1/m",
    "Sextupole": "1/m**2",
    "Octupole": "1/m**3",
    "SkewQuadrupole": "1/m",
    "SkewSextupole": "1/m**2",
    "SkewOctupole": "1/m**3",
}

#: Each of those classes and the multipole pyAML names its strength by in a
#: combined-function magnet, in the order the view lists them.
MULTIPOLES: dict[str, str] = {
    "HCorrector": "B0",
    "VCorrector": "A0",
    "Quadrupole": "B1",
    "SkewQuadrupole": "A1",
    "Sextupole": "B2",
    "SkewSextupole": "A2",
    "Octupole": "B3",
    "SkewOctupole": "A3",
}

#: The device class of a combined-function magnet, and the relation each of its
#: strength devices states to it.
_CFM_CLASS = "CombinedFunctionMagnet"
_PART_OF = "part_of"

#: The corrector class of each plane a setpoint steers.
_STEERING: dict[str, str] = {"x": "HCorrector", "y": "VCorrector"}

#: The plane each corrector class steers.
_PLANES: dict[str, str] = {kind: plane for plane, kind in _STEERING.items()}

#: The device class every corrector descends from, and the one every BPM does.
_CORRECTOR_CLASS = "Corrector"
_BPM_CLASS = "BeamPositionMonitor"

ACCELERATOR_TYPE = "pyaml.accelerator"
SIMULATOR_TYPE = "pyaml.lattice.simulator"
CONTROL_SYSTEM_TYPE = "pyaml_cs_osprey.controlsystem"
BPM_TYPE = "pyaml.diagnostics.bpm"
BPM_ARRAY_TYPE = "pyaml.arrays.bpm"
MAGNET_ARRAY_TYPE = "pyaml.arrays.magnet"
ELEMENT_ARRAY_TYPE = "pyaml.arrays.element"
CFM_TYPE = "pyaml.magnet.cfm_magnet"
IDENTITY_CFM_MODEL_TYPE = "pyaml.magnet.identity_cfm_model"
LINEAR_CFM_MODEL_TYPE = "pyaml.magnet.linear_cfm_model"
INLINE_MATRIX_TYPE = "pyaml.magnet.inline_matrix"
LINEAR_MODEL_TYPE = "pyaml.magnet.linear_model"
INLINE_CURVE_TYPE = "pyaml.magnet.inline_curve"
RF_PLANT_TYPE = "pyaml.rf.rf_plant"
TUNE_MONITOR_TYPE = "pyaml.diagnostics.tune_monitor"
RESPONSE_MATRIX_DATA_TYPE = "pyaml.tuning_tools.response_matrix_data"

#: pyAML exposes these as ``accelerator.design`` and ``accelerator.live``.
SIMULATOR_NAME = "design"
CONTROL_SYSTEM_NAME = "live"

#: The speed of light in m/s, exact; pyAML's rigidity is the energy in eV over it.
_SPEED_OF_LIGHT = 299792458.0

#: Wide enough that no generated string or reference is folded across lines.
_YAML_WIDTH = 4096


@dataclass(frozen=True)
class _Magnet:
    """One magnet: a device, the setpoint of its strength and what it takes of it.

    Attributes:
        device: The device's id.
        address: The setpoint address; for a strength set from the supplies of
            its combined-function magnet the id of its wiring record.
        kind: The device class it is rendered as, a key of :data:`MAGNET_TYPES`.
        entry: The setpoint's wiring entry, with its ``readback``.
        pieces: ``(element, weight)`` of each slice of the entry on this device.
        supplied: Whether the strength is set from the supplies of its
            combined-function magnet: channels on the magnet, none on the
            strength's own device.
    """

    device: str
    address: str
    kind: str
    entry: Mapping[str, Any]
    pieces: tuple[tuple[str, float], ...]
    supplied: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return self.device, self.address

    @property
    def steers(self) -> bool:
        return self.kind in _STEERING.values()


@dataclass(frozen=True)
class _Bpm:
    """One BPM: its device id, monitored element and readbacks by plane."""

    device: str
    element: str
    planes: Mapping[str, str]


# --- which models -------------------------------------------------------------


def measured_models(inputs: ViewInputs) -> tuple[list[str], dict[str, str]]:
    """The models a render writes a pyAML view for, and why each other one has none.

    Args:
        inputs: The render's view inputs.

    Returns:
        ``(written, omitted)``: the model names, sorted, and each simulated model
        that has no view with the reason, sorted by name. ``texture`` is never
        named.
    """
    written: list[str] = []
    omitted: dict[str, str] = {}
    for model in sorted(inputs.records.of_kind("model"), key=lambda record: str(record["name"])):
        name = str(model["name"])
        if name == TEXTURE:
            continue
        if name not in inputs.simulated:
            continue
        if not model.get("deck"):
            omitted[name] = "the model names no deck"
        elif not model.get("measurement"):
            omitted[name] = f"no {source_tree.keyed_file('measurement', name)}"
        else:
            written.append(name)
    return written, omitted


def pyaml_view_wanted(inputs: ViewInputs) -> tuple[bool, str]:
    """Whether a render carries the pyAML view, and what decided it.

    Args:
        inputs: The render's view inputs.

    Returns:
        ``(True, ...)`` when one simulated model names a deck and has a
        measurement file; otherwise ``False`` with the reason, which names each
        served deck model as its note would.
    """
    written, omitted = measured_models(inputs)
    if written:
        return True, "a served deck model has a measurement file"
    if not omitted:
        return False, "no simulated model names a deck"
    return False, "; ".join(_omitted_note(name, reason) for name, reason in omitted.items())


def _omitted_note(model: str, reason: str) -> str:
    return f"pyAML view omitted for {model}: {reason}"


# --- the configuration ----------------------------------------------------------


def _yaml_text(body: Mapping[str, Any]) -> str:
    """``body`` as block-style YAML in insertion order, no line folded."""
    from osprey_connectors import yaml_loader

    return yaml_loader.safe_dump(
        dict(body),
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=_YAML_WIDTH,
    )


def _path_reference(target: str) -> str:
    return f"$path({target})"


def _reference(address: str, unit: str | None, *, readback: str | None = None) -> str:
    """A pyaml_cs_osprey channel reference, with ``[unit]`` when one is given."""
    text = f"({readback}, {address})" if readback and readback != address else address
    return f"{text}[{unit}]" if unit else text


def _slice_elements(entry: Mapping[str, Any]) -> list[tuple[str, float]]:
    """``(element, weight)`` of every slice of a wiring entry, a bare element weighing 1.

    The weight is what the element takes of the record's value: the slice's
    ``weight`` times its ``factor``.
    """
    return [(element, weight) for _, element, weight in _device_slices(entry, None)]


def _device_slices(
    entry: Mapping[str, Any], owner: str | None
) -> list[tuple[str | None, str, float]]:
    """``(device, element, weight)`` of every slice of a wiring entry.

    A slice that names no device is on ``owner``, the device the entry's
    channel is on, and so is a bare element.
    """
    if entry.get("element") is not None:
        return [(owner, str(entry["element"]), 1.0)]
    pieces = []
    for piece in entry.get("slices") or []:
        weight = 1.0 if piece.get("weight") is None else float(piece["weight"])
        factor = 1.0 if piece.get("factor") is None else float(piece["factor"])
        device = piece.get("device")
        pieces.append(
            (str(device) if device is not None else owner, str(piece["element"]), weight * factor)
        )
    return pieces


def _lattice_names(elements: Sequence[str]) -> str:
    """pyAML's ``list(a,b)`` selector of the deck elements a device drives."""
    return f"list({','.join(dict.fromkeys(elements))})"


@dataclass(frozen=True)
class _Deck:
    """The facts a view reads off the model's deck."""

    energy_ev: float
    lengths: Mapping[str, float]
    lattice: Any


def _load_deck(path: Path) -> _Deck:
    import at

    lattice = at.load_lattice(str(path))
    lengths: dict[str, float] = {}
    for element in lattice:
        lengths.setdefault(str(element.FamName), float(element.Length))
    return _Deck(energy_ev=float(lattice.energy), lengths=lengths, lattice=lattice)


def check_measured_decks(inputs: ViewInputs) -> None:
    """Stop when a model the view is written for has a deck pyAT cannot load.

    Each model :func:`measured_models` writes a view for is loaded once with
    pyAT, the loader the view reads its deck with; what decides is whether the
    load succeeds, never the model's engine. Called before a render writes
    anything, so a stop leaves no file behind.

    Args:
        inputs: The render's view inputs.

    Raises:
        FacilityBuildError: ``view-unsupported`` naming the model, its
            measurement kinds and its deck, chained to pyAT's error.
    """
    from osprey_facility.errors import FacilityBuildError
    from osprey_facility.validate import stating_files

    written, _ = measured_models(inputs)
    for model in written:
        record = inputs.records.require("model", model)
        deck = str(record["deck"])
        try:
            _load_deck(inputs.facility_dir / deck)
        except Exception as failure:  # any loader failure is the same stop
            kinds = ", ".join(str(kind) for kind in (record["measurement"].get("kinds") or []))
            measures = f"measures {kinds}" if kinds else "has a measurement file"
            raise FacilityBuildError(
                "view-unsupported",
                model,
                stating_files(record, None, fallback=_MODELS_FILE),
                f"give model {model} a deck pyAT loads, or remove "
                f"{source_tree.keyed_file('measurement', model)}",
                record_kind="model",
                detail=(
                    f"model {model} {measures}, but its deck {deck} cannot be loaded by "
                    f"the measurement view (pyAT): {failure}"
                ),
            ) from failure


def _mixes_thin_and_thick(magnet: _Magnet, deck: _Deck) -> bool:
    """Whether the magnet's slices mix zero-length and thick elements of the deck."""
    lengths = [deck.lengths.get(element, 0.0) for element, _ in magnet.pieces]
    # Stand-in until pyAML round-trips or refuses a magnet whose slices mix zero-length and thick elements; this refusal goes with it.
    return 0.0 in lengths and any(lengths)


def _magnet_model(
    magnet: _Magnet, deck: _Deck, limits: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any] | None:
    """The pyAML model one magnet's setpoint is converted by, or ``None`` when pyAML has none.

    pyAML's strength is the integrated field over the rigidity. The deck holds
    ``curve(hardware) * weight`` on each slice, so the magnet's integrated
    strength is ``curve(hardware) * scale`` with ``scale`` the sum of the slice
    weights times their lengths for a multipole and of the weights for a kick
    or for a magnet whose every slice is zero-length, which pyAML reads at
    unit length:
    a linear curve becomes a ``linear_model`` of factor ``gain * scale * brho``,
    a table an ``inline_curve`` of ``(hardware, value * scale * brho)`` rows
    extended one knot span past each end and past the address's limits band.
    A curve pyAML cannot represent (one per slice, a zero gain or scale, a table
    that is not strictly monotone) has no model. Nor has a magnet whose slices
    mix zero-length and thick elements: pyAML writes one polynomial into every
    slice, which a zero-length slice reads as integrated and a thick one per
    metre.
    """
    from osprey_connectors.simulation.engines import Linear, Table, curve_from_record

    entry = magnet.entry
    calibration = entry.get("calibration") or {}
    pieces = magnet.pieces
    if any((piece.get("curve") is not None) for piece in entry.get("slices") or []):
        return None
    if _mixes_thin_and_thick(magnet, deck):
        return None
    lengths = [deck.lengths.get(element, 0.0) for element, _ in pieces]
    unit = magnet.steers or not any(lengths)
    scale = sum(
        weight * (1.0 if unit else length)
        for (_, weight), length in zip(pieces, lengths, strict=True)
    )
    if scale == 0.0:
        return None
    brho = deck.energy_ev / _SPEED_OF_LIGHT
    model: dict[str, Any] = {
        "type": LINEAR_MODEL_TYPE,
        "unit": STRENGTH_UNITS[magnet.kind],
        "hardware_unit": str(entry.get("unit") or ""),
        "powerconverter": _reference(magnet.address, None, readback=_pair(entry)),
    }
    curve = curve_from_record(calibration.get("curve"))
    if curve is None:
        curve = Linear(gain=1.0, offset=0.0)
    if isinstance(curve, Linear):
        if curve.gain == 0.0:
            return None
        model["calibration_factor"] = float(curve.gain * scale * brho)
        if curve.offset:
            model["calibration_offset"] = float(-curve.offset / curve.gain)
        return model
    if isinstance(curve, Table):
        knots = _table_knots(curve, limits.get(magnet.address) or {})
        if knots is None:
            return None
        model["curve"] = {
            "type": INLINE_CURVE_TYPE,
            "mat": [[hardware, value * scale * brho] for hardware, value in knots],
        }
        return model
    return None


def _pair(entry: Mapping[str, Any]) -> str | None:
    return entry.get("readback")


def _table_knots(table: Any, limit: Mapping[str, Any]) -> list[tuple[float, float]] | None:
    """A table's knots in ascending hardware value, extended past both ends.

    The rows are reversed only when the grid falls, so each stays paired with its
    value. Each end gains one knot on its end segment, one knot span past the end
    or past the limits band's bound there, whichever is further out, so a
    strength past the table is extrapolated as the simulator does, never
    clamped.
    """
    grid = [float(point) for point in table.grid]
    values = [float(value) for value in table.values]
    if len(grid) < 2:
        return None
    if grid[-1] < grid[0]:
        grid.reverse()
        values.reverse()
    steps = [b - a for a, b in zip(values, values[1:], strict=False)]
    if not (all(step > 0 for step in steps) or all(step < 0 for step in steps)):
        return None
    knots = list(zip(grid, values, strict=True))
    low_span = grid[1] - grid[0]
    low = min(grid[0], _bound(limit, "min_value", grid[0])) - low_span
    knots.insert(0, (low, values[0] + (values[1] - values[0]) / low_span * (low - grid[0])))
    high_span = grid[-1] - grid[-2]
    high = max(grid[-1], _bound(limit, "max_value", grid[-1])) + high_span
    knots.append((high, values[-1] + (values[-1] - values[-2]) / high_span * (high - grid[-1])))
    return knots


def _bound(limit: Mapping[str, Any], key: str, default: float) -> float:
    value = limit.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return default
    return float(value)


def _device_order(records: FacilityRecords, members: Iterable[str]) -> list[str]:
    """``members`` once each in ``(s, id)`` order, a device with no ``s`` after every placed one."""

    def key(device: str) -> tuple[float, str]:
        s = (records.record("device", device) or {}).get("s")
        return (float(s) if isinstance(s, int | float) else math.inf, device)

    return sorted(dict.fromkeys(str(member) for member in members), key=key)


def _lineages(records: FacilityRecords) -> Callable[[str | None], tuple[str, ...]]:
    """Each device's class and every class above it, nearest first; empty with no class."""
    from osprey_facility.validate import vocabulary

    parents: dict[str, str | None] = {
        str(row["name"]): row.get("parent") for row in vocabulary()["classes"]
    }
    for row in records.document.get("classes") or []:
        parents[str(row["class"])] = row.get("parent")
    known: dict[str | None, tuple[str, ...]] = {None: ()}

    def lineage(device: str | None) -> tuple[str, ...]:
        if device not in known:
            chain: list[str] = []
            current = (records.record("device", str(device)) or {}).get("class")
            while current is not None and current not in chain:
                chain.append(str(current))
                current = parents.get(str(current))
            known[device] = tuple(chain)
        return known[device]

    return lineage


def _magnet_kind(lineage: Sequence[str], plane: Any) -> str | None:
    """The magnet a setpoint on a device of this class is, or ``None``.

    A quadrupole, sextupole or octupole is what its class says. A corrector,
    and a device that states no class, is the corrector of the plane the
    setpoint steers; a corrector whose setpoint states no plane is what its
    class says.
    """
    for name in lineage:
        if name in MAGNET_TYPES and name not in _STEERING.values():
            return name
    if lineage and _CORRECTOR_CLASS not in lineage:
        return None
    if plane in _STEERING:
        return _STEERING[str(plane)]
    return next((name for name in lineage if name in MAGNET_TYPES), None)


@dataclass(frozen=True)
class _Elements:
    """The elements of one model's view and the arrays they make.

    Attributes:
        magnets: Every magnet, along the lattice.
        bpms: Every BPM, along the lattice.
        roles: Each group role the measurement file names to its members: a
            magnet's ``(device, address)``, a BPM's device id.
        groups: Each group holding an element of the view to its members, a
            magnet's ``(device, address)`` or a BPM's device id.
        bodies: Each combined-function magnet's device id to the magnets that
            are its strengths, along the lattice.
    """

    magnets: tuple[_Magnet, ...]
    bpms: tuple[_Bpm, ...]
    roles: Mapping[str, tuple[Any, ...]]
    groups: Mapping[str, tuple[Any, ...]]
    bodies: Mapping[str, tuple[_Magnet, ...]]


def _stop(records: FacilityRecords, model: str, detail: str, remedy: str) -> Exception:
    from osprey_facility.errors import FacilityBuildError
    from osprey_facility.validate import stating_files

    record = records.require("model", model)
    return FacilityBuildError(
        "view-unsupported",
        model,
        stating_files(record, None, fallback=_MODELS_FILE),
        remedy,
        record_kind="model",
        detail=detail,
    )


def _no_element(
    records: FacilityRecords,
    model: str,
    role: str,
    address: str,
    lineage: Callable[[str | None], tuple[str, ...]],
) -> Exception:
    """The stop for a group role's member the view has no element for.

    A magnet role's member is blamed on each device its setpoint supplies, the
    device a slice names or else the one its channel is on, with the reason
    the view has no magnet for it: its class is no magnet class, or it is a
    corrector and the setpoint steers no plane.
    """
    named = ((records.record("channel", address) or {}).get("on") or {}).get("device")
    start = f"group role {role} of model {model} names {address}"
    remedy = f"take its device out of the group {role} names"
    if role == "bpm":
        stated = (records.record("device", str(named)) or {}).get("class")
        return _stop(
            records,
            model,
            f"{start} on device {named}, whose class ({stated or 'none stated'}) "
            f"is no {_BPM_CLASS}",
            f"state the class of {named}, or {remedy}",
        )
    entry = wiring(records, model).get(address) or {}
    owner = None if named is None else str(named)
    supplied = list(
        dict.fromkeys(device for device, _, _ in _device_slices(entry, owner) if device is not None)
    )
    if not supplied:
        return _stop(
            records,
            model,
            f"{start}, which supplies no device: its channel is on none and no slice names one",
            f"put {address} on the device it supplies or name the device in each slice, "
            f"or {remedy}",
        )
    reasons = []
    for device in supplied:
        stated = (records.record("device", device) or {}).get("class")
        if _CORRECTOR_CLASS in lineage(device):
            reasons.append(
                f"device {device}, a corrector (class {stated}) whose setpoint steers no plane"
            )
        else:
            reasons.append(
                f"device {device}, whose class ({stated or 'none stated'}) is no magnet class "
                "the view renders"
            )
    where = "on" if supplied == [owner] else "which supplies"
    return _stop(
        records,
        model,
        f"{start}{' ' if where == 'on' else ', '}{where} {'; '.join(reasons)}",
        f"state the class of {' and '.join(supplied)}, or {remedy}",
    )


def _wired_magnets(
    records: FacilityRecords,
    model: str,
    lineage: Callable[[str | None], tuple[str, ...]],
    parts: Mapping[str, str],
) -> list[_Magnet]:
    """Every magnet the model wires a strength of, along the lattice.

    One magnet per device a setpoint supplies: the device each slice names,
    else the device the setpoint's channel is on. A device of a class pyAML
    has no magnet for, such as a dipole, is none. A strength device of a
    combined-function magnet (``parts``) whose record is set from the magnet's
    supplies is a magnet too, named by its record: a sum of supplies, or the
    one supply a row of the magnet's matrix weighs, at 1.
    """
    magnets: list[_Magnet] = []
    supplies: set[str] = set()
    for summed in wired_channels(records.require("model", model).get("wiring", ())):
        device = (summed.get("on") or {}).get("device")
        if device not in parts or summed.get("engine_role") != "setpoint":
            continue
        if not summed.get("mixed"):
            channel = records.record("channel", str(summed["address"])) or {}
            if (channel.get("on") or {}).get("device") == device:
                continue
            supplies.add(str(summed["address"]))
        kind = _magnet_kind(lineage(str(device)), summed.get("plane"))
        pieces = [(e, w) for d, e, w in _device_slices(summed, str(device)) if d == device]
        if kind is not None and pieces:
            magnets.append(
                _Magnet(str(device), str(summed["id"]), kind, summed, tuple(pieces), supplied=True)
            )
    for address, raw in wiring(records, model).items():
        if raw.get("engine_role") != "setpoint" or address in supplies:
            continue
        channel = records.record("channel", address) or {}
        owner = (channel.get("on") or {}).get("device")
        held: dict[str, list[tuple[str, float]]] = {}
        for device, element, weight in _device_slices(raw, None if owner is None else str(owner)):
            if device is not None:
                held.setdefault(device, []).append((element, weight))
        entry = dict(raw)
        entry["readback"] = channel.get("pair")
        for device, pieces in held.items():
            kind = _magnet_kind(lineage(device), raw.get("plane"))
            if kind is not None:
                magnets.append(_Magnet(device, address, kind, entry, tuple(pieces)))
    order = {
        device: at for at, device in enumerate(_device_order(records, [m.device for m in magnets]))
    }
    magnets.sort(key=lambda magnet: (order[magnet.device], magnet.address))
    return magnets


def _parts(
    records: FacilityRecords,
    model: str,
    lineage: Callable[[str | None], tuple[str, ...]],
) -> dict[str, str]:
    """Each strength device of the model to the combined-function magnet it is part of.

    A device is a strength of the combined-function magnet it is ``part_of``,
    by the accepted claim.

    Raises:
        FacilityBuildError: ``view-unsupported``: the claim naming a device
            the model wires part of a combined-function magnet is contested,
            so the facility does not say which magnet the strength belongs to.
    """
    from osprey_facility.relations import ACCEPTED, CONTESTED

    wired: set[str] = set()
    for entry in wired_channels(records.require("model", model).get("wiring", ())):
        channel = records.record("channel", str(entry.get("address"))) or {}
        owner = (entry.get("on") or channel.get("on") or {}).get("device")
        wired.update(
            str(device)
            for device, _, _ in _device_slices(entry, None if owner is None else str(owner))
            if device is not None
        )
    whole: dict[str, str] = {}
    for claim in records.document.get("relations") or []:
        if not isinstance(claim, Mapping) or claim.get("type") != _PART_OF:
            continue
        part = (claim.get("subject") or {}).get("device")
        body = (claim.get("object") or {}).get("device")
        if part not in wired or body is None or _CFM_CLASS not in lineage(str(body)):
            continue
        if claim.get("standing") == CONTESTED:
            raise _stop(
                records,
                model,
                f"the claim {claim.get('id')} that device {part} is part of the "
                f"combined-function magnet {body} is contested",
                f"settle which device {part} is part of",
            )
        if claim.get("standing") == ACCEPTED:
            whole[str(part)] = str(body)
    return whole


def _bodies(magnets: Sequence[_Magnet], parts: Mapping[str, str]) -> dict[str, tuple[_Magnet, ...]]:
    """Each combined-function magnet of the view and the magnets that are its strengths."""
    bodies: dict[str, list[_Magnet]] = {}
    for magnet in magnets:
        if magnet.device in parts:
            bodies.setdefault(parts[magnet.device], []).append(magnet)
    return {body: tuple(strengths) for body, strengths in bodies.items()}


def _combined(
    body: str,
    strengths: Sequence[_Magnet],
    models: Mapping[tuple[str, str], Mapping[str, Any] | None],
    names: ViewNames,
    deck: _Deck,
    records: FacilityRecords,
) -> tuple[dict[str, Any] | None, str | None]:
    """A combined-function magnet's ``cfm_magnet`` section, or why the view writes none.

    pyAML's combined-function magnet is one lattice element, found by the
    magnet's name. The model of it that keeps one channel per strength is the
    identity: each channel holds the integrated strength itself. A magnet
    that is not all of that keeps its strengths as magnets of their own, which
    drive the same element. The model of a magnet whose strengths are set from
    shared supplies is the matrix one (:func:`_supplied_model`); such a
    strength has no channel, so a magnet pyAML cannot hold that way is left
    out.

    Returns:
        ``(section, None)``, or ``(None, reason)``.
    """
    from pyaml_cs_osprey.names import pyaml_name

    name = pyaml_name(body)
    brho = deck.energy_ev / _SPEED_OF_LIGHT
    elements = {element for magnet in strengths for element, _ in magnet.pieces}
    kinds = [magnet.kind for magnet in strengths]
    held = [models.get(magnet.key) for magnet in strengths]
    if any(
        model is None and not magnet.supplied for magnet, model in zip(strengths, held, strict=True)
    ):
        return None, "a strength pyAML has no magnet model for"
    if len(elements) != 1 or any(len(magnet.pieces) != 1 for magnet in strengths):
        return None, "strengths on several lattice elements"
    if elements != {name}:
        return None, f"its lattice element named {next(iter(elements))}, not {name}"
    if len(set(kinds)) != len(kinds):
        return None, "two strengths of one kind"
    if any(magnet.supplied for magnet in strengths):
        ordered = sorted(strengths, key=lambda magnet: list(MULTIPOLES).index(magnet.kind))
        supplied, reason = _supplied_model(ordered, deck, records)
        if supplied is None:
            return None, reason
        return {
            "type": CFM_TYPE,
            "name": name,
            "mapping": [
                [MULTIPOLES[magnet.kind], names.magnet_name(*magnet.key)] for magnet in ordered
            ],
            "model": supplied,
        }, None
    for model in held:
        assert model is not None
        factor = model.get("calibration_factor")
        if (
            "curve" in model
            or "calibration_offset" in model
            or factor is None
            or not math.isclose(float(factor), brho, rel_tol=1e-9)
        ):
            return None, "a strength channel that does not hold the strength itself"
    listed = sorted(
        zip(strengths, held, strict=True), key=lambda pair: list(MULTIPOLES).index(pair[0].kind)
    )
    section = {
        "type": CFM_TYPE,
        "name": name,
        "mapping": [
            [MULTIPOLES[magnet.kind], names.magnet_name(*magnet.key)] for magnet, _ in listed
        ],
        "model": {
            "type": IDENTITY_CFM_MODEL_TYPE,
            "multipoles": [MULTIPOLES[magnet.kind] for magnet, _ in listed],
            "units": [
                str(magnet.entry.get("unit") or STRENGTH_UNITS[magnet.kind]) for magnet, _ in listed
            ],
            "physics": [str(model["powerconverter"]) for _, model in listed if model is not None],
        },
    }
    return section, None


def _fed_twice(bodies: Mapping[str, Sequence[_Magnet]]) -> dict[str, str]:
    """Each magnet set from a supply another magnet is set from too, with that reason.

    pyAML writes every supply of a magnet when it sets one of its strengths,
    at the split of that magnet's strengths alone, so a supply two magnets
    share has no value both agree on. Such magnets are left out of the view.
    """
    feeds: dict[str, list[str]] = {}
    for body, strengths in bodies.items():
        addresses = {
            str(entry["address"])
            for magnet in strengths
            if magnet.supplied
            for entry in magnet.entry.get("inputs") or []
        }
        for address in sorted(addresses):
            feeds.setdefault(address, []).append(body)
    reasons: dict[str, str] = {}
    for address, fed in sorted(feeds.items()):
        for body in fed:
            others = [other for other in fed if other != body]
            if others:
                reasons.setdefault(
                    body, f"the supply {address}, which {' and '.join(others)} is set from too"
                )
    return reasons


def _supplied_model(
    strengths: Sequence[_Magnet], deck: _Deck, records: FacilityRecords
) -> tuple[dict[str, Any] | None, str | None]:
    """The ``linear_cfm_model`` of strengths set from shared supplies, or why there is none.

    pyAML's pseudo current of a strength is its row of the matrix times the
    supply currents, and the strength its curve of that. So the matrix holds
    each record's input weights, one column per supply in the order the
    records first name them, and each curve the record's table as
    ``(sum, value * scale * brho)`` rows, ``scale`` the element's length for a
    multipole of a thick element and 1 otherwise, extended one knot span past
    each end and past the sum its supplies reach inside their limits bands, so
    pyAML converts every sum the supplies can hold as the simulator does,
    never clamped at the table's end.
    """
    from osprey_connectors.simulation.engines import Table, curve_from_record
    from osprey_facility.validate import limit_records

    limits = limit_records(records.document)

    if not all(magnet.supplied for magnet in strengths):
        return None, "strengths with a setpoint of their own beside strengths set from supplies"
    supplies: dict[str, None] = {}
    for magnet in strengths:
        for entry in magnet.entry.get("inputs") or []:
            if isinstance(entry.get("weight"), str):
                return None, "an input weighted by a channel"
            supplies.setdefault(str(entry["address"]), None)
    brho = deck.energy_ev / _SPEED_OF_LIGHT
    rows: list[list[float]] = []
    curves: list[dict[str, Any]] = []
    for magnet in strengths:
        weights = {str(e["address"]): float(e.get("weight", 1.0)) for e in magnet.entry["inputs"]}
        rows.append([weights.get(address, 0.0) for address in supplies])
        curve = curve_from_record((magnet.entry.get("calibration") or {}).get("curve"))
        knots = (
            _table_knots(curve, _sum_band(weights, limits)) if isinstance(curve, Table) else None
        )
        if knots is None:
            return None, "a strength whose curve is no strictly monotone table"
        ((element, weight),) = magnet.pieces
        length = deck.lengths.get(element, 0.0)
        scale = weight * (1.0 if magnet.steers or not length else length)
        curves.append(
            {"type": INLINE_CURVE_TYPE, "mat": [[x, value * scale * brho] for x, value in knots]}
        )
    references = []
    units = []
    for address in supplies:
        channel = records.record("channel", address) or {}
        references.append(_reference(address, None, readback=channel.get("pair")))
        units.append(str(channel.get("unit") or ""))
    if not all(_is_referable({"powerconverter": reference}) for reference in references):
        return None, "a supply whose address pyAML's reference cannot carry"
    return {
        "type": LINEAR_CFM_MODEL_TYPE,
        "multipoles": [MULTIPOLES[magnet.kind] for magnet in strengths],
        "units": [STRENGTH_UNITS[magnet.kind] for magnet in strengths],
        "hardware_units": units,
        "curves": curves,
        "matrix": {"type": INLINE_MATRIX_TYPE, "mat": rows},
        "powerconverters": references,
    }, None


def _sum_band(
    weights: Mapping[str, float], limits: Mapping[str, Mapping[str, Any]]
) -> dict[str, float]:
    """The band a weighted sum of supplies reaches while each stays inside its limits band.

    A side is absent where a supply that reaches towards it states no bound there.
    """
    ends: dict[str, float | None] = {"min_value": 0.0, "max_value": 0.0}
    for address, weight in weights.items():
        if weight == 0.0:
            continue
        limit = limits.get(address) or {}
        reach = {"min_value": "min_value", "max_value": "max_value"}
        if weight < 0.0:
            reach = {"min_value": "max_value", "max_value": "min_value"}
        for side, key in reach.items():
            bound = _bound(limit, key, math.nan)
            held = ends[side]
            ends[side] = None if held is None or math.isnan(bound) else held + weight * bound
    return {side: value for side, value in ends.items() if value is not None}


def _wired_bpms(
    records: FacilityRecords, model: str, lineage: Callable[[str | None], tuple[str, ...]]
) -> list[_Bpm]:
    """Every BPM device the model wires a position monitor of, along the lattice."""
    bpms: dict[str, dict[str, Any]] = {}
    for address, entry in sorted(wiring(records, model).items()):
        if entry.get("engine_role") != "monitor" or entry.get("plane") not in ("x", "y"):
            continue
        owner = (records.record("channel", address) or {}).get("on") or {}
        device = owner.get("device")
        pieces = _slice_elements(entry)
        if device is None or not pieces or _BPM_CLASS not in lineage(str(device)):
            continue
        held = bpms.setdefault(str(device), {"element": pieces[0][0], "planes": {}})
        held["planes"].setdefault(str(entry["plane"]), address)
    return [
        _Bpm(device, str(bpms[device]["element"]), dict(bpms[device]["planes"]))
        for device in _device_order(records, bpms)
    ]


def _elements(records: FacilityRecords, model: str) -> _Elements:
    """The magnets, BPMs and arrays of one model's view.

    Raises:
        FacilityBuildError: ``view-unsupported``: one device has several
            strength setpoints that are not one per corrector plane, or a group
            role names a device the view has no element for.
    """
    lineage = _lineages(records)
    parts = _parts(records, model, lineage)
    magnets = _wired_magnets(records, model, lineage, parts)
    bpms = _wired_bpms(records, model, lineage)
    strengths: dict[str, list[_Magnet]] = {}
    for magnet in magnets:
        strengths.setdefault(magnet.device, []).append(magnet)
    for device, held in strengths.items():
        kinds = sorted(magnet.kind for magnet in held)
        if len(held) > 1 and kinds != sorted(_STEERING.values()):
            setpoints = ", ".join(magnet.address for magnet in held)
            raise _stop(
                records,
                model,
                f"device {device} has {len(held)} strength setpoints in model {model} "
                f"({setpoints}) that are not one per corrector plane, and a pyAML magnet is "
                "named after its device",
                f"put each strength of {device} on a device of its own",
            )
    by_address: dict[str, list[_Magnet]] = {}
    for magnet in magnets:
        by_address.setdefault(magnet.address, []).append(magnet)
    along = {magnet.key: at for at, magnet in enumerate(magnets)}
    by_bpm = {bpm.device: bpm for bpm in bpms}
    readbacks = {address: bpm.device for bpm in bpms for address in bpm.planes.values()}

    roles: dict[str, tuple[Any, ...]] = {}
    for role, addresses in measurement_groups(records, model).items():
        if role not in GROUP_ROLES:
            continue
        members: dict[Any, None] = {}
        for address in addresses:
            if role == "bpm":
                found: list[Any] = [readbacks[address]] if address in readbacks else []
                owner = (records.record("channel", address) or {}).get("on") or {}
                if not found and owner.get("device") in by_bpm:
                    found = [owner["device"]]
            else:
                found = [magnet.key for magnet in by_address.get(address, ())]
            if not found:
                raise _no_element(records, model, role, address, lineage)
            members.update(dict.fromkeys(found))
        # A setpoint several devices share brings each of them in, wherever it stands.
        roles[role] = tuple(members if role == "bpm" else sorted(members, key=along.__getitem__))

    by_device: dict[str, list[_Magnet]] = {}
    for magnet in magnets:
        by_device.setdefault(magnet.device, []).append(magnet)
    # A strength set from supplies has no address a role could name: it is in
    # the role of each group its device is a member of, in its own plane.
    groups_named = (records.require("model", model).get("measurement") or {}).get("groups") or {}
    for role in roles:
        if role == "bpm":
            continue
        plane = ROLE_PLANES.get(role)
        supplied = [
            magnet.key
            for group_id in group_families(groups_named.get(role))
            for device in (records.record("group", group_id) or {}).get("members") or []
            for magnet in by_device.get(str(device), ())
            if magnet.supplied and (plane is None or magnet.entry.get("plane") == plane)
        ]
        if supplied:
            members = dict.fromkeys([*roles[role], *supplied])
            roles[role] = tuple(sorted(members, key=along.__getitem__))
    groups: dict[str, tuple[Any, ...]] = {}
    for group in records.of_kind("group"):
        members = {}
        for device in _device_order(records, group.get("members") or []):
            if device in by_bpm:
                members.setdefault(device, None)
            own = by_device.get(device)
            if own is None:
                own = [
                    magnet
                    for address in sorted({str(c["id"]) for c in records.channels_on(device)})
                    for magnet in by_address.get(address, ())
                ]
            members.update(dict.fromkeys(magnet.key for magnet in own))
        if members:
            groups[str(group["id"])] = tuple(members)
    bodies = _bodies(magnets, parts)
    return _Elements(tuple(magnets), tuple(bpms), roles, groups, bodies)


def check_view_elements(inputs: ViewInputs) -> None:
    """Stop when the view cannot name the elements of a model it is written for.

    Called before a render writes anything, so a stop leaves no file behind.

    Args:
        inputs: The render's view inputs.

    Raises:
        FacilityBuildError: ``view-unsupported``: one device has several
            strength setpoints that are not one per corrector plane, a group
            role names a device the view has no element for, or two devices or
            arrays would share a pyAML name.
    """
    written, _ = measured_models(inputs)
    for model in written:
        try:
            view_names(inputs.records, model)
        except ValueError as failure:
            raise _stop(
                inputs.records,
                model,
                f"the pyAML view of model {model} cannot be named: {failure}",
                "rename one of the two, or take one out of the model",
            ) from failure


def _unit(records: FacilityRecords, address: str) -> str | None:
    """The unit the channel at ``address`` states, if any."""
    unit = (records.record("channel", address) or {}).get("unit")
    return str(unit) if unit else None


@dataclass(frozen=True)
class _Optics:
    """The design optics a periodic model's view reads."""

    alphac: float | None
    harmonic_number: int | None
    beta: Any
    dispersion: Any
    positions: Mapping[str, int]


def _design_optics(deck: _Deck) -> _Optics | None:
    """The 4D design optics of the deck, computed on a copy; ``None`` when it has none.

    A deck with no stable closed solution has no optics. A deck that bends
    nothing has no momentum compaction, and its ``alphac`` is ``None``.
    ``alphac`` is kept to 12 significant digits: the last digits of the pyAT
    result differ between CPU architectures, and a deployment builds to the
    same bytes on every host.
    """
    import at
    import numpy as np

    lattice = deck.lattice.disable_6d(copy=True)
    try:
        _, beta, _, dispersion, _, _, _ = at.avlinopt(lattice, refpts=np.arange(len(lattice)))
    except at.AtError:
        return None
    try:
        alphac: float | None = float(f"{float(at.get_mcf(lattice)):.12g}")
    except (at.AtError, IndexError):
        alphac = None
    try:
        harmonic: int | None = int(lattice.harmonic_number)
    except (AttributeError, ValueError):
        harmonic = None
    positions: dict[str, int] = {}
    repeated: set[str] = set()
    for position, element in enumerate(lattice):
        name = str(element.FamName)
        if name in positions:
            repeated.add(name)
        positions[name] = position
    return _Optics(
        alphac=alphac,
        harmonic_number=harmonic,
        beta=np.asarray(beta, dtype=float),
        dispersion=np.asarray(dispersion, dtype=float),
        positions={name: index for name, index in positions.items() if name not in repeated},
    )


def _slice_average(magnet: _Magnet, deck: _Deck, optics: _Optics, quantity: Any) -> float | None:
    """``sum(q_i * w_i * L_i) / sum(w_i * L_i)`` over the magnet's slices.

    A magnet whose every slice is zero-length weighs each slice at unit length,
    as its pyAML magnet model scales it.
    """
    pieces = magnet.pieces
    lengths = [deck.lengths.get(element, 0.0) for element, _ in pieces]
    unit = not any(lengths)
    weighted = total = 0.0
    for (element, weight), length in zip(pieces, lengths, strict=True):
        position = optics.positions.get(element)
        if position is None:
            return None
        share = weight * (1.0 if unit else length)
        weighted += float(quantity(position)) * share
        total += share
    return None if total == 0.0 else weighted / total


def _response_matrix(
    columns: Sequence[tuple[str, float, float]], monitor: str
) -> dict[str, Any] | None:
    """A two-row response matrix, or ``None`` when a column is missing or not finite."""
    import numpy as np

    if not columns:
        return None
    rows = [
        [float(f"{x:.9g}") for _, x, _ in columns],
        [float(f"{y:.9g}") for _, _, y in columns],
    ]
    if not np.all(np.isfinite(np.asarray(rows, dtype=float))):
        return None
    return {
        "type": RESPONSE_MATRIX_DATA_TYPE,
        "matrix": rows,
        "observable_names": [f"{monitor}.x", f"{monitor}.y"],
        "variable_names": [name for name, _, _ in columns],
    }


def _matrix_rank(matrix: Mapping[str, Any]) -> int:
    """The rank of a response matrix; a two-plane correction needs rank two."""
    import numpy as np

    return int(np.linalg.matrix_rank(np.asarray(matrix["matrix"], dtype=float)))


def _tuning_matrix(
    role: str,
    magnets: Sequence[_Magnet],
    names: ViewNames,
    deck: _Deck,
    optics: _Optics,
    monitor: str,
) -> dict[str, Any] | None:
    """The tune (``quad``) or chromaticity (``sext``) response of the design optics.

    A tune column is ``(+beta_x, -beta_y) / 4pi``, a chromaticity column
    ``(+beta_x * eta_x, -beta_y * eta_x) / 2pi``, each averaged over the
    magnet's slices by weight times length (unit length when every slice is
    zero-length): the response per unit of the integrated strength pyAML steps.
    """
    beta = optics.beta
    eta = optics.dispersion[:, 0]
    columns: list[tuple[str, float, float]] = []
    for magnet in magnets:
        if role == "quad":
            scale = 1.0 / (4.0 * math.pi)
            x = _slice_average(magnet, deck, optics, lambda p: beta[p, 0])
            y = _slice_average(magnet, deck, optics, lambda p: beta[p, 1])
        else:
            scale = 1.0 / (2.0 * math.pi)
            x = _slice_average(magnet, deck, optics, lambda p: beta[p, 0] * eta[p])
            y = _slice_average(magnet, deck, optics, lambda p: beta[p, 1] * eta[p])
        if x is None or y is None:
            return None
        columns.append((names.magnet_name(*magnet.key), scale * x, -scale * y))
    return _response_matrix(columns, monitor)


def _on_own_axes(elements: _Elements, record: Mapping[str, Any]) -> _Elements:
    """``elements`` with each corrector of the class of its element's own axis.

    The view's lattice keeps the deck's rolls, so a corrector on a rolled
    element steps the dipole term of the element's own axis whatever plane that
    steers. The engine's ``describe`` states that axis: it reads no deck.
    """
    from osprey_connectors.simulation.engine_runtime import lookup_engine

    engine = lookup_engine(str(record["engine"]))
    if engine is None:
        return elements
    wired = {str(stated["id"]): stated for stated in record.get("wiring", ())}

    def own(magnet: _Magnet) -> _Magnet:
        if not magnet.steers:
            return magnet
        axis = engine.describe(wired[str(magnet.entry["id"])])["plane"]
        return replace(magnet, kind=_STEERING.get(str(axis), magnet.kind))

    return replace(
        elements,
        magnets=tuple(own(magnet) for magnet in elements.magnets),
        bodies={body: tuple(map(own, held)) for body, held in elements.bodies.items()},
    )


def _names(elements: _Elements, groups_named: Mapping[str, Any], rf: Any) -> ViewNames:
    from pyaml_cs_osprey.names import ViewNames

    return ViewNames.build(
        magnets=[
            (magnet.device, magnet.address, _PLANES.get(magnet.kind)) for magnet in elements.magnets
        ],
        bpms=[bpm.device for bpm in elements.bpms],
        groups={
            role: group_families(groups_named[role]) for role in GROUP_ROLES if role in groups_named
        },
        arrays=list(elements.groups),
        rf=str(rf) if rf is not None else None,
    )


def view_names(records: FacilityRecords, model: str) -> ViewNames:
    """The names a model's pyAML view gives its magnets, BPMs, arrays and RF plant.

    Args:
        records: The facility file's records.
        model: A model with a measurement file.

    Returns:
        The view's names, built from the facility file as the view writer
        builds them.

    Raises:
        KeyError: The facility file has no model ``model``.
        ValueError: Two devices or arrays of the view would share a name.
        FacilityBuildError: ``view-unsupported``, as :func:`check_view_elements`
            raises it.
    """
    record = records.require("model", model)
    measurement = record.get("measurement") or {}
    return _names(
        _elements(records, model),
        measurement.get("groups") or {},
        (measurement.get("instruments") or {}).get("rf"),
    )


def _measurement_value(measurement: Mapping[str, Any], key: str) -> float | int:
    value = measurement[key]
    return int(value) if key in ("n_step", "n_avg_meas", "fit_order") else float(value)


def _configuration(
    inputs: ViewInputs, model: str
) -> tuple[dict[str, Any], dict[str, str], list[str], list[str], list[str]]:
    """One model's pyAML configuration, the extra files it references and what it leaves out.

    A setpoint whose calibration pyAML cannot represent has no magnet and is in
    no array.

    Returns:
        ``(configuration, files, unmodelled, mixed, notes)``: the configuration
        as a mapping, each file beside it by name with its text, the setpoints
        left out for want of a pyAML magnet model and those left out because
        their slices mix zero-length and thick elements, each along the
        lattice, and why a device was left out: a kind's writer's notes, and
        the magnet devices pyAML has no magnet for.
    """
    from osprey_facility.validate import limit_records
    from pyaml_cs_osprey.names import (
        RF_PLANT_NAME,
        TUNE_MONITOR_NAME,
    )

    records = inputs.records
    record = records.require("model", model)
    measurement = record.get("measurement") or {}
    periodic = bool(record["periodic"])
    deck = _load_deck(inputs.facility_dir / str(record["deck"]))
    groups_named = measurement.get("groups") or {}
    instruments = measurement.get("instruments") or {}
    kinds = list(measurement.get("kinds") or [])
    limits = limit_records(records.document)

    elements = _elements(records, model)
    bpms = elements.bpms
    rf = instruments.get("rf")
    names = _names(elements, groups_named, rf)
    # Named and grouped by the plane each steers, rendered by the axis each kicks along.
    elements = _on_own_axes(elements, record)
    models = {magnet.key: _magnet_model(magnet, deck, limits) for magnet in elements.magnets}
    mixed = list(
        dict.fromkeys(
            magnet.address
            for magnet in elements.magnets
            if models[magnet.key] is None and _mixes_thin_and_thick(magnet, deck)
        )
    )
    unmodelled = list(
        dict.fromkeys(
            magnet.address
            for magnet in elements.magnets
            if models[magnet.key] is None and magnet.address not in mixed
        )
    )
    unheld: list[str] = []
    for magnet in elements.magnets:
        if models[magnet.key] is not None and not _is_referable(models[magnet.key]):
            models[magnet.key] = None
            unheld.append(magnet.address)
    files: dict[str, str] = {}
    if periodic:
        files[LATTICE_FILE] = _design_lattice(inputs, record, elements.magnets)
    whole: dict[tuple[str, str], dict[str, Any]] = {}
    split: list[str] = []
    left: list[str] = []
    fed = _fed_twice(elements.bodies)
    for body, strengths in elements.bodies.items():
        combined: dict[str, Any] | None
        reason: str | None
        if body in fed:
            combined, reason = None, fed[body]
        else:
            combined, reason = _combined(body, strengths, models, names, deck, records)
        if combined is not None:
            whole.update(dict.fromkeys((magnet.key for magnet in strengths), combined))
        elif any(magnet.supplied for magnet in strengths):
            left.append(f"{body} ({reason})")
        else:
            split.append(f"{body} ({reason})")
    # A strength set from supplies is no setpoint: its magnet is written whole or named above.
    supplied = {magnet.address for magnet in elements.magnets if magnet.supplied}
    unmodelled = [address for address in unmodelled if address not in supplied]
    magnets = [
        magnet
        for magnet in elements.magnets
        if magnet.key in whole or (models[magnet.key] is not None and not magnet.supplied)
    ]
    kept = {magnet.key: magnet for magnet in magnets}

    configuration: dict[str, Any] = {
        "type": ACCELERATOR_TYPE,
        "facility": str(records.document["identity"]["code"]),
        "machine": model,
        "energy": deck.energy_ev,
    }
    optics = _design_optics(deck) if periodic else None
    if optics is not None:
        if optics.alphac is not None:
            configuration["alphac"] = optics.alphac
        if optics.harmonic_number is not None:
            configuration["harmonic_number"] = optics.harmonic_number
    configuration["simulators"] = (
        [
            {
                "type": SIMULATOR_TYPE,
                "name": SIMULATOR_NAME,
                "lattice": _path_reference(LATTICE_FILE),
            }
        ]
        if periodic
        else []
    )
    configuration["controls"] = [{"type": CONTROL_SYSTEM_TYPE, "name": CONTROL_SYSTEM_NAME}]

    def member_names(members: Sequence[Any]) -> tuple[list[str], str]:
        """The names of an array's members the view keeps, and the array's type."""
        found: list[str] = []
        sorts: set[str] = set()
        for member in members:
            if isinstance(member, tuple):
                if member in kept:
                    found.append(names.magnet_name(*member))
                    sorts.add(MAGNET_ARRAY_TYPE)
            else:
                found.append(names.bpm_name(member))
                sorts.add(BPM_ARRAY_TYPE)
        return found, sorts.pop() if len(sorts) == 1 else ELEMENT_ARRAY_TYPE

    arrays: list[dict[str, Any]] = []
    for role in GROUP_ROLES:
        if role not in groups_named:
            continue
        members, _ = member_names(elements.roles.get(role, ()))
        arrays.append(
            {
                "type": BPM_ARRAY_TYPE if role == "bpm" else MAGNET_ARRAY_TYPE,
                "name": names.array_name(role),
                "elements": members,
            }
        )
    for group, array in names.group_arrays.items():
        members, array_type = member_names(elements.groups[group])
        if members:
            arrays.append({"type": array_type, "name": array, "elements": members})
    configuration["arrays"] = arrays

    devices: list[dict[str, Any]] = []
    taken = {names.magnet_name(*magnet.key) for magnet in magnets}
    taken |= {names.bpm_name(bpm.device) for bpm in bpms}
    for body, strengths in elements.bodies.items():
        combined = whole.get(strengths[0].key)
        if combined is None:
            continue
        if combined["name"] in taken:
            raise _stop(
                records,
                model,
                f"the combined-function magnet {body} and another element of the view "
                f"would both be named {combined['name']} in pyAML",
                "rename one of the two",
            )
        taken.add(combined["name"])
    written: set[str] = set()
    for magnet in magnets:
        if magnet.key in whole:
            if whole[magnet.key]["name"] not in written:
                written.add(whole[magnet.key]["name"])
                devices.append(whole[magnet.key])
            continue
        section: dict[str, Any] = {
            "type": MAGNET_TYPES[magnet.kind],
            "name": names.magnet_name(*magnet.key),
            "lattice_names": _lattice_names([element for element, _ in magnet.pieces]),
        }
        section["model"] = models[magnet.key]
        devices.append(section)
    for bpm in bpms:
        section = {
            "type": BPM_TYPE,
            "name": names.bpm_name(bpm.device),
            "lattice_names": _lattice_names([bpm.element]),
        }
        for plane in ("x", "y"):
            if plane in bpm.planes:
                address = bpm.planes[plane]
                section[f"{plane}_pos"] = _reference(address, _unit(records, address))
        devices.append(section)
    if rf is not None:
        devices.append(
            {
                "type": RF_PLANT_TYPE,
                "name": names.rf_plant_name(str(rf)),
                "masterclock": _reference(str(rf), _unit(records, str(rf))),
            }
        )
    tune = instruments.get("tune")
    tunes = tune_references(records, model, str(tune)) if tune is not None else None
    if tunes is not None:
        monitor: dict[str, Any] = {
            "type": TUNE_MONITOR_TYPE,
            "name": TUNE_MONITOR_NAME,
            "tune_h": tunes[0],
            "tune_v": tunes[1],
        }
        if rf is not None:
            monitor["rf_plant_name"] = RF_PLANT_NAME
        devices.append(monitor)

    present = {"tune_monitor"} if tunes is not None else set()
    if rf is not None:
        present.add("rf_plant")
    context = _view_context(
        model,
        kinds,
        names,
        groups_named,
        measurement,
        frozenset(present),
        optics,
        lambda role, monitor: (
            _tuning_matrix(
                role,
                [kept[key] for key in elements.roles.get(role, ()) if key in kept],
                names,
                deck,
                optics,
                monitor,
            )
            if optics is not None
            else None
        ),
    )
    tools, extras, kind_files, notes = _kind_sections(kinds, context, measurement)
    if left:
        notes.append(
            f"{len(left)} combined-function magnet{'' if len(left) == 1 else 's'} pyAML "
            f"cannot hold as one and left out, a strength set from supplies being no magnet "
            f"of its own: {_shown(left)}"
        )
    if split:
        notes.append(
            f"{len(split)} combined-function magnet{'' if len(split) == 1 else 's'} pyAML "
            f"cannot hold as one, each strength written as a magnet of its own: {_shown(split)}"
        )
    if unheld:
        unheld = list(dict.fromkeys(unheld))
        notes.append(
            f"{len(unheld)} setpoint{'' if len(unheld) == 1 else 's'} whose address a pyAML "
            f"channel reference cannot hold, left out: {_shown(unheld)}"
        )
    devices.extend(tools)
    devices.extend(extras)
    files.update(kind_files)
    configuration["devices"] = devices
    return configuration, files, unmodelled, mixed, notes


def _view_context(
    model: str,
    kinds: Sequence[str],
    names: ViewNames,
    groups_named: Mapping[str, Any],
    measurement: Mapping[str, Any],
    present: frozenset[str],
    optics: _Optics | None,
    tuning: Callable[[str, str], dict[str, Any] | None],
) -> ViewContext:
    """What the model's kinds' view writers are handed; each matrix is computed once."""
    from osprey_facility.kinds import ViewContext
    from pyaml_cs_osprey.names import (
        CHROMATICITY_MONITOR_NAME,
        RF_PLANT_NAME,
        TUNE_MONITOR_NAME,
    )

    computed: dict[tuple[str, str], dict[str, Any] | None] = {}

    def tuning_matrix(role: str, monitor: str) -> dict[str, Any] | None:
        if (role, monitor) not in computed:
            computed[role, monitor] = tuning(role, monitor)
        return computed[role, monitor]

    return ViewContext(
        model=model,
        kinds=tuple(kinds),
        arrays={
            str(role): names.array_name(str(role)) for role in groups_named if role in GROUP_ROLES
        },
        measurement=measurement,
        devices={
            "rf_plant": RF_PLANT_NAME,
            "tune_monitor": TUNE_MONITOR_NAME,
            "chromaticity_monitor": CHROMATICITY_MONITOR_NAME,
        },
        present=present,
        alphac=optics.alphac if optics is not None else None,
        tuning_matrix=tuning_matrix,
        matrix_rank=_matrix_rank,
    )


def _kind_sections(
    kinds: Sequence[str], context: ViewContext, measurement: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str], list[str]]:
    """Each listed kind's tool section, the devices its writer adds after every tool, its files.

    The fourth item is every note a writer left on a device it left out.

    A kind with no tool writes no tool section. Each tool section is ``type``
    and ``name``, the writer's keys, then the kind's ``tool_keys`` the
    measurement file states. A kind the measurement stage deferred, registered
    by no installed package, writes nothing.
    """
    from osprey_facility.kinds import registered

    declared = registered()
    tools: list[dict[str, Any]] = []
    extras: list[dict[str, Any]] = []
    files: dict[str, str] = {}
    notes: list[str] = []
    for kind in kinds:
        if kind not in declared:
            continue
        declaration = declared[kind]
        if declaration.tool is not None and declaration.view_section is not None:
            written = declaration.view_section(context)
            section: dict[str, Any] = {
                "type": declaration.tool.type,
                "name": declaration.tool.name,
                **written.fields,
            }
            for key in declaration.tool_keys:
                if key in measurement:
                    section[key] = _measurement_value(measurement, key)
            tools.append(section)
            extras.extend(dict(device) for device in written.devices)
            notes.extend(str(note) for note in written.notes)
        for name, writer in declaration.view_files.items():
            text = writer(context)
            if text is not None:
                files[name] = text
    return tools, extras, files, notes


def kind_records(
    records: FacilityRecords, model: str, configuration: Mapping[str, Any], files: Sequence[str]
) -> dict[str, Any]:
    """A model's kind block, as the facts document records it beside its pyAML view.

    Read from the view's configuration as written and the model's measurement
    file: ``kinds`` holds each kind the file allows, ``names`` the view's name
    for each role that has one (a group role's array, the RF plant, the tune
    monitor), ``instruments`` each instrument's address and ``rf`` the setpoint
    each of the view's RF plants steps.

    Args:
        records: The facility file's records.
        model: A model with a pyAML view.
        configuration: The view's configuration, parsed.
        files: The names of the view's other files.

    Returns:
        ``{kinds, names, instruments, rf}``. Each kind is ``{members: {role:
        {requirement, addresses, devices}}, stepped_roles, tool_keys, tool, single_pass,
        matrix, takes_by, corrector_roles, view_files, measure_plan,
        description}``, with ``block``, the sub-block as the file states it
        (absent: empty), for a kind that declares a measurement schema. A group
        role's addresses are those its array's members stand for, a magnet's
        setpoint and both planes of a BPM, or, for a role
        the view writes no array for, those :func:`measurement_groups` resolves;
        an instrument's its one channel. A group role with an array has
        ``devices`` too, the device each member of the array is, in the
        array's order, with the addresses a step of that member writes: a
        strength of a combined-function magnet stands for every channel of
        the magnet's model, which pyAML writes whole on each set.
    """
    from osprey_facility.kinds import member_sorts, registered

    arrays = {str(a["name"]): list(a["elements"]) for a in configuration.get("arrays") or []}
    devices = {str(d["name"]): d for d in configuration.get("devices") or []}
    measurement = records.require("model", model).get("measurement") or {}
    instruments = {
        str(role): str(address)
        for role, address in sorted((measurement.get("instruments") or {}).items())
        if address is not None
    }
    names = view_names(records, model)
    array_of = {
        str(role): names.array_name(str(role))
        for role in measurement.get("groups") or {}
        if role in GROUP_ROLES and names.array_name(str(role)) in arrays
    }
    stood_for = _member_addresses(configuration.get("devices") or [])
    group_addresses = {
        role: list(
            dict.fromkeys(address for member in arrays[array] for address in stood_for[member])
        )
        for role, array in array_of.items()
    }
    owners = {
        **{name: device for (device, _), name in names.magnets.items()},
        **{name: device for device, name in names.bpms.items()},
    }
    group_devices: dict[str, dict[str, list[str]]] = {}
    for role, array in array_of.items():
        held: dict[str, list[str]] = {}
        for member in arrays[array]:
            if member in owners:
                written = held.setdefault(owners[member], [])
                written.extend(a for a in stood_for[member] if a not in written)
        group_devices[role] = held
    declared = registered()
    # A deferred kind, registered by no installed package, has no record here.
    names_listed = [str(kind) for kind in measurement.get("kinds") or [] if str(kind) in declared]
    listed = [declared[kind] for kind in names_listed]
    group_addresses |= {
        role: addresses
        for role, addresses in measurement_groups(records, model, member_sorts(listed)).items()
        if role not in GROUP_ROLES
    }
    plants = [device for device in devices.values() if device.get("type") == RF_PLANT_TYPE]
    rf = sorted(_parse_reference(d["masterclock"]) for d in plants if "masterclock" in d)
    role_names = dict(array_of)
    if plants and "rf" in instruments:
        role_names["rf"] = str(plants[-1]["name"])
    monitors = [d for d in devices.values() if d.get("type") == TUNE_MONITOR_TYPE]
    if monitors and "tune" in instruments:
        role_names["tune"] = str(monitors[-1]["name"])
    blocks = measurement.get("kind_blocks") or {}
    kinds: dict[str, Any] = {}
    for kind in names_listed:
        declaration = declared[kind]
        members = {
            role: {
                "requirement": requirement,
                "addresses": list(group_addresses[role])
                if role in group_addresses
                else ([instruments[role]] if role in instruments else []),
                **({"devices": group_devices[role]} if role in group_devices else {}),
            }
            for role, requirement in declaration.members.items()
        }
        kinds[str(kind)] = {
            "members": members,
            "stepped_roles": list(declaration.stepped_roles),
            "tool_keys": list(declaration.tool_keys),
            "tool": (
                {"type": declaration.tool.type, "name": declaration.tool.name}
                if declaration.tool is not None
                else None
            ),
            "single_pass": declaration.single_pass,
            "matrix": declaration.matrix,
            "takes_by": declaration.takes_by,
            "corrector_roles": list(declaration.corrector_roles),
            "view_files": [name for name in declaration.view_files if name in files],
            "measure_plan": dict(declaration.measure_plan),
            "description": declaration.description,
        }
        if declaration.measurement_schema is not None:
            kinds[str(kind)]["block"] = copy.deepcopy(blocks.get(str(kind)) or {})
    record = {"kinds": kinds, "names": role_names, "instruments": instruments, "rf": rf}
    shared = _shared_supplies(configuration.get("devices") or [])
    if shared:
        # Stated only by a view that holds a matrix magnet.
        record["shared_supplies"] = shared
    return record


def _shared_supplies(devices: Iterable[Mapping[str, Any]]) -> list[str]:
    """The supplies of the view's matrix magnets, sorted.

    pyAML sets one strength of such a magnet by writing every supply at the
    smallest currents that give the magnet's strengths, whatever split of
    them the supplies held.
    """
    return sorted(
        {
            _parse_reference(reference)
            for device in devices
            if device.get("type") == CFM_TYPE and isinstance(device.get("model"), Mapping)
            for reference in device["model"].get("powerconverters") or []
        }
    )


def _parse_reference(reference: str) -> str:
    from pyaml_cs_osprey.catalog import parse_reference

    return str(parse_reference(reference).address)


def _is_referable(model: Mapping[str, Any] | None) -> bool:
    """Whether the channel reference a magnet model is driven by reads back as written."""
    from pyaml.common.exception import PyAMLException

    reference = (model or {}).get("powerconverter") or (model or {}).get("physics")
    try:
        _parse_reference(str(reference))
    except PyAMLException:
        return False
    return True


def _member_addresses(devices: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Each array member's name to the addresses it stands for.

    A magnet stands for its setpoint and a BPM for its readbacks. An element a
    combined-function magnet's ``mapping`` names stands for every channel of
    the magnet's model: pyAML sets one strength by writing them all, the
    channels of the other strengths at the values they hold, or every shared
    supply, one the strength's row weighs at zero included.
    """
    found: dict[str, list[str]] = {}
    for device in devices:
        model = device.get("model")
        if device.get("type") == CFM_TYPE and isinstance(model, Mapping):
            references = model["physics"] if "physics" in model else model["powerconverters"]
            written = [_parse_reference(reference) for reference in references]
            for _multipole, name in device["mapping"]:
                found[str(name)] = list(written)
        elif isinstance(model, Mapping):
            found[str(device["name"])] = [_parse_reference(model["powerconverter"])]
        else:
            found[str(device["name"])] = sorted(
                _parse_reference(device[key]) for key in ("x_pos", "y_pos") if key in device
            )
    return found


def _design_lattice(
    inputs: ViewInputs, record: Mapping[str, Any], magnets: Sequence[_Magnet]
) -> str:
    """The design simulator's lattice text.

    The model's engine copies the deck with the elements the view's correctors
    drive carrying their kicks as polynomials (``polynomial_kicks``). For a
    view driving no corrector, an engine without that function gives the deck
    as it is.

    Raises:
        FacilityBuildError: ``engine-invalid``: the view drives a corrector and
            the model's engine states no ``polynomial_kicks``.
    """
    from osprey_connectors.simulation.engine_runtime import lookup_engine
    from osprey_facility.errors import FacilityBuildError
    from osprey_facility.validate import stating_files

    deck = inputs.facility_dir / str(record["deck"])
    elements = sorted(
        {element for magnet in magnets if magnet.steers for element, _ in magnet.pieces}
    )
    engine = str(record["engine"])
    model = str(record["name"])
    plugin = lookup_engine(engine)
    convert = None if plugin is None else getattr(plugin, "polynomial_kicks", None)
    if convert is None and not elements:
        return deck.read_bytes().decode("utf-8")
    if convert is None:
        raise FacilityBuildError(
            "engine-invalid",
            model,
            stating_files(record, None, fallback=_MODELS_FILE),
            "add polynomial_kicks() to the engine plug-in",
            record_kind="model",
            detail=(
                f"engine {engine} states no polynomial_kicks(), so model {model}'s design "
                "correctors would carry no kick"
            ),
        )
    return str(convert(deck, elements))


def _shown(addresses: Sequence[str]) -> str:
    """The first three of ``addresses``, with an ellipsis when there are more."""
    return ", ".join(addresses[:3]) + (", …" if len(addresses) > 3 else "")


def write_pyaml_view(root: Path, inputs: ViewInputs) -> list[Path]:
    """Write every measured model's pyAML view into ``root``.

    Each simulated model without a view is named in a note on stderr, once per build.

    Args:
        root: The render's ``data/pyaml`` directory.
        inputs: The render's view inputs.

    Returns:
        The files written, in the order they were written.
    """
    written_models, omitted = measured_models(inputs)
    for model, reason in omitted.items():
        report_note(inputs, _omitted_note(model, reason))
    written: list[Path] = []
    for model in written_models:
        configuration, files, unmodelled, mixed, notes = _configuration(inputs, model)
        for note in notes:
            report_note(inputs, f"view pyaml: {model} has {note}")
        if unmodelled:
            report_note(
                inputs,
                f"view pyaml: {model} leaves out {len(unmodelled)} "
                f"setpoint{'' if len(unmodelled) == 1 else 's'} pyAML has no magnet model "
                f"for: {_shown(unmodelled)}",
            )
        if mixed:
            report_note(
                inputs,
                f"view pyaml: {model} leaves out {len(mixed)} "
                f"setpoint{'' if len(mixed) == 1 else 's'} whose slices mix zero-length and "
                f"thick elements, which pyAML drives with the wrong strength: {_shown(mixed)}",
            )
        directory = root / model
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / CONFIGURATION_FILE
        target.write_text(_yaml_text(configuration), encoding="utf-8")
        written.append(target)
        for name, text in sorted(files.items()):
            path = directory / name
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written
