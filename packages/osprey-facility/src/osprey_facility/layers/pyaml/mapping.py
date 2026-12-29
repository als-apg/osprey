"""What each part of a pyAML configuration becomes in the facility file.

:func:`map_configuration` turns what :mod:`~osprey_facility.layers.pyaml.reading`
read into the layer's records and a :class:`Report`. It imports neither pyAML
nor pyAT.

What maps, by pyAML type:

* ``hcorrector``, ``vcorrector``, ``quadrupole``, ``sextupole``,
  ``octupole``, ``skewquad``, ``skewsext``, ``skewoctu``: a device of
  the matching shared class, id the element's name; its setpoint (and its
  readback, where the reference names one) a channel on it; both wired to
  the element's lattice elements on the engine block of the magnet
  (``KickAngle`` 0 or 1, ``PolynomB`` 1, 2 or 3, ``PolynomA`` 1, 2 or 3 for
  a skew magnet). A magnet on a setpoint an
  earlier magnet of its kind is on shares that wiring record, each slice
  naming its device and carrying the ratio of the two calibrations as its
  factor. A ``linear_model`` becomes a
  linear curve, ``gain = calibration_factor / (scale * brho)`` and
  ``offset = -calibration_offset * gain``; its ``curve`` (CSV or inline, read
  by pyAML) a table of the same points over ``scale * brho``, with the table
  the other way round as its inverse. An ``identity_model``, on a power
  converter or on a strength channel, is the linear curve of gain
  ``1 / scale``. ``scale`` is
  the sum of the lattice elements' lengths, or their count for a corrector
  or a magnet of zero-length elements, as the pyAML view scales it back, and
  ``brho`` the configuration's energy over the speed of light.
* ``cfm_magnet`` with an ``identity_cfm_model`` on ``physics`` channels: a
  device of class ``CombinedFunctionMagnet``, id the magnet's name, and one
  device per pair of its ``mapping``, id the name the pair gives the
  strength, class the one of its multipole (``B0`` ``HCorrector``, ``A0``
  ``VCorrector``, ``B1`` ``Quadrupole``, ``A1`` ``SkewQuadrupole``, ``B2``
  ``Sextupole``, ``A2`` ``SkewSextupole``, ``B3`` ``Octupole``, ``A3``
  ``SkewOctupole``). Each strength device is ``part_of`` the magnet, carries
  its own strength channel and is wired to the magnet's one lattice element
  as a magnet of its kind is. A magnet over several lattice elements, on
  power converters, or with a multipole its ``mapping`` leaves out is
  reported.
* ``cfm_magnet`` with a ``linear_cfm_model``: the same devices and
  relations, each power converter a setpoint on the magnet, and each strength
  device, which holds no channel, one wiring record ``on`` it: the supplies
  under ``inputs``, each weighted by the strength's row of the matrix over its
  pseudo factor, converted by the strength's curve. A magnet with pseudo
  offsets, or whose lattice element holds a strength its supplies at zero do
  not give, is reported as a matrix calibration.
* ``bpm``: a device of class ``BeamPositionMonitor``, its ``x_pos`` and
  ``y_pos`` readbacks wired as the monitor of its one lattice element.
* ``rf_plant``: a ``RadioFrequency`` device, its ``masterclock`` a setpoint
  wired to the deck's cavities' ``Frequency``, the reference's unit converted
  to Hz by the calibration.
* ``tune_monitor``: an ``Instrumentation`` device, ``tune_h`` and ``tune_v``
  readbacks wired to the model's tune.
* each array: a group of the same name holding the devices written. The
  view writes an array for every group, its members along the lattice; the
  array of a group a tool names as a group role holds the role's members
  alone. An array the view would cut, rename or reorder is reported.
* the orbit response, dispersion, tune response, chromaticity response and
  chromaticity monitor tools: the measurement kind of each, the arrays they
  name as its group roles and the step keys they state.
* ``controls``, ``data_folder`` and ``description``: replaced by the
  deployment, which serves every channel.

Not mapped: a simulator's ``twiss_in`` (a transfer line) and the stated
``alphac`` and ``harmonic_number``, which the view derives from the lattice.

A channel reference reads ``ADDR``, ``(RB, SP)`` or ``(ADDR)``, with
``@index`` and ``[unit]`` after it; a static catalog key stands for the
catalog's address and unit. Every element, key or value that has no place in
the facility file is an :class:`Unexpressed` item naming the element, the gap
and why; nothing is dropped without one.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from osprey_facility.layers.pyaml.reading import Configuration, multipole_names, section_type

__all__ = [
    "BPM_OFFSET",
    "COMBINED_FUNCTION",
    "CROSSTALK",
    "CURVE_MODEL",
    "GAPS",
    "MATRIX_CALIBRATION",
    "MEASUREMENT_TOOL",
    "RF_TRANSMITTER",
    "SHARED_SETPOINT",
    "UNSUPPORTED",
    "VIEW_NAME",
    "VIEW_ORDER",
    "VIEW_SCOPE",
    "WAVEFORM_INDEX",
    "Plan",
    "Report",
    "Unexpressed",
    "map_configuration",
    "parse_reference",
    "safe_identifier",
]

# -- gaps ---------------------------------------------------------------------

#: A combined-function magnet (``cfm_magnet``) the facility file cannot hold:
#: over several lattice elements, on power converters, or with a multipole
#: its ``mapping`` names no element for.
COMBINED_FUNCTION = "combined-function"
#: A calibration through a matrix with pseudo factors.
MATRIX_CALIBRATION = "matrix-calibration"
#: A channel that is one index of a waveform (``ADDR@index``).
WAVEFORM_INDEX = "waveform-index"
#: A BPM's offset or tilt channel.
BPM_OFFSET = "bpm-offset-tilt"
#: The transmitters under an RF plant.
RF_TRANSMITTER = "rf-transmitter"
#: A magnet model's crosstalk factor other than 1.
CROSSTALK = "crosstalk"
#: A name the generated pyAML view does not keep.
VIEW_NAME = "view-name"
#: A member the generated pyAML view leaves out of a group role's array.
VIEW_SCOPE = "view-scope"
#: An array whose members the generated pyAML view lists in another order.
VIEW_ORDER = "view-order"
#: A magnet model other than linear (with or without a curve) or identity.
CURVE_MODEL = "curve-model"
#: Two magnets on one setpoint that one wiring record cannot hold: of two
#: kinds, or calibrated by curves that are not multiples of each other.
SHARED_SETPOINT = "shared-setpoint"
#: A tool no measurement kind runs, or one whose stated matrix is not carried.
MEASUREMENT_TOOL = "measurement-tool"
#: Anything else with no place in the facility file.
UNSUPPORTED = "unsupported"

#: Every gap, in the order a report lists them.
GAPS: tuple[str, ...] = (
    COMBINED_FUNCTION,
    MATRIX_CALIBRATION,
    WAVEFORM_INDEX,
    BPM_OFFSET,
    RF_TRANSMITTER,
    CROSSTALK,
    VIEW_NAME,
    VIEW_SCOPE,
    VIEW_ORDER,
    CURVE_MODEL,
    SHARED_SETPOINT,
    MEASUREMENT_TOOL,
    UNSUPPORTED,
)

# -- what each pyAML type becomes --------------------------------------------

#: The key an octupole and each skew magnet goes by where the other magnets
#: go by their group role; no group role names one of them.
OCTUPOLE = "octupole"
SKEW_QUADRUPOLE = "skew quadrupole"
SKEW_SEXTUPOLE = "skew sextupole"
SKEW_OCTUPOLE = "skew octupole"

#: Each single-function magnet type and its group role, or its key above.
MAGNET_ROLES: dict[str, str] = {
    "pyaml.magnet.hcorrector": "hcor",
    "pyaml.magnet.vcorrector": "vcor",
    "pyaml.magnet.quadrupole": "quad",
    "pyaml.magnet.sextupole": "sext",
    "pyaml.magnet.octupole": OCTUPOLE,
    "pyaml.magnet.skewquad": SKEW_QUADRUPOLE,
    "pyaml.magnet.skewsext": SKEW_SEXTUPOLE,
    "pyaml.magnet.skewoctu": SKEW_OCTUPOLE,
}

#: Each of those keys and the shared class its devices take.
ROLE_CLASSES: dict[str, str] = {
    "hcor": "HCorrector",
    "vcor": "VCorrector",
    "quad": "Quadrupole",
    "sext": "Sextupole",
    OCTUPOLE: "Octupole",
    SKEW_QUADRUPOLE: "SkewQuadrupole",
    SKEW_SEXTUPOLE: "SkewSextupole",
    SKEW_OCTUPOLE: "SkewOctupole",
}

#: Each of those keys and the engine block its setpoint drives.
ENGINE_BLOCKS: dict[str, tuple[str, int]] = {
    "hcor": ("KickAngle", 0),
    "vcor": ("KickAngle", 1),
    "quad": ("PolynomB", 1),
    "sext": ("PolynomB", 2),
    OCTUPOLE: ("PolynomB", 3),
    SKEW_QUADRUPOLE: ("PolynomA", 1),
    SKEW_SEXTUPOLE: ("PolynomA", 2),
    SKEW_OCTUPOLE: ("PolynomA", 3),
}

#: Each multipole a combined-function magnet's ``mapping`` names, and the key
#: of the magnet that strength is.
MULTIPOLE_ROLES: dict[str, str] = {
    "B0": "hcor",
    "A0": "vcor",
    "B1": "quad",
    "A1": SKEW_QUADRUPOLE,
    "B2": "sext",
    "A2": SKEW_SEXTUPOLE,
    "B3": OCTUPOLE,
    "A3": SKEW_OCTUPOLE,
}

#: The shared class of a combined-function magnet's body, and the relation
#: each of its strength devices states to it.
CFM_CLASS = "CombinedFunctionMagnet"
PART_OF = "part_of"

#: How far, as a fraction of its curve's largest value, a matrix strength's
#: design value may lie from what its supplies at zero give.
MATRIX_REST_BAND = 1.0e-6

CFM_TYPE = "pyaml.magnet.cfm_magnet"
IDENTITY_CFM_MODEL = "pyaml.magnet.identity_cfm_model"
LINEAR_CFM_MODEL = "pyaml.magnet.linear_cfm_model"
BPM_TYPE = "pyaml.diagnostics.bpm"
RF_PLANT_TYPE = "pyaml.rf.rf_plant"
TUNE_MONITOR_TYPE = "pyaml.diagnostics.tune_monitor"
LINEAR_MODEL = "pyaml.magnet.linear_model"
IDENTITY_MODEL = "pyaml.magnet.identity_model"
TOOLS_PREFIX = "pyaml.tuning_tools."

#: The class of a BPM, an RF plant and a tune monitor device.
BPM_CLASS = "BeamPositionMonitor"
RF_CLASS = "RadioFrequency"
TUNE_CLASS = "Instrumentation"

#: The engine words of a cavity frequency and of the model's tune.
FREQUENCY = "Frequency"
TUNE = "tune"

#: Each tool type a measurement kind runs, and the kind.
TOOL_KINDS: dict[str, str] = {
    "pyaml.tuning_tools.orbit_response_matrix": "orm",
    "pyaml.tuning_tools.dispersion": "dispersion",
    "pyaml.tuning_tools.tune_response_matrix": "trm",
    "pyaml.tuning_tools.chromaticity_response_matrix": "crm",
    "pyaml.tuning_tools.chromaticity_monitor": "chromaticity_monitor",
}

#: Each tool key naming an array, and the group role that array fills.
ARRAY_ROLES: dict[str, str] = {
    "bpm_array_name": "bpm",
    "hcorr_array_name": "hcor",
    "vcorr_array_name": "vcor",
    "quad_array_name": "quad",
    "sextu_array_name": "sext",
}

#: Tool keys naming another device of the configuration, which the view names.
_TOOL_LINKS = frozenset(
    {"rf_plant_name", "betatron_tune_name", "chromaticity_name", "chromaticity_monitor_name"}
)

#: The names the generated pyAML view gives its RF plant and tune monitor
#: (``pyaml_cs_osprey.names``; a framework test holds the two together).
VIEW_RF_PLANT = "DEFAULT_RF_PLANT"
VIEW_TUNE_MONITOR = "BETATRON_TUNE"
#: What follows each corrector array's name when one group is named for both
#: planes (``pyaml_cs_osprey.names``; the same framework test holds them together).
VIEW_PLANE_SUFFIXES: dict[str, str] = {"hcor": "_h", "vcor": "_v"}

#: Each frequency unit and its Hz.
FREQUENCY_UNITS: dict[str, float] = {"Hz": 1.0, "kHz": 1.0e3, "MHz": 1.0e6, "GHz": 1.0e9}

#: The speed of light in m/s; the rigidity is the energy in eV over it.
_SPEED_OF_LIGHT = 299792458.0

#: The top-level keys the import reads, and those it replaces on purpose.
_ACCELERATOR_KEYS = frozenset(
    {"type", "class", "facility", "machine", "energy", "simulators", "arrays", "devices"}
)
_REPLACED_KEYS = frozenset({"controls", "data_folder", "description"})
_SIMULATOR_KEYS = frozenset({"type", "class", "name", "lattice", "mat_key", "linker"})
_ELEMENT_KEYS = frozenset({"type", "class", "name", "lattice_names", "description"})

#: A run of characters a facility identifier cannot carry.
_NOT_IDENTIFIER = re.compile(r"[^A-Za-z0-9_]+")
#: A run of characters a pyAML view name cannot carry (``pyaml_cs_osprey.names``).
_NOT_VIEW_NAME = re.compile(r"[^A-Za-z0-9_.:\-]+")

_ADDR = r"[^\s()\[\],@]+"
_REFERENCE = re.compile(
    rf"""
    (?:
        \(\s*(?P<rb>{_ADDR})\s*,\s*(?P<sp>{_ADDR})\s*\)
      | \(\s*(?P<wo>{_ADDR})\s*\)
      | (?P<bare>{_ADDR})
    )
    (?:\s*@\s*(?P<index>\d+))?
    (?:\s*\[\s*(?P<unit>[^\[\]]*?)\s*\])?
    """,
    re.VERBOSE,
)


# -- the report ---------------------------------------------------------------


@dataclass(frozen=True)
class Unexpressed:
    """One thing of the configuration the facility file cannot hold.

    Attributes:
        element: The element, array or key it belongs to.
        gap: One of :data:`GAPS`.
        reason: Why, in one phrase.
    """

    element: str
    gap: str
    reason: str

    def __str__(self) -> str:
        return f"{self.element}: {self.reason} [{self.gap}]"


@dataclass
class Report:
    """What an import mapped, left empty and could not express.

    Attributes:
        mapped: One line per kind of thing mapped, with its count.
        empty: What the facility file holds and pyAML does not state.
        unexpressed: Every item the facility file cannot hold.
    """

    mapped: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)
    unexpressed: list[Unexpressed] = field(default_factory=list)

    def gaps(self) -> dict[str, int]:
        """Each gap the report names, with its count, in :data:`GAPS` order."""
        counts = dict.fromkeys(GAPS, 0)
        for item in self.unexpressed:
            counts[item.gap] += 1
        return {gap: count for gap, count in counts.items() if count}

    def lines(self) -> list[str]:
        """The report as the import prints it: the three groups, one item per line."""
        out = ["mapped:"]
        out += [f"  {line}" for line in self.mapped]
        out.append("left empty:")
        out += [f"  {line}" for line in self.empty]
        out.append(f"could not express: {len(self.unexpressed)}")
        for gap, count in self.gaps().items():
            out.append(f"  {gap}: {count}")
            out += [
                f"    {item.element}: {item.reason}" for item in self.unexpressed if item.gap == gap
            ]
        return out


# -- the plan -----------------------------------------------------------------


@dataclass
class Plan:
    """The layer's records, before any file is written.

    Attributes:
        model: The model's name.
        identity: The facility's ``code`` and ``name``.
        devices: Device records by id, in configuration order.
        channels: Channel records by address, in configuration order.
        groups: Group records by id.
        relations: Relation claims, in configuration order: each strength
            device of a combined-function magnet ``part_of`` the magnet.
        wiring: What each wired channel names, in configuration order; the
            import joins them into one wiring record per quantity.
        records: The wiring records of the strengths that hold no channel of
            their own, each set from the supplies of its combined-function
            magnet; they follow the joined ones.
        deck_names: The new ``FamName`` of each lattice element the wiring
            names, by deck position.
        roles: Each group role the measurement file names, and its group.
        instruments: Each instrument role and its address.
        kinds: The measurement kinds, in configuration order.
        steps: The step and settle keys the configuration's tools state.
        bands: Each setpoint's catalog range as ``(low, high)``.
        report: What the import reports.
    """

    model: str
    identity: dict[str, str]
    devices: dict[str, dict[str, Any]] = field(default_factory=dict)
    channels: dict[str, dict[str, Any]] = field(default_factory=dict)
    groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    relations: list[dict[str, Any]] = field(default_factory=list)
    wiring: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    deck_names: dict[int, str] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    instruments: dict[str, str] = field(default_factory=dict)
    kinds: list[str] = field(default_factory=list)
    steps: dict[str, float | int] = field(default_factory=dict)
    bands: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    report: Report = field(default_factory=Report)


@dataclass(frozen=True)
class Reference:
    """One parsed channel reference.

    Attributes:
        address: The address written (or read, for a readback).
        readback: The separate readback of a ``(RB, SP)`` pair, else ``None``.
        unit: The unit stated after it, ``None`` when none.
        index: The waveform index, ``None`` for a scalar.
    """

    address: str
    readback: str | None
    unit: str | None
    index: int | None


def parse_reference(text: Any) -> Reference | None:
    """Parse a pyAML channel reference; ``None`` when it follows no form."""
    if not isinstance(text, str):
        return None
    match = _REFERENCE.fullmatch(text.strip())
    if match is None:
        return None
    index = int(match["index"]) if match["index"] is not None else None
    unit = match["unit"] or None
    if match["sp"] is not None:
        return Reference(match["sp"], match["rb"], unit, index)
    return Reference(match["wo"] or match["bare"], None, unit, index)


def safe_identifier(text: str) -> str:
    """``text`` as a facility identifier: each run of other characters one ``_``."""
    name = _NOT_IDENTIFIER.sub("_", text.strip()).strip("_") or "facility"
    return f"_{name}" if name[0].isdigit() else name


def _view_name(identifier: str) -> str:
    return _NOT_VIEW_NAME.sub("_", identifier)


# -- mapping ------------------------------------------------------------------


def map_configuration(read: Configuration) -> Plan:
    """Map what was read onto the layer's records.

    Args:
        read: The configuration as :func:`~osprey_facility.layers.pyaml.reading.read_configuration`
            read it, with its deck.

    Returns:
        The plan, its report naming every item the facility file cannot hold.
    """
    document = read.document
    facility = str(document.get("facility") or "facility")
    plan = Plan(
        model=safe_identifier(str(document.get("machine") or "sr")),
        identity={"code": safe_identifier(facility), "name": facility},
    )
    mapper = _Mapper(read, plan)
    mapper.accelerator()
    for section in read.devices:
        mapper.device(section)
    mapper.claim_cavities()
    mapper.arrays()
    mapper.measurement()
    mapper.scope()
    mapper.rename_collisions()
    mapper.summarise()
    return plan


class _Mapper:
    """One mapping pass; the state the device handlers share."""

    def __init__(self, read: Configuration, plan: Plan) -> None:
        self.read = read
        self.plan = plan
        self.brho = read.energy / _SPEED_OF_LIGHT
        self.reported: set[str] = set()
        self.roles: dict[str, str] = {}  # setpoint address -> group role
        self.setpoint_of: dict[str, str] = {}  # setpoint address -> its first device's id
        self.supplied: dict[str, list[str]] = {}  # setpoint address -> every device on it
        self.body_of: dict[str, str] = {}  # strength device -> its combined-function magnet
        self.device_roles: dict[str, str] = {}  # strength device of no channel -> group role
        self.tools: list[tuple[dict[str, Any], str]] = []
        self.rf: dict[str, Any] | None = None
        self.tune: dict[str, Any] | None = None
        self.counts: dict[str, int] = {}
        self.starts: list[float] | None = None  # each deck position's entrance

    # -- reporting ---------------------------------------------------------

    def miss(self, element: str, gap: str, reason: str) -> None:
        self.plan.report.unexpressed.append(Unexpressed(element, gap, reason))
        self.reported.add(element)

    def extra_keys(self, name: str, section: Mapping[str, Any], known: Iterable[str]) -> None:
        extra = sorted(set(section) - set(known))
        if extra:
            self.miss(name, UNSUPPORTED, f"keys not carried: {', '.join(extra)}")

    def count(self, what: str) -> None:
        self.counts[what] = self.counts.get(what, 0) + 1

    # -- the accelerator ---------------------------------------------------

    def accelerator(self) -> None:
        document = self.read.document
        for key in sorted(set(document) - _ACCELERATOR_KEYS - _REPLACED_KEYS):
            self.miss("accelerator", UNSUPPORTED, f"`{key}` has no place in the facility file")
        simulators = [s for s in document.get("simulators") or [] if isinstance(s, dict)]
        for extra in simulators[1:]:
            self.miss(
                str(extra.get("name") or "simulator"),
                UNSUPPORTED,
                "a second simulator; the model is the first one's lattice",
            )
        simulator = self.read.simulator or {}
        name = str(simulator.get("name") or "simulator")
        if simulator.get("twiss_in") is not None:
            self.miss(name, UNSUPPORTED, "twiss_in: a transfer line is not imported")
        self.extra_keys(name, simulator, {*_SIMULATOR_KEYS, "twiss_in"})

    # -- devices -----------------------------------------------------------

    def device(self, section: dict[str, Any]) -> None:
        kind = section_type(section)
        name = str(section.get("name") or kind or "device")
        if kind in MAGNET_ROLES:
            self.magnet(name, section, MAGNET_ROLES[kind])
        elif kind == CFM_TYPE:
            if not self.combined(name, section):
                # each multipole pyAML names after it stands for this device in an array
                self.reported.update(multipole_names(section))
        elif kind == BPM_TYPE:
            self.bpm(name, section)
        elif kind == RF_PLANT_TYPE:
            self.rf_plant(name, section)
        elif kind == TUNE_MONITOR_TYPE:
            self.tune_monitor(name, section)
        elif kind.startswith(TOOLS_PREFIX):
            self.tool(name, section, kind)
        else:
            self.miss(name, UNSUPPORTED, f"{kind or 'an untyped section'} has no facility record")

    def channel(self, address: str, device: str, unit: str | None, *, setpoint: bool) -> None:
        record = self.plan.channels.setdefault(address, {"id": address})
        if setpoint:
            record["role"] = "setpoint"
        if unit:
            record.setdefault("unit", unit)
        record.setdefault("on", {"device": device})

    def resolve(self, reference: Reference) -> tuple[str, str | None, str | None, Any]:
        """A reference's address, readback and unit through the catalog, and the entry."""
        entry = self.read.catalog.get(reference.address)
        address = entry.address if entry is not None else reference.address
        readback = reference.readback
        if readback is not None and readback in self.read.catalog:
            readback = self.read.catalog[readback].address
        unit = reference.unit or (entry.unit if entry is not None else None)
        return address, readback, unit, entry

    def located(self, name: str) -> tuple[int, ...] | None:
        positions = self.read.positions.get(name)
        if positions:
            return positions
        reason = self.read.unlocated.get(name, "no lattice element found")
        self.miss(name, UNSUPPORTED, f"lattice: {reason}")
        return None

    def claim(self, positions: Iterable[int], device: str) -> list[str]:
        """The deck names of ``positions``, the first device reaching one naming it."""
        positions = list(positions)
        names = []
        for n, position in enumerate(positions, start=1):
            if position not in self.plan.deck_names:
                self.plan.deck_names[position] = device if len(positions) == 1 else f"{device}_{n}"
            names.append(self.plan.deck_names[position])
        return names

    @staticmethod
    def where(names: list[str]) -> dict[str, Any]:
        if len(names) == 1:
            return {"element": names[0]}
        return {"slices": [{"element": name} for name in names]}

    def magnet(self, name: str, section: dict[str, Any], role: str) -> None:
        self.extra_keys(name, section, {*_ELEMENT_KEYS, "model"})
        model = section.get("model")
        if not isinstance(model, dict):
            self.miss(name, UNSUPPORTED, "no magnet model")
            return
        model_type = section_type(model)
        if model_type == LINEAR_MODEL:
            stated = model.get("powerconverter")
            known = {
                "type",
                "class",
                "unit",
                "hardware_unit",
                "curve",
                "powerconverter",
                "calibration_factor",
                "calibration_offset",
                "crosstalk",
            }
        elif model_type == IDENTITY_MODEL:
            stated = model.get("powerconverter") or model.get("physics")
            known = {"type", "class", "unit", "powerconverter", "physics"}
        else:
            self.miss(name, CURVE_MODEL, f"magnet model {model_type or 'untyped'}")
            return
        self.extra_keys(name, model, known)
        crosstalk = _float(model.get("crosstalk"), 1.0)
        if crosstalk != 1.0:
            self.miss(name, CROSSTALK, f"crosstalk {crosstalk:g}")
            return
        reference = parse_reference(stated)
        if reference is None:
            self.miss(name, UNSUPPORTED, f"channel reference {stated!r} follows no form")
            return
        if reference.index is not None:
            self.miss(name, WAVEFORM_INDEX, f"{reference.address}@{reference.index}")
            return
        positions = self.located(name)
        if positions is None:
            return
        lengths = [self.read.elements[p].length for p in positions]
        if 0.0 in lengths and any(lengths):
            self.miss(name, UNSUPPORTED, "lattice elements mix zero-length and thick ones")
            return
        unit_scale = role in ("hcor", "vcor") or not any(lengths)
        scale = float(len(lengths)) if unit_scale else float(sum(lengths))
        calibration = self.calibration(name, model, model_type, scale)
        if calibration is None:
            return
        address, readback, unit, entry = self.resolve(reference)
        if address in self.setpoint_of:
            self.shared_magnet(name, section, role, address, readback, calibration, positions)
            return
        if _view_name(name) != name:
            self.miss(name, VIEW_NAME, f"the view names it {_view_name(name)}")
        hardware_unit = unit or (model.get("hardware_unit") if model_type == LINEAR_MODEL else None)
        hardware_unit = hardware_unit or model.get("unit")
        self.setpoint_of[address] = name
        self.supplied[address] = [name]
        self.roles[address] = role
        self.plan.devices[name] = _device(name, ROLE_CLASSES[role], section)
        self.channel(address, name, hardware_unit, setpoint=True)
        if readback is not None and readback != address:
            self.plan.channels[address]["pair"] = readback
            self.channel(readback, name, hardware_unit, setpoint=False)
        names = self.claim(positions, name)
        attribute, index = ENGINE_BLOCKS[role]
        for wired in (address, readback):
            if wired is None or (wired == readback and readback == address):
                continue
            self.plan.wiring.append(
                {
                    "address": wired,
                    **self.where(names),
                    "engine": {"attribute": attribute, "index": index},
                    "calibration": calibration,
                }
            )
        if entry is not None and (entry.low is not None or entry.high is not None):
            self.plan.bands[address] = (entry.low, entry.high)
        self.count(f"{role} magnets")

    def combined(self, name: str, section: dict[str, Any]) -> bool:
        """Map a combined-function magnet; whether it was, after reporting why not.

        The magnet is one device and each strength of its ``mapping`` a device
        of its own that is part of it, so a strength is named, grouped and
        measured as a magnet of its kind is. Nothing is written unless every
        strength maps.
        """
        self.extra_keys(name, section, {"type", "class", "name", "description", "mapping", "model"})
        model = section.get("model")
        if not isinstance(model, dict):
            self.miss(name, UNSUPPORTED, "no magnet model")
            return False
        model_type = section_type(model)
        if model_type == LINEAR_CFM_MODEL:
            return self.matrix_combined(name, section, model)
        if model.get("matrix") is not None or model.get("pseudo_factors") is not None:
            self.miss(name, MATRIX_CALIBRATION, "calibrated through a matrix")
            return False
        if model_type != IDENTITY_CFM_MODEL:
            self.miss(name, CURVE_MODEL, f"magnet model {model_type or 'untyped'}")
            return False
        self.extra_keys(name, model, {"type", "class", "multipoles", "physics", "units"})
        multipoles = [str(m) for m in model.get("multipoles") or []]
        physics = model.get("physics")
        units = model.get("units")
        if not isinstance(physics, list) or len(physics) != len(multipoles):
            self.miss(name, COMBINED_FUNCTION, "no strength channel per multipole (`physics`)")
            return False
        pairs = [
            (str(pair[0]), str(pair[1]))
            for pair in section.get("mapping") or []
            if isinstance(pair, list | tuple) and len(pair) == 2
        ]
        mapped = [multipole for multipole, _ in pairs]
        unknown = [m for m in mapped if m not in MULTIPOLE_ROLES or m not in multipoles]
        if unknown or len(set(mapped)) != len(mapped):
            self.miss(name, COMBINED_FUNCTION, f"mapping names {', '.join(unknown or mapped)}")
            return False
        unmapped = [m for m in multipoles if m not in mapped]
        if unmapped or not pairs:
            self.miss(
                name,
                COMBINED_FUNCTION,
                f"the mapping names no element for {', '.join(unmapped) or 'any multipole'}",
            )
            return False
        positions = self.located(name)
        if positions is None:
            return False
        if len(positions) != 1:
            self.miss(name, COMBINED_FUNCTION, f"drives {len(positions)} lattice elements, not one")
            return False
        length = self.read.elements[positions[0]].length
        strengths: list[tuple[str, str | None, str, str, str | None, Any]] = []
        for multipole, strength in pairs:
            at = multipoles.index(multipole)
            role = MULTIPOLE_ROLES[multipole]
            reference = parse_reference(physics[at])
            if reference is None:
                self.miss(name, UNSUPPORTED, f"channel reference {physics[at]!r} follows no form")
                return False
            if reference.index is not None:
                self.miss(name, WAVEFORM_INDEX, f"{reference.address}@{reference.index}")
                return False
            address, readback, unit, entry = self.resolve(reference)
            taken = self.setpoint_of.get(address) or next(
                (other for held, _, _, other, _, _ in strengths if held == address), None
            )
            if taken is not None:
                self.miss(name, SHARED_SETPOINT, f"shares setpoint {address} with {taken}")
                return False
            if strength == name or strength in self.plan.devices:
                self.miss(name, UNSUPPORTED, f"{strength} names another element too")
                return False
            stated = units[at] if isinstance(units, list) and at < len(units) else None
            strengths.append(
                (
                    address,
                    readback,
                    role,
                    strength,
                    unit or (str(stated) if stated else None),
                    entry,
                )
            )
        for named in (name, *(strength for _, _, _, strength, _, _ in strengths)):
            if _view_name(named) != named:
                self.miss(named, VIEW_NAME, f"the view names it {_view_name(named)}")
        self.plan.devices[name] = _device(name, CFM_CLASS, section)
        (element,) = self.claim(positions, name)
        for address, readback, role, strength, unit, entry in strengths:
            scale = 1.0 if role in ("hcor", "vcor") or not length else float(length)
            self.plan.devices[strength] = {"id": strength, "class": ROLE_CLASSES[role]}
            self.plan.relations.append(
                {
                    "id": f"{strength}-part-of-{name}",
                    "type": PART_OF,
                    "subject": {"device": strength},
                    "object": {"device": name},
                }
            )
            self.body_of[strength] = name
            self.setpoint_of[address] = strength
            self.supplied[address] = [strength]
            self.roles[address] = role
            self.channel(address, strength, unit, setpoint=True)
            if readback is not None and readback != address:
                self.plan.channels[address]["pair"] = readback
                self.channel(readback, strength, unit, setpoint=False)
            attribute, index = ENGINE_BLOCKS[role]
            for wired in dict.fromkeys(w for w in (address, readback) if w is not None):
                self.plan.wiring.append(
                    {
                        "address": wired,
                        "element": element,
                        "engine": {"attribute": attribute, "index": index},
                        "calibration": {"curve": {"linear": {"gain": 1.0 / scale, "offset": 0.0}}},
                    }
                )
            if entry is not None and (entry.low is not None or entry.high is not None):
                self.plan.bands[address] = (entry.low, entry.high)
            self.count(f"{role} strengths of combined-function magnets")
        self.count("combined-function magnets")
        return True

    def matrix_combined(self, name: str, section: dict[str, Any], model: dict[str, Any]) -> bool:
        """Map a combined-function magnet whose strengths share its supplies.

        Each supply is a setpoint on the magnet. Each strength is a device of
        its own that is part of the magnet and holds no channel: its wiring
        record takes the supplies as inputs, each weighted by the strength's
        row of the matrix over its pseudo factor, and converts their sum by the
        strength's curve. Nothing is written unless every strength maps.
        """
        self.extra_keys(
            name,
            model,
            {
                "type",
                "class",
                "multipoles",
                "curves",
                "powerconverters",
                "hardware_units",
                "calibration_factors",
                "calibration_offsets",
                "pseudo_factors",
                "pseudo_offsets",
                "matrix",
                "units",
            },
        )
        multipoles = [str(m) for m in model.get("multipoles") or []]
        supplies = model.get("powerconverters")
        if not multipoles or not isinstance(supplies, list) or not supplies:
            self.miss(name, MATRIX_CALIBRATION, "no multipoles or no power converters")
            return False
        if model.get("pseudo_offsets") is not None:
            self.miss(name, MATRIX_CALIBRATION, "pseudo offsets are not carried")
            return False
        if name in self.read.unread_curves:
            self.miss(name, CURVE_MODEL, f"curve: {self.read.unread_curves[name]}")
            return False
        curves = self.read.strength_curves.get(name) or []
        matrix = self.read.matrices.get(name)
        if matrix is None and len(supplies) == len(multipoles):
            matrix = [[float(row == column) for column in multipoles] for row in multipoles]
        if (
            len(curves) != len(multipoles)
            or matrix is None
            or len(matrix) != len(multipoles)
            or any(len(row) != len(supplies) for row in matrix)
        ):
            self.miss(name, MATRIX_CALIBRATION, "curves or matrix do not match the multipoles")
            return False
        pairs = [
            (str(pair[0]), str(pair[1]))
            for pair in section.get("mapping") or []
            if isinstance(pair, list | tuple) and len(pair) == 2
        ]
        mapped = [multipole for multipole, _ in pairs]
        unknown = [m for m in mapped if m not in MULTIPOLE_ROLES or m not in multipoles]
        if unknown or len(set(mapped)) != len(mapped):
            self.miss(name, COMBINED_FUNCTION, f"mapping names {', '.join(unknown or mapped)}")
            return False
        unmapped = [m for m in multipoles if m not in mapped]
        if unmapped or not pairs:
            self.miss(
                name,
                COMBINED_FUNCTION,
                f"the mapping names no element for {', '.join(unmapped) or 'any multipole'}",
            )
            return False
        positions = self.located(name)
        if positions is None:
            return False
        if len(positions) != 1:
            self.miss(name, COMBINED_FUNCTION, f"drives {len(positions)} lattice elements, not one")
            return False
        length = self.read.elements[positions[0]].length
        hardware_units = model.get("hardware_units")
        held: list[tuple[str, str | None, str | None, Any]] = []
        for at, stated in enumerate(supplies):
            reference = parse_reference(stated)
            if reference is None:
                self.miss(name, UNSUPPORTED, f"channel reference {stated!r} follows no form")
                return False
            if reference.index is not None:
                self.miss(name, WAVEFORM_INDEX, f"{reference.address}@{reference.index}")
                return False
            address, readback, unit, entry = self.resolve(reference)
            taken = self.setpoint_of.get(address) or (
                name if address in [a for a, _, _, _ in held] else None
            )
            if taken is not None or address in self.plan.channels:
                self.miss(name, SHARED_SETPOINT, f"shares {address} with {taken or 'a channel'}")
                return False
            if unit is None and isinstance(hardware_units, list) and at < len(hardware_units):
                unit = str(hardware_units[at]) if hardware_units[at] else None
            held.append((address, readback, unit, entry))
        factors = model.get("calibration_factors") or [1.0] * len(multipoles)
        offsets = model.get("calibration_offsets") or [0.0] * len(multipoles)
        pseudo = model.get("pseudo_factors") or [1.0] * len(multipoles)
        if any(len(stated) != len(multipoles) for stated in (factors, offsets, pseudo)):
            self.miss(name, MATRIX_CALIBRATION, "factors do not match the multipoles")
            return False
        records: list[tuple[str, str, dict[str, Any]]] = []
        for multipole, strength in pairs:
            row = multipoles.index(multipole)
            role = MULTIPOLE_ROLES[multipole]
            if strength == name or strength in self.plan.devices:
                self.miss(name, UNSUPPORTED, f"{strength} names another element too")
                return False
            fold = _float(pseudo[row], 1.0)
            inputs = [
                {"address": address} | ({} if weight / fold == 1.0 else {"weight": weight / fold})
                for (address, _, _, _), weight in zip(held, matrix[row], strict=True)
                if weight != 0.0 and fold != 0.0
            ]
            if not inputs:
                self.miss(name, MATRIX_CALIBRATION, f"no supply sets {multipole}")
                return False
            scale = 1.0 if role in ("hcor", "vcor") or not length else float(length)
            grid = [x for x, _ in curves[row]]
            values = [
                (y * _float(factors[row], 1.0) + _float(offsets[row], 0.0)) / (scale * self.brho)
                for _, y in curves[row]
            ]
            if len(grid) < 2 or not (_monotone(grid) and _monotone(values)):
                self.miss(name, CURVE_MODEL, f"curve of {multipole} is not strictly monotone")
                return False
            attribute, index = ENGINE_BLOCKS[role]
            design = self.design_value(positions[0], attribute, index)
            at_rest = _interpolate(grid, values, 0.0)
            band = MATRIX_REST_BAND * max(abs(value) for value in values)
            if at_rest is None or abs(design - at_rest) > band:
                self.miss(
                    name,
                    MATRIX_CALIBRATION,
                    f"the lattice holds {multipole} at {design:g}, which its supplies at zero "
                    "do not give",
                )
                return False
            records.append(
                (
                    strength,
                    role,
                    {
                        "on": {"device": strength},
                        "engine": {"attribute": attribute, "index": index},
                        "inputs": inputs,
                        # A strength its magnet's supplies share has no setpoint of its own.
                        **({"setpoint": None} if len(inputs) > 1 else {}),
                        "calibration": {
                            "curve": {"table": {"grid": grid, "values": values}},
                            "inverse": {"table": {"grid": values, "values": grid}},
                        },
                    },
                )
            )
        for named in (name, *(strength for strength, _, _ in records)):
            if _view_name(named) != named:
                self.miss(named, VIEW_NAME, f"the view names it {_view_name(named)}")
        self.plan.devices[name] = _device(name, CFM_CLASS, section)
        (element,) = self.claim(positions, name)
        for address, readback, unit, entry in held:
            self.setpoint_of[address] = name
            self.channel(address, name, unit, setpoint=True)
            if readback is not None and readback != address:
                self.plan.channels[address]["pair"] = readback
                self.channel(readback, name, unit, setpoint=False)
            if entry is not None and (entry.low is not None or entry.high is not None):
                self.plan.bands[address] = (entry.low, entry.high)
        for strength, role, record in records:
            self.plan.devices[strength] = {"id": strength, "class": ROLE_CLASSES[role]}
            self.plan.relations.append(
                {
                    "id": f"{strength}-part-of-{name}",
                    "type": PART_OF,
                    "subject": {"device": strength},
                    "object": {"device": name},
                }
            )
            self.body_of[strength] = name
            self.device_roles[strength] = role
            self.plan.records.append({"on": record["on"], "element": element, **record})
            self.count(f"{role} strengths of combined-function magnets")
        self.count("combined-function magnets")
        return True

    def design_value(self, position: int, attribute: str, index: int) -> float:
        """What the lattice element at ``position`` holds on one engine block; 0 where none."""
        held = getattr(self.read.deck[position], attribute, None)
        if held is None:
            return 0.0
        try:
            return float(held[index])
        except (TypeError, IndexError, ValueError):
            return 0.0

    def shared_magnet(
        self,
        name: str,
        section: Mapping[str, Any],
        role: str,
        address: str,
        readback: str | None,
        calibration: Mapping[str, Any],
        positions: Iterable[int],
    ) -> None:
        """Put a magnet on the wiring record of the setpoint an earlier magnet is on.

        Each slice of the record names its device; this magnet's carry the
        ratio of its calibration to the record's as their factor. A magnet of
        another kind, on another readback, on a lattice element the record
        already drives, or calibrated by a curve that is no multiple of the
        record's is reported.
        """
        positions = list(positions)
        first = self.setpoint_of[address]
        if address not in self.roles:
            # A supply of a combined-function magnet: the setpoint of no one strength.
            self.miss(name, SHARED_SETPOINT, f"shares {address} with {first}")
            return
        records = [w for w in self.plan.wiring if w["address"] == address]
        paired = self.plan.channels[address].get("pair")
        ratio = _curve_ratio(calibration["curve"], records[0]["calibration"]["curve"])
        driven = {s["element"] for s in records[0].get("slices", ())}
        driven |= {records[0]["element"]} if "element" in records[0] else set()
        reason = None
        if self.roles[address] != role:
            reason = "as another kind of magnet"
        elif any(self.plan.deck_names.get(position) in driven for position in positions):
            reason = "on a lattice element that one drives"
        elif readback is not None and readback != address and readback != paired:
            reason = "with another readback"
        elif ratio is None:
            reason = "under a calibration that is no multiple of its"
        if reason is not None:
            self.miss(name, SHARED_SETPOINT, f"shares setpoint {address} with {first} {reason}")
            return
        if _view_name(name) != name:
            self.miss(name, VIEW_NAME, f"the view names it {_view_name(name)}")
        self.plan.devices[name] = _device(name, ROLE_CLASSES[role], section)
        self.supplied[address].append(name)
        added = [
            {"element": element, "device": name} | ({} if ratio == 1.0 else {"factor": ratio})
            for element in self.claim(positions, name)
        ]
        records += [w for w in self.plan.wiring if paired is not None and w["address"] == paired]
        for record in records:
            if "element" in record:
                rest = {key: record.pop(key) for key in ("element", "engine", "calibration")}
                record["slices"] = [{"element": rest.pop("element")}]
                record |= rest
            for piece in record["slices"]:
                piece.setdefault("device", first)
            record["slices"] += [dict(piece) for piece in added]
        self.count(f"{role} magnets")

    def calibration(
        self, name: str, model: Mapping[str, Any], model_type: str, scale: float
    ) -> dict[str, Any] | None:
        """The facility calibration of a magnet model, or ``None`` after reporting why not.

        A table carries its inverse, the same points the other way round,
        which the engine starts the setpoint from.
        """
        if model_type == IDENTITY_MODEL:
            return {"curve": {"linear": {"gain": 1.0 / scale, "offset": 0.0}}}
        factor = _float(model.get("calibration_factor"), 1.0)
        offset = _float(model.get("calibration_offset"), 0.0)
        if model.get("curve") is None:
            if factor == 0.0:
                self.miss(name, CURVE_MODEL, "calibration_factor 0")
                return None
            gain = factor / (scale * self.brho)
            return {"curve": {"linear": {"gain": gain, "offset": -offset * gain}}}
        points = self.read.curves.get(name)
        if points is None:
            reason = self.read.unread_curves.get(name, "the curve could not be read")
            self.miss(name, CURVE_MODEL, f"curve: {reason}")
            return None
        grid = [x for x, _ in points]
        values = [(y * factor + offset) / (scale * self.brho) for _, y in points]
        if len(points) < 2 or not (_monotone(grid) and _monotone(values)):
            self.miss(name, CURVE_MODEL, "curve is not strictly monotone")
            return None
        return {
            "curve": {"table": {"grid": grid, "values": values}},
            "inverse": {"table": {"grid": values, "values": grid}},
        }

    def bpm(self, name: str, section: dict[str, Any]) -> None:
        self.extra_keys(
            name, section, {*_ELEMENT_KEYS, "x_pos", "y_pos", "x_offset", "y_offset", "tilt"}
        )
        stated = [key for key in ("x_offset", "y_offset", "tilt") if section.get(key) is not None]
        planes: dict[str, Reference] = {}
        for plane in ("x", "y"):
            text = section.get(f"{plane}_pos")
            if text is None:
                continue
            reference = parse_reference(text)
            if reference is None:
                self.miss(name, UNSUPPORTED, f"channel reference {text!r} follows no form")
                return
            if reference.index is not None:
                self.miss(name, WAVEFORM_INDEX, f"{reference.address}@{reference.index}")
                return
            planes[plane] = reference
        if not planes:
            self.miss(name, UNSUPPORTED, "no position channel")
            return
        positions = self.located(name)
        if positions is None:
            return
        if len(positions) != 1:
            self.miss(name, UNSUPPORTED, f"reads {len(positions)} lattice elements, not one")
            return
        if stated:
            self.miss(name, BPM_OFFSET, f"{', '.join(stated)} not carried")
        if _view_name(name) != name:
            self.miss(name, VIEW_NAME, f"the view names it {_view_name(name)}")
        self.plan.devices[name] = _device(name, BPM_CLASS, section)
        (element,) = self.claim(positions, name)
        for plane, reference in planes.items():
            address, _, unit, _ = self.resolve(reference)
            self.channel(address, name, unit, setpoint=False)
            self.plan.wiring.append(
                {"address": address, "element": element, "engine": {"axis": plane}}
            )
        self.count("BPMs")

    def rf_plant(self, name: str, section: dict[str, Any]) -> None:
        self.extra_keys(name, section, {*_ELEMENT_KEYS, "masterclock", "transmitters"})
        if self.rf is not None:
            self.miss(name, UNSUPPORTED, "a second RF plant")
            return
        reference = parse_reference(section.get("masterclock"))
        if reference is None:
            self.miss(name, UNSUPPORTED, "no masterclock channel")
            return
        if reference.index is not None:
            self.miss(name, WAVEFORM_INDEX, f"{reference.address}@{reference.index}")
            return
        address, _, unit, entry = self.resolve(reference)
        factor = FREQUENCY_UNITS.get(unit or "Hz")
        if factor is None:
            self.miss(name, UNSUPPORTED, f"masterclock unit {unit} is no frequency unit")
            return
        cavities = [p for p, element in enumerate(self.read.elements) if element.cavity]
        if not cavities:
            self.miss(name, UNSUPPORTED, "the lattice holds no cavity")
            return
        for transmitter in section.get("transmitters") or []:
            label = transmitter.get("name") if isinstance(transmitter, dict) else None
            self.miss(f"{name}/{label or 'transmitter'}", RF_TRANSMITTER, "a transmitter")
        if name != VIEW_RF_PLANT:
            self.miss(name, VIEW_NAME, f"the view names the RF plant {VIEW_RF_PLANT}")
        self.rf = {"name": name, "address": address, "cavities": cavities}
        self.plan.devices[name] = _device(name, RF_CLASS, section)
        self.channel(address, name, unit, setpoint=True)
        self.plan.instruments["rf"] = address
        self.plan.wiring.append(
            {
                "address": address,
                "cavities": cavities,  # named once the cavities are claimed
                "engine": {"attribute": FREQUENCY},
                "calibration": {"curve": {"linear": {"gain": factor, "offset": 0.0}}},
            }
        )
        if entry is not None and (entry.low is not None or entry.high is not None):
            self.plan.bands[address] = (entry.low, entry.high)
        self.count("RF plants")

    def claim_cavities(self) -> None:
        """Name the RF plant's cavities, now that every device has claimed its elements."""
        names = [element.name for element in self.read.elements]
        for record in self.plan.wiring:
            cavities = record.pop("cavities", None)
            if cavities is None:
                continue
            claimed = []
            for n, position in enumerate(cavities, start=1):
                own = names[position]
                unique = names.count(own) == 1 and own not in self.plan.deck_names.values()
                name = own if unique else f"{self.rf['name'] if self.rf else 'RF'}_CAV_{n}"
                self.plan.deck_names.setdefault(position, name)
                claimed.append(self.plan.deck_names[position])
            record.update(self.where(claimed))
            # keep the record's key order: address, where, engine, calibration
            for key in ("engine", "calibration"):
                record[key] = record.pop(key)

    def tune_monitor(self, name: str, section: dict[str, Any]) -> None:
        self.extra_keys(name, section, {"type", "class", "name", "description", "tune_h", "tune_v"})
        if self.tune is not None:
            self.miss(name, UNSUPPORTED, "a second tune monitor")
            return
        planes = {}
        for plane, key in (("x", "tune_h"), ("y", "tune_v")):
            reference = parse_reference(section.get(key))
            if reference is None:
                self.miss(name, UNSUPPORTED, f"no {key} channel")
                return
            if reference.index is not None:
                self.miss(name, WAVEFORM_INDEX, f"{reference.address}@{reference.index}")
                return
            planes[plane] = self.resolve(reference)
        if name != VIEW_TUNE_MONITOR:
            self.miss(name, VIEW_NAME, f"the view names the tune monitor {VIEW_TUNE_MONITOR}")
        self.tune = {"name": name}
        self.plan.devices[name] = _device(name, TUNE_CLASS, section)
        for plane, (address, _, unit, _) in planes.items():
            self.channel(address, name, unit, setpoint=False)
            self.plan.wiring.append(
                {"address": address, "engine": {"attribute": TUNE, "axis": plane}}
            )
        self.plan.instruments["tune"] = planes["x"][0]
        self.count("tune monitors")

    def tool(self, name: str, section: dict[str, Any], kind: str) -> None:
        measured = TOOL_KINDS.get(kind)
        if measured is None:
            stated = " and its stated response matrix" if "response_matrix" in section else ""
            self.miss(name, MEASUREMENT_TOOL, f"{kind}{stated}: no measurement kind runs it")
            return
        self.tools.append((section, measured))

    # -- arrays, measurement and scope -------------------------------------

    def arrays(self) -> None:
        for array, reason in self.read.unresolved_arrays.items():
            self.miss(array, UNSUPPORTED, f"array members: {reason}")
        for array, members in self.read.arrays.items():
            written = [member for member in members if member in self.plan.devices]
            for member in members:
                if member not in self.plan.devices and member not in self.reported:
                    self.miss(array, UNSUPPORTED, f"member {member} names no element written")
            if not written:
                self.miss(array, UNSUPPORTED, "no member could be expressed")
                continue
            bodies = [m for m in written if self.plan.devices[m]["class"] == CFM_CLASS]
            if bodies:
                self.miss(
                    array,
                    VIEW_SCOPE,
                    f"the view's array holds a combined-function magnet's strengths and "
                    f"leaves out {_shown(bodies)}",
                )
            self.plan.groups[array] = {"id": array, "members": written}
            self.count("groups")

    def measurement(self) -> None:
        from osprey_facility.kinds import builtin_kinds

        declared = builtin_kinds()
        for section, kind in self.tools:
            name = str(section.get("name") or kind)
            declaration = declared[kind]
            keys = {*_ELEMENT_KEYS, *ARRAY_ROLES, *_TOOL_LINKS, *declaration.tool_keys}
            extra = sorted(set(section) - keys)
            if extra:
                self.miss(name, MEASUREMENT_TOOL, f"the view sets or drops {', '.join(extra)}")
            missing: list[str] = []
            found: dict[str, str] = {}
            for key, role in ARRAY_ROLES.items():
                array = section.get(key)
                if array is None:
                    continue
                if array in self.plan.groups:
                    found[role] = str(array)
                else:
                    missing.append(f"{role} array {array}")
            for member, requirement in declaration.members.items():
                if requirement == "optional":
                    continue
                if member not in found and member not in self.plan.instruments:
                    missing.append(member)
            if missing:
                self.miss(name, MEASUREMENT_TOOL, f"lacks {', '.join(dict.fromkeys(missing))}")
                continue
            if declaration.tool is not None and name != declaration.tool.name:
                self.miss(name, VIEW_NAME, f"the view names the tool {declaration.tool.name}")
            for role, array in found.items():
                held = self.plan.roles.setdefault(role, array)
                if held != array:
                    self.miss(
                        name, MEASUREMENT_TOOL, f"{role} array {array}; the file names {held}"
                    )
            for key in declaration.tool_keys:
                if section.get(key) is None:
                    continue
                value = _step(key, section[key])
                held_step = self.plan.steps.setdefault(key, value)
                if held_step != value:
                    self.miss(name, MEASUREMENT_TOOL, f"{key} {value}; the file states {held_step}")
            if kind not in self.plan.kinds:
                self.plan.kinds.append(kind)
            self.count("measurement tools")

    def scope(self) -> None:
        """Report each array the view does not keep as stated.

        The view writes one array per group, named after it and holding its
        members in ``(s, id)`` order; the array of a group a role names holds
        the role's members alone. So a member of another role is left out of
        a role's array, one group named as both corrector roles is two arrays
        beside its own, and members stated in another order are reordered.
        """
        bpms = [d for d, record in self.plan.devices.items() if record["class"] == BPM_CLASS]
        roles_of: dict[str, list[str]] = {}
        for role, group in self.plan.roles.items():
            roles_of.setdefault(group, []).append(role)
        played: dict[str, set[str]] = {device: {"bpm"} for device in bpms}
        for address, role in self.roles.items():
            for device in self.supplied[address]:
                played.setdefault(device, set()).add(role)
        for device, role in self.device_roles.items():
            played.setdefault(device, set()).add(role)
        for array, record in self.plan.groups.items():
            if _view_name(array) != array:
                self.miss(array, VIEW_NAME, f"the view names the array {_view_name(array)}")
            roles = roles_of.get(array)
            if roles is None:
                stated = list(dict.fromkeys(record["members"]))
                self.order(array, stated)
                continue
            if len(roles) > 1:
                named = f"named as {roles[0]} and {roles[1]}"
                if set(roles) == set(VIEW_PLANE_SUFFIXES):
                    arrays = " and ".join(f"{array}{VIEW_PLANE_SUFFIXES[role]}" for role in roles)
                    self.miss(array, VIEW_NAME, f"{named}; the view writes arrays {arrays}")
                else:
                    self.miss(array, UNSUPPORTED, f"{named}; a group plays one group role")
            members = list(dict.fromkeys(record["members"]))
            left_out = [m for m in members if not played.get(m, set()) & set(roles)]
            if left_out:
                self.miss(
                    array,
                    VIEW_SCOPE,
                    f"the {' and '.join(roles)} role's array leaves out {_shown(left_out)}",
                )
            for role in roles:
                if self.order(array, [m for m in members if role in played.get(m, set())]):
                    break

    def order(self, array: str, stated: list[str]) -> bool:
        """Report an array whose members are not stated along the lattice; whether it was."""
        along = sorted(stated, key=lambda m: (self.entrance(m), m))
        moved = next(((a, s) for a, s in zip(along, stated, strict=True) if a != s), None)
        if moved is not None:
            self.miss(
                array,
                VIEW_ORDER,
                f"the view lists its members along the lattice: {moved[0]} before {moved[1]}",
            )
        return moved is not None

    def entrance(self, device: str) -> float:
        """Where a located device starts along the deck, in metres."""
        if self.starts is None:
            self.starts = [0.0]
            for element in self.read.elements:
                self.starts.append(self.starts[-1] + element.length)
        return self.starts[min(self.read.positions[self.body_of.get(device, device)])]

    def rename_collisions(self) -> None:
        """Rename each element whose name a claimed element now carries."""
        taken = set(self.plan.deck_names.values())
        for position, element in enumerate(self.read.elements):
            if position not in self.plan.deck_names and element.name in taken:
                self.plan.deck_names[position] = f"{element.name}_{position}"

    def summarise(self) -> None:
        report = self.plan.report
        for what, count in self.counts.items():
            report.mapped.append(f"{what}: {count}")
        replaced = sorted(set(self.read.document) & _REPLACED_KEYS)
        if replaced:
            report.mapped.append(
                f"replaced by the deployment: {', '.join(replaced)} "
                "(the OSPREY control system serves every channel)"
            )
        report.mapped.append(
            f"lattice: {len(self.read.elements)} elements, energy from the configuration"
        )
        self.summarise_limits()
        setpoints = sum(1 for record in self.plan.channels.values() if record.get("role"))
        report.empty += [
            f"step limits: {setpoints} setpoints (pyAML states none)",
            "places: pyAML states none",
            "device classes: each device takes the shared class of its pyAML type; "
            "pyAML states no facility class",
        ]

    def summarise_limits(self) -> None:
        """Name each wired setpoint's limit: from the catalog's range, or left empty.

        A side the range does not state stays empty in the seeded record; no
        default fills it.
        """
        report = self.plan.report
        wired = {str(record["address"]) for record in self.plan.wiring}
        for address in sorted(wired & set(self.plan.channels)):
            if self.plan.channels[address].get("role") != "setpoint":
                continue
            sides = tuple(
                zip(("min", "max"), self.plan.bands.get(address, (None, None)), strict=True)
            )
            stated = [f"{side} {value:g}" for side, value in sides if value is not None]
            if stated:
                report.mapped.append(f"limit from the catalog range: {address} {', '.join(stated)}")
            missing = [side for side, value in sides if value is None]
            if missing:
                report.empty.append(
                    f"limit {' and '.join(missing)}: {address} (the catalog states no range)"
                )


def _device(name: str, klass: str, section: Mapping[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {"id": name, "class": klass}
    if isinstance(section.get("description"), str):
        record["description"] = section["description"]
    return record


def _curve_ratio(curve: Mapping[str, Any], reference: Mapping[str, Any]) -> float | None:
    """What ``curve`` is as a multiple of ``reference``, or ``None`` when it is none.

    Two linear curves are multiples when they are zero at the same hardware
    value, two tables when they share their grid and every value is the same
    multiple.
    """
    if "linear" in curve and "linear" in reference:
        ours, theirs = curve["linear"], reference["linear"]
        ratio = float(ours["gain"]) / float(theirs["gain"])
        if not math.isclose(
            float(ours["offset"]), ratio * float(theirs["offset"]), rel_tol=1e-9, abs_tol=1e-15
        ):
            return None
        return 1.0 if math.isclose(ratio, 1.0, rel_tol=1e-12) else ratio
    if "table" in curve and "table" in reference:
        ours, theirs = curve["table"], reference["table"]
        if list(ours["grid"]) != list(theirs["grid"]):
            return None
        pairs = [(a, b) for a, b in zip(ours["values"], theirs["values"], strict=True) if b]
        if not pairs or any(
            not b and a for a, b in zip(ours["values"], theirs["values"], strict=True)
        ):
            return None
        ratio = pairs[0][0] / pairs[0][1]
        if not all(math.isclose(a, ratio * b, rel_tol=1e-9) for a, b in pairs):
            return None
        return 1.0 if math.isclose(ratio, 1.0, rel_tol=1e-12) else ratio
    return None


def _shown(names: list[str]) -> str:
    """The first three of ``names``, with an ellipsis when there are more."""
    return ", ".join(names[:3]) + (", …" if len(names) > 3 else "")


def _interpolate(grid: list[float], values: list[float], at: float) -> float | None:
    """A strictly monotone table's value at ``at``; ``None`` outside its grid."""
    knots = sorted(zip(grid, values, strict=True))
    for (x0, y0), (x1, y1) in zip(knots, knots[1:], strict=False):
        if x0 <= at <= x1:
            return y0 + (y1 - y0) * (at - x0) / (x1 - x0)
    return None


def _monotone(points: list[float]) -> bool:
    steps = [b - a for a, b in zip(points, points[1:], strict=False)]
    return all(step > 0 for step in steps) or all(step < 0 for step in steps)


def _float(value: Any, default: float) -> float:
    if value is None:
        return default
    number = float(value)
    return number if math.isfinite(number) else default


def _step(key: str, value: Any) -> float | int:
    from osprey_facility.layers.mml.seed import TUNING

    return int(value) if isinstance(TUNING.get(key), int) else float(value)
