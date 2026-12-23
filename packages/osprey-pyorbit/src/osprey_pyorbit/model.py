"""The LUME model the ``pyorbit`` engine serves: one tracked path, written by address.

:func:`build_model` prepares the settings, builds the lattice -- which tracks
the design bunch on the deck's values -- and makes a
:class:`~osprey_pyorbit.tracking.Tracker` for it. Every wiring record becomes
one variable named by its ``address``:

* a setpoint (a cavity ``amp`` or ``phase``, a quadrupole's or a corrector's
  ``field``) is a writable scalar; a write maps its hardware value to physics
  through the record's calibration curve and sets the lattice element:
  ``RF_Cavity.setAmp`` on the deck's ``rfcavity@amp`` scale,
  ``RF_Cavity.setPhase`` in radians of the degrees written, ``dB/dr`` in T/m
  for a quadrupole and ``B`` in T for a corrector;
* a readback of the same attributes reads the physics value the lattice holds
  for its element -- the setpoint's that drives it, else the deck's design --
  mapped to hardware through its own calibration;
* a monitor reads its BPM's ``x`` or ``y`` centroid in m, or its arrival
  ``phase`` in degrees, mapped to hardware through its calibration;
* a monitor of ``axis: phase_advance`` reads, in degrees, the arrival phase
  of its BPM before the wrap less that of the upstream neighbour BPM on the
  path -- the phase advance between them, the quantity acceptance judges.
  It is NaN, whatever the calibration, when the BPM is the path's first,
  when the neighbour is wired by no monitor, when the two read at different
  frequencies or either has no frequency, and when either has no reading.
  Like every monitor it is re-read after each track, and a write's
  re-track keeps the readings upstream of it;
* an output reads a waveform along the path: the kinetic ``energy`` in MeV,
  or the rms ``size`` in m in ``x``, ``y`` or ``z``. A waveform of declared
  shape ``[n]`` samples the path at ``n`` evenly spaced deck-s points from
  the path's start to its end, interpolated linearly between the tracked
  node exits (held at the first and last exit beyond them). The ``s`` output
  of shape ``[n]`` reads those ``n`` deck-s points themselves, in m, so a
  waveform is drawn against the abscissa it was sampled on.

Start state. Each setpoint starts at the deck's design value, or at the
hardware value ``active`` names for it; an ``active`` value is applied after
the design track, as a deviation from the design, and the beam re-tracked
from the earliest element it changes. A start state whose beam has no solve
raises :class:`~osprey_pyorbit.engine.BeamSolveError`.

Writes. One ``set`` applies every value it carries and re-tracks once, from
the earliest element any of them changes. A write whose beam has no solve
restores the lattice values and the model's own values to what they were and
raises the :class:`~osprey_pyorbit.engine.BeamSolveError` naming the cause;
the tracker keeps the records of the last track that succeeded, so every
output still reads what it read before the write.

The rigidity behind a kick is PyORBIT3's own, from the bunch's particle mass
and charge in the settings; the model computes none.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from lume.model import LUMEModel
from lume.variables import NDVariable, ScalarVariable, Variable

from osprey_connectors.simulation.engines import (
    Calibration,
    curve_from_record,
    field,
    to_hardware,
    to_physics,
)
from osprey_facility.wiring_records import one_input_channels
from osprey_pyorbit.deck import BPM, QUADRUPOLE, Deck, read_deck
from osprey_pyorbit.engine import (
    _S_OUTPUT,
    CAVITY_ATTRIBUTES,
    Prepared,
    _design,
    _lookup,
    _s_grid,
    _stop,
    describe_channel,
    prepare,
    start_values,
)
from osprey_pyorbit.lattice import build_lattice
from osprey_pyorbit.tracking import Exit, Tracker

__all__ = ["PyOrbitModel", "build_model"]

#: The lattice parameter a magnet's ``field`` sets: a quadrupole's gradient,
#: else a corrector's field.
_GRADIENT = "dB/dr"
_KICK_FIELD = "B"

#: The monitor axis that reads the phase advance from the upstream neighbour BPM.
_PHASE_ADVANCE = "phase_advance"

#: The exit value each whole-path output reads, by attribute and axis.
_OUTPUT_VALUES = {
    ("energy", None): lambda e: e.energy_mev,
    ("size", "x"): lambda e: e.size_x,
    ("size", "y"): lambda e: e.size_y,
    ("size", "z"): lambda e: e.size_z,
}


@dataclass(frozen=True)
class _Knob:
    """One lattice value a setpoint drives: an element and its parameter."""

    element: str
    parameter: str


@dataclass(frozen=True)
class _Scalar:
    """A setpoint, readback or monitor: what it names and its calibration.

    ``upstream`` is, for a phase-advance monitor, the BPM its advance is
    measured from; ``None`` when the advance has no such BPM and reads NaN.
    """

    address: str
    role: str
    element: str
    knob: _Knob | None
    axis: str | None
    curve: Calibration | None
    inverse: Calibration | None
    upstream: str | None = None


@dataclass(frozen=True)
class _Waveform:
    """A whole-path output and the deck-s grid it is sampled on."""

    address: str
    attribute: str
    axis: str | None
    grid: np.ndarray


class PyOrbitModel(LUMEModel):
    """A tracked path served by wiring address.

    Args:
        tracker: The tracker of the model's lattice, its first track done.
        scalars: Every setpoint, readback and monitor, by address.
        waveforms: Every whole-path output, by address.
        values: Each setpoint's start value in hardware units.
        physics: Each knob's start physics value, as the lattice holds it.
        variables: Every variable, by address.
    """

    def __init__(
        self,
        *,
        tracker: Tracker,
        scalars: Mapping[str, _Scalar],
        waveforms: Mapping[str, _Waveform],
        values: Mapping[str, float],
        physics: Mapping[_Knob, float],
        variables: Mapping[str, Variable],
    ) -> None:
        self._tracker = tracker
        self._scalars = dict(scalars)
        self._waveforms = dict(waveforms)
        self._start_values = dict(values)
        self._start_physics = dict(physics)
        self._values = dict(values)
        self._physics = dict(physics)
        self._variables = dict(variables)

    @property
    def tracker(self) -> Tracker:
        """The tracker whose records the model reads."""
        return self._tracker

    @property
    def supported_variables(self) -> dict[str, Variable]:
        """Every wired channel, by address."""
        return self._variables

    def reset(self) -> None:
        """Every setpoint back to its start value, the beam re-tracked."""
        self._apply(dict(self._start_values), dict(self._start_physics))

    def hold(self, values: Mapping[str, float]) -> None:
        """Write *values* and make the state they give the one :meth:`reset` returns to.

        Raises:
            BeamSolveError: the beam has no solve with them; nothing changes.
        """
        self.set(dict(values))
        self._start_values = dict(self._values)
        self._start_physics = dict(self._physics)

    def _set(self, values: dict[str, Any]) -> None:
        new_values = dict(self._values)
        new_physics = dict(self._physics)
        for name, value in values.items():
            scalar = self._scalars[name]
            hardware = float(value)
            new_values[name] = hardware
            new_physics[scalar.knob] = to_physics(scalar.curve, hardware)  # type: ignore[index]
        self._apply(new_values, new_physics)

    def _apply(self, values: dict[str, float], physics: dict[_Knob, float]) -> None:
        """Set every changed knob and re-track once; on any failure put it all back."""
        changed = [knob for knob, value in physics.items() if self._physics.get(knob) != value]
        before_values, before_physics = self._values, self._physics
        if not changed:
            self._values = values
            return
        tracker = self._tracker
        try:
            for knob in changed:
                _write(tracker.lattice, knob, physics[knob])
            tracker.retrack(min(tracker.index_of(knob.element) for knob in changed))
        except BaseException:
            for knob in changed:
                _write(tracker.lattice, knob, before_physics[knob])
            self._values, self._physics = before_values, before_physics
            raise
        self._values, self._physics = values, physics

    def _get(self, names: list[str]) -> dict[str, Any]:
        return {name: self._read(name) for name in names}

    def _read(self, name: str) -> Any:
        if name in self._waveforms:
            return self._waveform(self._waveforms[name])
        scalar = self._scalars[name]
        if scalar.role == "setpoint":
            return self._values[name]
        if scalar.role == "readback":
            physics = self._physics[scalar.knob]  # type: ignore[index]
        elif scalar.axis == _PHASE_ADVANCE:
            physics = self._advance(scalar)
            if math.isnan(physics):
                return math.nan
        else:
            reading = self._tracker.bpms[scalar.element]
            physics = {"x": reading.x, "y": reading.y}.get(scalar.axis or "", reading.phase_deg)
        return to_hardware(scalar.curve, scalar.inverse, physics)

    def _advance(self, scalar: _Scalar) -> float:
        """The unwrapped phase advance from the scalar's upstream BPM, else NaN."""
        if scalar.upstream is None:
            return math.nan
        readings = self._tracker.bpms
        here, there = readings.get(scalar.element), readings.get(scalar.upstream)
        if here is None or there is None:
            return math.nan
        return here.phase_unwrapped_deg - there.phase_unwrapped_deg

    def _waveform(self, waveform: _Waveform) -> np.ndarray:
        if waveform.attribute == _S_OUTPUT:
            return waveform.grid.copy()
        exits: tuple[Exit, ...] = self._tracker.exits
        value = _OUTPUT_VALUES[(waveform.attribute, waveform.axis)]
        s = np.array([e.s for e in exits], dtype=np.float64)
        y = np.array([value(e) for e in exits], dtype=np.float64)
        return np.asarray(np.interp(waveform.grid, s, y), dtype=np.float64)


def build_model(
    model: str,
    wiring: Iterable[Any],
    deck: Any,
    settings: Any,
    active: Mapping[str, Any] | None = None,
) -> PyOrbitModel:
    """Build the model serving one model's wiring over its deck path.

    Args:
        model: The model's name, which a refusal names.
        wiring: The model's wiring records.
        deck: The ``.xdxf`` deck, or the deck read from it.
        settings: The model's settings, ``{pyorbit: {...}}``.
        active: Setpoint addresses mapped to the hardware value each starts at.

    Returns:
        The model, its beam tracked with every ``active`` value applied.

    Raises:
        ValueError: an ``active`` key that names no setpoint of the wiring,
            or a record :func:`~osprey_pyorbit.engine.describe` refuses.
        FacilityBuildError: ``engine-invalid`` for anything
            :func:`~osprey_pyorbit.engine.prepare` or
            :func:`~osprey_pyorbit.engine.start_values` refuses, an element
            the path does not hold, or an output whose shape is not one
            positive length.
        BeamSolveError: the start state's beam has no solve.
    """
    path = deck.path if isinstance(deck, Deck) else deck
    records = one_input_channels(wiring, engine="pyorbit")
    loaded = read_deck(path)
    prepared = prepare(path, settings, model=model)
    value_types = {
        str(field(r, "address")): str(field(r, "value_type") or "float") for r in records
    }
    shapes = {
        str(field(r, "address")): tuple(field(r, "shape") or ())
        for r in records
        if field(r, "shape") is not None
    }
    hardware_starts = start_values(path, wiring, settings, value_types=value_types, shapes=shapes)

    scalars: dict[str, _Scalar] = {}
    waveforms: dict[str, _Waveform] = {}
    variables: dict[str, Variable] = {}
    design: dict[_Knob, float] = {}
    for record in records:
        address = str(field(record, "address"))
        record_id = str(field(record, "id") or address)
        role = describe_channel(record)["engine_role"]
        block = field(record, "engine")
        attribute, axis = field(block, "attribute"), field(block, "axis")
        unit = field(record, "unit")
        if role == "output":
            shape = shapes.get(address, ())
            if len(shape) != 1 or int(shape[0]) < 1:
                raise _stop(
                    loaded.path,
                    record_id,
                    "wiring",
                    f"{address} declares shape {list(shape)}; a whole-path output is one"
                    " sampled length",
                    "declare the waveform's shape as [n] with n of at least 1",
                )
            length = int(shape[0])
            grid = _s_grid(prepared, length)
            waveforms[address] = _Waveform(address, str(attribute), axis, grid)
            variables[address] = NDVariable(
                name=address, shape=(length,), read_only=True, unit=unit
            )
            continue
        calibration = field(record, "calibration")
        element = str(field(record, "element"))
        knob = None
        if role in ("setpoint", "readback"):
            knob = _knob(loaded, record_id, element, str(attribute))
            design.setdefault(knob, _design(loaded, record, record_id))
        scalars[address] = _Scalar(
            address=address,
            role=role,
            element=element,
            knob=knob,
            axis=axis,
            curve=curve_from_record(field(calibration, "curve")),
            inverse=curve_from_record(field(calibration, "inverse")),
        )
        options: dict[str, Any] = {"unit": unit}
        value_range = field(record, "value_range")
        if role == "setpoint" and value_range is not None:
            options["value_range"] = tuple(float(v) for v in value_range)
        variables[address] = ScalarVariable(name=address, read_only=role != "setpoint", **options)

    active = dict(active or {})
    setpoints = {name for name, scalar in scalars.items() if scalar.role == "setpoint"}
    unknown = sorted(str(name) for name in set(active) - setpoints)
    if unknown:
        raise ValueError(
            f"active names {', '.join(unknown)}, which no setpoint of model {model} is"
        )

    lattice = build_lattice(loaded, prepared)
    bpms = {
        element.id: float(element.frequency or 0.0)
        for element in sorted(loaded.resolve_path(prepared.path), key=lambda e: not e.frequency)
        if element.kind == BPM
    }
    tracker = Tracker(lattice, prepared, bpms)
    _check_on_path(loaded, prepared, tracker, scalars.values())
    scalars = _with_upstream(loaded, prepared, bpms, scalars)

    values: dict[str, float] = {}
    for address, scalar in scalars.items():
        if scalar.role == "setpoint":
            values[address] = float(hardware_starts[address])  # type: ignore[arg-type]
    built = PyOrbitModel(
        tracker=tracker,
        scalars=scalars,
        waveforms=waveforms,
        values=values,
        physics=design,
        variables=variables,
    )
    if active:
        built.hold({name: float(value) for name, value in active.items()})
    return built


def _knob(loaded: Deck, record_id: str, element: str, attribute: str) -> _Knob:
    if attribute in CAVITY_ATTRIBUTES:
        return _Knob(element, attribute)
    found = _lookup(loaded, element, record_id, "wiring")
    kind = getattr(found, "kind", None)
    return _Knob(element, _GRADIENT if kind == QUADRUPOLE else _KICK_FIELD)


def _check_on_path(
    loaded: Deck, prepared: Prepared, tracker: Tracker, scalars: Iterable[_Scalar]
) -> None:
    for scalar in scalars:
        if scalar.role == "monitor":
            held = scalar.element in tracker.bpms
        else:
            try:
                tracker.index_of(scalar.element)
                held = True
            except KeyError:
                held = False
        if not held:
            raise _stop(
                loaded.path,
                scalar.address,
                "wiring",
                f"element {scalar.element} is not on the model's path {prepared.path}",
                f"name an element on the path, or track a path that holds {scalar.element}",
            )


def _with_upstream(
    loaded: Deck, prepared: Prepared, frequencies: Mapping[str, float], scalars: dict[str, _Scalar]
) -> dict[str, _Scalar]:
    """Give every phase-advance monitor the BPM its advance is measured from.

    That is the BPM just upstream of its own on the path, when a monitor wires
    it and both read at one non-zero frequency; otherwise there is none.
    """
    path = [e.id for e in sorted(loaded.resolve_path(prepared.path), key=lambda e: e.s)]
    order = [element for element in path if element in frequencies]
    wired = {scalar.element for scalar in scalars.values() if scalar.role == "monitor"}
    served = dict(scalars)
    for address, scalar in scalars.items():
        if scalar.role != "monitor" or scalar.axis != _PHASE_ADVANCE:
            continue
        position = order.index(scalar.element)
        upstream = order[position - 1] if position > 0 else None
        frequency = frequencies[scalar.element]
        if upstream not in wired or not frequency or frequencies[upstream] != frequency:
            upstream = None
        served[address] = replace(scalar, upstream=upstream)
    return served


def _write(lattice: Any, knob: _Knob, physics: float) -> None:
    """Set one lattice value to a physics value in the deck's units."""
    if knob.parameter == "amp":
        lattice.getRF_Cavity(knob.element).setAmp(physics)
    elif knob.parameter == "phase":
        lattice.getRF_Cavity(knob.element).setPhase(math.radians(physics))
    else:
        _node(lattice, knob.element).setParam(knob.parameter, physics)


def _node(lattice: Any, name: str) -> Any:
    """The lattice node of a deck id, at the top level or held by a magnet."""
    pending = list(lattice.getNodes())
    while pending:
        node = pending.pop(0)
        if node.getName() == name:
            return node
        pending.extend(node.getAllChildren())
    raise KeyError(f"the lattice holds no node named {name!r}")
