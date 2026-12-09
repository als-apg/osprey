"""What a wired channel's value does to the deck, one class per wiring shape.

``lume_pyat`` knows only native pyAT quantities: a
:class:`~lume_pyat.actions.PyATWritableScalarVariable` puts the number it is
handed onto the element attributes its bindings name, and the lattice-level
kind writes electron-volts. Everything that makes a number mean *what the
control system set* -- a magnet current, a cavity frequency, a millimetre of
orbit -- lives here, and every bit of it is read from the wiring record (its
``element`` or ``slices``, its engine block in pyAT's words, its
``calibration``) rather than from a family name:

* :class:`StrengthVariable` -- a hardware setpoint through the record's
  calibration onto one polynomial coefficient, in full on every slice of a
  split device.
* :class:`KickVariable` -- the same conversion onto ``KickAngle``, shared out
  over the slices by their weights.
* :class:`RFVariable` -- a cavity's frequency or time lag, written to every
  cavity the record names; :class:`RFVoltageVariable` -- its voltage, which
  the RF switch holds while it is off.
* :class:`MonitorVariable` -- a solved orbit reading on the record's
  ``axis``, in the hardware units the facility publishes it in.
* :class:`EnergyVariable` -- the deck energy (``attribute: energy``, no
  element), driven by the bend's own hardware setpoint through its curve.
* :class:`RFSwitchVariable` -- the ring's RF switch (``signal: rf_switch``,
  no element): zero sets every cavity's voltage to zero, anything else puts
  back the voltages the deck holds. :func:`rf_on` reads it as a boolean.
* :class:`TurnSetpointVariable` -- a turn-by-turn setting (``signal: arm``,
  ``pilot_tone``, ``stored``, ``pulsed_kick``, ``shot_turns``, or one of the injected beam's
  ``offset_<coordinate>`` and ``mismatch_<plane>``) that holds what is
  written and touches no element. :func:`pilot_tone_on` reads the tone as a boolean.
* :class:`TurnStateVariable` and :class:`TurnArrayVariable` -- a turn-by-turn
  ring's model state (``armed`` and the last shot's read-outs; ``turn_x``,
  ``turn_y``, ``turn_sum``), read-only, each reading the turn state its model binds it to.
* :class:`InputVariable` -- a written channel naming no element, holding
  what is written: an input of the setpoints that name it.

**A setpoint's value is the weighted sum of its inputs.** An input is a
written channel and a weight, a number or the address of another written
channel (:class:`WeightedInput`). The setpoint carries its inputs
(:attr:`CalibratedSetpoint.inputs`), holds no value of its own and converts
whatever value it is handed; the model that owns it adds the inputs up on
every write that touches one of them. One channel may feed several setpoints,
which is how the windings of a combined-function magnet share their supplies.

A wiring record lists its written channels under ``inputs``; the first, at
weight 1, is the quantity's own setpoint and each further entry adds to it
(:func:`weighted_inputs`). The setpoint built from
a record carries the address as its name, so the one variable is both the
written channel and the setpoint it feeds, and it serves what was written to
it. A setpoint named for none of its inputs is no channel: it is not written
by its name, it reads as its sum, and with more than one input nothing maps
its value back to a channel, so its calibration needs no inverse.

:func:`variable_from_wiring` picks the class from the engine block; the
engine's build constructs the RF switch itself, from the model's lattice.

Each slice share is one reading of the same arithmetic: a write puts the
physics value times the slice's weight on the element, and a read divides the
first slice's reading by the first weight. A supply feeding several magnets in
series is the third reading of it: every magnet converts the one current the
supply delivers through its own curve, the slice's ``curve`` where it states
one, and its weight is the split share and the polarity.

Two kinds sit beside them, bound to no channel and declared by the model
rather than by a wiring record. :class:`PyATWritableEnumVariable` is the enum
twin of :class:`~lume_pyat.actions.PyATWritableScalarVariable`: the same
binding and the same raw, unconverted read and write, whose value is checked
against a list of options instead of a range -- because a sign is not a range,
and nothing between its two values means a smaller sign.
:class:`PyATReadOnlyNDVariable` declares a quantity of the whole solved
lattice, which belongs to no one element and comes out as an array; it
declares the value and leaves computing it to the model that owns it.

**Beam rigidity is the coupling between them.** A calibration states its
physics value at the energy the deck was built for. A record the control
system scales with the rigidity (``energy_scaling: brho``) is worth
:func:`~osprey_connectors.simulation.engines.energy_factor` of that at any
other energy, so two writes have to agree: a setpoint write applies the factor
for the energy the lattice is at *now*, and an energy write rescales every
rigidity-scaled field already on the lattice. The lattice then ends in the
same state whichever order the two arrive in -- which is what the serving path
needs, because a client writes the two independently and nothing orders them.

**The lattice is the only record of that state.** No variable here retains the
hardware value it last wrote, and the energy rescale is a factor applied to
what an element already holds rather than a fresh conversion of a remembered
setpoint. So a batch the model rolls back leaves no stale copy behind to be
rescaled later, and repeated energy writes stay exact for the setpoint that is
actually on the machine.

**Back to hardware units is one rule.** The record's ``calibration.inverse``
when it states one, else the algebraic inverse of a ``linear`` curve
(:func:`~osprey_connectors.simulation.engines.to_hardware`). A ``table``
without an ``inverse``, or a linear gain of 0, has no way back, and a variable
built on one is refused at construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from lume.actions import ReadOnlyActionMixin, WritableActionMixin
from lume.variables import EnumVariable, NDVariable, ScalarVariable
from lume_pyat.actions import (
    ElementBinding,
    PyATLatticeScalarVariable,
    PyATReadOnlyScalarVariable,
    PyATWritableScalarVariable,
)
from lume_pyat.simulator import PyATSimulator
from pydantic import ConfigDict, Field, PrivateAttr, model_validator

from osprey.simulation.engines.pyat_errors import magnet_cal, multipole_error, supply_calibration
from osprey.simulation.engines.pyat_turn_settings import (
    ARMED_WORD,
    ARRAY_SIGNALS,
    ELEMENT_CHARGE,
    PULSED_KICK,
    RECORD_COUNT,
    SETTING_SIGNALS,
    SHOT_SIGNALS,
    SIGNALS,
    check_held,
    is_whole,
    kick_start,
    kick_words,
    switch_labels,
    switch_number,
    word_words,
)
from osprey_connectors.simulation.engines import (
    Calibration,
    check_inverse,
    curve_from_record,
    energy_factor,
    field,
    to_hardware,
    to_physics,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterable, Mapping

    import at
    from lume_pyat.actions import SnapshotTarget
    from lume_pyat.model import LUMEPyATModel

    from osprey.simulation.engines.pyat_turn_state import TurnState

#: pyAT holds the deck energy in electron-volts; the rigidity expression is in
#: GeV.
EV_PER_GEV: float = 1.0e9

#: The engine-block attribute of the deck energy: a property of the whole
#: deck, read and written with no element.
ENERGY_ATTRIBUTE = "energy"

#: The engine-block attributes a setpoint class writes other than a
#: strength's polynomial coefficient.
KICK_ATTRIBUTE = "KickAngle"
FREQUENCY_ATTRIBUTE = "Frequency"
VOLTAGE_ATTRIBUTE = "Voltage"
TIME_LAG_ATTRIBUTE = "TimeLag"

#: The cavity attribute the RF switch keeps a cavity's voltage in while the
#: cavity is off, and NaN while it is on. No pyAT pass method reads it.
HELD_VOLTAGE = "switch_held_voltage"

#: The engine-block signal of the ring's RF switch.
RF_SWITCH_SIGNAL = "rf_switch"

#: The engine-block signal of the ring's pilot tone.
PILOT_TONE_SIGNAL = "pilot_tone"

EnergyScaling = Literal["brho", "none"]


def _record_id(record: Any) -> str:
    """The name a refusal gives a record: its ``id``, else its ``address``."""
    return str(field(record, "id") or field(record, "address"))


def _curves(record: Any) -> tuple[Calibration | None, Calibration | None]:
    """A record's ``calibration.curve`` and ``calibration.inverse``."""
    calibration = field(record, "calibration")
    return (
        curve_from_record(field(calibration, "curve")),
        curve_from_record(field(calibration, "inverse")),
    )


def _energy_scaling(record: Any) -> EnergyScaling:
    """A record's ``calibration.energy_scaling``; ``none`` when it states none."""
    word = field(field(record, "calibration"), "energy_scaling") or "none"
    if word == "brho":
        return "brho"
    if word == "none":
        return "none"
    raise ValueError(f"wiring {_record_id(record)}: energy_scaling is {word!r}; use brho or none")


@dataclass(frozen=True)
class ReadbackCalibration:
    """The calibration of a readback that states another than its setpoint's.

    Attributes:
        curve: The readback's unit to physics, as the record states it at the
            deck energy.
        inverse: Physics back to the readback's unit, the record's
            ``calibration.inverse``; ``None`` where the record states none,
            and the way back is then the algebraic inverse of a linear
            ``curve``.
        energy_scaling: ``"brho"`` where the physics value the curve states
            moves with the beam rigidity, else ``"none"``. Always ``"none"``
            on a readback of a deck property.
    """

    curve: Calibration
    inverse: Calibration | None = None
    energy_scaling: EnergyScaling = "none"

    @classmethod
    def from_wiring(cls, record: Any) -> ReadbackCalibration | None:
        """A record's calibration; ``None`` for a record stating none.

        Raises:
            ValueError: the record states an unknown ``energy_scaling``.
        """
        curve, inverse = _curves(record)
        if curve is None:
            return None
        return cls(curve=curve, inverse=inverse, energy_scaling=_energy_scaling(record))


def _slice_curves(record: Any) -> tuple[Calibration | None, ...]:
    """Each slice's own ``curve``, aligned with the bindings; empty where none states one.

    Raises:
        ValueError: a slice states a curve that is neither ``linear`` nor
            ``table``.
    """
    slices = field(record, "slices") or ()
    curves: list[Calibration | None] = []
    for piece in slices:
        stated = field(piece, "curve")
        curve = curve_from_record(stated)
        if stated is not None and curve is None:
            raise ValueError(
                f"wiring {_record_id(record)}: slice {field(piece, 'element')} states a curve "
                "that is neither linear nor table"
            )
        curves.append(curve)
    if all(curve is None for curve in curves):
        return ()
    return tuple(curves)


def slice_factors(record: Any) -> tuple[float, ...]:
    """Each slice's own ``factor``, in slice order; 1 where a slice states none.

    A record naming ``element`` is one slice of factor 1.

    Raises:
        ValueError: a slice states a factor that is not a finite number above
            0. A factor states no sign: a magnet wound the other way is a
            negative ``weight``.
    """
    factors: list[float] = []
    for piece in field(record, "slices") or (None,):
        factor = field(piece, "factor")
        if factor is None:
            factors.append(1.0)
            continue
        if (
            isinstance(factor, bool)
            or not isinstance(factor, (int, float))
            or not math.isfinite(factor)
            or factor <= 0
        ):
            raise ValueError(
                f"wiring {_record_id(record)}: slice {field(piece, 'element')} states factor "
                f"{factor!r}; give a finite number above 0, 1 for a magnet as designed"
            )
        factors.append(float(factor))
    return tuple(factors)


def _element_bindings(record: Any) -> list[ElementBinding]:
    """One element binding per slice of a record, on its engine attribute.

    A record naming ``element`` is one slice of weight 1; a slice stating no
    weight weighs 1. A binding's weight is what the element takes of the
    record's value: the slice's ``weight`` times its ``factor``
    (:func:`slice_factors`). The first slice is the one a read comes from.
    """
    block = field(record, "engine")
    attribute = field(block, "attribute")
    if attribute is None:
        raise ValueError(f"wiring {_record_id(record)}: the engine block names no attribute")
    index = field(block, "index")
    slices = field(record, "slices")
    if slices:
        pieces = [(str(field(piece, "element")), field(piece, "weight")) for piece in slices]
    else:
        element = field(record, "element")
        if element is None:
            raise ValueError(f"wiring {_record_id(record)}: names no element and no slices")
        pieces = [(str(element), None)]
    return [
        ElementBinding(
            element_name=element,
            attribute=str(attribute),
            index=None if index is None else int(index),
            weight=(1.0 if weight is None else float(weight)) * factor,
        )
        for (element, weight), factor in zip(pieces, slice_factors(record), strict=True)
    ]


@dataclass(frozen=True)
class WeightedInput:
    """One input of a setpoint: a written channel and what its value is multiplied by.

    Attributes:
        address: The written channel whose value the input adds.
        weight: What the value is multiplied by: a number, or the address of
            a written channel whose value is the weight.
    """

    address: str
    weight: float | str = 1.0


def weighted_inputs(record: Any) -> tuple[WeightedInput, ...]:
    """The inputs a written channel entry states under ``inputs``; its own address when it states none.

    The entry is a written one of
    :func:`~osprey_connectors.simulation.engines.wired_channels`.

    Raises:
        ValueError: ``inputs`` is not a list, an entry names no address or
            one named before, or a weight is neither a finite number nor an
            address.
    """
    stated = field(record, "inputs")
    if stated is None:
        return (WeightedInput(address=str(field(record, "address"))),)
    if not isinstance(stated, (list, tuple)) or not stated:
        raise ValueError(f"wiring {_record_id(record)}: inputs is not a list of inputs")
    terms: list[WeightedInput] = []
    for entry in stated:
        address = field(entry, "address")
        if not isinstance(address, str) or not address:
            raise ValueError(f"wiring {_record_id(record)}: an input names no address")
        if any(term.address == address for term in terms):
            raise ValueError(f"wiring {_record_id(record)}: input {address} is named twice")
        weight = field(entry, "weight")
        if weight is None:
            weight = 1.0
        elif isinstance(weight, str) and weight:
            pass
        elif (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
        ):
            raise ValueError(
                f"wiring {_record_id(record)}: input {address} states weight {weight!r}; "
                "give a finite number or the address of a written record"
            )
        else:
            weight = float(weight)
        terms.append(WeightedInput(address=address, weight=weight))
    return tuple(terms)


def _scalar_fields(record: Any, overrides: Mapping[str, Any], *, writable: bool) -> dict[str, Any]:
    """The ``ScalarVariable`` fields a record states, under the caller's own.

    ``name`` is the record's address, ``unit`` its computed unit and, for a
    writable, ``default_value`` its computed default; a field the caller
    passes wins.
    """
    stated: dict[str, Any] = {"name": str(field(record, "address"))}
    unit = field(record, "unit")
    if unit is not None:
        stated["unit"] = str(unit)
    default = field(record, "default")
    if writable and default is not None:
        stated["default_value"] = float(default)
    return {**stated, **overrides}


class CalibratedSetpoint(PyATWritableScalarVariable):
    """A hardware setpoint written onto deck elements through a calibration.

    The shared half of the three writable kinds. What separates them is the
    attribute their bindings name; the conversion, the rigidity factor and the
    way back to hardware units are the same for all three.

    **What a slice weight means.** A write puts the setpoint's physics value
    times the slice's own weight on each bound element, and a read divides the
    first slice's reading by that first weight. A weight is therefore any
    finite non-zero number: one for a piece that carries the whole value,
    ``1/n`` for a piece that takes an equal share of a divisible one, and
    negative for a magnet wound the other way.

    **What a slice factor means.** A magnet that gives more or less than its
    design at the same setpoint states that as its slice's ``factor``, a
    finite number above 0. It multiplies what a write puts on the element
    beside the weight, and a read divides it out again. The deck states the
    design: the setpoint's start value is the first element's value over the
    first weight, the factor left out, and the built lattice holds that start
    value through every factor.

    **What a slice curve means.** A magnet a supply feeds in series converts
    the current the supply delivers through its own curve, which its slice
    states; a slice stating none converts through ``calibration``. The first
    slice states none: it is the one a read comes back from, through
    ``inverse``.

    Attributes:
        calibration: Hardware to physics, as the facility states it at the
            deck energy; ``None`` when the hardware value is the physics
            value.
        inverse: Physics back to hardware, the record's
            ``calibration.inverse``; ``None`` where the record states none,
            and the way back is then the algebraic inverse of a linear
            ``calibration``.
        energy_scaling: ``"brho"`` where the physics value moves with the beam
            rigidity, ``"none"`` where the control system's own conversion
            leaves it fixed.
        deck_energy_gev: The beam energy the calibration is stated at, which
            is the energy the deck is built for.
        slice_curves: Each binding's own hardware-to-physics conversion, in
            binding order, ``None`` for one converting through
            ``calibration``; empty when every binding does.
        inputs: The written channels the setpoint's value is the weighted
            sum of, at least one. A setpoint built with none is the channel
            of its own name at weight 1. The variable converts the value it
            is handed; the owning model hands it the sum.
        read_only: ``True`` for a setpoint that is no channel
            (:attr:`is_channel`), which is how it is built unless stated: a
            write names its inputs, never the setpoint.
        default_value: The start value of a setpoint that is a channel. A
            setpoint that is none states no value: it starts at the sum of
            its inputs' start values.
    """

    # A misspelled field is a mistake, not an extra to ignore: a dropped
    # `inverse=` would quietly serve the algebraic inverse instead of the
    # facility's own reverse path, and a dropped `energy_scaling=` would
    # uncouple a record from the energy knob.
    model_config = ConfigDict(extra="forbid")

    calibration: Calibration | None = None
    inverse: Calibration | None = None
    energy_scaling: EnergyScaling = "none"
    deck_energy_gev: float
    slice_curves: tuple[Calibration | None, ...] = ()
    inputs: tuple[WeightedInput, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _read_the_inputs(cls, data: Any) -> Any:
        """State the inputs of a setpoint built with none, and what follows from them."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if not data.get("inputs"):
            data["inputs"] = (WeightedInput(address=str(data.get("name"))),)
        # An entry is a WeightedInput, or the mapping a dump of one gives.
        addresses = {field(entry, "address") for entry in data["inputs"]}
        data.setdefault("read_only", data.get("name") not in addresses)
        return data

    @model_validator(mode="after")
    def _check_default_value(self) -> CalibratedSetpoint:
        """Require a channel's start value, and refuse one on a setpoint that is no channel.

        This takes the place of the check of the same name on the base class,
        which asks every writable for the value ``reset()`` writes back. A
        setpoint that is no channel is never written by its name, by
        ``reset()`` or by anything else.
        """
        if self.is_channel:
            if self.default_value is None:
                raise ValueError(
                    f"writable variable {self.name!r} needs a float default_value: "
                    "it is what reset() writes back to the lattice"
                )
            return self
        if self.default_value is not None:
            raise ValueError(
                f"{self.name}: states default_value {self.default_value!r} and is none of its "
                "inputs; its value is the sum of its inputs, so state none"
            )
        if not self.read_only:
            raise ValueError(
                f"{self.name}: states read_only False and is none of its inputs; "
                "a write names its inputs, so leave read_only out"
            )
        return self

    @model_validator(mode="after")
    def _require_a_way_back(self) -> CalibratedSetpoint:
        """Refuse a calibration with no way back to hardware units, where one is used."""
        if not self.mixed:
            check_inverse(self.calibration, self.inverse)
        return self

    @property
    def is_channel(self) -> bool:
        """Whether the setpoint is one of its own inputs: the written channel of its name."""
        return any(entry.address == self.name for entry in self.inputs)

    @property
    def mixed(self) -> bool:
        """Whether the value mixes several channels and is none of them.

        Nothing maps a mixed value back to one channel, so its calibration
        needs no inverse.
        """
        return len(self.inputs) > 1 and not self.is_channel

    @property
    def follows_its_own_channel(self) -> bool:
        """Whether the one input is the channel of the setpoint's name, at weight 1.

        What is written to the name is then the value, with nothing to add up.
        """
        return self.inputs == (WeightedInput(address=self.name),)

    @model_validator(mode="after")
    def _read_back_through_the_record(self) -> CalibratedSetpoint:
        """Refuse slice curves that do not line up with the bindings or convert the read."""
        if not self.slice_curves:
            return self
        if len(self.slice_curves) != len(self.bindings):
            raise ValueError(
                f"{self.name}: {len(self.slice_curves)} slice curves for "
                f"{len(self.bindings)} bindings"
            )
        if self.slice_curves[0] is not None:
            raise ValueError(
                f"{self.name}: the first slice converts through the record's calibration"
            )
        return self

    @classmethod
    def from_wiring(
        cls, record: Any, *, deck_energy_gev: float, **scalar_fields: Any
    ) -> CalibratedSetpoint:
        """Build the setpoint one wiring record describes.

        Args:
            record: The wiring record, read by key or by attribute: ``address``,
                ``element`` or ``slices`` (each ``element``, ``weight``,
                ``curve``), the
                engine block's ``attribute`` and ``index``, ``calibration``
                (``curve``, ``inverse``, ``energy_scaling``) and the computed
                ``default`` and ``unit``.
            deck_energy_gev: The energy the deck is built for.
            **scalar_fields: ``ScalarVariable`` fields, each winning over the
                one the record states.

        Returns:
            The variable, of the class this method is called on.

        Raises:
            ValueError: the record names no element, no slices or no engine
                attribute, states an unknown ``energy_scaling``, a slice
                states a curve of neither shape or the first slice states one,
                or its calibration has no way back to hardware units.
        """
        curve, inverse = _curves(record)
        return cls(
            bindings=_element_bindings(record),
            calibration=curve,
            inverse=inverse,
            energy_scaling=_energy_scaling(record),
            deck_energy_gev=deck_energy_gev,
            slice_curves=_slice_curves(record),
            inputs=weighted_inputs(record),
            **_scalar_fields(record, scalar_fields, writable=True),
        )

    def _set(self, simulator: PyATSimulator, value: float) -> None:
        """Convert ``value`` to physics and write it to every bound slice.

        The rigidity factor is taken from the energy the lattice is at when the
        write happens, not from the deck energy, so a setpoint written after
        an energy move lands where that move left the record. Every slice
        converts the one delivered value through its own curve; every element
        is checked before any is written, so a bad binding leaves the lattice
        untouched.

        A multipole error an element holds on the written coefficient
        (:func:`~osprey.simulation.engines.pyat_errors.multipole_error`) is
        added to what lands there, so a write moves the nominal strength and
        the error stays.

        Raises:
            AttributeError: an element has no such attribute.
        """
        delivered = self._delivered(simulator, value)
        factor = self._rigidity_factor(simulator)
        elements = [simulator.element(binding.element_name) for binding in self.bindings]
        for binding, element in zip(self.bindings, elements, strict=True):
            if not hasattr(element, binding.attribute):
                raise AttributeError(
                    f"element {binding.element_name!r} has no attribute "
                    f"{binding.attribute!r} to write"
                )
        curves = self.slice_curves or [None] * len(self.bindings)
        for binding, element, own in zip(self.bindings, elements, curves, strict=True):
            curve = self.calibration if own is None else own
            weighted = to_physics(curve, delivered) * factor * binding.weight
            if binding.index is None:
                self._put(element, binding.attribute, weighted)
            else:
                error = multipole_error(element, binding.attribute, binding.index)
                getattr(element, binding.attribute)[binding.index] = weighted + error

    def _put(self, element: Any, attribute: str, value: float) -> None:
        """Write a whole-attribute value onto one bound element."""
        setattr(element, attribute, value)

    def _held(self, element: Any, attribute: str) -> Any:
        """What one bound element holds on the attribute."""
        return getattr(element, attribute)

    def _get(self, simulator: PyATSimulator) -> float:
        """Return the hardware value the lattice is presently holding.

        The inverse of :meth:`_set`, to the precision the calibration's two
        directions share; the first element's multipole error on the
        coefficient is not the setpoint's, so it is taken off first.
        """
        first = self.bindings[0]
        element = simulator.element(first.element_name)
        held = self._held(element, first.attribute)
        if first.index is not None:
            held = held[first.index] - multipole_error(element, first.attribute, first.index)
        physics = float(held) / first.weight
        return self._hardware(physics / self._rigidity_factor(simulator))

    def readback(self, value: float) -> float:
        """What the control system reads back once ``value`` has been written.

        ``inverse(calibration(value))``: the setpoint's own physics value
        mapped back along the facility's reverse path. Both directions scale
        with the rigidity the same way, so the factors cancel and the readback
        is the same at every deck energy.

        Args:
            value: the hardware value written.

        Returns:
            The hardware value to serve on the readback address. With no
            ``inverse`` the way back is the calibration's own algebraic
            inverse, so this is ``value`` itself.
        """
        if self.inverse is None:
            return float(value)
        return self._hardware(to_physics(self.calibration, value))

    def readback_through(
        self, simulator: PyATSimulator, value: float, own: ReadbackCalibration
    ) -> float:
        """What a readback stating its own calibration reads once ``value`` is written.

        ``value`` goes forward through this setpoint's curve to the physics
        value, and back through the readback's own way to the readback's unit:
        :meth:`readback` with the readback's reverse path in place of the
        setpoint's. Where the two scale with the rigidity alike the factors
        cancel, as they do there; where only one does, the physics value is
        carried from the one's energy to the other's at the energy the lattice
        is at.

        Args:
            simulator: the simulator, read for the lattice's present energy
                only when the two calibrations scale differently.
            value: the hardware value written to this setpoint.
            own: the readback's calibration.

        Returns:
            The value to serve on the readback address, in the readback's unit.
        """
        physics = to_physics(self.calibration, value)
        if own.energy_scaling != self.energy_scaling:
            energy_gev = float(simulator.lattice.energy) / EV_PER_GEV
            factor = energy_factor(energy_gev, self.deck_energy_gev)
            physics = physics * factor if self.energy_scaling == "brho" else physics / factor
        return to_hardware(own.curve, own.inverse, physics)

    def rescale(self, elements: Mapping[str, Any], factor: float) -> None:
        """Multiply every bound field by ``factor``, at unchanged hardware value.

        What an energy write does to a rigidity-scaled record: the setpoint has
        not moved, so its physics value moves by the ratio of the two
        rigidities. The factor applies to whatever the element holds, which is
        what keeps a kick's slices sharing it in the same proportions and what
        makes successive energy writes exact for the setpoint on the machine.

        Args:
            elements: the deck's elements, keyed by ``FamName``.
            factor: ``brho(E_before) / brho(E_after)``.
        """
        for binding in self.bindings:
            element = elements[binding.element_name]
            held = getattr(element, binding.attribute)
            if binding.index is None:
                setattr(element, binding.attribute, held * factor)
            else:
                error = multipole_error(element, binding.attribute, binding.index)
                held[binding.index] = (held[binding.index] - error) * factor + error

    def _physics(self, simulator: PyATSimulator, value: float) -> float:
        """The physics value ``value`` is worth at the lattice's present energy.

        This setpoint's own supply calibration, held on its first bound
        element, acts on the commanded value first: a miscalibrated supply
        delivers a different hardware value, which the record's own
        calibration then converts. A setpoint whose element carries none
        delivers what was commanded.
        """
        delivered = self._delivered(simulator, value)
        return to_physics(self.calibration, delivered) * self._rigidity_factor(simulator)

    def _delivered(self, simulator: PyATSimulator, value: float) -> float:
        """The hardware value the supply delivers when ``value`` is commanded."""
        element = simulator.element(self.bindings[0].element_name)
        return magnet_cal(value, **supply_calibration(element, self.name))

    def _rigidity_factor(self, simulator: PyATSimulator) -> float:
        """What a rigidity-scaled value is worth at the lattice's present energy."""
        if self.energy_scaling != "brho":
            return 1.0
        energy_gev = float(simulator.lattice.energy) / EV_PER_GEV
        return energy_factor(energy_gev, self.deck_energy_gev)

    def _hardware(self, physics: float) -> float:
        """Map a deck-energy physics value back to hardware units."""
        return to_hardware(self.calibration, self.inverse, physics)


class StrengthVariable(CalibratedSetpoint):
    """One magnet setpoint, onto a polynomial coefficient of every slice.

    The slices of a strength are the pieces a split magnet is modelled as and
    the magnets a supply feeds in series. A split magnet's pieces each carry
    the whole strength, because the control system sets a strength rather than
    a strength to divide up; a series magnet converts the supply's current
    through its own curve, its weight carrying only its polarity.
    """


class KickVariable(CalibratedSetpoint):
    """One corrector setpoint, over the slices it is bound to.

    A kick *is* divisible: a corrector modelled as ``n`` pieces bends the beam
    by the sum of what its pieces do, so each piece takes ``1/n`` of the kick
    and reading the first slice back multiplies by ``n`` again, which is the
    value the control system reads. Where one supply bends several correctors
    in series, each converts the supply's current through its own curve and
    takes that share of it.
    """


class RFVariable(CalibratedSetpoint):
    """A cavity setpoint, written to every cavity the record names.

    ``Frequency`` and ``TimeLag`` are one setpoint over every cavity, each of
    them carrying the whole value: the cavities of one lattice run at one
    frequency, so the slices replicate it exactly as a split magnet's pieces
    replicate a strength.

    ``TimeLag`` is pyAT's: a length, in metres, by which the cavity's wave
    lags the reference particle. A facility that sets a phase states the
    conversion as the record's calibration -- one RF wavelength per 360
    degrees.
    """


def _held_voltage(cavity: Any) -> float:
    """The voltage the RF switch holds for ``cavity``; NaN while the cavity is on."""
    return float(getattr(cavity, HELD_VOLTAGE, math.nan))


class RFVoltageVariable(RFVariable):
    """The cavity voltage, shared over the cavities the record names.

    A voltage *is* divisible: the beam gains the sum of what the cavities
    give, so a setpoint that is the total over ``n`` cavities gives each slice
    its share as the slice's weight, exactly as a kick is shared.

    The RF switch owns the same attribute. While it holds a cavity off, the
    cavity's ``Voltage`` is zero and the commanded voltage sits in
    :data:`HELD_VOLTAGE`; a write then lands there and a read comes from
    there, so the setpoint reads what was commanded whatever the switch says,
    and switching on delivers the voltage last commanded.
    """

    def snapshot_targets(self, simulator: PyATSimulator) -> list[SnapshotTarget]:
        """The bound voltages, and the held voltage of every cavity a switch seeded."""
        targets = super().snapshot_targets(simulator)
        held = [
            (index, HELD_VOLTAGE)
            for index, _ in targets
            if index is not None and hasattr(simulator.lattice[index], HELD_VOLTAGE)
        ]
        return [*targets, *held]

    def _put(self, element: Any, attribute: str, value: float) -> None:
        on = math.isnan(_held_voltage(element))
        setattr(element, attribute if on else HELD_VOLTAGE, value)

    def _held(self, element: Any, attribute: str) -> Any:
        held = _held_voltage(element)
        return getattr(element, attribute) if math.isnan(held) else held


class MonitorVariable(PyATReadOnlyScalarVariable):
    """One transverse orbit reading, in the hardware units it is published in.

    The solved orbit is in metres -- pyAT's unit, and the physics unit of a
    position monitor -- and the record's calibration carries whatever factor
    turns that into the published unit. The reading goes back through the
    one rule: ``inverse`` when the record states it, else the algebraic
    inverse of a linear ``calibration``; never an identity on a table.

    Attributes:
        calibration: Hardware to physics; ``None`` when the published unit is
            metres.
        inverse: Physics back to hardware, or ``None`` where the record states
            none.
    """

    model_config = ConfigDict(extra="forbid")

    calibration: Calibration | None = None
    inverse: Calibration | None = None

    @model_validator(mode="after")
    def _require_a_way_back(self) -> MonitorVariable:
        """Refuse a calibration with no way back to hardware units."""
        check_inverse(self.calibration, self.inverse)
        return self

    @classmethod
    def from_wiring(cls, record: Any, **scalar_fields: Any) -> MonitorVariable:
        """Build the reading one wiring record describes.

        Args:
            record: The wiring record: ``address``, ``element`` (or the first
                of its ``slices``), the engine block's ``axis`` and
                ``calibration`` (``curve``, ``inverse``).
            **scalar_fields: ``ScalarVariable`` fields, each winning over the
                one the record states.

        Returns:
            The variable.

        Raises:
            ValueError: the record names no element or an axis other than
                ``x`` or ``y``, or its calibration has no way back to hardware
                units.
        """
        slices = field(record, "slices")
        element = field(slices[0], "element") if slices else field(record, "element")
        if element is None:
            raise ValueError(f"wiring {_record_id(record)}: names no monitor element")
        axis = field(field(record, "engine"), "axis")
        if axis not in ("x", "y"):
            raise ValueError(f"wiring {_record_id(record)}: axis is {axis!r}; use x or y")
        curve, inverse = _curves(record)
        return cls(
            element_name=str(element),
            axis=axis,
            calibration=curve,
            inverse=inverse,
            read_only=True,
            **_scalar_fields(record, scalar_fields, writable=False),
        )

    def _get(self, simulator: PyATSimulator) -> float:
        """Read this monitor's coordinate off the last solve, in hardware units.

        Raises:
            OrbitSolveError: no solve has succeeded yet.
            UnknownElementError: the bound element is not a monitor of this
                lattice.
        """
        return to_hardware(self.calibration, self.inverse, super()._get(simulator))


class EnergyVariable(PyATLatticeScalarVariable):
    """The deck energy, driven by the bending magnet's own hardware setpoint.

    ``E(I) = E_deck * curve(I) / curve(I_nom)``: the curve is the facility's
    own setpoint-to-energy curve, and the deck energy is what the lattice was
    built at, so the lattice sits at exactly its deck energy while the bend is
    at its nominal setpoint -- whatever the curve's absolute scale says. The
    ratio is what the curve is trusted for; its absolute value is not, because
    the deck and the control system need not agree on it.

    A write lands on the lattice energy and every cavity's, and then rescales
    every rigidity-scaled setpoint this knob has adopted through
    :meth:`couple`. That rescale runs in ``_after_write``, inside the model's
    batch, so the whole move -- energy and strengths together -- costs one
    orbit solve and rolls back as one.

    Attributes:
        calibration: The setpoint-to-energy curve.
        nominal: The bend's nominal hardware setpoint, at which the lattice is
            at its deck energy.
        deck_energy_gev: The energy the deck is built at.
    """

    model_config = ConfigDict(extra="forbid")

    calibration: Calibration
    nominal: float
    deck_energy_gev: float

    # The variables this knob rescales, and the lattice energy it is about to
    # move away from. Both are infrastructure rather than part of the
    # variable's declared shape: the first is a lattice-sized object graph that
    # has no business in a model_dump, the second lives only for the duration
    # of one write.
    _scaled: tuple[CalibratedSetpoint, ...] = PrivateAttr(default=())
    _energy_before_write: float | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _check_the_energy_reference(self) -> EnergyVariable:
        """Refuse a deck energy or a nominal that leaves ``E(I)`` undefined."""
        if not math.isfinite(self.deck_energy_gev) or self.deck_energy_gev <= 0.0:
            raise ValueError(
                f"the deck energy must be a positive number of GeV, got {self.deck_energy_gev}"
            )
        if to_physics(self.calibration, self.nominal) == 0.0:
            raise ValueError(
                f"the energy curve maps the nominal setpoint {self.nominal} to zero, "
                "which leaves every energy this knob writes undefined"
            )
        return self

    @classmethod
    def from_wiring(
        cls, record: Any, *, deck_energy_gev: float, **scalar_fields: Any
    ) -> EnergyVariable:
        """Build the energy knob one wiring record describes.

        Args:
            record: The wiring record: ``address``, the engine block's
                ``attribute: energy`` with no element, ``calibration.curve``
                and the computed ``default``, which is the nominal setpoint.
            deck_energy_gev: The energy the deck is built for.
            **scalar_fields: ``ScalarVariable`` fields, each winning over the
                one the record states.

        Returns:
            The variable.

        Raises:
            ValueError: the record states no curve or no default.
        """
        curve, _inverse = _curves(record)
        if curve is None:
            raise ValueError(f"wiring {_record_id(record)}: the energy knob states no curve")
        fields = _scalar_fields(record, scalar_fields, writable=True)
        nominal = field(record, "default")
        if nominal is None:
            nominal = fields.get("default_value")
        if nominal is None:
            raise ValueError(f"wiring {_record_id(record)}: the energy knob states no default")
        return cls(
            calibration=curve,
            nominal=float(nominal),
            deck_energy_gev=deck_energy_gev,
            **fields,
        )

    def couple(self, variables: Iterable[PyATWritableScalarVariable]) -> tuple[str, ...]:
        """Adopt the rigidity-scaled variables this knob rescales, and name them.

        Separate from construction because the energy knob is one record among
        a facility's thousands: nothing can hand a constructor the whole set
        while it is still being built. Call it once, before the model adopts
        the variables -- :meth:`snapshot_targets` reports what they touch, and
        the model reads that both when it validates the variable set and when
        it snapshots a batch.

        Args:
            variables: every writable of the model. The rigidity-scaled ones
                are selected here, so a caller hands over the whole set.

        Returns:
            The names adopted, in the order they were given.
        """
        self._scaled = tuple(
            variable
            for variable in variables
            if isinstance(variable, CalibratedSetpoint) and variable.energy_scaling == "brho"
        )
        return tuple(variable.name for variable in self._scaled)

    def snapshot_targets(self, simulator: PyATSimulator) -> list[SnapshotTarget]:
        """The lattice energy, every cavity's, and every field the rescale touches.

        The adopted variables' own targets, exactly as they declare them: a
        write of this knob reaches their elements too, and what the model does
        not know about it cannot roll back.
        """
        targets = super().snapshot_targets(simulator)
        for variable in self._scaled:
            targets.extend(variable.snapshot_targets(simulator))
        return targets

    def _set(self, simulator: PyATSimulator, value: float) -> None:
        """Write the beam energy that ``value`` on the bend implies.

        Raises:
            ValueError: the curve maps ``value`` to an energy that is not
                positive and finite. Nothing has been written.
        """
        energy_gev = self._energy_gev(value)
        if not math.isfinite(energy_gev) or energy_gev <= 0.0:
            raise ValueError(
                f"setpoint {value} maps to a beam energy of {energy_gev} GeV; "
                "a beam energy is positive and finite"
            )
        # Read before the write, for _after_write: it runs once the new energy
        # is on the lattice, by which time the energy it moved from is gone.
        self._energy_before_write = float(simulator.lattice.energy)
        super()._set(simulator, energy_gev * EV_PER_GEV)

    def _get(self, simulator: PyATSimulator) -> float:
        """Always raises: the lattice energy does not say what setpoint made it.

        The model serves a read of this knob from the value retained at its
        last write, which is the answer a client gets.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError(
            f"variable {self.name!r} drives the deck energy through the bend's curve; "
            "the setpoint behind the present energy is the value last written"
        )

    def _after_write(self, lattice: at.Lattice, _value: float) -> None:
        """Rescale every adopted setpoint to the energy just written.

        Args:
            lattice: the live lattice, already carrying the new energy.
            _value: the energy just written, in eV.
        """
        before = self._energy_before_write
        self._energy_before_write = None
        # The lattice's own number rather than the one just handed to it:
        # pyAT re-derives the energy it is given, and a setpoint written
        # afterwards takes its factor from what the lattice holds, so the
        # rescale has to use the same reading for the two paths to agree.
        after = float(lattice.energy)
        if before is None or before == after or not self._scaled:
            return
        factor = energy_factor(after / EV_PER_GEV, before / EV_PER_GEV)
        # One pass over the lattice, keyed by the name the bindings use. Every
        # bound name reaches exactly one element -- the model checks that when
        # it adopts the variables.
        elements = {element.FamName: element for element in lattice}
        for variable in self._scaled:
            variable.rescale(elements, factor)

    def readback_through(self, value: float, own: ReadbackCalibration) -> float:
        """What a readback stating its own calibration reads once ``value`` is written.

        ``value`` goes forward through this knob's curve, and that curve value
        goes back through the readback's own way to the readback's unit. It is
        the curve's own value, not the energy the lattice is put at: the two
        differ by the constant ``E_deck / curve(I_nom)`` wherever the curve's
        absolute scale and the deck disagree, and a facility states the
        readback's curve against the setpoint's curve, which it knows, not
        against the deck. So the reading follows the setpoint as the two
        curves say, whatever the deck's energy is, and no rigidity enters.

        Args:
            value: the hardware value written to this knob.
            own: the readback's calibration.

        Returns:
            The value to serve on the readback address, in the readback's unit.
        """
        return to_hardware(own.curve, own.inverse, to_physics(self.calibration, value))

    def _energy_gev(self, value: float) -> float:
        """The beam energy ``value`` on the bend implies, in GeV."""
        reference = to_physics(self.calibration, self.nominal)
        return self.deck_energy_gev * to_physics(self.calibration, value) / reference


class RFSwitchVariable(PyATLatticeScalarVariable):
    """The ring's RF switch: zero turns every cavity off, anything else on.

    Off moves every ``at.RFCavity``'s voltage into the cavity's
    :data:`HELD_VOLTAGE` and writes zero in its place; on moves it back, so
    off then on restores the voltages exactly however often either is
    repeated. A voltage setpoint written while the switch is off lands in the
    held attribute (:class:`RFVoltageVariable`), and on delivers it. The
    lattice carries the whole state: a cavity is off exactly while it holds a
    voltage there, which is why a voltage setpoint of zero is still on.

    It touches nothing but those two cavity attributes -- not the ring energy
    the lattice-level base writes -- and declares exactly those as its
    snapshot targets, so a batch the model rolls back puts them back too.

    Attributes:
        cavities: The index of every cavity in the lattice.
    """

    model_config = ConfigDict(extra="forbid")

    cavities: tuple[int, ...]

    @model_validator(mode="after")
    def _check_the_cavities(self) -> RFSwitchVariable:
        """Refuse a switch with no cavity to switch."""
        if not self.cavities:
            raise ValueError(f"RF switch {self.name!r}: the deck holds no RF cavities to switch")
        return self

    @classmethod
    def from_wiring(
        cls, record: Any, *, lattice: at.Lattice, **scalar_fields: Any
    ) -> RFSwitchVariable:
        """Build the RF switch one wiring record describes, over a model's lattice.

        Args:
            record: The wiring record: ``address``, the engine block's
                ``signal: rf_switch`` and no element, and the computed
                ``default`` -- on (``1``) when it states none.
            lattice: The model's own lattice, every cavity on. Each cavity
                is given its :data:`HELD_VOLTAGE` attribute, at NaN.
            **scalar_fields: ``ScalarVariable`` fields, each winning over the
                one the record states.

        Returns:
            The variable.

        Raises:
            ValueError: the lattice holds no RF cavity.
        """
        import at as pyat

        fields = _scalar_fields(record, scalar_fields, writable=True)
        fields.setdefault("default_value", SIGNALS[RF_SWITCH_SIGNAL])
        cavities = tuple(
            index for index, element in enumerate(lattice) if isinstance(element, pyat.RFCavity)
        )
        if not cavities:
            raise ValueError(
                f"wiring {_record_id(record)}: the RF switch needs RF cavities; the deck holds none"
            )
        for index in cavities:
            setattr(lattice[index], HELD_VOLTAGE, math.nan)
        return cls(cavities=cavities, **fields)

    def snapshot_targets(self, simulator: PyATSimulator) -> list[SnapshotTarget]:  # noqa: ARG002
        """Every cavity's voltage and held voltage, in ring order: all a write touches."""
        return [
            (index, attribute)
            for index in self.cavities
            for attribute in (VOLTAGE_ATTRIBUTE, HELD_VOLTAGE)
        ]

    def _set(self, simulator: PyATSimulator, value: float) -> None:
        """Hold every cavity's voltage and zero it for ``0``; else put it back."""
        ring = simulator.lattice
        on = value != 0.0
        for index in self.cavities:
            cavity = ring[index]
            held = _held_voltage(cavity)
            if on and not math.isnan(held):
                cavity.Voltage = held
                setattr(cavity, HELD_VOLTAGE, math.nan)
            elif not on and math.isnan(held):
                setattr(cavity, HELD_VOLTAGE, float(cavity.Voltage))
                cavity.Voltage = 0.0

    def _get(self, simulator: PyATSimulator) -> float:
        """``0.0`` when every cavity's voltage is held, else ``1.0``."""
        ring = simulator.lattice
        return (
            1.0 if any(math.isnan(_held_voltage(ring[index])) for index in self.cavities) else 0.0
        )


def rf_on(model: LUMEPyATModel) -> bool:
    """Whether a model's RF is on: its switch's value, or on when it has none.

    The value is the one the model serves for the switch -- the last written,
    the active scenario's or its default -- so it is the state a client sees.

    Args:
        model: A built pyat model.

    Returns:
        ``False`` only when the model has an RF switch that reads zero.
    """
    for name, variable in model.supported_variables.items():
        if isinstance(variable, RFSwitchVariable):
            return float(model.get([name])[name]) != 0.0
    return True


def variable_from_wiring(
    record: Any, *, deck_energy_gev: float, **scalar_fields: Any
) -> ScalarVariable | None:
    """Build the variable a wiring record's engine block describes.

    * ``axis`` and no ``attribute``: a :class:`MonitorVariable`;
    * ``attribute: energy`` and no element: the :class:`EnergyVariable`;
    * ``attribute: KickAngle``: a :class:`KickVariable`;
    * ``attribute: Frequency`` or ``TimeLag``: an :class:`RFVariable`;
    * ``attribute: Voltage``: an :class:`RFVoltageVariable`;
    * any other attribute on an element or slices: a :class:`StrengthVariable`.

    A record naming no element, no slices and no deck property (an optics
    output such as ``attribute: tune``) is not an element variable: the model
    serves it from its own solve, and ``None`` is returned.

    Args:
        record: The wiring record.
        deck_energy_gev: The energy the deck is built for.
        **scalar_fields: ``ScalarVariable`` fields, each winning over the one
            the record states.

    Returns:
        The variable, or ``None`` for a record that is not an element variable.

    Raises:
        ValueError: the record cannot be built (see each ``from_wiring``).
    """
    block = field(record, "engine")
    attribute = field(block, "attribute")
    has_element = field(record, "element") is not None or bool(field(record, "slices"))
    if attribute is None and field(block, "axis") is not None:
        return MonitorVariable.from_wiring(record, **scalar_fields)
    if not has_element:
        if attribute == ENERGY_ATTRIBUTE:
            return EnergyVariable.from_wiring(
                record, deck_energy_gev=deck_energy_gev, **scalar_fields
            )
        return None
    kind: type[CalibratedSetpoint] = StrengthVariable
    if attribute == KICK_ATTRIBUTE:
        kind = KickVariable
    elif attribute in (FREQUENCY_ATTRIBUTE, TIME_LAG_ATTRIBUTE):
        kind = RFVariable
    elif attribute == VOLTAGE_ATTRIBUTE:
        kind = RFVoltageVariable
    return kind.from_wiring(record, deck_energy_gev=deck_energy_gev, **scalar_fields)


class PyATWritableEnumVariable(WritableActionMixin[PyATSimulator], EnumVariable):
    """A settable discrete value bound to one attribute of one deck element.

    Binds, reads, writes and snapshots exactly as
    :class:`~lume_pyat.actions.PyATWritableScalarVariable` does, and takes the
    same single-element shorthand; only the validation differs, and that is
    inherited from ``EnumVariable``: a value not in ``options`` is refused by
    ``LUMEModel.set`` before any write, and a ``default_value`` not in
    ``options`` fails at definition.

    Options must be numeric. ``LUMEPyATModel`` retains every writable's
    default as ``float(default_value)``, so a non-numeric option could be
    declared but never booted.

    Attributes:
        bindings: The elements this variable drives, in order. At least one;
            the first is the one a read comes from. A weight scales what the
            element receives, exactly as it does for the scalar kind.
    """

    bindings: list[ElementBinding] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _expand_the_single_element_form(cls, data: Any) -> Any:
        """Turn ``element_name``/``attribute``/``index`` into one binding."""
        if not isinstance(data, dict) or "element_name" not in data:
            return data
        if "bindings" in data:
            raise ValueError(
                "give either bindings= or the single-element form "
                "(element_name=, attribute=, index=), not both"
            )
        data = dict(data)
        binding = {
            "element_name": data.pop("element_name"),
            "attribute": data.pop("attribute", None),
            "index": data.pop("index", None),
        }
        data["bindings"] = [ElementBinding.model_validate(binding)]
        return data

    @model_validator(mode="after")
    def _require_a_default_value(self) -> PyATWritableEnumVariable:
        """Reject a writable with no default, at definition time.

        ``reset()`` writes every writable's ``default_value`` back to the
        lattice, so a variable without one would push ``None`` there.
        """
        if self.default_value is None:
            raise ValueError(
                f"writable variable {self.name!r} needs a default_value: "
                "it is what reset() writes back to the lattice"
            )
        return self

    def snapshot_targets(self, simulator: PyATSimulator) -> list[SnapshotTarget]:
        """Every ``(element index, attribute)`` a write of this variable touches.

        Raises:
            UnknownElementError: a binding names an element the lattice does
                not have.
        """
        return [
            (simulator.element_index(binding.element_name), binding.attribute)
            for binding in self.bindings
        ]

    def _get(self, simulator: PyATSimulator) -> float:
        """Read the first binding's element, unconverted.

        Raises:
            UnknownElementError: the lattice has no such element.
        """
        first = self.bindings[0]
        value = getattr(simulator.element(first.element_name), first.attribute)
        if first.index is not None:
            value = value[first.index]
        return float(value) / first.weight

    def _set(self, simulator: PyATSimulator, value: Any) -> None:
        """Write ``value`` to every bound element, unconverted.

        Every element is checked before any is written, so a bad binding
        leaves the lattice untouched.

        Raises:
            UnknownElementError: the lattice has no such element.
            AttributeError: an element has no such attribute. pyAT elements
                accept arbitrary attribute assignment, so the write would
                otherwise land on a dead attribute and read back intact.
                Through ``LUMEPyATModel`` this cannot be reached: the model
                checks the same condition when it adopts the variable.
        """
        elements = [simulator.element(binding.element_name) for binding in self.bindings]
        for binding, element in zip(self.bindings, elements, strict=True):
            if not hasattr(element, binding.attribute):
                raise AttributeError(
                    f"element {binding.element_name!r} has no attribute "
                    f"{binding.attribute!r} to write"
                )
        for binding, element in zip(self.bindings, elements, strict=True):
            scaled = value * binding.weight
            if binding.index is None:
                setattr(element, binding.attribute, scaled)
            else:
                getattr(element, binding.attribute)[binding.index] = scaled


class PyATReadOnlyNDVariable(ReadOnlyActionMixin[PyATSimulator], NDVariable):
    """A read-only array derived from the whole solved lattice.

    Declares a name, a shape and a ``float64`` dtype, which
    ``LUMEModel.get`` checks every returned value against exactly, and
    nothing more. The value is computed by the model that declares the
    variable, never by the variable: what makes such a quantity affordable is
    *when* it is computed (on read, at most once per solve), and that is model
    state rather than variable state.

    Attributes:
        element_name: Always ``None``. No single element carries the value,
            so a model's per-element binding check has nothing to resolve.
    """

    element_name: None = None
    read_only: bool = True

    def _get(self, simulator: PyATSimulator) -> Any:
        """Refuse. The owning model computes the value, not the variable.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError(
            f"{self.name!r} is derived from the whole solved lattice; "
            "read it through the model that declares it"
        )


class TurnSetpointVariable(PyATLatticeScalarVariable):
    """A turn-by-turn setting that holds what is written.

    ``arm``, ``pilot_tone``, ``stored``, and what every shot reads: the
    injected beam's ``offset_<coordinate>`` and ``mismatch_<plane>``, a
    pulsed magnet's ``pulsed_kick``, and the turns it tracks, ``shot_turns``. An
    element's ``shot_fault`` and the
    ``delivery_delay`` are ones no machine has; each refuses a value
    :func:`~osprey.simulation.engines.pyat_turn_settings.check_held` does.

    An ``arm`` on a bool channel has the channel's labels. It takes a label, a
    boolean, 0 or 1, and reads a label; the model holds the number
    (:meth:`number`, :meth:`label`).

    It touches no element and no ring quantity -- no snapshot targets, a write
    that does nothing to the lattice -- so the model serves it from the value
    it retains, like any writable: the last written, the active scenario's or
    its default. It is a plain setting: restore and replay reach it through
    ``set``, and a ``set`` of an ``arm`` record never arms its monitor (only a
    client write does, through the shot handling).

    Attributes:
        signal: The engine block's signal.
        monitor: The element the record names -- a monitor, a pulsed
            kick's magnet, or whatever a shot fault holds for -- or ``None`` for a record of the whole ring.
        plane: A pulsed kick's plane, 0 for horizontal and 1 for vertical.
        scale: The radians one unit of a pulsed kick's record is worth.
        pulse: The share of a pulsed kick the bunch meets on each turn.
        labels: The labels of a bool channel, for 0 and 1; ``None`` on a
            float one.
    """

    model_config = ConfigDict(extra="forbid")

    signal: str
    monitor: str | None = None
    plane: int | None = None
    scale: float = 1.0
    pulse: tuple[float, ...] = (1.0,)
    labels: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def _check_the_signal(self) -> TurnSetpointVariable:
        """Refuse a signal that is not a held turn-by-turn setting."""
        if self.signal not in SETTING_SIGNALS - {RF_SWITCH_SIGNAL}:
            raise ValueError(f"{self.name!r}: signal {self.signal!r} is not a held setting")
        return self

    @classmethod
    def from_wiring(cls, record: Any, **scalar_fields: Any) -> TurnSetpointVariable:
        """Build the setting one wiring record describes.

        Args:
            record: The wiring record: ``address``, the engine block's
                ``signal``, the monitor ``element`` when it names one, and the
                computed ``default`` -- the signal's start value, or a
                pulsed kick's ``start``, when it states none.
            **scalar_fields: ``ScalarVariable`` fields, each winning over the
                one the record states.

        Returns:
            The variable.
        """
        fields = _scalar_fields(record, scalar_fields, writable=True)
        signal = str(field(field(record, "engine"), "signal"))
        element = field(record, "element")
        start = kick_start(record) if signal == PULSED_KICK else SIGNALS.get(signal, 0.0)
        fields.setdefault("default_value", start)
        if signal == PULSED_KICK:
            plane, scale, pulse = kick_words(record)
            fields.update(plane=plane, scale=scale, pulse=pulse)
        fields.setdefault("labels", switch_labels(record))
        return cls(signal=signal, monitor=None if element is None else str(element), **fields)

    def number(self, value: Any) -> float:
        """The number the model holds for a written ``value``.

        Raises:
            ValueError: ``value`` is none a bool channel takes.
        """
        return float(value) if self.labels is None else switch_number(value, self.labels)

    def label(self, number: float) -> str:
        """The label a bool channel reads while the model holds ``number``."""
        assert self.labels is not None
        return self.labels[int(number)]

    def validate_value(self, value: Any, config: Any = None) -> None:
        """Check a value; one of a bool channel by the number it stands for."""
        number = value if self.labels is None else self.number(value)
        check_held(self.signal, number)
        super().validate_value(number, config)

    def snapshot_targets(self, simulator: PyATSimulator) -> list[SnapshotTarget]:  # noqa: ARG002
        """Nothing: a write touches no lattice quantity."""
        return []

    def _set(self, simulator: PyATSimulator, value: float) -> None:
        """Do nothing to the lattice; the model retains the value."""

    def _get(self, simulator: PyATSimulator) -> float:
        """Refuse. The model serves the value it retains.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError(f"{self.name!r} holds what is written; read it from the model")


class InputVariable(PyATLatticeScalarVariable):
    """A written channel naming no element, holding what is written.

    It touches no element and no ring quantity; the model serves it from the
    value it retains, and adds it into every setpoint that names it as an
    input. It starts at its record's ``default``, 0 where the record states
    none.
    """

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_wiring(cls, record: Any, **scalar_fields: Any) -> InputVariable:
        """Build the input one wiring record describes.

        Args:
            record: The wiring record: ``address``, the computed ``unit`` and
                ``default``.
            **scalar_fields: ``ScalarVariable`` fields, each winning over the
                one the record states.
        """
        fields = _scalar_fields(record, scalar_fields, writable=True)
        fields.setdefault("default_value", 0.0)
        return cls(**fields)

    def snapshot_targets(self, simulator: PyATSimulator) -> list[SnapshotTarget]:  # noqa: ARG002
        """Nothing: a write touches no lattice quantity."""
        return []

    def _set(self, simulator: PyATSimulator, value: float) -> None:
        """Do nothing to the lattice; the model retains the value."""

    def _get(self, simulator: PyATSimulator) -> float:
        """Refuse. The model serves the value it retains.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError(f"{self.name!r} holds what is written; read it from the model")


#: The signals a :class:`TurnStateVariable` reads: a monitor's flag, status
#: word and record count, the shot read-outs and an element's charge.
_TurnStateSignal = Literal[
    "armed",
    "armed_word",
    "record_count",
    "turns_tracked",
    "turns_survived",
    "monitors_reached",
    "shot_status",
    "element_charge",
]


class TurnStateVariable(ReadOnlyActionMixin[PyATSimulator], ScalarVariable):
    """A scalar of a turn-by-turn ring's turn state: ``armed`` or what the last shot left.

    Model state, not a setting: it is read-only, so a write is refused and
    neither ``reset`` nor a restore touches it. It reads the turn state the
    model binds it to (:meth:`bind`) on every read, never a solve: ``armed``
    is ``1`` while its monitor is armed, and ``armed_word`` has its ``bit`` set
    in its ``background`` then; ``record_count`` is the number of shots the
    monitor recorded; ``element_charge`` is the charge the
    last shot brought to its element; each of the shot read-outs
    (:data:`~osprey.simulation.engines.pyat_turn_settings.SHOT_SIGNALS`) is
    the turn state's field of that name. It reads an int on an int channel and a
    float on a float one, for nothing after it converts between the two.

    Attributes:
        signal: The engine block's signal.
        monitor: The element the record names -- any for its charge, else a
            monitor; ``None`` for a shot read-out.
        whole: Whether the channel holds whole numbers.
        bit: The bit of a status word that is the armed flag.
        background: What the other bits of a status word read.
    """

    model_config = ConfigDict(extra="forbid")

    signal: _TurnStateSignal
    monitor: str | None = None
    whole: bool = False
    bit: int = 0
    background: int = 0
    read_only: bool = True

    _state: TurnState | None = PrivateAttr(default=None)

    def bind(self, state: TurnState) -> None:
        """Read ``state`` from now on."""
        self._state = state

    def _get(self, simulator: PyATSimulator) -> float:  # noqa: ARG002
        """The bound turn state's value.

        Raises:
            RuntimeError: no turn state is bound.
        """
        state = _bound(self.name, self._state)
        value: float
        if self.signal == ELEMENT_CHARGE:
            value = state.charges[str(self.monitor)]
        elif self.signal in SHOT_SIGNALS:
            value = getattr(state, self.signal)
        else:
            monitor = state.monitors[str(self.monitor)]
            if self.signal == RECORD_COUNT:
                value = monitor.records
            elif self.signal == ARMED_WORD:
                value = self.background | monitor.armed << self.bit
            else:
                value = monitor.armed
        return int(value) if self.whole else float(value)


class TurnArrayVariable(PyATReadOnlyNDVariable):
    """One monitor's turn array: ``turn_x``, ``turn_y`` or ``turn_sum``.

    ``trigger_sample + turns`` samples of ``float64``, read-only like
    :class:`TurnStateVariable`; a read returns a copy of the bound turn
    state's array, so a caller that edits it cannot alter the state.

    Attributes:
        signal: The engine block's signal.
        monitor: The monitor element.
    """

    signal: str
    monitor: str

    _state: TurnState | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _check_the_signal(self) -> TurnArrayVariable:
        """Refuse a signal that is not a turn array."""
        if self.signal not in ARRAY_SIGNALS:
            raise ValueError(f"{self.name!r}: signal {self.signal!r} is not a turn array")
        return self

    def bind(self, state: TurnState) -> None:
        """Read ``state`` from now on."""
        self._state = state

    def _get(self, simulator: PyATSimulator) -> Any:  # noqa: ARG002
        """A copy of the bound turn state's array.

        Raises:
            RuntimeError: no turn state is bound.
        """
        state = _bound(self.name, self._state)
        return state.monitors[self.monitor].array(self.signal).copy()


def _bound(name: str, state: TurnState | None) -> TurnState:
    """The turn state a variable reads, refusing an unbound one."""
    if state is None:
        raise RuntimeError(f"{name!r} is turn state; no turn-by-turn model has bound it")
    return state


def turn_variable_from_wiring(record: Any, *, samples: int, **scalar_fields: Any) -> Any:
    """Build the variable of one turn-by-turn record other than the RF switch.

    Args:
        record: The wiring record, its engine block naming a ``signal``.
        samples: The samples of one turn array: ``trigger_sample + turns``.
        **scalar_fields: ``ScalarVariable`` fields of a setting, each winning
            over the one the record states.

    Returns:
        A :class:`TurnSetpointVariable`, :class:`TurnStateVariable` or
        :class:`TurnArrayVariable`.

    Raises:
        ValueError: the signal is not a turn-by-turn signal, or a monitor
            signal or an element's charge names no element.
    """
    signal = str(field(field(record, "engine"), "signal"))
    address = str(field(record, "address"))
    element = field(record, "element")
    monitor = None if element is None else str(element)
    if signal in SETTING_SIGNALS and signal != RF_SWITCH_SIGNAL:
        return TurnSetpointVariable.from_wiring(record, **scalar_fields)
    if signal in ARRAY_SIGNALS:
        if monitor is None:
            raise ValueError(f"wiring {_record_id(record)}: signal {signal} names no monitor")
        return TurnArrayVariable(
            name=address,
            signal=signal,
            monitor=monitor,
            shape=(samples,),
            unit=field(record, "unit"),
        )
    if signal in SIGNALS and signal != RF_SWITCH_SIGNAL:
        if signal not in SHOT_SIGNALS and monitor is None:
            raise ValueError(f"wiring {_record_id(record)}: signal {signal} names no element")
        bit, background = word_words(record) if signal == ARMED_WORD else (0, 0)
        return TurnStateVariable(
            name=address,
            signal=cast("_TurnStateSignal", signal),
            monitor=monitor,
            whole=is_whole(record),
            bit=bit,
            background=background,
            unit=field(record, "unit"),
        )
    raise ValueError(f"wiring {_record_id(record)}: {signal!r} is not a turn-by-turn signal")


def pilot_tone_on(model: LUMEPyATModel) -> bool:
    """Whether a model's pilot tone is on: its record's value, or off when it has none.

    Args:
        model: A built pyat model.

    Returns:
        ``True`` only when the model has a pilot-tone record that reads
        non-zero.
    """
    for name, variable in model.supported_variables.items():
        if isinstance(variable, TurnSetpointVariable) and variable.signal == PILOT_TONE_SIGNAL:
            return float(model.get([name])[name]) != 0.0
    return False


__all__ = [
    "ENERGY_ATTRIBUTE",
    "EV_PER_GEV",
    "CalibratedSetpoint",
    "EnergyVariable",
    "InputVariable",
    "KickVariable",
    "MonitorVariable",
    "PILOT_TONE_SIGNAL",
    "PyATReadOnlyNDVariable",
    "PyATWritableEnumVariable",
    "RFSwitchVariable",
    "RFVariable",
    "RFVoltageVariable",
    "RF_SWITCH_SIGNAL",
    "ReadbackCalibration",
    "StrengthVariable",
    "TurnArrayVariable",
    "TurnSetpointVariable",
    "TurnStateVariable",
    "WeightedInput",
    "pilot_tone_on",
    "rf_on",
    "turn_variable_from_wiring",
    "slice_factors",
    "variable_from_wiring",
    "weighted_inputs",
]
