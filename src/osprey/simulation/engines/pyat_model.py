"""The pyat engine's LUME model: one deck, the variables its wiring builds.

Everything generic about serving a pyAT lattice through the LUME contract --
owning one persistent lattice, atomic multi-variable writes, one solve per
batch, rollback of a write the lattice cannot take (a lost closed orbit is not
one, below), retained inputs and cached outputs --
belongs to :class:`~lume_pyat.model.LUMEPyATModel` and is inherited. What
:class:`PyATLatticeModel` adds is read off the channel variables it is handed,
each built from one wiring record by
:mod:`~osprey.simulation.engines.pyat_variables`:

- the error state every wired monitor and magnet can carry,
- the energy knob's coupling to the rigidity-scaled setpoints,
- the optics arrays of the solved lattice, computed on read,
- and the wired readbacks it serves from those: a :class:`ReadbackVariable`
  reads a setpoint back -- through the setpoint's calibration, or through its
  own where its record states another -- or one plane of the tunes or the
  chromaticity.

**Errors are variables, held as state on the element.** Each is named
``<address>/<field>`` after the wired address it perturbs, so an error name is
never a channel address and the two rosters cannot collide. A monitor readback
carries ``offset``, ``gain``, ``noise`` and ``polarity`` on its own axis, and a
monitor carries one ``roll``, named ``<element>/roll`` after the monitor element
itself. A
setpoint on ``PolynomB`` or ``KickAngle`` carries ``cal_factor``,
``cal_offset`` and ``polarity``; a cavity setpoint carries ``cal_offset`` on ``Frequency`` and
``TimeLag`` and ``cal_factor`` on ``Voltage``. Each error is bound to an element attribute no pyAT pass
method reads (``readout_<field>_<axis>``, ``readout_roll``, and a setpoint's
:func:`~osprey.simulation.engines.pyat_errors.supply_attribute` pair), so
stating or writing a readout error changes what the element carries and never
the orbit; applying it to a reading is the readout's work. A supply error acts
at once: writing one converts the value its setpoint holds again, so the
element delivers the miscalibrated value in the same solve. An error's stated
value is its variable's ``default_value`` and is written onto the element from
that same value, so the two cannot disagree, and :meth:`reset` returns an error
to its stated value rather than to identity. Stated values are checked by name,
then by bound, before the lattice is touched.

**Bounds say what a device can be.** A gain outside its window, a roll beyond
its angle, a calibration factor beyond its multiple names no instrument the
model could stand in for; a polarity is a sign and lands on one of its two
values; a noise width is a standard deviation and is never negative. A
displacement, a noise width and a calibration offset are magnitudes asked for
in the facility's own unit, and carry no other bound.

**Each setpoint carries its own calibration.** A calibration is the supply's,
so it sits on the first element its setpoint binds, under attributes named
for that setpoint: a family supply and a trim on one of its magnets, or the
two planes of one corrector, are each miscalibrated alone, and an error on one
never rescales what another delivers.

**A periodic model keeps a lost closed orbit as a state.** A supply takes its
set point whatever the beam does, so every ``periodic`` model is solved by
:class:`~osprey.simulation.engines.pyat_tolerant.TolerantPeriodicSimulator`:
a write that leaves the lattice without a closed orbit (the RF off, or one
step of a load whose settings are stable only together) commits, every
monitor reading, optics array and chromaticity reads NaN, and
:attr:`PyATLatticeModel.no_closed_orbit` is true until a later solve finds a
closed orbit again. :meth:`PyATLatticeModel.undefined` names the reason and
the variables that have no value while it lasts. A ``single_pass`` model
refuses a lost particle and rolls the write back.

**Optics are read-only arrays, computed on read.** ``tunes`` (the fractional
tunes: the two transverse ones, and the synchrotron tune third on a deck with
longitudinal motion), ``chromaticity`` (one per tune), ``beta_at_monitors``
and ``orbit_at_monitors`` (one ``(x, y)`` row per monitor element, in lattice
order) sit beside the per-monitor readings. A ``single_pass`` model solves a
line by one tracked pass from its ``twiss_in``
(:class:`~osprey.simulation.engines.pyat_single_pass.SinglePassSimulator`); a
line has no tunes, so it declares neither ``tunes`` nor ``chromaticity``, and
its orbit and beta functions are the ones that pass solved. The base class re-reads every
read-only output after every solve, so a setpoint write would pay for an
optics pass nobody asked for; these are left out of that re-read. The linear
ones are computed together the first time one is read after a solve, then
served from memory until the next. The chromaticity needs a chromatic solve,
far dearer than the linear pass, so it has a memo of its own and is solved
only for a read that names it.

Declared defaults are recorded as the retained input values at construction
but are not written to the lattice, so the lattice boots exactly as handed
over; :meth:`reset` writes them back through the calibrations. This module
never touches a control system and never raises ``SystemExit``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import at
import numpy as np
from lume.actions import ReadOnlyActionMixin, WritableActionMixin
from lume.exceptions import ReadOnlyError
from lume.variables import ConfigEnum, ScalarVariable
from lume_pyat.actions import ElementBinding, PyATWritableScalarVariable
from lume_pyat.exceptions import UnknownElementError
from lume_pyat.model import LUMEPyATModel
from lume_pyat.simulator import PyATSimulator
from pydantic import ConfigDict, model_validator

from osprey.simulation.engines.pyat import SOLVES
from osprey.simulation.engines.pyat_errors import (
    BUTTON_GAIN_BOUNDS,
    BUTTON_GAIN_IDENTITY,
    BUTTON_GAIN_PREFIX,
    ERROR_BOUNDS,
    ERROR_SEPARATOR,
    POLARITY_OPTIONS,
    READOUT_IDENTITY,
    ROLL,
    ROLL_IDENTITY,
    SUM_GAIN,
    SUM_GAIN_ATTRIBUTE,
    SUM_GAIN_IDENTITY,
    SUM_SIGNAL,
    SUPPLY_FIELDS,
    SUPPLY_IDENTITY,
    button_attribute,
    button_field,
    supply_attribute,
)
from osprey.simulation.engines.pyat_single_pass import SinglePassSimulator
from osprey.simulation.engines.pyat_tolerant import TolerantPeriodicSimulator
from osprey.simulation.engines.pyat_variables import (
    CalibratedSetpoint,
    EnergyVariable,
    MonitorVariable,
    PyATReadOnlyNDVariable,
    PyATWritableEnumVariable,
    ReadbackCalibration,
    TurnArrayVariable,
)
from osprey_connectors.simulation.engines import check_inverse

if TYPE_CHECKING:  # pragma: no cover - typing only
    from lume.actions import ActionVariable
    from lume.variables import Variable

__all__ = [
    "BETA_AT_MONITORS",
    "CHROMATICITY",
    "ERROR_SEPARATOR",
    "OPTICS_NAMES",
    "ORBIT_AT_MONITORS",
    "TUNES",
    "ArrayReadbackVariable",
    "PyATLatticeModel",
    "ReadbackVariable",
]

# Element-attribute prefix of a readout error. No pyAT pass method reads an
# attribute under it, which is what keeps an error off the orbit.
_READOUT_PREFIX = "readout_"

_ROLL_UNIT = "rad"

#: The readout fields whose magnitude is in the monitor reading's own unit.
_FIELDS_IN_READING_UNIT = frozenset({"offset", "noise"})

# The optics arrays, by name. No separator and no colon, so none of them
# parses as an error name or as an address.
TUNES = "tunes"
CHROMATICITY = "chromaticity"
BETA_AT_MONITORS = "beta_at_monitors"
ORBIT_AT_MONITORS = "orbit_at_monitors"
#: The optics one linear pass computes together.
LINEAR_OPTICS: frozenset[str] = frozenset({TUNES, BETA_AT_MONITORS, ORBIT_AT_MONITORS})
OPTICS_NAMES: frozenset[str] = LINEAR_OPTICS | {CHROMATICITY}
#: The optics arrays a readback reads one plane of.
PLANE_OPTICS: frozenset[str] = frozenset({TUNES, CHROMATICITY})

#: The two solves: a closed orbit, and one tracked pass through a line.
PERIODIC, SINGLE_PASS = SOLVES

#: What pyAT raises computing the optics of a lattice at the edge of
#: stability whose closed orbit was found: its own error, a fit over no
#: points, or an index into an empty result.
_OPTICS_UNSOLVABLE: tuple[type[BaseException], ...] = (
    at.AtError,
    ArithmeticError,
    IndexError,
    ValueError,
)

ErrorVariable = PyATWritableScalarVariable | PyATWritableEnumVariable

# A solve (the simulator's last solution object), and the optics computed for
# it.
_OpticsMemo = tuple[Any, dict[str, np.ndarray]]
_ChromaticityMemo = tuple[Any, np.ndarray]


def tune_planes(lattice: at.Lattice) -> int:
    """How many tunes a lattice has: three with longitudinal motion, else two."""
    return 3 if lattice.is_6d else 2


def _error_name(address: str, field: str) -> str:
    return f"{address}{ERROR_SEPARATOR}{field}"


def _monitor_errors(
    channels: Iterable[Variable], seeds: Mapping[str, float]
) -> tuple[list[ErrorVariable], list[str]]:
    """Declare every monitor readback's readout errors, and list the monitors.

    The first readback on an element's axis carries that axis's fields; the
    roll is keyed by the monitor element itself, ``<element>/roll``.

    Returns:
        ``(errors, monitors)``: the error variables, and every monitor element
        in the order its first readback was given.
    """
    by_element: dict[str, dict[str, MonitorVariable]] = {}
    for variable in channels:
        if isinstance(variable, MonitorVariable):
            axes = by_element.setdefault(variable.element_name, {})
            axes.setdefault(variable.axis, variable)

    errors: list[ErrorVariable] = []
    for element, axes in by_element.items():
        for axis, reading in axes.items():
            for field, identity in READOUT_IDENTITY.items():
                name = _error_name(reading.name, field)
                binding: dict[str, Any] = {
                    "name": name,
                    "element_name": element,
                    "attribute": f"{_READOUT_PREFIX}{field}_{axis}",
                    "default_value": seeds.get(name, identity),
                    "default_validation_config": ConfigEnum.ERROR,
                }
                if field == "polarity":
                    errors.append(
                        PyATWritableEnumVariable(**binding, options=list(POLARITY_OPTIONS))
                    )
                    continue
                unit = reading.unit if field in _FIELDS_IN_READING_UNIT else None
                errors.append(
                    PyATWritableScalarVariable(
                        **binding, value_range=ERROR_BOUNDS.get(field), unit=unit
                    )
                )
        name = _error_name(element, ROLL)
        errors.append(
            PyATWritableScalarVariable(
                name=name,
                bindings=[ElementBinding(element_name=element, attribute=_READOUT_PREFIX + ROLL)],
                default_value=seeds.get(name, ROLL_IDENTITY),
                value_range=ERROR_BOUNDS[ROLL],
                unit=_ROLL_UNIT,
                default_validation_config=ConfigEnum.ERROR,
            )
        )
    return errors, list(by_element)


def _sum_errors(
    channels: Iterable[Variable], seeds: Mapping[str, float], buttons: Mapping[str, int]
) -> list[ErrorVariable]:
    """Declare each turn-by-turn monitor's sum gain and button gains, on its first sum record.

    ``buttons`` is the button count of every monitor that states a pickup, by
    its element; such a monitor carries one gain per button.
    """
    errors: dict[str, list[ErrorVariable]] = {}
    for variable in channels:
        if not isinstance(variable, TurnArrayVariable) or variable.signal != SUM_SIGNAL:
            continue
        if variable.monitor in errors:
            continue
        name = _error_name(variable.name, SUM_GAIN)
        declared: list[ErrorVariable] = [
            PyATWritableScalarVariable(
                name=name,
                bindings=[
                    ElementBinding(element_name=variable.monitor, attribute=SUM_GAIN_ATTRIBUTE)
                ],
                default_value=seeds.get(name, SUM_GAIN_IDENTITY),
                value_range=ERROR_BOUNDS.get(SUM_GAIN),
                default_validation_config=ConfigEnum.ERROR,
            )
        ]
        for number in range(1, buttons.get(variable.monitor, 0) + 1):
            name = _error_name(variable.name, button_field(number))
            declared.append(
                PyATWritableScalarVariable(
                    name=name,
                    bindings=[
                        ElementBinding(
                            element_name=variable.monitor, attribute=button_attribute(number)
                        )
                    ],
                    default_value=seeds.get(name, BUTTON_GAIN_IDENTITY),
                    value_range=BUTTON_GAIN_BOUNDS,
                    default_validation_config=ConfigEnum.ERROR,
                )
            )
        errors[variable.monitor] = declared
    return [error for declared in errors.values() for error in declared]


def _calibration_errors(
    channels: Iterable[Variable], seeds: Mapping[str, float]
) -> list[ErrorVariable]:
    """Declare each magnet or cavity setpoint's own calibration, on its first bound element."""
    errors: list[ErrorVariable] = []
    for variable in channels:
        if not isinstance(variable, CalibratedSetpoint):
            continue
        for field in SUPPLY_FIELDS.get(variable.bindings[0].attribute or "", ()):
            identity = SUPPLY_IDENTITY[field]
            name = _error_name(variable.name, field)
            bindings = [
                ElementBinding(
                    element_name=variable.bindings[0].element_name,
                    attribute=supply_attribute(variable.name, field),
                )
            ]
            if field == "polarity":
                errors.append(
                    PyATWritableEnumVariable(
                        name=name,
                        bindings=bindings,
                        default_value=seeds.get(name, identity),
                        options=list(POLARITY_OPTIONS),
                        default_validation_config=ConfigEnum.ERROR,
                    )
                )
                continue
            errors.append(
                PyATWritableScalarVariable(
                    name=name,
                    bindings=bindings,
                    default_value=seeds.get(name, identity),
                    value_range=ERROR_BOUNDS.get(field),
                    unit=variable.unit if field == "cal_offset" else None,
                    default_validation_config=ConfigEnum.ERROR,
                )
            )
    return errors


def _optics_variables(monitor_count: int, planes: int, solve: str) -> list[PyATReadOnlyNDVariable]:
    """Declare the optics arrays.

    The tunes and the chromaticity hold one value per plane, and only a
    periodic model declares them; per-monitor arrays hold one ``(x, y)`` row
    each.
    """
    per_monitor = (monitor_count, 2)
    planar = (
        [
            PyATReadOnlyNDVariable(name=TUNES, shape=(planes,)),
            PyATReadOnlyNDVariable(name=CHROMATICITY, shape=(planes,)),
        ]
        if solve == PERIODIC
        else []
    )
    return [
        *planar,
        PyATReadOnlyNDVariable(name=BETA_AT_MONITORS, shape=per_monitor, unit="m"),
        PyATReadOnlyNDVariable(name=ORBIT_AT_MONITORS, shape=per_monitor, unit="m"),
    ]


class ReadbackVariable(ReadOnlyActionMixin[PyATSimulator], ScalarVariable):
    """A wired readback the model serves from another of its variables.

    It binds no element: the model computes it on read from ``source``, so it
    follows every write of that source and every :meth:`reset`.

    Attributes:
        source: A setpoint's address, read back through the setpoint's own
            calibration at the hardware value it holds (a deck property's
            setpoint, such as the energy knob, at that value itself, or at
            the knob's curve value through ``calibration``); ``tunes`` or
            ``chromaticity``, read at ``component``; or ``None`` for a
            readback with nothing to follow, which reads ``default_value``.
        calibration: The readback's own calibration where its record states
            another than its setpoint's: the setpoint's physics value is then
            read through this one, in the readback's unit. ``None`` for a
            readback that reads as its setpoint's calibration says.
        component: The plane of ``tunes`` or ``chromaticity``; ``None``
            otherwise.
        element_name: Always ``None``, so a model's per-element binding check
            has nothing to resolve.
    """

    model_config = ConfigDict(extra="forbid")

    source: str | None = None
    calibration: ReadbackCalibration | None = None
    component: int | None = None
    element_name: None = None
    read_only: bool = True

    @model_validator(mode="after")
    def _require_a_way_back(self) -> ReadbackVariable:
        """Refuse a calibration with no way back to the readback's unit."""
        if self.calibration is not None:
            check_inverse(self.calibration.curve, self.calibration.inverse)
        return self

    def _get(self, simulator: PyATSimulator) -> float:
        """Refuse. The owning model computes the value, not the variable.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError(
            f"{self.name!r} is read from {self.source!r}; read it through the model that "
            "declares it"
        )


class ArrayReadbackVariable(PyATReadOnlyNDVariable):
    """A wired readback serving the whole of ``tunes`` or ``chromaticity``.

    Attributes:
        source: ``tunes`` or ``chromaticity``.
    """

    source: str


def _check_readbacks(channels: Iterable[Variable], planes: int, solve: str) -> None:
    """Refuse a readback whose source the model does not serve.

    Raises:
        ValueError: a readback names a source that is neither a setpoint
            among ``channels`` nor ``tunes``/``chromaticity``, an optics
            plane the deck does not have, or ``tunes``/``chromaticity`` on a
            single-pass model; or it states its own calibration and its source
            is no calibrated setpoint, or is a deck property's setpoint while
            the calibration scales with the rigidity.
    """
    setpoints = {
        variable.name
        for variable in channels
        if isinstance(variable, (CalibratedSetpoint, EnergyVariable))
    }
    knobs = {variable.name for variable in channels if isinstance(variable, EnergyVariable)}
    for variable in channels:
        if isinstance(variable, ArrayReadbackVariable):
            if solve != PERIODIC or variable.source not in PLANE_OPTICS:
                raise ValueError(
                    f"readback {variable.name} reads all of {variable.source}; only a periodic "
                    f"model serves {sorted(PLANE_OPTICS)}"
                )
            if tuple(variable.shape) != (planes,):
                raise ValueError(
                    f"readback {variable.name} has shape {tuple(variable.shape)}; "
                    f"{variable.source} holds {planes} planes"
                )
            continue
        if not isinstance(variable, ReadbackVariable) or variable.source is None:
            continue
        if variable.source in PLANE_OPTICS:
            if solve != PERIODIC:
                raise ValueError(
                    f"readback {variable.name} reads {variable.source}; a single_pass model "
                    "serves no tunes or chromaticity"
                )
            if variable.component is None or not 0 <= variable.component < planes:
                raise ValueError(
                    f"readback {variable.name} reads {variable.source} plane "
                    f"{variable.component}; the deck has planes 0 to {planes - 1}"
                )
        elif variable.source not in setpoints:
            raise ValueError(
                f"readback {variable.name} reads {variable.source}, which is no setpoint "
                f"of the model and none of {sorted(PLANE_OPTICS)}"
            )
        if variable.calibration is None:
            continue
        if variable.source not in setpoints:
            raise ValueError(
                f"readback {variable.name} states its own calibration and reads "
                f"{variable.source}, which is no calibrated setpoint of the model"
            )
        if variable.source in knobs and variable.calibration.energy_scaling != "none":
            raise ValueError(
                f"readback {variable.name} states energy_scaling "
                f"{variable.calibration.energy_scaling} on its own calibration and reads "
                f"{variable.source}, a deck property's setpoint, whose curve value no "
                "rigidity scales; state energy_scaling: none on the readback"
            )


def _check_sums(channels: Iterable[Variable]) -> dict[str, CalibratedSetpoint]:
    """The setpoints the model adds up, by name, each input naming a written channel.

    Every setpoint but one that follows its own channel
    (:attr:`CalibratedSetpoint.follows_its_own_channel`), which has nothing
    to add up.

    Raises:
        ValueError: an input's address or address weight is no settable
            variable among ``channels``, or names another setpoint that sums
            inputs: such a name is the channel written to it and the sum its
            elements take, and the input would say neither.
    """
    channels = list(channels)
    written = {
        variable.name
        for variable in channels
        if isinstance(variable, WritableActionMixin) and not variable.read_only
    }
    sums = {
        variable.name: variable
        for variable in channels
        if isinstance(variable, CalibratedSetpoint) and not variable.follows_its_own_channel
    }
    for name, setpoint in sums.items():
        for entry in setpoint.inputs:
            named = [("sums", entry.address)]
            if isinstance(entry.weight, str):
                named.append(("weighs an input by", entry.weight))
            if entry.address == name:
                # The channel of the setpoint's own name, which it is written
                # through; a weight naming it is checked like any other.
                del named[0]
            for verb, address in named:
                if address not in written:
                    raise ValueError(
                        f"{name} {verb} {address}, which is no written channel of the model; "
                        "wire it as a setpoint of the same model"
                    )
                if address in sums:
                    raise ValueError(
                        f"{name} {verb} {address}, which sums inputs of its own; "
                        "name the inputs of both sums in one"
                    )
    return sums


def _refuse_name_collisions(channels: Iterable[Variable], declared: Iterable[Variable]) -> None:
    """Refuse a declared name a channel variable already carries.

    Raises:
        ValueError: an error or optics name is already a channel address.
    """
    wired = {variable.name for variable in channels}
    if clashes := sorted({variable.name for variable in declared} & wired):
        raise ValueError(
            f"the model declares {clashes}, which the wiring already carries as channel "
            f"addresses; a model-only variable is told from a wired one by its name, so the "
            f"two rosters cannot share one"
        )


def _declare_error_attributes(lattice: at.Lattice, errors: Iterable[ErrorVariable]) -> None:
    """Write each error variable's default onto every element it binds.

    Every element is resolved before any is written, so an error bound to an
    element the lattice lacks leaves the lattice untouched.

    Raises:
        UnknownElementError: an error binds an element the lattice does not have.
    """
    elements = {element.FamName: element for element in lattice}
    bound = [
        (binding, float(error.default_value))  # type: ignore[arg-type]
        for error in errors
        for binding in error.bindings
    ]
    if missing := sorted({binding.element_name for binding, _ in bound} - set(elements)):
        raise UnknownElementError(f"the lattice has no element for errors on {missing}")
    for binding, default in bound:
        setattr(elements[binding.element_name], binding.attribute, default)


class PyATLatticeModel(LUMEPyATModel):
    """A LUME model over one persistent ``at.Lattice`` and its wired variables.

    Hardware setpoints in, monitor readings out, both in the units the wiring's
    calibrations state -- the conversions live on the variables. Beside them
    stand the settable error state of every wired monitor and magnet, and the
    read-only optics arrays computed on read. One instance owns one lattice for
    its whole lifetime, so sequential writes compose exactly like their
    physical counterparts would, and a stated error survives every later write
    and every :meth:`reset`.
    """

    def __init__(
        self,
        lattice: at.Lattice,
        channels: Iterable[Variable],
        *,
        errors: Mapping[str, float] | None = None,
        element_misalignments: Mapping[str, Mapping[str, float]] | None = None,
        solve: str = PERIODIC,
        twiss_in: Mapping[str, np.ndarray] | None = None,
        sum_buttons: Mapping[str, int] | None = None,
    ) -> None:
        """Adopt the wired variables, declare their errors, and solve once.

        Args:
            lattice: The deck to drive, already loaded. It is mutated in place
                for the model's whole lifetime, so a caller that keeps its own
                copy hands over a fresh one.
            channels: One variable per wired address, as
                :func:`~osprey.simulation.engines.pyat_variables.variable_from_wiring`
                builds them. An energy knob among them adopts every
                rigidity-scaled setpoint among them.
            errors: Error name (``<address>/<field>``) -> stated value. Each
                sets its variable's default and its element attribute; every
                error not named is identity.
            element_misalignments: Element ``FamName`` -> kwargs for
                :func:`~lume_pyat.utils.apply_misalignment` (``dx``/``dy``/
                ``roll``, all optional), applied once before the boot solve.
            solve: ``periodic`` solves the closed orbit; ``single_pass``
                tracks one pass through a line from ``twiss_in``.
            twiss_in: pyAT's initial conditions, as ``prepare`` normalises
                them; read by a ``single_pass`` model only.
            sum_buttons: Monitor element -> the button count of its pickup,
                for every turn-by-turn monitor that states one. Such a
                monitor's sum record carries one gain error per button.

        Raises:
            ValueError: a stated value names an error the model does not declare, a
                error or optics name is already a channel address, ``solve``
                is neither of its two values, a ``single_pass`` model has no
                ``twiss_in``, or a single-pass readback reads the tunes or
                the chromaticity.
            pydantic.ValidationError: a seed lies outside its field's bounds,
                or a polarity seed is neither of its two values.
            UnknownElementError: a variable binds an element the lattice does
                not have.
            OrbitSolveError: the lattice as handed over, with its
                misalignments, loses the single-pass particle. A periodic
                lattice with no closed orbit is built in that state
                (:attr:`no_closed_orbit`).
        """
        if solve not in SOLVES:
            raise ValueError(f"solve is {solve!r}; use {' or '.join(SOLVES)}")
        if solve == SINGLE_PASS and twiss_in is None:
            raise ValueError("a single_pass model needs twiss_in")
        channels = list(channels)
        seeds = dict(errors or {})
        for variable in channels:
            if isinstance(variable, EnergyVariable):
                variable.couple(
                    other for other in channels if isinstance(other, PyATWritableScalarVariable)
                )

        monitor_errors, monitors = _monitor_errors(channels, seeds)
        calibration_errors = _calibration_errors(channels, seeds)
        declared = [
            *monitor_errors,
            *_sum_errors(channels, seeds, sum_buttons or {}),
            *calibration_errors,
        ]
        if unknown := sorted(set(seeds) - {error.name for error in declared}):
            raise ValueError(
                f"errors name {unknown}, which the model does not declare; a monitor "
                f"readback takes {sorted(READOUT_IDENTITY)}, a monitor element {ROLL!r}, "
                f"a turn-by-turn monitor's sum record {SUM_GAIN!r} "
                f"(and {BUTTON_GAIN_PREFIX}<n> for each button of a stated pickup), "
                f"a PolynomB or KickAngle setpoint takes "
                f"{sorted(SUPPLY_IDENTITY)}, a Frequency or TimeLag setpoint 'cal_offset' "
                f"and a Voltage setpoint 'cal_factor'"
            )
        planes = tune_planes(lattice)
        _check_readbacks(channels, planes, solve)
        sums = _check_sums(channels)
        optics = _optics_variables(len(monitors), planes, solve)
        _refuse_name_collisions(channels, [*declared, *optics])
        _declare_error_attributes(lattice, declared)

        # lume's ActionVariable is a union of hinting stubs in lume/actions.py
        # that no variable class inherits.
        variables: list[ActionVariable[PyATSimulator]] = [*channels, *declared, *optics]  # type: ignore[list-item]
        misalignments = (
            None
            if element_misalignments is None
            else {name: dict(kwargs) for name, kwargs in element_misalignments.items()}
        )
        # Set before the base class builds, which records the start values
        # through _declared_defaults.
        #: The setpoints the model adds up, by name
        #: (:attr:`CalibratedSetpoint.inputs`).
        self._sums: dict[str, CalibratedSetpoint] = sums
        #: Per sum, every address a write of which moves it: its inputs and
        #: its address weights.
        self._moves: dict[str, frozenset[str]] = {
            name: frozenset(
                address
                for entry in setpoint.inputs
                for address in (entry.address, entry.weight)
                if isinstance(address, str)
            )
            for name, setpoint in sums.items()
        }
        #: The sums that are no channel: read as the sum, written by no name.
        self._sum_only: frozenset[str] = frozenset(
            name for name, setpoint in sums.items() if not setpoint.is_channel
        )
        simulator: PyATSimulator
        if solve == SINGLE_PASS:
            simulator = SinglePassSimulator(
                lattice,
                twiss_in=twiss_in,  # type: ignore[arg-type]
                element_misalignments=misalignments,
            )
        else:
            simulator = TolerantPeriodicSimulator(lattice, element_misalignments=misalignments)
        super().__init__(simulator=simulator, action_variables=variables)

        #: The variables this model declares that no channel addresses: the
        #: errors and the optics.
        self.derived_names: frozenset[str] = frozenset(
            variable.name for variable in (*declared, *optics)
        )
        self._error_names: frozenset[str] = frozenset(error.name for error in declared)
        #: ``periodic`` or ``single_pass``.
        self.solve: str = solve
        self._optics_names: frozenset[str] = frozenset(variable.name for variable in optics)

        # Sorted by lattice index, so row i of every per-monitor optics array
        # is the i-th monitor along the lattice.
        self._monitor_order: list[str] = sorted(monitors, key=self.element_index)
        self._monitor_refpts = np.array(
            [self.element_index(element) for element in self._monitor_order], dtype=np.uint32
        )
        self._planes = planes
        self._readbacks: dict[str, ReadbackVariable | ArrayReadbackVariable] = {
            variable.name: variable
            for variable in channels
            if isinstance(variable, (ReadbackVariable, ArrayReadbackVariable))
        }
        self._setpoints: dict[str, CalibratedSetpoint] = {
            variable.name: variable
            for variable in channels
            if isinstance(variable, CalibratedSetpoint)
        }
        #: Each supply error's setpoint: an error written alone re-applies the
        #: value its setpoint holds, so the supply delivers the error at once.
        self._supply_of: dict[str, str] = {
            _error_name(name, field): name
            for name, setpoint in self._setpoints.items()
            for field in SUPPLY_FIELDS.get(setpoint.bindings[0].attribute or "", ())
        }
        self._knobs: dict[str, EnergyVariable] = {
            variable.name: variable for variable in channels if isinstance(variable, EnergyVariable)
        }
        self._optics_memo: _OpticsMemo | None = None
        self._chromaticity_memo: _ChromaticityMemo | None = None

    @property
    def no_closed_orbit(self) -> bool:
        """Whether the lattice as it stands has no closed orbit.

        Only a ``periodic`` model can be in that state; a ``single_pass``
        model refuses the write that loses its particle. While it holds, every
        monitor reading, the optics arrays and the chromaticity are NaN. It
        ends with the first solve that finds a closed orbit.
        """
        return bool(getattr(self.simulator, "no_closed_orbit", False))

    def undefined(self) -> tuple[str | None, frozenset[str]] | None:
        """Why the lattice as it stands has no solve, and what has no value meanwhile.

        Returns:
            ``None`` while the last solve stands. Without a closed orbit, what
            the closed-orbit solve said when it failed and the names of the
            variables that have no value until a solve finds one again: every
            monitor reading, every optics array, and every readback of the
            tunes or the chromaticity. A setpoint, its readback and an error
            keep their values and are not named. A subclass that serves what
            it is asked to serve without a closed orbit gives ``None`` for the
            reason and the same names.
        """
        if not self.no_closed_orbit:
            return None
        names = {
            name
            for name, variable in self.supported_variables.items()
            if isinstance(variable, MonitorVariable)
        }
        names.update(self._optics_names)
        names.update(
            name
            for name, readback in self._readbacks.items()
            if isinstance(readback, ArrayReadbackVariable) or readback.source in PLANE_OPTICS
        )
        reason = getattr(self.simulator.last_solution, "reason", "") or "no closed orbit"
        return reason, frozenset(names)

    def _set(self, values: dict[str, Any]) -> None:
        """Apply a batch atomically, its errors before its channel variables.

        A setpoint is converted through the calibration its element holds when
        it is written, so a batch that names a setpoint and its calibration --
        and :meth:`reset`, which names every writable -- writes the
        calibration first, whatever order the mapping gives. Each part keeps
        its own order. A batch that names a supply error without its setpoint
        writes the setpoint again at the value it holds, so the supply
        delivers the error at once rather than at the next setpoint write.

        A batch naming an input or an address weight of a sum writes the
        sum's elements with the sum (:meth:`_sum`) of the values the batch
        leaves, in the same solve. A sum that is a channel keeps what was
        written to it; one that is none holds nothing.

        Raises:
            ReadOnlyError: the batch names a sum that is no channel. Nothing
                is written.
        """
        for name in values:
            if name in self._sum_only:
                inputs = ", ".join(entry.address for entry in self._sums[name].inputs)
                raise ReadOnlyError(
                    f"{name} is the weighted sum of its inputs and takes no write of its own; "
                    f"write {inputs}"
                )
        errors = {name: value for name, value in values.items() if name in self._error_names}
        rest = {name: value for name, value in values.items() if name not in self._error_names}
        touched = [
            name for name, addresses in self._moves.items() if not addresses.isdisjoint(values)
        ]
        for error in errors:
            setpoint = self._supply_of.get(error)
            if setpoint is None or setpoint in values or setpoint in touched:
                continue
            if setpoint in self._sums:
                touched.append(setpoint)
            else:
                rest[setpoint] = self._inputs[setpoint]
        if not touched:
            super()._set({**errors, **rest})
            return
        held = {**self._inputs, **values}
        totals = {name: self._sum(name, held) for name in touched}
        super()._set({**errors, **rest, **totals})
        for name in touched:
            if name in self._sum_only:
                del self._inputs[name]
            else:
                self._inputs[name] = held[name]

    def _sum(self, name: str, held: Mapping[str, Any]) -> float:
        """What the elements of sum ``name`` take: each input's held value times its weight."""
        shares = [
            float(held[entry.weight] if isinstance(entry.weight, str) else entry.weight)
            * float(held[entry.address])
            for entry in self._sums[name].inputs
        ]
        return sum(shares[1:], start=shares[0])

    def _declared_defaults(self) -> dict[str, float]:
        """Every written channel's start value; a sum that is no channel states none."""
        return {
            name: float(variable.default_value)  # type: ignore[attr-defined]
            for name, variable in self._supported_variables.items()
            if isinstance(variable, WritableActionMixin) and name not in self._sum_only
        }

    def _require_settable(self, name: str) -> Variable:
        """The variable a batch may write: a channel, or a sum the model hands its value.

        A sum that is no channel is read-only to every caller; :meth:`_set`
        refuses a batch naming one and is the only writer of its elements.
        """
        if name in self._sum_only:
            return self._require_variable(name)
        return super()._require_settable(name)

    # -- the optics arrays, which bind no element and are read on demand ----

    def _validate_binding(self, name: str, variable: Variable) -> None:
        """Check a variable's binding; an optics array or a readback binds none."""
        if isinstance(variable, (PyATReadOnlyNDVariable, ReadbackVariable)):
            return
        super()._validate_binding(name, variable)

    def _read_outputs(self) -> dict[str, float]:
        """Every per-monitor reading off the last solve, never the optics or a readback.

        This runs after every solve, so leaving the optics out is what keeps a
        setpoint write from paying for them; :meth:`_get` computes them, and
        every readback, when one is read.
        """
        return {
            name: variable._get(self.simulator)
            for name, variable in self.supported_variables.items()
            if not isinstance(
                variable, (WritableActionMixin, PyATReadOnlyNDVariable, ReadbackVariable)
            )
        }

    def _get(self, names: list[str]) -> dict[str, Any]:
        """Return one value per name, in the order asked.

        Optics arrays come from :meth:`_optics` and :meth:`_chromaticity`, as
        copies, so a caller that edits one cannot alter what the next read
        returns; the chromatic solve runs only when ``names`` holds
        ``chromaticity`` or a readback of it. A readback is computed from its
        source. Everything else is the base class's cached answer.

        Raises:
            UnknownElementError: a name is not a variable of this model.
        """
        readbacks = {name: self._readbacks[name] for name in names if name in self._readbacks}
        wanted = {name for name in names if name in self._optics_names}
        wanted.update(
            readback.source for readback in readbacks.values() if readback.source in PLANE_OPTICS
        )
        summed = self._sum_only.intersection(names)
        if not wanted and not readbacks and not summed:
            return super()._get(names)
        arrays: dict[str, np.ndarray] = {}
        if not LINEAR_OPTICS.isdisjoint(wanted):
            arrays.update(self._optics())
        if CHROMATICITY in wanted:
            arrays[CHROMATICITY] = self._chromaticity()
        cached = super()._get(
            [
                name
                for name in names
                if name not in wanted and name not in readbacks and name not in summed
            ]
        )
        values: dict[str, Any] = {}
        for name in names:
            if name in wanted:
                values[name] = arrays[name].copy()
            elif name in readbacks:
                values[name] = self._readback(readbacks[name], arrays)
            elif name in summed:
                values[name] = self._sum(name, self._inputs)
            else:
                values[name] = cached[name]
        return values

    def _readback(
        self, readback: ReadbackVariable | ArrayReadbackVariable, arrays: Mapping[str, np.ndarray]
    ) -> Any:
        """One readback's value, from the optics in ``arrays`` or the held setpoints."""
        if isinstance(readback, ArrayReadbackVariable):
            return arrays[readback.source].copy()
        if readback.source is None:
            return float(readback.default_value or 0.0)
        if readback.source in PLANE_OPTICS:
            return float(arrays[readback.source][readback.component])
        if readback.source in self._knobs:
            held = float(self._inputs[readback.source])
            if readback.calibration is not None:
                return self._knobs[readback.source].readback_through(held, readback.calibration)
            return held
        setpoint = self._setpoints[readback.source]
        if readback.source in self._sums:
            value = self._sum(readback.source, self._inputs)
        else:
            value = self._inputs[readback.source]
        if readback.calibration is not None:
            return setpoint.readback_through(self.simulator, value, readback.calibration)
        return setpoint.readback(value)

    def _optics(self) -> dict[str, np.ndarray]:
        """The optics arrays of the last solve, computed at most once per solve.

        The memo is keyed on the identity of the simulator's last solution.
        Every successful solve makes a new solution object, and a rolled-back
        write puts the prior object back along with the prior lattice, so an
        identity match means the same lattice solve. The memo holds that
        object, not merely its ``id``, so it cannot be freed and its id handed
        to a later solve.

        A single-pass model's beta functions are the ones its solve
        propagated from ``twiss_in``, and it has no tunes. A lattice with no
        closed orbit has no optics either: every array is NaN. Nor has a
        lattice at the edge of stability whose closed orbit the solve found
        but whose optics pyAT cannot compute: every array but the orbit is NaN.

        Raises:
            OrbitSolveError: no solve has succeeded yet.
        """
        solution = self.simulator.last_solution
        if self._optics_memo is not None and self._optics_memo[0] is solution:
            return self._optics_memo[1]
        orbit = np.array(
            [solution[element] for element in self._monitor_order], dtype=np.float64
        ).reshape(len(self._monitor_order), 2)
        unsolved = {
            TUNES: np.full((self._planes,), np.nan, dtype=np.float64),
            BETA_AT_MONITORS: np.full((len(self._monitor_order), 2), np.nan, dtype=np.float64),
            ORBIT_AT_MONITORS: orbit,
        }
        if self.no_closed_orbit:
            # pyAT raises on a lattice with no closed orbit, so it is not asked.
            self._optics_memo = (solution, unsolved)
            return unsolved
        if self.solve == SINGLE_PASS:
            optics = {
                BETA_AT_MONITORS: np.array(
                    [solution.beta[element] for element in self._monitor_order],  # type: ignore[attr-defined]
                    dtype=np.float64,
                ),
                ORBIT_AT_MONITORS: orbit,
            }
            self._optics_memo = (solution, optics)
            return optics
        try:
            _, lattice_data, element_data = at.get_optics(self.lattice, refpts=self._monitor_refpts)
        except _OPTICS_UNSOLVABLE:
            self._optics_memo = (solution, unsolved)
            return unsolved
        optics = {
            TUNES: np.array(lattice_data.tune[: self._planes], dtype=np.float64),
            BETA_AT_MONITORS: np.array(element_data.beta, dtype=np.float64),
            ORBIT_AT_MONITORS: orbit,
        }
        self._optics_memo = (solution, optics)
        return optics

    def _chromaticity(self) -> np.ndarray:
        """The chromaticity of the last solve, solved at most once per solve.

        Keyed on the simulator's last solution exactly as :meth:`_optics` is,
        and kept apart from it, so a read of the linear optics never pays for
        the chromatic solve. A lattice with no closed orbit has no
        chromaticity: every plane is NaN, as it is for a lattice at the edge
        of stability whose chromaticity pyAT cannot compute.

        Raises:
            OrbitSolveError: no solve has succeeded yet.
        """
        solution = self.simulator.last_solution
        if self._chromaticity_memo is not None and self._chromaticity_memo[0] is solution:
            return self._chromaticity_memo[1]
        unsolved = np.full((self._planes,), np.nan, dtype=np.float64)
        if self.no_closed_orbit:
            self._chromaticity_memo = (solution, unsolved)
            return unsolved
        try:
            _, lattice_data, _ = at.get_optics(self.lattice, get_chrom=True)
        except _OPTICS_UNSOLVABLE:
            self._chromaticity_memo = (solution, unsolved)
            return unsolved
        chromaticity = np.array(lattice_data.chromaticity[: self._planes], dtype=np.float64)
        self._chromaticity_memo = (solution, chromaticity)
        return chromaticity
