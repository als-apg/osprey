"""The LUME model the dt4acc engine serves: one ring, solved by dt4acc-lib.

Every wiring record becomes one variable named by its address:

* a setpoint writes its element's property through dt4acc-lib's
  ``SimulatorBackend.set``, its hardware value mapped to physics through the
  record's calibration curve;
* a readback reads the property the element holds, mapped to hardware through
  its own calibration;
* an orbit, twiss or tune record reads the solved optics: the closed orbit at
  the element's entrance in metres, the Twiss parameter there, or the ring's
  fractional tune, each mapped to hardware through its calibration.

Values cross in dt4acc-lib's own units (kick in rad, strength as its
``main_strength``, a multipole component as its polynomial coefficient,
frequency in Hz, voltage in V). A kick wired on a magnet whose deck entry
holds no ``KickAngle`` starts at zero: the model's copy of the lattice gives
the element a zero ``KickAngle``, which tracks as the deck does. ``energy_scaling: brho`` on
a calibration is accepted and scales by 1: the model stays at the deck energy;
any word other than ``brho`` or ``none`` stops the build. A write or start
value whose physics value is not finite is refused before the lattice changes.

A write that leaves the ring with no closed orbit is kept, as a supply keeps
its set point whatever the beam does: setpoints and readbacks still read what
was written, and every orbit, twiss and tune reading is NaN until a write
brings a solve back. :meth:`Dt4accModel.undefined` names the cause and those
readings. dt4acc-lib refuses writes once a solve failed; the model clears that
state before each write, so the next write is taken without a restart.

The backend's state is guarded by a non-reentrant lock: one model is called
from one thread.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from lume.model import LUMEModel
from lume.variables import ScalarVariable, Variable

from osprey_connectors.simulation.engines import (
    Calibration,
    NoInverse,
    check_inverse,
    curve_from_record,
    field,
    to_hardware,
    to_physics,
)
from osprey_dt4acc import library
from osprey_dt4acc.deck import LoadedDeck, invalid
from osprey_dt4acc.vocabulary import WiredRecord, check_record
from osprey_facility.wiring_records import one_input_channels

__all__ = [
    "Channel",
    "Dt4accModel",
    "NoClosedOrbit",
    "RequestRefused",
    "channels",
    "error_text",
    "refuse_settings",
]

#: The status text when dt4acc-lib reports a failed solve without saying why.
_NO_OPTICS = "dt4acc-lib found no closed orbit for the lattice as set"

#: The ``calibration.energy_scaling`` words this engine takes; both scale by 1.
_ENERGY_SCALING = (None, "none", "brho")


class NoClosedOrbit(RuntimeError):
    """The lattice as set has no closed orbit, so a request needing one has no solve."""


class RequestRefused(ValueError):
    """A request this engine does not answer: its text names what to change."""


def refuse_settings(loaded: LoadedDeck, settings: Any, record_id: str) -> None:
    """Refuse a model's settings: the engine takes none, so only an empty block passes.

    Args:
        loaded: The model's deck, which the stop names.
        settings: The model's settings block.
        record_id: The model the stop names.

    Raises:
        FacilityBuildError: ``engine-invalid`` for settings that state anything.
    """
    if not settings:
        return
    stated = sorted(str(key) for key in settings) if isinstance(settings, Mapping) else []
    raise invalid(
        loaded.path,
        record_id,
        f"the dt4acc engine takes no settings, and the model states"
        f" {', '.join(stated) or repr(settings)}",
        "remove the model's settings",
    )


def error_text(exc: BaseException) -> str:
    """The one line a failed build or solve is reported with.

    Returns:
        A :class:`NoClosedOrbit`'s own message, which names the cause; any
        other exception's type name and message. Whitespace runs collapse to
        one space.
    """
    text = " ".join(str(exc).split())
    if isinstance(exc, NoClosedOrbit) and text:
        return text
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


@dataclass(frozen=True)
class Channel:
    """One wired channel: the record in the engine's words and its calibration.

    Attributes:
        record: The checked wiring record; ``index`` is its element's lattice
            index (``None`` for a tune).
        curve: Hardware to physics, or ``None`` for no calibration.
        inverse: Physics to hardware as the record states it, or ``None``.
    """

    record: WiredRecord
    curve: Calibration | None
    inverse: Calibration | None

    @property
    def address(self) -> str:
        """The channel's address."""
        return self.record.address

    def physics(self, hardware: float) -> float:
        """The physics value of a hardware value."""
        return to_physics(self.curve, hardware)

    def hardware(self, physics: float) -> float:
        """The hardware value of a physics value; NaN stays NaN."""
        if math.isnan(physics):
            return physics
        return to_hardware(self.curve, self.inverse, physics)


def channels(wiring: Iterable[Any], deck: LoadedDeck) -> tuple[Channel, ...]:
    """Check every wiring record against the vocabulary and the deck.

    Args:
        wiring: The model's wiring records, read by key or by attribute.
        deck: The loaded deck the records are served on.

    Returns:
        One :class:`Channel` per record, in wiring order.

    Raises:
        FacilityBuildError: ``engine-invalid`` naming the record, for anything
            :func:`~osprey_dt4acc.vocabulary.check_record` refuses, an
            element id dt4acc-lib resolves to another element than the deck
            check found, an ``energy_scaling`` other than ``brho`` or
            ``none``, or a calibration with no way back to hardware.
        ElementStop: a record's element id is held by no element or several.
    """
    resolve = _library_resolution(deck.lattice)
    checked: list[Channel] = []
    for wiring_record in one_input_channels(wiring, engine="dt4acc"):
        record = check_record(wiring_record, deck)
        record_id = record.record_id or record.address
        if record.element is not None and record.index is not None:
            resolved = resolve(record.element)
            if resolved != record.index:
                raise invalid(
                    deck.path,
                    record_id,
                    f"{record.address}: element {record.element!r} is the element at index "
                    f"{record.index} of the deck, but dt4acc-lib resolves it to the element "
                    f"at index {resolved}",
                    "give the element a UUID, or a FamName no other element carries",
                    record_kind="wiring",
                )
        calibration = field(wiring_record, "calibration")
        scaling = field(calibration, "energy_scaling")
        if scaling not in _ENERGY_SCALING:
            raise invalid(
                deck.path,
                record_id,
                f"{record.address}: energy_scaling {scaling!r} is not brho or none",
                "set calibration.energy_scaling to brho or none",
                record_kind="wiring",
            )
        curve = curve_from_record(field(calibration, "curve"))
        inverse = curve_from_record(field(calibration, "inverse"))
        try:
            check_inverse(curve, inverse)
        except NoInverse as error:
            remedy = (
                "add calibration.inverse"
                if error.reason == "table"
                else "give the calibration a non-zero gain"
            )
            raise invalid(
                deck.path,
                record_id,
                f"{record.address}: {error}, so its value cannot be read in hardware units",
                remedy,
                record_kind="wiring",
            ) from None
        checked.append(Channel(record=record, curve=curve, inverse=inverse))
    return tuple(checked)


def _library_resolution(lattice: Any) -> Callable[[str], int | None]:
    """The lattice index dt4acc-lib's element lookup resolves an id to, or ``None``.

    dt4acc-lib takes the first element whose ``UUID`` is the id, else the first
    whose ``FamName`` is.
    """
    by_uuid: dict[Any, int] = {}
    by_name: dict[Any, int] = {}
    for index, element in enumerate(lattice):
        uuid = getattr(element, "UUID", None)
        if uuid is not None:
            by_uuid.setdefault(uuid, index)
        by_name.setdefault(getattr(element, "FamName", None), index)

    def resolve(element_id: str) -> int | None:
        if element_id in by_uuid:
            return by_uuid[element_id]
        return by_name.get(element_id)

    return resolve


def _kickable(lattice: Any, wired: Iterable[Channel]) -> Any:
    """``lattice``, or a copy in which every element a kick is wired on holds a ``KickAngle``.

    dt4acc-lib reads and writes a kick through the element's ``KickAngle``; a
    magnet the deck gives none tracks as one holding zero, so the copy gives
    it a zero one. The lattice handed in is never changed.
    """
    import numpy as np

    bare = sorted(
        {
            int(channel.record.index)
            for channel in wired
            if channel.record.kind == "kick"
            and channel.record.index is not None
            and getattr(lattice[channel.record.index], "KickAngle", None) is None
        }
    )
    if not bare:
        return lattice
    copied = lattice.deepcopy()
    for index in bare:
        copied[index].KickAngle = np.zeros(2)
    return copied


class Dt4accModel(LUMEModel):
    """One ring's wired properties and results, served from a dt4acc-lib backend.

    Args:
        lattice: The deck's pyAT lattice. dt4acc-lib solves a deep copy of it,
            so the lattice handed in is never changed.
        channels: The model's channels (:func:`channels`).
        held: Hardware value by setpoint address the model starts at; a
            setpoint without one starts at the deck's value.

    Raises:
        FacilityBuildError: dt4acc-lib is not installed, or another version is
            (:func:`osprey_dt4acc.library.load`).
        KeyError: ``held`` names an address that is not a setpoint channel.
        RequestRefused: a ``held`` value whose physics value is not finite.
    """

    def __init__(
        self,
        *,
        lattice: Any,
        channels: Iterable[Channel],
        held: Mapping[str, float] | None = None,
    ) -> None:
        library.load()
        simulator = importlib.import_module(
            f"{library.MODULE}.pyat_simulator.accelerator_simulator"
        )
        backend = importlib.import_module(f"{library.MODULE}.pyat_simulator.simulator_backend")
        interface = importlib.import_module(
            f"{library.MODULE}.interfaces.simulator.accelerator_simulator"
        )
        self._channels = {channel.address: channel for channel in channels}
        setpoints = {
            address
            for address, channel in self._channels.items()
            if channel.record.engine_role == "setpoint"
        }
        self._held = {name: float(value) for name, value in (held or {}).items()}
        for name in self._held:
            if name not in setpoints:
                raise KeyError(f"{name} is not a setpoint of the model")
        self._physics(self._held)
        self._optics_errors: tuple[type[Exception], ...] = (interface.OpticsCalculationError,)
        self._backend = backend.SimulatorBackend(
            name=library.ENGINE,
            acc=simulator.PyATAcceleratorSimulator(
                at_lattice=_kickable(lattice, self._channels.values())
            ),
        )
        self._variables: dict[str, Variable] = {
            address: ScalarVariable(name=address, read_only=address not in setpoints)
            for address in self._channels
        }
        self._cause: str | None = None
        self.reset()

    @property
    def supported_variables(self) -> dict[str, Variable]:
        """Every wired channel; only setpoints are writable."""
        return self._variables

    @property
    def solved(self) -> bool:
        """Whether the lattice as set has a closed orbit."""
        return self._optics() is not None

    @property
    def readings(self) -> frozenset[str]:
        """The orbit, twiss and tune addresses: the ones with no value while unsolved."""
        return frozenset(
            address
            for address, channel in self._channels.items()
            if channel.record.result is not None
        )

    def undefined(self) -> tuple[str, frozenset[str]] | None:
        """``None`` while the lattice has a closed orbit; else the cause and :attr:`readings`."""
        if self.solved:
            return None
        return self._cause or _NO_OPTICS, self.readings

    def require_solve(self) -> None:
        """Raise :class:`NoClosedOrbit` naming the cause unless the lattice is solved."""
        if not self.solved:
            raise NoClosedOrbit(self._cause or _NO_OPTICS)

    def reset(self) -> None:
        """The deck's lattice again, then every held start value."""
        self._cause = None
        library.run(self._backend.reinit())
        if self._held:
            self._set(dict(self._held))

    def _physics(self, values: Mapping[str, Any]) -> dict[str, float]:
        """Each value's physics value; :class:`RequestRefused` for one not finite."""
        physics: dict[str, float] = {}
        for name, value in values.items():
            mapped = self._channels[name].physics(float(value))
            if not math.isfinite(mapped):
                raise RequestRefused(
                    f"{name}: {value!r} maps to {mapped!r}; a setpoint takes a finite value"
                )
            physics[name] = mapped
        return physics

    def _set(self, values: dict[str, Any]) -> None:
        # Every value is checked before the lattice changes, so a refused
        # write leaves the model as it was.
        physics = self._physics(values)
        # dt4acc-lib refuses every write after a failed solve until it is
        # cleared; here a write is what may bring the solve back.
        state = self._backend.model
        if state.is_error() or state.is_acknowledged():
            state.clear()
        self._cause = None
        for name, value in physics.items():
            record = self._channels[name].record
            library.run(self._backend.set(record.element, record.property, value))

    def _get(self, names: list[str]) -> dict[str, Any]:
        results: dict[str, Any] = {}
        values: dict[str, Any] = {}
        for name in names:
            channel = self._channels[name]
            record = channel.record
            if record.property is not None:
                physics = float(library.run(self._backend.read(record.element, record.property)))
            else:
                physics = self._result(record, results)
            values[name] = channel.hardware(physics)
        return values

    def _optics(self) -> Any:
        """dt4acc-lib's solved optics, or ``None``, keeping the cause of a failed solve."""
        import at

        try:
            _, _, optics = self._backend.get_optics()
        except Exception as error:
            # dt4acc-lib enters its error state on any exception of the solve
            # and re-raises it; later calls return no optics without the
            # cause, so it is kept here. pyAT's unstable-ring error is stated
            # as it is; any other names its type.
            if isinstance(error, (at.AtError, *self._optics_errors)):
                text = " ".join(str(error).split())
                self._cause = f"no closed orbit for the lattice as set: {text}"
            else:
                self._cause = f"no solve for the lattice as set: {error_text(error)}"
            return None
        return optics

    def _result(self, record: WiredRecord, results: dict[str, Any]) -> float:
        """One orbit, twiss or tune value in physics units; NaN while unsolved."""
        if "solved" not in results:
            results["solved"] = self._optics() is not None
        if not results["solved"]:
            return math.nan
        if record.result == "tune":
            tune = self._read(results, "tune", "transversal")
            return math.nan if tune is None else float(getattr(tune, str(record.axis)))
        if record.result == "orbit":
            track = self._read(results, "track", "pos")
            if track is None:
                return math.nan
            return float(getattr(track.track[record.index], str(record.axis)))
        twiss = self._read(results, "twiss", "parameters")
        if twiss is None:
            return math.nan
        plane = getattr(twiss.twiss[record.index], str(record.axis))
        return float(getattr(plane, str(record.parameter)))

    def _read(self, results: dict[str, Any], device: str, prop: str) -> Any:
        """One dt4acc-lib result element, read once per ``get``."""
        if device not in results:
            results[device] = library.run(self._backend.read(device, prop))
        return results[device]
