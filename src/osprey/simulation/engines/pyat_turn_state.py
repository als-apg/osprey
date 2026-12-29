"""The turn state of a turn-by-turn ring, and the model that holds it (contract C8).

The injected beam's settings (``offset_<coordinate>``, ``mismatch_<plane>``)
are plain held settings, not turn state: every shot reads the values the
model holds for them, beside the block's launch, optics and jitter. So is the
``shot_turns`` setting: every shot tracks the turns it holds, or the block's
``turns`` on a ring that wires none.

One :class:`TurnState` per turn-by-turn ring model: per monitor element an
armed flag, the count of the shots it recorded and its three turn arrays
(``x``, ``y``, ``sum``, each ``trigger_sample + turns`` samples), the
read-outs of the last shot (the turns it was tracked for, the turns the beam
survived, the monitors it reached on the first turn, and how the shot ended, a
:class:`ShotStatus`),
the charge the last tracked shot brought to each element a record watches,
the inputs last delivered and the ones before them, and the "arrays emitted, not
yet drained" flag. It is model state, not settings: ``set``, restore and
replay never reach it, and a ``reset`` returns it to its start values.

The variables of the ``armed``, shot read-out and turn-array records
read it live (:class:`~osprey.simulation.engines.pyat_variables.TurnStateVariable`,
:class:`~osprey.simulation.engines.pyat_variables.TurnArrayVariable`); the
shot handling of the engine's time-contract functions writes it.
:class:`TurnByTurnModel` is the model a turn-by-turn ring is built as: it
creates the state from the variables its wiring declares, binds them to it
and serves them from it; :func:`turn_state_of` finds the state of any model.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import numpy as np

from osprey.simulation.engines.pyat_model import SINGLE_PASS, PyATLatticeModel
from osprey.simulation.engines.pyat_turn_settings import (
    ARMED_WORD,
    BEAM_SIGNALS,
    DELIVERY_DELAY,
    ELEMENT_CHARGE,
    MISMATCH_SIGNALS,
    MONITOR_SIGNALS,
    OFFSET_SIGNALS,
    PULSED_KICK,
    RECORD_COUNT,
    SHOT_FAULT,
    SHOT_SIGNALS,
    SHOT_TURNS,
    ShotFault,
)
from osprey.simulation.engines.pyat_variables import (
    TurnArrayVariable,
    TurnSetpointVariable,
    TurnStateVariable,
)
from osprey_connectors.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable, Iterable, Mapping

    import at
    from lume.variables import Variable

    from osprey.simulation.engines.pyat_pickup import Pickup
    from osprey.simulation.engines.pyat_turn_settings import TurnSettings
    from osprey.simulation.engines.pyat_turns import TurnReading

logger = get_logger("simulation_turn_by_turn")

#: The signal of a monitor's arm setting.
_ARM = "arm"


class ShotStatus(IntEnum):
    """How a ring's last shot ended: the value of its ``shot_status`` record.

    Attributes:
        NONE: No shot was taken since the start or the last reset.
        TRACKED: The shot was tracked and read out, whatever became of the
            beam: ``turns_survived`` and ``monitors_reached`` say how far it
            got.
        NOT_SET_UP: The shot's bunch could not be set up from the ring's
            state and settings
            (:class:`~osprey.simulation.engines.pyat_turns.ShotSetupError`),
            so nothing was tracked.
        ERROR: The tracking or the read-out raised an error nobody expects.
    """

    NONE = 0
    TRACKED = 1
    NOT_SET_UP = 2
    ERROR = 3


def _zeros(samples: int) -> np.ndarray:
    return np.zeros(samples, dtype=np.float64)


@dataclass
class MonitorTurns:
    """One monitor element's part of the turn state.

    Attributes:
        armed: Whether the monitor is armed for the next shot.
        x: Horizontal position per sample.
        y: Vertical position per sample.
        sum: Sum signal per sample.
        records: The shots the monitor recorded since the start or the last
            reset; it rises with the drop of ``armed``.
    """

    armed: bool
    x: np.ndarray
    y: np.ndarray
    sum: np.ndarray
    records: int = 0

    @classmethod
    def at_start(cls, samples: int) -> MonitorTurns:
        """Unarmed, every array zeros of ``samples``."""
        return cls(armed=False, x=_zeros(samples), y=_zeros(samples), sum=_zeros(samples))

    def array(self, signal: str) -> np.ndarray:
        """The array a turn signal (``turn_x``, ``turn_y``, ``turn_sum``) names."""
        return {"turn_x": self.x, "turn_y": self.y, "turn_sum": self.sum}[signal]


@dataclass(frozen=True)
class Delivery:
    """What a monitor read of a shot and has not delivered yet.

    Attributes:
        due: The epoch second it is delivered from.
        x: Horizontal position per sample.
        y: Vertical position per sample.
        sum: Sum signal per sample.
    """

    due: float
    x: np.ndarray
    y: np.ndarray
    sum: np.ndarray


@dataclass
class TurnState:
    """The turn state of one turn-by-turn ring model.

    Attributes:
        settings: The ring's turn-by-turn settings block.
        monitors: Each wired monitor element's armed flag and arrays, keyed by
            the element's name.
        turns_tracked: The turns the last shot was tracked for, whatever
            became of the beam; ``0`` at start and for a shot that was not
            tracked.
        turns_survived: The last turn of the last shot on which a particle
            was alive at the last of the monitors that read the shot, in
            ring order from the injection
            (:attr:`~osprey.simulation.engines.pyat_turns.TurnReading.turns_survived`);
            ``0`` at start and for a shot that was not tracked.
        monitors_reached: How many of the monitors that read the last shot
            saw a particle alive on its first turn; ``0`` at start and for a
            shot that was not tracked.
        shot_status: How the last shot ended, a :class:`ShotStatus`.
        charges: Each watched element's name -> the charge the last tracked
            shot brought to it; ``0`` at start. A shot that was not tracked
            measured nothing and leaves it.
        inputs: The inputs last delivered, input signal -> value; ``None``
            before the first delivery.
        previous_inputs: The delivery before that; ``None`` until there is
            one.
        emitted_pending: What a shot left was emitted and not yet drained.
        drop_pending: Those arrays were drained; the next advance drops the
            armed flags of the monitors that read the shot.
        delivery_pending: A delivery arrived that no advance has looked at
            for a shot yet.
        baseline: The last delivery was a starting point: nothing is
            compared against what was held before it.
        spent: The monitors whose arrays hold a shot whose armed flag has
            not dropped yet; a new shot does not reach them.
        silent: Those of them that delivered nothing: their flags drop and
            their counts stay.
        waiting: Each monitor whose arrays of a delayed shot are still to
            come -> those arrays; a new shot does not reach it.
        delivered: The monitors whose arrays came late and whose count has not
            risen yet; a new shot does not reach them either.
        counted: The monitors whose count of a delayed shot rose and whose
            names were not drained yet. A new shot does not reach them: it
            could replace the arrays while a client still reads them.
        untaken: The last step of a delayed shot emitted names not drained
            yet, so its next step waits.
        shot_time: The epoch second of the advance that tracked the last
            shot; ``None`` before one.
        now: The latest epoch second an advance saw; ``None`` before one.
        emitted: The event channels changed since the last drain, in
            first-change order.
    """

    settings: TurnSettings
    monitors: dict[str, MonitorTurns] = field(default_factory=dict)
    turns_tracked: int = 0
    turns_survived: int = 0
    monitors_reached: int = 0
    shot_status: int = ShotStatus.NONE
    charges: dict[str, float] = field(default_factory=dict)
    inputs: Mapping[str, float] | None = None
    previous_inputs: Mapping[str, float] | None = None
    emitted_pending: bool = False
    drop_pending: bool = False
    delivery_pending: bool = False
    baseline: bool = False
    spent: set[str] = field(default_factory=set)
    silent: set[str] = field(default_factory=set)
    waiting: dict[str, Delivery] = field(default_factory=dict)
    delivered: set[str] = field(default_factory=set)
    counted: set[str] = field(default_factory=set)
    untaken: bool = False
    shot_time: float | None = None
    now: float | None = None
    emitted: dict[str, None] = field(default_factory=dict)

    @classmethod
    def at_start(
        cls, settings: TurnSettings, monitors: Iterable[str], watched: Iterable[str] = ()
    ) -> TurnState:
        """The start state of a ring whose wiring names ``monitors`` and watches elements."""
        samples = settings.samples
        return cls(
            settings=settings,
            monitors={name: MonitorTurns.at_start(samples) for name in sorted(set(monitors))},
            charges=dict.fromkeys(watched, 0.0),
        )

    def reset(self) -> None:
        """Return every field but the settings to its start value, in place.

        In place, so every variable bound to the state keeps reading it.
        """
        start = TurnState.at_start(self.settings, self.monitors, self.charges)
        for state_field in fields(self):
            setattr(self, state_field.name, getattr(start, state_field.name))

    def take(self, inputs: Mapping[str, float], *, baseline: bool) -> None:
        """Store one delivery, input signal -> value; the next advance looks at it.

        The delivery before becomes :attr:`previous_inputs`. A baseline, or
        the first delivery, is a starting point.
        """
        self.previous_inputs = self.inputs
        self.inputs = dict(inputs)
        self.baseline = baseline or self.previous_inputs is None
        self.delivery_pending = True

    def shot(self) -> int | None:
        """The shot value the pending delivery carries, or ``None`` for no shot.

        A shot is a rise of the ``shot`` input against the previous delivery,
        outside a baseline (decision CF-10). The delivery is consumed: a
        second call finds none.
        """
        if not self.delivery_pending:
            return None
        self.delivery_pending = False
        if self.baseline or self.inputs is None or self.previous_inputs is None:
            return None
        now, before = self.inputs.get("shot"), self.previous_inputs.get("shot")
        if now is None or before is None or not float(now) > float(before):
            return None
        return int(now)

    def drop(
        self,
        armed_names: Mapping[str, Iterable[str]],
        count_names: Mapping[str, Iterable[str]],
    ) -> None:
        """Apply a pending drop: count the shot and unarm on every spent monitor.

        Every count is emitted but a silent monitor's, which stays; an armed
        flag only where it changes, for a client may have disarmed the monitor
        since the shot.
        """
        if not self.drop_pending:
            return
        self.drop_pending = False
        for name in sorted(self.spent):
            monitor = self.monitors[name]
            if name not in self.silent:
                monitor.records += 1
                self.emit(count_names.get(name, ()))
            if monitor.armed:
                monitor.armed = False
                self.emit(armed_names.get(name, ()))
        self.spent = set()
        self.silent = set()

    def capture(
        self,
        monitors: Iterable[str],
        arrays: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        delay: float,
        armed_names: Mapping[str, Iterable[str]],
    ) -> None:
        """Unarm the ``monitors`` of a delayed shot at once and hold their ``arrays`` back.

        A monitor without arrays delivers nothing, so nothing waits for it.
        """
        assert self.now is not None
        for name in monitors:
            self.monitors[name].armed = False
            self.emit(armed_names.get(name, ()))
        for name, (x, y, total) in arrays.items():
            self.waiting[name] = Delivery(self.now + delay, x, y, total)
        self.untaken = True

    def deliver(
        self,
        array_names: Mapping[str, Mapping[str, str]],
        count_names: Mapping[str, Iterable[str]],
    ) -> None:
        """Take the next step of the delayed shots: count what was delivered, deliver what is due.

        Nothing while the names of the step before were not drained, so a
        client sees the flag drop, then the arrays, then the count. The armed
        flag is not touched: a client may have armed the monitor again.
        """
        if self.untaken or self.now is None:
            return
        for name in sorted(self.delivered):
            self.monitors[name].records += 1
            self.emit(count_names.get(name, ()))
        due = sorted(name for name, delivery in self.waiting.items() if delivery.due <= self.now)
        for name in due:
            monitor, delivery = self.monitors[name], self.waiting.pop(name)
            monitor.x, monitor.y, monitor.sum = delivery.x, delivery.y, delivery.sum
            self.emit(array_names.get(name, {}).values())
        self.untaken = bool(self.delivered or due)
        self.counted = self.delivered
        self.delivered = set(due)

    def emit(self, names: Iterable[str]) -> None:
        """Mark ``names`` changed, keeping the order they first changed in."""
        for name in names:
            self.emitted[name] = None

    def drain(self) -> list[str]:
        """The names changed since the last drain, cleared.

        The drop of a drained shot is now pending, where a monitor recorded
        it, and a delayed one may take its next step.
        """
        names = list(self.emitted)
        self.emitted = {}
        self.untaken = False
        if self.emitted_pending:
            self.emitted_pending = False
            self.drop_pending = bool(self.spent)
        return names

    def deadline(self) -> float | None:
        """The epoch second the earliest pending step is due from, or ``None``.

        The shot's time while its names or its drop are pending. A step of a
        delayed shot is due at the latest advance while the names of the step
        before, or a count, are pending; the next delivery is due at its time,
        never before the latest advance.
        """
        due = []
        if (self.emitted_pending or self.drop_pending) and self.shot_time is not None:
            due.append(self.shot_time)
        if self.now is not None:
            if self.untaken or self.delivered:
                due.append(self.now)
            elif self.waiting:
                due.append(max(self.now, min(each.due for each in self.waiting.values())))
        return min(due, default=None)


def _monitor_of(variable: Any) -> str | None:
    """The monitor element a turn variable reads or arms, or ``None``."""
    turn = isinstance(variable, (TurnStateVariable, TurnArrayVariable, TurnSetpointVariable))
    return variable.monitor if turn and variable.signal in MONITOR_SIGNALS else None


class TurnByTurnModel(PyATLatticeModel):
    """A turn-by-turn ring: a tolerant pyat model that holds a :class:`TurnState`.

    It is a :class:`~osprey.simulation.engines.pyat_model.PyATLatticeModel`
    in every respect, plus one turn state built from the turn records its
    channels declare -- one :class:`MonitorTurns` per monitor element an
    ``arm``, ``armed`` or turn-array record names. Every turn-state variable
    is bound to that state and read from it on every read, so a change the
    shot handling makes shows at once, with no solve. :meth:`reset` returns
    the state to its start values beside the settings.

    Attributes:
        turn_state: The ring's turn state.
    """

    def __init__(
        self,
        lattice: at.Lattice,
        channels: Iterable[Variable],
        *,
        turn_settings: TurnSettings,
        model_id: str = "",
        **kwargs: Any,
    ) -> None:
        """Build the turn state, bind the turn variables to it, and adopt every channel.

        Args:
            lattice: As for ``PyATLatticeModel``.
            channels: As for ``PyATLatticeModel``, turn variables among them.
            turn_settings: The ring's turn-by-turn settings block.
            model_id: The model's id, which keys each shot's jitter.
            **kwargs: ``PyATLatticeModel``'s keywords.

        Raises:
            UnknownElementError: a turn record names a monitor the lattice
                does not hold exactly once.
            ValueError: a turn record's element is not an ``at.Monitor``;
                otherwise as ``PyATLatticeModel``.
        """
        channels = list(channels)
        monitors = [name for name in map(_monitor_of, channels) if name is not None]
        charges = [
            variable
            for variable in channels
            if isinstance(variable, TurnStateVariable) and variable.signal == ELEMENT_CHARGE
        ]
        self.turn_state = TurnState.at_start(
            turn_settings, monitors, [str(variable.monitor) for variable in charges]
        )
        self._charge_names: dict[str, str] = {
            variable.name: str(variable.monitor) for variable in charges
        }
        self._turn_names: frozenset[str] = frozenset(
            variable.name
            for variable in channels
            if isinstance(variable, (TurnStateVariable, TurnArrayVariable))
        )
        self.model_id = model_id
        self._arms: dict[str, TurnSetpointVariable] = {}
        # A monitor's flag and its status word change together, its count apart.
        self._armed_names: dict[str, list[str]] = {}
        self._count_names: dict[str, list[str]] = {}
        self._array_names: dict[str, dict[str, str]] = {}
        self._shot_names: list[str] = []
        self._beam_names: dict[str, str] = {
            variable.signal: variable.name
            for variable in channels
            if isinstance(variable, TurnSetpointVariable) and variable.signal in BEAM_SIGNALS
        }
        self._shot_turns_name: str | None = next(
            (
                variable.name
                for variable in channels
                if isinstance(variable, TurnSetpointVariable) and variable.signal == SHOT_TURNS
            ),
            None,
        )
        self._kicks: list[TurnSetpointVariable] = [
            variable
            for variable in channels
            if isinstance(variable, TurnSetpointVariable) and variable.signal == PULSED_KICK
        ]
        self._fault_names: dict[str, str] = {
            str(variable.monitor): variable.name
            for variable in channels
            if isinstance(variable, TurnSetpointVariable) and variable.signal == SHOT_FAULT
        }
        self._delay_names: list[str] = [
            variable.name
            for variable in channels
            if isinstance(variable, TurnSetpointVariable) and variable.signal == DELIVERY_DELAY
        ]
        for variable in channels:
            if isinstance(variable, (TurnStateVariable, TurnArrayVariable)):
                variable.bind(self.turn_state)
            if isinstance(variable, TurnSetpointVariable) and variable.signal == _ARM:
                self._arms[variable.name] = variable
            elif isinstance(variable, TurnStateVariable) and variable.signal in (
                "armed",
                ARMED_WORD,
            ):
                self._armed_names.setdefault(str(variable.monitor), []).append(variable.name)
            elif isinstance(variable, TurnStateVariable) and variable.signal == RECORD_COUNT:
                self._count_names.setdefault(str(variable.monitor), []).append(variable.name)
            elif isinstance(variable, TurnStateVariable) and variable.signal in SHOT_SIGNALS:
                self._shot_names.append(variable.name)
            elif isinstance(variable, TurnArrayVariable):
                self._array_names.setdefault(variable.monitor, {})[variable.signal] = variable.name
        #: The settings on bool channels, whose number the model holds.
        self._switches: dict[str, TurnSetpointVariable] = {
            variable.name: variable
            for variable in channels
            if isinstance(variable, TurnSetpointVariable) and variable.labels is not None
        }
        self._pickups: dict[str, Pickup] = {
            name: pickup
            for name in dict.fromkeys(monitors)
            if (pickup := turn_settings.pickup_of(name)) is not None
        }
        kwargs["sum_buttons"] = {name: pickup.buttons for name, pickup in self._pickups.items()}
        super().__init__(lattice, channels, **kwargs)

    def reset(self) -> None:
        """Return every setting to its default and the turn state to its start."""
        super().reset()
        self.turn_state.reset()

    def undefined(self) -> tuple[str | None, frozenset[str]] | None:
        """The readings with no value while there is no closed orbit, and no reason.

        A turn-by-turn ring tracks its particle from the launch whatever the
        lattice does, so a lattice with no closed orbit is a state it is built
        to serve: the readings of the closed orbit have no value, and the
        model is doing what its settings ask. It therefore names those
        readings and gives ``None`` for the reason, which leaves the model's
        status as it is. No turn-by-turn reading is among the names.
        """
        stated = super().undefined()
        return None if stated is None else (None, stated[1])

    # -- the time contract (decisions Arm, CF-6, CF-10, M4, RF) --------------------

    def take_inputs(self, inputs: Mapping[str, float], *, baseline: bool) -> None:
        """Store one delivery, input signal -> value; only the next advance acts on it."""
        self.turn_state.take(inputs, baseline=baseline)

    def advance(self, t_s: float) -> None:
        """Apply a pending drop and what is due of delayed shots, then track the pending shot, if any.

        The drop of a drained shot comes first, so a shot in the same advance
        finds those monitors unarmed. A shot reaches only the monitors armed
        and not still holding an undrained shot or waiting for a delayed one's
        arrays and count, but for those whose shot
        fault keeps the trigger from them. With none it is tracked for
        the elements whose charge is read, and consumed where there is none.
        One advance sees one delivery and tracks at most once.
        """
        state = self.turn_state
        if state.now is None or t_s > state.now:
            state.now = t_s
        state.drop(self._armed_names, self._count_names)
        state.deliver(self._array_names, self._count_names)
        shot = state.shot()
        if shot is None:
            return
        faults = self._shot_faults()
        busy = state.spent | state.waiting.keys() | state.delivered | state.counted
        monitors = [
            name
            for name, turns in state.monitors.items()
            if turns.armed and name not in busy and faults.get(name) is not ShotFault.NO_TRIGGER
        ]
        if not monitors and not state.charges:
            return
        self._take_shot(monitors, shot, faults)

    def _shot_faults(self) -> dict[str, ShotFault]:
        """Each element whose shot fault is set -> the fault."""
        held = self.get(list(self._fault_names.values())) if self._fault_names else {}
        faults = {
            name: ShotFault(int(held[address])) for name, address in self._fault_names.items()
        }
        return {name: fault for name, fault in faults.items() if fault is not ShotFault.NONE}

    def client_write(self, values: Mapping[str, Any], t_s: float) -> None:
        """Arm or disarm each monitor whose ``arm`` record ``values`` holds.

        ``set`` has already stored the values; only this call arms. A monitor
        whose armed flag changes emits its ``armed`` and ``armed_word`` records.
        """
        self.advance(t_s)
        state = self.turn_state
        for name, value in values.items():
            arm = self._arms.get(name)
            if arm is None:
                continue
            monitor = str(arm.monitor)
            armed = arm.number(value) != 0.0
            turns = state.monitors[monitor]
            if turns.armed != armed:
                turns.armed = armed
                state.emit(self._armed_names.get(monitor, ()))

    def next_deadline(self) -> float | None:
        """When the earliest pending step of a shot is due (:meth:`TurnState.deadline`)."""
        return self.turn_state.deadline()

    def emitted(self) -> list[str]:
        """The event channels changed since the last call, in first-change order, cleared."""
        return self.turn_state.drain()

    def _take_shot(self, monitors: list[str], shot: int, faults: Mapping[str, ShotFault]) -> None:
        """Track ``shot``, write the monitors' arrays and the shot's read-outs, and emit them.

        The handshake completes whatever happens (CF-10), and the shot's
        status says what did. A bunch that cannot be set up is the ring's
        state, logged as a warning with its reason; any other error is a
        defect, logged as an error with its traceback. Either leaves the
        monitors' arrays at their start values and the other read-outs at 0,
        and measured no charge: an element's charge keeps the value of the
        shot before and is not emitted. The same holds, whatever the status,
        for the charge of an element with a shot fault and for the arrays of a
        monitor that delivers nothing, which the shot's read-outs count all
        the same. A shot is tracked for the turns the ``shot_turns`` setting
        holds, one no monitor reads for its first turn alone, the one an
        element's charge is read on.

        With a delivery delay the arrays wait, those of a shot that failed
        too; the read-outs and the charges are the shot's own and do not.
        """
        from osprey.simulation.engines.pyat_turns import ShotSetupError

        state = self.turn_state
        settings = state.settings
        samples = settings.samples
        arrays = {name: (_zeros(samples), _zeros(samples), _zeros(samples)) for name in monitors}
        charge = float((state.inputs or {}).get("charge", 0.0))
        turns = survived = reached = 0
        needed = 0
        try:
            asked = self._shot_turns()
            needed = asked if monitors else 1
            arrays, reading = self._track(monitors, shot, charge, needed)
        except ShotSetupError as error:
            status = ShotStatus.NOT_SET_UP
            logger.warning(f"{self.model_id}: shot {shot} could not be set up: {error}")
        except Exception:
            status = ShotStatus.ERROR
            logger.error(
                f"{self.model_id}: shot {shot} failed on an unexpected error", exc_info=True
            )
        else:
            status = ShotStatus.TRACKED
            turns = needed
            survived, reached = reading.turns_survived, reading.monitors_reached
            for name, share in zip(state.charges, reading.passed, strict=True):
                if name not in faults:
                    state.charges[name] = charge * float(share)
            state.emit(
                name for name, element in self._charge_names.items() if element not in faults
            )
        silent = [name for name in monitors if name in faults]
        delay = (
            float(self.get(self._delay_names)[self._delay_names[0]]) if self._delay_names else 0.0
        )
        for name in monitors:
            if name in silent or delay > 0.0:
                continue
            turns_of = state.monitors[name]
            turns_of.x, turns_of.y, turns_of.sum = arrays[name]
            wired = self._array_names.get(name, {})
            state.emit(
                wired[signal] for signal in ("turn_x", "turn_y", "turn_sum") if signal in wired
            )
        state.turns_tracked = turns
        state.turns_survived = survived
        state.monitors_reached = reached
        state.shot_status = status
        state.emit(self._shot_names)
        if delay > 0.0:
            read = {name: arrays[name] for name in monitors if name not in silent}
            state.capture(monitors, read, delay, self._armed_names)
            return
        state.spent.update(monitors)
        state.silent.update(silent)
        state.emitted_pending = True
        state.shot_time = state.now

    def _shot_turns(self) -> int:
        """The turns the next shot tracks: the ``shot_turns`` setting, else the block's.

        Raises:
            ShotSetupError: the setting is not a whole number from 1 to the
                block's ``turns``, the turns the arrays are sized for.
        """
        from osprey.simulation.engines.pyat_turns import ShotSetupError

        most = self.turn_state.settings.turns
        if self._shot_turns_name is None:
            return most
        held = float(self.get([self._shot_turns_name])[self._shot_turns_name])
        if not (np.isfinite(held) and held == int(held) and 1 <= int(held) <= most):
            raise ShotSetupError(
                f"{self._shot_turns_name} holds {held:g} turns; a shot tracks a whole "
                f"number from 1 to {most}"
            )
        return int(held)

    def _track(
        self, monitors: list[str], shot: int, charge: float, turns: int
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], TurnReading]:
        """Each monitor's ``(x, y, sum)`` arrays for a shot tracked ``turns`` turns, and its reading."""
        from osprey.simulation.engines import pyat_turn_readout, pyat_turns
        from osprey.simulation.engines.pyat_errors import button_gains, sum_gain
        from osprey.simulation.engines.pyat_variables import pilot_tone_on, rf_on

        state = self.turn_state
        settings = state.settings
        previous = state.previous_inputs or {}
        lattice = self.lattice.deepcopy()
        pyat_turns.write_declared_apertures(lattice, settings.aperture, settings.apertures)
        beam = self.get(list(self._beam_names.values())) if self._beam_names else {}
        held = {signal: float(beam[name]) for signal, name in self._beam_names.items()}
        offset = [held.get(signal, 0.0) for signal in OFFSET_SIGNALS]
        mismatch = [
            held.get(signal, factor)
            for signal, factor in zip(MISMATCH_SIGNALS, settings.mismatch, strict=True)
        ]
        written = self.get([kick.name for kick in self._kicks]) if self._kicks else {}
        pulsed = [
            pyat_turns.PulsedKick(
                self.simulator.unique_element_index(str(kick.monitor)),
                int(kick.plane or 0),
                kick.scale * float(written[kick.name]),
                kick.pulse,
            )
            for kick in self._kicks
        ]
        if any(
            (settings.emittance_x, settings.emittance_y, settings.sigma_delta, settings.sigma_z)
        ):
            shape = pyat_turns.declared_bunch(
                lattice,
                settings.injection_index,
                settings.particles,
                emittance_x=settings.emittance_x,
                emittance_y=settings.emittance_y,
                sigma_delta=settings.sigma_delta,
                sigma_z=settings.sigma_z,
                beta=settings.twiss.beta,
                alpha=settings.twiss.alpha,
                dispersion=settings.twiss.dispersion,
                mismatch=mismatch,
            )
        else:
            shape = np.zeros((6, settings.particles), dtype=np.float64)
        reading = pyat_turns.track_shot(
            lattice,
            settings.injection_index,
            [self.simulator.unique_element_index(name) for name in monitors],
            settings.launch,
            turns,
            shape=shape,
            key=self.model_id,
            shot=shot,
            jitter=settings.jitter,
            offset=offset,
            pulsed=pulsed,
            processes=settings.processes,
            watched=[self.simulator.unique_element_index(name) for name in state.charges],
        )
        stored_current = float(previous.get("stored_current", 0.0))
        beam_on, tone_on = rf_on(self), pilot_tone_on(self)
        arrays = {}
        for row, name in enumerate(monitors):
            wired = self._array_names.get(name, {})
            x_address, y_address, sum_address = (
                wired.get(signal, f"{self.model_id}/{name}/{signal}")
                for signal in ("turn_x", "turn_y", "turn_sum")
            )
            addresses = (x_address, y_address, sum_address)
            element = self.simulator.element(name)
            pickup = self._pickups.get(name)
            level = settings.level_of(name)
            x, y, total = pyat_turn_readout.monitor_turn_arrays(
                alive=reading.alive[row],
                centroid_x=reading.x[row],
                centroid_y=reading.y[row],
                trigger_sample=settings.trigger_sample,
                charge=charge,
                stored_current=stored_current,
                rf_on=beam_on,
                tone_on=tone_on,
                addresses=addresses,
                shot=shot,
                readout=settings.readout,
                errors=self._errors(name, x_address, y_address, shot),
                sum_gain=sum_gain(element, 1.0 if level is None else level.sum),
                pickup=pickup,
                button_gains=None
                if pickup is None
                else button_gains(
                    element, pickup.buttons, None if level is None else level.buttons
                ),
                samples=settings.samples,
                beam_leaves=self.solve == SINGLE_PASS,
            )
            if settings.position_scale != 1.0:
                x, y = x * settings.position_scale, y * settings.position_scale
            arrays[name] = (x, y, total)
        return arrays, reading

    def _errors(
        self, monitor: str, x_address: str, y_address: str, shot: int
    ) -> Callable[[np.ndarray, np.ndarray], tuple[Any, Any]]:
        """What ``monitor`` reads of a shot's beam positions, as a function of the (x, y) pair.

        The read-out errors its element carries
        (:func:`~osprey.simulation.engines.pyat_errors.monitor_reads`), the
        ones its orbit readings are read through. A noise error is drawn per
        sample, keyed on the position array's address and the shot.
        """
        from osprey.simulation.engines.pyat_errors import monitor_reads
        from osprey.simulation.engines.pyat_turn_readout import FAULT_NOISE_SUBKEY, sample_draws

        addresses = {"x": x_address, "y": y_address}
        samples = self.turn_state.settings.samples

        def normals(axis: str) -> np.ndarray:
            return sample_draws(addresses[axis], FAULT_NOISE_SUBKEY, shot, samples)

        def errors(x: np.ndarray, y: np.ndarray) -> tuple[Any, Any]:
            return monitor_reads(self, monitor, x, y, normals=normals)

        return errors

    def _validate_binding(self, name: str, variable: Variable) -> None:
        """Check a turn variable's element; defer everything else."""
        monitor = _monitor_of(variable)
        if monitor is not None:
            import at as pyat

            index = self.simulator.unique_element_index(monitor)
            if not isinstance(self.lattice[index], pyat.Monitor):
                raise ValueError(f"variable {name!r} names {monitor!r}, which is not a monitor")
        if isinstance(variable, TurnStateVariable):
            if variable.signal == ELEMENT_CHARGE:
                self.simulator.unique_element_index(str(variable.monitor))
            return
        super()._validate_binding(name, variable)

    def _set(self, values: dict[str, Any]) -> None:
        """Apply a batch as the base does, a bool channel's value as its number."""
        super()._set(
            {
                name: self._switches[name].number(value) if name in self._switches else value
                for name, value in values.items()
            }
        )

    def _get(self, names: list[str]) -> dict[str, Any]:
        """Serve turn-state variables from the state, live; the rest as the base does.

        A setting on a bool channel reads its label.
        """
        served = super()._get([name for name in names if name not in self._turn_names])
        for name in served.keys() & self._switches.keys():
            served[name] = self._switches[name].label(served[name])
        variables = self.supported_variables
        return {
            name: variables[name]._get(self.simulator) if name in self._turn_names else served[name]
            for name in names
        }


def turn_state_of(model: Any) -> TurnState | None:
    """A model's turn state, or ``None`` for a model that is not a turn-by-turn ring."""
    return model.turn_state if isinstance(model, TurnByTurnModel) else None


__all__ = [
    "MonitorTurns",
    "ShotStatus",
    "TurnByTurnModel",
    "TurnState",
    "turn_state_of",
]
