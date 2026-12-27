"""``ConnectorEnvironment``: an environment file, driven over OSPREY connectors.

The core's own environment. It knows nothing facility-specific: variables are
setpoint/readback channel pairs, observables are a channel or a reduction over
channels, and every read and write goes through :class:`ConnectorInterface`.
Facility plugins that need more (shot gating, composite physics objectives,
machine checks) implement ``EnvironmentProtocol`` themselves.

The control target is a property of the *call*, not of the environment: the
config dict carries ``control_target`` (``va``, ``standin`` or ``live``) and
optionally ``execution_mode: readonly``. Metadata (variables, observables,
objectives) needs neither, so listing and bounds resolution work without a
target; the first channel access without one is refused.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal, TypeGuard

from osprey_optimizer.models.enums import EnvironmentType
from osprey_optimizer.models.exceptions import (
    CancellationError,
    EvaluationError,
    InterfaceError,
    MoveInterrupted,
    ObservableNotFoundError,
    VariableOutOfBoundsError,
    WriteRefusedError,
)
from osprey_optimizer.models.exceptions import ConnectionError as OptimizerConnectionError
from osprey_optimizer.models.exceptions import TimeoutError as OptimizerTimeoutError
from osprey_optimizer.models.protocols import (
    InterfaceProtocol,
    ObservableMetadata,
    PVObservable,
    PVReading,
    ReducedObservable,
    VariableMetadata,
)
from osprey_optimizer.models.state import KnobLeft, MoveReport

from .spec import EnvironmentFile
from .travel import TRAVEL_FRACTION, OutsideRange, next_values, writes_needed

logger = logging.getLogger(__name__)

_SETTLE_POLL_S = 0.2


def travels(env: object) -> TypeGuard[ConnectorEnvironment]:
    """Whether *env* reaches a value farther away than ``max_step`` in several writes.

    True only for the core's own environments. A plugin moves its knobs itself, so
    it does not travel, one that subclasses :class:`ConnectorEnvironment` included.
    """
    from osprey_optimizer.services.plugin_registry import _FileEnvironment

    return type(env) in (ConnectorEnvironment, _FileEnvironment)


def _smaller_steps(variables: dict[str, VariableMetadata], target: str) -> dict[str, float | None]:
    """Per knob the smaller of its own ``max_step`` and the one the limits on *target* name."""
    from .limits_state import channel_limits

    limits = channel_limits([v.setpoint_pv for v in variables.values()], target=target)
    return {
        name: min(
            (s for s in (v.max_step, limits[v.setpoint_pv].largest_step) if s is not None),
            default=None,
        )
        for name, v in variables.items()
    }


def reduce_values(kind: str, values: list[float]) -> float:
    """The reduction a ``ReducedObservable`` names, over plain floats."""
    if kind == "rms":
        return math.sqrt(sum(v * v for v in values) / len(values))
    if kind == "mean":
        return sum(values) / len(values)
    if kind == "max":
        return max(values)
    raise ValueError(f"Unknown reduction {kind!r}")


def _numeric(reading: PVReading | None) -> float | None:
    if reading is None or not reading.connected:
        return None
    v = reading.value
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        return None
    return float(v)


class _Move:
    """One move with a travelling knob: what it asks for, and what it has written so far.

    Args:
        target: Knob name to its requested value.
        max_steps: Knob name to its largest change per write, ``None`` for a knob that
            does not travel.
        margins: Knob name to its readback tolerance.
    """

    def __init__(
        self,
        target: dict[str, float],
        max_steps: dict[str, float | None],
        margins: dict[str, float],
    ) -> None:
        self.target = target
        self.max_steps = max_steps
        self.margins = margins
        self.start: dict[str, float] = {}
        self.writes = 0
        self.most_writes = 0
        self.written: dict[str, float] = {}
        self.unsure: dict[str, float] = {}
        """The value of each put that may or may not have landed."""
        self.stop: Literal[
            "write_failed",
            "write_refused",
            "readback_missing",
            "setpoint_unreadable",
            "moved_by_others",
            "setpoint_not_following",
        ] = "write_failed"
        """Why the move stops if what it does now fails."""

    def begin(self, start: dict[str, float]) -> None:
        """Take the setpoints read first, which set the most writes the move may make."""
        self.start = start
        spans = {n: abs(v - start[n]) for n, v in self.target.items()}
        self.most_writes = writes_needed(spans, self.max_steps)

    def _same_place(self, knob: str, one: float, other: float) -> bool:
        """Whether two setpoints of *knob* count as one place."""
        margin = self.margins[knob]
        if (step := self.max_steps[knob]) is not None:
            # Under half a write's change, so that a value on the way is never an end.
            margin = min(margin, TRAVEL_FRACTION * step / 4)
        return abs(one - other) <= margin

    def _places(self) -> tuple[set[str], int]:
        """Where the knobs that had a way to go may stand now, and how many those are."""
        moving = [n for n, v in self.start.items() if not self._same_place(n, v, self.target[n])]
        places: set[str] = set()
        for knob in moving:
            may_hold = [self.written.get(knob, self.start[knob])]
            if knob in self.unsure:
                may_hold.append(self.unsure[knob])
            for value in may_hold:
                if self._same_place(knob, value, self.start[knob]):
                    places.add("start")
                elif self._same_place(knob, value, self.target[knob]):
                    places.add("target")
                else:
                    places.add("between")
        return places, len(moving)

    def report(self, error: Exception) -> MoveReport:
        """The report of this move, stopped by *error*."""
        places, moving = self._places()
        # One knob that may be at its start or at its target is at one of the two points.
        # Several, some of them here and some there, are at neither.
        between = "between" in places or (moving > 1 and len(places) > 1)
        if between and self.unsure:
            where = ", and may have left the knobs between the two points"
        elif between:
            where = " with the knobs between the two points"
        elif self.unsure:
            where = ", and its last write may or may not have landed"
        elif not self.written or places == {"start"}:
            where = " before it changed a knob"
        else:
            where = " with the knobs at the requested point"
        reason = " ".join(str(error).split()).rstrip(".")
        return MoveReport(
            known=True,
            between_points=between,
            cause="cancelled" if isinstance(error, CancellationError) else self.stop,
            knobs=[
                KnobLeft(name=n, last_written=self.written.get(n), uncertain=n in self.unsure)
                for n in self.target
            ],
            detail=f"The move stopped{where}: {reason}.",
        )


class _ReadOne:
    """The awaitable ``read_channel`` the settle step reads through, over the sync interface.

    The settle step names a readback it could not read only for a
    :class:`~osprey_connectors.errors.ChannelError`; the interface reports an
    unreadable channel as its own ``ConnectionError`` / ``TimeoutError``
    (:meth:`InterfaceProtocol.read_one`), so those are restated as one.
    """

    def __init__(self, interface: InterfaceProtocol) -> None:
        self._interface = interface

    async def read_channel(self, address: str) -> PVReading:
        from osprey_connectors.errors import ChannelUnreachableError

        try:
            return self._interface.read_one(address)
        except (OptimizerConnectionError, OptimizerTimeoutError) as exc:
            raise ChannelUnreachableError(address, str(exc)) from exc


class ConnectorEnvironment:
    """``EnvironmentProtocol`` over one environment file.

    Args:
        config: ``spec``, the environment file; optionally ``control_target``,
            ``execution_mode``, ``variables`` and ``objective_name``.
        max_steps: Knob name to its largest change per write, used as given: the
            channel limits are not asked for theirs. A knob it leaves out has none, and
            neither has any knob of a readonly environment.
        interface_factory: Makes the interface from the target and the mode.
    """

    def __init__(
        self,
        config: dict[str, Any],
        *,
        max_steps: Mapping[str, float | None] | None = None,
        interface_factory: Callable[[str, str | None], InterfaceProtocol] | None = None,
    ) -> None:
        spec = config.get("spec")
        if not isinstance(spec, EnvironmentFile):
            raise TypeError("ConnectorEnvironment needs its EnvironmentFile under config['spec']")
        self._spec = spec
        self._target: str | None = config.get("control_target")
        self._mode: str | None = config.get("execution_mode")
        # The ranges are the file's own: limits are told by `limits_state`, never by a
        # changed range or a failed load.
        self._all_variables = spec.variable_metadata()
        if max_steps is not None:
            self._require_known(max_steps)
        # The largest step bounds one write, so a readonly environment, which writes
        # nothing, has none.
        if self._mode == "readonly":
            max_steps = {}
        elif max_steps is None and self._target is not None:
            max_steps = _smaller_steps(self._all_variables, self._target)
        if max_steps is not None:
            self._all_variables = {
                name: v.model_copy(update={"max_step": max_steps.get(name)})
                for name, v in self._all_variables.items()
            }
        self._held_ranges: dict[str, tuple[float, float]] = {}
        self._observables = spec.observable_metadata()

        active = config.get("variables")
        if active is not None:
            self._require_known(active)
        self._active = tuple(active) if active is not None else None

        objective = config.get("objective_name") or spec.default_objective
        if objective is not None and objective not in self._observables:
            raise ValueError(f"Unknown default objective {objective!r}")
        self._default_objective = objective or self.available_objectives[0]

        self._interface_factory = interface_factory
        self._interface: InterfaceProtocol | None = None

    def _require_known(self, names: Iterable[str]) -> None:
        unknown = [n for n in names if n not in self._all_variables]
        if unknown:
            raise ValueError(f"Unknown variable(s): {unknown}")

    # -- metadata ---------------------------------------------------------

    @property
    def environment_type(self) -> EnvironmentType:
        return EnvironmentType.SIMULATION if self._target == "va" else EnvironmentType.PRODUCTION

    @property
    def variables(self) -> dict[str, VariableMetadata]:
        if self._active is None:
            return self._all_variables
        return {n: self._all_variables[n] for n in self._active}

    @property
    def observables(self) -> dict[str, ObservableMetadata]:
        return self._observables

    @property
    def available_objectives(self) -> list[str]:
        return [n for n, o in self._observables.items() if o.selectable_as_objective]

    @property
    def default_objective(self) -> str:
        return self._default_objective

    # -- granted ranges ---------------------------------------------------

    def hold_to(self, ranges: Mapping[str, tuple[float, float]]) -> None:
        """Keep the lowest and highest value a run was granted for each knob.

        A run calls it once it holds its write authorization.

        Raises:
            ValueError: A name in *ranges* is no knob of this environment.
        """
        self._require_known(ranges)
        self._held_ranges = dict(ranges)

    # -- channel access ---------------------------------------------------

    @property
    def interface(self) -> InterfaceProtocol:
        if self._interface is None:
            if self._target is None:
                raise InterfaceError(
                    "This call reaches the machine, so it must name a control_target "
                    "(va, standin or live)."
                )
            if self._interface_factory is not None:
                self._interface = self._interface_factory(self._target, self._mode)
            else:
                from .interface import ConnectorInterface

                self._interface = ConnectorInterface(self._target, self._mode)
        return self._interface

    def get_variables(self, variable_names: list[str]) -> dict[str, PVReading]:
        return self._read_variable_channels(variable_names, setpoints=False)

    def get_setpoints(self, variable_names: list[str]) -> dict[str, PVReading]:
        return self._read_variable_channels(variable_names, setpoints=True)

    def _read_variable_channels(
        self, variable_names: list[str], *, setpoints: bool
    ) -> dict[str, PVReading]:
        unknown = [n for n in variable_names if n not in self._all_variables]
        if unknown:
            raise VariableOutOfBoundsError(f"Unknown variable(s): {unknown}")
        metas = {n: self._all_variables[n] for n in variable_names}
        channels = {n: m.setpoint_pv if setpoints else m.readback_pv for n, m in metas.items()}
        readings = self.interface.read_many(list(dict.fromkeys(channels.values())))
        missing = PVReading(value=None, connected=False)
        return {name: readings.get(channel, missing) for name, channel in channels.items()}

    def set_variables(
        self,
        variable_inputs: dict[str, float],
        *,
        check_cancellation: Callable[[], None] | None = None,
    ) -> None:
        """Check bounds, write, wait for the readbacks to agree, then settle.

        The environment's bounds are checked here; the channel limits (and
        ``max_step``) are checked again by the connector on every put.

        A move travels when the environment does (:func:`travels`) and one of its
        knobs has a ``max_step``: it then takes as many writes as it needs, each
        measured from the setpoints read just before it. Any other move is one write.

        Raises:
            VariableOutOfBoundsError: A value is not allowed; nothing was written.
            MoveInterrupted: A move that travels stopped before it was finished. Its
                cause is the error that stopped it.
        """
        for name, value in variable_inputs.items():
            meta = self._all_variables.get(name)
            if meta is None:
                raise VariableOutOfBoundsError(f"Unknown variable: {name}")
            if not math.isfinite(value):
                raise VariableOutOfBoundsError(f"Variable {name} value {value} is not finite")
            if not meta.min_value <= value <= meta.max_value:
                raise VariableOutOfBoundsError(
                    f"Variable {name} value {value} is outside [{meta.min_value}, {meta.max_value}]"
                )
        max_steps = {n: self._all_variables[n].max_step for n in variable_inputs}
        if travels(self) and any(step is not None for step in max_steps.values()):
            self._travel(variable_inputs, max_steps, check_cancellation)
            return
        self.interface.set_values(self._by_setpoint(variable_inputs))
        self._verify_readbacks(variable_inputs, check_cancellation)
        self._settle(check_cancellation)

    def _by_setpoint(self, values: dict[str, float]) -> dict[str, float]:
        return {self._all_variables[n].setpoint_pv: v for n, v in values.items()}

    def _travel(
        self,
        target: dict[str, float],
        max_steps: dict[str, float | None],
        check_cancellation: Callable[[], None] | None,
    ) -> None:
        """Move to *target* in as many writes as the largest changes per write ask for."""
        for name, step in max_steps.items():
            # A limits file may state one, and no number of writes gets anywhere with it.
            if step is not None and step <= 0:
                raise WriteRefusedError(
                    f"Write to {self._all_variables[name].setpoint_pv} refused [LIMITS]: "
                    f"its largest change per write is {step}, which allows no change",
                    reason="LIMITS",
                )
            low, high = self._held_ranges.get(name, (-math.inf, math.inf))
            if not low <= target[name] <= high:
                raise VariableOutOfBoundsError(
                    f"Variable {name} value {target[name]} is outside [{low}, {high}], "
                    "the range this run may write"
                )
        interface = self.interface
        move = _Move(target, max_steps, {n: self._spec.readback_tolerance(n) for n in target})
        try:
            arrived = False
            while not arrived:
                arrived = self._make_one_write(interface, move, check_cancellation)
            self._settle(check_cancellation)
        except Exception as exc:
            raise MoveInterrupted(move.report(exc)) from exc

    def _make_one_write(
        self,
        interface: InterfaceProtocol,
        move: _Move,
        check_cancellation: Callable[[], None] | None,
    ) -> bool:
        """Read the setpoints, make the next write of *move*; whether it reached the target."""
        move.stop = "write_failed"
        if check_cancellation is not None:
            check_cancellation()

        move.stop = "setpoint_unreadable"
        read = self._read_setpoints(list(move.target))
        if not move.start:
            move.begin(read)

        try:
            values, arrived = next_values(
                read, move.target, move.max_steps, self._held_ranges, move.margins
            )
        except OutsideRange as exc:
            move.stop = "moved_by_others"
            raise EvaluationError(str(exc)) from exc
        if move.writes == move.most_writes:
            move.stop = "setpoint_not_following"
            ways = {
                n: abs(move.target[n] - read[n]) / step
                for n, step in move.max_steps.items()
                if step is not None
            }
            knob = max(ways, key=lambda n: ways[n])
            raise EvaluationError(
                f"after {move.writes} writes the setpoint of {knob} was read at "
                f"{read[knob]}, not at the requested {move.target[knob]}"
            )

        self._write_and_note(interface, move, values)
        move.stop = "readback_missing"
        self._verify_readbacks(values, check_cancellation)
        return arrived

    def _read_setpoints(self, names: list[str]) -> dict[str, float]:
        """The setpoint of every named knob; raises when one gives no number."""
        setpoints: dict[str, float] = {}
        for name, reading in self.get_setpoints(names).items():
            value = _numeric(reading)
            if value is None:
                channel = self._all_variables[name].setpoint_pv
                raise EvaluationError(f"the setpoint of {name} ({channel}) could not be read")
            setpoints[name] = value
        return setpoints

    def _write_and_note(
        self, interface: InterfaceProtocol, move: _Move, values: dict[str, float]
    ) -> None:
        """Write *values*, and note in *move* which of the puts landed."""
        from .interface import put_outcomes

        move.writes += 1
        try:
            interface.set_values(self._by_setpoint(values))
        except Exception as exc:
            move.stop = "write_refused" if isinstance(exc, WriteRefusedError) else "write_failed"
            outcomes = put_outcomes(exc)
            for name, value in values.items():
                outcome = outcomes.get(self._all_variables[name].setpoint_pv, "unknown")
                if outcome == "confirmed":
                    move.written[name] = value
                elif outcome == "unknown":
                    move.unsure[name] = value
            raise
        move.written.update(values)

    def _verify_readbacks(
        self, variable_inputs: dict[str, float], check_cancellation: Callable[[], None] | None
    ) -> None:
        """Wait for each readback with the connectors' settle step, as every other writer does.

        The bound is the variable's ``readback_tolerance`` (one ``step_size``
        when the file states none). A readback that cannot be read fails at
        once rather than at the deadline.
        """
        from osprey_connectors.settle import Landing, SettleReadError, SettleTimeoutError, settle

        landings = [
            Landing(
                self._all_variables[n].setpoint_pv,
                self._all_variables[n].readback_pv,
                float(v),
                self._spec.readback_tolerance(n),
            )
            for n, v in variable_inputs.items()
        ]

        async def sleep(seconds: float) -> None:
            if check_cancellation is not None:
                check_cancellation()
            await asyncio.sleep(seconds)

        try:
            asyncio.run(
                settle(
                    _ReadOne(self.interface),
                    landings,
                    timeout_s=self._spec.readback_timeout_seconds,
                    sleep=sleep,
                )
            )
        except (SettleTimeoutError, SettleReadError) as exc:
            raise EvaluationError(f"Readback verification failed: {exc}") from exc

    def _settle(self, check_cancellation: Callable[[], None] | None) -> None:
        end = time.monotonic() + self._spec.settle_seconds
        while (remaining := end - time.monotonic()) > 0:
            if check_cancellation is not None:
                check_cancellation()
            time.sleep(min(_SETTLE_POLL_S, remaining))

    def get_observables(
        self,
        observable_names: list[str],
        *,
        check_cancellation: Callable[[], None] | None = None,
    ) -> dict[str, PVReading]:
        """Read every channel the observables need in one batch, then reduce."""
        for name in observable_names:
            if name not in self._observables:
                raise ObservableNotFoundError(f"Unknown observable: {name}")
        if check_cancellation is not None:
            check_cancellation()
        channels: list[str] = []
        for name in observable_names:
            meta = self._observables[name]
            if isinstance(meta, ReducedObservable):
                channels.extend(meta.channels)
            elif isinstance(meta, PVObservable):
                channels.append(meta.readback_pv)
            else:
                raise ObservableNotFoundError(
                    f"Observable {name!r} has no channel this environment can read"
                )
        readings = self.interface.read_many(list(dict.fromkeys(channels)))

        out: dict[str, PVReading] = {}
        for name in observable_names:
            meta = self._observables[name]
            if isinstance(meta, PVObservable):
                out[name] = readings.get(meta.readback_pv, PVReading(value=None, connected=False))
                continue
            assert isinstance(meta, ReducedObservable)
            values = [_numeric(readings.get(c)) for c in meta.channels]
            if any(v is None for v in values):
                bad = [c for c, v in zip(meta.channels, values, strict=True) if v is None]
                logger.warning("%s: %d channel(s) unreadable, e.g. %s", name, len(bad), bad[:3])
                out[name] = PVReading(value=None, connected=False, units=meta.units or None)
            else:
                value = reduce_values(meta.reduce, [v for v in values if v is not None])
                out[name] = PVReading(
                    value=value, connected=True, units=meta.units or None, count=1
                )
        return out

    def remeasure(
        self,
        observable_names: list[str],
        *,
        check_cancellation: Callable[[], None] | None = None,
    ) -> dict[str, PVReading]:
        """Read the observables again after the settle dwell, writing nothing.

        An evaluation's retry: waiting ``settle_seconds`` (as :meth:`evaluate`
        does after its last write, honouring cancellation) gives the machine time
        for a fresh measurement instead of re-reading the same dropout.
        """
        self._settle(check_cancellation)
        return self.get_observables(observable_names, check_cancellation=check_cancellation)

    def evaluate(
        self,
        variable_inputs: dict[str, float],
        observable_names: list[str],
        *,
        check_cancellation: Callable[[], None] | None = None,
    ) -> dict[str, PVReading]:
        self.set_variables(variable_inputs, check_cancellation=check_cancellation)
        return self.get_observables(observable_names, check_cancellation=check_cancellation)

    def read_pvs(self, names: list[str]) -> dict[str, PVReading]:
        return self.interface.read_many(names)

    def check_connection(self) -> bool | None:
        first = next(iter(self.variables.values()), None)
        return self.interface.check_connection(first.readback_pv if first else None)

    def check_machine_settings(self) -> None:
        return None

    def __enter__(self) -> ConnectorEnvironment:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        # The interface rides the process's pool bridge, which outlives any one environment.
        return None
