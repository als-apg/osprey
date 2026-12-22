"""The composite: one LUME model serving a simulator view's every channel.

:class:`Composite` reads the simulator view a render writes under
``data/simulator/`` and serves its channels through two kinds of child:

* one **physics child** per served model whose engine is not ``texture``,
  built by the engine plug-in the
  :data:`~osprey_connectors.simulation.engines.ENGINE_GROUP` entry-point group
  names, through ``build(model, wiring, deck, settings, active=...)``;
* the **texture**, a :class:`~osprey_connectors.simulation.texture.TextureModel`
  holding every other channel and the motion of all of them.

``supported_variables`` is the channel addresses of ``addresses.json`` and its
status addresses, ``<code>:SIM:<model>:STATUS``, one per physics child. Each
child's own variables that no channel names (errors, optics) are reached as
``<model>/<name>`` through :meth:`Composite.model_get` and
:meth:`Composite.model_set` only.

**Several addresses of one record.** A wiring record of a physics child may
state further addresses under ``also``. Each is a channel of the view, and the
composite serves it as the record's ``address``: a read of it is that
address's read at the same instant, motion, readout and channel fault
included; a write to it is a write to that address; and it is emitted and
moving when that address is. No child and no texture channel is keyed by a
further address.

**Server health.** ``supported_variables`` also holds the view's server health
addresses, ``<code>:SIM:<model>:<signal>``, read-only and served for every model
the view lists whether or not it is built: ``HEARTBEAT`` counts the whole seconds
since the composite started, ``UPTIME`` is those seconds, both on its clock, and
``ENGINEER`` is a fixed demo string. No read of one reaches a child.

**Reads.** A physics readback of type float reads ``truth + motion(address,
t)``, passed through the child's ``readout`` when the engine exports one, then
clamped; the readout always sees both readings of a monitor, so a read of one
plane reads its partner too. A texture channel reads as the texture serves it.
A reading the active scenarios still has no motion: a physics readback reads
its truth through readout and clamp, a texture channel its held value.
:meth:`Composite.get` returns each value as its variable declares it, a
waveform as an array of the variable's dtype and shape.
:meth:`Composite.held` reads every channel without motion or readout.

**Writes.** :meth:`Composite.set` coerces each value to its channel's
``value_type``, then sets the physics children in their order (see
**Inputs**) and the texture last. When any child refuses, every earlier child gets its previous inputs back
and the refusal is raised as a ``WriteRefusedError`` (a ``ValueError``) carrying
the child's text and, when one channel was refused, its address. A
setpoint the active scenarios hold (``stuck`` or ``disconnected`` in
``channel_faults``) accepts a write, reads the value written, and forwards none
of it; its readback shows the model where it was.

**Channel faults.** A ``frozen`` reading reads the value it served when its
scenario became active. A ``disconnected`` reading reads not-a-number when it
is a float, else the value it served when its scenario became active; a
disconnected setpoint's readback is that reading, and a setpoint that is its
own readback reads its demand. :meth:`Composite.output_severity` names every
disconnected reading with the ``udf`` condition. An ``unreachable`` channel,
and every further address of its record, is listed by :meth:`Composite.stopped`:
a reader gets no answer from it. A channel fault acts on live
reads, writes and severity only; :meth:`Composite.readings` serves history
without it.

**Alarm limits.** A channel whose behaviour states ``alarm_limits`` has an alarm
that follows from each value served for it. :meth:`Composite.limit_alarm`
gives the alarm of one value, so whoever serves a value reports the alarm of
that value; a condition :meth:`Composite.output_severity` names stands above it.

**A model with no deck.** A model whose record names no deck and wires no
channel is not built: there is nothing for an engine to serve, and the
facility describes such a machine so that its channels are the texture's. Its
status is ``no_deck`` (:data:`~osprey_connectors.simulation.status.STATUS_NO_DECK`),
its log records an ``unbuilt`` event, and it is no failure.

**A failed child.** A child whose engine raises while it is built or read is
failed, with the engine's error text as its status (``ok`` otherwise), capped
at :data:`_STATUS_MAX_BYTES` UTF-8 bytes. It holds the inputs written to it and
never raises: its setpoints read those inputs, its float outputs NaN, any other
output its last good value or its type's zero, and
:meth:`Composite.output_severity` names each of its channels. A refused write
leaves a child as it was. A failed child is rebuilt on :meth:`Composite.reset`
and on a change of the active scenarios.

**A child with no solve.** A built child whose engine states ``undefined``
may hold a state that has no solve: a write took it there and the child kept
it, as a supply keeps its set point whatever the beam does. It is not failed
and takes every further write. While the state lasts its status is the
engine's reason (capped as a failed child's is) and
:meth:`Composite.output_severity` names each reading the engine says has no
value with the ``udf`` condition, so a client sees an alarm and not a bare
NaN. A reading under a channel fault keeps that fault's own condition. The
first write that brings a solve back ends it: the status is ``ok`` again and
the readings carry no condition. An engine that gives no reason says the
child serves what it is configured to serve all the same: the readings carry
the condition and the status stays the child's own.

**Scenarios.** The active set is the ``active_scenarios`` file of the state
directory, re-read when its modification time changes. A change rebuilds every
physics child with the active scenarios' writes and error seeds as its start
state, and hands the texture the active writes it owns and the active drivers,
couplings and noise replacements; session writes are dropped. The readings
any active scenario's ``still`` list names, ``nominal`` included, are stilled.
A set whose scenarios touch one target twice is served without its
scenarios.

**Evolution.** A composite built with ``evolve=True`` drives the children
whose engine states the time contract (``advance``, ``next_deadline``,
``emitted``, ``client_write``), each looked up on the engine the way
``readout`` is: it calls ``advance(model, t)`` at its clock's reading right
after it builds or rebuilds a child, right after :meth:`Composite.reset`, and
before every read and write; :meth:`Composite.next_deadline` is the earliest
of the children's deadlines and :meth:`Composite.emitted` the union of what
they emitted, drained. Only a write through :meth:`Composite.set` that reaches
a child's model is a client write, handed to ``client_write(model, values,
t)``; :meth:`Composite.restore`, the start state and the scenario writes are
not, and neither is a write a ``stuck`` or ``disconnected`` setpoint holds. A
rebuild discards what a child had pending. Built without it, the default, the
composite calls none of the four names.

**Inputs.** A model may declare inputs, each an ``{address, engine}`` record
naming a channel another model produces or one no model wires, which the
texture produces. The children are ordered so every
producer precedes its consumers, ties in name order, so a view without inputs
keeps name order and makes no delivery call. A consumer whose engine exports
``take_inputs(model, inputs, t_s, *, baseline)`` gets one ``(record, value)``
pair per declared input, the value its producer's plain read: when evolving,
immediately before each ``advance`` of it, so it reads what its producers
reached in the same pass; when not evolving, right after it is built or reset
and after every :meth:`Composite.set` or :meth:`Composite.restore`. A delivery
is a baseline when it is the first after the consumer or any of its producers
was built, rebuilt or reset, and always when the composite does not evolve. A
failed producer's inputs are left out; with none left no call is made. A raise
in ``take_inputs`` fails the consumer as any time-contract call does.

**The model log.** Each physics child appends JSON lines ``{instance, pid,
...}`` to ``var/simulator/<model>.log`` under the repo root of the loaded
config, one ``os.write`` per record of under :data:`_LOG_RECORD_MAX_BYTES`
bytes. Without a loaded config the records go to the process logger only.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, cast, overload

import numpy as np
import numpy.typing as npt
from lume.exceptions import ReadOnlyError
from lume.model import LUMEModel
from lume.variables import IntVariable, NDVariable, ScalarVariable, StrVariable, Variable
from typing_extensions import override

from osprey_connectors.config import default_config_path
from osprey_connectors.logger import get_logger
from osprey_connectors.simulation import _typed_arrays, values
from osprey_connectors.simulation.alarms import LimitAlarm, limit_alarm
from osprey_connectors.simulation.channel_faults import CHANNEL_FAULTS, ChannelFault
from osprey_connectors.simulation.engine_runtime import lookup_engine
from osprey_connectors.simulation.engines import ENGINE_GROUP, wired_channels
from osprey_connectors.simulation.state import (
    ACTIVE_SCENARIOS_FILENAME,
    composed_set,
    conflict_record,
    parse_active_state,
    resolve_active_scenarios,
    scenario_targets,
)
from osprey_connectors.simulation.status import STATUS_NO_DECK, STATUS_OK
from osprey_connectors.simulation.texture import (
    TEXTURE_OWNER,
    TextureModel,
    channel_value_type,
    channel_variable,
    is_float_channel,
)
from osprey_connectors.simulation.view import (
    BEHAVIOURS_FILE,
    ENGINEER,
    HEARTBEAT,
    MONITOR,
    SETPOINT,
    UPTIME,
    VARIABLES_FILE,
    Model,
    SimulatorView,
    ViewSchemaError,
)
from osprey_connectors.workspace import SIMULATOR_LOG_DIR_RELPATH, repo_root_for_config

if TYPE_CHECKING:  # pragma: no cover - typing only
    from osprey_connectors.simulation.records import (
        AlarmLimitsRecord,
        ChannelRecord,
        CouplingTerm,
        DriveRecord,
        NoiseRecord,
        ResolvedCoupling,
        ScenarioRecord,
    )

__all__ = [
    "Composite",
    "WriteRefusedError",
    "log_dir",
]

logger = get_logger("simulation_composite")

#: The serving instances a model log record names.
_INSTANCES = ("virtual_accelerator", "standin", "in_process")

#: The longest status text, in UTF-8 bytes.
_STATUS_MAX_BYTES = 1023

#: Every model log record, newline included, is shorter than this many bytes.
_LOG_RECORD_MAX_BYTES = 4096

#: The condition :meth:`Composite.output_severity` names for a failed child's channel.
_UDF = "udf"

#: The value ``ENGINEER`` serves.
_DEMO_ENGINEER = "demo engineer"

_ELLIPSIS = "…"
_ERROR_SEPARATOR = "/"
_MODEL_SEPARATOR = "/"
_LOG_MODE = 0o664
_MS_PER_S = 1000.0


def _cap_status(text: str, max_bytes: int = _STATUS_MAX_BYTES) -> str:
    """``text`` cut to at most ``max_bytes`` UTF-8 bytes, ending in ``…`` when cut.

    Args:
        text: The status text.
        max_bytes: The bound, in UTF-8 bytes.

    Returns:
        ``text`` itself when it fits; otherwise its longest prefix of whole
        characters that fits with ``…`` appended.
    """
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    room = max_bytes - len(_ELLIPSIS.encode("utf-8"))
    if room <= 0:
        return ""
    return raw[:room].decode("utf-8", errors="ignore") + _ELLIPSIS


def log_dir() -> Path | None:
    """The directory the model logs are appended in, or ``None`` without a loaded config.

    Returns:
        ``var/simulator`` under the repo root of the config this process
        loaded.
    """
    config_path = default_config_path()
    if config_path is None:
        return None
    return repo_root_for_config(config_path) / SIMULATOR_LOG_DIR_RELPATH


def _default_log_dir() -> Path | None:
    """:func:`log_dir`, looked up at call time so a replaced module function is honoured."""
    return log_dir()


def _plain(value: object, channel: ChannelRecord) -> object:
    """A model's output of ``channel`` in its stored representation.

    A waveform is a flat list, and for a channel that states its element type
    the flat read-only array of that type: the array a model holds read-only
    is taken as it is, any other is copied once.
    """
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            item: object = value.item()
            return item
        if _typed_arrays.is_typed(channel):
            return _typed_arrays.as_stored(value, channel["element_type"])
        return [float(item) for item in value.reshape(-1)]
    if isinstance(value, np.generic):
        scalar: object = value.item()
        return scalar
    return value


def _stored(value: object, channel: ChannelRecord) -> values.StoredValue:
    """``value`` in the stored representation of ``channel``.

    Raises:
        ValueError: The value is refused for the channel.
    """
    if _typed_arrays.is_typed(channel):
        return _typed_arrays.stored(value, channel.get("shape"), channel["element_type"])
    return values.coerce(
        value.tolist() if isinstance(value, np.ndarray) else value,
        channel.get("value_type"),
        channel.get("options"),
        channel.get("shape"),
    )


def _zero(channel: ChannelRecord) -> values.StoredValue:
    """The zero value of ``channel`` in its stored representation."""
    if _typed_arrays.is_typed(channel):
        return _typed_arrays.zeros(channel.get("shape"), channel["element_type"])
    return values.zero(channel.get("value_type"), channel.get("options"), channel.get("shape"))


def _for_variable(variable: Variable, value: object) -> object:
    """A stored value as ``variable`` takes it: a waveform as an array of its dtype and shape."""
    if isinstance(variable, NDVariable):
        return np.asarray(value, dtype=variable.dtype).reshape(variable.shape)
    return value


def _band_refusal(value: object, band: Sequence[float | None]) -> str | None:
    """Why ``value`` lies outside ``band`` (``[low, high]``, a null side unbounded), else ``None``.

    A number is outside when it is NaN or past a side. A waveform, a nested
    list or an array of numbers, is outside when any element is; the reason
    names the first such element by its row-major index. A label, a string or
    a boolean is never measured against a band.
    """
    low, high = band
    if isinstance(value, bool | np.bool_ | str):
        return None
    if isinstance(value, int | float | np.integer | np.floating):
        number = float(value)
        shown = value if isinstance(value, int | float) else number
        if (
            math.isnan(number)
            or (low is not None and number < low)
            or (high is not None and number > high)
        ):
            return f"{shown!r} is outside [{low}, {high}]"
        return None
    if not isinstance(value, list | tuple | np.ndarray):
        return None
    try:
        elements = np.asarray(value, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    outside = np.isnan(elements)
    if low is not None:
        outside |= elements < low
    if high is not None:
        outside |= elements > high
    hits = np.flatnonzero(outside)
    if not hits.size:
        return None
    index = int(hits[0])
    return f"element {index}: {float(elements[index])!r} is outside [{low}, {high}]"


def _server_health_variable(address: str, signal: str) -> Variable:
    """The read-only variable of one server health address.

    Raises:
        ViewSchemaError: ``signal`` is not a server health signal.
    """
    if signal == HEARTBEAT:
        return IntVariable(name=address, default_value=0, read_only=True)
    if signal == UPTIME:
        return ScalarVariable(name=address, default_value=0.0, unit="s", read_only=True)
    if signal == ENGINEER:
        return StrVariable(name=address, default_value=_DEMO_ENGINEER, read_only=True)
    raise ViewSchemaError(f"{address} is not a server health address: rebuild with osprey build")


def _producers_first(children: Mapping[str, _Child]) -> list[str]:
    """The children's names, every producer before its consumers, ties in name order.

    A cycle, which the facility build refuses, leaves its members in name
    order after every child that can be placed.
    """
    waiting = {
        name: {producer for _, producer in child.takes if producer in children} - {name}
        for name, child in children.items()
    }
    order: list[str] = []
    while waiting:
        ready = [name for name, producers in sorted(waiting.items()) if not producers]
        if not ready:
            order.extend(sorted(waiting))
            break
        name = ready[0]
        order.append(name)
        del waiting[name]
        for producers in waiting.values():
            producers.discard(name)
    return order


class _Engine(Protocol):
    """An engine plug-in, as the :data:`ENGINE_GROUP` entry-point group names it.

    Its optional functions (``error_text``, ``readout``, ``take_inputs`` and
    the time contract) are looked up by name.
    """

    def build(
        self,
        model: str,
        wiring: Sequence[Mapping[str, object]],
        deck: Path | None,
        settings: Mapping[str, object],
        *,
        active: Mapping[str, object],
    ) -> LUMEModel: ...


class _TimeFunction(Protocol):
    """A time-contract function of an engine: called with a child's model, then its arguments."""

    def __call__(self, model: LUMEModel | None, /, *args: object) -> object: ...


class WriteRefusedError(ValueError):
    """A write the composite refused; ``address`` is the one channel refused, else ``None``."""

    def __init__(self, message: str, *, address: str | None = None) -> None:
        super().__init__(message)
        self.address = address


@dataclass
class _Child:
    """One physics child and what the composite keeps for it."""

    name: str
    source: Model
    owned: list[str]
    defaults: dict[str, object]
    setpoints: frozenset[str]
    partners: dict[str, tuple[str, ...]]
    engine: _Engine | None = None
    model: LUMEModel | None = None
    status: str = STATUS_OK
    active: dict[str, object] = field(default_factory=dict)
    inputs: dict[str, values.StoredValue] = field(default_factory=dict)
    last_good: dict[str, object] = field(default_factory=dict)
    starts: dict[str, object] = field(default_factory=dict)
    #: The active scenarios that state errors on this child or override one of its
    #: setpoints, in activation order.
    scenarios: tuple[str, ...] = ()
    #: The model inputs: each declared ``{address, engine}`` record with the
    #: child that produces its address, in declared order. Not ``inputs``,
    #: which holds the setpoint values written to the child.
    takes: tuple[tuple[Mapping[str, object], str], ...] = ()
    #: The children that take an input from this one.
    consumers: tuple[str, ...] = ()
    #: The next delivery is a baseline: nothing was delivered since this child
    #: or one of its producers was built, rebuilt or reset.
    baseline: bool = True


class Composite(LUMEModel):
    """Serve one simulator view through its physics children and the texture.

    Args:
        view: The simulator view, ``<render>/data/simulator``, opened or as
            its directory, which is opened with :meth:`SimulatorView.open`.
        state_dir: The directory holding the ``active_scenarios`` file; ``None``
            serves ``nominal`` alone.
        instance: The serving instance the model log names, one of
            :data:`_INSTANCES`.
        clock: Returns the current instant in epoch seconds.
        model_log: ``False`` sends the model log records to the process logger
            only, for a composite no instance serves.
        log_dir: The directory the model logs are appended in; ``None`` takes
            :func:`log_dir` when ``model_log`` is set.
        evolve: Drive the children's time contract with ``clock``; ``False``
            never calls it, so every channel holds its start state until written.
        streams: Post each waveform whose behaviour states ``stream`` at its rate,
            as part of the time contract: such a post is a deadline, is
            emitted, and is counted. It takes ``evolve``; ``False`` posts none,
            and the channels that count a stream stay at zero.
        read_clock: Returns the instant the keyed motion of a read (drift,
            couplings, noise, the tooth of a top-off and a pulse's trace) is
            taken at, in epoch seconds; ``None`` takes it at ``clock``'s.
            Writes, the time contract of the children, deadlines and the
            server health stay on ``clock``.

    Raises:
        ValueError: ``instance`` is not one of :data:`_INSTANCES`.
        NoSimulatorView: The directory holds no simulator view.
        ViewSchemaError: A view file is not the schema this OSPREY reads.
    """

    def __init__(
        self,
        view: SimulatorView | Path | str,
        *,
        state_dir: Path | str | None = None,
        instance: str = "in_process",
        clock: Callable[[], float] = time.time,
        model_log: bool = True,
        log_dir: Path | str | None = None,
        evolve: bool = False,
        read_clock: Callable[[], float] | None = None,
        streams: bool = False,
    ) -> None:
        if instance not in _INSTANCES:
            raise ValueError(f"instance is {instance!r}; use one of {list(_INSTANCES)}")
        if not isinstance(view, SimulatorView):
            view = SimulatorView.open(view)
        self._instance = instance
        self._clock = clock
        self._read_clock = read_clock
        self._started_s = float(clock())
        self._evolve = evolve
        self._streams = bool(evolve and streams)
        self._state_path = (
            None if state_dir is None else Path(state_dir) / ACTIVE_SCENARIOS_FILENAME
        )
        self._log_dir = (
            Path(log_dir) if log_dir is not None else (_default_log_dir() if model_log else None)
        )
        self._active: list[str] = []
        self._moving: frozenset[str] = frozenset()
        self._held_writes: frozenset[str] = frozenset()
        self._faulted: dict[str, ChannelFault] = {}
        self._stopped: frozenset[str] = frozenset()
        self._fault_severity: dict[str, str] = {}
        self._snapshot: dict[str, object] = {}
        self._texture_demands: dict[str, object] = {}

        variables = view.document(VARIABLES_FILE)
        self._scenarios: dict[str, ScenarioRecord] = {
            str(scenario["name"]): scenario for scenario in view.scenarios()
        }
        self._channels: dict[str, ChannelRecord] = {
            str(channel["address"]): channel for channel in variables["channels"]
        }
        models = {model.name: model for model in view.physics_models()}
        physics = sorted(models)

        self._texture = TextureModel(
            variables, view.document(BEHAVIOURS_FILE), clock=clock, view_dir=view.path
        )
        if read_clock is not None:
            self._texture._read_motion_at(read_clock)
        self._texture._read_others_with(self._model_value)
        #: Each further address a served record states, mapped to the record's
        #: address, and each such record's further addresses.
        self._record_of: dict[str, str] = {}
        self._further: dict[str, tuple[str, ...]] = {}
        for name in physics:
            for binding in models[name].bindings:
                if binding.also:
                    self._further[binding.address] = binding.also
                    self._record_of.update(dict.fromkeys(binding.also, binding.address))
        self._owner: dict[str, str] = {
            address: (owner if (owner := str(record.get("owner"))) in physics else TEXTURE_OWNER)
            for address, record in self._channels.items()
            if address not in self._record_of
        }
        children = {name: self._child(models[name]) for name in physics}
        for child in children.values():
            for _, producer in child.takes:
                if producer in children and producer != child.name:
                    source = children[producer]
                    if child.name not in source.consumers:
                        source.consumers = (*source.consumers, child.name)
        #: The physics children, every producer before its consumers.
        self._children: dict[str, _Child] = {
            name: children[name] for name in _producers_first(children)
        }
        self._status: dict[str, str] = {
            address: name for name, address in view.status_addresses().items()
        }
        self._server_health: dict[str, str] = {
            address: signal
            for signals in view.server_health_by_model().values()
            for signal, address in signals.items()
        }

        self._variables: dict[str, Variable] = {}
        for address in view.channels():
            own = self._record_of.get(address, address)
            if self._owner[own] == TEXTURE_OWNER:
                self._variables[address] = self._texture.supported_variables[address]
            else:
                child = self._children[self._owner[own]]
                self._variables[address] = channel_variable(
                    self._channels[address], self._start_value(child, own)
                )
        for address in self._status:
            self._variables[address] = StrVariable(
                name=address, default_value=STATUS_OK, read_only=True
            )
        for address, signal in self._server_health.items():
            self._variables[address] = _server_health_variable(address, signal)

        self._signature: tuple[int, int, int] | None | bool = False
        self._refresh()

    # -- construction --------------------------------------------------------

    def _child(self, source: Model) -> _Child:
        name = source.name
        owned = sorted(address for address, owner in self._owner.items() if owner == name)
        # Start values and written channels are per channel; a record of
        # weighted inputs alone has no channel of its own.
        wiring = [entry for entry in wired_channels(source.wiring) if not entry.get("mixed")]
        defaults = {
            str(entry["address"]): entry.get("default")
            for entry in wiring
            if str(entry["address"]) in owned
        }
        setpoints = frozenset(
            str(entry["address"])
            for entry in wiring
            if entry.get("direction") == "write" and str(entry["address"]) in owned
        )
        groups: dict[str, list[str]] = {}
        for binding in source.bindings:
            if binding.engine_role == MONITOR and binding.element is not None:
                groups.setdefault(str(binding.element), []).append(binding.address)
        partners = {address: tuple(sorted(group)) for group in groups.values() for address in group}
        takes = tuple(
            (record, self._owner.get(str(record["address"]), TEXTURE_OWNER))
            for record in source.inputs
        )
        return _Child(
            name=name,
            source=source,
            owned=owned,
            defaults=defaults,
            setpoints=setpoints,
            partners=partners,
            takes=takes,
        )

    def _start_value(self, child: _Child, address: str) -> values.StoredValue:
        """A physics channel's start value: its active write, its wiring default, or zero."""
        channel = self._channels[address]
        if address in child.active:
            return _stored(child.active[address], channel)
        default = child.defaults.get(address)
        if default is not None:
            return _stored(default, channel)
        return _zero(channel)

    def _start_inputs(self, child: _Child) -> dict[str, values.StoredValue]:
        """A child's setpoints at their start values."""
        return {address: self._start_value(child, address) for address in child.setpoints}

    @staticmethod
    def _engine(name: str) -> _Engine:
        """The plug-in registered for engine ``name``, through the one engine lookup.

        Raises:
            LookupError: No plug-in is registered under that name.
        """
        engine = lookup_engine(name)
        if engine is not None:
            return cast("_Engine", engine)
        raise LookupError(f"no simulation engine {name!r} is registered in {ENGINE_GROUP}")

    def _build(self, child: _Child) -> None:
        """Build a child at its active state; a raise leaves it failed with the engine's text.

        A child that names no deck and wires no channel is left unbuilt, with
        the ``no_deck`` status.
        """
        source = child.source
        self._mark_baseline(child)
        child.model = None
        child.engine = None
        child.starts = {}
        child.inputs = self._start_inputs(child)
        if source.deck is None and not source.bindings:
            child.status = STATUS_NO_DECK
            self._log(child.name, {"event": "unbuilt", "status": STATUS_NO_DECK})
            return
        try:
            child.engine = self._engine(str(source.engine))
            child.model = child.engine.build(
                child.name,
                list(source.wiring),
                source.deck,
                source.settings,
                active=dict(child.active),
            )
            writable = [
                name
                for name, variable in child.model.supported_variables.items()
                if name not in self._channels and not variable.read_only
            ]
            child.starts = dict(child.model.get(writable)) if writable else {}
        except Exception as exc:
            self._fail(child, exc)
            return
        child.status = STATUS_OK
        self._log(child.name, {"event": "built", "status": STATUS_OK})
        self._advance_child(child, float(self._clock()), start=True)

    def _fail(self, child: _Child, exc: BaseException) -> None:
        """Mark a child failed with the text its engine gives for ``exc``.

        A child some active scenario states errors on or overrides names those
        scenarios first, so a seed with no solve says which scenario seeded it.
        """
        error_text = getattr(child.engine, "error_text", None)
        text = error_text(exc) if callable(error_text) else ""
        if not text:
            text = str(exc) or type(exc).__name__
        if child.scenarios:
            plural = "s" if len(child.scenarios) > 1 else ""
            text = f"scenario{plural} {', '.join(child.scenarios)}: {text}"
        child.model = None
        child.status = _cap_status(text)
        self._log(child.name, {"event": "failed", "error": text})

    def _undefined(self, child: _Child) -> tuple[str | None, frozenset[str]] | None:
        """What a built child's engine says has no value now: the reason and the readings.

        ``None`` for a child that is not built, whose engine states no
        ``undefined``, or whose solve stands; a raise fails the child. The
        reason is ``None`` when the engine gives none.
        """
        if child.model is None:
            return None
        stated = getattr(child.engine, "undefined", None)
        if not callable(stated):
            return None
        try:
            answer = stated(child.model)
        except Exception as exc:
            self._fail(child, exc)
            return None
        if answer is None:
            return None
        reason, names = answer
        return (
            None if reason is None else str(reason),
            frozenset(str(name) for name in names),
        )

    def _status_of(self, child: _Child) -> str:
        """A child's status: its own, or the engine's reason while it has no solve.

        An engine that names readings with no value and gives no reason leaves
        the status the child's own.
        """
        undefined = self._undefined(child)
        if undefined is None or undefined[0] is None:
            return child.status
        return _cap_status(undefined[0] or "no solve")

    # -- the time contract ---------------------------------------------------

    def _time_function(self, child: _Child, name: str) -> _TimeFunction | None:
        """A built child's time-contract function ``name``; ``None`` unless evolving."""
        if not self._evolve or child.model is None:
            return None
        function = getattr(child.engine, name, None)
        return function if callable(function) else None

    def _call_time(self, child: _Child, name: str, *args: object) -> object:
        """Call ``child``'s time-contract function ``name`` on its model with ``args``.

        Returns what it returns, or ``None`` when the child states no such
        function or is not evolving; a raise fails the child and returns ``None``.
        """
        function = self._time_function(child, name)
        if function is None:
            return None
        try:
            result: object = function(child.model, *args)
        except Exception as exc:
            self._fail(child, exc)
            return None
        return result

    def _advance_child(self, child: _Child, t_s: float, *, start: bool = False) -> None:
        """Deliver ``child``'s inputs, then apply every step due by ``t_s``; a raise fails it.

        Args:
            child: A physics child.
            t_s: The clock's reading.
            start: The child was just built or reset: a composite that does not
                evolve delivers its inputs too.
        """
        if self._evolve or start:
            self._deliver(child, t_s)
        self._call_time(child, "advance", t_s)

    # -- model inputs --------------------------------------------------------

    def _mark_baseline(self, child: _Child) -> None:
        """Make the next delivery to ``child`` and to each of its consumers a baseline."""
        child.baseline = True
        for name in child.consumers:
            self._children[name].baseline = True

    def _input_value(self, producer: str, address: str) -> tuple[bool, object]:
        """A producer's plain value of ``address``: ``(False, None)`` when it failed."""
        if producer == TEXTURE_OWNER:
            return True, _plain(self._texture.get([address])[address], self._channels[address])
        read = self._plain_get(self._children[producer], [address])
        if read is None:
            return False, None
        return True, read[address]

    def _model_value(self, address: str) -> object:
        """What a channel a physics model serves reads now, ``None`` when none serves it.

        The texture reads through this the channels a ``frame`` names that it
        does not hold. A failed model's float reads NaN.
        """
        name = self._record_of.get(address, address)
        owner = self._owner.get(name)
        if owner is None or owner == TEXTURE_OWNER:
            return None
        t_s = self._read_instant(float(self._clock()))
        return self._read(self._children[owner], [name], t_s)[name]

    def _deliver(self, child: _Child, t_s: float) -> None:
        """Hand a built child its producers' values through ``take_inputs``.

        Not a time-contract call: a composite that does not evolve delivers
        too, always as a baseline. A failed producer's inputs are left out and
        no call is made when none remain; a raise fails the child.
        """
        if not child.takes or child.model is None:
            return
        take = getattr(child.engine, "take_inputs", None)
        if not callable(take):
            return
        pairs: list[tuple[Mapping[str, object], object]] = []
        for record, producer in child.takes:
            ok, value = self._input_value(producer, str(record["address"]))
            if ok:
                pairs.append((record, value))
        if not pairs:
            return
        try:
            take(child.model, pairs, t_s, baseline=child.baseline or not self._evolve)
        except Exception as exc:
            self._fail(child, exc)
            return
        child.baseline = False

    def _read_instant(self, t_s: float) -> float:
        """The instant a read's motion is taken at: the read clock's, else ``t_s``."""
        return float(t_s) if self._read_clock is None else float(self._read_clock())

    def _advance(self, t_s: float) -> None:
        for child in self._children.values():
            self._advance_child(child, t_s)
        if self._streams:
            self._texture._advance_streams(t_s)

    def now(self) -> float:
        """The clock's reading, in epoch seconds: the instant deadlines are measured from."""
        return float(self._clock())

    def advance(self) -> None:
        """Advance every time-driven child to the clock; nothing unless built to evolve."""
        self._refresh()
        self._advance(float(self._clock()))

    def next_deadline(self) -> float | None:
        """The earliest epoch second a time-driven child has a step due, else ``None``.

        ``None`` too when the composite does not evolve; a child whose engine
        raises is failed and has no deadline. A composite that posts streams
        counts each stream's next post, of every stream that is switched on.
        """
        self._refresh()
        deadlines: list[float] = []
        if self._streams:
            self._texture._advance_streams(float(self._clock()), post=False)
            stream_due = self._texture._stream_deadline()
            if stream_due is not None:
                deadlines.append(stream_due)
        for child in self._children.values():
            deadline = self._call_time(child, "next_deadline")
            if deadline is not None:
                deadlines.append(values._real(deadline))
        return min(deadlines) if deadlines else None

    def emitted(self) -> frozenset[str]:
        """The addresses the time-driven children emitted since the last call, drained.

        Empty when the composite does not evolve; a child whose engine raises
        is failed and emits nothing. A composite that posts streams emits each
        stream posted since the last call and the channels that count it.
        """
        self._refresh()
        fired: set[str] = self._texture._drain_streams() if self._streams else set()
        for child in self._children.values():
            emitted = self._time_function(child, "emitted")
            if emitted is None:
                continue
            try:
                addresses = emitted(child.model)
                if not isinstance(addresses, Iterable):
                    raise TypeError(f"{type(addresses).__name__!r} object is not iterable")
                fired.update(str(address) for address in addresses)
            except Exception as exc:
                self._fail(child, exc)
        return self._with_further(fired)

    def stream_posts(self, names: Sequence[str]) -> dict[str, int]:
        """The posts since the last reset of each waveform of ``names`` posted at a rate.

        The number is the one a channel that counts the waveform reads.

        Args:
            names: Addresses; one that is no waveform whose behaviour states
                ``stream`` is left out.

        Returns:
            The posts by address; all zero for a composite that posts no stream.
        """
        own = {name: self._record_of.get(name, name) for name in names}
        posts = self._texture._stream_posts(list(own.values()))
        return {name: posts[record] for name, record in own.items() if record in posts}

    def _own(self, names: Sequence[str]) -> list[str]:
        """The addresses ``names`` are served as, each once, in first-named order."""
        if not self._record_of:
            return list(names)
        return list(dict.fromkeys(self._record_of.get(name, name) for name in names))

    def _with_further(self, addresses: Iterable[str]) -> frozenset[str]:
        """``addresses`` and every further address their records state."""
        named = frozenset(addresses)
        if not self._further:
            return named
        return named.union(*(self._further.get(address, ()) for address in named))

    def _client_write(self, forwarded: Mapping[str, Mapping[str, object]], t_s: float) -> None:
        """Hand each child the client writes that reached its model."""
        for model, written in forwarded.items():
            if written:
                self._call_time(self._children[model], "client_write", dict(written), t_s)

    # -- the active scenarios ------------------------------------------------

    def _state_signature(self) -> tuple[int, int, int] | None:
        """The ``active_scenarios`` file's inode, modification time and size; ``None`` when absent.

        An apply replaces the file by a new one, so its inode differs from the
        file it replaced even in the second a reset moved the old one's time to;
        a reset (:func:`~osprey_connectors.simulation.state.signal_reset`) moves
        the time a whole second on.
        """
        if self._state_path is None:
            return None
        try:
            stat = self._state_path.stat()
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    def _state_epoch(self) -> tuple[list[str], tuple[int, int, int] | None]:
        """The active set and the :meth:`_state_signature` it was built from, as last looked at.

        The file is not looked at again: this is the state a write just taken
        landed on.
        """
        signature = self._signature
        return list(self._active), None if isinstance(signature, bool) else signature

    def _refresh(self) -> None:
        """Rebuild when the ``active_scenarios`` file changed since the last look."""
        signature = self._state_signature()
        if signature == self._signature:
            return
        names: list[str] = []
        if signature is not None and self._state_path is not None:
            try:
                text = self._state_path.read_text(encoding="utf-8")
            except FileNotFoundError:
                text = ""
            try:
                stated = parse_active_state(text)[0]
            except ValueError as exc:
                raise ValueError(f"{self._state_path}: {exc}") from None
            for name in stated:
                if name in self._scenarios:
                    names.append(name)
                else:
                    logger.warning(f"Unknown scenario {name!r} in {self._state_path}; ignoring")
        # Taken only once the file was read, so a refused file is refused again.
        self._signature = signature
        self._rebuild(resolve_active_scenarios(names))

    def _rebuild(self, active: Sequence[str]) -> None:
        """Start every child at the composed state of the ``active`` scenarios."""
        view = {name: scenario_targets(scenario) for name, scenario in self._scenarios.items()}
        active, conflicts = composed_set(view, list(active))
        for conflict in conflicts:
            logger.error(str(conflict))
            for name in self._children:
                self._log(name, conflict_record(conflict, instance=self._instance, pid=os.getpid()))
        self._active = list(active)

        overrides: dict[str, object] = {}
        errors: dict[str, dict[str, dict[str, float]]] = {}
        drivers: dict[str, DriveRecord] = {}
        couple: dict[str, list[CouplingTerm]] = {}
        noise: dict[str, NoiseRecord] = {}
        still: set[str] = set()
        channel_faults: dict[str, str] = {}
        faulted_by: dict[str, set[str]] = {}
        overridden_by: dict[str, set[str]] = {}
        for name in active:
            scenario = self._scenarios.get(name)
            if scenario is None:
                # ``nominal`` when the view does not list it: a scenario that writes nothing.
                continue
            overrides.update(scenario.get("overrides") or {})
            overridden_by[str(name)] = {str(a) for a in scenario.get("overrides") or {}}
            for model, error in (scenario.get("errors") or {}).items():
                if not error.get("inactive"):
                    # Field by field: two scenarios that each state a field of one
                    # target are both applied.
                    of_model = errors.setdefault(str(model), {})
                    for target, fields in (error.get("targets") or {}).items():
                        of_model.setdefault(str(target), {}).update(fields)
                    faulted_by.setdefault(str(model), set()).add(str(name))
            drivers.update(scenario.get("drivers") or {})
            for address, terms in (scenario.get("couple") or {}).items():
                couple.setdefault(str(address), []).extend(terms)
            noise.update(scenario.get("noise") or {})
            still.update(str(address) for address in scenario.get("still") or ())
            channel_faults.update(scenario.get("channel_faults") or {})

        resolved: dict[str, list[ResolvedCoupling]] = {}
        for address, terms in couple.items():
            for term in terms:
                drive = drivers.get(str(term["driver"]))
                if drive is None:
                    logger.warning(f"{address} couples to undeclared driver {term['driver']!r}")
                    continue
                resolved.setdefault(address, []).append({**term, "drive": drive})
        self._texture.set_motion(resolved, noise, still=frozenset(still))
        self._moving = frozenset(
            address
            for address in self._owner
            if address in self._variables
            and self._texture.has_motion(address)
            and (self._owner[address] == TEXTURE_OWNER or self._is_moving_readback(address))
        )
        self._texture.set_active(
            {
                address: value
                for address, value in overrides.items()
                if self._owner.get(address) == TEXTURE_OWNER
                and address in self._texture.supported_variables
            }
        )

        for child in self._children.values():
            child.active = self._child_active(child, overrides, errors)
            child.scenarios = tuple(
                str(name)
                for name in active
                if str(name) in faulted_by.get(child.name, ())
                or overridden_by.get(str(name), set()) & child.setpoints
            )
            child.last_good = {}
            self._build(child)
        self._apply_channel_faults(channel_faults)

    def _child_active(
        self,
        child: _Child,
        overrides: Mapping[str, object],
        errors: Mapping[str, Mapping[str, Mapping[str, float]]],
    ) -> dict[str, object]:
        """A child's active writes and error seeds, each error ``<target>/<field>``."""
        active: dict[str, object] = {
            address: value for address, value in overrides.items() if address in child.setpoints
        }
        for target, fields in (errors.get(child.name) or {}).items():
            for name, seed in fields.items():
                active[f"{target}{_ERROR_SEPARATOR}{name}"] = seed
        return dict(sorted(active.items()))

    def _apply_channel_faults(self, channel_faults: Mapping[str, str]) -> None:
        """Hold the active channel faults and the values their readings served at activation.

        A setpoint whose fault holds writes joins the held-write set; a
        disconnected setpoint faults its readback, or, read back by itself,
        reports the condition on itself. The snapshot is each faulted reading
        as served, unfaulted, at this instant.
        """
        held: set[str] = set()
        stopped: set[str] = set()
        faulted: dict[str, ChannelFault] = {}
        derived: dict[str, ChannelFault] = {}
        severity: dict[str, str] = {}
        for address, word in sorted(channel_faults.items()):
            fault = CHANNEL_FAULTS.get(str(word))
            channel = self._channels.get(str(address))
            if fault is None or channel is None:
                logger.warning(f"Ignoring channel fault {word!r} on {address!r}")
                continue
            if not fault.answers:
                stopped.update((str(address), *self._further.get(str(address), ())))
                continue
            if channel.get("role") != SETPOINT:
                faulted[str(address)] = fault
                continue
            if fault.write:
                held.add(str(address))
            pair = str(channel.get("pair") or address)
            pair = self._record_of.get(pair, pair)
            if fault.read is None:
                continue
            if pair != address and pair in self._channels:
                derived[pair] = fault
            elif fault.severity is not None:
                severity[str(address)] = fault.severity
        faulted = {**derived, **faulted}
        severity.update(
            {address: fault.severity for address, fault in faulted.items() if fault.severity}
        )
        self._held_writes = frozenset(held)
        self._faulted = dict(sorted(faulted.items()))
        self._fault_severity = severity
        self._stopped = frozenset(stopped)
        self._moving = self._moving - frozenset(faulted) - self._stopped
        self._snapshot = self._served(list(self._faulted), self._read_instant(self._clock()))
        self._texture_demands = {}

    # -- the LUME contract ---------------------------------------------------

    @property
    @override
    def supported_variables(self) -> dict[str, Variable]:
        """Every channel, status and server health address of the view, by address."""
        return self._variables

    @property
    def models(self) -> list[str]:
        """The served physics models, sorted by name."""
        return sorted(self._children)

    @property
    def faulted(self) -> Mapping[str, ChannelFault]:
        """The active channel faults by served address, read-only.

        As the composite last applied its scenarios: reading it does not reload
        them. A fault with a ``read`` changes what its address reads.
        """
        return MappingProxyType(self._faulted)

    @property
    def active(self) -> list[str]:
        """The scenarios served: the active set, or ``nominal`` alone when its scenarios conflict."""
        self._refresh()
        return list(self._active)

    def moving(self) -> frozenset[str]:
        """The served channels whose motion can be non-zero under the active scenarios.

        The texture's own channels, and the physics readbacks the texture moves
        on their level, each when no active scenario stills, freezes or
        disconnects it and its seed drift, a held coupling or a non-zero noise
        term moves it.
        """
        self._refresh()
        return self._with_further(self._moving)

    def stopped(self) -> frozenset[str]:
        """The addresses the active scenarios make ``unreachable``, with their further addresses.

        A reader of one of them gets no answer: the in-process connector
        raises, the served virtual accelerator withholds its reply. The
        composite itself still computes them, so a channel answers with its
        current value, never a frozen one, once it is reachable again.
        """
        self._refresh()
        return self._stopped

    def texture_reach(self) -> dict[str, frozenset[str]]:
        """What a write to each settable texture channel can change, by address.

        The channel, the readback it echoes into, and the texture channels
        derived from either. No physics model reads a texture channel, so the
        write changes nothing else.
        """
        return self._texture.reach()

    @overload
    def get(self, names: str) -> object: ...
    @overload
    def get(self, names: list[str]) -> dict[str, object]: ...
    # LUME's own signature, which the override has to keep accepting.
    @overload
    def get(self, names: list[str] | str) -> dict[str, object] | object: ...
    @override
    def get(self, names: list[str] | str) -> dict[str, object] | object:
        """Read channels, each as its variable declares it; a waveform as an array of its shape.

        Args:
            names: One address or a list of addresses.

        Returns:
            The value of a single address, else the values by address.

        Raises:
            ValueError: A name is not a channel or status address of the view.
        """
        single = isinstance(names, str)
        wanted = [names] if isinstance(names, str) else list(names)
        self._require(wanted)
        outputs = {
            name: _for_variable(self._variables[name], value)
            for name, value in self._get(wanted).items()
        }
        return outputs[wanted[0]] if single else outputs

    def _require(self, names: Sequence[str]) -> None:
        for name in names:
            if name not in self._variables:
                raise ValueError(f"Variable '{name}' is not supported by the model.")

    def _partition(
        self, names: Sequence[str]
    ) -> tuple[dict[str, object], list[str], dict[str, list[str]]]:
        """Split names into the status and server health values, the texture's and each child's."""
        statuses: dict[str, object] = {}
        texture: list[str] = []
        physics: dict[str, list[str]] = {}
        for name in names:
            if name in self._status:
                statuses[name] = self._status_of(self._children[self._status[name]])
            elif name in self._server_health:
                statuses[name] = self._server_health_value(self._server_health[name])
            elif self._owner[name] == TEXTURE_OWNER:
                texture.append(name)
            else:
                physics.setdefault(self._owner[name], []).append(name)
        return statuses, texture, physics

    def _server_health_value(self, signal: str) -> str | int | float:
        """The value a server health signal serves at this instant."""
        if signal == ENGINEER:
            return _DEMO_ENGINEER
        uptime = max(float(self._clock()) - self._started_s, 0.0)
        return int(uptime) if signal == HEARTBEAT else uptime

    @override
    def _get(self, names: list[str]) -> dict[str, object]:
        self._refresh()
        t_s = float(self._clock())
        self._advance(t_s)
        own = self._own(names)
        outputs = self._served(own, self._read_instant(t_s))
        outputs.update(self._held_demands(own))
        for name in own:
            fault = self._faulted.get(name)
            if fault is not None and fault.read is not None:
                outputs[name] = fault.read(
                    channel_value_type(self._channels[name]), self._snapshot.get(name)
                )
        return {name: outputs[self._record_of.get(name, name)] for name in names}

    def _served(self, names: list[str], t_s: float) -> dict[str, object]:
        """The channels as served at ``t_s`` without the channel faults."""
        outputs, texture, physics = self._partition(names)
        if texture:
            outputs.update(
                {
                    name: _plain(value, self._channels[name])
                    for name, value in self._texture.get(texture).items()
                }
            )
        for model, owned in physics.items():
            outputs.update(self._read(self._children[model], owned, t_s))
        return {name: outputs[name] for name in names}

    def _is_moving_readback(self, address: str) -> bool:
        channel = self._channels[address]
        return channel.get("role") != SETPOINT and is_float_channel(channel)

    def _read(self, child: _Child, names: list[str], t_s: float) -> dict[str, object]:
        """A physics child's channels at ``t_s``: readbacks with motion, readout and clamp."""
        readbacks = sorted(
            {
                partner
                for name in names
                if self._is_moving_readback(name)
                for partner in child.partners.get(name, (name,))
            }
        )
        truth = self._plain_get(child, sorted(set(names) | set(readbacks)))
        if truth is None:
            return self._failed_values(child, names)
        moved = self._moving_readbacks(
            child,
            {address: np.array([values._real(truth[address])]) for address in readbacks},
            np.array([t_s], dtype=np.float64),
        )
        for address in readbacks:
            truth[address] = float(moved[address][0])
        return {name: truth[name] for name in names}

    def _held_demands(self, names: Sequence[str]) -> dict[str, object]:
        """The value last written to each of ``names`` the active scenarios hold.

        A physics setpoint's demand is its child's input; a texture setpoint's
        is the value the composite kept for it, absent until a write.
        """
        demands: dict[str, object] = {}
        for name in names:
            if name not in self._held_writes:
                continue
            owner = self._owner[name]
            if owner == TEXTURE_OWNER:
                if name in self._texture_demands:
                    demands[name] = self._texture_demands[name]
            elif name in (inputs := self._children[owner].inputs):
                demands[name] = inputs[name]
        return demands

    def _moving_readbacks(
        self,
        child: _Child,
        levels: Mapping[str, npt.NDArray[np.float64]],
        times: npt.NDArray[np.float64],
    ) -> dict[str, npt.NDArray[np.float64]]:
        """A built physics child's moving readbacks: motion, then readout, then clamp.

        Args:
            child: A physics child whose model is built.
            levels: One float64 array shaped like ``times`` per readback, a
                monitor plane with every channel of its readout group.
            times: Epoch seconds, one-dimensional.

        Returns:
            One float64 array shaped like ``times`` per address of ``levels``.
        """
        moved = {
            name: level + self._texture.motion(name, times, base=level)
            for name, level in levels.items()
        }
        readout = getattr(child.engine, "readout", None)
        if moved and callable(readout):
            for index, instant in enumerate(times):
                read = readout(
                    child.model,
                    {name: float(series_[index]) for name, series_ in moved.items()},
                    int(round(float(instant) * _MS_PER_S)),
                )
                for name, series_ in moved.items():
                    series_[index] = float(read[name])
        return {
            name: np.array(
                [self._texture.clamp(name, float(value)) for value in series_], dtype=np.float64
            )
            for name, series_ in moved.items()
        }

    def _plain_get(self, child: _Child, names: list[str]) -> dict[str, object] | None:
        """A built child's plain reads, or ``None`` once a read fails the child."""
        if child.model is None:
            return None
        try:
            read = {
                name: _plain(value, self._channels[name])
                for name, value in child.model.get(names).items()
            }
        except Exception as exc:
            self._fail(child, exc)
            return None
        child.last_good.update(
            {name: value for name, value in read.items() if not isinstance(value, float)}
        )
        return read

    def _failed_values(self, child: _Child, names: Sequence[str]) -> dict[str, object]:
        """What a failed child's channels read: inputs, NaN, or the last good value."""
        outputs: dict[str, object] = {}
        for name in names:
            channel = self._channels[name]
            value_type = channel_value_type(channel)
            if name in child.inputs:
                outputs[name] = child.inputs[name]
            elif value_type == "float":
                outputs[name] = math.nan
            elif name in child.last_good:
                outputs[name] = child.last_good[name]
            else:
                outputs[name] = _zero(channel)
        return outputs

    def readout_group(self, address: str) -> tuple[str, ...]:
        """The channels a read of ``address`` reads with it, ``address`` among them.

        A monitor plane of a physics child is read with its partner planes;
        any other channel alone. A further address of a record stands in its
        group where the record's address does.

        Raises:
            ValueError: ``address`` is not a channel of the view.
        """
        self._require([address])
        own = self._record_of.get(address, address)
        owner = self._owner[own]
        if owner == TEXTURE_OWNER or not self._is_moving_readback(own):
            return (address,)
        group = self._children[owner].partners.get(own, (own,))
        return tuple(address if name == own else name for name in group)

    def readings(
        self, levels: Mapping[str, float | npt.NDArray[np.float64]], t_s: object
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Float channels as served at epoch seconds, from levels in place of held values.

        A moving channel, a texture float or a physics float readback, reads
        its level plus its motion on that level, through its child's
        ``readout`` when the engine exports one, then clamped; a physics
        setpoint reads its level. A failed child's readbacks read NaN.

        Args:
            levels: Float channel levels by address, each a scalar or an array
                shaped like ``t_s``; a monitor plane needs every channel of its
                :meth:`readout_group`.
            t_s: Epoch seconds, one-dimensional.

        Returns:
            One float64 array shaped like ``t_s`` per address of ``levels``.

        Raises:
            ValueError: A name is not a float channel of the view, or a
                monitor plane's partner has no level.
        """
        named = sorted(levels)
        self._require(named)
        for name in named:
            channel = self._channels.get(name)
            if channel is None or not is_float_channel(channel):
                raise ValueError(f"{name} is not a float channel of the view")
        # A further address reads as its record's address does on the level
        # given for it; the level of the record's own address stands over it.
        given = dict(levels)
        levels = {self._record_of.get(name, name): given[name] for name in reversed(named)}
        levels.update({name: given[name] for name in named if name not in self._record_of})
        names = sorted(levels)
        self._refresh()
        times = np.asarray(t_s, dtype=np.float64).reshape(-1)
        out: dict[str, npt.NDArray[np.float64]] = {}
        readbacks: dict[str, dict[str, npt.NDArray[np.float64]]] = {}
        for name in names:
            level = np.broadcast_to(np.asarray(levels[name], dtype=np.float64), times.shape)
            owner = self._owner[name]
            if owner == TEXTURE_OWNER:
                moved = level + self._texture.motion(name, times, base=level)
                out[name] = np.array(
                    [self._texture.clamp(name, float(value)) for value in moved],
                    dtype=np.float64,
                )
            elif self._is_moving_readback(name):
                readbacks.setdefault(owner, {})[name] = level
            else:
                out[name] = np.array(level, dtype=np.float64)
        for model, owned in readbacks.items():
            child = self._children[model]
            if child.model is None:
                out.update({name: np.full(times.shape, math.nan) for name in owned})
            else:
                out.update(self._moving_readbacks(child, owned, times))
        return {name: out[self._record_of.get(name, name)] for name in named}

    def held(self, names: Sequence[str]) -> dict[str, object]:
        """Each channel's held value: no motion, no readout, no clamp.

        A texture channel returns the value the texture holds; a physics
        channel its child's plain read; a setpoint the active scenarios hold
        the value last written to it; a faulted reading its unfaulted value;
        a status address its status; a server health address its value now.

        Args:
            names: Channel, status or server health addresses.

        Returns:
            The value by address, in its stored representation.

        Raises:
            ValueError: A name is not a channel or status address of the view.
        """
        named = list(names)
        self._require(named)
        wanted = self._own(named)
        self._refresh()
        self._advance(float(self._clock()))
        outputs, texture, physics = self._partition(wanted)
        outputs.update(self._texture.held(texture))
        for model, owned in physics.items():
            child = self._children[model]
            read = self._plain_get(child, owned)
            if read is None:
                outputs.update(self._failed_values(child, owned))
            else:
                outputs.update(read)
        outputs.update(self._held_demands(wanted))
        return {name: outputs[self._record_of.get(name, name)] for name in named}

    def output_severity(self, names: Sequence[str]) -> dict[str, dict[str, str]]:
        """The condition of each named channel whose child failed or whose fault reports one.

        Args:
            names: Channel or status addresses.

        Returns:
            ``{name: {"condition": "udf"}}`` for each name a failed child
            owns, else ``{name: {"condition": <condition>}}`` for each name
            whose channel fault reports one, else ``{name: {"condition":
            "udf"}}`` for each reading a built child's engine says has no
            value as the child stands and no channel fault holds; any other
            name is absent.
        """
        self._refresh()
        severities: dict[str, dict[str, str]] = {}
        without_value: dict[str, frozenset[str]] = {}
        for name in names:
            own = self._record_of.get(name, name)
            child = self._children.get(self._owner.get(own, TEXTURE_OWNER))
            if child is not None and child.model is None:
                severities[name] = {"condition": _UDF}
            elif own in self._fault_severity:
                severities[name] = {"condition": self._fault_severity[own]}
            elif child is not None and own not in self._faulted:
                if child.name not in without_value:
                    undefined = self._undefined(child)
                    without_value[child.name] = frozenset() if undefined is None else undefined[1]
                # A child the engine's own answer failed has no model any more.
                if child.model is None or own in without_value[child.name]:
                    severities[name] = {"condition": _UDF}
        return severities

    def alarm_limits(self, name: str) -> AlarmLimitsRecord | None:
        """The ``alarm_limits`` of a channel's seed, or ``None`` when it states none.

        Args:
            name: A channel address, under any address of its record.
        """
        return self._texture.alarm_limits(self._record_of.get(name, name))

    def limit_alarm(self, name: str, value: object) -> LimitAlarm | None:
        """The alarm a value served for ``name`` is in under its seed's ``alarm_limits``.

        The alarm follows from ``value`` alone
        (:func:`~osprey_connectors.simulation.alarms.limit_alarm`), so a caller
        passes the value it read and reports the two together. A condition
        :meth:`output_severity` names for the channel stands above it.

        Args:
            name: A channel address, under any address of its record.
            value: The value a read of ``name`` returned.

        Returns:
            The alarm, or ``None`` for a channel whose behaviour states no limits.
        """
        limits = self.alarm_limits(name)
        return None if limits is None else limit_alarm(limits, value)

    def status(self, model: str) -> str:
        """A served physics model's status: ``ok`` or its engine's capped text.

        The text is a failed model's error, or a built model's reason while
        it holds a state with no solve.

        Raises:
            ValueError: ``model`` is not a served physics model; the message
                names the served ones.
        """
        if model not in self._children:
            raise ValueError(f"model {model!r} is not served; served: {self.models}")
        self._refresh()
        return self._status_of(self._children[model])

    @override
    def set(self, values_by_name: Mapping[str, object]) -> None:
        """Write channels: physics children first, producers before consumers, the texture last.

        Args:
            values_by_name: Values by channel address; a waveform as a flat or
                nested list. A further address of a record writes the record's
                address; of two values for one record the later stands.

        Raises:
            WriteRefusedError: (a ``ValueError``) A name is not a channel of the
                view, a value is refused for its channel (a number outside the
                channel's ``value_range`` among them), or a child refuses the
                write; every earlier child has its previous inputs back.
                ``address`` names the channel when one channel was refused.
            ReadOnlyError: A name is not a settable channel.
        """
        self.write(values_by_name)

    def write(self, values_by_name: Mapping[str, object]) -> float:
        """Write channels as :meth:`set` does; returns the instant of the write.

        The instant is read once from the composite's clock. The texture is
        told of the write at it, whichever model serves each channel: every
        response a command fires runs from it, and a journal of the write
        records it. A write a channel fault holds fires nothing.

        Returns:
            The instant of the write, in epoch seconds.

        Raises:
            WriteRefusedError: As :meth:`set`.
            ReadOnlyError: As :meth:`set`.
        """
        return self._write(values_by_name, client=True)

    def restore(self, values_by_name: Mapping[str, object]) -> None:
        """Put channels back as :meth:`set` writes them, without a client write.

        For a rollback: the children's models take the values, no engine is
        told a client wrote them, and no response fires. A journal is put back
        by :meth:`replay`.

        Raises:
            WriteRefusedError: As :meth:`set`.
            ReadOnlyError: As :meth:`set`.
        """
        self._write(values_by_name, client=False)

    def replay(self, entries: Sequence[tuple[str, object, float | None]]) -> None:
        """Put journalled writes back, without a client write.

        Each entry is ``(address, value, t_s)``, in the order it was written,
        with the instant it was written at or ``None``. A physics child takes
        each of its channels' last value, as :meth:`restore` puts it; the
        texture is told of every entry in order, whichever model serves it,
        and fires each command's responses at the entry's instant
        (:meth:`TextureModel.replay`). An entry a channel fault holds is put
        back as a held write and fires nothing.

        Raises:
            WriteRefusedError: As :meth:`set`.
            ReadOnlyError: As :meth:`set`.
        """
        self._refresh()
        latest: dict[str, values.StoredValue] = {}
        told: list[tuple[str, values.StoredValue, float | None]] = []
        for name, value, t_s in entries:
            own, stored = self._coerced(name, value)
            if own not in self._held_writes:
                told.append((own, stored, t_s))
            if own in self._held_writes or self._owner[own] != TEXTURE_OWNER:
                latest[own] = stored
        if latest or told:
            self._apply(latest, float(self._clock()), client=False, told=told)

    def _coerced(self, name: str, value: object) -> tuple[str, values.StoredValue]:
        """The address ``name`` is served as and ``value`` stored for its channel.

        Raises:
            WriteRefusedError: As :meth:`set`.
            ReadOnlyError: As :meth:`set`.
        """
        variable = self._variables.get(name)
        if variable is None:
            raise WriteRefusedError(
                f"Variable '{name}' is not supported by the model.", address=name
            )
        if variable.read_only:
            raise ReadOnlyError(f"Variable '{name}' is read-only. Cannot be set.")
        channel = self._channels[name]
        try:
            stored = _stored(value, channel)
            variable.validate_value(_for_variable(variable, stored))
        except ValueError as exc:
            raise WriteRefusedError(str(exc), address=name) from exc
        return self._record_of.get(name, name), stored

    def _require_in_band(self, name: str, stored: values.StoredValue) -> None:
        """Refuse a value outside the channel's ``value_range`` (:func:`_band_refusal`).

        Raises:
            WriteRefusedError: ``stored`` is a number, or a waveform with an
                element, outside the band.
        """
        band: Sequence[float | None] | None = self._channels[name].get("value_range")
        reason = _band_refusal(stored, band) if band else None
        if reason is not None:
            raise WriteRefusedError(reason, address=name)

    def _write(self, values_by_name: Mapping[str, object], *, client: bool) -> float:
        """Write channels at one reading of the clock; returns that reading.

        A client write is told to the texture at the reading, a restore with
        no instant. A client write outside a channel's ``value_range`` is
        refused, never brought into the band; a restore puts back what was.
        """
        self._refresh()
        t_s = float(self._clock())
        if not values_by_name:
            return t_s
        coerced: dict[str, values.StoredValue] = {}
        for name, value in values_by_name.items():
            own, coerced[own] = self._coerced(name, value)
            if client:
                self._require_in_band(name, coerced[own])
        self._apply(coerced, t_s, client=client, at=t_s if client else None)
        return t_s

    def _apply(
        self,
        coerced: Mapping[str, values.StoredValue],
        t_s: float,
        *,
        client: bool,
        at: float | None = None,
        told: Sequence[tuple[str, values.StoredValue, float | None]] | None = None,
    ) -> None:
        """Advance to ``t_s``, write the coerced values, then deliver and report."""
        self._advance(t_s)
        forwarded = self._forward(coerced, at=at, told=told)
        if not self._evolve:
            for child in self._children.values():
                self._deliver(child, t_s)
        if client:
            self._client_write(forwarded, t_s)

    @override
    def _set(self, values_by_name: dict[str, values.StoredValue]) -> None:
        self._forward(
            {self._record_of.get(name, name): value for name, value in values_by_name.items()},
            at=float(self._clock()),
        )

    def _forward(
        self,
        values_by_name: Mapping[str, values.StoredValue],
        *,
        at: float | None,
        told: Sequence[tuple[str, values.StoredValue, float | None]] | None = None,
    ) -> dict[str, dict[str, values.StoredValue]]:
        """Write the children, then tell the texture; returns what reached each child's model.

        The texture holds its channels' values and takes every write no
        channel fault holds as an act, whichever model serves it: the write of
        ``values_by_name`` made at ``at``, or, for a replay, the ``told``
        entries in order at their instants.
        """
        batches: dict[str, dict[str, values.StoredValue]] = {}
        for name, value in values_by_name.items():
            batches.setdefault(self._owner[name], {})[name] = value
        restores: list[Callable[[], None]] = []
        forwarded: dict[str, dict[str, values.StoredValue]] = {}
        demands = {
            name: value
            for name, value in (batches.get(TEXTURE_OWNER) or {}).items()
            if name in self._held_writes
        }
        writing: Mapping[str, object] = {}
        try:
            for model, child in self._children.items():
                if model in batches:
                    writing = batches[model]
                    restore, forwarded[model] = self._set_child(child, writing)
                    restores.append(restore)
            if told is not None:
                writing = {name: value for name, value, _t_s in told}
                self._texture.replay(
                    [(name, self._for_texture(name, value), t_s) for name, value, t_s in told]
                )
            else:
                acts = {
                    name: self._for_texture(name, value)
                    for name, value in values_by_name.items()
                    if name not in self._held_writes
                }
                if acts:
                    writing = {
                        name: value
                        for name, value in acts.items()
                        if self._owner[name] == TEXTURE_OWNER
                    } or acts
                    self._texture.write(acts, at=at)
        except Exception as exc:
            for restore in reversed(restores):
                restore()
            if isinstance(exc, ReadOnlyError):
                raise
            address = next(iter(writing)) if len(writing) == 1 else None
            raise WriteRefusedError(str(exc) or type(exc).__name__, address=address) from exc
        self._texture_demands.update(demands)
        return forwarded

    def _for_texture(self, name: str, value: values.StoredValue) -> object:
        """``value`` as the texture takes it: a texture channel's in its variable's form."""
        variable = self._texture.supported_variables.get(name)
        return value if variable is None else _for_variable(variable, value)

    def _set_child(
        self, child: _Child, batch: Mapping[str, values.StoredValue]
    ) -> tuple[Callable[[], None], dict[str, values.StoredValue]]:
        """Write one child's batch; returns its undo and the values that reached the model.

        Every name of the batch lands in the child's inputs; only the names the
        active scenarios do not hold reach the model.
        """
        forward = {name: value for name, value in batch.items() if name not in self._held_writes}
        previous = {name: child.inputs[name] for name in batch if name in child.inputs}
        model = child.model
        reached = dict(forward) if model is not None else {}
        if model is not None and forward:
            model.set(
                {
                    name: _for_variable(model.supported_variables[name], value)
                    for name, value in forward.items()
                }
            )
        child.inputs.update(batch)
        undo = {name: value for name, value in previous.items() if name in forward}

        def restore() -> None:
            child.inputs.update(previous)
            if child.model is not None and undo:
                try:
                    child.model.set(
                        {
                            name: _for_variable(child.model.supported_variables[name], value)
                            for name, value in undo.items()
                        }
                    )
                except Exception as exc:
                    self._fail(child, exc)

        return restore, reached

    @override
    def reset(self) -> None:
        """Put the composite into its start state: every child is rebuilt.

        The same rebuild an apply of the active scenarios makes: every child
        is built again at the active set, the texture returns to its nominals
        and active writes, session writes are dropped, the ones a channel
        fault holds among them, and a faulted reading serves the value it
        reads at the reset. An evolving composite anchors its time anew.
        """
        self._refresh()
        self._rebuild(self._active)

    def _restart(self) -> None:
        """Return every child to its start values without building it again.

        What a replay of another connector's writes starts from: setpoints
        return to their active writes or defaults and the texture to its
        nominals; a failed child is rebuilt. A faulted reading keeps the value
        it served when its fault became active.
        """
        self._refresh()
        for child in self._children.values():
            if child.model is None:
                self._build(child)
                continue
            try:
                child.model.reset()
            except Exception as exc:
                self._fail(child, exc)
                continue
            child.inputs = self._start_inputs(child)
            self._mark_baseline(child)
            self._advance_child(child, float(self._clock()), start=True)
        self._texture.reset()
        self._texture_demands = {}

    # -- the children's own variables ----------------------------------------

    def _model_variable(self, name: str) -> tuple[_Child, str]:
        model, separator, variable = name.partition(_MODEL_SEPARATOR)
        child = self._children.get(model)
        if not separator or child is None:
            raise ValueError(
                f"{name!r} names no model variable; use <model>/<name>, model in {self.models}"
            )
        if child.model is None:
            if child.status == STATUS_NO_DECK:
                raise ValueError(f"model {model!r} is not built: it names no deck")
            raise ValueError(f"model {model!r} has failed: {child.status}")
        if variable in self._channels or variable not in child.model.supported_variables:
            raise ValueError(f"model {model!r} has no variable {variable!r}")
        return child, variable

    def model_variables(self) -> dict[str, tuple[Variable, object]]:
        """Each built physics model's own variables, named ``<model>/<name>``.

        A model's own variables are the ones it declares beyond the view's
        channels. A failed model lists none.

        Returns:
            ``<model>/<name>`` -> ``(variable, start)``, models in name order and
            each model's variables in its declaration order. ``start`` is what
            the model held for a writable variable when it was built at the
            active scenarios; a read-only variable's is ``None``.
        """
        self._refresh()
        listed: dict[str, tuple[Variable, object]] = {}
        for child in self._children.values():
            if child.model is None:
                continue
            for name, variable in child.model.supported_variables.items():
                if name not in self._channels:
                    listed[f"{child.name}{_MODEL_SEPARATOR}{name}"] = (
                        variable,
                        child.starts.get(name),
                    )
        return listed

    def model_get(self, names: Sequence[str]) -> dict[str, object]:
        """Read the children's own variables, each named ``<model>/<name>``.

        Raises:
            ValueError: A name names no served model, a channel, an unknown
                variable, or a variable of a failed model.
        """
        self._refresh()
        outputs: dict[str, object] = {}
        for name in names:
            child, variable = self._model_variable(name)
            assert child.model is not None
            outputs[name] = child.model.get(variable)
        return outputs

    def model_set(self, values_by_name: Mapping[str, object]) -> None:
        """Write the children's own variables, each named ``<model>/<name>``.

        Raises:
            ValueError: A name names no served model, a channel, an unknown
                variable, or a variable of a failed model; or the child
                refuses the write.
        """
        self._refresh()
        batches: dict[str, tuple[_Child, dict[str, object]]] = {}
        for name, value in values_by_name.items():
            child, variable = self._model_variable(name)
            batches.setdefault(child.name, (child, {}))[1][variable] = value
        for child, batch in batches.values():
            assert child.model is not None
            child.model.set(batch)

    # -- the model log -------------------------------------------------------

    def log_event(self, event: str, **fields: object) -> None:
        """Append one event record to every physics model's log.

        A view with no physics model logs nothing here.

        Args:
            event: The record's ``event``.
            **fields: Further fields of the record.
        """
        for name in self._children:
            self._log(name, {**fields, "event": event})

    def _log(self, model: str, record: Mapping[str, object]) -> None:
        """Append one record to ``model``'s log, and hand it to the process logger."""
        entry = {"instance": self._instance, "pid": os.getpid(), "model": model, **record}
        line = self._log_line(entry)
        if record.get("event") == "failed":
            logger.warning(line)
        else:
            logger.info(line)
        if self._log_dir is None:
            return
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(
                self._log_dir / f"{model}.log", os.O_WRONLY | os.O_APPEND | os.O_CREAT, _LOG_MODE
            )
            try:
                if os.fstat(fd).st_uid == os.geteuid():
                    os.fchmod(fd, _LOG_MODE)
                os.write(fd, (line + "\n").encode("utf-8"))
            finally:
                os.close(fd)
        except OSError as exc:
            logger.warning(f"cannot append to the {model} log in {self._log_dir}: {exc}")

    @staticmethod
    def _log_line(entry: Mapping[str, object]) -> str:
        """One JSON line, its ``error`` cut so the line and its newline stay under the bound."""
        line = json.dumps(entry, sort_keys=True, ensure_ascii=False)
        error = entry.get("error")
        while (
            isinstance(error, str)
            and error
            and len(line.encode("utf-8")) >= (_LOG_RECORD_MAX_BYTES - 1)
        ):
            excess = len(line.encode("utf-8")) - (_LOG_RECORD_MAX_BYTES - 2)
            error = _cap_status(error, max(len(error.encode("utf-8")) - excess, 0))
            line = json.dumps({**entry, "error": error}, sort_keys=True, ensure_ascii=False)
        return line
