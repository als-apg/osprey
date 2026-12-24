"""The texture model: the simulator's value for every channel no simulated model wires.

:class:`TextureModel` is a ``LUMEModel`` built from two documents of the
simulator view, ``variables.json`` and ``behaviours.json``. It owns the VALUE of a
channel whose ``owner`` is ``texture`` or names a model the view marks
unserved, and the MOTION (keyed noise and drift) and clamp of every channel
the view declares, so a simulated model's readbacks can carry the same motion.

A texture channel reads ``clamp(held + drift(t) + couplings(t) + noise(t))``.
``held`` starts at the channel's nominal: the behaviour's ``start``, else the
unserved model's wiring ``default``, else the zero of the channel's
``value_type``. A paired readback starts at its setpoint's nominal. A
``linear`` channel holds the weighted sum of its inputs' held values, a
``linear`` input counting as its own sum. Noise and drift are pure functions
of the address and the epoch millisecond, so a live read and an archived
sample at the same instant agree. Writing a setpoint holds the
value and echoes it into the readback its ``pair`` names. A labelled readback
takes a state by index: the index of a labelled setpoint's label, or a number
written to the setpoint, which must be an integral index of the readback's
labels; a write the readback refuses holds nothing.

A ``noise`` record states one term: ``{absolute: sigma}`` adds ``sigma``
times a keyed normal draw, and ``{relative: f}`` adds ``f`` times
``held + drift + couplings`` times one. The active scenarios add motion
through :meth:`TextureModel.set_motion`: a coupled channel adds
``gain * (1 + gain_wander(t)) * driver(t)`` per coupling, where every channel
coupled to one driver sees the same ``driver(t)``, and a scenario's noise
record stands in for the seed's while it is held, drawing from its own
stream. A reading the active scenarios still serves its held value: no drift,
couplings or noise.

A waveform channel whose behaviour states ``pulse: {driver, enable}`` reads
:func:`~osprey_connectors.simulation.pulse.trace` at the read time, scaled by
the driver's held value and switched by the enable channel's held label, so
it moves on every read. Every other waveform channel reads its held array.

A float channel whose behaviour states ``topoff: {ceiling, lifetime_h, period_s}``
has the steady value ``ceiling * m`` of :mod:`~osprey_connectors.simulation.topoff`
and carries the tooth ``steady * (s(t) / m - 1)`` as motion on that steady
value, so it reads ``ceiling * s(t)`` and a stilled one serves the steady
value. A channel whose behaviour states ``topoff_lifetime: {of}`` holds the
named ``topoff`` behaviour's ``lifetime_h``.

A channel whose behaviour states ``gate: {inputs, gated}`` holds its gated value
while any input holds its blocking label, and its value by the rules above
otherwise. ``gated`` is typed by the channel: a float holds its value times
the factor ``gated``, so a gated reading keeps a small residual and its
motion; a bool or enum holds the label ``gated``; an int holds the integer
``gated``. An input is read as its own held value, gate included, and an
input the model does not hold never blocks. The gate is part of the held
value, so a read, :meth:`TextureModel.held` and every reader built on it --
the archive seed, a subscription comparing held values -- see it alike.

A channel whose behaviour states ``responds: {to, for_s, value}`` holds ``value``
for ``for_s`` seconds after each live write to the command ``to``, whichever
model serves it, and its value by the rules above otherwise; a second write while the response runs
starts its time again. A gate still wins: a gated channel holds its gated
value while a response runs. Only a write fires a response: the start state,
the active scenarios' writes and a reset fire none, and a reset ends a running
one. The response is part of the held value, as the gate is.

A command whose behaviour states ``momentary: {for_s}`` holds a written value for
``for_s`` seconds after each live write, and its nominal otherwise; a second
write while the time runs starts it again. Only a write starts the time: the
start state, the active scenarios' writes and a value put back are held as any
setpoint's, and a reset ends a running time. The fall-back is part of the held
value, as a response is, and the readback the write echoed into keeps the echo.

A setpoint whose channel states ``started_by: <command>`` holds a written value
without echoing it: its readback takes the setpoint's held value when the
command is written. A batch writing both holds the setpoint first.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np
import numpy.typing as npt
from lume.model import LUMEModel
from lume.variables import (
    EnumVariable,
    IntVariable,
    NDVariable,
    ScalarVariable,
    StrVariable,
    Variable,
)
from typing_extensions import override

from osprey_connectors.simulation import _frame as frame
from osprey_connectors.simulation import _typed_arrays, pulse, series, topoff, values
from osprey_connectors.simulation.envelope import declares_motion
from osprey_connectors.simulation.view import SETPOINT, retired_behaviours_spelling

if TYPE_CHECKING:  # pragma: no cover - typing only
    from osprey_connectors.simulation.records import (
        AlarmLimitsRecord,
        BehaviourRecord,
        BehavioursDocument,
        ChannelRecord,
        GateRecord,
        LinearTerm,
        ModelEntry,
        MomentaryRecord,
        NoiseRecord,
        PulseRecord,
        ResolvedCoupling,
        RespondsRecord,
        StreamRecord,
        VariablesDocument,
    )

__all__ = [
    "TEXTURE_OWNER",
    "TextureModel",
    "channel_value_type",
    "channel_variable",
    "is_float_channel",
]

#: The ``owner`` the simulator view writes for a channel no model wires.
TEXTURE_OWNER = "texture"

_MS_PER_S = 1000.0
_GAIN_WANDER_SUBKEY = b":gain_wander:"
_ABSOLUTE: Final = "absolute"
_RELATIVE: Final = "relative"
_SCENARIO_RELATIVE_SUBKEY = b":noise"
_SCENARIO_ABSOLUTE_SUBKEY = b":noise_abs"
_INT_UNBOUNDED = 2**63 - 1


def channel_value_type(channel: ChannelRecord) -> str:
    """A channel record's ``value_type``, ``float`` when it states none."""
    return channel.get("value_type") or values.DEFAULT_VALUE_TYPE


def _channel_dtype(channel: ChannelRecord) -> np.dtype[np.generic[object]]:
    """The dtype of a waveform channel's array: its ``element_type``, ``float64`` without one."""
    return np.dtype(channel.get("element_type") or "float64")


def is_float_channel(channel: ChannelRecord) -> bool:
    """Whether a channel record holds a ``float``."""
    return channel_value_type(channel) == "float"


def _bounds(channel: ChannelRecord) -> tuple[float | None, float | None] | None:
    """The view's ``value_range`` as ``(low, high)``; ``None`` when both sides are null."""
    bounds: Sequence[float | None] | None = channel.get("value_range")
    if bounds is None:
        return None
    low, high = bounds
    if low is None and high is None:
        return None
    return low, high


def _int_range(channel: ChannelRecord) -> tuple[int, int] | None:
    """An ``int`` variable's range from the view's ``value_range``; a null side is unbounded."""
    bounds = _bounds(channel)
    if bounds is None:
        return None
    low, high = bounds
    return (
        -_INT_UNBOUNDED if low is None else int(low),
        _INT_UNBOUNDED if high is None else int(high),
    )


def _float_range(channel: ChannelRecord) -> tuple[float, float] | None:
    """A scalar variable's range from the view's ``value_range``; a null side is unbounded."""
    bounds = _bounds(channel)
    if bounds is None:
        return None
    low, high = bounds
    return (
        -math.inf if low is None else float(low),
        math.inf if high is None else float(high),
    )


def _linear_terms(linear: Mapping[str, float | LinearTerm]) -> list[tuple[str, float]]:
    """``(input address, coefficient)`` pairs of a seed's ``linear`` map, sorted."""
    terms: list[tuple[str, float]] = []
    for address in sorted(linear):
        term = linear[address]
        coefficient = term["coefficient"] if isinstance(term, Mapping) else term
        terms.append((str(address), float(coefficient)))
    return terms


def _gate_inputs(inputs: Mapping[str, object] | None) -> list[tuple[str, object]]:
    """``(input address, blocking label)`` pairs of a seed's ``gate.inputs``, sorted.

    ``inputs`` is ``{<address>: <blocking_label>}``; a value may also be the
    record ``{blocking_label: <label>}``.
    """
    pairs: list[tuple[str, object]] = []
    stated = inputs or {}
    for address in sorted(stated, key=str):
        label = stated[address]
        if isinstance(label, Mapping):
            label = label["blocking_label"]
        pairs.append((str(address), label))
    return pairs


def _condition(stated: Mapping[str, object]) -> tuple[str, object]:
    """``(address, label)`` of a ``frame`` seed's ``{<address>: <label>}``.

    The value may also be the record ``{label: <label>}``.
    """
    ((address, label),) = stated.items()
    if isinstance(label, Mapping):
        label = label["label"]
    return str(address), label


@dataclass(frozen=True, eq=False)
class _Shown:
    """The picture a ``frame`` channel shows: its grid point and what it was computed from."""

    point: int
    background: _typed_arrays.StoredArray
    spot: frame.Spot | None
    array: _typed_arrays.StoredArray


def channel_variable(channel: ChannelRecord, nominal: values.StoredValue) -> Variable:
    """The LUME variable of one channel of the view's ``variables.json``.

    A setpoint the view marks writable is settable; every other channel is
    read-only. ``value_type`` picks the class: an ``EnumVariable`` over the
    channel's labels for ``bool`` and ``enum``, a ``StrVariable`` for
    ``string``, an ``NDVariable`` of the channel's ``shape`` and
    ``element_type`` for ``waveform``, an ``IntVariable`` for ``int`` and a ``ScalarVariable``
    otherwise, each bounded by the view's ``value_range``.

    Args:
        channel: The channel's record in ``variables.json``.
        nominal: Its start value, in its stored representation.

    Returns:
        The variable, named by the channel's address.
    """
    address = str(channel["address"])
    read_only = not (channel.get("role") == SETPOINT and channel.get("writable") is True)
    value_type = channel_value_type(channel)
    unit = channel.get("unit")
    if value_type in values.LABELLED_TYPES:
        options = values.channel_labels(channel)
        return EnumVariable(
            name=address, options=options, default_value=nominal, read_only=read_only
        )
    # The start value is in the stored representation of the channel's value
    # type, which the type checker does not see; ``model_validate`` validates
    # it exactly as the constructor would.
    if value_type == "string":
        return StrVariable.model_validate(
            {"name": address, "default_value": nominal, "read_only": read_only}
        )
    if value_type == "waveform":
        shape = tuple(int(size) for size in channel["shape"])
        dtype = _channel_dtype(channel)
        return NDVariable(
            name=address,
            shape=shape,
            dtype=dtype,
            default_value=np.asarray(nominal, dtype=dtype).reshape(shape),
            unit=unit,
            read_only=read_only,
        )
    if value_type == "int":
        return IntVariable.model_validate(
            {
                "name": address,
                "default_value": nominal,
                "value_range": _int_range(channel),
                "unit": unit,
                "read_only": read_only,
            }
        )
    return ScalarVariable.model_validate(
        {
            "name": address,
            "default_value": nominal,
            "value_range": _float_range(channel),
            "unit": unit,
            "read_only": read_only,
        }
    )


class TextureModel(LUMEModel):
    """Serve the texture-owned channels of a simulator view.

    Args:
        variables: The view's ``variables.json`` document (``models[]`` and
            ``channels[]``).
        seeds: The view's ``behaviours.json`` document (``behaviours`` by address).
        clock: Returns the current instant in epoch seconds.
        view_dir: The view's directory, which a seed's ``start_array`` is
            read from; ``None`` for a view whose seeds name no array.

    Raises:
        ValueError: ``seeds`` states a key under a retired name (``seeds``
            for ``behaviours``, a record's ``nominal`` for ``start``); or a
            seed's ``start_array`` is not its channel's array: it
            is no NumPy array file, or of another shape or element type; or a
            seed names one and ``view_dir`` is ``None``.
    """

    def __init__(
        self,
        variables: VariablesDocument,
        seeds: BehavioursDocument,
        *,
        clock: Callable[[], float] = time.time,
        view_dir: Path | None = None,
    ) -> None:
        retired = retired_behaviours_spelling(seeds)
        if retired is not None:
            raise ValueError(f"behaviours.json: {retired}")
        self._clock = clock
        self._view_dir = view_dir
        self._motion_clock = clock
        self._seeds: dict[str, BehaviourRecord] = {
            str(address): seed for address, seed in (seeds.get("behaviours") or {}).items()
        }
        self._channels: dict[str, ChannelRecord] = {
            str(channel["address"]): channel for channel in variables.get("channels", [])
        }
        models = variables.get("models", [])
        unserved_defaults = self._unserved_wiring_defaults(models)
        unserved = {str(model["name"]) for model in models if not model.get("simulated")}

        owned = sorted(
            address
            for address, channel in self._channels.items()
            if channel.get("owner", TEXTURE_OWNER) in (TEXTURE_OWNER, *unserved)
        )
        self._echo: dict[str, str] = {
            address: str(self._channels[address]["pair"])
            for address in owned
            if self._channels[address].get("role") == SETPOINT
            and self._channels[address].get("pair") not in (None, address)
            and str(self._channels[address]["pair"]) in owned
        }
        #: Each command's started setpoints, whose writes echo only when it is written.
        self._starts: dict[str, list[str]] = {}
        for address in self._echo:
            command = self._channels[address].get("started_by")
            if command is not None:
                self._starts.setdefault(str(command), []).append(address)
        self._started = frozenset(
            address for started in self._starts.values() for address in started
        )
        #: Each command's responding channels, and each responding channel's record.
        self._responders: dict[str, list[str]] = {}
        self._responds: dict[str, RespondsRecord] = {}
        for address in owned:
            record = (self._seeds.get(address) or {}).get("responds")
            if record:
                self._responds[address] = record
                self._responders.setdefault(str(record["to"]), []).append(address)
        #: Each command's last firing, in epoch seconds.
        self._fired: dict[str, float] = {}
        #: Each momentary command's stated seconds, and the instant of its last live write.
        self._momentary: dict[str, float] = {}
        for address in owned:
            momentary: MomentaryRecord | None = (self._seeds.get(address) or {}).get("momentary")
            if momentary:
                self._momentary[address] = float(momentary["for_s"])
        self._pressed: dict[str, float] = {}

        #: Each waveform posted at a rate: its posts per second and the channel
        #: that switches them, ``None`` for one that is always posted.
        self._streams: dict[str, tuple[float, str | None]] = {}
        for address in owned:
            stream: StreamRecord | None = (self._seeds.get(address) or {}).get("stream")
            if stream and values.is_waveform(channel_value_type(self._channels[address])):
                enable = stream.get("enable")
                self._streams[address] = (
                    float(stream["rate_hz"]),
                    None if enable is None else str(enable),
                )
        #: Each counter's stream, and each stream's counters.
        self._counts: dict[str, str] = {}
        self._counters: dict[str, list[str]] = {}
        for address in owned:
            counted = (self._seeds.get(address) or {}).get("counts")
            if counted is not None and str(counted) in self._streams:
                self._counts[address] = str(counted)
                self._counters.setdefault(str(counted), []).append(address)
        #: Each stream's posts since the last reset, the epoch second its next
        #: post is due (absent while it is off or not yet on its grid), and the
        #: streams posted since the last drain.
        self._posts: dict[str, int] = dict.fromkeys(self._streams, 0)
        self._stream_due: dict[str, float] = {}
        self._stream_pending: set[str] = set()

        #: Each array file a typed waveform's seed names, loaded once and held read-only.
        self._seed_arrays: dict[str, _typed_arrays.StoredArray] = {}
        #: Each stream whose array is computed at each post, with its backgrounds:
        #: every alternative with its condition, then the default with ``None``.
        self._frames: dict[str, frame.FrameRecord] = {}
        self._backgrounds: dict[
            str, list[tuple[tuple[str, object] | None, _typed_arrays.StoredArray]]
        ] = {}
        for address in self._streams:
            # ``frame`` is no key of the seed record's type, whose keys are fixed.
            stated = cast("Mapping[str, frame.FrameRecord | None]", self._seeds.get(address) or {})
            if "frame" in stated and self._is_picture(address):
                self._frames[address] = stated["frame"] or {}
                self._backgrounds[address] = self._frame_backgrounds(address)
        #: Each such stream's last posted grid point and the picture it shows, and
        #: what reads a channel this model does not hold.
        self._frame_points: dict[str, int] = {}
        self._frame_shown: dict[str, _Shown] = {}
        self._others: Callable[[str], object] | None = None
        self._nominals: dict[str, values.StoredValue] = {
            address: self._nominal(address, unserved_defaults.get(address)) for address in owned
        }
        for setpoint, readback in self._echo.items():
            self._nominals[readback] = self._echoed(readback, setpoint, self._nominals[setpoint])
        start = {address: self._derived(address, self._nominals) for address in owned}
        self._variables: dict[str, Variable] = {
            address: channel_variable(self._channels[address], start[address]) for address in owned
        }
        self._held: dict[str, values.StoredValue] = {}
        self._couple: dict[str, list[ResolvedCoupling]] = {}
        self._noise: dict[str, NoiseRecord] = {}
        self._still: frozenset[str] = frozenset()
        self._active: dict[str, object] = {}
        self.reset()

    @staticmethod
    def _unserved_wiring_defaults(models: Sequence[ModelEntry]) -> dict[str, object]:
        defaults: dict[str, object] = {}
        for model in models:
            if model.get("simulated"):
                continue
            for record in model.get("wiring") or []:
                for side in ("inputs", "reads"):
                    for entry in cast("list[dict[str, object]]", record.get(side) or []):
                        if "default" in entry:
                            also = cast("list[str]", entry.get("also") or [])
                            for address in (entry["address"], *also):
                                defaults.setdefault(str(address), entry["default"])
        return defaults

    def _echoed(
        self, readback: str, setpoint: str, value: values.StoredValue
    ) -> values.StoredValue:
        """The value ``readback`` holds for its setpoint's held ``value``.

        A labelled readback takes a state by index: a labelled setpoint's label
        gives its index in the setpoint's labels, a number must be an integral
        index. Any other readback takes the value itself.

        Raises:
            ValueError: The readback refuses the value or the index.
        """
        if channel_value_type(self._channels[readback]) not in values.LABELLED_TYPES:
            return self._coerce(readback, value)
        setpoint_channel = self._channels[setpoint]
        if channel_value_type(setpoint_channel) in values.LABELLED_TYPES:
            index: object = values.channel_labels(setpoint_channel).index(str(value))
        elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
            index = int(value)
        else:
            index = value
        return self._coerce(readback, index)

    def _coerce(self, address: str, value: object) -> values.StoredValue:
        channel = self._channels[address]
        if _typed_arrays.is_typed(channel):
            return _typed_arrays.stored(value, channel.get("shape"), channel["element_type"])
        return values.coerce(
            value.tolist() if isinstance(value, np.ndarray) else value,
            channel_value_type(channel),
            channel.get("options"),
            channel.get("shape"),
            channel.get("element_type"),
        )

    def _seed_array(self, address: str, named: str) -> values.StoredValue:
        """The array file ``named`` under the view, as the start value of ``address``.

        The file is the channel's array: of its element type, and of its shape
        or as many elements in one dimension. It is loaded without unpickling.
        A channel that states its element type holds the loaded array itself,
        read-only, and every such channel whose seed names the same file holds
        that one array.

        Raises:
            ValueError: The file is not that array, or the model has no view
                directory to read it from.
        """
        channel = self._channels[address]
        if self._view_dir is None:
            raise ValueError(
                f"the behaviour of {address} names the array {named}, and the model was given "
                "no view directory to read it from"
            )
        array = self._seed_arrays.get(named)
        if array is None:
            try:
                array = np.load(self._view_dir / named, allow_pickle=False)
            except (OSError, ValueError) as refusal:
                raise ValueError(
                    f"the behaviour of {address} names {named}, which is no NumPy array file of "
                    f"numbers: {refusal}"
                ) from None
        shape = [int(size) for size in channel.get("shape") or ()]
        dtype = _channel_dtype(channel)
        if not isinstance(array, np.ndarray) or array.dtype != dtype:
            raise ValueError(
                f"the behaviour of {address} names {named}, which holds "
                f"{getattr(array, 'dtype', type(array).__name__)}, and the channel is {dtype}"
            )
        if list(array.shape) not in (shape, [math.prod(shape)]):
            raise ValueError(
                f"the behaviour of {address} names {named}, which holds an array of shape "
                f"{array.shape}, and the channel's shape is {shape}"
            )
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise ValueError(
                f"the behaviour of {address} names {named}, which holds a number that is not finite"
            )
        if not _typed_arrays.is_typed(channel):
            stored: list[float] = array.astype(np.float64, copy=False).reshape(-1).tolist()
            return stored
        self._seed_arrays[named] = array
        return _typed_arrays.frozen(array)

    def _nominal(self, address: str, wiring_default: object) -> values.StoredValue:
        channel = self._channels[address]
        seed = self._seeds.get(address, {})
        held = topoff.held_value(seed, self._seeds.get)
        if held is not None:
            return self._coerce(address, held)
        if seed.get("start") is not None:
            return self._coerce(address, seed["start"])
        if seed.get("start_array") is not None:
            return self._seed_array(address, seed["start_array"])
        if address in self._frames:
            return self._backgrounds[address][-1][1]
        if wiring_default is not None:
            return self._coerce(address, wiring_default)
        if _typed_arrays.is_typed(channel):
            return _typed_arrays.zeros(channel.get("shape"), channel["element_type"])
        return values.zero(
            channel_value_type(channel), channel.get("options"), channel.get("shape")
        )

    @property
    @override
    def supported_variables(self) -> dict[str, Variable]:
        """The texture-owned channels, by address."""
        return self._variables

    @override
    def reset(self) -> None:
        """Return every texture-owned channel to its nominal, then apply the active writes.

        Every running response ends, and every momentary command's time. Every
        stream's count returns to zero, and a post not yet drained is dropped.
        """
        self._fired = {}
        self._pressed = {}
        self._held = {address: self._nominals[address] for address in self._variables}
        self.write(self._active, at=None)
        self._posts = dict.fromkeys(self._streams, 0)
        self._stream_due = {}
        self._stream_pending = set()
        self._frame_points = {}
        self._frame_shown = {}

    def set_active(self, writes: Mapping[str, object]) -> None:
        """Make the active scenarios' writes the start state, and reset to it.

        An active write is held whether or not its channel is settable, and a
        setpoint's write echoes into its readback as a set does.

        Args:
            writes: Values by texture-owned address; empty for none.

        Raises:
            ValueError: A value is refused for its channel's value_type; the
                model keeps its earlier start state and held values.
        """
        previous, held = self._active, self._held
        self._active = dict(writes)
        try:
            self.reset()
        except ValueError:
            self._active, self._held = previous, held
            raise

    def held(self, names: Sequence[str]) -> dict[str, values.StoredValue]:
        """Each channel's held value, without motion or clamp.

        A ``linear`` channel holds the weighted sum of its inputs' held values;
        an input the model does not hold counts as zero. A ``responds``
        channel holds its response's value while the response runs, a
        ``momentary`` command its nominal once its time has run out, and a
        ``gate`` channel its gated value while any input holds its blocking
        label.

        Args:
            names: Texture-owned addresses.

        Returns:
            The held value by address, in its stored representation.
        """
        return {name: self._held_value(name) for name in names}

    def reach(self) -> dict[str, frozenset[str]]:
        """What a write to each settable channel can change, by address.

        The channel itself, the readback it echoes into, and every channel
        downstream of either: a ``linear`` channel summing it, a ``gate``
        channel it blocks, a ``pulse`` waveform it drives or enables. A command
        also reaches the channels responding to it and the readbacks of the
        setpoints it starts; a started setpoint does not reach its readback.
        """
        downstream: dict[str, set[str]] = {}
        for address in self._variables:
            seed = self._seeds.get(address) or {}
            sources = [source for source, _ in _linear_terms(seed.get("linear") or {})]
            gate = seed.get("gate")
            sources += [source for source, _ in _gate_inputs(gate.get("inputs") if gate else None)]
            record = self._pulse(address)
            if record is not None:
                sources += [str(record["driver"]), str(record["enable"])]
            for source in sources:
                downstream.setdefault(source, set()).add(address)
        reach: dict[str, frozenset[str]] = {}
        for address, variable in self._variables.items():
            if variable.read_only:
                continue
            found = {address, *self._responders.get(address, ())}
            if address not in self._started:
                found.add(self._echo.get(address, address))
            found.update(self._echo[started] for started in self._starts.get(address, ()))
            pending = list(found)
            while pending:
                for dependent in downstream.get(pending.pop(), ()):
                    if dependent not in found:
                        found.add(dependent)
                        pending.append(dependent)
            reach[address] = frozenset(found)
        return reach

    def _held_value(self, address: str) -> values.StoredValue:
        return self._derived(address, self._held)

    def _derived(self, address: str, held: Mapping[str, values.StoredValue]) -> values.StoredValue:
        """A channel's value from ``held``: its weighted sum, then its response, then its gate.

        A channel that counts a stream reads the stream's posts instead.
        """
        counted = self._counts.get(address)
        if counted is not None:
            return self._posts[counted]
        return self._gated(
            address, self._responding(address, self._weighted_sum(address, held)), held
        )

    def _responding(self, address: str, value: values.StoredValue) -> values.StoredValue:
        """``value``, or the ``responds`` value while the response to its command runs."""
        record = self._responds.get(address)
        if record is None:
            return value
        fired = self._fired.get(str(record["to"]))
        if fired is None or float(self._clock()) - fired >= float(record["for_s"]):
            return value
        return self._coerce(address, record["value"])

    def _weighted_sum(
        self, address: str, held: Mapping[str, values.StoredValue]
    ) -> values.StoredValue:
        """``held[address]``, or for a ``linear`` channel the weighted sum of its inputs.

        A ``momentary`` command whose time has run out reads its nominal.
        """
        linear = self._seeds.get(address, {}).get("linear")
        if not linear:
            pressed = self._pressed.get(address)
            if pressed is not None and float(self._clock()) - pressed >= self._momentary[address]:
                return self._nominals[address]
            return held[address]
        return sum(
            coefficient * values._real(self._derived(source, held)) if source in held else 0.0
            for source, coefficient in _linear_terms(linear)
        )

    def _gated(
        self, address: str, value: values.StoredValue, held: Mapping[str, values.StoredValue]
    ) -> values.StoredValue:
        """``value``, or the seed's gated value while any ``gate`` input blocks."""
        gate = self._seeds.get(address, {}).get("gate")
        if not gate or not self._blocked(gate, held):
            return value
        gated = gate["gated"]
        value_type = channel_value_type(self._channels[address])
        if value_type == "float":
            return values._real(value) * values._real(gated)
        if value_type == "int":
            return int(gated)
        if value_type in values.LABELLED_TYPES:
            return self._coerce(address, gated)
        return value

    def _blocked(self, gate: GateRecord, held: Mapping[str, values.StoredValue]) -> bool:
        """Whether any input of ``gate`` holds its blocking label."""
        return any(
            source in held
            and source in self._channels
            and self._derived(source, held) == self._coerce(source, label)
            for source, label in _gate_inputs(gate.get("inputs"))
        )

    def set_motion(
        self,
        couple: Mapping[str, Sequence[ResolvedCoupling]],
        noise: Mapping[str, NoiseRecord],
        *,
        still: frozenset[str] = frozenset(),
    ) -> None:
        """Hold the active scenarios' motion until the next call.

        Args:
            couple: Couplings by address, each ``{driver, gain, gain_wander?,
                drive}``: ``drive`` is the driver's ``{kind, amplitude,
                period_s}`` and ``gain_wander`` an optional ``{amplitude,
                period_s}``. Empty for no coupling.
            noise: Noise records by address, each ``{absolute: <sigma>}`` or
                ``{relative: <fraction>}``, standing in for the seed's.
                Empty for the seeds' noise.
            still: Addresses served without motion.
        """
        self._couple = {str(address): list(terms) for address, terms in couple.items()}
        self._noise = {str(address): {**entry} for address, entry in noise.items()}
        self._still = frozenset(str(address) for address in still)

    def motion(self, address: str, t_s: object, base: object = 0.0) -> npt.NDArray[np.float64]:
        """The motion of a channel at absolute epoch seconds.

        Drift, then the held couplings, then a ``topoff`` seed's tooth
        ``base * (s(t) / m - 1)``, then noise: the held scenario's noise
        record, else the seed's. An absolute term is its sigma times a keyed
        normal draw; a relative term scales ``base`` plus drift, couplings
        and tooth. Every term is a pure function of the address and the
        epoch time.

        Args:
            address: Any address the view declares.
            t_s: Epoch seconds; any shape.
            base: The value the motion is added to, which a relative noise
                term scales; a scalar or an array shaped like ``t_s``.

        Returns:
            A float64 array with the shape of ``t_s``; zero for a channel
            without motion, stilled, or not of type float.
        """
        times = np.asarray(t_s, dtype=np.float64)
        flat = times.reshape(-1)
        total = np.zeros(flat.shape, dtype=np.float64)
        channel = self._channels.get(address)
        if channel is None or not is_float_channel(channel) or address in self._still:
            return total.reshape(times.shape)
        seed = self._seeds.get(address) or {}
        key = series.channel_key_bytes(address)
        drift = seed.get("drift")
        if drift:
            total = total + series.wander(
                key, flat, float(drift["amplitude"]), float(drift["period_s"])
            )
        for coupling in self._couple.get(address, ()):
            total = total + self._coupling(address, coupling, flat)
        record = topoff.topoff_record(seed)
        if record is not None:
            tau, period = topoff.tau_period(record)
            total = total + self._tooth(tau, period, topoff.period_mean(record), flat, base)
        term, value, subkey = self._noise_term(address)
        if value:
            normals = series.keyed_normals(key + subkey, np.rint(flat * _MS_PER_S).astype(np.int64))
            if term == _RELATIVE:
                scaled = np.asarray(base, dtype=np.float64).reshape(-1) + total
                total = total + scaled * value * normals
            else:
                total = total + value * normals
        return total.reshape(times.shape)

    def has_motion(self, address: str) -> bool:
        """Whether :meth:`motion` can be non-zero for *address*.

        True for a ``pulse`` waveform channel, whose trace changes with
        time. Otherwise true exactly for a float channel the held motion does
        not still, with seed drift, a ``topoff`` seed, a held coupling, or a
        non-zero noise term under the held motion.
        """
        if self._pulse(address) is not None:
            return True
        channel = self._channels.get(address)
        if channel is None or not is_float_channel(channel) or address in self._still:
            return False
        seed = self._seeds.get(address) or {}
        if self._couple.get(address) or topoff.topoff_record(seed) is not None:
            return True
        if address not in self._noise:
            return declares_motion(seed)
        return bool(seed.get("drift") or self._noise_term(address)[1])

    def _noise_term(self, address: str) -> tuple[str, float, bytes]:
        """The noise record acting on *address*: ``(term, value, stream subkey)``.

        The held scenario's record, when there is one, stands in for the
        seed's entirely and draws from its own stream; the seed's draws from
        the channel's key. No record is an absolute term of 0.0.
        """
        replacement = self._noise.get(address)
        term: Literal["absolute", "relative"]
        if replacement is None:
            record = (self._seeds.get(address) or {}).get("noise") or {}
            term = _RELATIVE if _RELATIVE in record else _ABSOLUTE
            return term, float(record.get(term) or 0.0), b""
        term = _RELATIVE if _RELATIVE in replacement else _ABSOLUTE
        subkey = _SCENARIO_RELATIVE_SUBKEY if term == _RELATIVE else _SCENARIO_ABSOLUTE_SUBKEY
        return term, float(replacement.get(term) or 0.0), subkey

    @staticmethod
    def _tooth(
        tau: float, period: float, mean: float, times: npt.NDArray[np.float64], base: object
    ) -> npt.NDArray[np.float64]:
        """The top-off tooth ``base * (s(t) / m - 1)`` on the level ``base``.

        ``tau`` and ``period`` are a ``topoff`` record's, in seconds, and
        ``mean`` its sawtooth's mean ``m``.
        """
        unit = np.exp(-np.mod(times, period) / tau)
        level = np.asarray(base, dtype=np.float64).reshape(-1)
        tooth: npt.NDArray[np.float64] = level * (unit / mean - 1.0)
        return tooth

    @staticmethod
    def _coupling(
        address: str, coupling: ResolvedCoupling, times: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """``gain * (1 + gain_wander(t)) * driver(t)`` of one coupling."""
        driver = str(coupling["driver"])
        drive = coupling["drive"]
        signal = series.wander(
            series.driver_key_bytes(driver),
            times,
            float(drive["amplitude"]),
            float(drive["period_s"]),
        )
        gain: float | npt.NDArray[np.float64] = float(coupling["gain"])
        envelope = coupling.get("gain_wander")
        if envelope:
            gain = gain * (
                1.0
                + series.wander(
                    series.channel_key_bytes(address) + _GAIN_WANDER_SUBKEY + driver.encode(),
                    times,
                    float(envelope["amplitude"]),
                    float(envelope["period_s"]),
                )
            )
        return np.asarray(gain * signal, dtype=np.float64)

    def _pulse(self, address: str) -> PulseRecord | None:
        """The ``pulse`` record of a waveform channel, ``None`` when it has none."""
        channel = self._channels.get(address)
        if channel is None or not values.is_waveform(channel_value_type(channel)):
            return None
        return (self._seeds.get(address) or {}).get("pulse") or None

    def _pulse_trace(
        self, address: str, record: PulseRecord, t_s: float
    ) -> npt.NDArray[np.float64]:
        """The trace of a ``pulse`` channel at *t_s* from its driver and enable held values.

        A driver or enable channel the model does not hold counts as zero or
        off, so the trace reads flat zero.
        """
        driver_address = str(record["driver"])
        enable_address = str(record["enable"])
        driver = (
            values._real(self._held_value(driver_address)) if driver_address in self._held else 0.0
        )
        enable = False
        if enable_address in self._held:
            labels = values.channel_labels(self._channels[enable_address])
            enable = self._held_value(enable_address) == labels[-1]
        return pulse.trace(address, t_s, driver, enable)

    # -- waveforms posted at a rate -------------------------------------------
    #
    # A stream posts on the grid of its rate, counted from the epoch: the n-th
    # grid point is ``n / rate_hz``. Which point an instant falls after is a
    # function of the instant alone, so a later model that shows another frame
    # at each post can take the frame's index from it.

    def _stream_on(self, address: str) -> bool:
        """Whether the stream at ``address`` is switched on; one with no switch always is."""
        enable = self._streams[address][1]
        if enable is None:
            return True
        if enable not in self._held:
            return False
        return bool(self._held_value(enable) == values.channel_labels(self._channels[enable])[-1])

    def _advance_streams(self, t_s: float, *, post: bool = True) -> None:
        """Post every stream whose next post is due by ``t_s``.

        A stream that is on and has no post due yet joins its grid: its first
        post is the next grid point after ``t_s``. One that is due is posted
        once, however many grid points have passed, and counted unless its
        last post is not drained yet. One that is off leaves its grid. With
        ``post`` unset the streams join and leave their grids and none is
        posted, so one that is due stays due.
        """
        for address, (rate_hz, _) in self._streams.items():
            if not self._stream_on(address):
                self._stream_due.pop(address, None)
                continue
            due = self._stream_due.get(address)
            if due is None:
                self._stream_due[address] = (math.floor(t_s * rate_hz) + 1) / rate_hz
                continue
            if not post or t_s < due:
                continue
            if address not in self._stream_pending:
                self._stream_pending.add(address)
                self._posts[address] += 1
            # The grid point after ``t_s``; never the one just posted, whatever
            # the rounding of ``t_s * rate_hz`` at a grid point.
            point = max(math.floor(t_s * rate_hz), round(due * rate_hz))
            self._stream_due[address] = (point + 1) / rate_hz
            if address in self._frames:
                self._frame_points[address] = point

    def _stream_deadline(self) -> float | None:
        """The earliest epoch second a stream's post is due, ``None`` when none is."""
        return min(self._stream_due.values(), default=None)

    def _drain_streams(self) -> set[str]:
        """The streams posted since the last call and the channels that count them, drained."""
        posted = self._stream_pending
        self._stream_pending = set()
        return posted.union(*(self._counters.get(address, ()) for address in posted))

    def _stream_posts(self, names: Sequence[str]) -> dict[str, int]:
        """The posts since the last reset of each of ``names`` that is a stream."""
        return {name: self._posts[name] for name in names if name in self._posts}

    # -- frames computed at each post -------------------------------------------
    #
    # A stream whose behaviour states ``frame`` shows a picture computed for a grid
    # point of its rate: the point of its last post, and before any post the
    # point at or before the read. The picture of one point is computed once
    # and shown until the next, so a post and a later read of it are equal.

    def _is_picture(self, address: str) -> bool:
        """Whether ``address`` is a waveform of two dimensions and an integer element type."""
        channel = self._channels[address]
        return (
            _typed_arrays.is_typed(channel)
            and len(channel.get("shape") or ()) == 2
            and np.dtype(channel["element_type"]).kind in "iu"
        )

    def _frame_ceiling(self, address: str) -> int:
        """The most a pixel of the ``frame`` at ``address`` holds."""
        stated = self._frames[address].get("ceiling")
        if stated is not None:
            return int(stated)
        return int(np.iinfo(np.dtype(self._channels[address]["element_type"])).max)

    def _frame_backgrounds(
        self, address: str
    ) -> list[tuple[tuple[str, object] | None, _typed_arrays.StoredArray]]:
        """The backgrounds of the ``frame`` at ``address``, each cut to 0 and the ceiling."""
        channel = self._channels[address]
        ceiling = self._frame_ceiling(address)

        def loaded(named: str) -> _typed_arrays.StoredArray:
            array = self._seed_array(address, named)
            if not isinstance(array, np.ndarray):
                raise ValueError(
                    f"the behaviour of {address} names {named}, which is no typed array"
                )
            if array.size and (array.min() < 0 or array.max() > ceiling):
                return _typed_arrays.frozen(np.clip(array, 0, ceiling))
            return array

        stated = self._frames[address].get("background")
        if not stated:
            return [(None, _typed_arrays.zeros(channel.get("shape"), channel["element_type"]))]
        backgrounds: list[tuple[tuple[str, object] | None, _typed_arrays.StoredArray]] = [
            (_condition(alternative["used_while"]), loaded(alternative["array"]))
            for alternative in stated.get("alternatives") or ()
        ]
        backgrounds.append((None, loaded(stated["array"])))
        return backgrounds

    def _read_others_with(self, read: Callable[[str], object]) -> None:
        """Read a channel this model does not hold through ``read``, for a ``frame``.

        The composite that owns this model hands it the read of a channel
        another model serves: its value, or ``None`` when it has none.
        """
        self._others = read

    def _frame_input(self, address: str) -> object:
        """What the channel a ``frame`` names reads now, ``None`` when nothing serves it."""
        if address in self._variables:
            return self._get([address])[address]
        return None if self._others is None else self._others(address)

    def _frame_reads(self, address: str, label: object) -> bool:
        """Whether the channel a ``frame`` names reads ``label``."""
        value = self._frame_input(address)
        if value is None or address not in self._channels:
            return False
        try:
            return bool(self._coerce(address, value) == self._coerce(address, label))
        except ValueError:
            return False

    def _frame_number(self, address: object) -> float:
        """The number the channel a ``frame`` names reads now, NaN when it reads none."""
        value = self._frame_input(str(address))
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            return math.nan
        return float(value)

    def _frame_spot(self, stated: frame.FrameSpot | None) -> frame.Spot | None:
        """The spot of a ``frame`` as its channels state it now, ``None`` when none is drawn."""
        if not stated:
            return None
        shown_while = stated.get("shown_while")
        if shown_while and not self._frame_reads(*_condition(shown_while)):
            return None
        spot = frame.Spot(
            x=self._frame_number(stated["centre"]["x"]),
            y=self._frame_number(stated["centre"]["y"]),
            size_x=self._frame_number(stated["size"]["x"]),
            size_y=self._frame_number(stated["size"]["y"]),
            counts=self._frame_number(stated["intensity"]) * float(stated["counts_per_unit"]),
        )
        return spot if spot.drawn else None

    def _frame(self, address: str, t_s: float) -> _typed_arrays.StoredArray:
        """The picture the ``frame`` at ``address`` shows to a read at ``t_s``.

        A stream that is off shows the picture it showed last. With no noise
        and nothing changed since the picture before, that array is shown again.
        """
        shown = self._frame_shown.get(address)
        if shown is not None and not self._stream_on(address):
            return shown.array
        rate_hz = self._streams[address][0]
        point = self._frame_points.get(address)
        if point is None:
            point = math.floor(t_s * rate_hz)
        if shown is not None and shown.point == point:
            return shown.array
        record = self._frames[address]
        background = next(
            array
            for condition, array in self._backgrounds[address]
            if condition is None or self._frame_reads(*condition)
        )
        stated = record.get("spot")
        spot = self._frame_spot(stated)
        noise = float(record.get("noise") or 0.0)
        if (
            not noise
            and shown is not None
            and shown.background is background
            and shown.spot == spot
        ):
            array = shown.array
        else:
            rows, columns = (int(size) for size in self._channels[address]["shape"])
            window = None
            if spot is not None and stated is not None:
                lengths, pixel, flip = (
                    stated["length_per_pixel"],
                    stated.get("centre_pixel"),
                    stated.get("flip") or {},
                )
                window = frame.spot_window(
                    spot,
                    (rows, columns),
                    length_per_pixel=(float(lengths["x"]), float(lengths["y"])),
                    centre_pixel=None if not pixel else (float(pixel["x"]), float(pixel["y"])),
                    flip=(bool(flip.get("x")), bool(flip.get("y"))),
                )
            array = frame.compose(
                background,
                (rows, columns),
                window,
                noise=noise,
                key=series.channel_key_bytes(address),
                t_s=point / rate_hz,
                ceiling=self._frame_ceiling(address),
            )
        self._frame_shown[address] = _Shown(point, background, spot, array)
        return array

    def clamp(self, address: str, value: float) -> float:
        """Clamp a float into the seed's ``clamp`` band; a null side is unbounded."""
        band = self._seeds.get(address, {}).get("clamp")
        if not band:
            return value
        return series.clamp(value, band[0], band[1])

    def alarm_limits(self, address: str) -> AlarmLimitsRecord | None:
        """The seed's ``alarm_limits``, or ``None`` for a channel that states none."""
        return self._seeds.get(address, {}).get("alarm_limits") or None

    def _read_motion_at(self, clock: Callable[[], float]) -> None:
        """Take the motion and pulse traces of a read at ``clock``'s instant from now on.

        The composite that owns this model hands it the clock its reads
        follow. Writes, responses and momentary releases stay on the model's
        own clock.
        """
        self._motion_clock = clock

    @override
    def _get(self, names: list[str]) -> dict[str, object]:
        t_s = float(self._motion_clock())
        outputs: dict[str, object] = {}
        for name in names:
            held = self._held_value(name)
            channel = self._channels[name]
            if is_float_channel(channel):
                level = values._real(held)
                outputs[name] = self.clamp(name, level + float(self.motion(name, t_s, base=level)))
            elif values.is_waveform(channel_value_type(channel)):
                array: values.StoredValue
                if name in self._frames:
                    array = self._frame(name, t_s)
                else:
                    record = self._pulse(name)
                    array = held if record is None else self._pulse_trace(name, record, t_s)
                outputs[name] = np.asarray(array, dtype=_channel_dtype(channel)).reshape(
                    tuple(int(size) for size in channel["shape"])
                )
            else:
                outputs[name] = held
        return outputs

    @override
    def _set(self, values_by_name: dict[str, object]) -> None:
        self.write(values_by_name, at=float(self._clock()))

    def write(self, values_by_name: Mapping[str, object], *, at: float | None) -> None:
        """Hold one write, made at ``at``.

        The values of texture-owned channels are held; a name another model
        serves is the write's act alone, its value not held here. A started
        setpoint is held without its echo. Each command written, whichever
        model serves it, moves the readback of every setpoint it starts to the
        setpoint's held value, this write's targets included, and fires its
        responses at ``at``; with ``at`` ``None`` it fires none. A momentary
        command written at ``at`` reads the value until its stated seconds
        after it; written with ``at`` ``None`` it holds the value. Nothing is
        held when one value is refused.

        Args:
            values_by_name: The write's values by address.
            at: The instant of the write in epoch seconds, or ``None`` for a
                write that fires no response.

        Raises:
            ValueError: A value is refused for its channel.
        """
        coerced = {
            name: self._coerce(name, value)
            for name, value in values_by_name.items()
            if name in self._variables
        }
        targets = {**self._held, **coerced}
        echoes = {
            self._echo[name]: self._echoed(self._echo[name], name, value)
            for name, value in coerced.items()
            if name in self._echo and name not in self._started
        }
        for command in values_by_name:
            for setpoint in self._starts.get(command, ()):
                echoes[self._echo[setpoint]] = self._echoed(
                    self._echo[setpoint], setpoint, targets[setpoint]
                )
        self._held.update(coerced)
        self._held.update(echoes)
        for name in coerced:
            if name in self._momentary:
                if at is None:
                    self._pressed.pop(name, None)
                else:
                    self._pressed[name] = at
        if at is not None:
            self._fired.update(
                dict.fromkeys((name for name in values_by_name if name in self._responders), at)
            )

    def replay(self, entries: Sequence[tuple[str, object, float | None]]) -> None:
        """Hold journalled writes in order, each made at the time it was written.

        Each ``(address, value, t_s)`` is taken as :meth:`write` takes a write
        made at ``t_s``; an entry without a time holds its value and fires
        nothing. Nothing is held when one entry is refused.

        Args:
            entries: Writes in the order they were written; an address
                another model serves is the entry's act alone.

        Raises:
            ValueError: A value is refused for its channel.
        """
        held, fired, pressed = dict(self._held), dict(self._fired), dict(self._pressed)
        try:
            for address, value, t_s in entries:
                self.write({address: value}, at=t_s)
        except ValueError:
            self._held, self._fired, self._pressed = held, fired, pressed
            raise
