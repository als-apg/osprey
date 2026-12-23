"""The passes a simulator publishes in, the same in a container and in process.

A simulator publishes channel values in passes. Both venues drive the rules
here: the runner that serves the simulator in its container posts each pass
on Channel Access and PVAccess, and the in-process simulator tells each pass
to its subscriptions.

* A **write pass** follows each client write. It reads back what the write
  can change (:meth:`PassRoster.readback`), less the ``periodic`` channels,
  and publishes the written channels and those whose value changed.
* A **periodic pass** reads every channel and publishes those whose value
  changed; ``periodic`` channels and the ``HEARTBEAT`` and ``UPTIME`` server
  health addresses are published by it alone. The next one starts a tick,
  ``simulation.tick_s``, after the last one ended.
* A **timed pass** advances the time-driven models and publishes the ``fast``
  channels, at ``simulation.fast_tick_s``, and the channels a model emitted
  (``event`` readings, streamed waveforms and their counters) when they fall
  due; both even at a repeated value. A view with no such channel runs none.

:class:`PassScheduler` says when each pass is due, on an instant its caller
reads; :class:`PassRoster` names what each pass reads, from each wiring
record's ``refresh`` (:data:`~osprey_connectors.simulation.view.REFRESH`); the
functions say which values a pass publishes and which it publishes at a
repeated value. Nothing here sleeps, reads a clock or touches a model.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from osprey_connectors.simulation.view import (
    BEHAVIOURS_FILE,
    PERIODIC,
    PERIODIC_SERVER_HEALTH,
    REFRESH,
    SETPOINT,
)

if TYPE_CHECKING:
    from osprey_connectors.simulation.view import SimulatorView

__all__ = [
    "Due",
    "PassRoster",
    "PassScheduler",
    "changed_outputs",
    "forced_names",
    "readback",
    "timed_pass_names",
    "untimed_outputs",
]

# The refresh words of the view's vocabulary, taken from it, never restated.
_, _, _FAST, _EVENT = REFRESH
_WAVEFORM = "waveform"


def _period(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"{name} must be a number greater than zero, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class Due:
    """What is due at one instant.

    Attributes:
        periodic: A periodic pass is due.
        timed: A timed pass is due, for the fast period or a deadline.
        fast: The fast period fell due, so the timed pass reads the ``fast``
            channels; false on a timed pass run for a deadline alone.
    """

    periodic: bool
    timed: bool
    fast: bool


class PassScheduler:
    """When each pass is due, from the instants its caller hands it.

    The instants are read from a monotonic clock, so a wall clock set back
    or forward moves no pass; a deadline read on the wall clock is handed in
    on the same monotonic clock.

    The next periodic pass is due a tick after the last one ended, so however
    long a pass takes the simulator rests a tick between two. Fast passes fall
    on a grid one fast period apart, so their rate holds however long each
    takes; a grid fallen a period behind starts again from the instant the
    pass ran. A timed pass is also due at the time-driven models' next
    deadline. A scheduler for a roster with no timed channel
    (``timed=False``) never has a timed pass due.

    Args:
        tick_s: ``simulation.tick_s``, seconds greater than zero, or ``None``
            for no periodic pass at all.
        fast_tick_s: ``simulation.fast_tick_s``, seconds greater than zero.
        timed: Whether the roster holds a ``fast``, ``event`` or streamed
            channel (:attr:`PassRoster.timed`).
        now: The instant the scheduler starts at, in seconds: the first
            periodic pass is due a tick after it, the first fast pass a fast
            period after it.

    Raises:
        ValueError: ``tick_s`` or ``fast_tick_s`` is not a finite number
            greater than zero.
    """

    def __init__(
        self, tick_s: float | None, fast_tick_s: float, *, timed: bool, now: float
    ) -> None:
        self._tick_s = math.inf if tick_s is None else _period("tick_s", tick_s)
        self._fast_tick_s = _period("fast_tick_s", fast_tick_s)
        self._timed = timed
        self._periodic_from = float(now)
        self._periodic_running = False
        self._grid = float(now)

    @property
    def tick_s(self) -> float:
        """The tick, in seconds; ``math.inf`` for no periodic pass."""
        return self._tick_s

    @property
    def fast_tick_s(self) -> float:
        """The fast period, in seconds."""
        return self._fast_tick_s

    @property
    def timed(self) -> bool:
        """Whether timed passes run at all."""
        return self._timed

    @property
    def periodic_running(self) -> bool:
        """Whether a periodic pass is under way (:meth:`periodic_started` to :meth:`periodic_ended`)."""
        return self._periodic_running

    def due(self, now: float, deadline: float | None = None) -> Due:
        """What is due at ``now``.

        Args:
            now: The current instant, in seconds.
            deadline: The time-driven models' next deadline, or ``None``. One
                at or before ``now`` makes a timed pass due.

        Returns:
            The passes due. A periodic pass is never due while one is under
            way (:meth:`periodic_started` to :meth:`periodic_ended`).
        """
        periodic = not self._periodic_running and now >= self._periodic_from + self._tick_s
        fast = self._timed and now >= self._grid + self._fast_tick_s
        stepped = self._timed and deadline is not None and deadline <= now
        return Due(periodic=periodic, timed=fast or stepped, fast=fast)

    def wake(self, now: float, deadline: float | None = None, *, timed: bool = True) -> float:
        """The instant the next pass falls due, never before ``now``.

        Args:
            now: The current instant, in seconds.
            deadline: The time-driven models' next deadline, or ``None``.
            timed: ``False`` leaves timed passes out, for a caller whose
                last timed pass has not run yet.

        Returns:
            The earliest of the next periodic pass (unless one is under way),
            the next fast period and the deadline, the last two only when
            timed passes run; ``math.inf`` when nothing is ahead.
        """
        candidates = []
        if not self._periodic_running:
            candidates.append(self._periodic_from + self._tick_s)
        if self._timed and timed:
            candidates.append(self._grid + self._fast_tick_s)
            if deadline is not None:
                candidates.append(deadline)
        return max(min(candidates, default=math.inf), now)

    def periodic_started(self) -> None:
        """Note that a periodic pass started; none is due again until it ends."""
        self._periodic_running = True

    def periodic_ended(self, now: float) -> None:
        """Note that the periodic pass ended at ``now``; the next is due a tick later."""
        self._periodic_running = False
        self._periodic_from = float(now)

    def timed_ran(self, now: float, *, fast: bool) -> None:
        """Note a timed pass run at ``now``; a fast one moves the grid a period on.

        A grid that would still lie a period or more behind ``now`` starts
        again from ``now``.
        """
        if not fast:
            return
        step = self._grid + self._fast_tick_s
        self._grid = step if step > now - self._fast_tick_s else float(now)


@dataclass(frozen=True)
class PassRoster:
    """What each pass of one simulator view reads, from each record's ``refresh``.

    Attributes:
        periodic: The addresses only a periodic pass publishes: those whose
            wiring refreshes ``periodic``, and the ``HEARTBEAT`` and ``UPTIME``
            server health addresses.
        fast: The addresses whose wiring refreshes ``fast``.
        event: The addresses whose wiring refreshes ``event``.
        streams: The waveforms whose behaviour states ``stream``.
        counters: The addresses whose behaviour counts one of ``streams``.
        writes: The records each setpoint's write can change, by setpoint
            address (:meth:`readback`).
    """

    periodic: frozenset[str]
    fast: frozenset[str]
    event: frozenset[str]
    streams: frozenset[str]
    counters: frozenset[str]
    writes: Mapping[str, frozenset[str]]

    @classmethod
    def of(
        cls, view: SimulatorView, texture_reach: Mapping[str, frozenset[str]] | None = None
    ) -> PassRoster:
        """The roster of ``view``.

        Args:
            view: The simulator view.
            texture_reach: What a write to each settable channel no model
                wires can change, as the composite's ``texture_reach`` names
                it; ``None`` names none.

        Returns:
            The roster.
        """
        streams, counters = _stream_addresses(view)
        return cls(
            periodic=_refreshing(view, PERIODIC)
            | {
                address
                for signals in view.server_health_by_model().values()
                for signal, address in signals.items()
                if signal in PERIODIC_SERVER_HEALTH
            },
            fast=_refreshing(view, _FAST),
            event=_refreshing(view, _EVENT),
            streams=streams,
            counters=counters,
            writes={**(texture_reach or {}), **_setting_records(view)},
        )

    @property
    def timed(self) -> frozenset[str]:
        """Every address a timed pass may publish: fast, event, streamed and counting."""
        return self.fast | self.event | self.streams | self.counters

    def readback(self, written: Iterable[str]) -> frozenset[str] | None:
        """What a write pass of ``written`` reads back: :func:`readback` over :attr:`writes`."""
        return readback(self.writes, written)


def readback(writes: Mapping[str, frozenset[str]], written: Iterable[str]) -> frozenset[str] | None:
    """What a write pass of ``written`` reads back when ``writes`` names all of it.

    Args:
        writes: The records each setpoint's write can change, by address
            (:attr:`PassRoster.writes`).
        written: The addresses the pass writes.

    Returns:
        The records of every written address, or ``None`` when the pass
        writes nothing or any address ``writes`` does not name; the pass then
        reads every address but the periodic ones.
    """
    addresses = set(written)
    if not addresses or not addresses <= writes.keys():
        return None
    return frozenset().union(*(writes[address] for address in addresses))


def _refreshing(view: SimulatorView, refresh: str) -> frozenset[str]:
    """The addresses whose wiring refreshes ``refresh``, across every model of the view."""
    return frozenset(
        address
        for binding in view.bindings(served_only=False)
        if binding.refresh == refresh
        for address in binding.addresses
    )


def _stream_addresses(view: SimulatorView) -> tuple[frozenset[str], frozenset[str]]:
    """The waveforms the view's behaviours post at a rate, and the channels that count them."""
    behaviours: Mapping[str, Mapping[str, object]] = (
        view.document(BEHAVIOURS_FILE).get("behaviours") or {}
    )
    channels = frozenset(view.channels())
    streams = frozenset(
        address
        for address, behaviour in behaviours.items()
        if behaviour.get("stream")
        and address in channels
        and view.channel(address).value_type == _WAVEFORM
    )
    counters = frozenset(
        address
        for address, behaviour in behaviours.items()
        if behaviour.get("counts") in streams and address in channels
    )
    return streams, counters


def _setting_records(view: SimulatorView) -> dict[str, frozenset[str]]:
    """The records a setting's write can change, by setting address, across every model.

    A setting reaches its own model alone. There it moves itself, the readback
    it pairs with and what the model computes from all its settings -- every
    record that pairs with no setpoint, and the model's status -- but no other
    setting or the readback paired with it. A record counts under every
    address it states, so a setpoint's entry is the same under each of them.
    """
    bindings = view.bindings(served_only=False)
    settings = [binding for binding in bindings if binding.engine_role == SETPOINT]
    names = {address: binding.addresses for binding in bindings for address in binding.addresses}
    pairs = {
        binding.address: {
            name
            for address in binding.addresses
            if (pair := view.channel(address).pair) is not None
            for name in names.get(pair, (pair,))
        }
        for binding in settings
    }
    paired = set().union(*pairs.values())
    computed: dict[str, set[str]] = {}
    for binding in bindings:
        if binding.engine_role != SETPOINT and paired.isdisjoint(binding.addresses):
            computed.setdefault(binding.model, set()).update(binding.addresses)
    for model, address in view.status_addresses().items():
        computed.setdefault(model, set()).add(address)
    records: dict[str, frozenset[str]] = {}
    for binding in settings:
        own = frozenset(
            {*binding.addresses, *computed.get(binding.model, ()), *pairs[binding.address]}
        )
        records.update(dict.fromkeys(binding.addresses, own))
    return records


def _same_value(a: object, b: object) -> bool:
    """Whether ``a`` and ``b`` would be published as the same bytes.

    The two must be of one type, so ``True`` is not ``1`` and ``1`` is not
    ``1.0``. Floats are the same when equal with the same sign bit, so ``-0.0``
    is not ``0.0``, or when both are NaN. Arrays are the same when their dtype
    and shape match and every element is, NaN included. Two arrays over the
    same memory, laid out alike, are the same without a look at an element.
    Anything else compares with ``==``.
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        same_memory = (
            a.strides == b.strides
            and a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
        )
        if a is b or same_memory:
            return True
        equal_nan = a.dtype.kind in "fc"
        return bool(np.array_equal(a, b, equal_nan=equal_nan))
    return bool(a == b)


def changed_outputs(
    out_values: Mapping[str, object],
    served: Mapping[str, object],
    written: Collection[str],
    udf_now: Collection[str],
    udf_served: Collection[str],
) -> dict[str, object]:
    """The entries of ``out_values`` a write pass publishes, in their order.

    Args:
        out_values: The pass's values by name.
        served: The value each name carried when it was last published.
        written: The names the pass's write wrote.
        udf_now: The names undefined this pass.
        udf_served: The names undefined when they were last published.

    Returns:
        Every entry whose name was written, was never published, carries a
        value not the same as its last one, or whose undefined condition
        flipped. A ``None`` value is always kept.
    """
    return {
        name: value
        for name, value in out_values.items()
        if value is None
        or name in written
        or name not in served
        or not _same_value(value, served[name])
        or (name in udf_now) != (name in udf_served)
    }


def timed_pass_names(fast: Collection[str], emitted: Collection[str]) -> frozenset[str]:
    """The names a timed pass reads: the ``fast`` names when due, and every emitted one."""
    return frozenset(fast) | frozenset(emitted)


def forced_names(
    fast: Collection[str], emitted: Collection[str], read_faulted: Collection[str]
) -> frozenset[str]:
    """The names a pass publishes even at a repeated value.

    A timed pass passes the ``fast`` names it reads; any other pass passes
    none, so it forces only what it drained as emitted.

    Args:
        fast: The ``fast`` names the pass reads, or none.
        emitted: The names the models emitted, drained by this pass.
        read_faulted: The names under a ``frozen`` or ``disconnected`` read
            fault, which are published only when they change.

    Returns:
        ``fast`` and ``emitted`` together, less ``read_faulted``.
    """
    return (frozenset(fast) | frozenset(emitted)) - frozenset(read_faulted)


def untimed_outputs(
    out_values: Mapping[str, object],
    served: Mapping[str, object],
    timed: Collection[str],
    emitted: Collection[str],
    udf_now: Collection[str],
    udf_served: Collection[str],
    written: Collection[str] | None = None,
    *,
    tick: bool = False,
) -> dict[str, object]:
    """The entries of ``out_values`` a pass that is not timed publishes, in their order.

    A timed name is published only as :func:`changed_outputs` would publish
    it, unless the pass drained it as emitted: an emitted name is always
    published, since this pass is the one that publishes its step. A write
    pass and a periodic pass narrow every name with :func:`changed_outputs`;
    any other pass (start-up, a reset) publishes every other name.

    Args:
        out_values: The pass's values by name.
        served: The value each name carried when it was last published.
        timed: The roster's timed names (:attr:`PassRoster.timed`).
        emitted: The names the models emitted, drained by this pass.
        udf_now: The names undefined this pass.
        udf_served: The names undefined when they were last published.
        written: The names a write pass wrote, or ``None`` on a pass that
            writes nothing.
        tick: Whether the pass is a periodic pass.

    Returns:
        The values to publish.
    """
    changed = changed_outputs(
        out_values,
        served,
        frozenset() if written is None else written,
        udf_now,
        udf_served,
    )
    narrowed = tick or written is not None
    return {
        name: value
        for name, value in out_values.items()
        if name in emitted or name in changed or not (narrowed or name in timed)
    }
