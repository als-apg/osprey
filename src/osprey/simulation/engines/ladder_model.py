"""The state ladder: a discrete device state its command channels set.

:class:`LadderModel` is a LUME model with no thread and no clock of its own.
A device's state is one rung of an ordered ladder, or none; each rung may have
a command channel and a state channel. A client's write of a non-zero value to
a rung's command is a press: under :data:`CUMULATIVE` bits it sets that rung's
state bit and every bit below and clears those above, under :data:`ONE_OF` it
sets that rung's bit alone. A rung without a state channel has no bit, so a
press of the lowest such rung clears every bit.

A press does nothing while any refusal channel reads its label. The refusal
channels are other models' or plain channels; each arrives with its label
through :meth:`LadderModel.take_inputs`, and one never delivered refuses
nothing.

A press reaches the model only through :meth:`LadderModel.client_write`;
``set`` stores a command's value and starts nothing, since restore, rollback,
journal replay and scenario writes all reach it. Nothing in the ladder happens
with time, so it has no deadline, and the same calls always yield the same
values.

Every address, rung name and label is the caller's data; this module names
none.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lume.model import LUMEModel
from lume.variables import ScalarVariable, Variable

__all__ = ["BITS", "CUMULATIVE", "ONE_OF", "LadderModel", "Rung"]

#: A press sets its rung's bit and every bit below, and clears those above.
CUMULATIVE = "cumulative"
#: A press sets its rung's bit alone.
ONE_OF = "one_of"
#: Every way the state bits follow the rung.
BITS = (CUMULATIVE, ONE_OF)

_HIGH = 1.0
_LOW = 0.0
_NO_RUNG = -1


@dataclass(frozen=True)
class Rung:
    """One rung of a ladder.

    Attributes:
        name: The rung's name, unique in its ladder.
        command: The channel whose press takes the ladder to this rung, or
            ``None`` for a rung no press reaches directly.
        state: The channel showing this rung's bit, or ``None`` for a rung
            with no bit.
    """

    name: str
    command: str | None = None
    state: str | None = None


class LadderModel(LUMEModel):
    """A ladder of discrete states driven by ``client_write``.

    Args:
        rungs: The rungs, lowest first.
        bits: One of :data:`BITS`.
        start: The rung the ladder starts on, or ``None`` to start below the
            lowest rung, with no bit set.
        held: By command, the value it reads from the start; a command absent
            here reads zero. A held value presses nothing.

    Raises:
        ValueError: No rung, a rung named twice, a rung with neither channel,
            a channel used twice, ``bits`` not one of :data:`BITS`, a
            ``start`` naming no rung, or a ``held`` channel that is no
            command.
    """

    def __init__(
        self,
        *,
        rungs: Sequence[Rung],
        bits: str,
        start: str | None = None,
        held: Mapping[str, float] | None = None,
    ) -> None:
        self._rungs = tuple(rungs)
        if not self._rungs:
            raise ValueError("a ladder with no rung has no state")
        if bits not in BITS:
            raise ValueError(f"bits must be one of {', '.join(BITS)}, not {bits!r}")
        names = [rung.name for rung in self._rungs]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"rung {name} is stated twice")
        addresses: list[str] = []
        for rung in self._rungs:
            if rung.command is None and rung.state is None:
                raise ValueError(f"rung {rung.name} has neither a command nor a state")
            addresses.extend(a for a in (rung.command, rung.state) if a is not None)
        for address in addresses:
            if addresses.count(address) > 1:
                raise ValueError(f"channel {address} is used by more than one rung or signal")
        if start is not None and start not in names:
            raise ValueError(f"start names no rung: {start}")
        self._cumulative = bits == CUMULATIVE
        self._start = names.index(start) if start is not None else _NO_RUNG
        self._commands = {r.command: i for i, r in enumerate(self._rungs) if r.command is not None}
        self._states = {r.state: i for i, r in enumerate(self._rungs) if r.state is not None}

        self._variables: dict[str, Variable] = {}
        for name in self._commands:
            self._variables[name] = ScalarVariable(name=name, read_only=False)
        for name in self._states:
            self._variables[name] = ScalarVariable(name=name, read_only=True)

        self._held = {name: float(value) for name, value in (held or {}).items()}
        stray = sorted(set(self._held) - set(self._commands))
        if stray:
            raise ValueError(f"a held value names no command: {', '.join(stray)}")
        self._written: dict[str, float] = {}
        self._level = _NO_RUNG
        self._conditions: dict[str, tuple[str | float, Any]] = {}
        self._emitted: dict[str, None] = {}
        self.reset()

    # -- the LUME model ----------------------------------------------------------

    @property
    def supported_variables(self) -> dict[str, Variable]:
        """Every command and state channel of the ladder."""
        return self._variables

    def reset(self) -> None:
        """Return to the start rung with every command at its start value.

        What the refusal channels last read is kept: they are not the
        ladder's state, and the next delivery replaces them.
        """
        self._written = {name: self._held.get(name, _LOW) for name in self._commands}
        self._level = self._start
        self._emitted = {}

    def _set(self, values: dict[str, Any]) -> None:
        for name, value in values.items():
            self._written[name] = float(value)

    def _get(self, names: list[str]) -> dict[str, Any]:
        return {
            name: self._bit(self._states[name]) if name in self._states else self._written[name]
            for name in names
        }

    # -- inputs and the time contract --------------------------------------------

    @property
    def rung(self) -> str | None:
        """The rung the ladder is on, or ``None`` below the lowest."""
        return self._rungs[self._level].name if self._level != _NO_RUNG else None

    @property
    def refused(self) -> bool:
        """Whether a press now does nothing."""
        return any(_reads(value, label) for label, value in self._conditions.values())

    def take_inputs(self, inputs: Iterable[tuple[str, str | float, Any]]) -> None:
        """Store what each delivered refusal channel reads.

        Args:
            inputs: ``(address, label, value)`` per channel: the label under
                which a press does nothing, a string compared as text and a
                number as a number, and the channel's value now.
        """
        for name, label, value in inputs:
            self._conditions[name] = (label, value)

    def advance(self, t_s: float) -> None:
        """Nothing: no state of a ladder changes with time."""

    def next_deadline(self) -> float | None:
        """``None``: a ladder has no step due."""
        return None

    def client_write(self, values: Mapping[str, Any], t_s: float) -> None:  # noqa: ARG002
        """Press each command ``values`` holds a non-zero value for, lowest rung first.

        The values are already stored by ``set``; this call only decides what
        the client's write does to the state. Nothing is pressed while the
        ladder is refused.
        """
        pressed = sorted(
            self._commands[name]
            for name, value in values.items()
            if name in self._commands and _nonzero(value)
        )
        if not pressed or self.refused:
            return
        before = {name: self._bit(index) for name, index in self._states.items()}
        self._level = pressed[-1]
        for name, index in self._states.items():
            if self._bit(index) != before[name]:
                self._emitted[name] = None

    def emitted(self) -> list[str]:
        """The state channels changed since the last call, in rung order, cleared."""
        names = [name for name in self._states if name in self._emitted]
        self._emitted = {}
        return names

    # -- internals ---------------------------------------------------------------

    def _bit(self, index: int) -> float:
        on = index <= self._level if self._cumulative else index == self._level
        return _HIGH if on else _LOW


def _nonzero(value: Any) -> bool:
    try:
        return float(value) != 0.0
    except (TypeError, ValueError):
        return False


def _reads(value: Any, label: str | float) -> bool:
    """Whether a channel's ``value`` is ``label``: numbers as numbers, else as text."""
    if isinstance(label, str):
        return str(value) == label
    try:
        return float(value) == float(label)
    except (TypeError, ValueError):
        return False
