"""The channels of a control system: what the machine says now."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Annotated, TypeAlias

import numpy as np
from pydantic import PlainSerializer, PlainValidator
from typing_extensions import override

from osprey_connectors.v2.record import FrozenTuple, Instant, Record
from osprey_connectors.v2.service import Unavailable

if TYPE_CHECKING:
    from numpy.typing import NDArray

    Array: TypeAlias = NDArray[np.generic[object]]
else:
    Array = np.ndarray

__all__ = ["Array", "Channels", "Details", "FrozenArray", "Range", "Reading", "Update"]


def _held(array: object) -> Array:
    """A copy on ``bytes``, which numpy never makes writable again."""
    if not isinstance(array, np.ndarray):
        raise ValueError("must be a numpy array")
    return np.ndarray(array.shape, array.dtype, array.tobytes())


#: An array field of a record: a numpy array that refuses every change.
FrozenArray: TypeAlias = Annotated[
    Array,
    PlainValidator(_held),
    PlainSerializer(np.ndarray.tolist, when_used="json"),
]


class Reading(Record):
    """What a channel said.

    ``at`` is the channel's own time stamp, to the microsecond; one that never got a
    value can say 1990, where EPICS starts to count. The state of an enumeration is
    its number, which :class:`Details` names. ``severity`` is 0 no alarm, 1 minor,
    2 major, 3 invalid, and ``alarm`` the condition in the protocol's own word. What
    the server leaves out, which PV Access allows, is ``None``.
    """

    at: Instant | None
    value: bool | int | float | str | FrozenArray
    severity: int | None
    alarm: str | None

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Reading):
            return NotImplemented
        return (self.at, self.severity, self.alarm, type(self.value)) == (
            other.at,
            other.severity,
            other.alarm,
            type(other.value),
        ) and np.array_equal(self.value, other.value)


class Range(Record):
    """Two limits, as the server states them: many say 0 and 0 for one nobody set."""

    low: int | float
    high: int | float


class Details(Record):
    """What a channel is. ``None`` is for what its type does not have.

    ``states`` are the names of an enumeration, by number. ``display`` is the range to
    show it on, ``control`` the one the server keeps it in, and past ``warning`` and
    ``alarm`` it may raise a minor and a major alarm. ``writable`` is whether the
    server lets this process write to it, ``None`` where the protocol does not say;
    OSPREY's own rules are not in it.
    """

    units: str | None
    precision: int | None
    states: FrozenTuple[str] | None
    display: Range | None
    control: Range | None
    warning: Range | None
    alarm: Range | None
    writable: bool | None


class Update(Record):
    """The newest a watched channel said, or why it says nothing.

    ``skipped`` is how many readings came here after the last update and before this
    one. A server or a network in a hurry may drop more, and does not say so.
    """

    now: Reading | Unavailable
    skipped: int


class Channels(ABC):
    """Read the channels of a control system.

    Every method raises ``ValueError`` for a name no channel can have.
    """

    @abstractmethod
    async def read(self, channel: str, *, deadline: float) -> Reading | Unavailable:
        """What *channel* says now, asked of its server."""

    @abstractmethod
    async def describe(self, channel: str, *, deadline: float) -> Details | Unavailable:
        """What *channel* is, asked of its server."""

    @abstractmethod
    def watch(self, channel: str) -> AbstractAsyncContextManager[AsyncIterator[Update]]:
        """The updates of *channel*, from its present value on, inside an ``async with``.

        There is nothing until the channel first answers. A lost connection is an
        update, and so is the value when it is back. An iterator read too slowly gives
        the newest reading and how many it skipped, but never skips a lost connection.
        It ends when the server refuses to go on, and the last update says why.
        """
