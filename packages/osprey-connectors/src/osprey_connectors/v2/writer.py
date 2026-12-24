"""Writing to the machine: ask for an authorization, then write within it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Annotated, Self, TypeAlias

from pydantic import Field, FiniteFloat, model_validator

from osprey_connectors.v2.record import FrozenDict, FrozenTuple, Instant, Record
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.signing import PublicKey, Signed

__all__ = [
    "Allowed",
    "Authorization",
    "Call",
    "Declined",
    "Outcome",
    "Refused",
    "Request",
    "Setting",
    "Span",
    "Unconfirmed",
    "WriteMessage",
    "Writer",
    "Written",
    "beyond",
]

#: What is written to one channel. A state goes by its name or its number.
Setting: TypeAlias = int | FiniteFloat | str

_Id: TypeAlias = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class Span(Record):
    """The numbers from ``low`` to ``high``, both included."""

    low: int | FiniteFloat
    high: int | FiniteFloat

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if self.low > self.high:
            raise ValueError("low is above high")
        return self


#: What may be written to a channel: a number within a span, or one of these texts.
Allowed: TypeAlias = Span | Annotated[FrozenTuple[str], Field(min_length=1)]

_Bounds: TypeAlias = Annotated[FrozenDict[str, Allowed], Field(min_length=1)]
_Text: TypeAlias = Annotated[str, Field(min_length=1, max_length=500)]


class Request(Record):
    """What a program asks to be allowed. ``asked_by`` and ``purpose`` are its own words.

    ``writes`` is how many calls it wants, ``None`` for as many as the period holds.
    ``key`` is that of its login, and only what that key signs is written.
    """

    id: _Id
    key: PublicKey
    channels: _Bounds
    writes: Annotated[int, Field(gt=0)] | None
    period_s: Annotated[int, Field(gt=0)]
    asked_by: _Text
    purpose: _Text


class Authorization(Record):
    """What a person allowed, until when, and for whom. It ends with the broker's ``run``."""

    id: _Id
    machine: str
    run: _Id
    key: PublicKey
    channels: _Bounds
    writes: Annotated[int, Field(gt=0)] | None
    until: Instant
    asked_by: _Text
    purpose: _Text
    approved_by: _Text


class Call(Record):
    """One write: these settings, in this order. The same ``id`` is only ever written once."""

    id: _Id
    authorization: _Id
    settings: Annotated[FrozenDict[str, Setting], Field(min_length=1)]


class WriteMessage(Record):
    """A signed :class:`Call` with the signed :class:`Authorization` that allows it."""

    authorization: Signed
    call: Signed


class Declined(Record):
    """A person said no."""

    by: str


class Written(Record):
    """All of it was written. ``now`` is what each channel then said, ``None`` when not read."""

    now: FrozenDict[str, int | float | str | None]


class Refused(Record):
    """Nothing was written."""

    reason: str


class Unconfirmed(Record):
    """Something may have been written. ``written`` are the channels seen to be."""

    reason: str
    written: FrozenTuple[str]


Outcome: TypeAlias = Written | Refused | Unconfirmed


def beyond(allowed: Allowed, setting: Setting | Allowed) -> bool:
    """Whether *setting*, or something it allows, is not within *allowed*."""
    if isinstance(allowed, Span):
        if isinstance(setting, Span):
            return not (allowed.low <= setting.low and setting.high <= allowed.high)
        return isinstance(setting, str | tuple) or not allowed.low <= setting <= allowed.high
    if isinstance(setting, tuple):
        return not set(setting) <= set(allowed)
    return setting not in allowed


class Writer(ABC):
    """The one way to write to the machine."""

    @abstractmethod
    async def authorize(
        self,
        channels: Mapping[str, Allowed],
        *,
        purpose: str,
        period_s: int,
        writes: int | None = None,
        deadline: float,
    ) -> Authorization | Declined | Unavailable:
        """Ask a person, and wait for the answer. They may allow less than was asked.

        Raises:
            ValueError: The request makes no sense.
        """

    @abstractmethod
    async def write(
        self, authorization: Authorization, settings: Mapping[str, Setting], *, deadline: float
    ) -> Outcome | Unavailable:
        """Write *settings*, one after the other. :class:`Unavailable`: nothing was asked.

        It is refused whole when one setting is. It stops at the first that is not
        seen to be done.

        Raises:
            ValueError: *authorization* was not given by this writer, or a setting is none.
        """
