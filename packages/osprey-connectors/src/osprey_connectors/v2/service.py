"""What every read-only service backend shares: how it is reached, and how it says it was not."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from osprey_connectors.v2.record import Record

__all__ = ["Transport", "Unavailable"]


class Unavailable(Record):
    """The service gave no answer, and why, in words a reader can act on.

    It is returned in place of an answer and holds no part of one, so "nobody
    answered" cannot be read as "there is nothing".
    """

    reason: str


class Transport(Protocol):
    """What a backend sends its requests through; it never raises for a service that is down."""

    async def request(
        self, method: str, path: str, *, json_body: Mapping[str, object], deadline: float
    ) -> object:
        """The parsed JSON of the reply, or :class:`Unavailable`, within *deadline* seconds."""
