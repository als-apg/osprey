"""How a read-only service says it gave no answer."""

from __future__ import annotations

from osprey_connectors.v2.record import Record

__all__ = ["Unavailable"]


class Unavailable(Record):
    """The service gave no answer, and why, in words a reader can act on.

    It is returned in place of an answer and holds no part of one, so "nobody
    answered" cannot be read as "there is nothing".
    """

    reason: str
