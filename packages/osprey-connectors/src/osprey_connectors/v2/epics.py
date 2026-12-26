"""What the two EPICS protocols, Channel Access and PV Access, have in common."""

from __future__ import annotations

from typing import Annotated

from pydantic import AfterValidator, Field

from osprey_connectors.v2.record import FrozenTuple, Record

__all__ = ["EpicsNetwork", "check_name"]


def _address(text: str) -> str:
    _, colon, port = text.partition(":")
    if colon and not 0 < int(port) < 65536:
        raise ValueError(f"{port} is no port")
    return text


class EpicsNetwork(Record):
    """Where to look for channels: at these addresses and nowhere else.

    An address is a host, with ``:port`` when that is not the protocol's own. With
    ``tcp`` each is a name server, reached over TCP, which passes an SSH tunnel;
    otherwise each is sent the UDP search.
    """

    addresses: Annotated[
        FrozenTuple[
            Annotated[str, Field(pattern=r"^[^\s:]+(:[0-9]{1,5})?$"), AfterValidator(_address)]
        ],
        Field(min_length=1),
    ]
    tcp: bool = False


def check_name(channel: str) -> None:
    """Raise ``ValueError`` for what no EPICS channel can be called."""
    if not channel or "\0" in channel:
        raise ValueError(f"{channel!r} is not a channel's name")
