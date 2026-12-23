"""The simulated servers: which server serves each channel of a simulator view.

A served physics model is one server, ``sim-<model>``; it serves the channels
the model owns, the model's status address and its server health addresses.
Every channel no served physics model owns is served by one more server,
:data:`TEXTURE_SERVER`.

The directory lists each channel under the server this rule names. A
scenario makes channels give no answer by address, with the ``unreachable``
channel fault (:mod:`~osprey_connectors.simulation.channel_faults`), never
by server.

The module imports only the standard library.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable

__all__ = ["TEXTURE_SERVER", "channel_server", "model_server", "served_servers"]

#: The prefix of every simulated server name.
_SERVER_PREFIX = "sim-"

#: The server of every channel no served physics model owns.
TEXTURE_SERVER = f"{_SERVER_PREFIX}texture"


def model_server(model: str) -> str:
    """The server of the served physics model ``model``: ``sim-<model>``."""
    return f"{_SERVER_PREFIX}{model}"


def channel_server(owner: str | None, physics: Collection[str]) -> str:
    """The server serving a channel owned by ``owner``, given the served physics models."""
    return model_server(owner) if owner is not None and owner in physics else TEXTURE_SERVER


def served_servers(physics: Iterable[str]) -> frozenset[str]:
    """Every server name a view serving the physics models ``physics`` serves."""
    return frozenset({TEXTURE_SERVER, *(model_server(name) for name in physics)})
