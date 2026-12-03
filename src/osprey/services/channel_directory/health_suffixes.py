"""The record-name suffix of each IOC health role: ``display.server_health_suffixes``.

One reading for the IOC page and the fleet, so the two never disagree about
which PV is an IOC's heartbeat. The roles a deployment lists lay over the
defaults: a deployment that changes one role restates no other, and a role
listed as ``null`` has no suffix, so no PV is looked up for it.

This module imports no connector, so the fleet's settings import it on every
connectors release; the defaults are the simulator's own signal words, which
the tests hold to the connectors' constants.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["DEFAULT_HEALTH_SUFFIXES", "HEALTH_ROLES", "HEALTH_SUFFIXES_KEY", "health_suffixes"]

#: The key under ``channel_directory.display``.
HEALTH_SUFFIXES_KEY = "server_health_suffixes"

#: Every IOC health role a suffix may be configured for.
HEALTH_ROLES = ("heartbeat", "uptime", "engineer")

#: The suffix of each role a deployment does not list. The engineer has none:
#: off a simulator the engineer is a directory property, not a PV.
DEFAULT_HEALTH_SUFFIXES: Mapping[str, str] = {"heartbeat": "HEARTBEAT", "uptime": "UPTIME"}


def health_suffixes(display: Any) -> dict[str, str]:
    """Role to suffix for the ``channel_directory.display`` block *display*.

    The defaults, overlaid by each known role the block lists: a non-empty
    string replaces the role's suffix and ``null`` removes the role. Anything
    else (a value that is not a mapping, an unknown role, an empty or
    non-string suffix) changes nothing.
    """
    suffixes = dict(DEFAULT_HEALTH_SUFFIXES)
    listed = display.get(HEALTH_SUFFIXES_KEY) if isinstance(display, Mapping) else None
    if not isinstance(listed, Mapping):
        return suffixes
    for role in HEALTH_ROLES:
        if role not in listed:
            continue
        suffix = listed[role]
        if suffix is None:
            suffixes.pop(role, None)
        elif isinstance(suffix, str) and suffix:
            suffixes[role] = suffix
    return suffixes
