"""The live-switches service: an admin's own-login safety switches, kept outside every terminal.

A built-in service in its own container, the only process that mounts the
switch store read-write. The store holds one directory per admin login,
``<login>/live_switches.json`` (one record per switch) and
``<login>/history.ndjson`` (every move and every expiry). An admin's terminal
binds only its own login directory, read-only, and moves a switch by relaying
the move here; the service writes only the directory of the owner the gate
stamped on the request.

``POST /switches/{name}`` takes ``{state, reason?, hours?}``. A switch turned
off with ``hours`` comes back on by itself when they have passed: the service
rewrites the record at that moment, and again at startup for any that passed
while it was down. Every move and every expiry files one audit line under the
service's identity.

The store rules live in :mod:`osprey.interfaces.live_switches.store`, which the
terminal imports too, so it needs nothing beyond the standard library.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "CODE_REVIEW_SWITCH",
    "HISTORY_NAME",
    "RECORD_NAME",
    "SERVICE_NAME",
    "STORE_ROOT_ENV",
    "SWITCHABLE",
    "SWITCHES_ROUTE",
    "WATCHDOG_SWITCH",
]

#: The service's name, as the deployment declares its panel entry.
SERVICE_NAME: Final = "live-switches"

#: The variable naming the store: every login's directory for the service,
#: the admin's own login directory for its terminal.
STORE_ROOT_ENV: Final = "OSPREY_LIVE_SWITCHES_DIR"

#: The route prefix that moves one switch: ``POST /switches/{name}``.
SWITCHES_ROUTE: Final = "/switches"

#: The file holding one login's switch records.
RECORD_NAME: Final = "live_switches.json"

#: The file listing one login's moves and expiries, one JSON object a line.
HISTORY_NAME: Final = "history.ndjson"

#: The watchdog runner's switch: every enabled watchdog of this build at once.
WATCHDOG_SWITCH: Final = "watchdog"

#: Code review's switch: the review of the agent's Python runs and notebook cells.
CODE_REVIEW_SWITCH: Final = "code_review"

#: The switches a move may name. Nothing else is switchable, the limits never.
SWITCHABLE: Final[frozenset[str]] = frozenset({CODE_REVIEW_SWITCH, WATCHDOG_SWITCH})
