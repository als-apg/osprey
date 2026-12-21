"""A login's own start: one ordinary switch request when its record opens.

A login file may name the control target its sessions start on, in
``control_system.target_switch.start``. The deployment's default target
(``control_system.type``) stays what it is: it is where the login's record is
created, where the login comes home to, and what health, the plan lanes and
Phoebus follow.

The start is reached the one way any target is reached: by a switch request.
Whichever process opens the login's record (the web terminal when one runs,
else a controls server) files it, once per open, when the login has never been
switched: no record yet, or one at generation 0. The record's owner answers it
through the switch gate every other surface uses, so a start can never skip a
check a switch would apply. A refused start leaves the login on the default
with the refusal in ``last_switch``; the next open asks again. A login that has
been switched keeps its record, and nothing is filed.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import UTC, datetime
from typing import Any

from osprey.mcp_server.control_system import target_state
from osprey_connectors.control_context import ControlContext
from osprey_connectors.types import CONTROL_TARGETS, configured_targets

logger = logging.getLogger(__name__)

#: The login-file key naming the target the login's sessions start on.
START_KEY = "control_system.target_switch.start"

_SECTION, _BLOCK, START_LEAF = START_KEY.split(".")


def login_start(config: Any) -> str | None:
    """The start a rendered config names, stripped, or ``None`` when it names none.

    Read in either spelling the render can carry: nested, or the dotted key.
    The value is returned as written; whether it is a target is the caller's
    question.
    """
    if not isinstance(config, dict):
        return None
    value = config.get(START_KEY)
    section = config.get(_SECTION)
    if value is None and isinstance(section, dict):
        block = section.get(_BLOCK)
        value = block.get(START_LEAF) if isinstance(block, dict) else None
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def request_login_start(record: ControlContext | None, config: Any) -> str | None:
    """File the switch request for the login's start, when there is one to file.

    Filed only for a record nobody has switched (generation 0) that is not
    already on the start, and only for a start the render configures. Named for
    this process, as every request is, so it lives exactly as long as the
    process that opened the record.

    Never raises: a request that cannot be filed leaves the login on its
    default, which is where it would be without a start.

    Args:
        record: The record as this process opened it.
        config: The login's rendered config.

    Returns:
        The request id, or ``None`` when nothing was filed.
    """
    start = login_start(config)
    if start is None or record is None or record.generation != 0 or record.target == start:
        return None
    section = config.get(_SECTION) if isinstance(config, dict) else None
    try:
        known = start in CONTROL_TARGETS and start in configured_targets(section or {})
    except ValueError:
        known = False
    if not known:
        logger.warning("%s names %r, which this render does not configure", START_KEY, start)
        return None
    request_id = uuid.uuid4().hex
    try:
        target_state.write_request(
            {
                "request_id": request_id,
                "target": start,
                "requested_at": datetime.now(UTC).isoformat(),
                "session": None,
                "requested_by_pid": os.getpid(),
            }
        )
    except (OSError, target_state.RequestSuperseded):
        logger.warning("Could not ask for this login's start %r", start, exc_info=True)
        return None
    logger.info("Asked for this login's start %r (request %s)", start, request_id)
    return request_id
