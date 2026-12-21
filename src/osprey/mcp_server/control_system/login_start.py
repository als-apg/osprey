"""A login's own start and its own targets.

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

A login file may also name the targets the login may be on at all, in
``control_system.target_switch.targets``. A login with such a list is never on
a target outside it: the switch gate refuses one
(:data:`REASON_NOT_LOGIN_TARGET`), and a login whose record still sits outside
the list, because its start was refused or has not been answered yet, has no
control target at all (:func:`no_control_target`). Every path that reads or
writes a channel for the login refuses in that state, naming the start's
refusal; nothing falls back to the default target. A one-entry list that leaves
the default out is the login's start as well, so ``targets: [live]`` alone says
"this login is on the live machine or on nothing".
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from osprey.mcp_server.control_system import target_state
from osprey_connectors.control_context import SWITCH_REFUSED, ControlContext
from osprey_connectors.types import CONTROL_TARGETS, configured_targets, default_target

logger = logging.getLogger(__name__)

#: The login-file key naming the target the login's sessions start on.
START_KEY = "control_system.target_switch.start"

#: The login-file key naming the targets the login may be on at all.
TARGETS_KEY = "control_system.target_switch.targets"

_SECTION, _BLOCK, START_LEAF = START_KEY.split(".")
TARGETS_LEAF = TARGETS_KEY.rsplit(".", 1)[1]

#: The switch gate's refusal of a target outside the login's own list.
REASON_NOT_LOGIN_TARGET = "not_login_target"

#: The refusal of a channel read or write while the login has no control target.
REASON_NO_CONTROL_TARGET = "no_control_target"


def _leaf(config: Any, key: str, leaf: str) -> Any:
    """*key*'s value in a rendered config, nested or dotted; ``None`` when unstated."""
    if not isinstance(config, Mapping):
        return None
    value = config.get(key)
    section = config.get(_SECTION)
    if value is None and isinstance(section, Mapping):
        block = section.get(_BLOCK)
        value = block.get(leaf) if isinstance(block, Mapping) else None
    return value


def login_start(config: Any) -> str | None:
    """The start a rendered config names, stripped, or ``None`` when it names none.

    Read in either spelling the render can carry: nested, or the dotted key.
    The value is returned as written; whether it is a target is the caller's
    question.
    """
    value = _leaf(config, START_KEY, START_LEAF)
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def login_targets(config: Any) -> tuple[str, ...] | None:
    """The targets a rendered config lets the login be on, or ``None`` when it names none.

    ``None`` means the login has no list and may be on every target the
    deployment configures. A list is returned stripped, in its order, each
    target once. A value that is not a list of words answers an empty tuple: the
    build refuses such a value, so a render that carries one anyway permits no
    target rather than every target.
    """
    value = _leaf(config, TARGETS_KEY, TARGETS_LEAF)
    if value is None:
        return None
    if not isinstance(value, list | tuple) or not all(isinstance(item, str) for item in value):
        return ()
    return tuple(dict.fromkeys(item.strip() for item in value if item.strip()))


def login_permits(config: Any, target: str) -> bool:
    """Whether the login a rendered config belongs to may be on *target*."""
    targets = login_targets(config)
    return targets is None or target in targets


def effective_start(config: Any) -> str | None:
    """The target the login is started on: its stated start, else the one its list implies.

    A list of one target that leaves the deployment's default out names the
    start by itself. A longer list that leaves the default out needs a stated
    start; the build refuses one without, and a render that carries one anyway
    starts nowhere rather than on a guess.
    """
    start = login_start(config)
    if start is not None:
        return start
    targets = login_targets(config)
    if not targets or len(targets) != 1:
        return None
    section = config.get(_SECTION) if isinstance(config, Mapping) else None
    try:
        home = default_target(section if isinstance(section, Mapping) else {})
    except ValueError:
        return None
    return None if home in targets else targets[0]


def _words(targets: tuple[str, ...]) -> str:
    if not targets:
        return "no target"
    names = [f"`{target}`" for target in targets]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


@dataclass(frozen=True)
class NoControlTarget:
    """A login whose record sits outside the targets it may be on.

    Attributes:
        on: The target the record sits on, which the login may not use.
        targets: The targets the login may be on.
        start: The target the login is started on, or ``None`` when it has none.
        reason: The start's refusal reason, or ``None`` while it is unanswered.
        detail: The start's refusal sentence, or ``None``.
    """

    on: str
    targets: tuple[str, ...]
    start: str | None
    reason: str | None
    detail: str | None

    @property
    def sentence(self) -> str:
        """What an operator and the agent are told, in one paragraph."""
        head = f"This login has no control target: it may be on {_words(self.targets)} only"
        if self.start is None:
            middle = ", and it names no start to reach one."
        elif self.reason is None:
            middle = f", and its start on `{self.start}` has not been answered yet."
        else:
            because = f": {self.detail}" if self.detail else ""
            middle = f", and its start on `{self.start}` was refused ({self.reason}){because}"
            if not middle.endswith("."):
                middle += "."
        return (
            f"{head}{middle} Nothing falls back to another target; the start is asked "
            "again when the login next opens."
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "reason": REASON_NO_CONTROL_TARGET,
            "targets": list(self.targets),
            "start": self.start,
            "start_refused": self.reason,
            "start_detail": self.detail,
            "detail": self.sentence,
        }


def no_control_target(config: Any, record: ControlContext | None) -> NoControlTarget | None:
    """The login's no-target state, or ``None`` while it is on a target it may use.

    ``None`` too for a login with no list. A login without a readable record is
    on its default target, as every reader falls back to, so it has no control
    target when its list leaves the default out.
    """
    targets = login_targets(config)
    if targets is None:
        return None
    if record is None:
        section = config.get(_SECTION) if isinstance(config, Mapping) else None
        try:
            home: str = default_target(section if isinstance(section, Mapping) else {})
        except ValueError:
            home = ""
        return None if home in targets else _no_target(config, targets, home, None)
    if record.target in targets:
        return None
    return _no_target(config, targets, record.target, record.last_switch)


def no_control_target_at(
    config: Any, target: str, record: ControlContext | None
) -> NoControlTarget | None:
    """The no-target state for a process bound to *target*, or ``None`` when the login may use it.

    For a process that carries its target rather than reading the record for
    it (a sandbox's stamp); the record is read only for the start's answer.
    """
    targets = login_targets(config)
    if targets is None or target in targets:
        return None
    return _no_target(config, targets, target, None if record is None else record.last_switch)


def _no_target(
    config: Any, targets: tuple[str, ...], on: str, last: Mapping[str, Any] | None
) -> NoControlTarget:
    start = effective_start(config)
    reason = detail = None
    if (
        start is not None
        and isinstance(last, Mapping)
        and last.get("status") == SWITCH_REFUSED
        and last.get("target") == start
    ):
        reason = str(last.get("reason") or "") or None
        detail = str(last.get("detail") or "") or None
    return NoControlTarget(on=on, targets=targets, start=start, reason=reason, detail=detail)


def request_login_start(record: ControlContext | None, config: Any) -> str | None:
    """File the switch request for the login's start, when there is one to file.

    Filed for a record nobody has switched (generation 0) that is not already on
    the start, and for a record that sits outside the login's own targets at any
    generation, because that login has no control target until the start lands.
    Only for a start the render configures. Named for this process, as every
    request is, so it lives exactly as long as the process that opened the
    record.

    Never raises: a request that cannot be filed leaves the login where it is,
    which is where it would be without a start.

    Args:
        record: The record as this process opened it.
        config: The login's rendered config.

    Returns:
        The request id, or ``None`` when nothing was filed.
    """
    start = effective_start(config)
    if start is None or record is None or record.target == start:
        return None
    if record.generation != 0 and login_permits(config, record.target):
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
