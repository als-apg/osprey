"""The gate in front of every value and every saved state: only a login on the real machine passes.

A machine state is of the real machine. The login's own record says which machine it
is on, and only a record that names ``live`` passes. Nothing stands in for a record
that is missing or cannot be read.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import HTTPException, Request

from osprey.apps.sdk import OWNER_STATE_KEY, owner_from_header, owner_target
from osprey_connectors.config import get_config_value
from osprey_connectors.control_context import RECORD_FILENAME, read_record_status
from osprey_connectors.posture_store import CONTROL_CONTEXT_TREE_ENV_VAR, CONTROL_TREE_MARKER_NAME
from osprey_connectors.types import TARGET_LIVE, TARGET_STANDIN, TARGET_VA, target_configured

_ELSEWHERE = {TARGET_STANDIN: "the stand-in", TARGET_VA: "the simulator"}


def login_on_real_machine(request: Request) -> str:
    """The login that makes *request*, which is on the real machine now.

    A route depends on this, so it has no login to act for before the gate has passed.

    Raises:
        HTTPException: 403, with one sentence that says why the request is refused.
    """
    login = owner_from_header(getattr(request.state, OWNER_STATE_KEY, None))
    if login is None:
        raise _refusal("The request names no login, so its machine cannot be established.")
    tree = (os.environ.get(CONTROL_CONTEXT_TREE_ENV_VAR) or "").strip()
    # The marker tells the deployment's records from an empty directory in their place.
    if not tree or not os.path.isfile(os.path.join(tree, CONTROL_TREE_MARKER_NAME)):
        raise _refusal(
            "The machine-state container does not hold the logins' control targets, "
            "so the machine of this login cannot be established."
        )
    section = get_config_value("control_system", {})
    if not target_configured(section, TARGET_LIVE):
        raise _refusal(
            "Machine states exist for the real machine only, and this deployment configures none."
        )
    record, read = read_record_status(path=Path(tree) / login / RECORD_FILENAME)
    if read == "missing":
        raise _refusal(
            "No control target is recorded for this login, so its machine cannot be established."
        )
    if record is not None and record.target is None:
        raise _refusal("This login has no control target, so it is on no machine.")
    # The record alone does not decide: this second read follows no link, which could
    # lead to another login's record. It alone does not either: where there is no
    # record it answers the deployment's default target.
    target = owner_target(section, login)
    if record is None or target is None or target != record.target:
        raise _refusal(
            "The control target of this login cannot be read, so its machine cannot be established."
        )
    if target != TARGET_LIVE:
        raise _refusal(
            "Machine states exist for the real machine only, and this login is on "
            f"{_ELSEWHERE.get(target, target)}: the control-target chip in the "
            "sidebar switches it to the real machine."
        )
    return login


def _refusal(sentence: str) -> HTTPException:
    return HTTPException(status_code=403, detail=sentence)
