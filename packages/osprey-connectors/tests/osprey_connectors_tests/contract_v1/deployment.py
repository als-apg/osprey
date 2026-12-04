"""A deployment as a user writes one, built through public calls only.

What arms a write in V1, in the order a person does it:

1. a ``config.yml`` whose ``control_system`` section carries the login's write
   tier (``writes: allowed``) and, when a test wants limits, a
   ``limits_checking`` block naming a limits database beside it;
2. that file loaded as this process's configuration
   (:func:`osprey_connectors.config.config_anchored_at`, which puts the previous
   default back on exit);
3. an agent-data root (``OSPREY_AGENT_DATA_ROOT``) and a login
   (:data:`osprey_connectors.identity.AUDIT_IDENTITY_ENV`), which name the
   control-context record whose switch decides the write;
4. the record itself (:func:`osprey_connectors.control_context.write_record`),
   with every switch off;
5. the person's gesture (:func:`osprey_connectors.control_context.set_switch`),
   naming the epoch they saw, as the chip does.

Every environment variable that could change a write verdict behind a test's
back is cleared through ``monkeypatch``, and the Channel Access variables an
EPICS ``connect()`` writes into ``os.environ`` are put back on teardown. Nothing
here imports, patches or names a private connector name.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors import control_context, posture_store, session_hold, write_authorization
from osprey_connectors.config import config_anchored_at, get_config_value
from osprey_connectors.control_context import ControlContext
from osprey_connectors.identity import AUDIT_IDENTITY_ENV, TERMINAL_USER_ENV
from osprey_connectors.posture_env import POSTURE_ENV_VAR
from osprey_connectors.posture_store import WriteVerdict, write_verdict
from osprey_connectors.workspace import reset_config_cache

#: The agent-data root a session child carries; the record lives under it.
AGENT_DATA_ROOT_ENV = "OSPREY_AGENT_DATA_ROOT"

#: The web terminal's session id, the key a session hold is read by.
SESSION_ID_ENV = "OSPREY_SESSION_ID"

#: The login every deployment here acts as. Not a plausible account name, so a
#: record that lands under the developer's own login is a pin nobody made.
LOGIN = "contract-v1-operator"

#: Variables that change a write verdict: a stamped owner, a dispatch run, a
#: bound tree or directory, a launch pin, a read-only run, a program's write
#: authorization and its ledger, a session hold.
VERDICT_ENV: tuple[str, ...] = (
    posture_store.CONTROL_OWNER_ENV_VAR,
    posture_store.DISPATCH_RUN_ENV_VAR,
    posture_store.CONTROL_CONTEXT_TREE_ENV_VAR,
    posture_store.CONTROL_CONTEXT_DIR_ENV_VAR,
    posture_store.LAUNCH_POSTURE_ENV_VAR,
    POSTURE_ENV_VAR,
    write_authorization.AUTHORIZATION_ENV_VAR,
    write_authorization.LEDGER_DIR_ENV_VAR,
    session_hold.HOLD_DIR_ENV_VAR,
    SESSION_ID_ENV,
)

#: Variables that point this process at a config file other than the one loaded here.
CONFIG_ENV: tuple[str, ...] = ("CONFIG_FILE", "OSPREY_CONFIG")

#: The client settings an EPICS ``connect()`` writes into ``os.environ``.
CHANNEL_ACCESS_ENV: tuple[str, ...] = (
    "EPICS_CA_ADDR_LIST",
    "EPICS_CA_AUTO_ADDR_LIST",
    "EPICS_CA_NAME_SERVERS",
    "EPICS_CA_SERVER_PORT",
    "EPICS_PVA_ADDR_LIST",
    "EPICS_PVA_AUTO_ADDR_LIST",
    "EPICS_PVA_NAME_SERVERS",
)

#: The limits database's file name, beside the config that names it.
LIMITS_FILE = "limits.json"


def hold_environment(monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]) -> None:
    """Put *names* back as they are now when the test ends, whoever writes them meanwhile.

    ``monkeypatch`` restores only what it changed itself; a variable the code under
    test sets (Channel Access settings written by ``connect()``) is registered here
    first, so it is removed again when it was absent and restored when it was not.
    """
    for name in names:
        present = name in os.environ
        monkeypatch.setenv(name, os.environ.get(name, ""))
        if not present:
            monkeypatch.delenv(name)


class Deployment:
    """One deployment's files and its login's switch.

    Attributes:
        root: The deployment directory; ``config.yml`` and the limits database
            live here.
        config_path: The ``config.yml`` this process loaded.
        section: The ``control_system`` section as written to the file.
    """

    def __init__(self, root: Path, config_path: Path, section: dict[str, Any]) -> None:
        self.root = root
        self.config_path = config_path
        self.section = section

    def arm(self, target: str, position: str = "allowed") -> None:
        """The person's gesture: *target*'s switch to *position*, naming the epoch they saw."""
        control_context.invalidate_cache()
        record = control_context.read_record()
        assert record is not None, "the deployment wrote no control-context record"
        control_context.set_switch([target], position, epoch=record.switch_epoch)  # type: ignore[arg-type]
        control_context.invalidate_cache()

    def disarm(self, target: str) -> None:
        """The person's stop for *target*, which is never refused."""
        control_context.set_switch([target], "off")
        control_context.invalidate_cache()

    def verdict(self, target: str) -> WriteVerdict:
        """The write verdict the reference monitor reaches for *target* right now."""
        control_context.invalidate_cache()
        return write_verdict(get_config_value("control_system", {}), target)


def write_config(
    root: Path,
    section: Mapping[str, Any],
    *,
    limits: Mapping[str, Mapping[str, Any]] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write ``config.yml`` (and the limits database, when *limits* is given) under *root*.

    The limits block is the documented one: limits checking on, ``optional`` mode
    (only the channels the database lists are held to limits), the database named
    relative to the config.

    Returns:
        The config file's path and the ``control_system`` section as written.
    """
    root.mkdir(parents=True, exist_ok=True)
    written: dict[str, Any] = json.loads(json.dumps(dict(section)))
    if limits is not None:
        (root / LIMITS_FILE).write_text(json.dumps(limits), encoding="utf-8")
        written.setdefault(
            "limits_checking",
            {"enabled": True, "mode": "optional", "database_path": LIMITS_FILE},
        )
    document: dict[str, Any] = {"system": {"timezone": "UTC"}, "control_system": written}
    document.update(extra or {})
    config_path = root / "config.yml"
    config_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return config_path, written


@contextlib.contextmanager
def deployment(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    section: Mapping[str, Any],
    *,
    record_target: str = "live",
    limits: Mapping[str, Mapping[str, Any]] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Iterator[Deployment]:
    """A deployment under *root* with every switch off; :meth:`Deployment.arm` arms one.

    Args:
        root: The deployment directory, created when missing.
        monkeypatch: The test's ``monkeypatch``; every variable set here is undone with it.
        section: The ``control_system`` section to write, ``writes`` tier included.
        record_target: The control target the record names.
        limits: A limits database to write beside the config, or ``None`` for none.
        extra: Further top-level config keys.
    """
    for name in (*VERDICT_ENV, *CONFIG_ENV):
        monkeypatch.delenv(name, raising=False)
    hold_environment(monkeypatch, CHANNEL_ACCESS_ENV)
    monkeypatch.setenv(AGENT_DATA_ROOT_ENV, str(root / "agent-data"))
    monkeypatch.delenv(TERMINAL_USER_ENV, raising=False)
    monkeypatch.setenv(AUDIT_IDENTITY_ENV, LOGIN)

    config_path, written = write_config(root, section, limits=limits, extra=extra)
    reset_config_cache()
    control_context.invalidate_cache()
    try:
        with config_anchored_at(config_path):
            control_context.write_record(ControlContext(target=record_target, generation=1))
            control_context.invalidate_cache()
            yield Deployment(root, config_path, written)
    finally:
        control_context.invalidate_cache()
        reset_config_cache()
