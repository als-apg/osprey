"""The build's checks of a login's start and its own targets.

A login file may name the control target its sessions start on
(``control_system.target_switch.start``) and the targets it may be on at all
(``control_system.target_switch.targets``). Both keys are a login's alone: the
deployment's own start is ``control_system.type``, so a ``profile.yml``
spelling either is refused. In a login file the start must be a control target,
the list a non-empty list of them, and each one the deployment configures. A
start must be one of the login's targets, and a list that leaves the default
target out of more than one target must name the start. Each refusal names the
file and, when the file is at hand, the line.

Whether the switch may reach the start is not judged here. It is reached by an
ordinary switch request when the login's record opens, and the switch gate
answers it at that moment (:mod:`osprey.mcp_server.control_system.login_start`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import (
    CONTROL_TARGETS,
    TARGET_LIVE,
    TARGET_STANDIN,
    TARGET_VA,
    configured_targets,
    default_target,
)

from .build_sources import config_leaves, profile_lines

#: The three words a start may be, as a refusal lists them.
_WORDS = ", ".join(f"`{target}`" for target in CONTROL_TARGETS)

#: The deployment's own start, which a login file may not set.
TYPE_KEY = "control_system.type"

#: The connector types a login file's ``control_system.type`` moves from, and
#: the start each names. A type outside this table names no single target.
TYPE_TO_START: dict[str, str] = {
    "epics": TARGET_LIVE,
    "virtual_accelerator": TARGET_VA,
    "standin": TARGET_STANDIN,
}

#: What a login file that sets the type is told to do instead.
TYPE_TO_START_HINT = (
    "To start these logins on another machine, set "
    "control_system.target_switch.start to `live`, `va` or `standin`; "
    "`osprey init --revalidate` makes that move."
)


def _start_key() -> str:
    from osprey.mcp_server.control_system.login_start import START_KEY

    return START_KEY


def _targets_key() -> str:
    from osprey.mcp_server.control_system.login_start import TARGETS_KEY

    return TARGETS_KEY


def _targets_value(leaves: dict[str, Any], key: str) -> tuple[bool, Any]:
    """Whether *key* is set in a layer's leaves, and its value.

    A list is a leaf of its own, so the key is a list only when the leaf is.
    A mapping under the key (``targets: {0: live}``) is spread into dotted
    leaves; it is gathered back as the mapping it was, which the caller
    refuses, rather than read as a list.
    """
    if key in leaves:
        return True, leaves[key]
    prefix = f"{key}."
    items = {k[len(prefix) :]: v for k, v in leaves.items() if k.startswith(prefix)}
    if not items:
        return False, None
    return True, items


def _where(rel: str, path: Path | None, dotted: str) -> str:
    """*rel*, with the line that spells *dotted* when the file can be read."""
    if path is None:
        return rel
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return rel
    return f"{rel}:{profile_lines(text).line_of(dotted)}"


def refuse_login_start_value(
    layer: dict[str, Any], layer_rel: str, layer_path: Path | None
) -> None:
    """Refuse a login file whose start is not one of the control targets, spelled exactly.

    Raises:
        BuildProfileError: Naming the file and line, the value and the three targets.
    """
    key = _start_key()
    leaves = config_leaves(layer.get("config"))
    if key in leaves:
        value = leaves[key]
        if not (isinstance(value, str) and value in CONTROL_TARGETS):
            raise BuildProfileError(
                f"{_where(layer_rel, layer_path, key)} sets {key} to {value!r}. A login "
                f"starts on a control target: {_WORDS}, spelled exactly."
            )
    targets_key = _targets_key()
    present, targets = _targets_value(leaves, targets_key)
    if not present:
        return
    if (
        isinstance(targets, list)
        and targets
        and all(isinstance(item, str) and item in CONTROL_TARGETS for item in targets)
        and len(set(targets)) == len(targets)
    ):
        return
    raise BuildProfileError(
        f"{_where(layer_rel, layer_path, targets_key)} sets {targets_key} to {targets!r}. "
        f"A login's targets are a list of control targets, each once: {_WORDS}, spelled "
        f"exactly, for example [live]."
    )


def refuse_root_login_start(resolved: dict[str, Any], profile_path: Path | str) -> None:
    """Refuse a deployment profile spelling a login's start.

    The deployment starts on its own default target, which ``control_system.type``
    sets; a start in ``profile.yml`` would reach every login through the merge.

    Raises:
        BuildProfileError: Naming the file and, where it spells the key, the line.
    """
    leaves = config_leaves(resolved.get("config"))
    path = Path(profile_path)
    key = _start_key()
    if key in leaves:
        raise BuildProfileError(
            f"{_where(str(path), path, key)} sets {key}, a login key. The deployment starts "
            f"on its default target, which `control_system.type` sets; to start one login "
            f"elsewhere, set {key} in tiers/<name>.yml."
        )
    targets_key = _targets_key()
    if _targets_value(leaves, targets_key)[0]:
        raise BuildProfileError(
            f"{_where(str(path), path, targets_key)} sets {targets_key}, a login key. The "
            f"deployment's targets are the connector blocks it configures; to keep one "
            f"login on some of them, set {targets_key} in tiers/<name>.yml."
        )


def login_start_errors(config: Any, where: str) -> list[str]:
    """Refuse a login's start that its rendered config does not configure.

    Args:
        config: The login's rendered ``config.yml``, as a mapping.
        where: The login file, with its line, for the message.

    Returns:
        One message, or an empty list for a configured start or none.
    """
    from osprey.mcp_server.control_system.login_start import (
        TARGETS_KEY,
        login_start,
        login_targets,
    )

    start = login_start(config)
    targets = login_targets(config)
    if start is None and targets is None:
        return []
    section = config.get("control_system") if isinstance(config, dict) else None
    section = section if isinstance(section, dict) else {}
    try:
        configured = configured_targets(section)
    except ValueError:
        configured = []
    have = ", ".join(f"`{target}`" for target in configured) or "none"
    for target in targets or ():
        if target not in configured:
            return [
                f"{where} lets this login be on `{target}`, which this deployment does not "
                f"configure (it configures {have}). Name only those in {TARGETS_KEY}, or "
                f"configure `{target}` in profile.yml."
            ]
    if start is not None and start not in configured:
        return [
            f"{where} starts this login on `{start}`, which this deployment does not configure "
            f"(it configures {have}). Name one of those, or configure `{start}` in profile.yml."
        ]
    if targets is None:
        return []
    own = ", ".join(f"`{target}`" for target in targets)
    if start is not None and start not in targets:
        return [
            f"{where} starts this login on `{start}`, which its own {TARGETS_KEY} ({own}) "
            f"leaves out. Start it on one of its targets."
        ]
    try:
        home = default_target(section)
    except ValueError:
        home = None
    if start is None and home not in targets and len(targets) > 1:
        return [
            f"{where} keeps this login off the default target `{home}` ({TARGETS_KEY}: "
            f"{own}) and names no start. Set {_start_key()} to the target it starts on."
        ]
    return []


def login_start_where(layer_path: Path, layer_rel: str) -> str:
    """The login file and the line spelling its targets or its start, for :func:`login_start_errors`.

    The targets line when the file sets the targets, since most refusals are
    about the list; the start's line otherwise. Which one is read from the
    file's parsed ``config:`` leaves, not from its text, so a comment or
    another key that merely contains the word does not decide it.
    """
    from .build_profile_document import _read_profile_document

    try:
        layer = _read_profile_document(Path(layer_path), layer_rel)
    except (OSError, BuildProfileError):
        layer = None
    leaves = config_leaves(layer.get("config") if isinstance(layer, dict) else None)
    key = _targets_key() if _targets_value(leaves, _targets_key())[0] else _start_key()
    return _where(layer_rel, layer_path, key)
