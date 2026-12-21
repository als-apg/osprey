"""The build's checks of a login's start (``control_system.target_switch.start``).

A login file may name the control target its sessions start on. The key is a
login's alone: the deployment's own start is ``control_system.type``, so a
``profile.yml`` spelling it is refused. In a login file the value must be a
control target, and one the deployment configures. Each refusal names the file
and, when the file is at hand, the line.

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
    "live_standin": TARGET_STANDIN,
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
    if key not in leaves:
        return
    value = leaves[key]
    if isinstance(value, str) and value in CONTROL_TARGETS:
        return
    raise BuildProfileError(
        f"{_where(layer_rel, layer_path, key)} sets {key} to {value!r}. A login starts on a "
        f"control target: {_WORDS}, spelled exactly."
    )


def refuse_root_login_start(resolved: dict[str, Any], profile_path: Path | str) -> None:
    """Refuse a deployment profile spelling a login's start.

    The deployment starts on its own default target, which ``control_system.type``
    sets; a start in ``profile.yml`` would reach every login through the merge.

    Raises:
        BuildProfileError: Naming the file and, where it spells the key, the line.
    """
    key = _start_key()
    if key not in config_leaves(resolved.get("config")):
        return
    path = Path(profile_path)
    raise BuildProfileError(
        f"{_where(str(path), path, key)} sets {key}, a login key. The deployment starts on "
        f"its default target, which `control_system.type` sets; to start one login "
        f"elsewhere, set {key} in tiers/<name>.yml."
    )


def login_start_errors(config: Any, where: str) -> list[str]:
    """Refuse a login's start that its rendered config does not configure.

    Args:
        config: The login's rendered ``config.yml``, as a mapping.
        where: The login file, with its line, for the message.

    Returns:
        One message, or an empty list for a configured start or none.
    """
    from osprey.mcp_server.control_system.login_start import login_start

    start = login_start(config)
    if start is None:
        return []
    section = config.get("control_system") if isinstance(config, dict) else None
    try:
        configured = configured_targets(section if isinstance(section, dict) else {})
    except ValueError:
        configured = []
    if start in configured:
        return []
    have = ", ".join(f"`{target}`" for target in configured) or "none"
    return [
        f"{where} starts this login on `{start}`, which this deployment does not configure "
        f"(it configures {have}). Name one of those, or configure `{start}` in profile.yml."
    ]


def login_start_where(layer_path: Path, layer_rel: str) -> str:
    """The login file and the line spelling its start, for :func:`login_start_errors`."""
    return _where(layer_rel, layer_path, _start_key())
