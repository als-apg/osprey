"""A web terminal's rendered config, in the shape a build writes it.

One terminal's render carries its own ``control_system.writes`` tier and the
roster under ``modules.web_terminals``, and no ``control_system.login_tiers``
map: only the host's shared service renders carry that map. The keys and their
nesting follow a built terminal's ``config.yml``; the names are made up.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def terminal_render(
    writes: str,
    *,
    users: tuple[str, ...] = ("alice", "bob"),
    roles: dict[str, str] | None = None,
    oidc: bool = False,
) -> dict[str, Any]:
    """A terminal render whose own tier is *writes*.

    *roles* pins a ``role:`` on the named cards; with *oidc* the deployment
    signs in through a group claim, so a card without a role has its tier
    decided at sign-in.
    """
    roles = roles or {}
    cards: list[dict[str, Any]] = []
    for index, name in enumerate(users):
        card: dict[str, Any] = {
            "name": name,
            "index": index,
            "tier": "readwrite",
            "display_name": f"Control Room ({name})",
        }
        if name in roles:
            card["role"] = roles[name]
        cards.append(card)
    auth: dict[str, Any] = {
        "method": "password",
        "session_lifetime": 43200,
        "allow_insecure_http": True,
    }
    web_terminals: dict[str, Any] = {
        "image_source": "local",
        "default_tier": "readonly",
        "auth": auth,
        "users": cards,
    }
    if oidc:
        web_terminals["auth"] = {"method": "oidc", "issuer": "https://sso.example.org"}
        web_terminals["authorization"] = {
            "roles": {"operator": {"tier": "readwrite"}},
            "claims": {"claim": "groups", "map": {"operators": "operator"}},
        }
    return {
        "project_name": "terminal-render",
        "requests": {"enabled": True},
        "control_system": {
            "type": "virtual_accelerator",
            "writes": writes,
            "limits_checking": {
                "enabled": True,
                "mode": "optional",
                "database_path": "data/channel_limits.json",
            },
            "read_inline_max_elements": 2000,
        },
        "modules": {"web_terminals": web_terminals},
    }


def write_terminal_render(directory: Path, writes: str, **options: Any) -> Path:
    """Write :func:`terminal_render` as the ``config.yml`` a terminal's processes read.

    The MCP servers inside a terminal get this file's path in ``CONFIG_FILE``
    (the build's ``.mcp.json``); the terminal server resolves the same file.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.yml"
    path.write_text(yaml.safe_dump(terminal_render(writes, **options), sort_keys=False))
    return path
