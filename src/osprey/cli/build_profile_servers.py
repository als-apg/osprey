"""The spellings of a tool server in a profile, and the refusals both share.

A server is declared under ``mcp_servers.<name>``, or spelled out under
``config: claude_code.servers.<name>``, where the build persists it. The parser
(:mod:`osprey.cli.build_profile_load`) judges the first, and the single parse
point (:mod:`osprey.cli.build_profile_document`) the second, on every file it
reads. The known keys and the refusals live here, so neither module imports
the other for them.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from osprey_connectors.errors import BuildProfileError

from .build_profile_archiver import _expand_dotted
from .build_profile_schema import McpServerDef

# Keys recognized inside one ``mcp_servers.<name>`` entry, derived from the
# dataclass so a new field is a known key the moment it exists. An unknown key
# is refused.
_KNOWN_MCP_SERVER_KEYS = frozenset(f.name for f in fields(McpServerDef))

#: The keys of a ``config: claude_code.servers.<name>`` entry: a server's
#: definition, the switch that turns it on or off, the framework server it is a
#: second instance of, and the address block the build persists.
_CONFIG_SERVER_KEYS = _KNOWN_MCP_SERVER_KEYS | {"enabled", "extends", "network"}


def _config_server_definitions(raw: dict[str, Any]) -> dict[str, Any]:
    """``config:``'s ``claude_code.servers`` tree, whichever spelling addressed it."""
    claude_code = _expand_dotted(raw.get("config")).get("claude_code")
    servers = claude_code.get("servers") if isinstance(claude_code, dict) else None
    return servers if isinstance(servers, dict) else {}


def _refuse_second_server_spelling(name: str, config_servers: dict[str, Any]) -> None:
    """Refuse a server defined both in ``mcp_servers`` and in ``config:``.

    ``claude_code.servers.<name>`` is where the build persists a profile
    server, so a definition key there (anything ``mcp_servers`` takes) is the
    same server spelled twice, and which one the render keeps would depend on
    write order. An ``enabled`` switch alone is not a definition.
    """
    entry = config_servers.get(name)
    if not isinstance(entry, dict):
        return
    spelled = sorted(k for k in entry if k in _KNOWN_MCP_SERVER_KEYS)
    if spelled:
        raise BuildProfileError(
            f"MCP server '{name}' is defined under both `mcp_servers.{name}` and "
            f"`config: claude_code.servers.{name}` ({', '.join(spelled)}), two "
            f"spellings of one server. Keep `mcp_servers.{name}` only."
        )


def _refuse_unknown_server_keys(
    name: str,
    sdef: dict[str, Any],
    where: str | None = None,
    known: frozenset[str] = _KNOWN_MCP_SERVER_KEYS,
) -> None:
    """Refuse a key a server entry does not define, naming the closest known one.

    Args:
        name: The server's name.
        sdef: Its entry.
        where: The entry's key path; default ``mcp_servers.<name>``.
        known: The keys the entry may spell.
    """
    where = where or f"mcp_servers.{name}"
    for key in sdef:
        if key in known:
            continue
        close = difflib.get_close_matches(str(key), sorted(known), n=1)
        hint = f" (did you mean '{close[0]}'?)" if close else ""
        raise BuildProfileError(
            f"MCP server '{name}' (`{where}`) has unknown key '{key}'{hint}. Rename or "
            f"delete it; known keys: {', '.join(sorted(known))}"
        )


def refuse_config_server_spellings(raw: Mapping[str, Any], source: str) -> None:
    """Refuse what ``mcp_servers.<name>`` refuses, spelled under ``config: claude_code.servers``.

    A server spelled there is rendered as one declared in ``mcp_servers``, so
    an unknown key — a ``write:`` for ``writes:`` gates nothing — and a retired
    hook preset are refused here too, naming the key path the profile holds.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first such spelling.
    """
    from osprey.registry.mcp import hook_preset_refusal

    if not isinstance(raw, dict):
        return
    for name, spec in _config_server_definitions(raw).items():
        if not isinstance(spec, dict):
            continue
        where = f"config.claude_code.servers.{name}"
        try:
            _refuse_unknown_server_keys(str(name), spec, where, _CONFIG_SERVER_KEYS)
        except BuildProfileError as refused:
            raise BuildProfileError(f"{source}: {refused}") from None
        hooks = spec.get("hooks")
        presets = hooks.get("pre_tool_use") if isinstance(hooks, dict) else None
        if isinstance(presets, list):
            refusal = hook_preset_refusal(str(name), presets)
            if refusal is not None:
                raise BuildProfileError(f"{source} (`{where}`): {refusal}")
