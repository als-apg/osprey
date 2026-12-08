"""The settings page's payloads, built from one render's facts and the registry.

Each public function turns :class:`~.render_reader.RenderFacts` and the settings
registry into the JSON-ready payload of one part of the page: the first screen
(:func:`overview`), a section's detail (:func:`channel_limits`,
:func:`permissions`, :func:`checks`, :func:`assistant`, :func:`notes`), the
paged channels the limits table does not list (:func:`not_listed`) and the
search answers (:func:`search_index`).

Invariants:

- Every word the page writes comes from the registry (section labels, key
  labels and groups, page-section copy) or from the render (names,
  descriptions, bodies, units). The payload composes no sentence of its own; a
  sentence the page joins from several registry phrases is served as its parts.
  A tool or server the registry has no words for is humanized from its own
  name, never shown as an id.
- No tool id, config key or file path is served. Fields named ``name``,
  ``description``, ``body`` and ``unit`` carry render data quoted as written.
- Every config value served passes :func:`refuse_secret` first: the value of a
  key the registry marks secret raises :class:`SecretValueRefused` instead of
  reaching a payload.
- Values are the ones the running hooks act on: the effective approval value
  follows the approval hook's own rule (``approval.enabled`` false runs every
  action without asking; otherwise the tool's policy, else the default policy,
  else ``always``; only ``skip`` runs without asking).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from osprey.interfaces.web_terminal.settings_page.render_reader import (
    SETTINGS_FILE,
    LimitEntry,
    RenderFacts,
    lookup,
)
from osprey.settings_registry import PageSection, SettingsRegistry, registry

__all__ = [
    "NOT_LISTED_PAGE",
    "SecretValueRefused",
    "assistant",
    "channel_limits",
    "checks",
    "humanize",
    "not_listed",
    "notes",
    "overview",
    "permissions",
    "refuse_secret",
    "search_index",
]

#: Channels per page of the not-listed answers, and per page of the table.
NOT_LISTED_PAGE = 25

#: The approval policy that runs an action without asking; every other policy asks.
_SKIP = "skip"

#: The approval hook's own default when ``approval.default_policy`` is unset.
_DEFAULT_POLICY = "always"

#: Approval-gated tools that are not a per-action permission: this one picks
#: which machine the write switch points at.
_NOT_A_PERMISSION = frozenset({"control_target_set"})

#: The fixed actions, keyed as the permissions copy's ``fixed`` map is, with the
#: tool each one is. They are listed under Fixed, never offered as a policy.
_FIXED_TOOLS = {
    "setup_patch": "mcp__osprey_workspace__setup_patch",
    "health_check_full": "mcp__health__health_check_full",
}

#: The limits mode a render that states none acts on: writes fail closed.
_FALLBACK_MODE = "exclusive"

#: The file the Fixed rows read for the servers the render serves; what it
#: denies they read from :data:`~.render_reader.SETTINGS_FILE`.
_MCP_FILE = ".mcp.json"

#: A render-data person-file label starts with this.
_PERSON_SOURCE = "users/"


class SecretValueRefused(Exception):
    """A payload was about to carry the value of a key the registry marks secret."""


# ── registry access ─────────────────────────────────────────────────────────


def _section(reg: SettingsRegistry, section_id: str) -> PageSection:
    for section in reg.sections:
        if section.id == section_id:
            return section
    raise KeyError(f"the registry has no page section {section_id!r}")


def refuse_secret(reg: SettingsRegistry, path: str | Sequence[str]) -> None:
    """Raise when the config value at ``path`` is one the registry marks secret.

    A secret key covers everything below it (:meth:`SettingsRegistry.is_secret`).

    Raises:
        SecretValueRefused: ``path`` is, or lies below, a secret-marked key.
    """
    if reg.is_secret(path):
        raise SecretValueRefused("the settings page never serves the value of a secret key")


def _value(facts: RenderFacts, reg: SettingsRegistry, path: Sequence[str]) -> Any:
    """The rendered config value at ``path``, refused when it is secret."""
    refuse_secret(reg, path)
    return lookup(facts.config, tuple(path))


def _label(reg: SettingsRegistry, dotted: str) -> str | None:
    row = reg.keys.get(dotted)
    return None if row is None else row.label


# ── names ───────────────────────────────────────────────────────────────────


def humanize(name: str) -> str:
    """A plain name for a tool or server the registry has no words for.

    The server prefix of a tool id is stripped, underscores and hyphens become
    spaces and the first letter is capitalized: ``mcp__magnets__ramp_supply``
    reads ``Ramp supply``.
    """
    short = name.rsplit("__", 1)[-1] if name.startswith("mcp__") else name
    words = " ".join(short.replace("_", " ").replace("-", " ").split())
    return words[:1].upper() + words[1:]


def _short(tool: str) -> str:
    return tool.rsplit("__", 1)[-1]


def _server(tool: str) -> str | None:
    """The server of an ``mcp__<server>__<tool>`` id; ``None`` for a built-in tool."""
    if not tool.startswith("mcp__"):
        return None
    parts = tool.split("__")
    return parts[1] if len(parts) >= 3 else None


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def _write_switch_phrases(reg: SettingsRegistry, tools: Iterable[str]) -> list[str]:
    """The phrases naming *tools* as actions that follow the write switch, once each."""
    phrases = _section(reg, "permissions").copy["write_switch_actions"]
    return _dedupe(phrases.get(_short(tool)) or humanize(tool) for tool in tools)


# ── permissions ─────────────────────────────────────────────────────────────


def _approval_on(facts: RenderFacts, reg: SettingsRegistry) -> bool:
    return _value(facts, reg, ("approval", "enabled")) is not False


def _policy(facts: RenderFacts, reg: SettingsRegistry, short: str) -> str:
    """The approval policy the hook applies to ``short``."""
    tools = lookup(facts.config, ("approval", "tools"))
    if isinstance(tools, Mapping) and short in tools:
        value = _value(facts, reg, ("approval", "tools", short))
    else:
        value = _value(facts, reg, ("approval", "default_policy"))
        if value is None:
            value = _DEFAULT_POLICY
    return str(value)


def _login_only(facts: RenderFacts, dotted: str) -> bool:
    if facts.sources is None:
        return False
    return any(source.startswith(_PERSON_SOURCE) for source in facts.sources.keys.get(dotted, ()))


def _fixed_served(facts: RenderFacts) -> list[str]:
    """The fixed actions the render serves and does not deny, in copy order.

    Reads the render's server list and its permission denials, uncached.
    """
    try:
        servers = json.loads((facts.render_dir / _MCP_FILE).read_text(encoding="utf-8"))
        served = set(servers.get("mcpServers") or {})
    except (OSError, ValueError, AttributeError):
        served = set()
    try:
        settings = json.loads((facts.render_dir / SETTINGS_FILE).read_text(encoding="utf-8"))
        deny = settings.get("permissions", {}).get("deny") or []
        denied = {entry for entry in deny if isinstance(entry, str)}
    except (OSError, ValueError, AttributeError):
        denied = set()
    found = []
    for key, tool in _FIXED_TOOLS.items():
        server = _server(tool)
        if server not in served:
            continue
        if denied & {tool, f"mcp__{server}", f"mcp__{server}__*"}:
            continue
        found.append(key)
    return found


def _permission_rows(facts: RenderFacts, reg: SettingsRegistry) -> list[dict[str, Any]]:
    copy = _section(reg, "permissions").copy
    governed = set(facts.governed_tools)
    approval_on = _approval_on(facts, reg)
    rows = []
    for tool in facts.approval_tools:
        short = _short(tool)
        if tool in governed or short in _NOT_A_PERMISSION or short in _FIXED_TOOLS:
            continue
        dotted = f"approval.tools.{short}"
        row = reg.keys.get(dotted)
        label = row.label if row is not None else None
        group = row.group if row is not None and label is not None else None
        asks = approval_on and _policy(facts, reg, short) != _SKIP
        scope = reg.scope_of_path(("approval", "tools", short))
        rows.append(
            {
                "label": label or humanize(tool),
                "group": group or copy["other_group"],
                "value": copy["asks"] if asks else copy["runs"],
                "asks": asks,
                "scope": None if scope is None else scope.value,
                "login_only": copy["login_only"] if _login_only(facts, dotted) else None,
            }
        )
    return rows


def permissions(facts: RenderFacts, reg: SettingsRegistry | None = None) -> dict[str, Any]:
    """The Permissions detail: the governed actions, grouped, with their values.

    Returns:
        ``label``; ``approval_off`` (the sentence when the approval check is
        off, else ``None``); ``write_switch`` (the phrases of the actions that
        follow the write switch, and the sentence end ``follows``); ``groups``
        (each ``name`` with its ``rows``: ``label``, ``value``, ``asks``,
        ``scope`` and the ``login_only`` mark or ``None``); ``fixed`` (its
        ``label`` and the sentences of the fixed actions the render serves).
    """
    reg = reg or registry()
    section = _section(reg, "permissions")
    copy = section.copy
    switch = _write_switch_phrases(reg, facts.governed_tools)
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in _permission_rows(facts, reg):
        group = row.pop("group")
        groups.setdefault(group, []).append(row)
    other = copy["other_group"]
    ordered = [name for name in groups if name != other] + ([other] if other in groups else [])
    return {
        "label": section.label,
        "approval_off": None if _approval_on(facts, reg) else copy["approval_off"],
        "write_switch": {
            "actions": switch,
            "follows": copy["follows_write_switch"] if switch else None,
        },
        "groups": [{"name": name, "rows": groups[name]} for name in ordered],
        "fixed": {
            "label": copy["fixed_group"],
            "items": [copy["fixed"][key] for key in _fixed_served(facts)],
        },
    }


# ── channel limits ──────────────────────────────────────────────────────────


def _mode(facts: RenderFacts, reg: SettingsRegistry) -> str:
    refuse_secret(reg, ("control_system", "limits_checking", "mode"))
    return facts.limits.mode if facts.limits.mode is not None else _FALLBACK_MODE


def _limits_on(facts: RenderFacts, reg: SettingsRegistry) -> bool:
    refuse_secret(reg, ("control_system", "limits_checking", "enabled"))
    return facts.limits.enabled


def _units(facts: RenderFacts) -> dict[str, Any]:
    return {channel.address: channel for channel in facts.channels.channels}


def _limit_row(
    entry: LimitEntry, known: Mapping[str, Any], copy: Mapping[str, Any]
) -> dict[str, Any]:
    channel = known.get(entry.address)
    unit = None if channel is None else channel.unit
    return {
        "name": entry.address,
        "min": entry.min_value,
        "max": entry.max_value,
        "max_step": entry.max_step,
        "writable": entry.writable,
        "refused": None if entry.writable else copy["refused"],
        "unit": unit or None,
        "unit_unknown": None if unit else copy["unit_unknown"],
        "description": None if channel is None else channel.description,
    }


def channel_limits(facts: RenderFacts, reg: SettingsRegistry | None = None) -> dict[str, Any]:
    """The Channel limits detail: every limit entry of the render, with its unit.

    Returns:
        ``label``; ``mode`` and its read-only ``mode_line``; ``on`` (whether
        limits are checked at all) and ``off`` (the sentence when they are
        not); ``empty`` (the mode's empty state when the table has no row, else
        ``None``); ``has_channel_database`` (``False`` hides the Not listed
        filter and answers); ``words`` (the filter and cell words); ``count``;
        ``page_size``; ``rows`` (``name``, ``min``, ``max``, ``max_step``,
        ``writable``, ``refused``, ``unit`` or ``unit_unknown``, ``description``).
    """
    reg = reg or registry()
    section = _section(reg, "channel-limits")
    copy = section.copy
    mode = _mode(facts, reg)
    on = _limits_on(facts, reg)
    known = _units(facts)
    rows = [_limit_row(entry, known, copy) for entry in facts.limits.entries]
    return {
        "label": section.label,
        "mode": mode,
        "mode_line": copy["unlisted"][mode],
        "on": on,
        "off": None if on else _section(reg, "checks").copy["limits_off"],
        "empty": None if rows else copy["empty"][mode],
        "has_channel_database": facts.channels.listable,
        "words": {
            "refused": copy["refused"],
            "no_max_step": copy["no_max_step"],
            "not_listed": copy["not_listed"] if facts.channels.listable else None,
            "unit_unknown": copy["unit_unknown"],
        },
        "count": len(rows),
        "page_size": NOT_LISTED_PAGE,
        "rows": rows,
    }


def not_listed(
    facts: RenderFacts,
    query: str = "",
    offset: int = 0,
    reg: SettingsRegistry | None = None,
) -> dict[str, Any]:
    """One page of the database channels the limits table does not list.

    Args:
        facts: The render read.
        query: Matched case-insensitively against any part of the name.
        offset: The first match to return.
        reg: The registry; the packaged one when ``None``.

    Returns:
        ``available`` (``False`` when the render has no channel database, and
        then nothing else is listed); ``total`` matches; ``offset``;
        ``next_offset`` or ``None``; ``rows`` (``name``, ``unit`` or
        ``unit_unknown``, ``description``), at most :data:`NOT_LISTED_PAGE`.
    """
    reg = reg or registry()
    copy = _section(reg, "channel-limits").copy
    if not facts.channels.listable:
        return {"available": False, "total": 0, "offset": 0, "next_offset": None, "rows": []}
    listed = {entry.address for entry in facts.limits.entries}
    needle = query.strip().lower()
    matches = [
        channel
        for channel in facts.channels.channels
        if channel.address not in listed and needle in channel.address.lower()
    ]
    start = max(offset, 0)
    page = matches[start : start + NOT_LISTED_PAGE]
    end = start + len(page)
    return {
        "available": True,
        "total": len(matches),
        "offset": start,
        "next_offset": end if end < len(matches) else None,
        "rows": [
            {
                "name": channel.address,
                "unit": channel.unit or None,
                "unit_unknown": None if channel.unit else copy["unit_unknown"],
                "description": channel.description,
            }
            for channel in page
        ],
    }


# ── checks ──────────────────────────────────────────────────────────────────


def _code_review(facts: RenderFacts, reg: SettingsRegistry) -> dict[str, Any]:
    from osprey.services.code_review.settings import ReviewConfigError, load_review_settings

    copy = _section(reg, "checks").copy
    for leaf in ("enabled", "level", "time_limit"):
        refuse_secret(reg, ("code_review", leaf))
    try:
        settings = load_review_settings(facts.config)
        readable = True
    except ReviewConfigError:
        settings, readable = None, False
    on = bool(readable and settings is not None and settings.enabled)
    return {
        "label": _label(reg, "code_review.enabled"),
        "on": on,
        "readable": readable,
        "value": None if on else copy["code_review_off"],
        "level": {
            "label": _label(reg, "code_review.level"),
            "value": settings.level if on and settings is not None else None,
        },
        "time_limit": {
            "label": _label(reg, "code_review.time_limit"),
            "value": settings.time_limit if on and settings is not None else None,
        },
        # The reviewer's rules live in the deployment's source tree, which the
        # page never reads; only their label is served.
        "rules": {"label": _label(reg, "code_review.prompt"), "body": None},
    }


def _watchdog_on(facts: RenderFacts, reg: SettingsRegistry) -> bool:
    watchdogs = _value(facts, reg, ("watchdogs",))
    if not isinstance(watchdogs, Mapping):
        return False
    return any(
        isinstance(entry, Mapping) and entry.get("enabled") is True for entry in watchdogs.values()
    )


def checks(facts: RenderFacts, reg: SettingsRegistry | None = None) -> dict[str, Any]:
    """The Checks detail: limits, code review and watchdog, on or off.

    Returns:
        ``label``; ``intro`` sentences; ``limits`` (``label``, ``on``,
        ``mode``, ``value``); ``code_review`` (``label``, ``on``, ``readable``,
        ``value`` when off, ``level``, ``time_limit`` and ``rules`` each with
        its ``label`` and ``value``/``body``); ``watchdog`` (``label``, ``on``,
        ``value``, ``meaning``).
    """
    reg = reg or registry()
    section = _section(reg, "checks")
    copy = section.copy
    mode = _mode(facts, reg)
    limits_on = _limits_on(facts, reg)
    watchdog_on = _watchdog_on(facts, reg)
    return {
        "label": section.label,
        "intro": list(copy["intro"]),
        "limits": {
            "label": _label(reg, "control_system.limits_checking.enabled"),
            "on": limits_on,
            "mode": mode,
            "value": copy["limits"][mode] if limits_on else copy["limits_off"],
        },
        "code_review": _code_review(facts, reg),
        "watchdog": {
            "label": _label(reg, "watchdogs"),
            "on": watchdog_on,
            "value": None if watchdog_on else copy["watchdog_off"],
            "meaning": copy["watchdog"],
        },
    }


# ── assistant ───────────────────────────────────────────────────────────────


def _helper(tools: Sequence[str], governed: set[str], reg: SettingsRegistry) -> dict[str, Any]:
    copy = _section(reg, "assistant").copy
    reaches_map = copy["reaches"]
    writes = _write_switch_phrases(reg, (tool for tool in tools if tool in governed))
    reaches = _dedupe(
        reaches_map.get(server) or humanize(server)
        for server in (_server(tool) for tool in tools)
        if server is not None
    )
    return {
        "reaches": [phrase for phrase in reaches if phrase not in writes],
        "write_switch": writes,
        "follows_write_switch": copy["follows_write_switch"] if writes else None,
        "no_machine_writes": None if writes else copy["no_machine_writes"],
    }


def assistant(facts: RenderFacts, reg: SettingsRegistry | None = None) -> dict[str, Any]:
    """The Assistant detail: instruction pieces, helpers and skills.

    Returns:
        ``label``; ``instructions`` (its ``line`` and ``items``: ``name``,
        ``description``, ``body``); ``helpers`` (``name``, ``description`` and
        the Reaches parts: ``reaches``, ``write_switch``,
        ``follows_write_switch``, ``no_machine_writes``); ``skills``
        (``name``, ``description`` and the ``login_only`` mark or ``None``).
    """
    reg = reg or registry()
    section = _section(reg, "assistant")
    copy = section.copy
    login_only = _section(reg, "permissions").copy["login_only"]
    governed = set(facts.governed_tools)
    return {
        "label": section.label,
        "instructions": {
            "line": copy["instructions"],
            "items": [
                {"name": piece.name, "description": piece.description, "body": piece.body}
                for piece in facts.instructions
            ],
        },
        "helpers": [
            {"name": helper.name, "description": helper.description}
            | _helper(helper.tools, governed, reg)
            for helper in facts.helpers
        ],
        "skills": [
            {
                "name": skill.name,
                "description": skill.description,
                "login_only": login_only if skill.person_file else None,
            }
            for skill in facts.skills
        ],
    }


# ── notes ───────────────────────────────────────────────────────────────────


def notes(notes_count: int | None, reg: SettingsRegistry | None = None) -> dict[str, Any]:
    """The Notes value: the count, and the empty-state sentence when there are none.

    Args:
        notes_count: How many notes the login has; the notes store is outside
            the render, so the caller reads it. ``None`` when unknown.
        reg: The registry; the packaged one when ``None``.

    Returns:
        ``count`` and ``value`` (the empty-state sentence at zero, else ``None``).
    """
    reg = reg or registry()
    empty = _section(reg, "notes").copy["empty"]
    return {"count": notes_count, "value": empty if notes_count == 0 else None}


# ── first screen and search ─────────────────────────────────────────────────


def overview(
    facts: RenderFacts,
    notes_count: int | None = None,
    reg: SettingsRegistry | None = None,
) -> dict[str, Any]:
    """The first screen: the five rows, each with its label and one value.

    A value is served as counts and on/off facts, plus the registry's sentence
    where the registry has one for the state (an empty table, the approval
    check off, no notes).

    Args:
        facts: The render read.
        notes_count: How many notes the login has; the notes store is outside
            the render, so the caller reads it. ``None`` when unknown.
        reg: The registry; the packaged one when ``None``.

    Returns:
        ``rows``, in page order, each with ``id`` and ``label``.
    """
    reg = reg or registry()
    limits = channel_limits(facts, reg)
    perms = permissions(facts, reg)
    checked = checks(facts, reg)
    helped = assistant(facts, reg)
    asking = sum(row["asks"] for group in perms["groups"] for row in group["rows"])
    values: dict[str, dict[str, Any]] = {
        "channel-limits": {"count": limits["count"], "value": limits["empty"]},
        "permissions": {"count": asking, "value": perms["approval_off"]},
        "checks": {
            "limits": checked["limits"]["on"],
            "code_review": checked["code_review"]["on"],
            "watchdog": checked["watchdog"]["on"],
        },
        "notes": notes(notes_count, reg),
        "assistant": {
            "instructions": len(helped["instructions"]["items"]),
            "helpers": len(helped["helpers"]),
            "skills": len(helped["skills"]),
        },
    }
    return {
        "rows": [
            {"id": section.id, "label": section.label} | values.get(section.id, {})
            for section in reg.sections
        ]
    }


def search_index(facts: RenderFacts, reg: SettingsRegistry | None = None) -> dict[str, Any]:
    """The search answers, grouped under Channels, Permissions, Helpers and Skills.

    The index carries channel names, action labels with their value words, and
    helper and skill names with their one-line descriptions; never a raw config
    value. Channels the limits table does not list are answered by
    :func:`not_listed`.

    Returns:
        ``channels`` (``name``, ``refused``), ``permissions`` (``label``,
        ``value``, ``group``), ``helpers`` and ``skills`` (``name``,
        ``description``), each entry naming the ``section`` it opens.
    """
    reg = reg or registry()
    copy = _section(reg, "channel-limits").copy
    perms = permissions(facts, reg)
    return {
        "channels": [
            {
                "name": entry.address,
                "refused": None if entry.writable else copy["refused"],
                "section": "channel-limits",
            }
            for entry in facts.limits.entries
        ],
        "permissions": [
            {
                "label": row["label"],
                "value": row["value"],
                "group": group["name"],
                "section": "permissions",
            }
            for group in perms["groups"]
            for row in group["rows"]
        ],
        "helpers": [
            {"name": helper.name, "description": helper.description, "section": "assistant"}
            for helper in facts.helpers
        ],
        "skills": [
            {"name": skill.name, "description": skill.description, "section": "assistant"}
            for skill in facts.skills
        ],
    }
