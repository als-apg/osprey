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
- A row a person may ask to change carries a ``change`` object, built for the
  viewing login. Whether the login may propose it is decided by the change
  judge's one row predicate (:func:`osprey.settings_changes.judge.row_refusal`),
  never by the payload: a row the login may propose carries ``may_propose``; one
  it may not carries ``who_can_change`` instead, and a per-login row the login
  cannot keep a person file for says so with ``person_file: false``. The
  ``change.handle`` is the row's change target; it is never displayed, and it is
  the one field besides the quoted ones that may spell a config key. A payload
  built for no login carries no ``change`` object.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from types import MappingProxyType
from typing import Any

from osprey.deployment.web_terminals.roster import CHANGE_PROPOSALS_PANEL_ID
from osprey.interfaces.web_terminal.claude_memory_service import ASSISTANT_WRITER
from osprey.interfaces.web_terminal.safety_switches import SafetySwitches
from osprey.interfaces.web_terminal.settings_page.render_reader import (
    SETTINGS_FILE,
    InstructionFact,
    LimitEntry,
    RenderFacts,
    change_facts,
    lookup,
)
from osprey.settings_changes.handles import (
    LIMITS,
    PERSON_SKILL,
    PERSON_TEXT,
    SKILLS,
    TEXT,
    WATCHDOG,
    FileKind,
    handle_of,
)
from osprey.settings_changes.judge import (
    LIMITS_MODE,
    PERSON_CHOICES,
    ChangeFacts,
    Fault,
    Refusal,
    judge_change,
    key_type,
    person_choice_render_fault,
    row_refusal,
)
from osprey.settings_changes.marks import handle_fields
from osprey.settings_changes.model import (
    ChangeModelError,
    DecisionState,
    Line,
    RequesterState,
    file_kind_of,
)
from osprey.settings_changes.store import (
    RequestStore,
    StoreError,
    StoreRefused,
    admins_from,
    store_root,
    tray_available,
)
from osprey.settings_registry import (
    AdminShows,
    ChangeFields,
    Direction,
    PageSection,
    SettingsRegistry,
    TakesEffect,
    ValueType,
    registry,
)

__all__ = [
    "NOT_LISTED_PAGE",
    "SecretValueRefused",
    "assistant",
    "change_words",
    "changes",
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

#: The page section that is the first screen itself, not a row of it.
_FIRST_SCREEN = "first-screen"

#: The copy entry holding a section's first-screen row words.
_ROW_WORDS = "first_screen"

#: The first-screen rows of the settings-changes flow: a login's own requests,
#: and the requests waiting for the admin.
_REQUESTS = "requests"
_INCOMING = "incoming"

#: The change mark of a line that loosens a setting.
_LOOSENS = "loosens"

#: Which ``who_can_change`` words a refusal of a whole row reads, by fault. A
#: fault not listed reads ``in_the_files``; a skill for every login reads
#: ``admin`` (see :func:`_who_can_change`).
_WHO_BY_FAULT = MappingProxyType(
    {
        Fault.SET_BY_ACCESS_LEVEL: "access_level",
        Fault.NO_PERSON_FILE: "access_level",
        Fault.APPROVAL_OFF: "access_level",
        Fault.FOLLOWS_WRITE_SWITCH: "access_level",
        Fault.NOT_AN_ACTION: "access_level",
    }
)

#: The value type of a switch handle's row (a skill or a watchdog, on or off).
_SWITCH_TYPE = "bool"

#: The value type of a limits entry's row.
_LIMITS_TYPE = "limits"

#: The limits entry fields a limits row's ``current`` carries.
_LIMIT_FIELDS = ("min_value", "max_value", "max_step", "writable")


class SecretValueRefused(Exception):
    """A payload was about to carry the value of a key the registry marks secret."""


# ── registry access ─────────────────────────────────────────────────────────


def _section(reg: SettingsRegistry, section_id: str) -> PageSection:
    for section in reg.sections:
        if section.id == section_id:
            return section
    raise KeyError(f"the registry has no page section {section_id!r}")


def _plain(copy: Any) -> Any:
    """Registry copy as plain JSON values: read-only maps and tuples thawed."""
    if isinstance(copy, Mapping):
        return {str(name): _plain(child) for name, child in copy.items()}
    if isinstance(copy, str):
        return copy
    return [_plain(child) for child in copy]


def change_words(reg: SettingsRegistry | None = None) -> dict[str, Any]:
    """Every word of the settings-changes flow (the registry's ``change_copy``), as JSON."""
    words: dict[str, Any] = _plain((reg or registry()).change_copy)
    return words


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


# ── change objects ──────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class _Viewer:
    """The login a payload's change objects are built for.

    Attributes:
        reg: The registry.
        login: The viewing login.
        facts: What the change judge reads of the login's render.
        tray: Whether the login has a tray to stage changes in.
        words: The settings-changes words.
        waiting: The targets with a change waiting for the login: in its
            tray, sent by it, or, for an admin, sent to it and not decided.
    """

    reg: SettingsRegistry
    login: str
    facts: ChangeFacts
    tray: bool
    words: Mapping[str, Any]
    waiting: frozenset[str] = frozenset()


def _viewer(
    facts: RenderFacts, reg: SettingsRegistry, login: str, environ: Mapping[str, str] | None
) -> _Viewer | None:
    """The viewer the change objects are built for; ``None`` when no login views.

    Without a login there is no one to propose a change, so no row carries a
    ``change`` object.
    """
    if not login:
        return None
    environ = environ if environ is not None else {}
    return _Viewer(
        reg=reg,
        login=login,
        facts=change_facts(facts, login, environ),
        tray=tray_available(environ, login),
        words=change_words(reg),
        waiting=_waiting(environ, login),
    )


def _waiting(environ: Mapping[str, str], login: str) -> frozenset[str]:
    """The targets with a change waiting for *login*; none where it has no tray.

    A store that cannot be read has nothing waiting.
    """
    if not tray_available(environ, login):
        return frozenset()
    found: set[str] = set()
    try:
        store = _store(environ, login, admin=False)
        draft = store.draft(login)
        found.update(line.handle for line in (draft.lines if draft else ()))
        filed = list(store.mine(login))
        if login in admins_from(environ):
            filed += _store(environ, login, admin=True).incoming()
        found.update(
            line.handle
            for one in filed
            for line in one.request.lines
            if one.state(line.id) is RequesterState.SENT
        )
    except (StoreError, StoreRefused, OSError):
        return frozenset()
    return frozenset(found)


def _direction(direction: Direction | None) -> dict[str, Any] | None:
    if direction is None:
        return None
    value = direction.value
    if isinstance(value, tuple | frozenset | set):
        value = list(value)
    return {"kind": direction.kind.value, "value": value}


def _takes_effect(reg: SettingsRegistry, target: str) -> str:
    """When an accepted change to ``target`` reaches the deployment.

    A config key reads its family's answer, through the map key above it when
    it has no row of its own; a handle lands in a deployment file, which every
    rebuild reads.
    """
    if handle_of(target) is None:
        segments = target.split(".")
        for depth in (len(segments), len(segments) - 1):
            try:
                return reg.family_of(".".join(segments[:depth])).takes_effect.value
            except KeyError:
                continue
    return TakesEffect.REBUILD.value


def _who_can_change(viewer: _Viewer, refusal: Refusal, target: str) -> str:
    found = handle_of(target)
    if found is not None and found[0] is SKILLS and refusal.fault_id is Fault.NOT_PROPOSABLE:
        return str(viewer.words["who_can_change"]["admin"])
    return str(viewer.words["who_can_change"][_WHO_BY_FAULT.get(refusal.fault_id, "in_the_files")])


def _change(
    viewer: _Viewer,
    target: str,
    *,
    kind: str | None,
    values: Iterable[Any],
    current: Any,
    fields: ChangeFields | None,
    refusal: Refusal | None,
    directions: Mapping[str, Direction] | None = None,
) -> dict[str, Any]:
    """One row's ``change`` object for the viewing login.

    ``refusal`` is the row's refusal for the login, ``None`` when the login may
    propose it. ``directions`` replaces ``direction`` with one per field, for
    a row whose value has several fields (a limits entry).
    """
    fields = fields or ChangeFields()
    found: dict[str, Any] = {
        "handle": target,
        "type": kind,
        "values": list(values),
        "current": current,
        "takes_effect": _takes_effect(viewer.reg, target),
        "direction": (
            {name: _direction(direction) for name, direction in directions.items()}
            if directions is not None
            else _direction(fields.direction)
        ),
        "strict": fields.strict,
        "acts_outside": fields.acts_outside,
    }
    if refusal is None:
        found["may_propose"] = True
        found["assistant_may_draft"] = viewer.tray
        return found
    found["who_can_change"] = _who_can_change(viewer, refusal, target)
    found["assistant_may_draft"] = False
    if refusal.fault_id is Fault.NO_PERSON_FILE:
        found["person_file"] = False
        found["person_file_reason"] = viewer.words["faults"][Fault.NO_PERSON_FILE.value]
    return found


def _key_change(viewer: _Viewer, dotted: str, current: Any) -> dict[str, Any]:
    """The ``change`` object of config key ``dotted``, whose value is ``current``.

    A per-login key offers only the values a person's own file may hold, and
    is judged against the login's access level as well: an approval choice is
    no choice under approval off, for an action the write switch decides, or
    for one the access level does not serve.
    """
    reg = viewer.reg
    kind, values = key_type(reg, dotted)
    refusal = row_refusal(reg, viewer.facts, viewer.login, dotted)
    try:
        per_login = file_kind_of(dotted, reg) is FileKind.PERSON
    except ChangeModelError:
        per_login = False
    if per_login:
        values = tuple(value for value in values if value in PERSON_CHOICES)
        if refusal is None and dotted.startswith("approval.tools."):
            refusal = person_choice_render_fault(
                dotted,
                governed=viewer.facts.governed_tools,
                approval_on=viewer.facts.approval_on,
                served=lambda: viewer.facts.served_tools,
            )
    return _change(
        viewer,
        dotted,
        kind=kind,
        values=values,
        current=current,
        fields=reg.change_fields(dotted),
        refusal=refusal,
    )


def _switch_change(viewer: _Viewer, target: str, current: bool) -> dict[str, Any]:
    """The ``change`` object of a skill or watchdog switch, on when ``current``."""
    found = handle_of(target)
    assert found is not None, target
    handle, name = found
    return _change(
        viewer,
        target,
        kind=_SWITCH_TYPE,
        values=(),
        current=current,
        fields=handle_fields(handle, name),
        refusal=row_refusal(viewer.reg, viewer.facts, viewer.login, target),
    )


def _limits_change(viewer: _Viewer, address: str, current: Any) -> dict[str, Any]:
    """The ``change`` object of channel ``address``'s limits entry (``None``: none yet)."""
    target = LIMITS.target(address)
    return _change(
        viewer,
        target,
        kind=_LIMITS_TYPE,
        values=(),
        current=current,
        fields=ChangeFields(proposable=True),
        refusal=row_refusal(viewer.reg, viewer.facts, viewer.login, target),
        directions=LIMITS.field_directions,
    )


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


def _permission_rows(
    facts: RenderFacts, reg: SettingsRegistry, viewer: _Viewer | None = None
) -> list[dict[str, Any]]:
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
        found = {
            "label": label or humanize(tool),
            "group": group or copy["other_group"],
            "value": copy["asks"] if asks else copy["runs"],
            "asks": asks,
            "scope": None if scope is None else scope.value,
            "login_only": copy["login_only"] if _login_only(facts, dotted) else None,
        }
        if viewer is not None:
            found["change"] = _key_change(viewer, dotted, _policy(facts, reg, short))
        rows.append(found)
    return rows


def permissions(
    facts: RenderFacts,
    reg: SettingsRegistry | None = None,
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The Permissions detail: the governed actions, grouped, with their values.

    Args:
        facts: The render read.
        reg: The registry; the packaged one when ``None``.
        login: The viewing login, whom the rows' ``change`` objects are for;
            empty, no row carries one.
        environ: The terminal's environment (the tray's store root and the
            admin list); none when ``None``.

    Returns:
        ``label``; ``approval_off`` (the sentence when the approval check is
        off, else ``None``); ``write_switch`` (the phrases of the actions that
        follow the write switch, and the sentence end ``follows``); ``groups``
        (each ``name``, its ``help`` sentence, and its ``rows``: ``label``,
        ``value``, ``asks``, ``scope``, the ``login_only`` mark or ``None``,
        and ``change``); ``fixed`` (its ``label``, ``help`` and the sentences
        of the fixed actions the render serves).
    """
    reg = reg or registry()
    return _permissions(facts, reg, _viewer(facts, reg, login, environ))


def _permissions(
    facts: RenderFacts, reg: SettingsRegistry, viewer: _Viewer | None
) -> dict[str, Any]:
    section = _section(reg, "permissions")
    copy = section.copy
    switch = _write_switch_phrases(reg, facts.governed_tools)
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in _permission_rows(facts, reg, viewer):
        group = row.pop("group")
        groups.setdefault(group, []).append(row)
    other = copy["other_group"]
    ordered = [name for name in groups if name != other] + ([other] if other in groups else [])
    helps = copy.get("group_help", {})
    return {
        "label": section.label,
        "approval_off": None if _approval_on(facts, reg) else copy["approval_off"],
        "write_switch": {
            "actions": switch,
            "follows": copy["follows_write_switch"] if switch else None,
        },
        "groups": [
            {"name": name, "help": helps.get(name), "rows": groups[name]} for name in ordered
        ],
        "fixed": {
            "label": copy["fixed_group"],
            "help": helps.get(copy["fixed_group"]),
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
    entry: LimitEntry,
    known: Mapping[str, Any],
    copy: Mapping[str, Any],
    viewer: _Viewer | None = None,
) -> dict[str, Any]:
    channel = known.get(entry.address)
    unit = None if channel is None else channel.unit
    change = (
        {}
        if viewer is None
        else {
            "change": _limits_change(
                viewer, entry.address, {name: getattr(entry, name) for name in _LIMIT_FIELDS}
            )
        }
    )
    return change | {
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


def channel_limits(
    facts: RenderFacts,
    reg: SettingsRegistry | None = None,
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The Channel limits detail: every limit entry of the render, with its unit.

    ``login`` and ``environ`` are as for :func:`permissions`; each row's
    ``change`` object is its limits entry's.

    Returns:
        ``label``; ``mode`` and its read-only ``mode_line``; ``on`` (whether
        limits are checked at all) and ``off`` (the sentence when they are
        not); ``empty`` (the mode's empty state when the table has no row, else
        ``None``); ``has_channel_database`` (``False`` hides the Not listed
        filter and answers); ``words`` (the filter and cell words); ``count``;
        ``page_size``; ``rows`` (``name``, ``min``, ``max``, ``max_step``,
        ``writable``, ``refused``, ``unit`` or ``unit_unknown``, ``description``,
        ``change``).
    """
    reg = reg or registry()
    return _channel_limits(facts, reg, _viewer(facts, reg, login, environ))


def _channel_limits(
    facts: RenderFacts, reg: SettingsRegistry, viewer: _Viewer | None
) -> dict[str, Any]:
    section = _section(reg, "channel-limits")
    copy = section.copy
    mode = _mode(facts, reg)
    on = _limits_on(facts, reg)
    known = _units(facts)
    rows = [_limit_row(entry, known, copy, viewer) for entry in facts.limits.entries]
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
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """One page of the database channels the limits table does not list.

    Args:
        facts: The render read.
        query: Matched case-insensitively against any part of the name.
        offset: The first match to return.
        reg: The registry; the packaged one when ``None``.
        login: The viewing login, as for :func:`permissions`.
        environ: The terminal's environment, as for :func:`permissions`.

    Returns:
        ``available`` (``False`` when the render has no channel database, and
        then nothing else is listed); ``total`` matches; ``offset``;
        ``next_offset`` or ``None``; ``rows`` (``name``, ``unit`` or
        ``unit_unknown``, ``description``, and ``change``: adding the
        channel's limits entry), at most :data:`NOT_LISTED_PAGE`.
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
    viewer = _viewer(facts, reg, login, environ)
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
            | ({} if viewer is None else {"change": _limits_change(viewer, channel.address, None)})
            for channel in page
        ],
    }


# ── checks ──────────────────────────────────────────────────────────────────


def _code_review(
    facts: RenderFacts, reg: SettingsRegistry, viewer: _Viewer | None = None
) -> dict[str, Any]:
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
    level = settings.level if settings is not None else None
    time_limit = settings.time_limit if settings is not None else None
    found: dict[str, Any] = {
        "label": _label(reg, "code_review.enabled"),
        "on": on,
        "readable": readable,
        "value": None if on else copy["code_review_off"],
        "level": {
            "label": _label(reg, "code_review.level"),
            "value": level if on else None,
        },
        "time_limit": {
            "label": _label(reg, "code_review.time_limit"),
            "value": time_limit if on else None,
        },
        # The reviewer's rules live in the deployment's source tree, which the
        # page never reads; only their label is served.
        "rules": {"label": _label(reg, "code_review.prompt"), "body": None},
    }
    if viewer is not None:
        found["change"] = _key_change(viewer, "code_review.enabled", on)
        found["level"]["change"] = _key_change(viewer, "code_review.level", level)
        found["time_limit"]["change"] = _key_change(viewer, "code_review.time_limit", time_limit)
    return found


def _watchdog_on(facts: RenderFacts, reg: SettingsRegistry) -> bool:
    watchdogs = _value(facts, reg, ("watchdogs",))
    if not isinstance(watchdogs, Mapping):
        return False
    return any(
        isinstance(entry, Mapping) and entry.get("enabled") is True for entry in watchdogs.values()
    )


#: The package directory holding each shipped watchdog preset's ``instructions.md``.
_WATCHDOG_PRESETS = ("osprey.profiles.presets.agent", "watchdogs")


@functools.cache
def _watchdog_label(name: str) -> str:
    """The plain name of a watchdog, never its id.

    A shipped preset reads the first ``# `` heading of its ``instructions.md``;
    any other watchdog (or a preset without a heading) is humanized from its name.
    """
    package, folder = _WATCHDOG_PRESETS
    text = ""
    if name and "/" not in name and "\\" not in name and name not in (".", ".."):
        try:
            preset = resources.files(package) / folder / name / "instructions.md"
            text = preset.read_text(encoding="utf-8")
        except (ModuleNotFoundError, OSError):
            text = ""
    for line in text.splitlines():
        if line.startswith("# ") and line[2:].strip():
            return line[2:].strip()
    return humanize(name)


def _watchdog_rows(facts: RenderFacts, reg: SettingsRegistry, viewer: _Viewer) -> list[dict]:
    """One row per watchdog: the running ones, then the ones shipped switched off.

    Each row's ``label`` is :func:`_watchdog_label`; ``name`` is the id, kept for
    the row's identity only. A running watchdog's ``change`` turns it off; a
    switched-off one's turns it on.
    """
    watchdogs = _value(facts, reg, ("watchdogs",))
    running = [
        str(name)
        for name, entry in (watchdogs.items() if isinstance(watchdogs, Mapping) else ())
        if isinstance(entry, Mapping) and entry.get("enabled") is True
    ]
    off = [name for name in facts.watchdogs_off if name not in running]
    return [
        {
            "name": name,
            "label": _watchdog_label(name),
            "on": on,
            "change": _switch_change(viewer, WATCHDOG.target(name), on),
        }
        for names, on in ((running, True), (off, False))
        for name in names
    ]


def checks(
    facts: RenderFacts,
    reg: SettingsRegistry | None = None,
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The Checks detail: limits, code review and watchdog, on or off.

    ``login`` and ``environ`` are as for :func:`permissions`.

    Returns:
        ``label``; ``intro`` sentences; ``limits`` (``label``, ``on``,
        ``mode``, ``value``, and the mode's ``change``); ``code_review``
        (``label``, ``on``, ``readable``, ``value`` when off, ``change``,
        ``level`` and ``time_limit`` each with its ``label``, ``value`` and
        ``change``, and ``rules`` with its ``label`` and ``body``);
        ``watchdog`` (``label``, ``on``, ``value``, ``meaning``, and ``rows``:
        each watchdog's ``name``, ``label``, ``on`` and ``change``, the running ones
        first, then the ones the deployment ships switched off).
    """
    reg = reg or registry()
    return _checks(facts, reg, _viewer(facts, reg, login, environ))


def _checks(facts: RenderFacts, reg: SettingsRegistry, viewer: _Viewer | None) -> dict[str, Any]:
    section = _section(reg, "checks")
    copy = section.copy
    mode = _mode(facts, reg)
    limits_on = _limits_on(facts, reg)
    watchdog_on = _watchdog_on(facts, reg)
    found: dict[str, Any] = {
        "label": section.label,
        "intro": list(copy["intro"]),
        "limits": {
            "label": _label(reg, "control_system.limits_checking.enabled"),
            "on": limits_on,
            "mode": mode,
            "value": copy["limits"][mode] if limits_on else copy["limits_off"],
        },
        "code_review": _code_review(facts, reg, viewer),
        "watchdog": {
            "label": _label(reg, "watchdogs"),
            "on": watchdog_on,
            "value": None if watchdog_on else copy["watchdog_off"],
            "meaning": copy["watchdog"],
        },
    }
    if viewer is not None:
        found["limits"]["change"] = _key_change(viewer, LIMITS_MODE, mode)
        found["watchdog"]["rows"] = _watchdog_rows(facts, reg, viewer)
    return found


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


def _skill_change(viewer: _Viewer, name: str, person_file: bool) -> dict[str, Any]:
    """Turning off a skill the render carries: the login's own, or every login's."""
    target = (PERSON_SKILL if person_file else SKILLS).target(name)
    return _switch_change(viewer, target, True)


#: The owner value of a person's own text, alone or as ``person:<login>``.
_PERSON_OWNER = "person"

#: The audiences of the instruction texts every session reads: the
#: Instructions tab's two groups.
_EVERY_SESSION = frozenset({"everyone", "main"})

#: The kinds of instruction text, by what a person sees: OSPREY's or the
#: deployment's own words, text made from settings, and text not here for the
#: viewing login.
_TEXT, _MADE, _ABSENT = "text", "settings", "absent"


def _text_target(piece: InstructionFact) -> str:
    """The change target of an authored text: a person's own file, else the piece."""
    owner, _, login = piece.owner.partition(":")
    if owner == _PERSON_OWNER:
        return PERSON_TEXT.target(login or piece.name.removeprefix(f"{_PERSON_OWNER}-"))
    return TEXT.target(piece.name)


def _text_change(viewer: _Viewer, piece: InstructionFact) -> dict[str, Any]:
    """The ``change`` object of an authored text; its value is the text, placeholders unfilled."""
    target = _text_target(piece)
    handle, name = handle_of(target) or (TEXT, piece.name)
    fields = handle_fields(handle, name)
    return _change(
        viewer,
        target,
        kind=ValueType.TEXT.value,
        values=(),
        current=piece.source,
        fields=ChangeFields(proposable=fields.proposable, strict=piece.safety),
        refusal=row_refusal(viewer.reg, viewer.facts, viewer.login, target),
    )


def _origin(piece: InstructionFact, origins: Mapping[str, str]) -> str:
    """Where a text comes from, in origin words."""
    if piece.kind == "generated":
        return origins["made"]
    owner = piece.owner.partition(":")[0]
    if owner == _PERSON_OWNER:
        return origins["person"]
    if owner == "osprey":
        return origins["changed"] if piece.changed else origins["osprey"]
    return origins["deployment"]


def _setting_words(reg: SettingsRegistry, setting: str, words: Mapping[str, str]) -> str:
    """A setting a made-from-settings text is computed from, in plain words."""
    return words.get(setting) or _label(reg, setting) or humanize(setting.rsplit(".", 1)[-1])


def _instruction(
    piece: InstructionFact, reg: SettingsRegistry, viewer: _Viewer | None
) -> dict[str, Any]:
    """One instruction text as the page shows it, for the viewing login."""
    copy = _section(reg, "assistant").copy
    # A text with several readers is shown by its first: the one it is listed under.
    first = piece.readers[0] if piece.readers else None
    audience = first.reader.partition(":")[0] if first else ""
    generated = piece.kind == "generated"
    kind = _MADE if generated else _TEXT
    only_with = absent = None
    if piece.condition is not None:
        words = copy["conditions"].get(piece.condition)
        fallback = humanize(piece.condition)
        only_with = words["only_with"] if words else fallback
        absent = words["absent"] if words else fallback
    if piece.present:
        absent = None
    else:
        kind = _ABSENT
    found: dict[str, Any] = {
        "name": piece.name,
        "description": piece.description,
        "body": piece.body,
        "kind": kind,
        "present": piece.present,
        "audience": copy["audience"].get(audience),
        "read": copy["read"].get(first.read if first else ""),
        "origin": _origin(piece, copy["origin"]),
        "drift": copy["origin"]["drift"] if piece.drifted else None,
        "safety": copy["safety"] if piece.safety else None,
        "only_with": only_with,
        "absent": absent,
        "settings": (
            [_setting_words(reg, name, copy["settings"]) for name in piece.settings]
            if generated
            else []
        ),
    }
    if viewer is not None and piece.kind == "authored":
        found["change"] = _text_change(viewer, piece)
    return found


#: A Markdown heading line: its level and its words.
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
#: A line opening or closing a fenced code block, whose lines are no headings.
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})")

#: The readers of the Instructions: every session's.
_INSTRUCTIONS = "instructions"


def _outline(body: str) -> list[dict[str, Any]]:
    """The headings of one part, each with its ``level`` from 1.

    Levels count from the part's own top heading: the part boundary wins, so a
    part's headings never nest under a heading of the part before it.
    """
    found: list[tuple[int, str]] = []
    fence: str | None = None
    for line in body.splitlines():
        opened = _FENCE.match(line)
        if opened:
            mark = opened.group(1)
            if fence is None:
                fence = mark
            elif mark[0] == fence[0] and len(mark) >= len(fence):
                fence = None
            continue
        heading = None if fence else _HEADING.match(line)
        if heading:
            found.append((len(heading.group(1)), heading.group(2).strip()))
    top = min((level for level, _ in found), default=1)
    return [{"level": level - top + 1, "heading": words} for level, words in found]


def _mark(piece: InstructionFact, copy: Mapping[str, Any], viewer: _Viewer | None):
    """A part's one mark: safety, else a change waiting, else changed here; or ``None``."""
    marks = copy["marks"]
    if piece.safety:
        kind = "safety"
    elif viewer is not None and piece.kind == "authored" and _text_target(piece) in viewer.waiting:
        kind = "waiting"
    elif piece.changed:
        kind = "changed"
    else:
        return None
    return {"kind": kind, "word": marks[kind]}


def _reader_of(reader: Any, copy: Mapping[str, Any]) -> dict[str, Any]:
    """One other reader of a part: a helper or skill by its name, else its audience words."""
    home_kind, _, home_name = reader.home.partition(":")
    named = home_kind in {"helper", "skill"} and home_name
    return {
        "name": home_name if named else None,
        "audience": None if named else copy["audience"].get(reader.reader.partition(":")[0]),
        "read": copy["read"].get(reader.read),
    }


def _part(
    piece: InstructionFact,
    homes: Callable[[Any], bool],
    copy: Mapping[str, Any],
    viewer: _Viewer | None,
) -> dict[str, Any]:
    """One part of a text as its outline shows it; *homes* says which readers are this text."""
    others = [_reader_of(r, copy) for r in piece.readers if not homes(r)]
    return {
        "name": piece.name,
        "title": piece.title,
        "shown": piece.shown,
        "caption": {
            "origin": None if piece.shown == _MADE else _origin(piece, copy["origin"]),
            "only_with": piece.only_with,
            "absent": piece.absent if piece.shown == _ABSENT else None,
            "settings": list(piece.settings_words) if piece.shown == _MADE else [],
            "also_read_by": others,
        },
        "mark": _mark(piece, copy, viewer),
        "outline": _outline(piece.body),
    }


def _texts(
    facts: RenderFacts, reg: SettingsRegistry, viewer: _Viewer | None
) -> list[dict[str, Any]]:
    """Every whole text the assistant and its helpers read, each as its ordered parts.

    The Instructions come first, then each helper, then each skill. A text's
    ``words`` counts the words its readers are given; parts and headings carry
    no count.
    """
    copy = _section(reg, "assistant").copy
    by_name = {piece.name: piece for piece in facts.instructions}

    def whole(kind: str, name: str, pieces: Iterable[InstructionFact], homes) -> dict[str, Any]:
        parts = list(pieces)
        return {
            "kind": kind,
            "name": name,
            "words": sum(len(piece.body.split()) for piece in parts),
            "parts": [_part(piece, homes, copy, viewer) for piece in parts],
        }

    def every_session(reader) -> bool:
        return reader.reader in _EVERY_SESSION

    found = [
        whole(
            _INSTRUCTIONS,
            copy["tabs"]["instructions"]["label"],
            (p for p in facts.instructions if any(every_session(r) for r in p.readers)),
            every_session,
        )
    ]
    for kind, items in (("helper", facts.helpers), ("skill", facts.skills)):
        for item in items:
            home = f"{kind}:{item.name}"
            found.append(
                whole(
                    kind,
                    item.name,
                    (by_name[name] for name in item.pieces if name in by_name),
                    lambda reader, home=home: reader.home == home,
                )
            )
    return found


def _library_skills() -> list[str]:
    from osprey.cli.templates.artifact_library import list_artifacts

    return list_artifacts("skills")


def _skill_candidates(facts: RenderFacts, viewer: _Viewer) -> list[dict[str, Any]]:
    """The installed library skills the render does not carry, each as a person skill.

    A candidate is judged as the line turning it on for the login would be;
    one the judge refuses for what the skill is (not shipped, editing settings
    without the setup door, bringing actions) is no candidate. One refused only
    because the login cannot keep a person file is listed, saying so.
    """
    carried = {skill.name for skill in facts.skills}
    found = []
    for name in _library_skills():
        if name in carried:
            continue
        target = PERSON_SKILL.target(name)
        line = Line.draft(target, False, True, reg=viewer.reg)
        refusal = judge_change(viewer.reg, viewer.facts, viewer.login, line)
        if refusal is not None and refusal.fault_id is not Fault.NO_PERSON_FILE:
            continue
        found.append(
            {
                "name": name,
                "change": _change(
                    viewer,
                    target,
                    kind=_SWITCH_TYPE,
                    values=(),
                    current=False,
                    fields=handle_fields(PERSON_SKILL, name),
                    refusal=refusal,
                ),
            }
        )
    return found


def assistant(
    facts: RenderFacts,
    reg: SettingsRegistry | None = None,
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The Assistant detail: instruction pieces, helpers and skills.

    ``login`` and ``environ`` are as for :func:`permissions`.

    Returns:
        ``label``; ``tabs`` (``instructions``, ``helpers`` and ``skills``, each
        with its ``label`` and ``help`` sentence, and the ``help`` of the
        ``library`` group); ``instructions`` (its ``line``; ``groups``, the
        Instructions tab's two groups by audience, each with its ``label`` and
        ``help``; ``not_here``, said before a missing text's reason; and
        ``items``, every instruction text of the render in order, each with:
        ``name``, ``description`` (its help sentence) and ``body`` (the text
        the login's assistant is given, ``""`` when not here), quoted as
        written; ``kind``: ``text`` (OSPREY's or the deployment's own words),
        ``settings`` (made from settings) or ``absent`` (not here for this
        login); ``present``; who reads it (``audience``) and when (``read``);
        ``origin``, where it comes from; the ``drift`` and ``safety`` marks or
        ``None``; ``only_with``, the plain line of its condition, or ``None``;
        ``absent``, the reason it is not here, or ``None``; ``settings``, the
        settings a made-from-settings text is computed from, in plain words;
        and for an authored text the ``change`` of type ``text``, whose
        ``current`` is the text with placeholders unfilled); ``helpers``
        (``name``, ``description``, ``instructions``, the texts placed in it
        in reading order, each as its ``name``, and the Reaches parts: ``reaches``,
        ``write_switch``, ``follows_write_switch``, ``no_machine_writes``);
        ``skills`` (``name``, ``description``, the ``login_only`` mark or
        ``None``, ``instructions`` as for a helper, and the ``change`` turning
        it off); ``skill_candidates`` (the installed library skills the render
        does not carry: ``name`` and the ``change`` turning it on for this
        login); and ``texts``, every whole text in order (the Instructions,
        each helper, each skill), each with its ``kind``, ``name``, ``words``
        (its word count) and ``parts`` in reading order, each part with its
        ``name``, ``title`` and ``shown`` kind from the pieces record, its
        ``caption`` (``origin``, ``only_with``, ``absent``, ``settings`` and
        ``also_read_by``, the part's other readers with when they read it),
        its one ``mark`` (``kind`` and ``word``) or ``None``, and its heading
        ``outline`` (``level`` from 1 within the part, ``heading``).
    """
    reg = reg or registry()
    return _assistant(facts, reg, _viewer(facts, reg, login, environ))


def _assistant(facts: RenderFacts, reg: SettingsRegistry, viewer: _Viewer | None) -> dict[str, Any]:
    section = _section(reg, "assistant")
    copy = section.copy
    login_only = _section(reg, "permissions").copy["login_only"]
    governed = set(facts.governed_tools)
    found = {
        "label": section.label,
        "tabs": _plain(copy["tabs"]),
        "instructions": {
            "line": copy["instructions"],
            "groups": _plain(copy["groups"]),
            "not_here": copy["not_here"],
            "items": [_instruction(piece, reg, viewer) for piece in facts.instructions],
        },
        "helpers": [
            {
                "name": helper.name,
                "description": helper.description,
                "instructions": [{"name": name} for name in helper.pieces],
            }
            | _helper(helper.tools, governed, reg)
            for helper in facts.helpers
        ],
        "skills": [
            {
                "name": skill.name,
                "description": skill.description,
                "login_only": login_only if skill.person_file else None,
                "instructions": [{"name": name} for name in skill.pieces],
            }
            | (
                {}
                if viewer is None
                else {"change": _skill_change(viewer, skill.name, skill.person_file)}
            )
            for skill in facts.skills
        ],
    }
    found["texts"] = _texts(facts, reg, viewer)
    if viewer is not None:
        found["skill_candidates"] = _skill_candidates(facts, viewer)
    return found


# ── notes ───────────────────────────────────────────────────────────────────


#: The fields of a served note: its handle, what it says, when and by whom it
#: was written, and how the assistant reads it. Never a file name or a path.
_NOTE_FIELDS = (
    "handle",
    "kind",
    "title",
    "summary",
    "text",
    "at",
    "writer",
    "approved_by",
    "read_when_relevant",
    "past_load_limit",
)


def _note(item: Mapping[str, Any], assistant_word: str) -> dict[str, Any]:
    """One served note; the assistant's writer word becomes the registry's word for it."""
    note = {field: item.get(field) for field in _NOTE_FIELDS}
    if note["writer"] == ASSISTANT_WRITER:
        note["writer"] = assistant_word
    return note


def _notes_value(count: int | None, reg: SettingsRegistry) -> dict[str, Any]:
    """The Notes row's value: the count, and the empty-state sentence at zero."""
    empty = _section(reg, "notes").copy["empty"]
    return {"count": count, "value": empty if count == 0 else None}


def notes(listing: Mapping[str, Any] | None, reg: SettingsRegistry | None = None) -> dict[str, Any]:
    """The Notes detail: every note, the load-limit warning, and the section's words.

    Each note is served as its text, its date, its writer word and its flags;
    the page joins them with the section's words ("written by", "approved by",
    "read when relevant", "not read at session start"). A note the assistant
    saved carries the registry's word for the assistant as its writer; a note
    nobody recorded carries no writer.

    Args:
        listing: The notes store's listing (``list_notes()``): ``items`` and
            ``past_load_limit``. The notes store is outside the render, so the
            caller reads it. ``None`` when unknown.
        reg: The registry; the packaged one when ``None``.

    Returns:
        ``count`` and ``value`` (the empty-state sentence at zero, else
        ``None``), ``items`` (each with ``handle``, ``kind``, ``title``,
        ``summary``, ``text``, ``at``, ``writer``, ``approved_by``,
        ``read_when_relevant`` and ``past_load_limit``), ``warning`` (the
        load-limit sentence when the notebook reaches past the point the
        assistant reads at session start, else ``None``) and ``copy`` (the
        section's words).
    """
    reg = reg or registry()
    words = _section(reg, "notes").copy
    items = list((listing or {}).get("items") or [])
    count = None if listing is None else len(items)
    past = bool(listing and listing.get("past_load_limit"))
    return _notes_value(count, reg) | {
        "items": [_note(item, words["assistant"]) for item in items],
        "warning": words["load_limit"] if past else None,
        "copy": _plain(words),
    }


# ── first screen and search ─────────────────────────────────────────────────


#: The request states a login's requests row counts, and the state each line
#: state is counted under: a line being prepared is an accepted one.
_REQUEST_COUNTS = MappingProxyType(
    {
        RequesterState.SENT: "sent",
        DecisionState.ACCEPTED: "accepted",
        DecisionState.PREPARING: "accepted",
        DecisionState.DECLINED: "declined",
        DecisionState.IN_PULL_REQUEST: "in_pull_request",
    }
)


def _store(environ: Mapping[str, str], login: str, *, admin: bool) -> RequestStore:
    return RequestStore(store_root(environ), login, admin=admin)


def _requests_row(reg: SettingsRegistry, environ: Mapping[str, str], login: str) -> dict[str, Any]:
    """The login's own requests row: a line count per request state.

    A store that cannot be read counts nothing: ``count`` is ``None``. The row
    carries no empty sentence: a login with no requests has no row (see
    :func:`_request_rows`), and the detail's own empty sentence is the changes
    copy's ``requests_empty``.
    """
    words = _section(reg, _REQUESTS).copy
    counts = dict.fromkeys(words[_ROW_WORDS], 0)
    try:
        for filed in _store(environ, login, admin=False).mine(login):
            for line in filed.request.lines:
                state = _REQUEST_COUNTS.get(filed.state(line.id))
                if state in counts:
                    counts[state] += 1
    except (StoreError, StoreRefused, OSError):
        return {"count": None, "counts": None, "value": None}
    total = sum(counts.values())
    return {"count": total, "counts": counts, "value": None}


def _incoming_row(reg: SettingsRegistry, environ: Mapping[str, str], login: str) -> dict[str, Any]:
    """The admin's incoming row: the lines waiting for a decision, how many loosen,
    and the accepted lines not yet in a pull request.

    The row reads empty only when nothing waits and nothing accepted waits to
    be prepared, so "Prepare pull request" stays reachable. A store that cannot
    be read counts nothing: ``count`` is ``None``.
    """
    words = _section(reg, _INCOMING).copy
    try:
        states = [
            (line, filed.state(line.id))
            for filed in _store(environ, login, admin=True).incoming()
            for line in filed.request.lines
        ]
    except (StoreError, StoreRefused, OSError):
        return {"count": None, "loosens": None, "accepted": None, "value": None}
    waiting = [line for line, state in states if state is RequesterState.SENT]
    accepted = sum(state is DecisionState.ACCEPTED for _, state in states)
    loosens = sum(_LOOSENS in line.marks for line in waiting)
    return {
        "count": len(waiting),
        "loosens": loosens,
        "accepted": accepted,
        "value": None if waiting or accepted else words["empty"],
    }


def _request_rows(
    reg: SettingsRegistry, environ: Mapping[str, str] | None, login: str, admin: bool
) -> dict[str, dict[str, Any]]:
    """The first screen's request rows for ``login``; none where it has no tray.

    Every login but the admin shows its own requests; the admin shows the
    requests waiting for it, and its own as well when ``admin_shows`` is
    ``both``. A login's own row is left out when it has no requests (``count``
    0); a store that cannot be read keeps it, with ``count`` ``None``.
    """
    environ = environ if environ is not None else {}
    if not tray_available(environ, login):
        return {}
    rows = {}
    if not admin or reg.admin_shows is AdminShows.BOTH:
        mine = _requests_row(reg, environ, login)
        if mine["count"] != 0:
            rows[_REQUESTS] = mine
    if admin:
        rows[_INCOMING] = _incoming_row(reg, environ, login)
    return rows


# ── live switches ───────────────────────────────────────────────────────────

#: The first-screen row of the admin's own live switches; not a page section.
_LIVE_SWITCHES = "live-switches"


def live_switch_words(reg: SettingsRegistry | None = None) -> Mapping[str, Any]:
    """The manifest's live-switch words (the ``checks`` section's ``live_switches``)."""
    words: Mapping[str, Any] = _section(reg or registry(), "checks").copy["live_switches"]
    return words


def _live_rows(switches: SafetySwitches, words: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per registered switch, in registration order, marked live.

    State comes from the registry's rows, so an end time that has passed and an
    unreadable store already read on with no ``off_*``, ``reason`` or ``until``.
    A live row never carries a ``change``: a switch acts at once and is never a
    proposed change.
    """
    return [
        {
            "name": row["name"],
            "label": words["switches"].get(row["name"]) or humanize(row["name"]),
            "meanwhile": words["meanwhile"].get(row["name"]),
            "live": words["live"],
            "takes_effect": TakesEffect.LIVE.value,
            "on": row["on"],
            "off_by": row["off_by"],
            "off_at": row["off_at"],
            "reason": row["reason"],
            "until": row["until"],
            "unreadable": row["unreadable"],
        }
        for row in switches.snapshot()
    ]


def _banner(
    switches: SafetySwitches, rows: Sequence[Mapping[str, Any]], words: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The admin's own banner, served as parts; ``None`` with nothing to say.

    One ``off`` entry per switch held off: its ``label``, the ``off`` phrase,
    ``set_by`` with ``by`` and ``at`` (an epoch), ``until_word`` with ``until``
    only when the switch-off has an end time, and ``reason`` only when one was
    given. ``unreadable`` is the could-not-be-read sentence when the store
    could not be read (then nothing is off); ``bare_launch`` is the sentence
    that a switch-off ends at restart, when the switches live in this process.
    """
    banner = words["banner"]
    entries = []
    for row in rows:
        if row["on"]:
            continue
        entry: dict[str, Any] = {
            "label": row["label"],
            "off": banner["off"],
            "set_by": banner["set_by"],
            "by": row["off_by"],
            "at": row["off_at"],
        }
        if row["until"] is not None:
            entry |= {"until_word": banner["until"], "until": row["until"]}
        reason = row["reason"]
        if isinstance(reason, str) and reason.strip():
            entry["reason"] = reason.strip()
        entries.append(entry)
    unreadable = switches.unreadable
    if not entries and not unreadable:
        return None
    return {
        "off": entries,
        "unreadable": banner["unreadable"] if unreadable else None,
        "bare_launch": banner["bare_launch"] if entries and switches.in_memory else None,
    }


def _live_switches(
    switches: SafetySwitches, reg: SettingsRegistry
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The Live switches row and the banner, for the admin's own process."""
    words = live_switch_words(reg)
    rows = _live_rows(switches, words)
    row = {
        "id": _LIVE_SWITCHES,
        "label": words["label"],
        "takes_effect": TakesEffect.LIVE.value,
        "switches": rows,
        "copy": _plain(words),
        "help": words["help"],
    }
    return row, _banner(switches, rows, words)


def overview(
    facts: RenderFacts,
    notes_count: int | None = None,
    reg: SettingsRegistry | None = None,
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
    admin: bool = False,
    switches: SafetySwitches | None = None,
) -> dict[str, Any]:
    """The first screen: its rows, each with its label, one value and its words.

    A value is served as counts and on/off facts, plus the registry's sentence
    where the registry has one for the state (an empty table, the approval
    check off, no notes). ``copy`` holds the section's first-screen words, the
    phrases the page joins with the counts and facts into the row's value. A
    section the first screen has no value for is not one of its rows.

    Where the login has a tray, the requests rows join: every login but the
    admin has ``requests`` (``count`` of its lines and ``counts`` per state)
    while it has any,
    the admin has ``incoming`` (``count`` of the lines waiting, how many
    ``loosens`` and how many are ``accepted`` but not yet in a pull request)
    in its place, or beside it when the manifest's
    ``admin_shows`` is ``both``.

    Args:
        facts: The render read.
        notes_count: How many notes the login has; the notes store is outside
            the render, so the caller reads it. ``None`` when unknown.
        reg: The registry; the packaged one when ``None``.
        login: The viewing login.
        environ: The terminal's environment (the tray's store root); none
            when ``None``.
        admin: Whether the viewing login is the admin.
        switches: This terminal process's live switches. The admin's own
            process passes them; they are read only when ``admin`` is true.

    Returns:
        ``rows``, in page order, each with ``id``, ``label``, ``copy`` and
        ``help`` (the one sentence the detail's "?" shows). For the admin
        with live switches registered, a ``live-switches`` row follows
        ``checks`` (its ``switches`` each with ``name``, ``label``,
        ``meanwhile``, ``live``, ``takes_effect`` ``live``, ``on``, ``off_by``,
        ``off_at``, ``reason``, ``until`` and ``unreadable``; never a
        ``change``), and ``banner`` holds the own-login banner's parts, or
        ``None`` when nothing is off and the store was read. History is not
        served here; ``GET /api/live-switches/history`` serves it.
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
        "notes": _notes_value(notes_count, reg),
        "assistant": {
            "instructions": sum(
                1
                for piece in facts.instructions
                if piece.present
                and any(r.read == "always" and r.reader in _EVERY_SESSION for r in piece.readers)
            ),
            "helpers": len(helped["helpers"]),
            "skills": len(helped["skills"]),
        },
    }
    values |= _request_rows(reg, environ, login, admin)
    rows = [
        {"id": section.id, "label": section.label}
        | values[section.id]
        | {"copy": _plain(section.copy.get(_ROW_WORDS, {})), "help": section.copy.get("help")}
        for section in reg.sections
        if section.id in values
    ]
    found: dict[str, Any] = {"rows": rows}
    if admin and switches is not None and switches.snapshot():
        live_row, found["banner"] = _live_switches(switches, reg)
        after = next(i for i, row in enumerate(rows) if row["id"] == "checks") + 1
        rows.insert(after, live_row)
    return found


def search_index(facts: RenderFacts, reg: SettingsRegistry | None = None) -> dict[str, Any]:
    """The search answers, grouped under Channels, Permissions, Helpers, Skills and Headings.

    The index carries channel names, action labels with their value words, and
    helper and skill names with their one-line descriptions; never a raw config
    value. Channels the limits table does not list are answered by
    :func:`not_listed`. It carries the first screen's own words too, which the
    search box and the answers print.

    Returns:
        ``channels`` (``name``, ``refused``), ``permissions`` (``label``,
        ``value``, ``group``), ``helpers`` and ``skills`` (``name``,
        ``description``), ``headings`` (each heading in the texts as its
        ``name`` and the ``text`` it is first in), each entry naming the
        ``section`` it opens; and
        ``copy``: the first screen's ``label`` (the page's name, which every
        detail's back button reads) and its words.
    """
    reg = reg or registry()
    copy = _section(reg, "channel-limits").copy
    first = _section(reg, _FIRST_SCREEN)
    perms = permissions(facts, reg)
    return {
        "copy": {"label": first.label} | _plain(first.copy),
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
        "headings": _headings(facts, reg),
    }


def _headings(facts: RenderFacts, reg: SettingsRegistry) -> list[dict[str, Any]]:
    """Every heading in the texts, once per part: its words and the text it is first in."""
    found = []
    seen: set[tuple[str, str]] = set()
    for text in _texts(facts, reg, None):
        for part in text["parts"]:
            for entry in part["outline"]:
                key = (part["name"], entry["heading"])
                if key in seen:
                    continue
                seen.add(key)
                found.append(
                    {"name": entry["heading"], "text": text["name"], "section": "assistant"}
                )
    return found


def changes(
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
    admin: bool = False,
    panels: Iterable[str] = (),
) -> dict[str, Any]:
    """What the first screen knows of proposing changes from this login.

    The tray and the admin list are the terminal's, not the render's.

    Args:
        login: The viewing login.
        environ: The terminal's environment (the tray's store root and the
            admin list); none when ``None``.
        admin: Whether the viewing login is the admin.
        panels: The ids of the panel entries the terminal's config declares,
            door-only ones included. The change-proposals service's entry
            among them is what says pull requests are set up: the forge and
            its token live in that service's container, never in the terminal.

    Returns:
        ``admin``; ``admins`` (the deployment's admin logins, sorted) and
        ``admin_present``; ``can_stage`` (whether the login has a tray) and
        ``no_tray`` (the sentence when it has none, else ``None``);
        ``can_send`` (a tray and an admin to send to) and ``no_admin`` (the
        sentence when the deployment has no admin login, else ``None``);
        ``forge_configured`` (an admin whose render declares the
        change-proposals service) and ``no_forge`` (the sentence for an admin
        without it, else ``None``); and ``copy``, every word of the
        settings-changes flow.
    """
    environ = environ if environ is not None else {}
    reg = registry()
    words = change_words(reg)
    admins = sorted(admins_from(environ))
    tray = tray_available(environ, login)
    forge = admin and CHANGE_PROPOSALS_PANEL_ID in set(panels)
    return {
        "admin": admin,
        "admins": admins,
        "admin_present": bool(admins),
        "can_stage": tray,
        "no_tray": None if tray else words["no_tray"],
        "can_send": tray and bool(admins),
        "no_admin": None if admins else words["no_admin"],
        "forge_configured": forge,
        "no_forge": words["no_forge"] if admin and not forge else None,
        "copy": words,
    }
