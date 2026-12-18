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

from osprey.agent_runner.build_artifacts.catalog import PIECE_PLACEHOLDERS
from osprey.deployment.web_terminals.roster import CHANGE_PROPOSALS_PANEL_ID
from osprey.interfaces.live_switches import CODE_REVIEW_SWITCH, WATCHDOG_SWITCH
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
from osprey.services.watchdog.config import INSTRUCTIONS_FILENAME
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
from osprey.settings_changes.line_words import opening_heading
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
    "unlisted_channel",
]

#: Channels per page of the not-listed answers, and per page of the table.
NOT_LISTED_PAGE = 25

#: Characters that make a channel name several channels: a limits edit that
#: names them is a bulk edit, which the change judge refuses.
_BULK_NAME_CHARACTERS = frozenset("*?[],") | frozenset(" \t\n")

#: The approval policy that runs an action without asking.
_SKIP = "skip"

#: The approval policy under which an action never runs; every policy other
#: than this one and :data:`_SKIP` asks.
_REFUSE = "refuse"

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

#: The first screen's copy entry holding the panel's own words.
_FRAME_WORDS = "frame"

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


def _policy_word(copy: Mapping[str, Any], policy: Any) -> str:
    """How approval ``policy`` reads: never runs, runs without asking, or asks."""
    if policy == _REFUSE:
        return str(copy["never"])
    return str(copy["runs"] if policy == _SKIP else copy["asks"])


def _policy_words(reg: SettingsRegistry, copy: Mapping[str, Any]) -> dict[str, str]:
    """Each approval policy a row's dropdown can offer, with how it reads."""
    values = (reg.keys["approval.tools"].item or {})["values"]
    return {str(value): _policy_word(copy, value) for value in values}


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
        policy = _policy(facts, reg, short)
        scope = reg.scope_of_path(("approval", "tools", short))
        found = {
            "label": label or humanize(tool),
            "group": group or copy["other_group"],
            "value": _policy_word(copy, policy) if approval_on else copy["runs"],
            "asks": approval_on and policy not in (_SKIP, _REFUSE),
            "scope": None if scope is None else scope.value,
            "login_only": copy["login_only"] if _login_only(facts, dotted) else None,
        }
        if viewer is not None:
            found["change"] = _key_change(viewer, dotted, policy)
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
        and ``change``); ``policy_words`` (how each approval policy reads in a
        row's dropdown); ``fixed`` (its ``label``, ``help`` and the sentences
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
        "policy_words": _policy_words(reg, copy),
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


def _entry_value(entry: LimitEntry) -> dict[str, Any]:
    """A limits entry's value, as its change object's ``current`` carries it."""
    return {name: getattr(entry, name) for name in _LIMIT_FIELDS}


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
        else {"change": _limits_change(viewer, entry.address, _entry_value(entry))}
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
        filter and answers); ``words`` (the filter and cell words, the Add a
        channel action and the unknown-channel flag); ``count``;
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
            "add_channel": copy["add_channel"],
            "unknown_channel": copy["unknown_channel"],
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
        then no database channel is listed); ``total`` matches; ``offset``;
        ``next_offset`` or ``None``; ``rows`` (as :func:`unlisted_channel`
        serves them), at most :data:`NOT_LISTED_PAGE`; and ``unknown``: the
        query itself as a channel neither the table nor the database has, as
        :func:`unlisted_channel` serves it, served with or without a channel
        database, else ``None``.
    """
    reg = reg or registry()
    copy = _section(reg, "channel-limits").copy
    viewer = _viewer(facts, reg, login, environ)
    name = query.strip()
    unknown = _unknown_channel(facts, name, copy, viewer)
    if not facts.channels.listable:
        return {
            "available": False,
            "total": 0,
            "offset": 0,
            "next_offset": None,
            "rows": [],
            "unknown": unknown,
        }
    listed = {entry.address for entry in facts.limits.entries}
    needle = name.lower()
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
        "rows": [_unlisted_row(channel, copy, viewer) for channel in page],
        "unknown": unknown,
    }


def unlisted_channel(
    facts: RenderFacts,
    name: str,
    reg: SettingsRegistry | None = None,
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """The row of channel ``name``, matched exactly, when the limits table does not list it.

    A channel of the database is served as the not-listed answers serve it;
    a name the database does not have (any name, without a database) is
    served flagged unknown. ``None`` for a channel the table lists, and for a
    name that is not one channel: empty, padded, or holding a character that
    makes it several.

    Returns:
        ``name``; ``unit`` or ``unit_unknown``; ``description``; ``unknown``
        (the flag word, ``None`` for a database channel); and, for a login,
        ``change``: adding the channel's limits entry.
    """
    reg = reg or registry()
    copy = _section(reg, "channel-limits").copy
    if any(entry.address == name for entry in facts.limits.entries):
        return None
    viewer = _viewer(facts, reg, login, environ)
    if facts.channels.listable:
        for channel in facts.channels.channels:
            if channel.address == name:
                return _unlisted_row(channel, copy, viewer)
    return _unknown_channel(facts, name, copy, viewer)


def _one_channel(name: str) -> bool:
    """Whether ``name`` names one channel: not empty, unpadded, no bulk character."""
    return bool(name) and name == name.strip() and not set(name) & _BULK_NAME_CHARACTERS


def _unlisted_row(channel: Any, copy: Mapping[str, Any], viewer: _Viewer | None) -> dict[str, Any]:
    """A database channel the table does not list, with its add change for a login."""
    return {
        "name": channel.address,
        "unit": channel.unit or None,
        "unit_unknown": None if channel.unit else copy["unit_unknown"],
        "description": channel.description,
        "unknown": None,
    } | ({} if viewer is None else {"change": _limits_change(viewer, channel.address, None)})


def _unknown_channel(
    facts: RenderFacts, name: str, copy: Mapping[str, Any], viewer: _Viewer | None
) -> dict[str, Any] | None:
    """``name`` as a channel neither the table nor the database has; ``None`` otherwise.

    Without a channel database no name is known to it, so every single name the
    table does not list is served.
    """
    if not _one_channel(name):
        return None
    if any(entry.address == name for entry in facts.limits.entries):
        return None
    if facts.channels.listable and any(c.address == name for c in facts.channels.channels):
        return None
    return {
        "name": name,
        "unit": None,
        "unit_unknown": copy["unit_unknown"],
        "description": None,
        "unknown": copy["unknown_channel"],
    } | ({} if viewer is None else {"change": _limits_change(viewer, name, None)})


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


#: The package directory holding each shipped watchdog preset's ``instructions.md``.
_WATCHDOG_PRESETS = ("osprey.profiles.presets.agent", "watchdogs")


def _plain_name(name: str) -> bool:
    """Whether ``name`` names one directory, never a path out of its parent."""
    return bool(name) and "/" not in name and "\\" not in name and name not in (".", "..")


@functools.cache
def _preset_text(name: str) -> str:
    """A shipped watchdog preset's ``instructions.md``, or ``""`` when none ships."""
    if not _plain_name(name):
        return ""
    package, folder = _WATCHDOG_PRESETS
    try:
        return (resources.files(package) / folder / name / INSTRUCTIONS_FILENAME).read_text(
            encoding="utf-8"
        )
    except (ModuleNotFoundError, OSError):
        return ""


def _watchdog_text(facts: RenderFacts, name: str, on: bool) -> str:
    """A watchdog's own text: the render's copy of a running one, else its shipped preset.

    The build copies only the enabled watchdogs into ``<render>/watchdogs/``, so
    a watchdog shipped switched off reads the package preset it would run.
    """
    if on and _plain_name(name):
        try:
            return (facts.render_dir / "watchdogs" / name / INSTRUCTIONS_FILENAME).read_text(
                encoding="utf-8"
            )
        except OSError:
            pass
    return _preset_text(name)


def _watchdog_label(name: str, text: str | None = None) -> str:
    """The plain name of a watchdog, never its id.

    The first ``# `` heading of its text (by default its shipped preset's)
    names it; any other watchdog, or a text without a heading, is humanized
    from its name.
    """
    for line in (_preset_text(name) if text is None else text).splitlines():
        if line.startswith("# ") and line[2:].strip():
            return line[2:].strip()
    return humanize(name)


def _watchdog_names(facts: RenderFacts, reg: SettingsRegistry) -> list[tuple[str, bool]]:
    """Each watchdog with whether it runs: the running ones, then the ones shipped off."""
    watchdogs = _value(facts, reg, ("watchdogs",))
    running = [
        str(name)
        for name, entry in (watchdogs.items() if isinstance(watchdogs, Mapping) else ())
        if isinstance(entry, Mapping) and entry.get("enabled") is True
    ]
    off = [name for name in facts.watchdogs_off if name not in running]
    return [(name, True) for name in running] + [(name, False) for name in off]


def _watchdog_row(
    facts: RenderFacts,
    name: str,
    on: bool,
    copy: Mapping[str, Any],
    path: list[str],
    viewer: _Viewer | None,
) -> dict[str, Any]:
    """One watchdog: its name, its served sentence, its switch and its own text.

    ``text`` is the whole text as the text reader draws it, one part long, with
    ``body`` its words; it carries no change, so it reads only.
    """
    body = _watchdog_text(facts, name, on)
    label = _watchdog_label(name, body or None)
    does = copy["does"].get(name) or copy["does_other"]
    words = len(body.split())
    row: dict[str, Any] = {
        "name": name,
        "label": label,
        "on": on,
        "does": does,
        "text": {
            "kind": "watchdog",
            "name": label,
            "title": label,
            "kind_word": copy["kind"],
            "path": path,
            "header": {
                "does": does,
                "who": copy["who"]["on" if on else "off"].replace("{words}", _about(words)),
            },
            "words": words,
            "parts": [{"name": name, "shown": _TEXT, "outline": _outline(body)}],
            "body": body,
        },
    }
    if viewer is not None:
        row["change"] = _switch_change(viewer, WATCHDOG.target(name), on)
    return row


def _state(
    runs: bool, switch: Mapping[str, Any] | None, words: Mapping[str, Any]
) -> dict[str, Any]:
    """A check's one state: ``on``, ``build`` (off in this build) or ``login``.

    ``login`` is a check this terminal's live switch holds off: its words,
    ``set_by`` with ``by`` and ``at`` (an epoch), ``until_word`` with
    ``until`` only when the switch-off has an end time, and ``reason`` only
    when one was given. A check off in the build reads so whatever its switch.
    """
    if not runs:
        return {"kind": "build", "value": words["build"]}
    if switch is None or switch["on"]:
        return {"kind": "on", "value": words["on"]}
    state: dict[str, Any] = {
        "kind": "login",
        "value": words["login"],
        "set_by": words["set_by"],
        "by": switch["off_by"],
        "at": switch["off_at"],
    }
    if switch["until"] is not None:
        state |= {"until_word": words["until"], "until": switch["until"]}
    reason = switch["reason"]
    if isinstance(reason, str) and reason.strip():
        state["reason"] = reason.strip()
    return state


def checks(
    facts: RenderFacts,
    reg: SettingsRegistry | None = None,
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
    switches: SafetySwitches | None = None,
) -> dict[str, Any]:
    """The Checks detail: limits, code review and the watchdogs.

    ``login`` and ``environ`` are as for :func:`permissions`; ``switches`` are
    this terminal process's live switches, which hold a check off for its login.

    Returns:
        ``label``; ``intro`` sentences; ``limits`` (``label``, ``on``,
        ``mode``, ``value``, and the mode's ``change``); ``code_review``
        (``label``, ``on``, ``readable``, ``value`` when off, ``change``,
        ``level`` and ``time_limit`` each with its ``label``, ``value`` and
        ``change``, and ``rules`` with its ``label`` and ``body``);
        ``watchdog``, the Watchdogs group: its ``label`` and ``count`` and no
        value, and ``rows``, the running ones first, then the ones the
        deployment ships switched off, each with its ``name`` (the id, kept for
        the row's identity only), ``label``, ``on``, ``does`` (its one
        sentence), ``text`` (its own text, read-only) and, for a login, its
        switch's ``change``. Code review and each watchdog carry ``state``,
        their one state as :func:`_state` serves it.
    """
    reg = reg or registry()
    return _checks(facts, reg, _viewer(facts, reg, login, environ), switches)


def _checks(
    facts: RenderFacts,
    reg: SettingsRegistry,
    viewer: _Viewer | None,
    switches: SafetySwitches | None = None,
) -> dict[str, Any]:
    section = _section(reg, "checks")
    copy = section.copy
    mode = _mode(facts, reg)
    limits_on = _limits_on(facts, reg)
    group = copy["watchdogs"]
    path = [section.label, group["label"]]
    rows = [
        _watchdog_row(facts, name, on, group, path, viewer)
        for name, on in _watchdog_names(facts, reg)
    ]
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
        "watchdog": {"label": group["label"], "count": len(rows), "rows": rows},
    }
    live = {row["name"]: row for row in switches.snapshot()} if switches is not None else {}
    words = copy["state"]
    review = found["code_review"]
    review["state"] = _state(review["on"], live.get(CODE_REVIEW_SWITCH), words)
    for row in rows:
        row["state"] = _state(row["on"], live.get(WATCHDOG_SWITCH), words)
    if viewer is not None:
        found["limits"]["change"] = _key_change(viewer, LIMITS_MODE, mode)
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


def _change_flag(piece: InstructionFact, viewer: _Viewer | None) -> str | None:
    """A part's change, whatever its mark: ``waiting`` in the tray, ``changed`` here, or ``None``."""
    if viewer is not None and piece.kind == "authored" and _text_target(piece) in viewer.waiting:
        return "waiting"
    return "changed" if piece.changed else None


def _mark(piece: InstructionFact, copy: Mapping[str, Any], viewer: _Viewer | None):
    """A part's one mark: safety, else a change waiting, else changed here; or ``None``."""
    kind = "safety" if piece.safety else _change_flag(piece, viewer)
    if kind is None:
        return None
    return {"kind": kind, "word": copy["marks"][kind]}


def _reader_of(reader: Any, copy: Mapping[str, Any]) -> dict[str, Any]:
    """One other reader of a part: a helper or skill by its name, else its audience words."""
    home_kind, _, home_name = reader.home.partition(":")
    named = home_kind in {"helper", "skill"} and home_name
    return {
        "name": home_name if named else None,
        "audience": None if named else copy["audience"].get(reader.reader.partition(":")[0]),
        "read": copy["read"].get(reader.read),
    }


#: A named fill-in of an authored text, ``{name}``, as the catalog fills it:
#: only the names in :data:`PIECE_PLACEHOLDERS` are ever filled.
_FILL_IN = re.compile(r"\{([a-z_]+)\}")


def _fills(piece: InstructionFact, words: Mapping[str, str]) -> list[str]:
    """The settings a part's filled-in values come from, in plain words, each once."""
    found: list[str] = []
    for name in _FILL_IN.findall(piece.source or ""):
        setting = PIECE_PLACEHOLDERS.get(name)
        if setting is not None and words[setting] not in found:
            found.append(words[setting])
    return found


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
            "fills": _fills(piece, copy["settings"]),
            "also_read_by": others,
        },
        "mark": _mark(piece, copy, viewer),
        "change": _change_flag(piece, viewer),
        "outline": _outline(piece.body),
    }


#: The ``shown`` kind of a run of parts not here for the viewing login.
_GAP = "gap"


def _own_label(piece: InstructionFact) -> str:
    """A part's own name on a greyed row: its plain title, else its opening heading."""
    return piece.title or opening_heading(piece.source) or piece.description


def _gap(members: Sequence[InstructionFact], held: set[str], copy: Mapping[str, Any]):
    """The greyed row standing for *members*, a run of parts not here for the login.

    *held* holds the conditions some part of the render is placed under for
    the login. A member is missing for a family's reason when its condition,
    or the wider condition it implies, is not held.
    """
    words = copy["gaps"]
    families = []
    for piece in members:
        family = None
        for name, entry in words["families"].items():
            wider = entry["conditions"].get(piece.condition)
            if wider is not None and wider not in held:
                family = (name, wider)
        families.append(family)
    first = members[0]
    head = families[0]
    if len(members) == 1:
        label, count = _own_label(first), 1
    elif head is not None and all(f and f[0] == head[0] for f in families):
        label = words["families"][head[0]]["label"]
        count = len({f[1] for f in families if f is not None})
    else:
        label, count = words["and_others"].replace("{first}", _own_label(first)), len(members)
    reasons = _dedupe(piece.absent or _condition_words(piece, copy)["absent"] for piece in members)
    line = words["line_one" if len(members) == 1 else "line"]
    return {
        "name": first.name,
        "shown": _GAP,
        "outline": [],
        "mark": None,
        "change": None,
        "gap": {
            "label": label,
            "count": count,
            "reasons": reasons,
            "line": line.replace("{label}", label).replace("{count}", str(count)),
        },
    }


def _condition_words(piece: InstructionFact, copy: Mapping[str, Any]) -> Mapping[str, str]:
    """The plain lines of a part's condition, humanized when the copy has none."""
    fallback = humanize(piece.condition or "")
    return copy["conditions"].get(piece.condition) or {"only_with": fallback, "absent": fallback}


def _parts(
    pieces: Iterable[InstructionFact],
    homes: Callable[[Any], bool],
    copy: Mapping[str, Any],
    viewer: _Viewer | None,
    held: set[str],
    group_of: Callable[[InstructionFact], str] | None = None,
) -> list[dict[str, Any]]:
    """A text's parts in reading order, each run of absent parts as one greyed row.

    With *group_of*, the Instructions: each part carries its ``group`` and a
    run is consecutive within its group, its row standing where it starts.
    """
    found: list[dict[str, Any]] = []
    runs: dict[str | None, list[InstructionFact]] = {}
    rows: list[tuple[int, list[InstructionFact], str | None]] = []
    for piece in pieces:
        group = group_of(piece) if group_of else None
        if piece.present:
            runs.pop(group, None)
            found.append(_part(piece, homes, copy, viewer))
        elif group in runs:
            runs[group].append(piece)
            continue
        else:
            runs[group] = [piece]
            rows.append((len(found), runs[group], group))
            found.append({})
        if group_of:
            found[-1]["group"] = group
    for at, members, group in rows:
        found[at] = _gap(members, held, copy) | ({"group": group} if group_of else {})
    return found


def _about(words: int) -> str:
    """A word count as a header says it: rounded to tens, with thousands set off."""
    return f"{round(words, -1) if words >= 10 else words:,}"


def _header(
    kind: str, name: str, words: int, readers: Sequence[Any], copy: Mapping[str, Any]
) -> dict[str, str]:
    """A whole text's two header lines: what it does, then who reads it, when and its length.

    The first is the copy's sentence for this helper or skill by name, else
    its kind's. A part shared with other texts is read here as this text's
    reader reads it, never as its first reader does.
    """
    does = copy["does"]
    when = readers[0].read if readers else ("on-demand" if kind == "skill" else "always")
    own = does.get(f"{kind}s", {}).get(name) if kind != _INSTRUCTIONS else None
    who = (
        copy["header"][kind]
        .replace("{name}", name)
        .replace("{read}", copy["read"][when])
        .replace("{words}", _about(words))
    )
    return {"does": own or does[kind], "who": who}


def _title_row(kind: str, name: str, copy: Mapping[str, Any], section: str) -> dict[str, Any]:
    """A whole text's title row: its title, the kind beside it, and its path's steps."""
    steps = [section] if kind == _INSTRUCTIONS else [section, copy["tabs"][f"{kind}s"]["label"]]
    return {
        "title": copy["title"][kind].replace("{name}", name),
        "kind_word": copy["kind"][kind],
        "path": steps,
    }


def _texts(
    facts: RenderFacts, reg: SettingsRegistry, viewer: _Viewer | None
) -> list[dict[str, Any]]:
    """Every whole text the assistant and its helpers read, each as its ordered parts.

    The Instructions come first, then each helper, then each skill. A text's
    ``words`` counts the words its readers are given; parts and headings carry
    no count.
    """
    section = _section(reg, "assistant")
    copy = section.copy
    by_name = {piece.name: piece for piece in facts.instructions}
    held = {piece.condition for piece in facts.instructions if piece.present and piece.condition}

    def whole(kind, name, pieces, homes, group_of=None) -> dict[str, Any]:
        parts = list(pieces)
        readers = [reader for piece in parts for reader in piece.readers if homes(reader)]
        words = sum(len(piece.body.split()) for piece in parts)
        return {
            "kind": kind,
            "name": name,
            **_title_row(kind, name, copy, section.label),
            "header": _header(kind, name, words, readers, copy),
            "words": words,
            "parts": _parts(parts, homes, copy, viewer, held, group_of),
        }

    def every_session(reader) -> bool:
        return reader.reader in _EVERY_SESSION and reader.read == "always"

    def group_of(piece: InstructionFact) -> str:
        return next(r.reader for r in piece.readers if every_session(r))

    found = [
        whole(
            _INSTRUCTIONS,
            copy["tabs"]["instructions"]["label"],
            (p for p in facts.instructions if any(every_session(r) for r in p.readers)),
            every_session,
            group_of,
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


def _skills_left_out(facts: RenderFacts, copy: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The skills the record names that this login's build does not include, each a greyed row.

    A skill is left out when a piece's reader names it as not installed and
    the render carries no skill of that name. Its row is shaped as a text's
    greyed run of one, with no text and so no word count.
    """
    carried = {skill.name for skill in facts.skills}
    names: dict[str, None] = {}
    for piece in facts.instructions:
        for reader in piece.readers:
            name = reader.home.removeprefix("skill:")
            if reader.installed is False and name != reader.home and name not in carried:
                names[name] = None
    words = copy["gaps"]
    return [
        {
            "name": name,
            "gap": {
                "label": name,
                "count": 1,
                "reasons": [copy["left_out"]],
                "line": words["line_one"].replace("{label}", name),
            },
        }
        for name in names
    ]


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
        it off); ``skills_left_out`` (the skills the record names that this
        login's build does not include, in record order, each with its
        ``name`` and a ``gap`` shaped as a text's greyed run of one: its
        ``label``, ``count`` 1, its served ``reasons`` and ``line``; no text,
        so no word count); ``skill_candidates`` (the installed library skills the render
        does not carry: ``name`` and the ``change`` turning it on for this
        login); ``captions``, the words said before a part's other readers
        (``also_read_by``), before why it is not here (``not_here``) and
        before the settings its filled-in values come from (``fills``); and
        ``texts``, every whole text in order (the Instructions, each helper,
        each skill), each with its ``kind``, ``name``, ``header`` (what it
        ``does``, its helper's or skill's description or the Instructions'
        help sentence; who reads the whole text, ``audience``; and when,
        ``read``, as this text's own reader reads it, never a shared part's
        first reader), ``words`` (its word count) and ``parts`` in reading
        order. Each part has its ``name``, ``title`` and ``shown`` kind from
        the pieces record; in the Instructions, the ``group`` it sits in (a
        key of ``instructions.groups``); its ``caption`` (``origin``,
        ``only_with``, ``absent``, ``settings``; ``fills``, the settings its
        filled-in values come from in plain words, each once, in order of
        first appearance; and ``also_read_by``, the part's other readers with
        when they read it); its one ``mark`` (``kind`` and ``word``: safety,
        else a change waiting, else changed here) or ``None``; its ``change``,
        ``waiting``, ``changed`` or ``None`` whatever its mark; and its heading
        ``outline`` (``level`` from 1 within the part, ``heading``). Each run
        of consecutive parts not here for the login (within one group, in the
        Instructions) is one part-shaped entry in their place: the first
        member's ``name``, ``shown`` ``gap``, an empty ``outline``, no
        ``mark`` and no ``change``, and ``gap``: its ``label`` (one part's own
        title or opening heading; a run missing for one family of reasons, the
        family's words, such as other login roles; else the first part's
        name and others), its ``count`` (the roles or kinds a family run
        stands for, else its parts) and its ``reasons``, the members' distinct
        reasons in order.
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
    found["skills_left_out"] = _skills_left_out(facts, copy)
    found["captions"] = {key: copy[key] for key in ("also_read_by", "not_here", "fills")}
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


def live_switch_words(reg: SettingsRegistry | None = None) -> Mapping[str, Any]:
    """The manifest's live-switch words (the ``checks`` section's ``live_switches``)."""
    words: Mapping[str, Any] = _section(reg or registry(), "checks").copy["live_switches"]
    return words


def watchdog_switch_label(
    running: Sequence[tuple[str, str | None]], reg: SettingsRegistry | None = None
) -> str:
    """The name the watchdog switch goes by: the check's own name.

    ``running`` holds each running watchdog's name and its text. One switch
    holds every running watchdog, so with one running it is that watchdog's
    own name, and with several it is the Watchdogs group's.
    """
    if len(running) == 1:
        name, text = running[0]
        return _watchdog_label(name, text or None)
    label: str = _section(reg or registry(), "checks").copy["watchdogs"]["label"]
    return label


def _live_rows(switches: SafetySwitches, words: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per registered switch, in registration order, marked live.

    A switch goes by the name it was registered under, its check's own name.
    State comes from the registry's rows, so an end time that has passed and an
    unreadable store already read on with no ``off_*``, ``reason`` or ``until``.
    A live row never carries a ``change``: a switch acts at once and is never a
    proposed change.
    """
    return [
        {
            "name": row["name"],
            "label": row["label"] or humanize(row["name"]),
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
    """The admin's own switches with their words, and the banner."""
    words = live_switch_words(reg)
    rows = _live_rows(switches, words)
    return {"switches": rows, "copy": _plain(words)}, _banner(switches, rows, words)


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
        with live switches registered, ``live`` holds the switches (each with
        ``name``, ``label``, ``meanwhile``, ``live``, ``takes_effect``
        ``live``, ``on``, ``off_by``, ``off_at``, ``reason``, ``until`` and
        ``unreadable``; never a ``change``) and their words, which the banner
        and the switch under each check on the Checks screen draw from; it is
        never a row. ``banner`` holds the own-login banner's parts, or
        ``None`` when nothing is off and the store was read. ``frame`` holds
        the panel's own words (its header and path line, the tree, a text's
        view switch, the in-place editor and its unsaved-change question),
        the same for every login.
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
    frame = _plain(_section(reg, _FIRST_SCREEN).copy[_FRAME_WORDS])
    found: dict[str, Any] = {"rows": rows, "frame": frame}
    if admin and switches is not None and switches.snapshot():
        found["live"], found["banner"] = _live_switches(switches, reg)
    return found


def search_index(
    facts: RenderFacts,
    reg: SettingsRegistry | None = None,
    *,
    login: str = "",
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The search answers, grouped under Channels, Permissions, Helpers, Skills and Headings.

    The index carries channel names, action labels with their value words, and
    helper and skill names with their one-line descriptions; never a raw config
    value. Channels the limits table does not list are answered by
    :func:`not_listed`. It carries the first screen's own words too, which the
    search box and the answers print. ``login`` and ``environ`` are as for
    :func:`permissions`.

    Returns:
        ``channels`` (``name``, ``refused``, and for a login ``change``: the
        channel's limits entry, as the Channel limits row carries it),
        ``permissions`` (``label``,
        ``value``, ``group``), ``helpers`` and ``skills`` (``name``,
        ``description``), ``headings`` (each heading in the texts as its
        ``name``, the ``text`` it is first in and that text's ``kind``, and
        the ``part`` it stands in), each entry naming the ``section`` it
        opens; and
        ``copy``: the first screen's ``label`` (the page's name, which every
        detail's back button reads) and its words, but for the panel's own
        words, which :func:`overview` serves.
    """
    reg = reg or registry()
    copy = _section(reg, "channel-limits").copy
    first = _section(reg, _FIRST_SCREEN)
    perms = permissions(facts, reg)
    words = {key: value for key, value in first.copy.items() if key != _FRAME_WORDS}
    viewer = _viewer(facts, reg, login, environ)
    return {
        "copy": {"label": first.label} | _plain(words),
        "channels": [
            {
                "name": entry.address,
                "refused": None if entry.writable else copy["refused"],
                "section": "channel-limits",
            }
            | (
                {}
                if viewer is None
                else {"change": _limits_change(viewer, entry.address, _entry_value(entry))}
            )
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
    """Every heading in the texts, once per part, with the row it opens.

    Each is its words, the ``text`` it is first in with that text's ``kind``
    (a helper and a skill may share a name), and the ``part`` it stands in.
    """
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
                    {
                        "name": entry["heading"],
                        "text": text["name"],
                        "kind": text["kind"],
                        "part": part["name"],
                        "section": "assistant",
                    }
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
