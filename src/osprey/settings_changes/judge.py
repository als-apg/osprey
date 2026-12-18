"""Whether one change line may be drafted, sent or accepted, and why not.

A refusal is a fault identity, never a sentence: :class:`Refusal` carries a
:class:`Fault` and its parameters. The settings page shows the manifest's copy
for the fault (``change_copy.faults.<fault_id>``, :attr:`Refusal.copy_key`),
which names no config key and no file; the build and ``osprey validate`` render
their own sentence for the same fault, because both judge a person file
through the same per-login rules (:func:`person_choice_registry_fault`,
:func:`person_choice_render_fault`, :func:`person_skill_fault`). The same
input therefore fires the same fault wherever it is judged.

Three entry points, each a strict subset of the next:

* :func:`judge_line_registry` reads the registry and the line only: a
  retired spelling, a forbidden value (limits off, a bulk limits edit, the
  settings-editing action without asking), a row that is not proposable, a
  value outside the setting's domain, and the per-login rules a line can break
  on its own. The proposals service runs it alone before it commits.
* :func:`judge_at_accept` adds the verdict the line was sent with and the
  tier-row check of the source fact recorded at send. It never reads the
  accepting admin's render: another login's line is judged by what that
  login's own render said when it was sent.
* :func:`judge_change` adds everything the requesting login's render says
  (:class:`ChangeFacts`): whether the login can keep a person file, whether an
  access level sets the row, what the access level serves and governs, and
  whether a watchdog turned on could run. The terminal runs it at draft and
  at send.

:func:`row_refusal` is the value-independent part of :func:`judge_change`: the
page asks it whether a row is proposable for the login at all.

A retired spelling is the build's own verdict (its retired-spelling refusal,
imported when a config-key line is judged), and a person skill is judged
against OSPREY's installed skill library through the build's own skill reader;
nothing else here reads anything but the registry and its arguments.
:func:`needs_typed_name` answers whether accepting a line needs the setting's
name typed, and :func:`left_by_accept_all` whether "accept all" leaves a line
for the admin to decide one by one.

A text line (``text:<piece>``, ``person-text:<login>``) carries the whole new
body of one authored instruction piece: non-empty text of at most
:data:`TEXT_LIMIT_BYTES`, free of template markers and of frontmatter. A
generated piece names the settings it is made from instead, and a person's own
piece is changed only from that person's own login. OSPREY's bundled
instruction catalog answers which pieces are generated and which are safety
pieces; the requesting login's render (:attr:`ChangeFacts.pieces`) answers
which pieces it has.
"""

from __future__ import annotations

import difflib
import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final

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
from osprey.settings_registry import CHANGE_MARKS, Scope, SettingsRegistry, ValueType

__all__ = [
    "COPY_BLOCK",
    "LIMITS_MODE",
    "PERSON_CHOICES",
    "SOURCES_FIELD",
    "ChangeFacts",
    "TEXT_LIMIT_BYTES",
    "Fault",
    "PieceFact",
    "Refusal",
    "conflict_key",
    "judge_at_accept",
    "judge_change",
    "judge_line_registry",
    "key_type",
    "left_by_accept_all",
    "needs_typed_name",
    "person_choice_registry_fault",
    "person_choice_render_fault",
    "person_file_possible",
    "person_skill_fault",
    "refusal_of_verdict",
    "row_refusal",
    "verdict_of",
]

#: The mark of a change that loosens a setting.
_LOOSENS: Final = CHANGE_MARKS[0]

#: The manifest block holding the page's words for each fault, under ``faults``.
COPY_BLOCK: Final = "change_copy"

#: The approval choices a person may make, strictest first: never run, ask
#: first, or run without asking.
PERSON_CHOICES: Final[tuple[str, ...]] = ("refuse", "always", "skip")

#: The limits mode row: not proposable where a per-connector key sets the mode.
LIMITS_MODE: Final = "control_system.limits_checking.mode"

#: The field of a line's source fact listing the sources that set its value.
SOURCES_FIELD: Final = "sources"

#: The prefix of a source label naming an access level's file.
_TIER_SOURCE: Final = "tiers/"

#: The config path of an approval choice, ``approval.tools.<tool>``.
_APPROVAL_TOOLS: Final[tuple[str, str]] = ("approval", "tools")

#: The settings-editing action's approval choice.
_SETTINGS_EDITING_CHOICE: Final = "approval.tools.setup_patch"

#: The deployment's limits block: changing it whole is a bulk limits edit.
_LIMITS_BLOCK: Final = "control_system.limits_checking"

#: The leaf that switches the limits check, deployment-wide or per connector.
_LIMITS_ENABLED_LEAF: Final = ("limits_checking", "enabled")

#: Leading characters that spell taking a skill away instead of turning it on.
_REMOVAL_MARKS: Final = ("-", "!", "~")

#: Characters that make one limits target name several channels.
_BULK_CHARACTERS: Final = frozenset("*?[],") | frozenset(" \t\n")

#: The fields a limits entry may carry, and the JSON types each takes.
_LIMIT_FIELDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "min_value": "number",
        "max_value": "number",
        "max_step": "number",
        "writable": "bool",
        "confirm": "bool",
    }
)

#: The skill that edits the deployment's settings through the setup tool.
_SETTINGS_EDITING_SKILL: Final = "setup-mode"

#: The largest body a text line may carry, in bytes of UTF-8.
TEXT_LIMIT_BYTES: Final = 256 * 1024

#: The piece kinds: prose a person writes, and text computed from settings.
_AUTHORED: Final = "authored"
_GENERATED: Final = "generated"

#: The owner of a person's own piece, alone or as ``person:<login>``.
_PERSON_OWNER: Final = "person"

#: The name prefix reserved for a person's own piece.
_PERSON_PIECE_PREFIX: Final = "person-"

#: A login a ``person-text`` handle may name: no path separator, no leading dot.
_LOGIN_NAME: Final = re.compile(r"^[^./\\\s][^/\\\s]*$")


class Fault(StrEnum):
    """Why a change line is refused; each one has a sentence of page copy."""

    NOT_PROPOSABLE = "not_proposable"
    NOT_IN_DOMAIN = "not_in_domain"
    VALUE_UNCHANGED = "value_unchanged"
    LIMITS_OFF = "limits_off"
    BULK_LIMITS = "bulk_limits"
    SETTINGS_EDITING_UNASKED = "settings_editing_unasked"
    RETIRED_SPELLING = "retired_spelling"
    SET_BY_ACCESS_LEVEL = "set_by_access_level"
    NOT_PER_LOGIN = "not_per_login"
    PER_LOGIN_CHOICE = "per_login_choice"
    NO_PERSON_FILE = "no_person_file"
    FOLLOWS_WRITE_SWITCH = "follows_write_switch"
    APPROVAL_OFF = "approval_off"
    NOT_AN_ACTION = "not_an_action"
    SKILL_TURNED_OFF_PER_LOGIN = "skill_turned_off_per_login"
    SKILL_NOT_SHIPPED = "skill_not_shipped"
    SKILL_NO_SETUP_DOOR = "skill_no_setup_door"
    SKILL_GRANTS_TOOLS = "skill_grants_tools"
    WATCHDOG_ON = "watchdog_on"
    TEXT_EMPTY = "text_empty"
    TEXT_TOO_LONG = "text_too_long"
    TEXT_NOT_AUTHORED = "text_not_authored"
    TEXT_FRONTMATTER = "text_frontmatter"
    TEXT_GENERATED = "text_generated"
    TEXT_PERSON_OWNED = "text_person_owned"


#: Per-login settings refused whatever the registry says of them, and the
#: fault each fires: the settings-editing action's approval, and the access
#: level's approval switch and default.
SAFETY_FAULTS: Final[Mapping[str, Fault]] = MappingProxyType(
    {
        _SETTINGS_EDITING_CHOICE: Fault.SETTINGS_EDITING_UNASKED,
        "approval.enabled": Fault.NOT_PER_LOGIN,
        "approval.default_policy": Fault.NOT_PER_LOGIN,
    }
)


def _jsonable(value: Any) -> Any:
    """``value`` as plain JSON: mappings as dicts, sequences as lists, others as text."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple | frozenset | set):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, str | bool | int | float):
        return value
    return repr(value)


@dataclass(frozen=True, slots=True)
class Refusal:
    """One refused change: the fault and what it was about.

    Attributes:
        fault_id: The fault.
        params: What the fault names (a setting, a tool, a skill, a value),
            as plain JSON. The page never shows them; the build's sentence
            does.
    """

    fault_id: Fault
    params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "fault_id", Fault(self.fault_id))
        object.__setattr__(self, "params", MappingProxyType(_jsonable(dict(self.params))))

    @property
    def copy_key(self) -> str:
        """The manifest path of the page's sentence for this fault."""
        return f"{COPY_BLOCK}.faults.{self.fault_id}"


def _refuse(fault: Fault, **params: Any) -> Refusal:
    return Refusal(fault, params)


def verdict_of(refusal: Refusal | None) -> dict[str, Any]:
    """The JSON a line records as its send verdict for ``refusal``."""
    if refusal is None:
        return {"fault_id": None}
    return {"fault_id": refusal.fault_id.value, "params": dict(refusal.params)}


def refusal_of_verdict(verdict: Any) -> Refusal | None:
    """The refusal a recorded send verdict holds; ``None`` for an accepted or absent one.

    A verdict that names no known fault is refused as not proposable: a line
    whose verdict cannot be read was not judged by this judge.
    """
    if verdict is None:
        return None
    if not isinstance(verdict, Mapping) or "fault_id" not in verdict:
        return _refuse(Fault.NOT_PROPOSABLE, verdict="unreadable")
    fault = verdict["fault_id"]
    if fault is None:
        return None
    try:
        fault_id = Fault(fault)
    except ValueError:
        return _refuse(Fault.NOT_PROPOSABLE, verdict="unreadable")
    params = verdict.get("params")
    return Refusal(fault_id, params if isinstance(params, Mapping) else {})


# ---------------------------------------------------------------------------
# What the requesting login's render says


@dataclass(frozen=True, slots=True)
class PieceFact:
    """What the judge reads of one instruction piece of a login's render.

    Attributes:
        kind: ``authored`` (prose a person can change) or ``generated``
            (computed from settings).
        owner: Whose text it is: ``osprey``, ``deployment``, ``app:<app>``,
            ``person`` or ``person:<login>``.
        safety: Whether it is a safety piece.
        settings: For a generated piece, the settings it is computed from.
    """

    kind: str
    owner: str = ""
    safety: bool = False
    settings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChangeFacts:
    """What one login's render says that bears on its change lines.

    Built by the settings page's render reader for the requesting login; every
    field is render data or the deployment's admin list.

    Attributes:
        config: The rendered ``config.yml``.
        sources: Dotted config leaf -> the source labels that set it.
        skills: The skill names the render carries.
        person_skills: The skill names the login's person file adds.
        served_tools: The bare names of the actions the access level serves.
        governed_tools: The bare names of the actions the write switch decides.
        watchdogs_on: The watchdogs the render runs.
        watchdogs_off: The watchdogs the profile declares switched off.
        turn_state_hook: Whether the render's hooks include the turn-state
            hook a running watchdog needs.
        on_roster: Whether the login has a card on the roster.
        shared_login: Whether others may open the login's card.
        sign_in_decides_level: Whether single sign-on decides the login's
            access level at sign-in.
        setup_door: Whether the access level keeps the settings-editing tool
            in the agent's hands.
        limits_mode_keys: The per-connector keys that set a limits mode.
        admins: The deployment's admin logins.
        pieces: The render's instruction pieces, by name.
    """

    config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    sources: Mapping[str, Sequence[str]] = field(default_factory=lambda: MappingProxyType({}))
    skills: frozenset[str] = frozenset()
    person_skills: frozenset[str] = frozenset()
    served_tools: frozenset[str] = frozenset()
    governed_tools: frozenset[str] = frozenset()
    watchdogs_on: frozenset[str] = frozenset()
    watchdogs_off: frozenset[str] = frozenset()
    turn_state_hook: bool = False
    on_roster: bool = False
    shared_login: bool = False
    sign_in_decides_level: bool = False
    setup_door: bool = False
    limits_mode_keys: tuple[str, ...] = ()
    admins: frozenset[str] = frozenset()
    pieces: Mapping[str, PieceFact] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def approval_on(self) -> bool:
        """Whether the access level runs the approval check."""
        approval = self.config.get("approval")
        return not (isinstance(approval, Mapping) and approval.get("enabled") is False)


def person_file_possible(facts: ChangeFacts) -> bool:
    """Whether the login can keep a person file: its own card, its level decided here.

    A shared card is opened by others, and a level single sign-on decides is
    unknown to every build: neither can carry choices of one person's own.
    """
    return facts.on_roster and not facts.shared_login and not facts.sign_in_decides_level


def conflict_key(line: Any, sender: str) -> tuple[str, str]:
    """The key two lines conflict on: the file they land in and their target.

    A per-login line lands in its sender's own person file, so per-login lines
    of different logins never conflict.
    """
    kind = FileKind(line.file_kind)
    target = f"{kind.value}:{sender}" if kind is FileKind.PERSON else kind.value
    return target, line.handle


# ---------------------------------------------------------------------------
# The per-login rules the build shares


def _segments(dotted: str) -> tuple[str, ...]:
    return tuple(dotted.split("."))


def person_choice_registry_fault(reg: SettingsRegistry, dotted: str, value: Any) -> Refusal | None:
    """The registry's refusal of a person's own setting ``dotted: value``, if any.

    A safety setting is refused whatever the registry says; a setting whose
    scope is not one login is refused as not per login; a per-login setting is
    only ``approval.tools.<tool>`` set to one of :data:`PERSON_CHOICES`.
    """
    segments = _segments(dotted)
    for key, fault in SAFETY_FAULTS.items():
        if segments[: len(_segments(key))] == _segments(key):
            return _refuse(fault, dotted=dotted, key=key, safety=True)
    scope = reg.scope_of_path(segments)
    if scope is not Scope.LOGIN:
        return _refuse(
            Fault.NOT_PER_LOGIN, dotted=dotted, scope=None if scope is None else scope.value
        )
    depth = len(_APPROVAL_TOOLS)
    if (
        len(segments) != depth + 1
        or segments[:depth] != _APPROVAL_TOOLS
        or not isinstance(value, str)
        or value not in PERSON_CHOICES
    ):
        return _refuse(Fault.PER_LOGIN_CHOICE, dotted=dotted, value=value)
    return None


def person_choice_render_fault(
    dotted: str,
    *,
    governed: Collection[str],
    approval_on: bool,
    served: Callable[[], Collection[str]],
) -> Refusal | None:
    """The access level's refusal of a person's approval choice ``dotted``, if any.

    ``dotted`` already passed :func:`person_choice_registry_fault`. An action
    the write switch decides has no approval choice; nor has any action under
    approval off; nor an action no server of the access level serves.
    ``served`` is asked only when the other two pass.
    """
    tool = _segments(dotted)[len(_APPROVAL_TOOLS)]
    if tool in governed:
        return _refuse(Fault.FOLLOWS_WRITE_SWITCH, dotted=dotted, tool=tool)
    if not approval_on:
        return _refuse(Fault.APPROVAL_OFF, dotted=dotted, tool=tool)
    actions = served()
    if tool not in actions:
        close = difflib.get_close_matches(tool, sorted(actions), n=1)
        return _refuse(
            Fault.NOT_AN_ACTION, dotted=dotted, tool=tool, close=close[0] if close else None
        )
    return None


def person_skill_fault(
    entry: str,
    *,
    carried: Callable[[str], bool],
    shipped: Callable[[str], bool],
    edits_settings: Callable[[str], bool],
    setup_door: Callable[[], bool],
    grants_tools: Callable[[str], bool],
) -> Refusal | None:
    """The refusal of a person turning on skill ``entry``, if any.

    A person only turns skills on; a skill the access level already carries is
    accepted and changes nothing; otherwise the skill must be shipped, may
    edit the deployment's settings only where the access level has the setup
    door, and may not grant tools of its own.
    """
    if entry.startswith(_REMOVAL_MARKS):
        return _refuse(Fault.SKILL_TURNED_OFF_PER_LOGIN, skill=entry)
    if carried(entry):
        return None
    if not shipped(entry):
        return _refuse(Fault.SKILL_NOT_SHIPPED, skill=entry)
    if edits_settings(entry) and not setup_door():
        return _refuse(Fault.SKILL_NO_SETUP_DOOR, skill=entry)
    if grants_tools(entry):
        return _refuse(Fault.SKILL_GRANTS_TOOLS, skill=entry)
    return None


# ---------------------------------------------------------------------------
# Registry-only checks


def _retired(dotted: str, value: Any) -> bool:
    """Whether ``dotted: value`` is a spelling the build retired."""
    from osprey.cli.build_profile_document import RetiredSpellingError, refuse_retired_spellings
    from osprey_connectors.errors import BuildProfileError

    nested: Any = _jsonable(value)
    for segment in reversed(_segments(dotted)):
        nested = {segment: nested}
    try:
        refuse_retired_spellings({"config": nested}, "a change line")
    except RetiredSpellingError:
        return True
    except BuildProfileError:
        # Not a retired spelling: the value checks below answer for it.
        return False
    return False


def key_type(reg: SettingsRegistry, dotted: str) -> tuple[str | None, tuple]:
    """The value type and allowed values of config key ``dotted``.

    The key's own row, else the closest ``<placeholder>`` row, else the ``item``
    spec of the map key above it.
    """
    segments = _segments(dotted)
    exact = reg.keys.get(".".join(segments))
    if exact is not None:
        return (None if exact.type is None else exact.type.value), exact.values
    best: tuple[int, Any] | None = None
    for dotted, row in reg.keys.items():
        parts = _segments(dotted)
        if len(parts) != len(segments):
            continue
        if all(
            p == s or (p.startswith("<") and p.endswith(">"))
            for p, s in zip(parts, segments, strict=True)
        ):
            literal = sum(p == s for p, s in zip(parts, segments, strict=True))
            if best is None or literal > best[0]:
                best = (literal, row)
    if best is not None:
        row = best[1]
        return (None if row.type is None else row.type.value), row.values
    parent = reg.keys.get(".".join(segments[:-1]))
    if parent is not None and isinstance(parent.item, Mapping):
        kind = parent.item.get("type")
        values = parent.item.get("values") or ()
        return (str(kind) if kind is not None else None), tuple(values)
    return None, ()


def _number(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and (not isinstance(value, float) or math.isfinite(value))
    )


def _in_domain(kind: str | None, values: tuple, value: Any) -> bool:
    if kind is None:
        return value is not None
    if kind == ValueType.BOOL:
        return isinstance(value, bool)
    if kind == ValueType.ENUM:
        return any(type(value) is type(allowed) and value == allowed for allowed in values)
    if kind == ValueType.INT:
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == ValueType.NUMBER:
        return _number(value)
    if kind == ValueType.TEXT:
        return isinstance(value, str)
    if kind == ValueType.LIST:
        return isinstance(value, list | tuple)
    if kind == ValueType.MAP:
        return isinstance(value, Mapping)
    return False


def _limits_entry_in_domain(entry: Any) -> bool:
    """Whether ``entry`` is a limits entry (or ``None``, no entry)."""
    if entry is None:
        return True
    if not isinstance(entry, Mapping):
        return False
    for name, value in entry.items():
        kind = _LIMIT_FIELDS.get(name)
        if kind is None:
            return False
        if value is None:
            continue
        if kind == "number" and not _number(value):
            return False
        if kind == "bool" and not isinstance(value, bool):
            return False
    return True


def _forbidden(line: Any) -> Refusal | None:
    """The epic-wide refusals: limits off, a bulk limits edit, setup without asking."""
    handle = line.handle
    found = handle_of(handle)
    if found is not None:
        kind, name = found
        if kind is LIMITS and (set(name) & _BULK_CHARACTERS):
            return _refuse(Fault.BULK_LIMITS, target=handle)
        return None
    segments = _segments(handle)
    if handle == _LIMITS_BLOCK:
        return _refuse(Fault.BULK_LIMITS, target=handle)
    if segments[-2:] == _LIMITS_ENABLED_LEAF and line.new is False:
        return _refuse(Fault.LIMITS_OFF, dotted=handle)
    if segments[: len(_segments(_SETTINGS_EDITING_CHOICE))] == _segments(_SETTINGS_EDITING_CHOICE):
        return _refuse(Fault.SETTINGS_EDITING_UNASKED, dotted=handle, key=_SETTINGS_EDITING_CHOICE)
    return None


def _bundled_piece(name: str) -> Any:
    """OSPREY's bundled instruction piece ``name``, or ``None``."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    return instruction_pieces().get(name)


def _person_owned(name: str, owner: str = "") -> bool:
    """Whether piece ``name`` (owned by ``owner``) is a person's own text."""
    return (
        name.startswith(_PERSON_PIECE_PREFIX)
        or owner == _PERSON_OWNER
        or owner.startswith(f"{_PERSON_OWNER}:")
    )


def _text_target_fault(kind: Any, name: str, target: str) -> Refusal | None:
    """The refusal of a text handle's target that its name alone decides.

    A ``text`` handle names a piece; a person's own piece is not one, and a
    bundled generated piece names the settings it is made from. A
    ``person-text`` handle names a login.
    """
    if kind is PERSON_TEXT:
        if not _LOGIN_NAME.match(name):
            return _refuse(Fault.NOT_PROPOSABLE, target=target)
        return None
    from osprey.agent_runner.build_artifacts.catalog import _PIECE_NAME

    if not _PIECE_NAME.match(name):
        return _refuse(Fault.NOT_PROPOSABLE, target=target)
    if _person_owned(name):
        return _refuse(Fault.TEXT_PERSON_OWNED, target=target)
    bundled = _bundled_piece(name)
    if bundled is not None and bundled.kind == _GENERATED:
        return _refuse(Fault.TEXT_GENERATED, target=target, settings=bundled.settings)
    return None


def _text_value_fault(line: Any) -> Refusal | None:
    """The refusal of a text line's value: the whole new body of an authored piece."""
    from osprey.agent_runner.build_artifacts.catalog import authored_text_problems
    from osprey.cli.templates.claude_code import _FRONTMATTER

    new = line.new
    if not isinstance(new, str) or not (line.old is None or isinstance(line.old, str)):
        return _refuse(Fault.NOT_IN_DOMAIN, target=line.handle)
    if not new.strip():
        return _refuse(Fault.TEXT_EMPTY, target=line.handle)
    size = len(new.encode("utf-8"))
    if size > TEXT_LIMIT_BYTES:
        return _refuse(Fault.TEXT_TOO_LONG, target=line.handle, bytes=size)
    if _FRONTMATTER.match(new):
        return _refuse(Fault.TEXT_FRONTMATTER, target=line.handle)
    problems = authored_text_problems(new)
    if problems:
        return _refuse(Fault.TEXT_NOT_AUTHORED, target=line.handle, problems=problems)
    return None


def _handle_registry_fault(line: Any, kind: Any, name: str) -> Refusal | None:
    """The registry-only refusal of a line on a handle."""
    if FileKind(line.file_kind) is not kind.file or line.scope is not None:
        claimed_person = FileKind(line.file_kind) is FileKind.PERSON
        fault = Fault.NOT_PER_LOGIN if claimed_person else Fault.NOT_PROPOSABLE
        return _refuse(fault, target=line.handle)
    if kind is TEXT or kind is PERSON_TEXT:
        return _text_target_fault(kind, name, line.handle) or _text_value_fault(line)
    if kind is LIMITS:
        if not (_limits_entry_in_domain(line.old) and _limits_entry_in_domain(line.new)):
            return _refuse(Fault.NOT_IN_DOMAIN, target=line.handle)
        return None
    if not isinstance(line.new, bool) or not (line.old is None or isinstance(line.old, bool)):
        return _refuse(Fault.NOT_IN_DOMAIN, target=line.handle)
    if kind is PERSON_SKILL:
        if name.startswith(_REMOVAL_MARKS):
            return _refuse(Fault.SKILL_TURNED_OFF_PER_LOGIN, skill=name)
        if "/" in name:
            # Only OSPREY's library skills are offered for one login.
            return _refuse(Fault.SKILL_NOT_SHIPPED, skill=name)
    return None


def _key_registry_fault(reg: SettingsRegistry, line: Any) -> Refusal | None:
    """The registry-only refusal of a line on a config key."""
    from osprey.settings_changes.model import ChangeModelError, file_kind_of

    handle = line.handle
    if _retired(handle, line.new):
        return _refuse(Fault.RETIRED_SPELLING, dotted=handle)
    forbidden = _forbidden(line)
    if forbidden is not None:
        return forbidden
    try:
        expected = file_kind_of(handle, reg)
    except ChangeModelError:
        return _refuse(Fault.NOT_PROPOSABLE, dotted=handle)
    claimed = FileKind(line.file_kind)
    if claimed is FileKind.PERSON:
        if expected is not FileKind.PERSON:
            scope = reg.scope_of_path(handle)
            return _refuse(
                Fault.NOT_PER_LOGIN, dotted=handle, scope=None if scope is None else scope.value
            )
        refusal = person_choice_registry_fault(reg, handle, line.new)
        if refusal is not None:
            return refusal
    elif claimed is not expected:
        return _refuse(Fault.NOT_PROPOSABLE, dotted=handle)
    fields = reg.change_fields(handle)
    if fields is None or not fields.proposable:
        return _refuse(Fault.NOT_PROPOSABLE, dotted=handle)
    kind, values = key_type(reg, handle)
    if not _in_domain(kind, values, line.new):
        return _refuse(Fault.NOT_IN_DOMAIN, dotted=handle)
    return None


def judge_line_registry(reg: SettingsRegistry, line: Any) -> Refusal | None:
    """The refusal of ``line`` that the registry and the line alone decide, if any.

    Checks, in order: a retired spelling, a forbidden value, the per-login
    rules (a per-login line is an approval choice of ``refuse``, ``always`` or
    ``skip``, or an OSPREY library skill turned on), a row that is not
    proposable, a value outside the setting's domain (for a text line: a piece
    that is generated or a person's own, and a body that is empty, too long,
    carries template markers or frontmatter), and a value equal to the one the
    person saw.
    The rules are the same for every login.
    """
    found = handle_of(line.handle)
    if found is None:
        refusal = _key_registry_fault(reg, line)
    else:
        refusal = _forbidden(line) or _handle_registry_fault(line, *found)
    if refusal is not None:
        return refusal
    if line.new == line.old:
        return _refuse(Fault.VALUE_UNCHANGED, target=line.handle)
    return None


# ---------------------------------------------------------------------------
# The tier row and the accept-time judgement


def _set_by_tier(sources: Any) -> bool:
    return (
        isinstance(sources, Sequence)
        and not isinstance(sources, str)
        and any(isinstance(source, str) and source.startswith(_TIER_SOURCE) for source in sources)
    )


def _tier_row_fault(line: Any, sources: Any) -> Refusal | None:
    """Refuse a line on a config key an access level's file sets, for ``profile.yml``.

    A per-login line lands in the login's own person file, laid over its
    access level, so an access level setting the same key never shadows it.
    """
    if handle_of(line.handle) is not None or FileKind(line.file_kind) is FileKind.PERSON:
        return None
    if _set_by_tier(sources):
        return _refuse(Fault.SET_BY_ACCESS_LEVEL, dotted=line.handle)
    return None


def judge_at_accept(reg: SettingsRegistry, line: Any) -> Refusal | None:
    """The refusal of accepting ``line``, if any.

    The registry's checks (:func:`judge_line_registry`), then the verdict the
    line was sent with, then the tier-row check of the source fact recorded at
    send. Nothing of the accepting terminal's own render is read: a line is
    judged by what its sender's render said.
    """
    refusal = judge_line_registry(reg, line)
    if refusal is not None:
        return refusal
    refusal = refusal_of_verdict(line.send_verdict)
    if refusal is not None:
        return refusal
    fact = line.source_fact
    sources = fact.get(SOURCES_FIELD) if isinstance(fact, Mapping) else None
    return _tier_row_fault(line, sources)


def needs_typed_name(reg: SettingsRegistry, line: Any) -> bool:
    """Whether accepting ``line`` needs the admin to type the setting's name.

    A loosening change to a setting the registry marks ``strict``; for a
    handle, an operation its handle table names strict (removing a limits
    entry, or switching to a value the handle names); and any change to a
    piece OSPREY's instruction catalog names a safety piece.
    """
    found = handle_of(line.handle)
    if found is not None:
        kind, name = found
        if kind is TEXT:
            bundled = _bundled_piece(name)
            return bundled is not None and bundled.safety
        if kind is LIMITS:
            return "remove" in kind.strict_on and line.new is None
        return any(type(line.new) is type(value) and line.new == value for value in kind.strict_on)
    fields = reg.change_fields(line.handle)
    return fields is not None and fields.strict and _LOOSENS in line.marks


def left_by_accept_all(
    reg: SettingsRegistry, line: Any, marks: Collection[str] | None = None
) -> bool:
    """Whether "accept all" leaves ``line`` for the admin to decide one by one.

    A line carrying a mark the manifest's ``change_rules`` names, and every
    line on a handle whose table entry says so (every text line), whatever its
    marks. ``marks`` replaces the line's own when given (marks recomputed
    against a moved base).
    """
    found = handle_of(line.handle)
    if found is not None and found[0].accept_all_skips:
        return True
    carried = line.marks if marks is None else marks
    return bool(frozenset(carried) & reg.change_rules.accept_all_skips)


# ---------------------------------------------------------------------------
# The requesting login's render


def row_refusal(
    reg: SettingsRegistry, facts: ChangeFacts, login: str, target: str
) -> Refusal | None:
    """Why ``login`` may not propose a change to ``target`` at all, if it may not.

    The value-independent eligibility of one row, as the page offers it: a row
    the registry does not mark proposable, a skill for every login asked by a
    login that is not an admin, a watchdog the render does not know, a
    per-login row for a login that cannot keep a person file, a row an access
    level's file sets, and the limits mode where a per-connector key sets it.
    A text row is open to every login: a piece the render does not have is
    not proposable, a generated piece names its settings instead, and a
    person's own text is open only to that person, where it can keep a person
    file.
    """
    from osprey.settings_changes.model import ChangeModelError, file_kind_of

    found = handle_of(target)
    if found is not None:
        kind, name = found
        if kind is TEXT or kind is PERSON_TEXT:
            return _text_row_fault(facts, login, kind, name, target)
        if kind is SKILLS and kind.admin_only and login not in facts.admins:
            return _refuse(Fault.NOT_PROPOSABLE, target=target)
        if kind is WATCHDOG and name not in facts.watchdogs_on | facts.watchdogs_off:
            return _refuse(Fault.NOT_PROPOSABLE, target=target)
        if kind.file is FileKind.PERSON and not person_file_possible(facts):
            return _refuse(Fault.NO_PERSON_FILE, target=target)
        return None
    fields = reg.change_fields(target)
    if fields is None or not fields.proposable:
        return _refuse(Fault.NOT_PROPOSABLE, dotted=target)
    try:
        file_kind = file_kind_of(target, reg)
    except ChangeModelError:
        return _refuse(Fault.NOT_PROPOSABLE, dotted=target)
    if file_kind is FileKind.PERSON:
        if not person_file_possible(facts):
            return _refuse(Fault.NO_PERSON_FILE, dotted=target)
        return None
    if _set_by_tier(facts.sources.get(target)):
        return _refuse(Fault.SET_BY_ACCESS_LEVEL, dotted=target)
    if target == LIMITS_MODE and facts.limits_mode_keys:
        return _refuse(Fault.NOT_PROPOSABLE, dotted=target, set_at=facts.limits_mode_keys[0])
    return None


def _text_row_fault(
    facts: ChangeFacts, login: str, kind: Any, name: str, target: str
) -> Refusal | None:
    """Why ``login`` may not propose a change to text row ``target``, if it may not."""
    refusal = _text_target_fault(kind, name, target)
    if refusal is not None:
        return refusal
    if kind is PERSON_TEXT:
        if name != login:
            return _refuse(Fault.TEXT_PERSON_OWNED, target=target)
        if not person_file_possible(facts):
            return _refuse(Fault.NO_PERSON_FILE, target=target)
        return None
    piece = facts.pieces.get(name)
    if piece is None:
        return _refuse(Fault.NOT_PROPOSABLE, target=target)
    if _person_owned(name, piece.owner):
        return _refuse(Fault.TEXT_PERSON_OWNED, target=target)
    if piece.kind == _GENERATED:
        return _refuse(Fault.TEXT_GENERATED, target=target, settings=piece.settings)
    if piece.kind != _AUTHORED:
        return _refuse(Fault.NOT_PROPOSABLE, target=target)
    return None


def _library_skill(name: str) -> tuple[bool, bool, bool]:
    """``(shipped, edits settings, grants tools)`` of OSPREY library skill ``name``."""
    from pathlib import Path

    from osprey.cli.build_profile_person import _grants_tools, skill_is_shipped
    from osprey.cli.profile_conventions import library_selection

    # A bare name is a library skill; no deployment directory is read for it.
    nowhere = Path("/nonexistent")
    shipped = "/" not in name and skill_is_shipped(name, nowhere)
    edits = _SETTINGS_EDITING_SKILL in library_selection("skills", [name])
    return shipped, edits, shipped and _grants_tools(name, nowhere)


def _person_skill_render_fault(facts: ChangeFacts, line: Any, name: str) -> Refusal | None:
    if line.new is False:
        if name in facts.person_skills:
            return None
        return _refuse(Fault.SKILL_TURNED_OFF_PER_LOGIN, skill=name)
    library: list[tuple[bool, bool, bool]] = []

    def known() -> tuple[bool, bool, bool]:
        if not library:
            library.append(_library_skill(name))
        return library[0]

    return person_skill_fault(
        name,
        carried=lambda entry: entry in facts.skills,
        shipped=lambda _entry: known()[0],
        edits_settings=lambda _entry: known()[1],
        setup_door=lambda: facts.setup_door,
        grants_tools=lambda _entry: known()[2],
    )


def judge_change(
    reg: SettingsRegistry, facts: ChangeFacts, login: str, line: Any
) -> Refusal | None:
    """The refusal of ``line`` drafted or sent by ``login``, if any.

    :func:`judge_line_registry` first, then the row's eligibility for the login
    (:func:`row_refusal`), then what the login's render says of the value: an
    approval choice for an action the write switch decides, under approval
    off, or that the access level does not serve; a person skill the build
    would refuse, or one the access level carries turned off for one login;
    and a watchdog turned on where the turn-state hook it needs does not run.
    """
    refusal = judge_line_registry(reg, line) or row_refusal(reg, facts, login, line.handle)
    if refusal is not None:
        return refusal
    found = handle_of(line.handle)
    if found is None:
        if FileKind(line.file_kind) is FileKind.PERSON:
            return person_choice_render_fault(
                line.handle,
                governed=facts.governed_tools,
                approval_on=facts.approval_on,
                served=lambda: facts.served_tools,
            )
        return None
    kind, name = found
    if kind is PERSON_SKILL:
        return _person_skill_render_fault(facts, line, name)
    if kind is WATCHDOG and line.new is True and not facts.turn_state_hook:
        return _refuse(Fault.WATCHDOG_ON, watchdog=name)
    return None
