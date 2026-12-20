"""The one reader of the running render, for the settings page.

:func:`read_render` reads everything the page shows from the render directory
the server runs against, and from nothing else: the deployment's source tree
(``profile.yml``, ``users/``, ``tiers/``) is never opened, so the page shows the
render the agent acts on even where the source tree is absent or has moved on.
A person's own skills come from that person's render, from the sources record the
build wrote there.

Every call reads afresh — no fact outlives the request that asked — so what the
page shows is what the next action acts on. (The config and channel readers it
delegates to re-check the file's signature on every call.)

The facts are typed, frozen and carry no page copy: every string in them is
render data (a channel name, a tool id, a skill's description, a rule's body).
Turning them into the words a person reads is the payload's job.

A file the render lacks or that cannot be read is data, not an error: it reads
as an empty fact and its render-relative name is listed in
:attr:`RenderFacts.unreadable`.

:func:`change_facts` turns one read into what the change judge
(:mod:`osprey.settings_changes.judge`) needs of the requesting login, from the
same render: whether the login's card is shared or its access level is decided
at sign-in (the roster the render carries), whether a per-connector key sets
the limits mode, and whether the turn-state hook runs. The deployment's admins
are the one fact no render carries; they come from the environment the
terminal was started with.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Literal

from osprey.settings_changes.judge import ChangeFacts, PieceFact
from osprey.settings_sources import SettingsSources, read_settings_sources

__all__ = [
    "ChannelDatabase",
    "ChannelFact",
    "HelperFact",
    "InstructionFact",
    "LimitEntry",
    "LimitsFacts",
    "RenderFacts",
    "SkillFact",
    "change_facts",
    "lookup",
    "read_render",
]

#: The render's config, relative to the render root.
CONFIG_FILE = "config.yml"

#: The agent's settings, whose ``PreToolUse`` rules carry the approval hook.
SETTINGS_FILE = ".claude/settings.json"

#: The hooks' contract, whose ``governed_tools`` follow the write switch.
HOOK_CONFIG_FILE = ".claude/hooks/hook_config.json"

#: Where the render's helpers and skills sit.
AGENTS_DIR = ".claude/agents"
SKILLS_DIR = ".claude/skills"

#: The config block of the limits policy.
_LIMITS_CHECKING = ("control_system", "limits_checking")

#: The config block of the per-connector settings.
_CONNECTORS = ("control_system", "connector")

#: The roster the render carries.
_WEB_TERMINALS = ("modules", "web_terminals")

#: A rendered hook command that runs the turn-state hook, which a running
#: watchdog needs to confirm the session is idle.
_TURN_STATE_HOOK = re.compile(r"\bosprey_turn_state\.py\b")

LimitsState = Literal["loaded", "not_configured", "unreadable"]

#: A rendered hook command that runs the approval hook. The registry's
#: classifier (:func:`osprey.registry.mcp.rule_carries_approval`) reads a rule
#: before the render, while the build still rewrites the command: the
#: interpreter becomes the one it runs under, and the execute tools' ``--budget``
#: grows by the code-review deadline. So the render is read by the hook script
#: the command runs, as the health check's safety-chain rows read it.
_APPROVAL_HOOK = re.compile(r"\bosprey_approval\.py\b")


@dataclass(frozen=True, slots=True)
class LimitEntry:
    """One channel of the limits database.

    Attributes:
        address: The channel.
        min_value: Its lowest allowed value, or ``None`` when unbounded below.
        max_value: Its highest allowed value, or ``None`` when unbounded above.
        max_step: The largest change one write may make, or ``None``.
        writable: Whether the database allows writing the channel at all.
    """

    address: str
    min_value: float | None
    max_value: float | None
    max_step: float | None
    writable: bool


@dataclass(frozen=True, slots=True)
class LimitsFacts:
    """The render's limits policy and database.

    Attributes:
        state: ``loaded``; ``not_configured`` when the render names no limits
            database; ``unreadable`` when it names one that cannot be read.
        enabled: ``control_system.limits_checking.enabled``.
        mode: ``control_system.limits_checking.mode`` (``exclusive`` or
            ``optional``), or ``None`` when unset.
        entries: The database's channels, sorted by address; empty unless
            ``loaded``.
    """

    state: LimitsState
    enabled: bool
    mode: str | None
    entries: tuple[LimitEntry, ...]


@dataclass(frozen=True, slots=True)
class ChannelFact:
    """One channel of the render's channel database.

    Attributes:
        address: The channel.
        unit: Its unit, or ``None`` when the database states none.
        description: Its description, or ``None``.
        direction: ``"write"``, ``"read"``, or ``None`` when the database
            does not say.
    """

    address: str
    unit: str | None
    description: str | None
    direction: str | None


@dataclass(frozen=True, slots=True)
class ChannelDatabase:
    """The render's channel database.

    Attributes:
        listable: Whether the render has channels to list.
        channels: The channels, in database order; empty when not listable.
        absence: Why the database is missing or partial (the roster's absence
            reason), or ``None``.
    """

    listable: bool
    channels: tuple[ChannelFact, ...]
    absence: str | None


@dataclass(frozen=True, slots=True)
class HelperFact:
    """One helper agent, ``.claude/agents/<name>.md``.

    Attributes:
        name: Its frontmatter ``name``, else the file stem.
        description: Its one-line description (``summary``, else ``description``,
            else the first body line), or ``""``.
        tools: The tool ids its frontmatter ``tools`` grants, in order.
        pieces: The names of the instruction pieces placed in the helper
            (a home ``helper:<name>``), in the pieces record's order.
    """

    name: str
    description: str
    tools: tuple[str, ...]
    pieces: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SkillFact:
    """One skill of the render, ``.claude/skills/<dir>/SKILL.md``.

    Attributes:
        name: The skill as typed after ``/``.
        description: Its one-line description, or ``""``.
        person_file: In a person's render, the ``users/<name>.yml:<line>`` that
            turned the skill on; ``None`` for a skill of the access level.
        pieces: The names of the instruction pieces placed in the skill
            (a home ``skill:<name>``), in the pieces record's order.
    """

    name: str
    description: str
    person_file: str | None
    pieces: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReaderFact:
    """One reader of an instruction piece, an entry of its row's ``readers``.

    Attributes:
        reader: Who reads it: ``everyone``, ``main`` or ``helper:<agent>``.
        home: The text it is placed into for that reader (``claude-md``,
            ``output-style``, ``helper:<agent>``, ``skill:<name>``).
        position: Where it stands among the pieces of that home.
        read: When that reader reads it: ``always`` or ``on-demand``.
        installed: For a skill reader, whether the skill is installed for this
            login; ``None`` for any other reader, or when the build did not say.
    """

    reader: str
    home: str
    position: int
    read: str
    installed: bool | None = None


@dataclass(frozen=True, slots=True)
class InstructionFact:
    """One instruction piece of the render, a row of its pieces record.

    Attributes:
        name: The piece's name.
        description: Its one-line description, or ``""``.
        body: The text the login's assistant is given; ``""`` when the piece is
            not present for the login.
        readers: Who reads it: each reader with its home, the piece's
            position there and its reading time, in the record's order.
        kind: ``authored`` (prose a person can change) or ``generated``
            (computed from settings).
        safety: Whether it is a safety piece.
        owner: Whose text it is: ``osprey``, ``deployment``, ``app:<app>`` or
            ``person:<user>``.
        present: Whether the piece's condition holds for the login.
        drifted: Whether the deployment's copy is based on an older bundled
            text than the one shipped now.
        condition: The name of the condition the piece is placed under, or
            ``None`` when it is always placed.
        settings: For a generated piece, the settings it is computed from.
        source: An authored piece's text, placeholders unfilled: what a text
            change replaces; ``None`` for a generated piece.
        changed: Whether the deployment's copy of a bundled piece says
            something other than the text it was taken from.
        shown: How the record says the piece is shown: ``text``, ``settings``
            (made from settings, no editor) or ``absent``; ``""`` when unread.
        title: The record's plain label for a piece with no heading of its
            own; ``None`` when it has one.
        only_with: The record's plain "only ..." line of its condition, or
            ``None``.
        absent: The record's plain reason the piece is not here, or ``None``.
        settings_words: The settings it is made from, in the record's words.
    """

    name: str
    description: str
    body: str
    readers: tuple[ReaderFact, ...] = ()
    kind: str = ""
    safety: bool = False
    owner: str = ""
    present: bool = True
    drifted: bool = False
    condition: str | None = None
    settings: tuple[str, ...] = ()
    source: str | None = None
    changed: bool = False
    shown: str = ""
    title: str | None = None
    only_with: str | None = None
    absent: str | None = None
    settings_words: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RenderFacts:
    """Everything the settings page reads from one render.

    Attributes:
        render_dir: The render read.
        config: The rendered ``config.yml``, frozen (mappings read-only, lists
            as tuples); empty when unreadable.
        sources: The render's sources record, or ``None`` when absent or
            unreadable.
        limits: The limits policy and database.
        channels: The channel database.
        approval_tools: The tool ids whose ``PreToolUse`` rule carries the
            approval hook, in rule order.
        governed_tools: The tools that follow the write switch
            (``hook_config.json`` ``governed_tools``).
        helpers: The helper agents, sorted by name.
        skills: The skills, sorted by name.
        instructions: Every instruction piece of the pieces record, present for
            the login or not, in the record's order.
        watchdogs_off: Each watchdog the profile declares and the render ships
            switched off -> the source of the profile's ``watchdogs:`` block,
            from the sources record; empty when there is none or the record is
            unreadable.
        unreadable: Render-relative names of the files that were missing or
            could not be read, sorted.
    """

    render_dir: Path
    config: Mapping[str, Any]
    sources: SettingsSources | None
    limits: LimitsFacts
    channels: ChannelDatabase
    approval_tools: tuple[str, ...]
    governed_tools: tuple[str, ...]
    helpers: tuple[HelperFact, ...]
    skills: tuple[SkillFact, ...]
    instructions: tuple[InstructionFact, ...]
    watchdogs_off: Mapping[str, str]
    unreadable: tuple[str, ...]


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(item) for item in value)
    return value


def lookup(config: Mapping[str, Any], path: Sequence[str]) -> Any:
    """The value at *path* in *config*, or ``None`` where a step is missing."""
    node: Any = config
    for part in path:
        if not isinstance(node, Mapping):
            return None
        node = node.get(part)
    return node


def _read_json(path: Path) -> Any:
    """The parsed JSON at *path*; raises ``OSError`` or ``ValueError``."""
    return json.loads(path.read_text(encoding="utf-8"))


def _string_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))


class _Reading:
    """One read of one render; collects the files that could not be read."""

    def __init__(self, render_dir: Path, login: str | None = None) -> None:
        self.render_dir = render_dir
        self.login = login or None
        self.unreadable: set[str] = set()

    def missing(self, relative: str) -> None:
        self.unreadable.add(relative)

    # ── config.yml ─────────────────────────────────────────────────────────

    def config(self) -> dict[str, Any]:
        from osprey.interfaces.web_terminal.config_view import UNREADABLE, rendered_config

        config = rendered_config(self.render_dir / CONFIG_FILE)
        if config is UNREADABLE or not isinstance(config, dict):
            self.missing(CONFIG_FILE)
            return {}
        return config

    # ── limits ─────────────────────────────────────────────────────────────

    def limits(self, config: dict[str, Any]) -> LimitsFacts:
        from osprey.write_authorization import ApprovalRefused, load_limits
        from osprey_connectors.control_system import LimitsValidator, mapping_config_lookup

        policy = lookup(config, _LIMITS_CHECKING)
        policy = policy if isinstance(policy, Mapping) else {}
        mode = policy.get("mode")
        config_path = self.render_dir / CONFIG_FILE

        def facts(state: LimitsState, entries: tuple[LimitEntry, ...] = ()) -> LimitsFacts:
            return LimitsFacts(
                state=state,
                enabled=policy.get("enabled") is True,
                mode=mode if isinstance(mode, str) else None,
                entries=entries,
            )

        configured = LimitsValidator.configured_database_path(
            config_lookup=mapping_config_lookup(config), config_path=str(config_path)
        )
        if configured is None:
            return facts("not_configured")
        try:
            database = load_limits(config, config_path)
        except ApprovalRefused:
            self.missing(self._relative(Path(configured)))
            return facts("unreadable")
        entries = tuple(
            LimitEntry(
                address=address,
                min_value=limit.min_value,
                max_value=limit.max_value,
                max_step=limit.max_step,
                writable=limit.writable,
            )
            for address, limit in sorted(database.items())
        )
        return facts("loaded", entries)

    def _relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.render_dir.resolve()).as_posix()
        except ValueError:
            return path.name

    # ── channel database ───────────────────────────────────────────────────

    def channels(self, config: dict[str, Any]) -> ChannelDatabase:
        from osprey.channel_roster import registered_channels

        # The roster resolves the facility file against the render it is told
        # it belongs to; this is the render read, whatever the process runs in.
        roster = registered_channels({**config, "config_dir": str(self.render_dir)})
        absence = None if roster.absence is None else roster.absence.reason.value
        channels = tuple(
            ChannelFact(
                address=record.address,
                unit=record.unit,
                description=record.description,
                direction=record.direction,
            )
            for record in roster.records
        )
        return ChannelDatabase(listable=bool(channels), channels=channels, absence=absence)

    # ── approval and governed tools ────────────────────────────────────────

    def approval_tools(self) -> tuple[str, ...]:
        try:
            settings = _read_json(self.render_dir / SETTINGS_FILE)
            rules = settings["hooks"]["PreToolUse"]
        except (OSError, ValueError, KeyError, TypeError):
            self.missing(SETTINGS_FILE)
            return ()
        found: list[str] = []
        for rule in rules if isinstance(rules, list) else ():
            if not isinstance(rule, Mapping):
                continue
            matcher = rule.get("matcher")
            approved = any(
                isinstance(hook, Mapping)
                and isinstance(hook.get("command"), str)
                and _APPROVAL_HOOK.search(hook["command"]) is not None
                for hook in rule.get("hooks") or ()
            )
            if isinstance(matcher, str) and matcher not in found and approved:
                found.append(matcher)
        return tuple(found)

    def governed_tools(self) -> tuple[str, ...]:
        try:
            document = _read_json(self.render_dir / HOOK_CONFIG_FILE)
        except (OSError, ValueError):
            self.missing(HOOK_CONFIG_FILE)
            return ()
        if not isinstance(document, Mapping):
            self.missing(HOOK_CONFIG_FILE)
            return ()
        return _string_tuple(document.get("governed_tools"))

    # ── helpers, skills, instructions ──────────────────────────────────────

    def _markdown(self, directory: str) -> list[tuple[Path, dict[str, Any], str]]:
        from osprey.interfaces.web_terminal.slash_commands import _split_frontmatter

        root = self.render_dir / directory
        if not root.is_dir():
            return []
        found = []
        for path in sorted(root.glob("*.md")):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                self.missing(f"{directory}/{path.name}")
                continue
            frontmatter, body = _split_frontmatter(text)
            found.append((path, frontmatter, body))
        return found

    def helpers(self, instructions: Sequence[InstructionFact] = ()) -> tuple[HelperFact, ...]:
        from osprey.interfaces.web_terminal.slash_commands import _description

        helpers = []
        for path, frontmatter, body in self._markdown(AGENTS_DIR):
            name = frontmatter.get("name")
            tools = frontmatter.get("tools")
            if isinstance(tools, str):
                granted = tuple(tool.strip() for tool in tools.split(",") if tool.strip())
            else:
                granted = _string_tuple(tools)
            named = name if isinstance(name, str) and name.strip() else path.stem
            helpers.append(
                HelperFact(
                    name=named,
                    # The helper's own one line, the one its roster entry opens on.
                    description=_description({"description": frontmatter.get("description")}, body),
                    tools=granted,
                    pieces=_placed(instructions, f"helper:{named}"),
                )
            )
        return tuple(sorted(helpers, key=lambda helper: helper.name))

    def skills(
        self, sources: SettingsSources | None, instructions: Sequence[InstructionFact] = ()
    ) -> tuple[SkillFact, ...]:
        from osprey.interfaces.web_terminal.slash_commands import list_skills

        # A person file spells a skill by name or by the deployment's own
        # ``skills/<name>`` path; either renders as ``.claude/skills/<name>``.
        added = {
            PurePosixPath(entry).name: source
            for entry, source in (sources.person_skills if sources is not None else {}).items()
        }
        skills = (
            SkillFact(
                name=skill.name,
                description=skill.description,
                person_file=added.get(skill.name),
                pieces=_placed(instructions, f"skill:{skill.name}"),
            )
            for skill in list_skills(self.render_dir / SKILLS_DIR)
        )
        return tuple(sorted(skills, key=lambda skill: skill.name))

    def _own_text(self) -> str | None:
        """The signed-in login's own text, from its file; the record holds none of it."""
        from osprey.cli.templates.claude_code import _FRONTMATTER
        from osprey.cli.templates.person_text import person_text_file

        if not self.login:
            return None
        path = person_text_file(self.render_dir, self.login)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            self.missing(str(path.relative_to(self.render_dir)))
            return None
        return _FRONTMATTER.sub("", text, count=1)

    def instructions(self) -> tuple[InstructionFact, ...]:
        from osprey.cli.build_persistence import PIECES_RECORD_FILENAME, read_pieces_record
        from osprey.cli.profile_conventions import _first_line
        from osprey.cli.templates.person_text import shown_to

        record = read_pieces_record(self.render_dir)
        if record is None:
            if (self.render_dir / PIECES_RECORD_FILENAME).exists():
                self.missing(PIECES_RECORD_FILENAME)
            return ()
        rows = record.get("pieces")
        found = []
        for row in rows if isinstance(rows, list) else ():
            if not isinstance(row, Mapping):
                continue
            name, described, body = row.get("name"), row.get("description"), row.get("body")
            if not isinstance(name, str) or not isinstance(body, str):
                continue
            owner = _text(row.get("owner"))
            if not shown_to(owner, self.login):
                continue
            source, based_on = row.get("source"), row.get("based_on")
            if owner.startswith("person:"):
                source = self._own_text()
                body = source if source is not None and row.get("present") is True else ""
                described = _first_line(source or "")
            condition = row.get("condition")
            found.append(
                InstructionFact(
                    name=name,
                    description=" ".join(described.split()) if isinstance(described, str) else "",
                    body=body,
                    readers=_reader_facts(row.get("readers")),
                    kind=_text(row.get("kind")),
                    safety=row.get("safety") is True,
                    owner=_text(row.get("owner")),
                    present=row.get("present") is True,
                    drifted=row.get("drifted") is True,
                    condition=condition if isinstance(condition, str) and condition else None,
                    settings=_string_tuple(row.get("settings")),
                    source=source if isinstance(source, str) else None,
                    changed=isinstance(based_on, str) and based_on != row.get("source_hash"),
                    shown=_text(row.get("shown")),
                    title=_text(row.get("title")) or None,
                    only_with=_text(row.get("only_with")) or None,
                    absent=_text(row.get("absent")) or None,
                    settings_words=_string_tuple(row.get("settings_words")),
                )
            )
        return tuple(found)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _reader_facts(value: Any) -> tuple[ReaderFact, ...]:
    """The well-formed entries of a row's ``readers``, in order."""
    found = []
    for entry in value if isinstance(value, list) else ():
        if not isinstance(entry, Mapping):
            continue
        reader, home, position = entry.get("reader"), entry.get("home"), entry.get("position")
        if isinstance(reader, str) and isinstance(home, str) and type(position) is int:
            installed = entry.get("installed")
            found.append(
                ReaderFact(
                    reader,
                    home,
                    position,
                    _text(entry.get("read")),
                    installed if isinstance(installed, bool) else None,
                )
            )
    return tuple(found)


def _placed(instructions: Sequence[InstructionFact], home: str) -> tuple[str, ...]:
    """The names of the pieces placed at *home*, in the order they stand there."""
    placed = [
        (reader.position, piece.name)
        for piece in instructions
        for reader in piece.readers
        if reader.home == home
    ]
    return tuple(name for _, name in sorted(placed))


def read_render(render_dir: Path, login: str | None = None) -> RenderFacts:
    """Read the render at *render_dir* into :class:`RenderFacts`.

    Args:
        render_dir: The render root: the directory holding ``config.yml`` and
            ``.claude/``.
        login: The signed-in login. Of the people's own texts the render
            holds, only this login's is read; with no login, none.

    Returns:
        The render's facts, read now.
    """
    reading = _Reading(Path(render_dir), login)
    config = reading.config()
    sources = read_settings_sources(reading.render_dir)
    if sources is None:
        from osprey.settings_sources import SETTINGS_SOURCES_FILENAME

        reading.missing(SETTINGS_SOURCES_FILENAME)
    instructions = reading.instructions()
    return RenderFacts(
        render_dir=reading.render_dir,
        config=_freeze(config),
        sources=sources,
        limits=reading.limits(config),
        channels=reading.channels(config),
        approval_tools=reading.approval_tools(),
        governed_tools=reading.governed_tools(),
        helpers=reading.helpers(instructions),
        skills=reading.skills(sources, instructions),
        instructions=instructions,
        watchdogs_off=sources.watchdogs_off if sources is not None else MappingProxyType({}),
        unreadable=tuple(sorted(reading.unreadable)),
    )


# ── what the change judge needs of one login ───────────────────────────────


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _short(tool: str) -> str:
    """The bare action name of a tool id: ``mcp__<server>__<tool>`` reads ``<tool>``."""
    return tool.rsplit("__", 1)[-1] if tool.startswith("mcp__") else tool


def _turn_state_hook(render_dir: Path) -> bool:
    """Whether any hook rule of the render's agent settings runs the turn-state hook."""
    try:
        hooks = _read_json(render_dir / SETTINGS_FILE)["hooks"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if not isinstance(hooks, Mapping):
        return False
    for rules in hooks.values():
        for rule in rules if isinstance(rules, list) else ():
            for hook in (rule.get("hooks") or ()) if isinstance(rule, Mapping) else ():
                command = hook.get("command") if isinstance(hook, Mapping) else None
                if isinstance(command, str) and _TURN_STATE_HOOK.search(command):
                    return True
    return False


def _login_card(config: Mapping[str, Any], login: str) -> tuple[bool, bool, bool]:
    """``(on roster, shared, decided at sign-in)`` of *login*'s card in the render's roster."""
    from osprey.deployment.web_terminals.roster import (
        authored_people,
        entry_is_shared,
        sign_in_decides_tier,
    )

    subtree = _thaw(lookup(config, _WEB_TERMINALS))
    if not isinstance(subtree, dict):
        return False, False, False
    shared_logins = subtree.get("shared")
    if isinstance(shared_logins, list) and login in shared_logins:
        return True, True, False
    for entry in authored_people(subtree):
        name = entry.get("name") if isinstance(entry, Mapping) else entry
        if name != login:
            continue
        try:
            shared = isinstance(entry, Mapping) and entry_is_shared(dict(entry))
        except ValueError:
            # A card whose access cannot be read is not one person's own.
            shared = True
        return True, shared, sign_in_decides_tier(entry, subtree)
    return False, False, False


def _setup_door(config: Mapping[str, Any]) -> bool:
    from osprey.cli.profile_conventions import is_setup_patch_capable
    from osprey.deployment.web_terminals.roster import render_capability_document

    return is_setup_patch_capable(render_capability_document(_thaw(config)))


def _limits_mode_keys(config: Mapping[str, Any]) -> tuple[str, ...]:
    """The per-connector keys of the render that set a limits mode, sorted."""
    connectors = lookup(config, _CONNECTORS)
    if not isinstance(connectors, Mapping):
        return ()
    found = []
    for kind, block in connectors.items():
        if lookup(block, (*_LIMITS_CHECKING[1:], "mode")) is not None:
            found.append(".".join((*_CONNECTORS, str(kind), *_LIMITS_CHECKING[1:], "mode")))
    return tuple(sorted(found))


def change_facts(facts: RenderFacts, login: str, environ: Mapping[str, str]) -> ChangeFacts:
    """What the change judge needs of *login*, from its render's *facts*.

    Args:
        facts: The requesting login's render, as :func:`read_render` read it.
        login: The requesting login.
        environ: The terminal's environment, whose admin list
            (:data:`osprey.settings_changes.store.ADMINS_ENV`) names the
            deployment's admins.

    Returns:
        The facts :func:`osprey.settings_changes.judge.judge_change` reads.
    """
    from osprey.settings_changes.store import admins_from

    on_roster, shared, sign_in = _login_card(facts.config, login)
    added = {
        PurePosixPath(entry).name
        for entry in (facts.sources.person_skills if facts.sources is not None else {})
    }
    watchdogs = facts.config.get("watchdogs")
    return ChangeFacts(
        config=facts.config,
        sources=facts.sources.keys if facts.sources is not None else MappingProxyType({}),
        skills=frozenset(skill.name for skill in facts.skills),
        person_skills=frozenset(added)
        | frozenset(skill.name for skill in facts.skills if skill.person_file),
        served_tools=frozenset(_short(tool) for tool in facts.approval_tools),
        governed_tools=frozenset(_short(tool) for tool in facts.governed_tools),
        watchdogs_on=frozenset(watchdogs) if isinstance(watchdogs, Mapping) else frozenset(),
        watchdogs_off=frozenset(facts.watchdogs_off),
        turn_state_hook=_turn_state_hook(facts.render_dir),
        on_roster=on_roster,
        shared_login=shared,
        sign_in_decides_level=sign_in,
        setup_door=_setup_door(facts.config),
        limits_mode_keys=_limits_mode_keys(facts.config),
        admins=admins_from(environ),
        pieces=MappingProxyType(
            {
                piece.name: PieceFact(
                    kind=piece.kind,
                    owner=piece.owner,
                    safety=piece.safety,
                    settings=piece.settings,
                )
                for piece in facts.instructions
            }
        ),
    )
