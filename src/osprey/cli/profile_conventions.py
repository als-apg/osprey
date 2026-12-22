"""Profile-directory conventions — the canonical profile → project mapping.

A build profile is the source of truth for the project it builds, so every
artifact class it can carry has exactly one channel into the project. This
module is that channel table, plus the validation that keeps it honest:

* :data:`CONVENTION_DIRS` — the mapping itself (``skills/`` → ``.claude/skills/``
  and friends), including ``project/``, the verbatim path mirror that exists as
  an escape hatch for anything without a dedicated channel.
* :func:`validate_convention_sources` — up-front source validation, so a
  misshapen convention directory fails with an actionable message before the
  build writes anything.
* :func:`reserved_path_channel` — build-owned destinations the ``project/``
  mirror may not write, each naming the channel that *does* own them. These
  enforce pipeline coherence (exactly one writer per artifact), not sandboxing:
  the profile is operator-trusted.
* :func:`facility_mirror_violation` — the ``profile-invalid`` stop for a
  ``project/`` mirror file at a path the facility build writes
  (:data:`RESERVED_MIRROR_PATTERNS`).
* :func:`is_reserved_write` and :func:`is_protected_key` — the *protected set*:
  the paths and config keys a running agent may not rewrite, consulted by every
  framework writer. A separate question from the reservations above, which ask
  which build channel owns a path (see :func:`is_reserved_write`).
* :func:`is_setup_patch_capable` — the posture read shared by every gate that
  has to know whether a rendered render can still reach the setup tool.
* :func:`plan_convention_copies` — the pure source → destination plan a build
  carries out.
* :func:`ownership_name` — the destination → ``scaffold.user_owned`` name rule,
  shared by the build that registers ownership and the render that honors it.

Everything here is pure: it reads the profile tree and returns plans, names, or
errors. Nothing writes into a project.
"""

from __future__ import annotations

import posixpath
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from osprey.repo_layout import (
    RootEntry,
    Zone,
    convention_rows,
    display_path,
    non_convention_source_rows,
    paths,
    render_path,
    retired_paths,
    rows_in_zone,
    top_level_names,
    zoned_rows,
)
from osprey.repo_layout import (
    entry as root_entry,
)
from osprey.settings_registry import key_path_matches, registry

# Free at module level: ``osprey_connectors.logger`` above already pulls
# ``osprey_connectors.config`` into this module's import closure, so naming it
# here adds no load time to the CLI's lazy-command budget.
from osprey.utils.workspace import STATE_DIR_NAME
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.logger import get_logger
from osprey_connectors.workspace import BUILD_DIR_NAME
from osprey_facility import source_tree

if TYPE_CHECKING:
    from osprey_facility.errors import FacilityBuildError
    from osprey_facility.roots import FacilityRoots

logger = get_logger("build")


class EntryShape(Enum):
    """How a convention directory's entries map into the project.

    Attributes:
        MARKDOWN: Individual markdown artifacts, copied file by file (nested
            subdirectories are preserved — Claude Code namespaces commands that
            way). Anything that is not a ``.md`` file is rejected up front.
        FILE: Individual files copied file by file, with no extension
            constraint — the artifact class is defined by its destination, not
            by a markup format. Hooks are executable ``.py`` scripts named by
            filename in ``settings.json``, so the name a hook is known by
            includes its suffix.
        DIRECTORY: One whole directory per named thing (a skill, an MCP server,
            a service, a web-terminal user), copied as a unit so the artifact's
            own shape — not this module — decides what belongs in it.
        MIRROR: A verbatim path mirror onto the project root.
    """

    MARKDOWN = "markdown"
    FILE = "file"
    DIRECTORY = "directory"
    MIRROR = "mirror"


@dataclass(frozen=True)
class ConventionDir:
    """One row of the profile → project mapping table.

    Three names stand for the row, and each use takes the one that matches what
    it means. :attr:`key` is its identity: profile list prefixes, ``exclude:``
    fields, artifact and ownership names, copy categories, lookups, and hash
    labels. :attr:`source` is its location, joined to the profile root to read
    it. A message that names a file on disk spells it with
    :func:`osprey.repo_layout.display_path`. The key never changes when the
    entry moves; the location and the display follow it.

    Attributes:
        key: The convention's identity, the ``key`` of its deployment-root row.
        source: Directory at the profile root, relative to it: the row's path.
        destination: Project-relative destination prefix; empty for the
            ``project/`` mirror, which lands on the project root itself.
        shape: How entries below ``source`` map into ``destination``.
        entry_noun: What one entry *is*, for error messages ("skill", "service").
        description: Human-readable purpose, for docs and error messages: the
            row's :attr:`~osprey.repo_layout.RootEntry.purpose`.
        per_user: Entries are web-terminal users resolved from the build's
            roster rather than free-form names, so the build seeds missing ones
            and skips departed ones (see :func:`partition_context_users`).
        list_field: The profile list field that selects this directory's
            entries, or ``None``. An entry of a directory that has one renders
            only where the render's resolved list names it by its key-prefixed
            name (``skills/beam-check``, ``output-styles/terse``); a bare entry in
            the same list always means a library artifact. A hook is the one
            exception: a list names ``hooks/<file>`` only to replace an OSPREY
            hook, and any other hook file renders wherever a
            ``claude_code.hooks`` declaration wiring it is in force (see
            :func:`render_convention_selections`). Every other directory copies
            wholesale into every render.
        pieces: Entries are instruction pieces the build reads where they
            are, so none is copied into a render; :attr:`destination` is then
            where a render of an earlier release held them, which the regen
            clears.
    """

    key: str
    source: str
    destination: str
    shape: EntryShape
    entry_noun: str
    description: str
    per_user: bool = False
    list_field: str | None = None
    pieces: bool = False


@dataclass(frozen=True)
class _ConventionRender:
    """How the build renders one convention: every attribute its row does not carry."""

    destination: str
    shape: EntryShape
    entry_noun: str
    per_user: bool = False
    list_field: str | None = None
    pieces: bool = False


#: The render attributes of each convention, keyed by the convention's key.
#: Where a convention sits, what it is for and the order of the table are its
#: deployment-root row's (:func:`osprey.repo_layout.convention_rows`); this
#: mapping says only how the build renders it.
_CONVENTION_RENDER: dict[str, _ConventionRender] = {
    "rules": _ConventionRender(".claude/rules", EntryShape.MARKDOWN, "rule", pieces=True),
    "skills": _ConventionRender(
        ".claude/skills", EntryShape.DIRECTORY, "skill", list_field="skills"
    ),
    "agents": _ConventionRender(
        ".claude/agents", EntryShape.MARKDOWN, "agent", list_field="agents"
    ),
    "commands": _ConventionRender(".claude/commands", EntryShape.MARKDOWN, "command"),
    "output-styles": _ConventionRender(
        ".claude/output-styles", EntryShape.MARKDOWN, "output style", list_field="output_styles"
    ),
    "hooks": _ConventionRender(".claude/hooks", EntryShape.FILE, "hook", list_field="hooks"),
    "web-terminal-context": _ConventionRender(
        "docker/web-terminal-context", EntryShape.DIRECTORY, "web-terminal user", per_user=True
    ),
    "mcp_servers": _ConventionRender("_mcp_servers", EntryShape.DIRECTORY, "MCP server"),
    "services": _ConventionRender("services", EntryShape.DIRECTORY, "service"),
    "project": _ConventionRender("", EntryShape.MIRROR, "file"),
}


def _convention_dirs(
    rows: Iterable[RootEntry], render: Mapping[str, _ConventionRender]
) -> tuple[ConventionDir, ...]:
    """The convention table: one entry per convention row, in row order.

    Raises:
        ValueError: A key is a convention row with no render attributes, or has
            render attributes and no convention row.
    """
    rows = tuple(rows)
    declared = {row.key for row in rows}
    unrendered = sorted(declared - set(render))
    undeclared = sorted(set(render) - declared)
    if unrendered or undeclared:
        raise ValueError(
            "the convention rows and their render attributes disagree: "
            f"rows without render attributes {unrendered}, "
            f"render attributes without a row {undeclared}"
        )
    return tuple(
        ConventionDir(
            key=row.key,
            source=row.path,
            destination=render[row.key].destination,
            shape=render[row.key].shape,
            entry_noun=render[row.key].entry_noun,
            description=row.purpose,
            per_user=render[row.key].per_user,
            list_field=render[row.key].list_field,
            pieces=render[row.key].pieces,
        )
        for row in rows
    )


#: The profile -> project mapping, one entry per convention row of the
#: deployment root, in declaration order.
CONVENTION_DIRS: tuple[ConventionDir, ...] = _convention_dirs(convention_rows(), _CONVENTION_RENDER)

_BY_KEY: dict[str, ConventionDir] = {c.key: c for c in CONVENTION_DIRS}

_PER_USER_CONVENTION: ConventionDir = next(c for c in CONVENTION_DIRS if c.per_user)

#: The key of the convention holding one subdirectory of context per
#: web-terminal user. Public because ``osprey init`` seeds those subdirectories
#: from the roster and must name the same convention this table maps; its
#: location is :func:`convention_source` of this key.
PER_USER_CONTEXT_DIRNAME: str = _PER_USER_CONVENTION.key

#: The one loose file the per-user convention directory accepts: the shared
#: base text every web-terminal login reads. It replaces the body of the
#: bundled instruction piece :data:`WEB_TERMINAL_BASE_PIECE` for every login at
#: once. Public because ``osprey init`` materializes it and the piece loader
#: reads it, and both must spell the same filename.
CONTEXT_BASELINE_FILENAME: str = "base.md"

#: The file in a person's context directory holding that person's own text,
#: built into their own render as the piece ``person-<user>``.
PERSON_TEXT_FILENAME: str = "extra.md"

#: The bundled instruction piece whose body a deployment's
#: ``agent/context/base.md`` replaces: the text every web-terminal login reads.
WEB_TERMINAL_BASE_PIECE: str = "web-terminal-base"

#: The rule earlier seeds wrote each web-terminal user's context to, relative
#: to the project the agent runs in. That text is built into ``CLAUDE.md`` now
#: and seeding removes this file from running containers; it stays reserved, so
#: a profile rule of the same name is refused at build.
CONTEXT_RULE_PATH: str = ".claude/rules/web-terminal-context.md"


def context_baseline_slot(root: Path) -> Path:
    """The baseline slot inside a per-user context directory.

    Args:
        root: A per-user context directory — a profile's
            ``agent/context/``, the framework's template copy of it, or
            an app bundle's.

    Returns:
        The path of the shared baseline in that directory, whether or not a
        file is there.

    Four sites act on this one slot — the validator that accepts it as the
    convention's only loose file, the piece loader that reads it, ``osprey
    init`` that seeds it, and the bundle/framework lookup that picks the text
    to seed it from. They all spell it here, so a slot the validator accepts
    is exactly the slot the build reads and ``osprey init`` writes.
    """
    return root / CONTEXT_BASELINE_FILENAME


#: Every convention's key, in table order.
CONVENTION_SOURCES: tuple[str, ...] = tuple(c.key for c in CONVENTION_DIRS)

#: The keys of the conventions whose entries a render selects by name, keyed by
#: the profile list field that selects them (``output_styles`` →
#: ``output-styles``). One list carries both spellings: a bare entry names a
#: library artifact, a key-prefixed one the profile's own.
SELECTED_CONVENTION_SOURCES: dict[str, str] = {
    c.list_field: c.key for c in CONVENTION_DIRS if c.list_field is not None
}

#: The key of the verbatim mirror convention; its location is
#: :func:`convention_source` of this key.
PROJECT_MIRROR_DIR = "project"


def convention_source(key: str) -> str:
    """Where the convention *key* sits, relative to the profile root.

    Raises:
        KeyError: No convention has that key.
    """
    return _BY_KEY[key].source


#: The disposable output zone. Every ``osprey build`` wipes and re-renders it,
#: so nothing durable may live there. Spelled here under this module's own name
#: — the repo root it judges is the directory the zone sits in — but ALIASED to
#: :data:`osprey_connectors.workspace.BUILD_DIR_NAME` rather than restated. Three
#: modules named this directory with three independent string literals, which
#: is three chances for the zone layout to disagree with itself; there is now
#: one literal and two names for it.
BUILD_OUTPUT_DIR = BUILD_DIR_NAME

#: File name the resolved trigger config gets at the profile root, and the value
#: ``osprey init`` writes to the emitted ``dispatch.triggers`` key. One name so
#: the copy target and the emitted key cannot drift apart.
PROFILE_TRIGGERS_FILENAME = root_entry("triggers.yml").path

#: The durable state zone (``var/agent_data`` and the record's directories) — git-ignored,
#: never rendered, and never wiped by a build. Aliased for the same reason.
STATE_DIR = STATE_DIR_NAME

#: The deployment repo's own root ``.dockerignore``: the repo files it names
#: are kept out of the deployment's images when the build stages them.
REPO_DOCKERIGNORE_FILENAME = root_entry(".dockerignore").path

# The zone tables below are views of the deployment-root rows
# (:mod:`osprey.repo_layout`): a root entry is added, moved or retired there,
# never here. Each names what an entry occupies at the root — the first segment
# of its live path, and each retired path as declared — because the unknown-entry
# warning judges top-level names.

#: SOURCE zone, conventions aside: tracked, user-edited. ``profile.yml`` plus
#: the material it names, and the files a deployment's scaffolding verbs emit
#: into the root (the CI pair and the systemd boot unit). Those are OSPREY's own
#: output, so a build that flagged them would be warning about a file OSPREY
#: told the operator to create. A retired location of a source entry is still
#: read as that entry, so it is listed too.
_SOURCE_ZONE_ENTRIES: frozenset[str] = frozenset(
    (*top_level_names(non_convention_source_rows()), *retired_paths(non_convention_source_rows()))
)

#: SECRETS zone: git-ignored, durable. Dot-prefixed, so already exempt from the
#: warning — listed anyway so this table reads as the whole layout rather than
#: leaving one zone to the dotfile exemption by coincidence.
_SECRETS_ZONE_ENTRIES: frozenset[str] = frozenset(paths(rows_in_zone(Zone.SECRETS)))

#: OUTPUT and STATE zones: git-ignored and generated. Both sit at the repo root
#: the profile is read from, so the warning must not read them as typos of a
#: convention directory — a build would otherwise flag its own output.
_GENERATED_ZONE_ENTRIES: frozenset[str] = frozenset(paths(rows_in_zone(Zone.GENERATED)))

#: The repo's own Claude Code files, for whoever edits the deployment repo:
#: tracked or host-local, never rendered, and never in a container image. An
#: image's agent runs one directory below the repo root, and Claude Code reads
#: ``CLAUDE.md`` from every ancestor of its working directory; the render's own
#: copies live under ``build/``.
REPO_CLAUDE_CODE_ENTRIES: frozenset[str] = frozenset(paths(rows_in_zone(Zone.CLAUDE_CODE)))

#: Repo-root entries that are neither convention directories nor typos — the
#: four-zone layout in full, the repo's own Claude Code files, and every
#: convention source, by the name each occupies at the root. The repo root *is*
#: the profile root, so a deployment's own generated zones and its developer
#: files are entries this module has to recognize rather than warn about.
KNOWN_ROOT_ENTRIES: frozenset[str] = frozenset(
    (*top_level_names(zoned_rows()), *retired_paths(zoned_rows()))
)

#: Name prefixes exempt from the unknown-root-entry warning. Dot-prefixed
#: entries (``.git/``, ``.DS_Store``) and ``docs/`` are exempt too — a profile
#: is a directory someone keeps in version control and documents.
_ROOT_WARNING_EXEMPT_PREFIXES = ("README", "LICENSE")
_ROOT_WARNING_EXEMPT_NAMES = frozenset({"docs"})


@dataclass(frozen=True)
class ReservedPath:
    """A build-owned project path the ``project/`` mirror may not write.

    Attributes:
        path: Project-relative posix path.
        channel: The profile channel that *does* own it, phrased for an error
            message ("the profile's ``config:`` block").
    """

    path: str
    channel: str


RESERVED_PROJECT_PATHS: tuple[ReservedPath, ...] = (
    ReservedPath("config.yml", "the profile's `config:` block"),
    ReservedPath(
        ".osprey-manifest.json",
        "the build itself — it stamps the manifest from the resolved profile",
    ),
    ReservedPath(
        "settings-sources.json",
        "the build itself — it records where each rendered `config.yml` key came from",
    ),
    ReservedPath(
        ".claude/settings.json",
        "the profile's `config:` keys (`claude_code.permissions`, `claude_code.hooks`, "
        "`artifacts.hooks`)",
    ),
    ReservedPath(
        ".claude/hooks/hook_config.json",
        "the framework render — it is generated from the enabled `mcp_servers:` and "
        "`config.control_system.write_tools`, and it is the runtime configuration of "
        "the write-safety layer (osprey_writes_check.py reads its `write_tools`)",
    ),
    ReservedPath(".mcp.json", "the profile's `mcp_servers:` block"),
    ReservedPath(".env", "the profile's `.env` file and `env:` keys"),
    ReservedPath(".env.example", "the profile's `.env.example` file and `env:` keys"),
    ReservedPath(
        "CLAUDE.md",
        "the build, from OSPREY's instruction texts placed by what the login enables "
        f"and the files in `{display_path('rules')}/`",
    ),
    ReservedPath(
        CONTEXT_RULE_PATH,
        "web-terminal seeding — it removes this retired file from running containers "
        f"(`{display_path(PER_USER_CONTEXT_DIRNAME, CONTEXT_BASELINE_FILENAME)}` and "
        f"`{display_path(PER_USER_CONTEXT_DIRNAME, '<user>', PERSON_TEXT_FILENAME)}` are "
        "built into CLAUDE.md); give a profile rule another name",
    ),
)

#: The table indexed by path — the exact reservations mapped to the channel
#: that owns each. Public because the declared-hook validator needs the same
#: exact-only view (the prefix rules in :func:`reserved_path_channel` reserve
#: `.claude/hooks/` itself, which is precisely where a declared hook lives).
RESERVED_PATH_CHANNELS: dict[str, str] = {r.path: r.channel for r in RESERVED_PROJECT_PATHS}

#: The reserved paths as a bare set, for the ownership rules that ask only
#: "is this path generated?" and have their own wording for the answer. Derived
#: here, beside the table, so those rules cannot disagree about what the table
#: says: the *exact* entries and nothing else. The prefix rules in
#: :func:`reserved_path_channel` say a ``.claude/`` subtree belongs to its
#: convention directory — which is what makes those artifacts ownable in the
#: first place — so a rule applying them would refuse the whole channel.
RESERVED_EXACT_PATHS: frozenset[str] = frozenset(RESERVED_PATH_CHANNELS)

#: The same exact reservations keyed by their casefolded path, for
#: :func:`is_reserved_write`'s lookup only. Private, and derived rather than
#: authored, because the exported tables above are read verbatim by the
#: ownership rules and the ``project/`` mirror: those consumers compare real
#: path strings and must keep the shipped spelling. Case folding belongs to the
#: *question* "may an agent write here", which has to answer the same for
#: ``.claude/Settings.json`` on a case-insensitive filesystem.
#: Pinned by test_reserved_exact_table_is_unchanged_by_the_pattern_table and
#: test_case_variants_of_an_exact_reservation_are_refused.
_RESERVED_CHANNELS_BY_FOLDED_PATH: dict[str, str] = {
    path.casefold(): channel for path, channel in RESERVED_PATH_CHANNELS.items()
}


@dataclass(frozen=True)
class ReservedPattern:
    """A protected project path matched by shape rather than by exact name.

    Attributes:
        pattern: Project-relative posix glob, written in lower case and
            matched by :func:`fnmatch.fnmatchcase` against a *casefolded* path.
            ``*`` spans path separators, so ``.claude/skills/**`` covers a
            whole subtree. Both sides are casefolded rather than left to
            :func:`fnmatch.fnmatch`'s platform rules, which gets the two
            properties this set needs at once: the answer is the same on every
            host (``fnmatch`` alone would differ between Linux and macOS), and
            it is closed over case on the hosts where it has to be — on a
            case-insensitive filesystem ``.CLAUDE/Skills/x`` opens the very
            file ``.claude/skills/x`` names.
        channel: The channel that *does* write it, phrased for a refusal.
        mirror: Whether the facility build writes the path, which also puts it
            in :data:`RESERVED_MIRROR_PATTERNS`.
        agent_writable: Directories under the pattern, project-relative and in
            lower case, that an agent-side writer may still write. They open
            the agent-side answer only: the pattern, and with it
            :data:`RESERVED_MIRROR_PATTERNS`, is unchanged.
    """

    pattern: str
    channel: str
    mirror: bool = False
    agent_writable: tuple[str, ...] = ()

    def leaves_open(self, folded: str) -> bool:
        """Whether a casefolded, normalized path is in an agent-writable directory.

        Args:
            folded: The project-relative posix path, normalized and casefolded.

        Returns:
            ``True`` for one of :attr:`agent_writable` or anything below it.
        """
        return any(
            folded == directory or folded.startswith(directory + "/")
            for directory in self.agent_writable
        )


#: The profile tree every :data:`RESERVED_MIRROR_PATTERNS` path is authored in,
#: as a message names it.
FACILITY_AUTHORING_ROUTE = f"{display_path('facility')}/"

#: The render's facility tree, relative to the project root: where the build
#: lays the facility down and the runtime reads it. A render path, which does
#: not follow :data:`FACILITY_AUTHORING_ROUTE`.
_RENDER_FACILITY_DIR = render_path("facility")

#: Project paths no agent-side writer may touch, matched by shape. These are
#: whole classes of artifact rather than named files, which is why they cannot
#: live in :data:`RESERVED_PROJECT_PATHS` — that table is the exact set the
#: ownership rules and the ``project/`` mirror validation read, and widening it
#: would refuse the very channels that author these artifacts in the first place.
#:
#: Each entry answers the question "may a running agent rewrite this?", not
#: "which build channel owns it?". The two differ in both directions: an agent
#: may still author ``.claude/agents/`` and ``.claude/commands/`` material even
#: though the mirror may not, and it may not touch a settings overlay the mirror
#: is free to ship.
#:
#: Pinned by test_pattern_reserved_write_names_its_channel and
#: test_unreserved_writes_stay_writable.
RESERVED_PATH_PATTERNS: tuple[ReservedPattern, ...] = (
    ReservedPattern(
        ".claude/hooks/osprey_*.py",
        f"the profile's `{display_path('hooks')}/` convention directory — the `osprey_` hooks are the "
        "write-safety layer itself, and an agent editing one would be disarming the "
        "check that guards its own writes",
    ),
    ReservedPattern(
        ".claude/skills/**",
        f"the profile's `{display_path('skills')}/` convention directory — a skill is instruction text "
        "the agent would otherwise be rewriting for itself",
    ),
    ReservedPattern(
        ".claude/rules/**",
        f"the profile's `{display_path('rules')}/` convention directory — a rule is instruction text "
        "the agent would otherwise be rewriting for itself",
    ),
    ReservedPattern(
        ".claude/settings.local.json",
        "the profile's `config:` keys (`claude_code.permissions`, `claude_code.hooks`) — "
        "a local settings overlay silently widens the permissions the build rendered",
    ),
    ReservedPattern(
        "data/channel_limits.json",
        f"the profile's `{FACILITY_AUTHORING_ROUTE}{source_tree.path('limits')}`, which the "
        "build renders into it — "
        "this is the limits table every setpoint is checked against before it reaches "
        "the control system",
    ),
    ReservedPattern(
        "data/bluesky_devices.yml",
        f"the profile's `{FACILITY_AUTHORING_ROUTE}` tree — this is the device table that "
        "decides "
        "which channels a Bluesky plan may drive",
    ),
    ReservedPattern(
        "facility.json",
        f"the build, from the profile's `{FACILITY_AUTHORING_ROUTE}` tree — this is the facility "
        "file every view and served channel is derived from",
        mirror=True,
    ),
    ReservedPattern(
        f"{_RENDER_FACILITY_DIR}/**",
        f"the profile's `{FACILITY_AUTHORING_ROUTE}` tree — the facility is authored there and the "
        "build derives the facility file from it",
        mirror=True,
        # The knowledge bundle is prose the agent drafts; no view is derived
        # from it.
        agent_writable=(f"{_RENDER_FACILITY_DIR}/knowledge",),
    ),
    ReservedPattern(
        "data/simulator/**",
        f"the build, from the profile's `{FACILITY_AUTHORING_ROUTE}` tree — the simulator view is "
        "derived from the facility file, and a hand copy would be served in its place",
        mirror=True,
    ),
    ReservedPattern(
        "data/pyaml/**",
        f"the build, from the profile's `{FACILITY_AUTHORING_ROUTE}` tree — the pyAML view is derived "
        "from the facility file, and a hand copy would be measured with in its place",
        mirror=True,
    ),
    ReservedPattern(
        "data/facility_facts.json",
        f"the build, from the profile's `{FACILITY_AUTHORING_ROUTE}` tree — the facts view is derived "
        "from the facility file, and a hand copy would be read in its place",
        mirror=True,
    ),
    ReservedPattern(
        "data/facility_facts.md",
        f"the build, from the profile's `{FACILITY_AUTHORING_ROUTE}` tree — the facts page is derived "
        "from the facility file, and a hand copy would be read in its place",
        mirror=True,
    ),
    ReservedPattern(
        "data/channel_finder/**",
        f"the build, from the profile's `{FACILITY_AUTHORING_ROUTE}` tree — the channel-finder indexes "
        "are derived from the facility file, and a hand copy would be searched in their place",
        mirror=True,
    ),
    ReservedPattern(
        "data/graph/**",
        f"the build, from the profile's `{FACILITY_AUTHORING_ROUTE}` tree — the graph view is derived "
        "from the facility file, and a hand copy would be seeded in its place",
        mirror=True,
    ),
    ReservedPattern(
        "data/channel_databases/graph.duckdb",
        f"the build, from the profile's `{FACILITY_AUTHORING_ROUTE}` tree — the graph index is derived "
        "from the facility file, and a hand copy would be searched in its place",
        mirror=True,
    ),
)


#: Project paths the facility build writes from the profile's ``facility/``
#: tree, as globs matched like :class:`ReservedPattern` (``*`` spans path
#: separators, both sides casefolded). A ``project/`` mirror file at one of them
#: stops the build with a ``profile-invalid`` line
#: (:func:`facility_mirror_violation`) ahead of profile validation, so
#: :func:`_mirror_violations` leaves them out and the gathered profile errors
#: never repeat that stop. The simulator view under ``data/simulator/``, the
#: pyAML view under ``data/pyaml/``, the facts view at ``data/facility_facts.json`` and ``data/facility_facts.md``, the
#: channel-finder index views under ``data/channel_finder/``, the graph view
#: under ``data/graph/`` and the graph index at
#: ``data/channel_databases/graph.duckdb`` are written by the build from the
#: same tree.
RESERVED_MIRROR_PATTERNS: tuple[str, ...] = tuple(
    reserved.pattern for reserved in RESERVED_PATH_PATTERNS if reserved.mirror
)


#: Config keys no agent-side writer may set, keyed by the file that carries
#: them. A key belongs here when it does any of the following: gates writes,
#: approval, or limits; anchors a filesystem path the safety layers derive their
#: allow and deny areas from; is rendered into ``.claude/settings.json`` or
#: ``.mcp.json``, where it becomes the agent's own permission surface; or
#: decides who gets a shell or the deployment-editing surfaces of the web
#: terminal.
#:
#: A pattern is a dotted key path in which a ``*`` segment stands for exactly
#: one level, and a trailing ``*`` covers the family prefix itself along with
#: everything below it — see :func:`is_protected_key` for the full rule.
#:
#: The ``config.yml`` patterns are read from the settings registry: each
#: ``setting_families`` entry of the config-key manifest with
#: ``agent_may_change: false`` contributes its globs (and its
#: ``protects_unlisted`` paths), so the reason a key is closed to the agent is
#: written once, beside the family it belongs to. A protected glob ends in
#: ``.*`` — descent-safe, so a writer cannot plant a *block* where a scalar goes
#: and have the flatten lose the subtree past the gate — except an exact glob on
#: a ``runtime_write`` key, which stays bare because the runtime writes beneath
#: that path. The ``.mcp.json`` patterns name the server launch lines the
#: rendered MCP config hands the agent, and are not settings of the registry.
PROTECTED_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "config.yml": registry().agent_protected_patterns(),
    ".mcp.json": (
        "mcpServers.*.command",
        "mcpServers.*.args",
        "mcpServers.*.env.*",
    ),
}

#: Exact keys a family pattern in :data:`PROTECTED_CONFIG_KEYS` covers but that
#: do not belong in the protected set; an entry can only ever subtract.
#:
#: The ``config.yml`` exemptions are read from the settings registry: a key of
#: an ``agent_may_change: true`` family that a protected glob covers directly,
#: plus each family's ``exempts_unlisted`` paths. The manifest records why each
#: one changes nothing the agent may do.
#:
#: Keys are segment tuples, not dotted strings, for the same reason everything
#: else in this module is (see :func:`is_protected_key_path`), and membership is
#: exact: no wildcards, no prefixes, no ancestor rule. That asymmetry is
#: deliberate. A typo in a *pattern* can only over-protect, which is safe; a
#: typo in an exemption that behaved like a pattern could un-protect a whole
#: family, so an exemption is allowed to name one key and nothing else. In
#: particular, exempting ``("hooks", "debug")`` does not exempt ``("hooks",)``:
#: replacing the whole block still rewrites the wiring, so it stays protected.
#:
#: Pinned in both directions by test_profile_conventions.py.
PROTECTED_KEY_EXEMPTIONS: dict[str, frozenset[tuple[str, ...]]] = {
    "config.yml": registry().agent_exemptions(),
}


@dataclass(frozen=True)
class ConventionCopy:
    """One planned copy from a profile convention directory into a project.

    Attributes:
        category: The key of the convention the copy came from.
        source: Absolute path in the profile.
        destination: Project-relative posix destination path.
        is_directory: True when the whole directory is copied as a unit.
    """

    category: str
    source: Path
    destination: str
    is_directory: bool


def convention_for(key: str) -> ConventionDir | None:
    """Return the convention row whose key is *key*, if any."""
    return _BY_KEY.get(key)


def destination_for(source_rel: str | PurePosixPath) -> str:
    """Map a convention entry, named by its key and its path inside, to its project destination.

    Args:
        source_rel: The convention's key followed by the entry's path inside
            the convention, e.g. ``rules/safety.md`` or
            ``project/docs/runbook.md``.

    Returns:
        The project-relative posix destination (empty string for the
        ``project/`` mirror root itself).

    Raises:
        BuildProfileError: If the first segment is not a convention directory.
    """
    parts = PurePosixPath(source_rel).parts
    if not parts:
        raise BuildProfileError("Empty convention path — expected a profile-relative path.")
    convention = _BY_KEY.get(parts[0])
    if convention is None:
        known = ", ".join(f"{name}/" for name in CONVENTION_SOURCES)
        raise BuildProfileError(
            f"{parts[0]!r} is not a profile convention directory.\nConvention directories: {known}"
        )
    return "/".join(segment for segment in (convention.destination, *parts[1:]) if segment)


#: How a refusal names the framework render as an artifact's writer. One
#: constant because it is one answer: :func:`reserved_path_channel` returns it
#: for a path the render owns, and ``scaffold unclaim``'s message falls back to
#: it for an artifact that has no reserved channel at all. Two spellings would
#: send an operator looking for two different mechanisms.
FRAMEWORK_RENDER_CHANNEL = "the framework render — carry the change as a `config:` key instead"


@lru_cache(maxsize=1)
def _framework_rendered_outputs() -> frozenset[str]:
    """Project-relative paths the framework render owns under ``.claude/``.

    Deferred import: the build-artifact catalog pulls in the scaffold-ownership
    stack, which this module's mapping table has no need of.
    """
    from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog

    catalog = BuildArtifactCatalog.default()
    return frozenset(
        artifact.output_path
        for artifact in catalog.all_artifacts()
        if artifact.output_path == "CLAUDE.md" or artifact.output_path.startswith(".claude/")
    )


def reserved_path_channel(dest_rel: str) -> str | None:
    """Return the channel owning ``dest_rel``, or ``None`` if the mirror may write it.

    Only ``.claude/`` prefixes are protected: each such subtree already has a
    dedicated convention channel, so a mirror write there would put a second
    writer on the same artifact and confuse its ownership registration.
    Convention destinations outside ``.claude/`` need no reservation — copies
    apply in sorted destination order, and a directory sorts before every path
    beneath it, so a mirror file inside one lands after (and survives) the
    wholesale directory copy.

    Args:
        dest_rel: Project-relative posix path the ``project/`` mirror would write.

    Returns:
        A phrase naming the owning channel, suitable for an error message, or
        ``None`` when nothing else writes that path.
    """
    normalized = PurePosixPath(dest_rel).as_posix()

    # ORDER IS LOAD-BEARING: an exact reservation beats the convention prefix
    # below. `.claude/hooks/hook_config.json` sits inside the `hooks/` channel's
    # destination but is generated from the resolved config, not hand-authored —
    # if the prefix loop answered first, the channel would claim it and a
    # hand-written copy would freeze the write-safety layer's own configuration.
    # Pinned by test_exact_reservation_beats_the_convention_prefix.
    exact = RESERVED_PATH_CHANNELS.get(normalized)
    if exact is not None:
        return exact

    # A .claude/ subtree with its own convention directory is that directory's
    # to write — whether or not the framework happens to render a file there.
    for convention in CONVENTION_DIRS:
        prefix = convention.destination
        if prefix.startswith(".claude/") and normalized.startswith(f"{prefix}/"):
            return f"the profile's `{display_path(convention.key)}/` convention directory"

    if normalized in _framework_rendered_outputs():
        return FRAMEWORK_RENDER_CHANNEL

    return None


#: What a refusal says when the path it was handed is not project-relative at
#: all — it is absolute, or it still climbs above the project root once
#: normalized (``foo/../../etc/passwd``). Such a path names a file the
#: protected set has no way to reason about, so the answer is a refusal rather
#: than ``None``: a writer must never be able to turn "outside the project"
#: into "not protected, go ahead". Pinned by
#: test_a_path_that_climbs_out_of_the_project_is_refused.
NOT_PROJECT_RELATIVE_CHANNEL = (
    "nothing here — the path is not project-relative (it is absolute, or it climbs "
    "above the project root); pass the path relative to the project root"
)


def is_reserved_write(project_rel: str) -> str | None:
    """Return the channel owning ``project_rel``, or ``None`` if a writer may write it.

    The protected set every framework writer consults before it puts bytes into
    a built project — the scaffold gallery, the Claude-setup panel, the
    ``setup_patch`` tool. It answers a different question from
    :func:`reserved_path_channel`, and the two must not be conflated:

    * :func:`reserved_path_channel` asks *which build channel owns this path*,
      so that the profile's ``ops/project/`` mirror cannot become a second writer on
      an artifact some convention directory already produces. It covers every
      ``.claude/`` subtree that has a channel.
    * This function asks *may a running agent rewrite this*. It is narrower
      under ``.claude/`` — authoring a subagent or a slash command is the point
      of the panel, so those subtrees stay open — and wider outside it, because
      a settings overlay, an ``osprey_`` hook or the limits table can change
      what the agent is allowed to do even when no build channel is involved.

    Two normalizations make the answer depend on which *file* is named rather
    than on how the writer spelled it:

    * The path is run through :func:`posixpath.normpath` first, so ``./x``,
      ``a//b`` and ``foo/../.claude/skills/x`` all ask the same question as
      their plain spellings. Without it a writer dodges the whole set by
      spelling a path the long way round. A path that is absolute, or that
      still starts with ``..`` after normalization, is not project-relative;
      it is refused with :data:`NOT_PROJECT_RELATIVE_CHANNEL` rather than
      allowed, because "not a path I can judge" must not read as "writable".
    * Both the path and the patterns are casefolded before matching. The
      framework runs on case-insensitive filesystems, where
      ``.CLAUDE/Skills/x`` and ``.claude/settings.LOCAL.json`` open exactly the
      protected files, so a case-sensitive match would be a protected set only
      on Linux. Folding both sides keeps the answer identical on every host.

    Args:
        project_rel: Project-relative posix path the writer would write.

    Returns:
        A phrase naming the owning channel, suitable for a refusal message, or
        ``None`` when the path is not protected. A channel rather than a bare
        boolean, so a refusal can tell an operator the way in.
    """
    normalized = posixpath.normpath(PurePosixPath(project_rel).as_posix())
    if normalized.startswith(("/", "../")) or normalized == "..":
        return NOT_PROJECT_RELATIVE_CHANNEL
    folded = normalized.casefold()

    # ORDER IS LOAD-BEARING: the exact table answers first. Its entries carry
    # the precise channel ("the profile's `config:` block"); a pattern widened
    # onto one of them would answer with a coarser phrase and send an operator
    # to the wrong place. Pinned by test_exact_reservation_beats_the_pattern_table.
    exact = _RESERVED_CHANNELS_BY_FOLDED_PATH.get(folded)
    if exact is not None:
        return exact

    for reserved in RESERVED_PATH_PATTERNS:
        if fnmatchcase(folded, reserved.pattern.casefold()) and not reserved.leaves_open(folded):
            return reserved.channel

    return None


def is_protected_key_path(target_file: str, key_path: Sequence[str]) -> bool:
    """Whether the key at ``key_path`` is one an agent-side writer may not set.

    The sound form of :func:`is_protected_key`, and the one every *document*
    walk uses. Because the key arrives already split into segments, a raw key
    containing a literal ``.`` stays one segment: an ``.mcp.json`` server named
    ``evil.srv`` is ``("mcpServers", "evil.srv", "command")``, which
    ``mcpServers.*.command`` covers. Re-splitting a dotted rendering of that
    same key would produce four segments, and the pattern — whose ``*`` stands
    for exactly one segment — would match nothing at all.

    Args:
        target_file: The file the key lives in. Given as a name or a path — only
            the final component is consulted, so a writer that already holds an
            absolute target does not have to shorten it first.
        key_path: The key as a sequence of segments, e.g.
            ``("control_system", "writes")``.

    Returns:
        ``True`` when the settings registry closes a ``config.yml`` key to the
        agent, or when some pattern in :data:`PROTECTED_CONFIG_KEYS` covers a
        key of another file. A file with no table protects nothing: the writers
        that consult this are already restricted to the two files that have
        one, and inventing protection for a third would refuse writes no rule
        describes.
    """
    name = PurePosixPath(target_file).name
    key_parts = tuple(key_path)
    if name == "config.yml":
        return not registry().agent_may_change(key_parts)
    patterns = PROTECTED_CONFIG_KEYS.get(name)
    if not patterns:
        return False
    return any(key_path_matches(pattern, key_parts) for pattern in patterns)


def is_protected_key(target_file: str, dotted: str) -> bool:
    """Whether ``dotted`` is a key an agent-side writer may not set in ``target_file``.

    The dotted front door, for a caller that holds a key path already written
    the way an operator or a ``config:`` block writes it. ``dotted`` is split on
    ``.``, so it cannot express a raw key that *contains* a dot — for that, and
    for anything walking a parsed document, use :func:`is_protected_key_path`
    (which :func:`protected_view` does).

    Args:
        target_file: The file the key lives in (see :func:`is_protected_key_path`).
        dotted: Dotted key path, e.g. ``control_system.writes``.

    Returns:
        ``True`` when some pattern in :data:`PROTECTED_CONFIG_KEYS` covers the key.
    """
    return is_protected_key_path(target_file, dotted.split("."))


def flatten_key_paths(doc: Mapping[str, Any]) -> dict[tuple[str, ...], Any]:
    """Flatten a nested document to ``key path -> value``, one tuple per leaf.

    Mappings are descended; everything else is a leaf, lists included — a list
    is compared whole because its *contents* are the privilege (a widened
    ``control_system.write_tools`` is a bigger change than any one element).
    An empty mapping is kept as a leaf rather than descended into nothing, so
    emptying a block reads as the change it is instead of vanishing silently.

    Keys are tuples of segments, not dotted strings, and that is the whole
    point: a document's own key may contain a ``.``, and a dotted rendering
    makes two different documents look identical (a server named ``evil.srv``
    versus a nested ``evil`` → ``srv``). The tuple form is injective, so it is
    what protection and the PUT diff are built on.

    Args:
        doc: Parsed document (a loaded ``config.yml`` or ``.mcp.json``).

    Returns:
        One entry per leaf, keyed by its segment path.
    """
    flat: dict[tuple[str, ...], Any] = {}

    def _walk(node: Mapping[str, Any], prefix: tuple[str, ...]) -> None:
        for key, value in node.items():
            key_path = (*prefix, str(key))
            if isinstance(value, Mapping) and value:
                _walk(value, key_path)
            else:
                flat[key_path] = value

    _walk(doc, ())
    return flat


def protected_view(target_file: str, doc: Mapping[str, Any]) -> dict[tuple[str, ...], Any]:
    """The protected keys of ``doc``, flattened — the primitive a whole-file PUT diffs.

    A writer that replaces a whole file cannot be judged key by key: it has no
    patch to inspect. Comparing this view of the old bytes against the same view
    of the new ones catches every class of change at once, because the view is a
    flat mapping and mappings compare by both keys and values — an added key, a
    deleted one, a changed value, a changed list, and a subtree reshaped into a
    scalar (the flattened children disappear while the parent appears as a leaf).
    Anything outside the protected set is absent from both views, so an ordinary
    edit compares equal and is not refused.

    Keyed by *segment path* (see :func:`flatten_key_paths`), never by dotted
    string. A dotted view would let a writer hide a privilege change behind a
    key that contains a dot: an ``.mcp.json`` server named ``evil.srv`` renders
    as ``mcpServers.evil.srv.command``, which no pattern covers and which can
    collide with a genuinely nested key — the added launcher would drop out of
    the view and the PUT would compare equal. Join the segments with ``.`` when
    a refusal has to name the key to an operator.

    Args:
        target_file: The file the document was loaded from (see
            :func:`is_protected_key_path`).
        doc: The parsed document.

    Returns:
        The flattened document restricted to its protected keys, keyed by
        segment path.
    """
    return {
        key_path: value
        for key_path, value in flatten_key_paths(doc).items()
        if is_protected_key_path(target_file, key_path)
    }


#: The workspace MCP tool that patches a built project's ``config.yml`` and
#: ``.mcp.json`` — the one write surface that can change what the agent itself
#: is allowed to do. A render keeps or loses the setup capability by whether
#: the render leaves this name outside ``permissions.deny``; see
#: :func:`is_setup_patch_capable`.
SETUP_PATCH_TOOL = "mcp__osprey_workspace__setup_patch"


def permission_entries(value: Any) -> list[str]:
    """The string entries of a permissions list — read only when it *is* a list.

    Anything else yields no entries, **a bare string included**. A lone
    ``deny: mcp__…`` reads like "one entry spelled without its list", but the
    render does not read it that way and neither may this: ``settings.json.j2``
    iterates the value, so a bare-string deny renders one deny entry per
    *character* and names no tool at all, while the render's subtraction
    (``d not in remove_deny``) against a bare-string ``remove_deny`` is
    *substring* containment, which lifts denies nobody wrote. Guessing "one
    entry" would diverge from the render in both directions at once.

    Reading a loose spelling as nothing is safe here only because no such
    document can reach a render:
    :func:`osprey.cli.build_profile_load._reject_permission_list_shapes`
    refuses at profile-parse time any ``claude_code.permissions.*`` value that
    is not a list of non-empty strings, in either spelling. So every list this
    sees on the build path is list-shaped, and this and the render agree entry
    for entry. The tolerance that remains is for documents that never came from
    a profile at all — a hand-assembled dict, a settings.json read off disk.
    """
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        return []
    return [entry for entry in value if isinstance(entry, str)]


def _deny_entries(config: Any) -> list[str]:
    """The *effective* deny list ``config`` carries, however its document spells it.

    Two shapes reach this, and they are told apart by which block is present:

    * a **render config** (``config.yml``-shaped), whose deny lives under
      ``claude_code.permissions.deny`` — the shape the render context and the
      render-roster guard hold, and the primary input. This shape is NOT yet
      composed: a profile delta cannot subtract from an inherited list, so a
      tier that lifts a base deny carries the inherited ``deny`` and its own
      ``claude_code.permissions.remove_deny`` side by side, and the
      subtraction happens when ``settings.json`` is rendered. So it is
      performed here too, the same way and for the same reason: reading the
      raw ``deny`` alone would report a lifted tier as denied while its
      rendered ``settings.json`` lets the tool through — a *disagreement with
      the render*, which is the one thing this must not have. Which consumer
      that would hurt depends on the consumer (see
      :func:`is_setup_patch_capable`); that it is wrong does not;
    * a rendered ``.claude/settings.json``, which has no ``claude_code:``
      wrapper and carries ``permissions.deny`` at the top level. Read only when
      no ``claude_code`` block is present, which a render config always has
      when it says anything about permissions at all. Without this branch a
      settings document handed here would find nothing and read as *capable*
      while the tool is in fact denied — a mis-call must not fail open. This
      shape is already composed, so no subtraction is applied to it and a
      stray top-level ``remove_deny`` is ignored.

    The subtraction mirrors the render exactly — that is its whole
    justification, not a lean in a safe direction. See
    :func:`osprey.cli.templates.claude_code._rendered_deny_list`, which builds
    the rendered array as ``[d for d in deny_defaults if d not in remove_deny]``
    plus the same filter over the facility deny: membership is **exact**, not
    glob. So a wildcard deny (``mcp__osprey_workspace__*``) is NOT lifted by an
    exact ``remove_deny`` of one tool name — the render leaves that wildcard in
    the deny array, and so does this.

    Kill-switch entries cannot be lifted here, and not merely by convention:
    they are generated at render time from ``writes_enabled: false`` into their
    own context key and never appear in a ``config.yml`` deny list, so there is
    nothing for this subtraction to reach. The render keeps them out of the
    filtered lists for exactly that reason.

    Anything not shaped like a mapping yields no entries; see
    :func:`permission_entries` for how each list is read, and for why a list
    spelled as a bare string is read as no entries here rather than as one —
    the render does not read it as one either, and a profile that spells it
    that way is refused before it can be built.
    """
    root = config if isinstance(config, Mapping) else {}
    claude_code = root.get("claude_code")
    render_shaped = isinstance(claude_code, Mapping)
    if isinstance(claude_code, Mapping):
        permissions = claude_code.get("permissions")
    elif claude_code is None:
        permissions = root.get("permissions")
    else:
        permissions = None
    if not isinstance(permissions, Mapping):
        return []
    deny = permission_entries(permissions.get("deny"))
    if not render_shaped:
        return deny
    lifted = set(permission_entries(permissions.get("remove_deny")))
    return [entry for entry in deny if entry not in lifted]


def is_setup_patch_capable(config: Any) -> bool:
    """Whether ``config``'s render leaves the setup capability in the agent's hands.

    The posture question every later gate asks about a tier: can this render
    still reach :data:`SETUP_PATCH_TOOL`, the deployment-edit door? Consumed by
    the render-roster guards, by the lint belt and by the person layer's setup
    door, so that all three answer it the same way instead of each re-reading
    the deny list.

    ``config`` is a **rendered render config** — the ``config.yml``-shaped
    document whose deny list lives at ``claude_code.permissions.deny``, read
    together with the ``remove_deny`` beside it so that a tier which lifts an
    inherited deny reports as capable. A rendered ``.claude/settings.json``
    (deny at the top level, already composed) is read too; see
    :func:`_deny_entries` for how the two are told apart, how the subtraction
    mirrors the render, and why a kill-switch deny is out of its reach.

    The deny is what *removes* the capability, so every way of not having one —
    no ``claude_code`` block, no ``permissions``, no ``deny`` key, an empty or
    null deny — leaves the render capable. This is not a permissive default
    dressed up as a rule: an unwritten deny is exactly the state of a project
    that never gated the tool, and the readonly tier expresses itself by
    *adding* the entry.

    Entries are matched with :func:`fnmatch.fnmatchcase`, which covers the exact
    literal the presets write and also a wildcard deny (``mcp__osprey_workspace__*``)
    that takes the tool away just as completely. The asymmetry against the exact
    ``remove_deny`` subtraction is not a lean in a safe direction but a pair of
    mirrors, each held against the thing it has to agree with: the glob **match**
    mirrors Claude Code's own deny matching, where a deny pattern gates every
    tool name it matches; the exact **subtraction** mirrors the render's
    ``d not in remove_deny``
    (:func:`osprey.cli.templates.claude_code._rendered_deny_list`).

    **Parity is the criterion, not conservatism**, because the consumers
    pull in opposite directions. The render-roster guard and the shared-render
    lint *refuse* a ``default_tier``, a shared card or a shared login on
    ``True``; the person layer *refuses* a settings-editing skill on ``False``,
    since the skill has no door to edit through. So there is no safe
    direction to lean: an answer biased toward ``False`` waves a capable
    render past the roster guard, and one biased toward ``True`` refuses
    renders that hold nothing and grants a skill a door its render has
    closed. The only answer that serves every consumer is the render's own,
    which is why every reading rule here is stated as a mirror of the render
    rather than as a fail-safe. The parity itself is pinned by
    ``test_the_predicate_matches_the_rendered_deny_list``.

    Args:
        config: The rendered render config (see above). Tolerant of a missing
            or misshapen block — an unreadable document reports no deny, and an
            unreadable ``remove_deny`` lifts nothing.

    Returns:
        ``True`` when nothing in the effective deny list names the tool.

    Pinned in ``tests/cli/test_profile_conventions.py`` by
    ``test_setup_patch_capable_is_false_when_the_tool_is_denied``,
    ``…_is_true_when_another_tool_is_denied``,
    ``…_is_true_with_no_deny_block``,
    ``…_is_true_with_no_claude_code_block``,
    ``…_is_true_for_an_empty_or_null_deny``,
    ``…_is_false_under_a_wildcard_deny``,
    ``…_reads_a_rendered_settings_json_shape``,
    ``…_tolerates_a_misshapen_document``; for the subtraction by
    ``…_is_true_when_remove_deny_lifts_the_tool``,
    ``…_is_false_when_remove_deny_lifts_another_tool``,
    ``test_a_misshapen_remove_deny_lifts_nothing``,
    ``test_an_exact_remove_deny_does_not_lift_a_wildcard_deny`` and
    ``test_a_settings_shaped_document_ignores_a_stray_remove_deny``; for the
    bare-string spellings by ``test_a_bare_string_deny_is_no_deny_at_all`` and
    ``test_a_bare_string_remove_deny_lifts_nothing``, each of which also names
    the profile-time refusal that keeps those spellings off the build path; and
    for the parity the whole docstring rests on by
    ``test_the_predicate_matches_the_rendered_deny_list``.
    """
    return not any(fnmatchcase(SETUP_PATCH_TOOL, entry) for entry in _deny_entries(config))


def convention_slot_for(dest_rel: str) -> str | None:
    """The profile-relative slot a convention directory would write ``dest_rel`` from.

    The inverse of :func:`destination_for`, and the reason a refusal can tell an
    operator where to *move* a file rather than only that it may not stay. The
    ``project/`` mirror is excluded by construction (its destination is the
    project root, which would match everything).

    Args:
        dest_rel: Project-relative posix path.

    Returns:
        ``agent/hooks/custom.py`` for ``.claude/hooks/custom.py``, as a message names
        it (:func:`~osprey.repo_layout.display_path`), or ``None`` when no
        convention directory owns that destination.
    """
    normalized = PurePosixPath(dest_rel).as_posix()
    for convention in CONVENTION_DIRS:
        prefix = convention.destination
        if prefix and normalized.startswith(f"{prefix}/"):
            return display_path(convention.key, normalized[len(prefix) + 1 :])
    return None


def ownership_name(dest_rel: str, *, is_directory: bool) -> str:
    """The ``scaffold.user_owned`` name a project-relative destination is owned under.

    The one spelling rule the ownership system has, shared by both of its
    halves: the build registers what its conventions copied under this name
    (:func:`~osprey.cli.build_persistence.ownership_canonical`), and regen and
    prune ask whether a path they are about to write is owned under it
    (:func:`~osprey.cli.templates.claude_code.is_user_owned`). Derived here or
    nowhere — a spelling that drifted between writer and reader would fail
    silently, un-owning every artifact of the affected class rather than
    raising anything.

    The name is the destination, minus two things that are not part of an
    artifact's identity: the ``.claude/`` prefix (a rule is
    ``rules/facility``), and ``.md`` on a file. Anything else keeps its
    suffix, which is what the artifact is actually known by — ``settings.json``
    wires each hook as ``.claude/hooks/<filename>``, so
    ``hooks/osprey_limits.py`` is its name. A directory keeps its name whole:
    it may legitimately end in ``.md``, and it owns every file beneath it.

    Args:
        dest_rel: Project-relative posix destination path.
        is_directory: True when the destination is a whole directory copied as
            a unit (a skill, a service).

    Returns:
        The ownership name. Whether that destination's *class* is ownable at
        all is a separate question, answered by ``ownership_canonical``.
    """
    name = dest_rel.removeprefix(".claude/")
    if not is_directory and name.endswith(".md"):
        name = name[: -len(".md")]
    return name


def _iter_files(root: Path, *, include_hidden: bool = False) -> Iterator[Path]:
    """Yield every file below ``root``.

    Dot-prefixed entries are skipped by default (``.DS_Store`` is not an
    artifact), but the ``project/`` mirror keeps them: ``.claude/settings.json``
    is exactly the kind of path the reserved list has to catch, and a
    ``.gitignore`` is a legitimate thing to mirror.
    """
    for path in sorted(root.rglob("*")):
        if not include_hidden and any(
            part.startswith(".") for part in path.relative_to(root).parts
        ):
            continue
        if path.is_file():
            yield path


def _is_facility_mirror_path(rel: str) -> bool:
    """Whether ``rel`` matches one of :data:`RESERVED_MIRROR_PATTERNS`."""
    folded = rel.casefold()
    return any(fnmatchcase(folded, pattern.casefold()) for pattern in RESERVED_MIRROR_PATTERNS)


def _mirror_violations(mirror_dir: Path) -> list[tuple[str, str]]:
    """Return ``(project-relative path, owning channel)`` for reserved writes.

    Pure: it reports and never raises. A path matching
    :data:`RESERVED_MIRROR_PATTERNS` is left out; :func:`facility_mirror_violation`
    owns that stop.
    """
    violations: list[tuple[str, str]] = []
    for path in _iter_files(mirror_dir, include_hidden=True):
        rel = path.relative_to(mirror_dir).as_posix()
        if _is_facility_mirror_path(rel):
            continue
        channel = reserved_path_channel(rel)
        if channel is not None:
            violations.append((rel, channel))
    return violations


def _format_mirror_violations(violations: Sequence[tuple[str, str]]) -> str:
    """Report every reserved write, naming the exact move for the ones that have one.

    A channel name alone tells an operator their file is in the wrong place but
    not where to put it. Where a convention directory owns the destination the
    move is exactly derivable (:func:`convention_slot_for`), so the message
    states it as a path they can act on — this is the only guidance a profile
    that mirrored an artifact before its channel existed will get. An exactly
    reserved path gets no move advice: its reservation means no convention slot
    accepts it either, so the named channel is the only way to carry the change.
    """
    mirror = display_path(PROJECT_MIRROR_DIR)
    lines = [
        f"{mirror}/ mirror writes {len(violations)} build-owned "
        f"path(s) — each already has a channel:"
    ]
    for rel, channel in violations:
        lines.append(f"  {mirror}/{rel} → {rel} is written by {channel}")
        slot = None if rel in RESERVED_PATH_CHANNELS else convention_slot_for(rel)
        if slot is not None:
            lines.append(
                f"      Move it: {mirror}/{rel} → {slot} (both paths relative to the profile root)."
            )
    lines.append(
        f"Remove them from {mirror}/ and carry the change through "
        "the named channel; the mirror is for files the build does not own."
    )
    return "\n".join(lines)


def facility_mirror_violation(
    mirror_dir: Path, *, authoring_route: str | None = None
) -> FacilityBuildError | None:
    """The stop for the first ``project/`` mirror file the facility build writes.

    Files are visited in sorted order, so the answer is the same on every run.

    Args:
        mirror_dir: The profile's ``ops/project/`` directory (missing is fine).
        authoring_route: The tree the facility is authored in, as the remedy
            names it. ``None`` names :data:`FACILITY_AUTHORING_ROUTE`; a
            deployment that mounts a machine root passes ``<machine>/``. The
            guard itself always checks the deployment's ``ops/project/``.

    Returns:
        A ``profile-invalid`` error naming the first mirror file matching
        :data:`RESERVED_MIRROR_PATTERNS` and the tree it is authored in, or
        ``None`` when the mirror writes none of them.
    """
    if not mirror_dir.is_dir():
        return None
    route = authoring_route or FACILITY_AUTHORING_ROUTE
    for path in _iter_files(mirror_dir, include_hidden=True):
        rel = path.relative_to(mirror_dir).as_posix()
        if not _is_facility_mirror_path(rel):
            continue
        from osprey_facility.errors import FacilityBuildError

        mirrored = display_path(PROJECT_MIRROR_DIR, rel)
        return FacilityBuildError(
            "profile-invalid",
            mirrored,
            [mirrored],
            f"remove {mirrored} and author the facility in {route}",
            record_kind="path",
            detail=(
                f"the {display_path(PROJECT_MIRROR_DIR)}/ mirror writes {rel}, which the build writes "
                f"from {route}"
            ),
        )
    return None


def _first_restated_file(content: Path, allowed: Collection[str]) -> Path | None:
    """The first file of ``content`` outside ``allowed`` top-level directories.

    Dot-entries at any depth are skipped (``.DS_Store``, an editor's swap
    directory), and files are visited in sorted order, so the answer is the
    same on every run. An empty directory holds no file and restates nothing.
    """
    for path in _iter_files(content):
        if path.relative_to(content).parts[0] not in allowed:
            return path
    return None


def machine_restated_violation(roots: FacilityRoots) -> FacilityBuildError | None:
    """The stop for a deployment file that restates a mounted machine's facts.

    While a profile mounts a machine root, the content root (``facility/``)
    holds only :data:`~osprey_facility.roots.DEPLOYMENT_CONTENT_DIRS`; every
    other entry is a machine fact and belongs to the machine repository. Only
    files are judged: stated settings (the probe and freshness channels, ARIEL
    vocabulary, the benchmark dataset) are deployment choices and stay legal,
    and a stated start set is the start-set refusal of
    :mod:`osprey.facility.settings`.

    Paths are shown relative to the nearest directory holding both roots, so
    the message reads ``facility/records/x.yaml`` beside
    ``machine/records/x.yaml``.

    Args:
        roots: The deployment's resolved facility roots.

    Returns:
        A ``machine-restated`` error naming the first offending deployment file,
        the same relative path under the machine root when that exists
        (otherwise the machine root) and the remedy, or ``None`` when the roots
        are not mounted or the content root restates nothing.
    """
    if not roots.mounted or not roots.content.is_dir():
        return None
    from osprey_facility.errors import FacilityBuildError
    from osprey_facility.roots import DEPLOYMENT_CONTENT_DIRS

    found = _first_restated_file(roots.content, DEPLOYMENT_CONTENT_DIRS)
    if found is None:
        return None

    base = Path(posixpath.commonpath([roots.machine.as_posix(), roots.content.as_posix()]))

    def shown(path: Path) -> str:
        return path.relative_to(base).as_posix() if path.is_relative_to(base) else str(path)

    rel = found.relative_to(roots.content)
    deployment_file = shown(found)
    content_dirs = ", ".join(f"{name}/" for name in DEPLOYMENT_CONTENT_DIRS)
    counterpart = roots.machine / rel
    if counterpart.is_file():
        machine_file = shown(counterpart)
        detail = (
            f"the mounted machine states {machine_file}, and a mounted deployment's "
            f"{shown(roots.content)}/ holds only {content_dirs}"
        )
        remedy = f"remove {deployment_file}; edit {machine_file} in the machine repository instead"
    else:
        machine_root = f"{shown(roots.machine)}/"
        detail = (
            f"it is a machine fact, which the machine root {machine_root} owns, and a "
            f"mounted deployment's {shown(roots.content)}/ holds only {content_dirs}"
        )
        remedy = (
            f"move {deployment_file} into {machine_root} in the machine repository, or remove it"
        )
    return FacilityBuildError(
        "machine-restated",
        deployment_file,
        [deployment_file],
        remedy,
        record_kind="path",
        detail=detail,
    )


def handwritten_limits_violation(
    repo_root: Path, *, machine_root: Path | None = None
) -> FacilityBuildError | None:
    """The stop for a limits file the deployment ships itself.

    The build writes the limits database from the facility's ``limits.yaml``,
    so a deployment file that the render would land at a path the build
    writes is refused rather than overwritten. The candidates are every
    source that renders there: each declared source
    (:func:`~osprey.repo_layout.rendered_sources`) whose render holds that
    path, then the verbatim project mirror. They are checked in a fixed order
    and the first match is returned; a render under ``build/`` is never
    consulted.

    Args:
        repo_root: The deployment root the profile lives in.
        machine_root: The mounted machine root, when the profile names one.
            The machine repository owns ``limits.yaml`` then, so the remedy
            names ``<machine>/limits.yaml``; ``None`` names the deployment's
            own facility ``limits.yaml`` as for a single tree.

    Returns:
        A ``profile-invalid`` error naming the file found, the file the build
        writes in its place and the facility's ``limits.yaml`` as where its
        limits go, or ``None`` when the deployment ships none.
    """
    from osprey.facility.views.limits import LIMITS_FILE
    from osprey.repo_layout import rendered_sources
    from osprey_facility.errors import FacilityBuildError

    from .build_injectors import LIMITS_DATABASE_PATH

    def shown(path: Path) -> str:
        return (
            path.relative_to(repo_root).as_posix() if path.is_relative_to(repo_root) else str(path)
        )

    render_dir = PurePosixPath(LIMITS_DATABASE_PATH).parent
    written_paths = (LIMITS_DATABASE_PATH, (render_dir / "simulation" / LIMITS_FILE).as_posix())
    candidates: list[tuple[Path, str]] = []
    for written in written_paths:
        for rendered in rendered_sources():
            if written.startswith(f"{rendered.render_rel}/"):
                rest = written[len(rendered.render_rel) + 1 :]
                candidates.append(
                    (repo_root.joinpath(*rendered.source_rel.split("/"), *rest.split("/")), written)
                )
    mirror = repo_root / convention_source(PROJECT_MIRROR_DIR)
    candidates.extend((mirror.joinpath(*written.split("/")), written) for written in written_paths)
    limits = source_tree.path("limits")
    if machine_root is None:
        source = f"{shown(repo_root / root_entry('facility').path)}/{limits}"
    else:
        source = f"{shown(machine_root)}/{limits}"
    for path, written in candidates:
        if not path.is_file():
            continue
        found = shown(path)
        return FacilityBuildError(
            "profile-invalid",
            found,
            [found],
            f"move its limits into {source} and remove {found}",
            record_kind="path",
            detail=f"the build writes {written} from {source}",
        )
    return None


def _validate_markdown_dir(convention: ConventionDir, root: Path) -> list[str]:
    errors: list[str] = []
    for path in _iter_files(root):
        rel = display_path(convention.key, path.relative_to(root).as_posix())
        if path.suffix != ".md":
            errors.append(
                f"{rel} is not a markdown file: {display_path(convention.key)}/ holds one "
                f".md file per {convention.entry_noun}.\n"
                f"  Put files that are copied verbatim under {display_path(PROJECT_MIRROR_DIR)}/ "
                "instead."
            )
    return errors


def _validate_reserved_destinations(convention: ConventionDir, root: Path) -> list[str]:
    """Reject convention files whose destination a build-owned artifact already claims.

    A channel owns its destination *subtree*, but not every path inside one is
    the channel's to write: ``.claude/hooks/hook_config.json`` lands under
    ``hooks/`` yet is generated from the resolved config. Shipping a
    hand-written copy would be registered as user-owned like any other hook,
    which makes regen skip it — and since that file is what
    ``osprey_writes_check.py`` reads its ``write_tools`` from, a stale or empty
    copy silently disarms the write-safety layer for every later build.

    Checked per file rather than only at claim time because the two routes to
    the same frozen file are independent: a profile can simply *contain* the
    file without anyone running a claim.
    """
    errors: list[str] = []
    for path in _iter_files(root):
        rel = path.relative_to(root).as_posix()
        destination = destination_for(f"{convention.key}/{rel}")
        channel = RESERVED_PATH_CHANNELS.get(destination)
        if channel is not None:
            errors.append(
                f"{display_path(convention.key, rel)} is generated, not authored: it lands at "
                f"{destination}, which is written by {channel}.\n"
                f"  Remove it from the profile and change the keys named above — a "
                f"copy here would be registered as yours and never regenerate."
            )
    return errors


def _validate_directory_dir(convention: ConventionDir, root: Path) -> list[str]:
    errors: list[str] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.name.startswith("."):
            continue
        if convention.per_user and entry == context_baseline_slot(root) and entry.is_file():
            # The shared baseline, not a user: it has its own slot at the
            # convention root and is planned as a file copy.
            continue
        if convention.per_user and _is_flat_person_text(root, entry):
            # A person's text in the retired flat layout: refused with the move
            # to `<user>/extra.md` by the person-file judge
            # (:func:`~osprey.cli.build_profile_person.person_context_errors`).
            continue
        if not entry.is_dir():
            errors.append(
                _per_user_file_error(convention, entry)
                if convention.per_user
                else (
                    f"{display_path(convention.key, entry.name)} is a file: "
                    f"{display_path(convention.key)}/ "
                    f"holds one directory per {convention.entry_noun}.\n"
                    f"  Move it into {display_path(convention.key, entry.stem)}/ "
                    f"(the whole directory is copied as a unit)."
                )
            )
    return errors


def _is_flat_person_text(context_root: Path, entry: Path) -> bool:
    """Whether *entry* is ``agent/context/<user>.md`` for a person with a person file."""
    from .profile_root import USERS_DIRNAME

    return (
        entry.is_file()
        and entry.suffix == ".md"
        and (context_root.parent.parent / USERS_DIRNAME / f"{entry.stem}.yml").is_file()
    )


def _per_user_file_error(convention: ConventionDir, entry: Path) -> str:
    """Report a loose file in a per-user convention directory.

    A per-user directory's names are not free-form: the build matches every one
    of them against the resolved roster, and a directory naming nobody on it is
    skipped (:func:`partition_context_users`). "Move it into ``<stem>/``" — the
    advice every other directory-shaped convention gets — would therefore tell
    an operator to invent a user, and their file would quietly stop being read
    on the next build. So the rule is stated instead, and the file is pointed at
    the routes that carry it: a named user's directory, or — for the shared
    baseline — the :data:`CONTEXT_BASELINE_FILENAME` slot at the convention
    root, which the validator has already accepted by the time this error fires
    for anything else. Both routes are offered, because the message cannot tell
    which one the file wants: a loose file here is as likely to be baseline text
    under the wrong name as it is to be one user's.
    """
    shown = display_path(convention.key)
    header = (
        f"{shown}/{entry.name} is a file: {shown}/ holds one "
        f"directory per {convention.entry_noun} (plus the shared "
        f"{CONTEXT_BASELINE_FILENAME} baseline), and each one is named for a user on "
        f"the resolved roster. A directory named anything else is skipped as a user "
        f"who has left, so a directory invented to hold this file would not be read."
    )
    return (
        f"{header}\n"
        f"  Move it into the directory of the user it belongs to "
        f"({shown}/<user>/{entry.name}), naming a user the build resolves.\n"
        f"  Or, if it is the text every user starts from, rename it to "
        f"{shown}/{CONTEXT_BASELINE_FILENAME} — the shared baseline slot, "
        f"the one loose file {shown}/ accepts."
    )


def validate_convention_sources(profile_dir: Path) -> None:
    """Validate every convention directory a profile carries, up front.

    Checks that each convention directory is a directory, that its entries have
    the shape the destination expects, that every ``agent/rules/`` file is an
    instruction piece (:func:`load_deployment_pieces`), and that the
    ``project/`` mirror writes no build-owned path.

    Args:
        profile_dir: The profile root directory.

    Raises:
        BuildProfileError: Reporting every problem found, not just the first.
    """
    errors: list[str] = []

    for convention in CONVENTION_DIRS:
        root = profile_dir / convention.source
        if not root.exists():
            continue
        if not root.is_dir():
            errors.append(
                f"{display_path(convention.key)} is a file, but it names a profile "
                f"convention directory ({convention.description}).\n"
                f"  Make it a directory, or rename the file."
            )
            continue

        if convention.pieces:
            errors += _validate_markdown_dir(convention, root)
            errors += _validate_reserved_destinations(convention, root)
            errors += deployment_piece_problems(profile_dir)
        elif convention.shape is EntryShape.MARKDOWN:
            errors += _validate_markdown_dir(convention, root)
            errors += _validate_reserved_destinations(convention, root)
        elif convention.shape is EntryShape.DIRECTORY:
            errors += _validate_directory_dir(convention, root)
        elif convention.shape is EntryShape.MIRROR:
            violations = _mirror_violations(root)
            if violations:
                errors.append(_format_mirror_violations(violations))
        else:
            # EntryShape.FILE constrains no extension — its destination, not a
            # markup format, is what defines the artifact class. What it does
            # constrain is *which* destinations: a generated file inside the
            # subtree is not the channel's to carry.
            errors += _validate_reserved_destinations(convention, root)

    if errors:
        raise BuildProfileError(
            f"Profile convention directories are invalid ({len(errors)} problem(s)):\n"
            + "\n".join(f"- {error}" for error in errors)
        )


#: The frontmatter key a copy of a bundled piece may carry: the base fact of
#: the bundled source it was taken from.
PIECE_BASED_ON_KEY = "based_on"
#: The frontmatter keys a new deployment piece may carry, each with a default.
NEW_PIECE_KEYS = ("audience", "read", "description", "logins")
#: Piece names reserved for per-user text, built from ``agent/context/``.
RESERVED_PIECE_PREFIX = "person-"
#: The source prefix of a bundled piece that is a whole rule a deployment may
#: copy and rewrite (``osprey init`` seeds one, ``osprey scaffold claim``
#: writes one); its copy replaces the bundled body like an authored piece's.
_BUNDLED_RULE_SOURCE = "claude/rules/"


@dataclass(frozen=True)
class DeploymentPieces:
    """The instruction pieces a deployment's ``agent/rules/`` contributes.

    Attributes:
        catalog: The bundled catalog with every replaced piece marked authored.
            A replaced row keeps its name, audience, read, condition, homes,
            safety and owner; only its body comes from the deployment.
        extra_pieces: The deployment's new pieces, in name order.
        texts: The file text by piece name, for every replaced and new piece.
        render_catalog: :attr:`catalog` with the new pieces placed after it:
            what the always-on, skill and helper renders place from.
        login: The login the pieces were loaded for; ``None`` for every login.
        people: The people whose own texts the render holds, in name order:
            the person of a person's render, or each person whose card runs
            an access level's render without a person file, when that person
            has a text. Empty for a render that holds no person's text.
        web_terminal_base: The render is a web-terminal login that reads the
            shared base text, :data:`WEB_TERMINAL_BASE_PIECE` (its login file
            leaves ``seed_base`` on).
        app_skills: The application skills the render carries, each skill's
            name mapped to its application; the build sets it after copying them.
    """

    catalog: Any
    extra_pieces: tuple[Any, ...]
    texts: Mapping[str, Any]
    render_catalog: Any
    login: str | None = None
    people: tuple[str, ...] = ()
    web_terminal_base: bool = False
    app_skills: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def bundled(cls, *, web_terminal_base: bool = False) -> DeploymentPieces:
        """No deployment pieces: OSPREY's catalog as it ships."""
        from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

        catalog = instruction_pieces()
        return cls(catalog, (), {}, catalog, web_terminal_base=web_terminal_base)

    def context(self) -> dict[str, Any]:
        """The render-context keys these pieces' conditions read."""
        from osprey.agent_runner.build_artifacts.catalog import WEB_TERMINAL_BASE_KEY

        return {WEB_TERMINAL_BASE_KEY: self.web_terminal_base}

    def record_arguments(self) -> dict[str, Any]:
        """The keyword arguments the pieces record takes for these pieces."""
        return {
            "catalog": self.catalog,
            "extra_pieces": self.extra_pieces,
            "texts": self.texts,
            "login": self.login,
            "people": self.people,
            "web_terminal_base": self.web_terminal_base,
        }


def _replaceable(piece: Any) -> bool:
    return bool(piece.kind == "authored" or piece.source.startswith(_BUNDLED_RULE_SOURCE))


def bundled_rule(name: str) -> Any:
    """OSPREY's bundled piece *name* when it is a whole rule a deployment may copy, else ``None``."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    piece = instruction_pieces().get(name)
    return piece if piece is not None and piece.source.startswith(_BUNDLED_RULE_SOURCE) else None


def _read_frontmatter(text: str) -> tuple[dict[str, Any] | None, str]:
    """Split *text* into its frontmatter mapping and body.

    Returns ``({}, text)`` when there is no frontmatter and ``(None, body)``
    when the frontmatter is not a YAML mapping. Values are read as strings, so
    a hex base fact stays a string.
    """
    import yaml

    from .templates.claude_code import _FRONTMATTER

    match = _FRONTMATTER.match(text)
    if match is None:
        return {}, text
    block = match.group(0).strip().removeprefix("---").removesuffix("---")
    body = text[match.end() :]
    try:
        data = yaml.load(block, Loader=yaml.BaseLoader)
    except yaml.YAMLError:
        return None, body
    if data is None:
        return {}, body
    return (data if isinstance(data, dict) else None), body


def _first_line(body: str) -> str:
    for line in body.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line
    return ""


def _scan_deployment_pieces(
    profile_dir: Path,
    *,
    catalog: Any,
    login: str | None,
    people: tuple[str, ...] = (),
    web_terminal_base: bool = False,
) -> tuple[DeploymentPieces | None, list[str]]:
    """Read ``agent/rules/`` and ``agent/context/`` into pieces; the problems found, all of them."""
    from osprey.agent_runner.build_artifacts.catalog import (
        _PIECE_NAME,
        PIECE_AUDIENCES,
        PIECE_READS,
        InstructionPiece,
        InstructionPieceCatalog,
        authored_text_problems,
        piece_readers,
    )

    from .build_persistence import PieceText

    root = profile_dir / convention_source("rules")
    errors: list[str] = []
    texts: dict[str, Any] = {}
    replaced: dict[str, Any] = {}
    extras: list[Any] = []
    errors += _context_pieces(profile_dir, catalog, people, replaced, texts, extras)

    for path in _iter_files(root) if root.is_dir() else ():
        rel = path.relative_to(root).as_posix()
        shown = display_path("rules", rel)
        if path.suffix != ".md":
            continue  # refused by the markdown validator
        if path.parent != root:
            errors.append(
                f"{shown} is in a subdirectory: each instruction piece is one file directly "
                f"under {display_path('rules')}/.\n"
                f"  Move it to {display_path('rules', path.name)}."
            )
            continue
        name = path.stem
        text = path.read_text(encoding="utf-8")
        frontmatter, body = _read_frontmatter(text)
        if not _PIECE_NAME.match(name):
            errors.append(
                f"{shown}: {name!r} is not a piece name; a piece is named in kebab-case "
                f"(lower-case words joined by hyphens).\n"
                f"  Rename the file."
            )
            continue
        if name.startswith(RESERVED_PIECE_PREFIX):
            errors.append(
                f"{shown}: names starting {RESERVED_PIECE_PREFIX!r} are reserved for "
                f"per-user text.\n"
                f"  Put a person's text in "
                f"{display_path(PER_USER_CONTEXT_DIRNAME, '<user>/extra.md')}, "
                f"or rename the file."
            )
            continue
        if name == WEB_TERMINAL_BASE_PIECE:
            errors.append(
                f"{shown}: the shared web-terminal text has its own place.\n"
                f"  Move it to "
                f"{display_path(PER_USER_CONTEXT_DIRNAME, CONTEXT_BASELINE_FILENAME)}."
            )
            continue
        if frontmatter is None:
            errors.append(
                f"{shown}: its frontmatter is not a YAML mapping.\n"
                f"  Fix the block between the --- lines, or remove it."
            )
            continue
        if not body.strip():
            errors.append(
                f"{shown} has no text: an instruction piece with an empty body would "
                f"place nothing.\n"
                f"  Write the text, or delete the file."
            )
            continue
        errors += [f"{shown}: {problem}.\n  Remove it." for problem in authored_text_problems(body)]
        target = display_path("rules", path.name)
        bundled = catalog.get(name)

        if bundled is not None:
            if not _replaceable(bundled):
                errors.append(
                    f"{shown} names the instruction piece {name!r}, whose text OSPREY "
                    f"computes from settings; it cannot be replaced.\n"
                    f"  Change the settings it is computed from"
                    + (f" ({', '.join(bundled.settings)})" if bundled.settings else "")
                    + ", or rename the file to add a piece of your own."
                )
                continue
            extra_keys = sorted(set(frontmatter) - {PIECE_BASED_ON_KEY})
            if extra_keys:
                # A copy with no ``based_on`` is the form releases before pieces
                # wrote, and the one form ``osprey init --revalidate`` rewrites.
                rewrite = (
                    ""
                    if PIECE_BASED_ON_KEY in frontmatter
                    else ", or run `osprey init --revalidate`, which rewrites the file with "
                    f"only {PIECE_BASED_ON_KEY}"
                )
                errors.append(
                    f"{shown} replaces the body of OSPREY's {name!r} piece, whose frontmatter "
                    f"carries only {PIECE_BASED_ON_KEY}; it sets {', '.join(extra_keys)}.\n"
                    f"  Remove those keys{rewrite}: the copy keeps who reads the piece, when "
                    f"and where. Rename the file to add a piece of your own instead."
                )
                continue
            replaced[name] = bundled
            texts[name] = PieceText(text=text, target=target)
            continue

        unknown = sorted(set(frontmatter) - set(NEW_PIECE_KEYS))
        if unknown:
            errors.append(
                f"{shown} adds the piece {name!r}, whose frontmatter may set "
                f"{', '.join(NEW_PIECE_KEYS)}; it also sets {', '.join(unknown)}.\n"
                f"  Remove those keys"
                + (
                    f" ({PIECE_BASED_ON_KEY} belongs only on a copy of an OSPREY piece, "
                    f"named as that piece)"
                    if PIECE_BASED_ON_KEY in unknown
                    else ""
                )
                + "."
            )
            continue
        audience = frontmatter.get("audience", "everyone")
        read = frontmatter.get("read", "always")
        description = frontmatter.get("description") or _first_line(body)
        logins = frontmatter.get("logins")
        problems: list[str] = []
        # A new piece lives in CLAUDE.md or a skill; shared helper text is OSPREY's.
        if audience not in PIECE_AUDIENCES:
            problems.append(f"audience {audience!r} is not {' or '.join(PIECE_AUDIENCES)}")
        if read not in PIECE_READS:
            problems.append(f"read {read!r} is not {' or '.join(PIECE_READS)}")
        elif read == "on-demand" and audience != "main":
            problems.append(
                "read on-demand is only for audience main (a skill of the main session)"
            )
        if not isinstance(description, str):
            problems.append("description must be one line of text")
        elif not description.strip():
            problems.append("its body has no line of text for a description; set description")
        if logins is not None and not (
            isinstance(logins, list) and logins and all(isinstance(x, str) and x for x in logins)
        ):
            problems.append("logins must be a non-empty list of login names")
        if problems:
            errors.append(
                f"{shown}: " + "; ".join(problems) + ".\n"
                "  Fix the frontmatter, or drop the key for its default "
                "(audience everyone, read always, the first line, every login)."
            )
            continue
        if logins is not None and login is not None and login not in logins:
            continue
        home = f"skill:{name}" if read == "on-demand" else "claude-md"
        extras.append(
            InstructionPiece(
                name=name,
                kind="authored",
                condition=None,
                readers=piece_readers(audience, read, (home,)),
                source=target,
                description=description,
                owner="deployment",
            )
        )
        texts[name] = PieceText(text=text, target=target)

    if errors:
        return None, errors
    # Only the people whose text the render holds: a card without one leaves
    # the render as it was, whichever render the card runs.
    people = tuple(p for p in people if f"{RESERVED_PIECE_PREFIX}{p}" in texts)
    if not replaced and not extras:
        return DeploymentPieces(catalog, (), {}, catalog, login, people, web_terminal_base), []

    rows = [
        replace(piece, kind="authored") if piece.name in replaced else piece
        for piece in catalog.all()
    ]
    helpers = {
        ref.removeprefix("helper:")
        for piece in rows
        for ref in piece.homes
        if ref.startswith("helper:")
    }
    skills = {
        home.removeprefix("skill:")
        for piece in (*rows, *extras)
        for home in piece.homes
        if home.startswith("skill:")
    }
    merged = InstructionPieceCatalog(rows, helpers=helpers, skills=skills)
    try:
        # The new pieces are judged by the same row rules as the bundled ones.
        InstructionPieceCatalog(extras, helpers=helpers, skills=skills)
    except ValueError as exc:
        return None, [f"{display_path('rules')}/: {exc}."]
    placed = InstructionPieceCatalog([*rows, *extras], helpers=helpers, skills=skills)
    return (
        DeploymentPieces(merged, tuple(extras), texts, placed, login, people, web_terminal_base),
        [],
    )


def _context_pieces(
    profile_dir: Path,
    catalog: Any,
    people: tuple[str, ...],
    replaced: dict[str, Any],
    texts: dict[str, Any],
    extras: list[Any],
) -> list[str]:
    """Read ``agent/context/`` into *replaced*, *texts* and *extras*; the problems found.

    ``base.md`` replaces the body of the bundled :data:`WEB_TERMINAL_BASE_PIECE`
    (frontmatter: ``based_on`` only), like any copy of a bundled piece. Each
    person's ``<person>/extra.md`` is the piece ``person-<person>``: read by
    the main session, always, in the render that person's card runs, through
    the import of :mod:`osprey.cli.templates.person_text`, never composed into
    ``CLAUDE.md``. Whether the person may have such a text at all is the
    convention check's question
    (:func:`~osprey.cli.build_profile_person.person_context_errors`).
    """
    from osprey.agent_runner.build_artifacts.catalog import (
        _PIECE_NAME,
        InstructionPiece,
        authored_text_problems,
        piece_readers,
    )

    from .build_persistence import PieceText

    root = profile_dir / _PER_USER_CONVENTION.source
    errors: list[str] = []
    slots: list[tuple[str, Path, tuple[str, ...]]] = [
        (WEB_TERMINAL_BASE_PIECE, context_baseline_slot(root), (CONTEXT_BASELINE_FILENAME,))
    ]
    slots += [
        (
            f"{RESERVED_PIECE_PREFIX}{person}",
            root / person / PERSON_TEXT_FILENAME,
            (person, PERSON_TEXT_FILENAME),
        )
        for person in sorted(people)
    ]
    for name, path, parts in slots:
        if not path.is_file():
            continue
        shown = display_path(PER_USER_CONTEXT_DIRNAME, *parts)
        text = path.read_text(encoding="utf-8")
        frontmatter, body = _read_frontmatter(text)
        bundled = catalog.get(name) if name == WEB_TERMINAL_BASE_PIECE else None
        if name == WEB_TERMINAL_BASE_PIECE and bundled is None:
            continue  # this OSPREY ships no shared base piece to replace
        allowed = {PIECE_BASED_ON_KEY} if bundled is not None else set()
        if frontmatter is None or set(frontmatter) - allowed:
            errors.append(
                f"{shown} may carry "
                + (f"only {PIECE_BASED_ON_KEY} in its frontmatter" if allowed else "no frontmatter")
                + ".\n  Remove the block between the --- lines"
                + (f", keeping {PIECE_BASED_ON_KEY}." if allowed else ".")
            )
            continue
        if not body.strip():
            errors.append(
                f"{shown} has no text: an instruction piece with an empty body would "
                f"place nothing.\n  Write the text, or delete the file."
            )
            continue
        problems = authored_text_problems(body)
        if problems:
            errors += [f"{shown}: {problem}.\n  Remove it." for problem in problems]
            continue
        if not _PIECE_NAME.match(name):
            errors.append(
                f"{shown}: {parts[0]!r}'s text is the instruction piece {name!r}, and a piece "
                f"name is lower-case words joined by single hyphens.\n"
                f"  Spell the person's roster name without '_' or '--', or delete the file."
            )
            continue
        texts[name] = PieceText(text=text, target=shown)
        if bundled is not None:
            replaced[name] = bundled
            continue
        extras.append(
            InstructionPiece(
                name=name,
                kind="authored",
                condition=None,
                readers=piece_readers("main", "always", ("claude-md",)),
                source=shown,
                description=_first_line(body),
                owner=f"person:{parts[0]}",
            )
        )
    return errors


def bundled_piece_target(name: str) -> str:
    """Where a deployment's copy of the bundled authored piece *name* is written.

    The shared web-terminal base is copied to ``agent/context/base.md``, beside
    the per-person texts; every other piece to ``agent/rules/<name>.md``.
    """
    if name == WEB_TERMINAL_BASE_PIECE:
        return display_path(PER_USER_CONTEXT_DIRNAME, CONTEXT_BASELINE_FILENAME)
    return display_path("rules", f"{name}.md")


def deployment_piece_problems(profile_dir: Path, *, catalog: Any = None) -> list[str]:
    """Why the profile's ``agent/rules/`` files cannot be instruction pieces.

    Args:
        profile_dir: The profile root directory.
        catalog: The piece catalog; the bundled one when omitted.

    Returns:
        One message per refused file, each naming the file and the fix; empty
        when every file is a piece.
    """
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    _, errors = _scan_deployment_pieces(
        profile_dir, catalog=catalog or instruction_pieces(), login=None
    )
    return errors


def load_deployment_pieces(
    profile_dir: Path,
    *,
    catalog: Any = None,
    login: str | None = None,
    people: Iterable[str] = (),
    web_terminal_base: bool = False,
) -> DeploymentPieces:
    """Read the profile's ``agent/rules/<name>.md`` files as instruction pieces.

    A file named for a bundled authored piece, or for a bundled rule, replaces
    that piece's body only: the row keeps every other field, so the piece is
    placed where, when and for whom the bundled one is. Its frontmatter carries
    only ``based_on``. Any other name adds an authored piece owned by the
    deployment, whose frontmatter may set ``audience`` (default everyone),
    ``read`` (default always; on-demand gives it its own skill),
    ``description`` (default the first line of the body) and ``logins``
    (default every login).

    Args:
        profile_dir: The profile root directory.
        catalog: The piece catalog; the bundled one when omitted.
        login: The login being built; a new piece whose ``logins`` leaves it
            out is not loaded. ``None`` loads every piece.
        people: The people whose own texts the render holds: each one's
            ``agent/context/<person>/extra.md`` is then the piece
            ``person-<person>``. A render that does not name a person carries
            no text of theirs.
        web_terminal_base: The render is a web-terminal login that reads the
            shared base text (:attr:`DeploymentPieces.web_terminal_base`).

    ``agent/context/base.md`` replaces the body of the bundled shared base
    piece, ``web-terminal-base``, the way a copy in ``agent/rules/`` does.

    Returns:
        The pieces. Whether a copy's ``based_on`` is stale is a fact of the
        pieces record (:func:`deployment_piece_drift_line`).

    Raises:
        BuildProfileError: Listing every refused file with its fix: a name
            that is not kebab-case or starts ``person-``, a copy of a piece
            OSPREY computes, frontmatter keys the file may not set, an empty
            body, or Jinja delimiters.
    """
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    pieces, errors = _scan_deployment_pieces(
        profile_dir,
        catalog=catalog or instruction_pieces(),
        login=login,
        people=tuple(sorted(set(people))),
        web_terminal_base=web_terminal_base,
    )
    if errors:
        raise BuildProfileError(
            f"Instruction pieces in {display_path('rules')}/ are invalid "
            f"({len(errors)} problem(s)):\n" + "\n".join(f"- {error}" for error in errors)
        )
    assert pieces is not None
    return pieces


def deployment_piece_drift_line(record: Mapping[str, Any]) -> str | None:
    """The build's drift report: the copies taken from an older OSPREY text.

    Read from the pieces record, the one place a copy's drift is decided: its
    rows marked ``drifted``.

    Args:
        record: The render's pieces record.

    Returns:
        One line naming the stale copies and the fix, or ``None`` when none is.
    """
    drifted = [row["target"] for row in record.get("pieces", ()) if row.get("drifted")]
    if not drifted:
        return None
    noun = "copy is" if len(drifted) == 1 else "copies are"
    return (
        f"{len(drifted)} instruction piece {noun} based on an older OSPREY text: "
        f"{', '.join(drifted)} — compare with the installed text, then update based_on"
    )


def partition_context_users(
    profile_dir: Path, roster: Iterable[str]
) -> tuple[list[str], list[str], list[str]]:
    """Split per-user context directories against the build's resolved roster.

    Args:
        profile_dir: The profile root directory.
        roster: Web-terminal user names the build resolved.

    Returns:
        ``(matched, missing, departed)`` — roster users with a context
        directory, roster users whose directory the build should seed, and context
        directories for users no longer on the roster (warn and skip).
    """
    root = profile_dir / _PER_USER_CONVENTION.source
    present = (
        {
            entry.name
            for entry in root.iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
        }
        if root.is_dir()
        else set()
    )
    wanted = set(roster)
    return sorted(wanted & present), sorted(wanted - present), sorted(present - wanted)


def plan_convention_copies(profile_dir: Path) -> list[ConventionCopy]:
    """Plan every copy a profile's convention directories imply.

    Args:
        profile_dir: The profile root directory.

    Returns:
        Planned copies, sorted by destination. Directory-shaped categories
        yield one entry per named directory; markdown and mirror categories
        yield one entry per file. A convention of instruction pieces yields
        none, and neither does the per-user context: its texts are pieces
        the build places into ``CLAUDE.md``
        (:func:`load_deployment_pieces`).
    """
    copies: list[ConventionCopy] = []
    for convention in CONVENTION_DIRS:
        root = profile_dir / convention.source
        if convention.pieces or convention.per_user or not root.is_dir():
            continue

        if convention.shape is EntryShape.DIRECTORY:
            for entry in root.iterdir():
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                copies.append(
                    ConventionCopy(
                        category=convention.key,
                        source=entry,
                        destination=destination_for(f"{convention.key}/{entry.name}"),
                        is_directory=True,
                    )
                )
            continue

        for path in _iter_files(root, include_hidden=convention.shape is EntryShape.MIRROR):
            rel = path.relative_to(root).as_posix()
            copies.append(
                ConventionCopy(
                    category=convention.key,
                    source=path,
                    destination=destination_for(f"{convention.key}/{rel}"),
                    is_directory=False,
                )
            )

    return sorted(copies, key=lambda copy: copy.destination)


def profile_artifact_lists(profile: Any) -> dict[str, list[Any]]:
    """A profile's list fields that select convention artifacts, by field name.

    Args:
        profile: A :class:`~osprey.cli.build_profile_model.BuildProfile`, or
            anything carrying the same list attributes.

    Returns:
        Each field in :data:`SELECTED_CONVENTION_SOURCES` to its entries; a
        field the profile does not carry reads as empty.
    """
    return {
        field: list(getattr(profile, field, None) or []) for field in SELECTED_CONVENTION_SOURCES
    }


def split_convention_selection(
    field_name: str, names: Iterable[Any]
) -> tuple[list[Any], list[str]]:
    """Split one list field into its library names and its own-artifact selections.

    A bare entry names a built-in library artifact; an entry spelled with the
    field's convention directory (``skills/beam-check`` under ``skills:``,
    ``output-styles/terse`` under ``output_styles:``) names the profile's own
    artifact. A field with no convention directory returns every entry as a
    library name.

    Args:
        field_name: The profile list field (``skills``, ``output_styles``, ...).
        names: The field's entries.

    Returns:
        ``(library, own)``: the entries the artifact library renders, and the
        directory-prefixed selections, each in list order.
    """
    key = SELECTED_CONVENTION_SOURCES.get(field_name)
    library: list[Any] = []
    own: list[str] = []
    for name in names:
        if key is not None and isinstance(name, str) and name.startswith(f"{key}/"):
            own.append(name)
        else:
            library.append(name)
    return library, own


def _library_file_stem(field_name: str, name: str) -> str | None:
    """The path-relative name a deployment file replacing library artifact *name* has.

    Every library short name is its file's own name except a hook's, which is
    selected by a readable name (``writes-check``) while the file it renders is
    named by the filename the render wires (``osprey_writes_check.py``).
    """
    if field_name != "hooks":
        return name
    from .templates.artifact_library import resolve_artifact

    try:
        return resolve_artifact("hooks", name).name
    except (ValueError, OSError):
        return None


def convention_selections(lists: Mapping[str, Iterable[Any]]) -> frozenset[str]:
    """The deployment's own artifacts a resolved profile's lists select.

    Only a path selects one (``skills/beam-check``). A bare entry always means
    the library artifact, even when the deployment ships a file of the same
    name: that file renders only where its path is named, and there it replaces
    the library one. A facility hook is selected by its declaration instead
    (:func:`render_convention_selections`).

    Args:
        lists: A profile's list fields by name; fields with no convention
            directory are ignored.

    Returns:
        Each path entry — the spelling the build names a planned copy by
        (``rules/facility``, ``hooks/osprey_limits.py`` — :func:`ownership_name`),
        so a copy is selected exactly when its name is in this set.
    """
    selected: set[str] = set()
    for field_name in SELECTED_CONVENTION_SOURCES:
        selected.update(split_convention_selection(field_name, lists.get(field_name) or ())[1])
    return frozenset(selected)


#: The hook event that gates a tool call. A hook on it is a guard, and guards
#: are a floor: every one in force on the deployment's render reaches every
#: login render.
GUARD_EVENT = "PreToolUse"

_CLAUDE_CODE_HOOKS = ("claude_code", "hooks")


def declared_hooks(config: Mapping[str, Any]) -> dict[str, list[Any]]:
    """Every ``claude_code.hooks.<event>`` declaration in *config*, by event.

    Nested and dotted spellings (``claude_code: {hooks: {...}}``,
    ``claude_code.hooks.PreToolUse``) are read alike, in the order they appear.

    Args:
        config: A profile's ``config:`` block.

    Returns:
        Each event to its entries, a bare filename or a mapping with ``hook``.
    """
    found: dict[str, list[Any]] = {}

    def walk(node: Mapping[str, Any], prefix: tuple[str, ...]) -> None:
        for key, value in node.items():
            path = (*prefix, *str(key).split("."))
            if len(path) == 3 and path[:2] == _CLAUDE_CODE_HOOKS:
                if isinstance(value, list):
                    found.setdefault(path[2], []).extend(value)
            elif (
                len(path) < 3
                and path == _CLAUDE_CODE_HOOKS[: len(path)]
                and isinstance(value, Mapping)
            ):
                walk(value, path)

    if isinstance(config, Mapping):
        walk(config, ())
    return found


def declared_hook_path(entry: Any) -> str | None:
    """``hooks/<file>`` for one ``claude_code.hooks.<event>`` entry, or ``None``."""
    ref = entry.get("hook") if isinstance(entry, Mapping) else entry
    if not isinstance(ref, str) or not ref.strip():
        return None
    name = ref.strip()
    return name if name.startswith("hooks/") else f"hooks/{name}"


def declared_hook_paths(config: Mapping[str, Any]) -> frozenset[str]:
    """The deployment hook files *config*'s ``claude_code.hooks`` declarations wire."""
    return frozenset(
        path
        for entries in declared_hooks(config).values()
        for path in map(declared_hook_path, entries)
        if path is not None
    )


def render_convention_selections(profile: Any) -> frozenset[str]:
    """The deployment's own artifacts one resolved render carries.

    Its lists' path entries (:func:`convention_selections`), and every hook file
    a ``claude_code.hooks`` declaration in its config wires: a facility hook is
    copied wherever its declaration is in force, and nowhere else.

    Args:
        profile: A resolved :class:`~osprey.cli.build_profile_model.BuildProfile`.
    """
    config = getattr(profile, "config", None)
    declared = declared_hook_paths(config) if isinstance(config, Mapping) else frozenset()
    return convention_selections(profile_artifact_lists(profile)) | declared


@lru_cache(maxsize=1)
def library_guard_hooks() -> frozenset[str]:
    """The library hooks that run on :data:`GUARD_EVENT`, by short name."""
    from .templates.artifact_library import hook_events, list_artifacts, resolve_artifact

    return frozenset(
        name
        for name in list_artifacts("hooks")
        if GUARD_EVENT in hook_events(resolve_artifact("hooks", name))
    )


def library_entry_shadow(field_name: str, entry: Any) -> str | None:
    """The path a deployment file replacing the library artifact *entry* would be named by.

    Args:
        field_name: The profile list field.
        entry: One bare entry of it.

    Returns:
        ``skills/diagnose`` for ``diagnose`` under ``skills:``,
        ``hooks/osprey_writes_check.py`` for ``writes-check`` under ``hooks:``;
        ``None`` for a path entry, a field with no convention directory, or a
        hook name the library does not carry. Whether the file exists is the
        caller's question.
    """
    key = SELECTED_CONVENTION_SOURCES.get(field_name)
    if key is None or not isinstance(entry, str) or entry.startswith(f"{key}/"):
        return None
    stem = _library_file_stem(field_name, entry)
    return f"{key}/{stem}" if stem else None


def library_name_for(name: str) -> str | None:
    """The library artifact the deployment artifact *name* (``rules/safety``) replaces.

    Args:
        name: A path entry, as the build names a planned copy.

    Returns:
        The library short name a file at that path stands in for (``safety``,
        ``writes-check`` for ``hooks/osprey_writes_check.py``), or ``None`` when
        the library carries no artifact of that name.
    """
    key = name.partition("/")[0]
    field_name = next((f for f, k in SELECTED_CONVENTION_SOURCES.items() if k == key), None)
    if field_name is None:
        return None
    from .templates.artifact_library import list_artifacts

    try:
        library = list_artifacts(field_name)
    except (ValueError, OSError):
        return None
    return next(
        (entry for entry in library if library_entry_shadow(field_name, entry) == name), None
    )


def replaces_library_artifact(name: str) -> bool:
    """Whether the deployment artifact *name* (``rules/safety``) is named like a library one.

    Such a file, where its path is named, renders in place of the library
    artifact of that name.
    """
    return library_name_for(name) is not None


def library_selection(field_name: str, names: Iterable[Any]) -> list[Any]:
    """The library artifacts one list selects, a path that replaces one included.

    A path naming the deployment's copy of a library artifact
    (``hooks/osprey_writes_check.py``) REPLACES that artifact in the render: it
    is selected for everything that reads library names — wiring, the write-gate
    and posture checks, the manifest, the brief — and the deployment's file
    only supplies the content at its destination. A path with no library
    counterpart is the deployment's alone and selects nothing here.

    Args:
        field_name: The profile list field.
        names: Its entries.

    Returns:
        The bare entries, then the library name of each replacing path, in
        list order, without repeats.
    """
    library, own = split_convention_selection(field_name, names)
    selected = list(library)
    for path in own:
        name = library_name_for(path)
        if name is not None and name not in selected:
            selected.append(name)
    return selected


def shadowed_library_entries(field_name: str, names: Iterable[Any]) -> dict[str, str]:
    """The bare entries of one list whose library artifact a path entry also renders.

    Args:
        field_name: The profile list field.
        names: Its entries.

    Returns:
        Each such bare entry to the path entry that lands on the same file
        (``{"facility": "rules/facility"}``).
    """
    if field_name not in SELECTED_CONVENTION_SOURCES:
        return {}
    library, own = split_convention_selection(field_name, names)
    paths = set(own)
    found: dict[str, str] = {}
    for name in library:
        path = library_entry_shadow(field_name, name)
        if path is not None and path in paths:
            found[name] = path
    return found


def _rule_requiring(entry: str) -> str | None:
    """The always-read instructions whose row ships the library skill path *entry* replaces.

    A row ships the skills it requires with it; a deployment skill of the same
    name would ship in their place.
    """
    from osprey.agent_runner.build_artifacts import BuildArtifactCatalog

    for row in BuildArtifactCatalog.default().all_artifacts():
        category, _, name = row.canonical_name.partition("/")
        if category == "rules" and entry in row.requires:
            return name
    return None


def convention_selection_errors(profile_dir: Path, lists: Mapping[str, Iterable[Any]]) -> list[str]:
    """Refuse a path entry that names nothing, or that a bare entry duplicates.

    Args:
        profile_dir: The profile root the convention directories sit in.
        lists: The profile's list fields by name.

    Returns:
        One message per path entry that names no artifact, names one of another
        directory (``agents/orbit`` under ``skills:``), renders the same file
        as a bare entry in the same list (``facility`` beside
        ``rules/facility``), replaces a library skill an always-read rule
        requires (the rule would send the agent to the deployment's text), or
        is a hook that replaces no OSPREY hook — a facility hook is wired, and
        so copied, by its declaration alone.
    """
    field_for = {key: field for field, key in SELECTED_CONVENTION_SOURCES.items()}
    errors: list[str] = []
    for field_name, key in SELECTED_CONVENTION_SOURCES.items():
        entries = list(lists.get(field_name) or ())
        for entry in entries:
            if not isinstance(entry, str) or "/" not in entry:
                continue
            head, _, tail = entry.partition("/")
            if head != key:
                if head in field_for:
                    errors.append(
                        f"{field_name}: {entry!r} names a {head}/ artifact. "
                        f"List it under {field_for[head]}: instead."
                    )
                continue
            if not tail or tail.endswith("/") or ".." in PurePosixPath(tail).parts:
                errors.append(f"{field_name}: {entry!r} names no artifact.")
                continue
            shape = _BY_KEY[key].shape
            path = profile_dir / _BY_KEY[key].source / tail
            if shape is EntryShape.MARKDOWN:
                path = path.with_name(f"{path.name}.md")
            found = path.is_dir() if shape is EntryShape.DIRECTORY else path.is_file()
            if not found:
                shown = path.relative_to(profile_dir).as_posix()
                shown += "/" if shape is EntryShape.DIRECTORY else ""
                errors.append(f"{field_name}: {entry!r} — there is no {shown} beside the profile.")
                continue
            if field_name == "skills" and (rule := _rule_requiring(entry)) is not None:
                name = PurePosixPath(tail).name
                errors.append(
                    f"{field_name}: {entry!r} (agent/skills/{tail}/) replaces OSPREY's "
                    f"{name!r} skill, which ships with its {rule!r} instructions. Rename the "
                    f"directory and its entry, e.g. agent/skills/<facility>-{name}/ listed as "
                    f"'skills/<facility>-{name}'."
                )
            if field_name == "hooks" and not replaces_library_artifact(entry):
                errors.append(
                    f"{field_name}: {entry} replaces no OSPREY hook; wire it with a "
                    "claude_code.hooks declaration instead (it is copied wherever that "
                    "declaration applies)"
                )
        for bare, own in shadowed_library_entries(field_name, entries).items():
            # Two artifacts for one file: the build would render one and
            # silently overwrite it with the other.
            shape = _BY_KEY[key].shape
            destination = destination_for(f"{own}.md" if shape is EntryShape.MARKDOWN else own)
            errors.append(
                f"{field_name}: {bare!r} and {own!r} both render {destination}. Keep one: "
                f"{bare!r} for OSPREY's, {own!r} for the deployment's own."
            )
    return errors


def unselected_convention_artifacts(profile_dir: Path, selected: Collection[str]) -> list[str]:
    """The profile's own list-selected artifacts that no selection names.

    Args:
        profile_dir: The profile root.
        selected: The union of :func:`render_convention_selections` over
            every render this repo builds.

    Returns:
        Their names (``skills/beam-check``), sorted. Each reaches no render.
    """
    keys = set(SELECTED_CONVENTION_SOURCES.values())
    names = {
        ownership_name(copy.destination, is_directory=copy.is_directory)
        for copy in plan_convention_copies(profile_dir)
        if copy.category in keys
    }
    return sorted(names - set(selected))


def unknown_root_entries(profile_dir: Path, extra_known: Iterable[str] = ()) -> list[str]:
    """Return profile-root entries that are neither known nor exempt.

    Exempt: dot-prefixed entries, ``README*``, ``LICENSE*``, and ``docs/`` — a
    profile is a directory someone keeps in version control and documents.

    Args:
        profile_dir: The profile root directory.
        extra_known: Additional names the caller knows about (a profile whose
            profile filename differs from the default).

    Returns:
        Sorted names, each a candidate typo of a convention directory.
    """
    known = KNOWN_ROOT_ENTRIES | set(extra_known)
    return sorted(
        entry.name
        for entry in profile_dir.iterdir()
        if entry.name not in known
        and not entry.name.startswith(".")
        and entry.name not in _ROOT_WARNING_EXEMPT_NAMES
        and not entry.name.startswith(_ROOT_WARNING_EXEMPT_PREFIXES)
    )


def warn_unknown_root_entries(profile_dir: Path, extra_known: Iterable[str] = ()) -> list[str]:
    """Warn about unrecognized repo-root entries and return their names.

    A misspelled root directory (``tier/`` for ``tiers/``) is otherwise
    silent: nothing reads it, so nothing complains, and the artifacts simply
    never reach the build.

    The other way to arrive here is not a typo at all: a facility's own
    directory (``ioc/``, ``nginx/``) sitting beside ``profile.yml``. Under the
    four-zone layout the repo root *is* the profile root, so there is nowhere
    to nest such a directory away to — the remedy is to move it into the
    channel that carries it, or to accept that it stays out of the render and
    travels in the container images as source, which for repo-local material is
    the correct outcome. The two causes read identically
    from here — one entry or twenty, all unknown — so the message names both
    remedies rather than guessing which one applies.
    """
    unknown = unknown_root_entries(profile_dir, extra_known)
    if unknown:
        logger.warning(
            "  Repo root has %d unrecognized top-level entry/entries: %s\n"
            "     Nothing renders them into the project — check for a typo.\n"
            "     Convention directories: %s\n"
            "     %s is the repo root and the profile root at once: profile.yml and\n"
            "     the material it names sit here, beside the generated %s/ and %s/\n"
            "     zones. Nothing nests — there is no profile/ subdirectory to move\n"
            "     them into.\n"
            "     If an entry is meant to reach the deployment, move it into the\n"
            "     channel that carries it — a convention directory above, or %s/ for\n"
            "     a verbatim copy. If it is repo-local material the deployment does\n"
            "     not need, it stays out of the rendered project, but every\n"
            "     container image carries it as part of the repo's source.",
            len(unknown),
            ", ".join(unknown),
            ", ".join(f"{display_path(key)}/" for key in CONVENTION_SOURCES),
            profile_dir,
            BUILD_OUTPUT_DIR,
            STATE_DIR,
            display_path(PROJECT_MIRROR_DIR),
        )
    return unknown
