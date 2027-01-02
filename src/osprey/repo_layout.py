"""The deployment root's layout, declared once.

A deployment repo is laid out in entries at its root: ``profile.yml`` and the
source material it names, the convention directories the build renders, the
secrets, the generated zones, the repo's own Claude Code files and the shell
``osprey init`` writes once. Every table that names one of those entries — the
zone tables, the known-root set, the paths executed code may not write, init's
categories, the image-exclusion set, the layer directories — is a view of
:data:`ROOT_ENTRIES`, computed by the module that owns the table at its own
import. A layout change is an edit to a row here, never to a list of call sites.

Each row separates three things, so that a path can change without changing a
key or a label. ``key`` is the entry's identity: hash and drift labels,
profile list prefixes, artifact names and render attributes are keyed by it.
``path`` is its location relative to the deployment root, and may be nested
(``agent/rules``). The display forms (:func:`display_path`,
:func:`listing_name`) are how a message or a listing names it.

An earlier release kept some of these entries elsewhere. A repo that still
holds them there is brought forward by ``osprey upgrade``, whose entries carry
their own move tables; no row describes an old place, and no build reads one.
:data:`PROTECTED_FORMER_NAMES` keeps the old top-level names closed to executed
code and the agent's edits, and :data:`FORMER_FACILITY_DIR`,
:data:`FORMER_BOOT_UNIT` and :data:`FORMER_BOOT_HOOK` name what another checkout
or the host may still point at.

A source the build copies into the render carries its place there
(:attr:`RootEntry.render`, :attr:`RootChild.render`), so the render is
assembled from declared sources only (:func:`rendered_sources`).

Children are named paths inside a row (:data:`ROOT_CHILDREN`): the CI verifier
inside ``scripts``, the canopy library inside ``web``. A child follows its
parent wherever the parent resolves, and is in no zone table. A child's key
names its role, lowercase words joined by hyphens (``verify-script``,
``canopy-library``), and never spells its file: the key survives the child
moving or being renamed.

Each row states what it is for once (:attr:`RootEntry.purpose`). A convention
row's purpose is the description the convention directory carries; no table
restates it.

The contract every reader relies on
-----------------------------------
:data:`ROOT_ENTRIES` and :data:`ROOT_CHILDREN` are the only layout state; the
former names beside them are plain literals no function reads. Every function
reads the two tables when called; nothing here builds an index or a derived
constant at import. A test that needs another layout rebinds
:data:`ROOT_ENTRIES` to a :func:`with_paths` result before any consumer is
imported, and every consumer's tables follow.

Declaration order is observable: each ordered table is the rows of one role,
in declaration order. A row that carries two ordered roles ties those two
orders together at that row: ``web-terminal-context`` is both a convention and
an entry init replaces, so every other row of either role stays on its own
side of it. Rows that share no ordered role may be interleaved freely.

This module is a leaf below ``osprey.cli`` and loads no YAML library, so the
runtime layers, the python executor and the repo resolver can import it within
their import budgets. It reads the render directory and the env-chain file
names from :mod:`osprey_connectors`, which owns them; every other root name is
spelled here, and the module that exports the name aliases the row.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from osprey_connectors.dotenv import ENV_LOCAL_FILENAME, ENV_SHARED_FILENAME
from osprey_connectors.workspace import BUILD_DIR_NAME

__all__ = [
    "FORMER_BOOT_HOOK",
    "FORMER_BOOT_UNIT",
    "FORMER_FACILITY_DIR",
    "PROTECTED_FORMER_NAMES",
    "ROOT_CHILDREN",
    "ROOT_ENTRIES",
    "EntryKind",
    "InitRole",
    "RenderedSource",
    "RootChild",
    "RootEntry",
    "Zone",
    "check_layout",
    "child",
    "child_display_path",
    "child_path",
    "child_render_path",
    "convention_rows",
    "display_path",
    "entry",
    "image_excluded_rows",
    "layer_rows",
    "listing_name",
    "non_convention_source_rows",
    "paths",
    "render_path",
    "rendered_sources",
    "rows_in_zone",
    "rows_with_init",
    "top_level_names",
    "watchdogs_source_dir",
    "with_paths",
    "zoned_rows",
]


class EntryKind(StrEnum):
    """What an entry is on disk."""

    FILE = "file"
    DIRECTORY = "directory"
    #: A directory or a file standing in for one (``.git`` is a directory in a
    #: clone and a gitfile in a worktree). Listed without a trailing slash.
    EITHER = "either"


class Zone(StrEnum):
    """The zone an entry belongs to. An entry no zone table lists has none."""

    #: Tracked and operator-edited: the profile and everything it names.
    #: Executed code may not write here.
    SOURCE = "source"
    #: Git-ignored and durable.
    SECRETS = "secrets"
    #: Git-ignored and written by OSPREY: the render and the state zone.
    GENERATED = "generated"
    #: The repo's own Claude Code files, for whoever edits the repo; never
    #: rendered and never in an image.
    CLAUDE_CODE = "claude-code"


class InitRole(StrEnum):
    """What ``osprey init`` does with an entry. An entry it never names has none."""

    #: Owned by a materialization: held aside and replaced by ``--force``.
    REPLACED = "replaced"
    #: Authored when absent and never rewritten.
    WRITE_ONCE = "write-once"
    #: Emitted by the scaffolding engine under its marker contract.
    SCAFFOLDED = "scaffolded"
    #: Copied out of the app bundle on a repo's first-ever materialization only.
    SEEDED = "seeded"
    #: The convention directory holding the facility rule init renders.
    FACILITY_RULE = "facility-rule"
    #: Named by init's promise and never written by it.
    UNTOUCHED = "untouched"


@dataclass(frozen=True, slots=True)
class RootEntry:
    """One entry at the deployment root and every role it plays."""

    #: Stable identity. Labels, profile list prefixes and render attributes are
    #: keyed by it, so none of them changes when the entry moves.
    key: str
    #: Location relative to the deployment root: POSIX, no leading or trailing
    #: slash, possibly nested.
    path: str
    kind: EntryKind
    #: What the entry is for, stated once. A convention row's purpose is the
    #: description its convention directory carries.
    purpose: str
    zone: Zone | None = None
    #: The build renders it as a convention directory.
    convention: bool = False
    init: InitRole | None = None
    #: Never copied into a container image by the fixed-name rule. The repo's
    #: Claude Code files, the ``.env`` names and ``.dockerignore`` are left out
    #: by the staging rule's other clauses, not by this flag.
    image_excluded: bool = False
    #: The kind word a layer directory's files are read as, else ``None``.
    layer_kind: str | None = None
    #: Where the build copies this source to, relative to the render directory,
    #: else ``None``: the build does not copy it as a declared source.
    render: str | None = None


@dataclass(frozen=True, slots=True)
class RootChild:
    """A named path inside a row, which follows its parent wherever it resolves."""

    #: The ``key`` of the row this child sits inside.
    parent: str
    #: The child's role, lowercase words joined by hyphens; never its file name.
    key: str
    #: Location relative to the parent: POSIX, no leading or trailing slash.
    path: str
    purpose: str
    #: Where the build copies this child to, relative to the render directory,
    #: else ``None``.
    render: str | None = None


class RenderedSource(NamedTuple):
    """One source the build copies into the render, and where it lands there."""

    #: The row's key, or ``<row>:<child>`` for a child.
    key: str
    #: The source, relative to the deployment root.
    source_rel: str
    #: Where it lands, relative to the render directory.
    render_rel: str


_FILE = EntryKind.FILE
_DIR = EntryKind.DIRECTORY

#: Every entry a table of the deployment root names. Entries known only through
#: an exemption rule (a dot prefix, a ``README``/``LICENSE`` prefix, ``docs``) and
#: entries a profile key names have no row.
ROOT_ENTRIES: tuple[RootEntry, ...] = (
    RootEntry(
        "profile.yml",
        "profile.yml",
        _FILE,
        "The deployment's profile; its presence makes a directory a deployment root.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        "providers.yml",
        "providers.yml",
        _FILE,
        "The provider catalog the build renders into the API providers.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        "facility",
        "facility",
        _DIR,
        "The facility description: devices, channels, simulation and knowledge.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
        render="data/facility",
    ),
    RootEntry(
        "web",
        "web",
        _DIR,
        "The web content the build serves: canopy panels and landing pages.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        "tiers",
        "tiers",
        _DIR,
        "The login files laid over the profile, one per login.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
        layer_kind="tier",
    ),
    RootEntry(
        "users",
        "users",
        _DIR,
        "The person files, one <name>.yml each, laid over that person's login.",
        zone=Zone.SOURCE,
        init=InitRole.UNTOUCHED,
        image_excluded=True,
    ),
    RootEntry(
        "apps",
        "apps",
        _DIR,
        "The applications, one directory each.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        ".osprey",
        ".osprey",
        _DIR,
        "What OSPREY records about the repo for itself, such as the saved preset output.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        "triggers.yml",
        "triggers.yml",
        _FILE,
        "The resolved trigger configuration the dispatch block points at.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        "rules",
        "agent/rules",
        _DIR,
        "Instruction pieces, built into CLAUDE.md, helpers and skills",
        zone=Zone.SOURCE,
        convention=True,
        init=InitRole.FACILITY_RULE,
    ),
    RootEntry(
        "skills",
        "agent/skills",
        _DIR,
        "Agent skills (one directory per skill)",
        zone=Zone.SOURCE,
        convention=True,
    ),
    RootEntry(
        "agents",
        "agent/agents",
        _DIR,
        "Subagent definitions",
        zone=Zone.SOURCE,
        convention=True,
    ),
    RootEntry(
        "commands",
        "agent/commands",
        _DIR,
        "Slash commands",
        zone=Zone.SOURCE,
        convention=True,
    ),
    RootEntry(
        "output-styles",
        "agent/output-styles",
        _DIR,
        "Output styles",
        zone=Zone.SOURCE,
        convention=True,
    ),
    RootEntry(
        "hooks",
        "agent/hooks",
        _DIR,
        "Claude Code hook scripts",
        zone=Zone.SOURCE,
        convention=True,
    ),
    RootEntry(
        "web-terminal-context",
        "agent/context",
        _DIR,
        "Per-user web-terminal context (one directory per user, plus a shared base.md)",
        zone=Zone.SOURCE,
        convention=True,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        ".env.example",
        ".env.example",
        _FILE,
        "The template of the secrets the deployment needs.",
        zone=Zone.SECRETS,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        "watchdogs",
        "agent/watchdogs",
        _DIR,
        "The watchdogs' instructions and references, one directory per watchdog.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        "code_review",
        "agent/code_review",
        _DIR,
        "The code reviewer's prompt and material.",
        zone=Zone.SOURCE,
        init=InitRole.REPLACED,
    ),
    RootEntry(
        "mcp_servers",
        "agent/mcp_servers",
        _DIR,
        "Facility MCP server sources (one directory per server)",
        zone=Zone.SOURCE,
        convention=True,
        init=InitRole.SEEDED,
    ),
    RootEntry(
        "services",
        "ops/services",
        _DIR,
        "Facility-owned compose services (one directory per service)",
        zone=Zone.SOURCE,
        convention=True,
    ),
    RootEntry(
        "project",
        "ops/project",
        _DIR,
        "Verbatim mirror onto the project root (escape hatch)",
        zone=Zone.SOURCE,
        convention=True,
    ),
    RootEntry(
        "profiles",
        "profiles",
        _DIR,
        "The host-variant overlays of the profile.",
        zone=Zone.SOURCE,
    ),
    RootEntry(
        "matplotlibrc",
        "matplotlibrc",
        _FILE,
        "The matplotlib style of the plotting tools' plots.",
        zone=Zone.SOURCE,
    ),
    RootEntry(
        "stylelib",
        "stylelib",
        _DIR,
        "The matplotlib style files that plotting code names by path.",
        zone=Zone.SOURCE,
    ),
    RootEntry(
        "scripts",
        "ops/scripts",
        _DIR,
        "Scripts the scaffolding verbs emit, such as the CI verifier and the boot hook.",
        zone=Zone.SOURCE,
    ),
    RootEntry(
        "osprey.service",
        "ops/osprey.service",
        _FILE,
        "The systemd boot unit the scaffolding verb emits.",
        zone=Zone.SOURCE,
    ),
    RootEntry(
        ".dockerignore",
        ".dockerignore",
        _FILE,
        "The repo files kept out of the deployment's images.",
        zone=Zone.SOURCE,
    ),
    RootEntry(
        ".gitignore",
        ".gitignore",
        _FILE,
        "The repo's ignore rules for the generated and secrets zones.",
        init=InitRole.WRITE_ONCE,
    ),
    RootEntry(
        ENV_SHARED_FILENAME,
        ENV_SHARED_FILENAME,
        _FILE,
        "The tracked, non-secret half of the environment chain.",
        init=InitRole.WRITE_ONCE,
    ),
    RootEntry(
        "README.md",
        "README.md",
        _FILE,
        "The repo's own readme.",
        init=InitRole.WRITE_ONCE,
    ),
    RootEntry(
        "ci-extra.yml",
        "ops/ci-extra.yml",
        _FILE,
        "The deployment's own additions to the generated CI pipeline.",
        zone=Zone.SOURCE,
        init=InitRole.WRITE_ONCE,
    ),
    RootEntry(
        ".gitlab-ci.yml",
        ".gitlab-ci.yml",
        _FILE,
        "The CI pipeline the scaffolding engine emits.",
        init=InitRole.SCAFFOLDED,
    ),
    RootEntry(
        ENV_LOCAL_FILENAME,
        ENV_LOCAL_FILENAME,
        _FILE,
        "The host's secrets, the local half of the environment chain.",
        zone=Zone.SECRETS,
        init=InitRole.UNTOUCHED,
    ),
    RootEntry(
        ".git",
        ".git",
        EntryKind.EITHER,
        "Git's own directory, or the gitfile of a worktree.",
        init=InitRole.UNTOUCHED,
        image_excluded=True,
    ),
    RootEntry(
        "var",
        "var",
        _DIR,
        "The durable state zone, which survives every build.",
        zone=Zone.GENERATED,
        init=InitRole.UNTOUCHED,
        image_excluded=True,
    ),
    RootEntry(
        BUILD_DIR_NAME,
        BUILD_DIR_NAME,
        _DIR,
        "The render, re-created by every build.",
        zone=Zone.GENERATED,
        init=InitRole.UNTOUCHED,
        image_excluded=True,
    ),
    RootEntry(
        ".osprey-compose.yml",
        ".osprey-compose.yml",
        _FILE,
        "The merged compose document a deploy writes.",
        image_excluded=True,
    ),
    RootEntry(
        "CLAUDE.md",
        "CLAUDE.md",
        _FILE,
        "Claude Code instructions for whoever edits the repo.",
        zone=Zone.CLAUDE_CODE,
    ),
    RootEntry(
        "CLAUDE.local.md",
        "CLAUDE.local.md",
        _FILE,
        "Host-local Claude Code instructions for whoever edits the repo.",
        zone=Zone.CLAUDE_CODE,
    ),
    RootEntry(
        ".claude",
        ".claude",
        _DIR,
        "Claude Code settings for whoever edits the repo.",
        zone=Zone.CLAUDE_CODE,
    ),
    RootEntry(
        ".mcp.json",
        ".mcp.json",
        _FILE,
        "Claude Code MCP servers for whoever edits the repo.",
        zone=Zone.CLAUDE_CODE,
    ),
)

#: Named paths inside a row. A child resolves under its row's path at the repo
#: root.
ROOT_CHILDREN: tuple[RootChild, ...] = (
    RootChild(
        "scripts",
        "verify-script",
        "verify.sh",
        "The CI verifier the scaffolding engine emits.",
    ),
    RootChild(
        "scripts",
        "boot-hook",
        "osprey-boot-hook.sh",
        "The boot hook the systemd scaffolding emits.",
    ),
    RootChild(
        "web",
        "canopy-library",
        "canopy/library",
        "The facility's canopy panel library.",
        render="data/canopy/library",
    ),
    RootChild(
        "web",
        "canopy-collections",
        "canopy/collections",
        "The facility's canopy collections.",
        render="data/canopy/collections",
    ),
    RootChild(
        "web",
        "canopy-theme",
        "canopy/theme",
        "The facility's canopy theme.",
        render="data/canopy/theme",
    ),
    RootChild(
        "web",
        "landing",
        "landing",
        "The pages the web terminal's landing screen shows.",
        render="data/landing",
    ),
    RootChild(
        "var",
        "runtime",
        "runtime",
        "Material the deployment mints at start, such as certificates; never hashed or staged.",
    ),
)

#: The top-level names earlier releases kept source material under. A repo
#: ``osprey upgrade`` has not brought forward still holds them, and the upgrade
#: carries what lies there into the live sources, so executed code and the
#: agent's edits stay out of them exactly as they stay out of the live
#: source-zone names. This is a protection list, not a layout: nothing is read
#: from these names, and a name leaves it only when no repo can hold it.
PROTECTED_FORMER_NAMES: tuple[str, ...] = (
    "personas",  # retired-spelling
    "data",
    "rules",
    "skills",
    "agents",
    "commands",
    "output-styles",
    "hooks",
    "web-terminal-context",
    "watchdogs",
    "mcp_servers",
    "services",
    "project",
    "scripts",
    "osprey.service",
    "ci-extra.yml",
)

#: Where an earlier release kept the ``facility`` row. A repo ``osprey upgrade``
#: has not brought forward, or a machine repository on its own release, still
#: holds its facility tree here.
FORMER_FACILITY_DIR = "data/facility"

#: Where an earlier release kept the boot unit and the boot hook. The host's
#: installed unit and crontab name them in full, and no repo change edits those.
FORMER_BOOT_UNIT = "osprey.service"
FORMER_BOOT_HOOK = "scripts/osprey-boot-hook.sh"


# --- lookup ----------------------------------------------------------------------


def entry(key: str) -> RootEntry:
    """The row whose ``key`` is *key*.

    Raises:
        KeyError: No row has that key.
    """
    for row in ROOT_ENTRIES:
        if row.key == key:
            return row
    raise KeyError(f"no deployment-root entry has the key {key!r}")


def child(parent: str, key: str) -> RootChild:
    """The child *key* of the row *parent*.

    Raises:
        KeyError: The row has no such child.
    """
    for row in ROOT_CHILDREN:
        if row.parent == parent and row.key == key:
            return row
    raise KeyError(f"the deployment-root entry {parent!r} has no child {key!r}")


# --- selection -------------------------------------------------------------------


def rows_in_zone(zone: Zone) -> tuple[RootEntry, ...]:
    """The rows of *zone*, in declaration order."""
    return tuple(row for row in ROOT_ENTRIES if row.zone is zone)


def convention_rows() -> tuple[RootEntry, ...]:
    """The rows the build renders as convention directories, in declaration order."""
    return tuple(row for row in ROOT_ENTRIES if row.convention)


def rows_with_init(role: InitRole) -> tuple[RootEntry, ...]:
    """The rows ``osprey init`` treats as *role*, in declaration order."""
    return tuple(row for row in ROOT_ENTRIES if row.init is role)


def zoned_rows() -> tuple[RootEntry, ...]:
    """The rows that belong to a zone, in declaration order."""
    return tuple(row for row in ROOT_ENTRIES if row.zone is not None)


def non_convention_source_rows() -> tuple[RootEntry, ...]:
    """The source-zone rows the build does not render as conventions, in declaration order."""
    return tuple(row for row in ROOT_ENTRIES if row.zone is Zone.SOURCE and not row.convention)


def image_excluded_rows() -> tuple[RootEntry, ...]:
    """The rows never copied into a container image by their fixed name."""
    return tuple(row for row in ROOT_ENTRIES if row.image_excluded)


def layer_rows() -> tuple[RootEntry, ...]:
    """The live layer directories, in declaration order (their listing order)."""
    return tuple(row for row in ROOT_ENTRIES if row.layer_kind is not None)


def paths(rows: Iterable[RootEntry]) -> tuple[str, ...]:
    """The live path of each row, in the order given."""
    return tuple(row.path for row in rows)


def rendered_sources() -> tuple[RenderedSource, ...]:
    """Every declared source the build copies into the render, rows first, each in declaration order.

    A child's source is its parent row's path joined with the child's own.
    """
    return _rendered(ROOT_ENTRIES, ROOT_CHILDREN)


def _rendered(
    rows: Iterable[RootEntry], children: Iterable[RootChild]
) -> tuple[RenderedSource, ...]:
    rows = tuple(rows)
    parents = {row.key: row.path for row in rows}
    return (
        *(RenderedSource(row.key, row.path, row.render) for row in rows if row.render is not None),
        *(
            RenderedSource(
                f"{item.parent}:{item.key}", f"{parents[item.parent]}/{item.path}", item.render
            )
            for item in children
            if item.parent in parents and item.render is not None
        ),
    )


def render_path(key: str) -> str:
    """Where the build copies the row *key*, relative to the render directory.

    Raises:
        KeyError: No row has the key, or the row is not copied into the render.
    """
    render = entry(key).render
    if render is None:
        raise KeyError(f"{key} is not copied into the render")
    return render


def child_render_path(parent: str, key: str) -> str:
    """Where the build copies the child *key* of *parent*, relative to the render directory.

    Raises:
        KeyError: No such child, or the child is not copied into the render.
    """
    render = child(parent, key).render
    if render is None:
        raise KeyError(f"{parent}:{key} is not copied into the render")
    return render


def top_level_names(rows: Iterable[RootEntry]) -> tuple[str, ...]:
    """The first segment of each row's path, once each, in first-seen order.

    What a nested entry occupies at the deployment root: ``agent/rules`` and
    ``agent/watchdogs`` both answer ``agent``.
    """
    return tuple(dict.fromkeys(row.path.split("/", 1)[0] for row in rows))


# --- display and location --------------------------------------------------------


def display_path(key: str, *parts: str) -> str:
    """How a message names the row *key*, or a path inside it, relative to the root.

    ``display_path("rules", "x.md")`` is the row's path joined with ``x.md``.
    """
    return "/".join((entry(key).path, *parts))


def listing_name(row: RootEntry) -> str:
    """The row as a listing names it: a directory carries a trailing slash."""
    return f"{row.path}/" if row.kind is EntryKind.DIRECTORY else row.path


def child_path(parent_dir: Path, parent: str, key: str) -> Path:
    """The child *key* joined to *parent_dir*, wherever the row *parent* resolved."""
    return parent_dir.joinpath(*child(parent, key).path.split("/"))


def child_display_path(parent: str, key: str, *parts: str) -> str:
    """How a message names the child, or a path inside it, relative to the root.

    The parent row's path joined with the child's own, then with *parts*:
    ``child_display_path("web", "landing", "notice.md")``.
    """
    return display_path(parent, child(parent, key).path, *parts)


def watchdogs_source_dir(repo_root: Path) -> Path:
    """The directory under *repo_root* that holds the authored ``<name>/`` watchdogs.

    The source side only: the render's watchdogs directory and the profile key
    that enables them are named elsewhere and do not follow this row.
    """
    return repo_root.joinpath(*entry("watchdogs").path.split("/"))


# --- substitution and invariants -------------------------------------------------


def with_paths(new_paths: Mapping[str, str]) -> tuple[RootEntry, ...]:
    """A copy of :data:`ROOT_ENTRIES` with the named rows' paths replaced.

    Keys, roles and order are unchanged. The result is checked by
    :func:`check_layout` against the current children.

    Raises:
        KeyError: A key names no row.
        ValueError: The substituted layout breaks an invariant.
    """
    unknown = set(new_paths) - {row.key for row in ROOT_ENTRIES}
    if unknown:
        raise KeyError(f"no deployment-root entry has the key(s) {sorted(unknown)}")
    rows = tuple(
        replace(row, path=new_paths[row.key]) if row.key in new_paths else row
        for row in ROOT_ENTRIES
    )
    check_layout(rows, ROOT_CHILDREN)
    return rows


def _relative_posix_problem(path: str) -> str | None:
    if not path:
        return "is empty"
    if path.startswith("/") or path.endswith("/"):
        return "has a leading or trailing slash"
    if "\\" in path:
        return "is not a POSIX path"
    if any(segment in ("", ".", "..") for segment in path.split("/")):
        return "has an empty, '.' or '..' segment"
    return None


def _nested_pairs(values: Iterable[str]) -> list[tuple[str, str]]:
    """Each ``(inner, outer)`` pair where *inner* lies strictly inside *outer*, once."""
    unique = list(dict.fromkeys(values))
    return [
        (inner, outer)
        for inner in unique
        for outer in unique
        if PurePosixPath(outer) in PurePosixPath(inner).parents
    ]


def check_layout(rows: Iterable[RootEntry], children: Iterable[RootChild] = ()) -> None:
    """Raise when *rows* and *children* do not describe one consistent layout.

    Keys are unique; paths are relative POSIX paths and unique; no path lies
    inside another; a convention or layer row is a source-zone directory; every
    child names a directory row as its parent, and a parent's children have
    unique keys and unique paths, none inside another; an image-excluded row is
    a single segment. A render path is a relative POSIX path declared once and
    lies inside no other render path.

    Raises:
        ValueError: Naming every broken invariant, each overlapping pair once.
    """
    rows = tuple(rows)
    problems: list[str] = []

    def _duplicates(values: Iterable[str]) -> list[str]:
        return sorted(value for value, count in Counter(values).items() if count > 1)

    if dup := _duplicates(row.key for row in rows):
        problems.append(f"duplicate keys {dup}")

    live = [row.path for row in rows]
    problems.extend(
        f"path {path!r} {problem}"
        for path in live
        if (problem := _relative_posix_problem(path)) is not None
    )
    if dup := _duplicates(live):
        problems.append(f"paths declared twice {dup}")
    problems.extend(f"{inner!r} lies inside {outer!r}" for inner, outer in _nested_pairs(live))
    for row in rows:
        if not (row.convention or row.layer_kind is not None):
            continue
        if row.zone is not Zone.SOURCE:
            problems.append(f"{row.key!r} is a convention or layer row outside the source zone")
        if row.kind is not EntryKind.DIRECTORY:
            problems.append(f"{row.key!r} is a convention or layer row that is not a directory")
    problems.extend(
        f"{row.key!r} is kept out of an image as one top-level name of the root, "
        f"so its path {row.path!r} must be a single segment"
        for row in rows
        if row.image_excluded and "/" in row.path
    )

    directories = {row.key for row in rows if row.kind is EntryKind.DIRECTORY}
    children = tuple(children)
    for item in children:
        if item.parent not in directories:
            problems.append(f"child {item.key!r} names {item.parent!r}, not a directory row")
        if (problem := _relative_posix_problem(item.path)) is not None:
            problems.append(f"child path {item.path!r} {problem}")
    if dup := _duplicates(f"{item.parent}:{item.key}" for item in children):
        problems.append(f"duplicate children {dup}")
    for parent in dict.fromkeys(item.parent for item in children):
        own = [item.path for item in children if item.parent == parent]
        if dup := _duplicates(own):
            problems.append(f"children of {parent!r} share the path(s) {dup}")
        problems.extend(
            f"child path {inner!r} of {parent!r} lies inside {outer!r}"
            for inner, outer in _nested_pairs(own)
        )

    problems.extend(_render_problems(rows, children))

    if problems:
        raise ValueError("inconsistent deployment-root layout: " + "; ".join(problems))


def _render_problems(rows: tuple[RootEntry, ...], children: tuple[RootChild, ...]) -> list[str]:
    """What is wrong with the render paths of *rows* and *children*."""
    rendered = _rendered(rows, children)
    problems = [
        f"render path {source.render_rel!r} of {source.key!r} {problem}"
        for source in rendered
        if (problem := _relative_posix_problem(source.render_rel)) is not None
    ]
    renders = [source.render_rel for source in rendered]
    if dup := sorted(path for path, count in Counter(renders).items() if count > 1):
        problems.append(f"render paths declared twice {dup}")
    problems.extend(
        f"render path {inner!r} lies inside the render path {outer!r}"
        for inner, outer in _nested_pairs(renders)
    )
    return problems
