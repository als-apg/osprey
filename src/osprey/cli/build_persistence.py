"""Render-tree persistence for the build pipeline.

Everything that writes into the freshly rendered tree that isn't a service
injector: config overrides, convention-tree application + its
scaffold-ownership registration, and persisting profile MCP servers / artifact
extension types into ``config.yml``.

Nothing here preserves anything across a build, and nothing here makes a git
repository. The render is ``build/`` — output, wiped and re-made whole by every
build — and the durable state sits outside it, in the repo's own ``.env``,
``var/`` and ``.git``. A pre-clear that preserves is therefore meaningless
(there is nothing in the render to keep) and a nested repository is actively
wrong (the repo is the git boundary).
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

if TYPE_CHECKING:
    from .profile_conventions import ConventionCopy

from osprey import repo_layout
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.logger import get_logger

from .phase_reporter import report_step

logger = get_logger("build")


def _apply_config_overrides(project_path: Path, config_dict: dict[str, Any]) -> None:
    """Apply dot-notation config overrides to the project's config.yml.

    Whatever the profile's ``config:`` block says the render carries, and
    nothing else. There is no longer a subtraction step here: a deployment that
    wants no graph store deletes its ``services.graphdb.*`` keys and the
    ``graphdb`` entry from ``deployed_services`` in ``profile.yml``, so the
    store never enters the render in the first place. Undoing a template's
    injection after the fact — what the bare ``services.graphdb:`` override
    used to mean — has no injection left to undo.

    The one thing the block says that no render carries is a roster entry's
    ``password``. It is a deploy input, read from the profile by ``osprey up``;
    a rendered ``config.yml`` is mounted into every container.
    """
    from osprey.deployment.web_terminals.roster import without_roster_passwords
    from osprey.utils.config_writer import config_update_fields

    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found at %s. Skipping the config overrides.", config_path)
        return
    config_update_fields(config_path, without_roster_passwords(config_dict))


#: The facility description, as the profile's rules convention directory and
#: the framework template each spell it. The relative path is the profile's
#: copy under the deployment root: a deployment piece that replaces the
#: bundled ``facility`` piece's body.
FACILITY_RULE_NAME = "facility"
FACILITY_RULE_RELPATH = PurePosixPath(repo_layout.display_path("rules", f"{FACILITY_RULE_NAME}.md"))
FACILITY_RULE_SOURCE = "claude_code/claude/rules/facility.md"


def ensure_profile_facility_rule(profile_dir: Path) -> str | None:
    """Give the profile its own copy of the facility description, once.

    The facility description is the one rendered artifact a deployment is
    expected to rewrite in its own words, so the only copy of it must not live
    in ``build/`` — that tree is output, and ``rm -rf build`` is a supported
    thing to do to a repo. ``osprey init`` copies the bundled authored source
    into the profile's ``agent/rules/`` convention directory in piece form: its
    body, placeholders unfilled, under ``based_on``, the base fact of the
    bundled source.

    Does nothing when the profile already has the file.

    Args:
        profile_dir: The profile root — the repo, for a deployment.

    Returns:
        A line naming what was written, or ``None`` when the profile already
        had the file.
    """
    from .templates.manager import TemplateManager

    source = profile_dir / FACILITY_RULE_RELPATH
    if source.exists():
        return None

    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    from .templates.claude_code import bundled_base_fact, piece_form

    jinja_env = TemplateManager().jinja_env
    loader = jinja_env.loader
    piece = instruction_pieces().get(FACILITY_RULE_NAME)
    if loader is None or piece is None:
        raise RuntimeError(f"OSPREY ships no {FACILITY_RULE_NAME} rule to seed from")
    bundled, _, _ = loader.get_source(jinja_env, FACILITY_RULE_SOURCE)
    based_on = bundled_base_fact(piece)
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(piece_form(bundled, based_on), encoding="utf-8")
    return f"Wrote the facility description to {FACILITY_RULE_RELPATH} — edit it there"


#: The pieces record: one JSON file at the render root, beside
#: ``settings-sources.json``, listing every instruction piece of the render.
#: The settings page and ``facility_description`` read only this file.
PIECES_RECORD_FILENAME = "instruction-pieces.json"
#: The record's shape version; a reader refuses any other.
PIECES_RECORD_SCHEMA = 3
#: The settings-page section whose copy holds the record's plain words.
ASSISTANT_SECTION = "assistant"


@dataclass(frozen=True)
class PieceText:
    """A piece's text read from a file outside the bundle.

    Attributes:
        text: The whole file, frontmatter and all.
        target: Where the text lives, relative to the deployment root
            (``agent/rules/<name>.md``, ``agent/context/<user>/extra.md``, ...).
    """

    text: str
    target: str


def piece_words() -> Mapping[str, Any]:
    """The plain words the pieces record carries: the Assistant page section's copy.

    The page and the record read one set of words, in the config-key manifest:
    each condition's ``only_with`` line and ``absent`` reason, each setting in
    plain words, the title of each bundled text with no heading of its own,
    ``no_text`` for a text the build gives nothing here, and ``person_title``.
    """
    from osprey.settings_registry import registry

    (section,) = (s for s in registry().sections if s.id == ASSISTANT_SECTION)
    return section.copy


#: Leading template statements and comments, which are not text a reader sees.
_LEADING_TEMPLATE_TAGS = re.compile(r"\A(?:\s*\{[%#].*?[%#]\})+", re.DOTALL)


def has_own_heading(text: str) -> bool:
    """Whether *text* opens with a Markdown heading of its own.

    Blank lines and template statements before the first line are skipped.
    """
    return _LEADING_TEMPLATE_TAGS.sub("", text, count=1).lstrip().startswith("#")


def pieces_record(
    jinja_env,
    ctx: Mapping[str, Any],
    *,
    catalog=None,
    extra_pieces: Iterable[Any] = (),
    texts: Mapping[str, PieceText] | None = None,
    login: str | None = None,
    person: str | None = None,
    web_terminal_base: bool = False,
    skills: Iterable[str] | None = None,
) -> dict[str, Any]:
    """The pieces record of one render: a row per instruction piece, in order.

    Rows come in catalog order, then *extra_pieces* (deployment and person
    pieces) in the order given. Each row states the piece's catalog fields,
    its ``readers`` (each reader with its ``home``, the piece's ``position``
    among that home's pieces, and when it reads it) and, for this login:

    - ``present``: the piece's condition holds for *ctx*;
    - ``body``: the text the login's assistant is given, placeholders filled
      (display only); empty when the piece is not present;
    - ``source``: an authored piece's text without frontmatter, placeholders
      unfilled; ``None`` for a generated piece;
    - ``source_hash``: the base fact of ``source``;
    - ``based_on``: the base fact a deployment copy names in its frontmatter;
    - ``drifted``: ``based_on`` is set and differs from the bundled source's
      base fact;

    and, so a screen derives nothing, in the plain words of
    :func:`piece_words`:

    - ``shown``: ``"text"`` for a present authored piece, ``"settings"`` for a
      present generated piece (made from settings, no editor), ``"absent"``
      for a piece this login has no text of;
    - ``only_with``: the condition as a plain "only ..." line; ``None``
      without one;
    - ``absent``: why an absent piece is absent; ``None`` otherwise;
    - ``settings_words``: the settings the piece is made from, in plain words;
    - ``title``: a plain label for a piece whose text has no heading of its
      own; ``None`` when it has one;
    - ``owner``: ``"deployment"`` for the shared web-terminal base when the
      deployment replaces it; the catalog's owner otherwise;
    - each reader's ``installed``: for a skill reader, whether the skill is
      installed for this login (``None`` when *skills* is not given); ``None``
      for any other reader.

    Args:
        jinja_env: The environment whose loader serves ``claude_code/<source>``.
        ctx: The render context the conditions and bodies read.
        catalog: The piece catalog; the bundled one when omitted.
        extra_pieces: Pieces outside the catalog, each with a text in *texts*.
        texts: Text by piece name. For a catalog piece it is a deployment copy
            replacing the bundled body; for an extra piece it is the piece.
        login: The login the render is for, recorded so a later regen of the
            render loads that login's pieces; ``None`` for every login.
        person: The person the render is for, recorded so a later regen
            loads that person's own text; ``None`` for a login's own render.
        web_terminal_base: The render reads the shared web-terminal base text,
            recorded so a later regen places it again.
        skills: The names of the skills installed for this login; ``None``
            when unknown.

    Returns:
        The record document.

    Raises:
        ValueError: Naming the piece, when a text names no authored piece, an
            extra piece shares a catalog name or has no text, or its condition
            or a setting has no plain words.
    """
    from osprey.agent_runner.build_artifacts.catalog import (
        InstructionPieceCatalog,
        fill_placeholders,
        home_orders,
        instruction_pieces,
    )

    from .profile_conventions import (
        WEB_TERMINAL_BASE_PIECE,
        _read_frontmatter,
        bundled_piece_target,
    )
    from .templates.claude_code import _FRONTMATTER, base_fact, render_piece

    catalog = catalog or instruction_pieces()
    words = piece_words()
    installed = None if skills is None else frozenset(skills)
    texts = dict(texts or {})
    extras = tuple(extra_pieces)
    names = set(catalog.names())

    for piece in extras:
        if piece.name in names:
            raise ValueError(f"Instruction piece {piece.name!r} is already a bundled piece")
        if piece.name not in texts:
            raise ValueError(f"Instruction piece {piece.name!r} has no text")
        names.add(piece.name)
    for name in texts:
        if name not in names:
            raise ValueError(f"Text for {name!r} names no instruction piece")
        bundled = catalog.get(name)
        if bundled is not None and bundled.kind != "authored":
            raise ValueError(
                f"Instruction piece {name!r} is generated; only an authored piece takes a text"
            )

    def row(piece, *, bundled: bool) -> dict[str, Any]:
        present = InstructionPieceCatalog.holds(piece, ctx)
        own = texts.get(piece.name)
        source: str | None = None
        target: str | None = None
        based_on: str | None = None
        drifted = False
        if own is not None:
            source = _FRONTMATTER.sub("", own.text, count=1)
            target = own.target
            based_on = (_read_frontmatter(own.text)[0] or {}).get("based_on") or None
            if bundled and based_on is not None:
                shipped, _, _ = jinja_env.loader.get_source(
                    jinja_env, f"claude_code/{piece.source}"
                )
                drifted = based_on != base_fact(shipped)
            body = fill_placeholders(source, ctx) if present else ""
        elif piece.kind == "authored":
            shipped, _, _ = jinja_env.loader.get_source(jinja_env, f"claude_code/{piece.source}")
            source = _FRONTMATTER.sub("", shipped, count=1)
            target = bundled_piece_target(piece.name)
            body = render_piece(jinja_env, piece, ctx) if present else ""
        else:
            body = render_piece(jinja_env, piece, ctx) if present else ""
        if source is not None:
            headed = has_own_heading(source)
        else:
            template, _, _ = jinja_env.loader.get_source(jinja_env, f"claude_code/{piece.source}")
            headed = has_own_heading(_FRONTMATTER.sub("", template, count=1))
        conditions = words["conditions"]
        if piece.condition is not None and piece.condition not in conditions:
            raise ValueError(
                f"Instruction piece {piece.name!r}: condition {piece.condition!r} has no plain words"
            )
        unworded = [s for s in piece.settings if s not in words["settings"]]
        if unworded:
            raise ValueError(
                f"Instruction piece {piece.name!r}: settings {unworded!r} have no plain words"
            )
        if not (present and body.strip()):
            shown = "absent"
            reason = conditions[piece.condition]["absent"] if not present else words["no_text"]
        else:
            shown = "settings" if piece.kind == "generated" else "text"
            reason = None
        title = None
        if not headed:
            if bundled:
                title = words["titles"].get(piece.name) or piece.description
            elif (piece.owner or "").startswith("person:"):
                title = words["person_title"]
            else:
                title = piece.description or None
        owner = piece.owner
        if piece.name == WEB_TERMINAL_BASE_PIECE and own is not None:
            owner = "deployment"
        return {
            "name": piece.name,
            "readers": [
                {
                    "reader": reader.reader,
                    "home": reader.home,
                    "position": orders[reader.home].index(piece.name),
                    "read": reader.read,
                    "installed": (
                        reader.home.removeprefix("skill:") in installed
                        if installed is not None and reader.home.startswith("skill:")
                        else None
                    ),
                }
                for reader in piece.readers
            ],
            "kind": piece.kind,
            "shown": shown,
            "condition": piece.condition,
            "only_with": conditions[piece.condition]["only_with"] if piece.condition else None,
            "absent": reason,
            "title": title,
            "safety": piece.safety,
            "description": piece.description,
            "owner": owner,
            "settings": list(piece.settings),
            "settings_words": list(dict.fromkeys(words["settings"][s] for s in piece.settings)),
            "continues": getattr(piece, "continues", None),
            "target": target,
            "present": present,
            "body": body,
            "source": source,
            "source_hash": base_fact(source) if source is not None else None,
            "based_on": based_on,
            "drifted": drifted,
        }

    orders = home_orders((*catalog.all(), *extras))
    rows = [row(p, bundled=True) for p in catalog.all()]
    rows += [row(p, bundled=False) for p in extras]
    return {
        "schema": PIECES_RECORD_SCHEMA,
        "login": login,
        "person": person,
        "web_terminal_base": web_terminal_base,
        "pieces": rows,
    }


def read_pieces_record(render_dir: Path) -> dict[str, Any] | None:
    """The pieces record at the render root; ``None`` when there is none to read.

    A record of another schema, or a file that is not one, reads as none.
    """
    import json

    try:
        record = json.loads((render_dir / PIECES_RECORD_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("schema") != PIECES_RECORD_SCHEMA:
        return None
    return record


def write_pieces_record(render_dir: Path, record: Mapping[str, Any]) -> Path:
    """Write *record* to the render root as :data:`PIECES_RECORD_FILENAME`.

    Keys are sorted and the file ends in a newline, so the same record gives
    the same bytes.

    Returns:
        The path written.
    """
    import json

    path = render_dir / PIECES_RECORD_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


@dataclass
class ConventionApplication:
    """The outcome of applying a profile's convention tree to a project.

    Attributes:
        by_category: Number of copies made per convention key.
        seeded_users: Roster users whose profile context directory was created.
        departed_users: Profile context directories with no roster user left.
        owned_artifacts: ``scaffold.user_owned`` names for what the conventions
            actually copied (``rules/facility-ops``, ``skills/orbit-check``,
            ``services/foo`` — skills and services as whole directories, per
            their shape). Ownership registration works from this list — never
            from a directory scan, which would claim framework artifacts
            sharing the destination. Already post-exclude: a copy the resolved
            profile excluded is neither made nor listed.
    """

    by_category: dict[str, int] = field(default_factory=dict)
    seeded_users: list[str] = field(default_factory=list)
    departed_users: list[str] = field(default_factory=list)
    owned_artifacts: list[str] = field(default_factory=list)

    @property
    def copied(self) -> int:
        """Total number of files and directories copied."""
        return sum(self.by_category.values())


def _resolve_context_roster(project_path: Path) -> list[str]:
    """Read the web-terminal roster from the built project's resolved config.

    The roster is read back from ``config.yml`` rather than from the profile's
    ``config:`` block so it reflects everything that shaped it — app template,
    preset, profile, and ``--set`` overrides, all already applied by the time
    the conventions land. A disabled module has no roster: a render build
    switches ``modules.web_terminals`` off, which is what makes it skip
    per-user context entirely.

    Where the subtree comes from is this function's own; deriving names from it
    is :func:`~osprey.deployment.web_terminals.roster.roster_user_names`, the
    same call ``osprey init`` makes when it seeds the per-user context
    slots this copy fills.
    """
    from osprey.deployment.web_terminals.roster import as_dict, roster_user_names
    from osprey.utils.config_writer import load_config_document

    config_path = project_path / "config.yml"
    if not config_path.exists():
        return []

    modules = as_dict(as_dict(load_config_document(config_path)).get("modules"))
    return roster_user_names(modules.get("web_terminals"))


def _artifact_name(copy: ConventionCopy) -> str:
    """Category-qualified name of a convention artifact (``agents/orbit-writer``).

    The vocabulary render ``exclude:`` entries use to name convention-dir
    artifacts. The name keeps the full path below the convention's destination
    — markdown categories legitimately nest (``commands/osprey/scan``), and a
    basename would collapse same-stem artifacts in different namespaces — so
    for the ownable classes it *is* the ownership canonical, taken from
    :func:`ownership_canonical` rather than re-derived: one naming scheme, not
    two. Mirror files keep their full destination path for the same reason.
    """
    from .profile_conventions import PROJECT_MIRROR_DIR, convention_for

    if copy.category == PROJECT_MIRROR_DIR:
        return f"{copy.category}/{copy.destination}"
    canonical = ownership_canonical(copy)
    if canonical is not None:
        return canonical
    # What is left is the classes outside the ownership system — MCP servers
    # and per-user context (directories per user, plus the base.md baseline as
    # the one file copy) — so the only thing separating name from destination
    # is the convention's key (``mcp_servers/`` for ``_mcp_servers/``).
    convention = convention_for(copy.category)
    assert convention is not None  # planned copies always come from the table
    rel = PurePosixPath(copy.destination).relative_to(convention.destination).as_posix()
    return f"{copy.category}/{rel}"


def ownership_canonical(copy: ConventionCopy) -> str | None:
    """``scaffold.user_owned`` name for a convention copy, or ``None``.

    Ownership follows the DESTINATION, not the channel: anything landing under
    ``.claude/`` — including a ``project/`` mirror file that reaches there —
    is owned, because that is the tree a later render could rewrite or prune.
    ``services/`` directories are owned for the same reason. Everything else
    is outside the ownership system: MCP servers register through
    ``claude_code.servers``, per-user context (its ``base.md`` baseline
    included) is re-copied from the profile on every build after the framework
    installs its fallback, and mirror files landing outside ``.claude/`` are
    likewise final once the copy loop has run — no post-build render rewrites
    or prunes anything outside ``.claude/``, so there is nothing there for
    ownership to defend.

    This function answers only *whether* a copy is owned; how the name is
    spelled is :func:`~osprey.cli.profile_conventions.ownership_name`, the
    same rule the regen/prune reader applies, so writer and reader cannot
    disagree about what a registered name looks like.

    Public API: the web terminal's Scaffold Gallery derives ownership names
    through this same function so the spelling cannot drift from the build's.
    """
    from .profile_conventions import ownership_name

    dest = copy.destination
    if dest.startswith(".claude/") or copy.category == "services":
        return ownership_name(dest, is_directory=copy.is_directory)
    return None


def _apply_conventions(
    profile_dir: Path,
    project_path: Path,
    context_users: list[str] | None = None,
    *,
    extra_known: Iterable[str] = (),
    excluded: Collection[str] = frozenset(),
    selected: Collection[str] | None = None,
) -> ConventionApplication:
    """Apply the profile's convention directories into the built project.

    Each convention directory has exactly one destination (see
    :mod:`osprey.cli.profile_conventions`): markdown artifacts copy file by
    file, skills / services / MCP servers / per-user context copy as whole
    directories, and ``project/`` mirrors verbatim onto the project root.
    Directory copies *replace* their destination wholesale (``rmtree`` +
    ``copytree``) — nothing from a previous build survives inside one. Copies
    dereference symlinks and preserve mode and mtime (``copy2`` semantics);
    source validation rejects symlinks it sees escaping the profile, but its
    scan does not recurse into symlinked directories — treat it as pipeline
    coherence, not containment. The hard boundaries are the package-directory
    refusal below and the per-copy project-root containment check.

    Per-user context is the one roster-derived category. A roster user with no
    profile directory gets one seeded (in the *profile* — it is the source of
    truth, and the operator fills it in there); a profile directory for someone
    no longer on the roster is warned about and skipped, never copied and never
    deleted.

    The profile root must be operator-owned. A directory inside the installed
    osprey package — where ``--profile <bundled-preset>.yml`` would point —
    is refused by construction, regardless of how the build was invoked:
    reading conventions there would pick up neighbouring presets' files, and
    seeding per-user context would write into the wheel. The preset hash makes
    the same judgment by folding no convention material
    (:func:`~osprey.cli.build_profile_merge.compute_preset_hash`).

    Args:
        profile_dir: The profile root.
        project_path: Root of the built project.
        context_users: Resolved web-terminal roster. ``None`` or empty skips
            the per-user category.
        extra_known: Profile-root entry names the caller knows about beyond
            the defaults (a non-default profile filename), exempted from the unknown-entry warning.
        excluded: Category-qualified artifact names a resolved layer
            excludes (``agents/orbit-writer``). An excluded copy is skipped
            entirely — whatever it would have shadowed keeps the framework
            render — and never enters ``owned_artifacts``.
        selected: The qualified selections the render's resolved lists make
            (:func:`~osprey.cli.profile_conventions.convention_selections`). A
            skill, agent, rule, output style or hook outside it is not copied:
            those categories render only where a list names them. ``None``
            copies every one, for callers outside a profile render.

    Returns:
        What was applied, for the build's progress reporting and ownership
        registration.

    Raises:
        BuildProfileError: If any convention source is misshapen or the
            ``project/`` mirror writes a build-owned path.
    """
    import osprey
    from osprey.repo_layout import display_path

    from .profile_conventions import (
        CONVENTION_DIRS,
        PER_USER_CONTEXT_DIRNAME,
        PROJECT_MIRROR_DIR,
        SELECTED_CONVENTION_SOURCES,
        convention_source,
        partition_context_users,
        plan_convention_copies,
        replaces_library_artifact,
        validate_convention_sources,
        warn_unknown_root_entries,
    )

    package_root = Path(osprey.__file__).resolve().parent
    if profile_dir.resolve().is_relative_to(package_root):
        raise BuildProfileError(
            f"Profile directory {profile_dir} is inside the installed osprey package — "
            "the build never reads convention material from, or seeds context into, "
            "package directories. Materialize an operator-owned profile first: "
            "osprey init <dir> --preset <name>."
        )

    warn_unknown_root_entries(profile_dir, extra_known)
    validate_convention_sources(profile_dir)

    per_user_dir = profile_dir / convention_source(PER_USER_CONTEXT_DIRNAME)
    per_user_shown = display_path(PER_USER_CONTEXT_DIRNAME)
    result = ConventionApplication()
    roster = context_users or []
    if roster:
        _, missing, departed = partition_context_users(profile_dir, roster)
        result.departed_users = departed
        result.seeded_users = missing
        for user in missing:
            seeded = per_user_dir / user
            seeded.mkdir(parents=True, exist_ok=True)
            # An empty directory does not survive a git checkout, and a
            # profile is something operators keep in version control.
            (seeded / ".gitkeep").touch()

    entry_nouns = {convention.key: convention.entry_noun for convention in CONVENTION_DIRS}
    excluded_names = frozenset(excluded)
    selected_keys = frozenset(SELECTED_CONVENTION_SOURCES.values())
    project_root = project_path.resolve()
    for copy in plan_convention_copies(profile_dir):
        name = _artifact_name(copy)
        if name in excluded_names:
            # The resolved render excludes it: nothing is copied, so whatever
            # it would have shadowed keeps the framework render.
            logger.debug("Convention: %s excluded by the resolved profile", name)
            continue
        if selected is not None and copy.category in selected_keys and name not in selected:
            # A list-selected artifact renders only where the render's list
            # names it.
            logger.debug("Convention: %s not selected by this render", name)
            continue

        destination = (project_path / copy.destination).resolve()
        if not destination.is_relative_to(project_root):
            # Reachable when a destination path already exists as a symlink
            # pointing elsewhere (a previous build, or a hand-crafted project,
            # left e.g. `.claude/rules` linking outside the tree): resolve()
            # follows it, and a build must never write outside the project it
            # was asked to build.
            raise BuildProfileError(
                f"Convention destination escapes the project root: {copy.destination}"
            )

        # A list-selected artifact named like a library one stands in for it:
        # the library one is not selected here, so nothing was rendered to
        # overwrite, but it is still the framework's artifact being replaced.
        shadowed = destination.exists() or (
            copy.category in selected_keys and replaces_library_artifact(name)
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if copy.is_directory:
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(copy.source, destination)
        else:
            shutil.copy2(copy.source, destination)

        if shadowed:
            # Anything already at the destination was rendered by this build
            # (step 11 runs on a fresh or force-cleared tree).
            logger.debug(
                "  ↷ profile overrides framework %s '%s'", entry_nouns[copy.category], name
            )
        canonical = ownership_canonical(copy)
        if canonical is not None:
            result.owned_artifacts.append(canonical)

        result.by_category[copy.category] = result.by_category.get(copy.category, 0) + 1
        logger.debug("Convention: %s/… → %s", copy.category, copy.destination)

    if result.departed_users:
        logger.warning(
            "  %s/ has context for %d user(s) not on the roster: %s\n"
            "     They were skipped. Add them to modules.web_terminals.users, or remove "
            "the directory from the profile.",
            per_user_shown,
            len(result.departed_users),
            ", ".join(result.departed_users),
        )
    if result.seeded_users:
        # A write into the operator's own profile, outside build/: it stays in
        # the default view, as a step under the render phase.
        report_step(f"seeded {len(result.seeded_users)} empty context dir(s) in the profile")
        logger.debug(
            "Seeded empty context directories: %s",
            ", ".join(f"{per_user_shown}/{user}" for user in result.seeded_users),
        )
    if PROJECT_MIRROR_DIR in result.by_category:
        # As above: this one lands on the project root.
        report_step(
            f"mirrored {result.by_category[PROJECT_MIRROR_DIR]} file(s) onto the project root"
        )
    return result


def _register_convention_artifacts(project_path: Path, applied: ConventionApplication) -> int:
    """Register applied convention artifacts as user_owned in config.yml.

    The single-writer contract: a profile convention file wins over regen —
    :func:`~osprey.cli.templates.claude_code.is_user_owned` skips it and prune
    never unlinks it — and the Scaffold Gallery shows it as user-owned rather
    than "untracked." That holds for every ownable class alike: markdown
    artifacts per file, skills and services as whole directories (their shape).

    Registration works strictly from what the conventions copied
    (:attr:`ConventionApplication.owned_artifacts`) — never from scanning the
    destination directories, which also hold framework-rendered artifacts that
    must stay framework-owned.

    Deliberately writes ``config.yml`` only — no ``.osprey-manifest.json``
    ``user_owned`` entry, even for artifacts shadowing a catalog-listed
    framework render, where a ``framework_hash`` could be computed. The
    profile, not the project, is where a shadowed artifact is reconciled when
    the framework version moves; a claim-time drift signal would presume the
    project holds the durable edit. ``check_user_owned_drift`` therefore stays
    silent for convention-derived ownership by design.
    """
    from osprey.agent_runner.build_artifacts.ownership import update_config_add_user_owned

    if not (project_path / "config.yml").exists():
        return 0

    registered = 0
    for name in applied.owned_artifacts:
        if update_config_add_user_owned(project_path, name):
            registered += 1

    return registered


def _persist_mcp_servers(project_path: Path, mcp_servers: dict[str, Any]) -> None:
    """Persist profile MCP server definitions into config.yml's claude_code.servers.

    Servers are written in the format that ``_custom_server_from_spec()`` parses,
    so ``regenerate_claude_code()`` can reconstruct them into the rendered
    ``.mcp.json`` and ``settings.json``.  Placeholders like ``{project_root}``
    are preserved as-is — resolution happens during regen.
    """
    from osprey.utils.config_writer import anchored_put, load_config_document, save_config_document

    from .build_profile import McpServerDef

    config_path = project_path / "config.yml"
    data = load_config_document(config_path)

    # Collect the server specs first, then register them via anchored_put:
    # writing an empty ``servers:`` map and filling it afterwards would leave
    # any section comment trailing ``claude_code:`` anchored above the new
    # entries (rendering them under the next section's banner).
    specs: dict[str, dict[str, Any]] = {}
    for name, server in mcp_servers.items():
        if not isinstance(server, McpServerDef):
            continue

        spec: dict[str, Any] = {}
        if server.url:
            # Written explicitly (even for the default) so the rendered
            # config.yml states its wire transport instead of implying it —
            # _custom_server_from_spec() reads this key back during regen.
            spec["transport"] = server.transport
            spec["url"] = server.url
        else:
            # Stdio servers get no transport key: launching via 'command' IS
            # the transport, and load_profile rejects a declared one.
            if server.command:
                spec["command"] = server.command
            if server.args:
                spec["args"] = list(server.args)
            if server.env:
                spec["env"] = dict(server.env)
        if server.port is not None and server.url:
            # Emit a derived network block so non-Claude consumers
            # (compose-port checkers, integration-tests probes) can read
            # host/docker URLs without re-deriving them. The endpoint path
            # follows the declared url (an SSE server's stream is not /mcp).
            # NOTE: docker_url uses the MCP server's YAML key (`name`) as the
            # container hostname. This assumes the operator names the
            # docker-compose service identically to the mcp_servers entry
            # (e.g. mcp_servers.matlab → service: matlab). If they diverge,
            # docker_url will point at a non-existent host.
            path = urlparse(server.url).path or "/mcp"
            spec["network"] = {
                "port": int(server.port),
                "host_url": f"http://localhost:{server.port}{path}",
                "docker_url": f"http://{name}:{server.port}{path}",
            }
        if server.permissions:
            spec["permissions"] = dict(server.permissions)
        if server.hooks:
            spec["hooks"] = {event: list(presets) for event, presets in server.hooks.items()}
        if server.writes is not None:
            # An empty list is written too: it declares that no tool writes,
            # which is not the same as a server that declares no list.
            spec["writes"] = list(server.writes)
        if server.condition is not None:
            spec["condition"] = server.condition
        if server.app is not None:
            spec["app"] = server.app
        if server.confirms is not None:
            spec["confirms"] = list(server.confirms)

        specs[name] = spec

    if specs:
        if "claude_code" not in data:
            from ruamel.yaml import CommentedMap

            data["claude_code"] = CommentedMap()
        cc = data["claude_code"]
        if "servers" in cc:
            for name, spec in specs.items():
                # An entry already present carries the operator's (or a
                # layer's) ``enabled`` switch — e.g. a child profile that
                # inherits ``mcp_servers.X`` but sets
                # ``claude_code.servers.X.enabled: false``. The rebuilt spec
                # replaces the entry whole, so carry that one key across or
                # the server silently renders again.
                existing = cc["servers"].get(name)
                if isinstance(existing, dict) and "enabled" in existing:
                    spec["enabled"] = existing["enabled"]
                anchored_put(cc["servers"], name, spec)
        else:
            anchored_put(cc, "servers", specs)

    save_config_document(config_path, data)


def _persist_artifact_server(project_path: Path, overrides: dict[str, Any]) -> None:
    """Merge profile ``artifact_server`` overrides into config.yml's block.

    Scalar subkeys (``host``, ``port``, ``auto_launch``) replace the rendered
    defaults; ``extension_types`` entries are written into the block's
    ``extension_types`` submap, each viewer as the project-relative path the
    profile declared (the runtime resolves it against the project root).
    """
    from ruamel.yaml import CommentedMap

    from osprey.utils.config_writer import anchored_put, load_config_document, save_config_document

    config_path = project_path / "config.yml"
    data = load_config_document(config_path)

    if "artifact_server" not in data:
        # Root-level append: new top-level sections land at the file tail
        # by design (the template documents appended sections there).
        data["artifact_server"] = CommentedMap()
    block = data["artifact_server"]

    for key, value in overrides.items():
        if key != "extension_types":
            anchored_put(block, key, value)
    extension_types = {
        key: {field: spec[field] for field in ("label", "base_form", "viewer") if field in spec}
        for key, spec in (overrides.get("extension_types") or {}).items()
    }
    if extension_types:
        if isinstance(block.get("extension_types"), dict):
            for key, entry in extension_types.items():
                anchored_put(block["extension_types"], key, entry)
        else:
            anchored_put(block, "extension_types", extension_types)

    save_config_document(config_path, data)
