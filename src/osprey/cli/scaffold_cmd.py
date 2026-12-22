"""CLI subcommands for the generated half of a deployment repo.

Two jobs, one group, because both are about material a deployment repo
generates rather than authors:

* ``osprey scaffold ci`` emits the repo's CI pipeline and post-deploy health
  check from the profile's ``deploy:`` block — the same engine
  ``osprey init`` runs at creation, so a repo scaffolded years apart carries
  the same two files.
* ``osprey scaffold systemd`` emits the boot unit for the host the operator is
  standing on, through the same engine. It is a separate verb rather than a
  third file under ``ci`` because it is rendered from that machine's paths
  rather than from the profile alone, and because a repo deployed by hand or by
  the pipeline needs no unit at all.
* ``osprey scaffold list|claim|diff|unclaim`` inspect and take over the build
  artifacts a build renders into ``build/``.

Claiming is a *move into the source zone*: the profile is the source of truth
for what it builds, so an artifact an operator wants to own is moved out of the
disposable build zone and into the profile convention directory that owns its
destination, where the next build's convention scan registers it (see
:func:`osprey.cli.build_persistence._register_convention_artifacts`). Nothing
here writes ``scaffold.user_owned`` — a claim that edited the built config.yml
would be the second source of truth this design removes, and the next build
would wipe it with the zone it lives in.

Every verb here is repo-scoped: it takes the shared ``--repo`` and resolves
through :func:`osprey.cli.repo_resolver.find_repo_root`, so all of them act on
the repo the operator is standing in, whichever subdirectory that is.
"""

from __future__ import annotations

import difflib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import click

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog
from osprey.agent_runner.build_artifacts.ownership import (
    get_user_owned,
    update_config_remove_user_owned,
    update_manifest_remove_user_owned,
)
from osprey.cli.profile_conventions import (
    BUILD_OUTPUT_DIR,
    CONVENTION_DIRS,
    ConventionDir,
    EntryShape,
)
from osprey.cli.repo_resolver import find_repo_root, repo_option
from osprey.cli.styles import console
from osprey.cli.templates.manager import TemplateManager
from osprey.docs_links import setup_remedy
from osprey.repo_layout import display_path
from osprey.utils.workspace import TIERS_DIRNAME
from osprey_connectors.config import load_project_config
from osprey_connectors.errors import ConfigurationError
from osprey_connectors.logger import get_logger

logger = get_logger("scaffold")

#: The command that renders the build zone again, copying a claimed artifact
#: back into it. One string, no arguments and no ``--force``: the repo IS the
#: deployment, and a build replaces its own build zone wholesale.
_REBUILD_HINT = "osprey build"


def _build_zone(repo: Path | None) -> Path:
    """The build zone of the repo *repo* selects, whether or not it was built.

    The one translation from the resolver's answer — a deployment repo — to what
    the ownership verbs read, which is what the last ``osprey build`` rendered.
    Kept in one function so ``list``, ``claim``, ``diff``, ``unclaim`` and the
    web-terminal verbs cannot end up reading different directories of the same
    repo.

    Existence is deliberately not checked here: ``list`` has something to say
    about a repo that has never been built, and each caller that does need the
    build reports its absence in its own words (see :func:`_load_config`).

    Args:
        repo: The ``--repo`` value, or ``None`` for the working directory.

    Returns:
        ``<repo root>/build``, absolute.

    Raises:
        RepoNotFoundError: If no deployment repo encloses the search path.
        RetiredRootRefused: If the repo holds something at a retired path.
    """
    from osprey.repo_retired import deployment_root

    return deployment_root(repo) / BUILD_OUTPUT_DIR


def _load_config(project_dir: Path) -> dict[str, Any]:
    """Load ``config.yml`` from ``project_dir`` through the shared project loader.

    The single config loader in this module, and deliberately the same one the
    deploy path uses (:func:`osprey_connectors.config.load_project_config`), so these
    verbs report on — and render from — exactly the config a deploy would have
    produced.

    The existence check stays ahead of the load, which is this call site's one
    divergence from the shared loader: callers catch ``ClickException`` to mean
    "nothing built here", and ``ConfigBuilder``'s own ``FileNotFoundError``
    advises setting ``CONFIG_FILE``, which is the wrong instruction for a verb
    that resolves its own repo.

    Args:
        project_dir: The repo's build zone.

    Returns:
        The env-var-expanded config mapping.

    Raises:
        click.ClickException: If ``project_dir`` holds no ``config.yml``.
    """
    config_file = project_dir / "config.yml"
    if not config_file.exists():
        raise click.ClickException(
            f"No build at {project_dir}.\n\n"
            "The build zone is disposable, so this repo has either never been built "
            "or was reset. Run 'osprey build' to render it."
        )

    return load_project_config(config_file)


class ScaffoldClaimError(Exception):
    """A claim cannot proceed, with an operator-facing reason.

    Raised by :func:`claim_into_profile` — the callable form of
    ``osprey scaffold claim``, shared with the Scaffold Gallery's host mode —
    so callers that are not a Click command can report the failure in their own
    idiom. Every message names what was refused *and* what to do instead; a
    claim that fails leaves both the project and the profile untouched.
    """


#: Convention directories a claim can move an artifact into. Ownership follows
#: the DESTINATION, not the channel (see ``ownership_canonical`` in
#: :mod:`osprey.cli.build_persistence`), so this is exactly the set of
#: conventions whose destination the ownership system covers: the ``.claude/``
#: subtrees a later render could rewrite or prune, plus ``services/``. The
#: per-user context directory is roster-derived, never claimed by name.
_CLAIMABLE_CONVENTIONS: tuple[ConventionDir, ...] = tuple(
    convention
    for convention in CONVENTION_DIRS
    if not convention.per_user
    and (convention.destination.startswith(".claude/") or convention.destination == "services")
)

#: The name prefixes a claimable artifact is named under: each convention's key.
_CLAIMABLE_PREFIXES: str = ", ".join(f"{c.key}/" for c in _CLAIMABLE_CONVENTIONS)


@dataclass(frozen=True)
class ClaimTarget:
    """Where one artifact name lives on both sides of a claim.

    Attributes:
        name: The canonical artifact name (``rules/safety``,
            ``commands/osprey/scan``, ``skills/orbit-check``) — the same
            vocabulary the build registers ownership under and a layer
            excludes by.
        project_rel: Project-relative posix path of the artifact.
        profile_rel: Profile-relative posix path of its convention slot, under
            the convention's location; the name is under its key.
        is_directory: Whether the artifact is a whole directory (a skill, a
            service) rather than a single file.
        entry_noun: What one entry is, for messages ("rule", "skill").
    """

    name: str
    project_rel: str
    profile_rel: str
    is_directory: bool
    entry_noun: str


@dataclass(frozen=True)
class ClaimOutcome:
    """What a completed claim moved, and where.

    Attributes:
        target: The resolved claim target.
        profile_path: Absolute path the artifact now lives at.
        profile_root: The profile root it was moved into.
        is_layer: The project was built from a layer, so the
            destination is the delta's *root* profile — every render built
            from it sees the artifact.
    """

    target: ClaimTarget
    profile_path: Path
    profile_root: Path
    is_layer: bool


def _claimable_convention(key: str) -> ConventionDir | None:
    """Return the claimable convention a name's first segment, its key, selects, if any."""
    for convention in _CLAIMABLE_CONVENTIONS:
        if convention.key == key:
            return convention
    return None


def _unclaimable_message(name: str) -> str:
    """Explain why ``name`` has no profile slot, naming what does own it."""
    from osprey.cli.profile_conventions import FRAMEWORK_RENDER_CHANNEL, reserved_path_channel

    artifact = BuildArtifactCatalog.default().get(name)
    if artifact is None:
        channel = reserved_path_channel(name)
        if channel is not None:
            return (
                f"'{name}' has no profile convention directory: it is written by {channel}.\n"
                f"  Only artifacts under {_CLAIMABLE_PREFIXES} can be claimed into a profile."
            )
        return (
            f"Unknown artifact '{name}'.\n"
            f"  Claimable names are <convention>/<path> under: {_CLAIMABLE_PREFIXES}\n"
            "  Run `osprey scaffold list` to see this project's artifacts."
        )
    channel = reserved_path_channel(artifact.output_path) or FRAMEWORK_RENDER_CHANNEL
    return (
        f"'{name}' ({artifact.output_path}) has no profile convention directory: "
        f"it is written by {channel}.\n"
        f"  Only artifacts under {_CLAIMABLE_PREFIXES} can be claimed into a profile."
    )


def _generated_path_message(name: str, target: ClaimTarget) -> str:
    """Explain why a path inside a claimable channel is still not claimable.

    Distinct from :func:`_unclaimable_message`, which says a whole class has no
    channel. Here the channel exists and works — this one *file* is generated,
    so the honest thing is to say so and leave the channel's reputation intact.
    """
    from osprey.cli.profile_conventions import reserved_path_channel

    channel = reserved_path_channel(target.project_rel) or "the build itself"
    convention = target.name.split("/", 1)[0]
    return (
        f"'{name}' ({target.project_rel}) is generated, not authored: "
        f"it is written by {channel}.\n"
        "  Claiming it would move a generated file into the profile and freeze it "
        "against the build that regenerates it, so it would go on shadowing every "
        "later change to what generates it.\n"
        f"  Change that instead. Other {convention}/ artifacts can still be claimed."
    )


def _refuse_generated(name: str, target: ClaimTarget) -> ClaimTarget:
    """Pass a resolved target through, unless its path is generated.

    The single choke point both spellings reach, so a reserved path cannot be
    claimed by naming it one way when it is refused named the other.

    The paths come from
    :data:`~osprey.cli.profile_conventions.RESERVED_EXACT_PATHS` rather than a
    list here, so this stays one table with one owner: a generated file added
    under a convention directory later is protected the moment it is reserved,
    without a second list to remember.
    """
    from osprey.cli.profile_conventions import RESERVED_EXACT_PATHS

    if target.project_rel in RESERVED_EXACT_PATHS:
        raise ScaffoldClaimError(_generated_path_message(name, target))
    return target


def _target_below(convention: ConventionDir, tail: tuple[str, ...]) -> ClaimTarget:
    """Build the claim target for a path ``tail`` below a convention's destination.

    The single place the shape rules live, so the two ways in — an artifact
    name, and a catalog artifact's output path — cannot drift apart. Each shape
    decides how much of the tail is one artifact and what its name is, matching
    :func:`~osprey.cli.build_persistence.ownership_canonical` exactly:

    * ``DIRECTORY`` — the first tail segment is the whole artifact (a skill is
      its directory, however many files are inside it).
    * ``MARKDOWN`` — the full tail, ``.md`` carried by the path but not by the
      name. Markdown categories legitimately nest (``commands/osprey/scan``).
    * ``FILE`` — the full tail, suffix and all. A hook is known by its
      filename, because that is what ``settings.json`` wires.

    Raises:
        ScaffoldClaimError: For a shape this OSPREY has no rule for. Guessing
            one would move the artifact to a path nothing reads.
    """
    if convention.shape is EntryShape.DIRECTORY:
        rel = tail[0]
        return ClaimTarget(
            name=f"{convention.key}/{rel}",
            project_rel=f"{convention.destination}/{rel}",
            profile_rel=f"{convention.source}/{rel}",
            is_directory=True,
            entry_noun=convention.entry_noun,
        )

    rel = "/".join(tail)
    if convention.shape is EntryShape.MARKDOWN:
        # The name carries no suffix; the path always does. Accept either
        # spelling rather than resolving to a `.md.md` path.
        stem = rel.removesuffix(".md")
        return ClaimTarget(
            name=f"{convention.key}/{stem}",
            project_rel=f"{convention.destination}/{stem}.md",
            profile_rel=f"{convention.source}/{stem}.md",
            is_directory=False,
            entry_noun=convention.entry_noun,
        )

    if convention.shape is EntryShape.FILE:
        return ClaimTarget(
            name=f"{convention.key}/{rel}",
            project_rel=f"{convention.destination}/{rel}",
            profile_rel=f"{convention.source}/{rel}",
            is_directory=False,
            entry_noun=convention.entry_noun,
        )

    raise ScaffoldClaimError(
        f"This OSPREY does not know how to claim {convention.key}/ entries one "
        f"at a time. Move the {convention.entry_noun} into the profile's "
        f"{display_path(convention.key)}/ directory yourself."
    )


def _target_for_output_path(output_path: str) -> ClaimTarget | None:
    """The claim target for a project-relative path, or ``None`` if unclaimable.

    Lets a catalog artifact be claimed under the name ``osprey scaffold list``
    prints even where that name is not the artifact's path. Hooks are the case
    that forces this: the catalog calls one ``hooks/cf-feedback-capture`` while
    the file is ``.claude/hooks/osprey_cf_feedback_capture.py``, and ownership
    — like ``settings.json`` — knows it by its filename. Resolving through the
    *destination* keeps the claimed file's name intact and yields the name the
    build will register, whichever spelling the operator typed.
    """
    normalized = PurePosixPath(output_path).as_posix()
    for convention in _CLAIMABLE_CONVENTIONS:
        prefix = f"{convention.destination}/"
        if not normalized.startswith(prefix):
            continue
        tail = PurePosixPath(normalized[len(prefix) :]).parts
        if tail:
            return _target_below(convention, tail)
    return None


def resolve_claim_target(name: str) -> ClaimTarget:
    """Map an artifact name onto its project path and profile convention slot.

    The inverse of the build's ownership derivation: a name is
    ``<convention>/<path below the destination>``, so the project path is the
    convention's destination plus that path and the profile slot is the
    convention source plus the same path, each shape deciding the details (see
    :func:`_target_below`).

    A catalog canonical that differs from its own path resolves through the
    path, so both spellings of a framework hook name the same artifact and the
    returned :attr:`ClaimTarget.name` is always the name ownership uses.

    A claimable channel does not make everything inside it claimable: a
    generated file that the reserved-path table assigns to another writer is
    refused whichever spelling names it, because a claim would freeze it
    against the build that regenerates it.

    Raises:
        ScaffoldClaimError: If the name is malformed, names no claimable
            convention, names a whole convention directory rather than one
            artifact in it, or names a generated path another channel owns.
    """
    trimmed = name.strip().strip("/")
    parts = PurePosixPath(trimmed).parts if trimmed else ()
    if not parts or any(part in (".", "..") for part in parts) or "\\" in trimmed:
        raise ScaffoldClaimError(
            f"'{name}' is not an artifact name. Expected <convention>/<path>, "
            f"e.g. rules/safety or skills/orbit-check ({_CLAIMABLE_PREFIXES})."
        )

    artifact = BuildArtifactCatalog.default().get(trimmed)
    if artifact is not None:
        target = _target_for_output_path(artifact.output_path)
        if target is None:
            raise ScaffoldClaimError(_unclaimable_message(trimmed))
        return _refuse_generated(trimmed, target)

    convention = _claimable_convention(parts[0])
    if convention is None:
        raise ScaffoldClaimError(_unclaimable_message(trimmed))

    rest = parts[1:]
    if not rest:
        raise ScaffoldClaimError(
            f"'{name}' names the whole {convention.key}/ convention directory. "
            f"Claim one {convention.entry_noun} at a time, e.g. {convention.key}/<name>."
        )
    if convention.shape is EntryShape.DIRECTORY and len(rest) > 1:
        # Truncating here would silently claim the enclosing directory. A
        # catalog artifact's path may legitimately point inside one (a skill's
        # SKILL.md), but a name the operator typed is a name, not a path.
        raise ScaffoldClaimError(
            f"'{name}' is nested: {convention.key}/ holds one directory per "
            f"{convention.entry_noun}, so a name has exactly one segment below it "
            f"({convention.key}/{rest[0]})."
        )

    return _refuse_generated(trimmed, _target_below(convention, rest))


#: Why ownership cannot simply be written down wherever the operator is
#: standing — the paragraph every refusal about a missing or unreachable
#: profile has to make. Shared rather than retyped: the Scaffold Gallery
#: refuses on the same grounds when a container has no durable surface, and two
#: hand-written copies of this explanation had already begun to disagree about
#: what the next build does to an edit made in the wrong place.
OWNERSHIP_LIVES_IN_THE_PROFILE: str = (
    "  Ownership lives in the profile: `osprey build` copies its convention\n"
    "  directories into the project and registers what it copied. Recording it\n"
    "  anywhere else would be overwritten by the next build."
)


def still_supplied_by_profile_message(profile_slot: str) -> str:
    """Why releasing an artifact the profile supplies does not release it.

    Ownership of such an artifact is derived, not stored: the build's
    convention scan re-registers it from the profile every time. Dropping the
    project's record of it therefore changes nothing that survives the next
    build, and saying "removed" would be a plain untruth.

    Shared with the Scaffold Gallery, which reaches the same dead end by a
    different route and has to say the same thing. The gallery passes a bare
    path and the CLI passes a styled one, so the sentence is identical and only
    the rendering differs.

    Args:
        profile_slot: Where the profile holds it, already rendered for the
            surface that will print it.
    """
    return (
        f"The profile still supplies it ({profile_slot}), so the next build copies it in "
        "and registers it again.\n"
        "  Remove it from the profile to give it up for good."
    )


def _no_profile_message(project_dir: Path) -> str:
    return (
        f"{project_dir} names no profile, so there is nowhere to claim into.\n\n"
        f"{OWNERSHIP_LIVES_IN_THE_PROFILE}\n\n"
        "  Its manifest records no build_args.profile_path_abs — it was built by an\n"
        "  older OSPREY, or is not a build zone at all.\n\n"
        "  Render it from this repo's profile, then claim again:\n"
        f"    {_REBUILD_HINT}"
    )


def _project_profile_root(project_dir: Path) -> tuple[Path, bool]:
    """Resolve the profile root a project's claims land in.

    Follows the manifest's ``build_args.profile_path_abs`` — the path the build
    actually resolved — and anchors it the way the build does: a layer
    anchors at its *root* profile, because convention directories live there
    and a delta can only exclude from them.

    The claim-side reading of
    :func:`~osprey.cli.profile_root.resolve_project_profile`, with
    ``require_profile_file=True`` because a claim is about to write into the
    profile: a directory that no longer holds one is not somewhere an artifact
    may be moved. Each way the resolver can answer "no" gets its own wording
    here — they are different situations with different remedies, and the
    resolver stays free of claim vocabulary.

    Returns:
        ``(profile_root, is_layer)``.

    Raises:
        ScaffoldClaimError: If the project names no profile, the profile it
            names is gone, or its root is a directory a claim must not write.
    """
    import osprey
    from osprey.cli.profile_root import ProjectProfileProblem, resolve_project_profile

    resolved = resolve_project_profile(project_dir, require_profile_file=True)

    if resolved.problem is ProjectProfileProblem.NO_PROFILE_RECORDED:
        raise ScaffoldClaimError(_no_profile_message(project_dir))

    if resolved.problem is ProjectProfileProblem.PROFILE_FILE_MISSING:
        raise ScaffoldClaimError(
            f"The profile this project was built from is missing:\n"
            f"    {resolved.profile_path}\n"
            "  (recorded in the project manifest as build_args.profile_path_abs)\n\n"
            "  Nothing was moved. Restore that profile — or rebuild this project from\n"
            "  the profile you want to own the artifact — and claim again."
        )

    if resolved.root is None:
        # All that is left is a layer whose root profile is gone. That
        # error already names the file that has to exist, and says it better
        # than a claim-flavoured rewording would.
        raise ScaffoldClaimError(str(resolved.root_error)) from resolved.root_error

    profile_root, is_delta = resolved.root, resolved.is_layer

    if not profile_root.is_dir():
        raise ScaffoldClaimError(
            f"The profile root {profile_root} does not exist. Nothing was moved."
        )

    package_root = Path(osprey.__file__).resolve().parent
    if profile_root.resolve().is_relative_to(package_root):
        # The build refuses to read conventions from a package directory, so a
        # claim writing one would put the artifact somewhere no build reads —
        # inside the installed wheel, at that.
        raise ScaffoldClaimError(
            f"The profile root {profile_root} is inside the installed osprey package. "
            "Materialize an operator-owned deployment repo first: "
            "osprey init <name> --preset <preset>."
        )

    return profile_root, is_delta


def _same_content(left: Path, right: Path, *, is_directory: bool) -> bool:
    """Whether two artifacts hold identical content (recursively, for directories)."""
    import filecmp

    from osprey.agent_runner.build_artifacts.ownership import sha256_directory

    try:
        if is_directory:
            return sha256_directory(left) == sha256_directory(right)
        return filecmp.cmp(left, right, shallow=False)
    except OSError:
        return False


def _already_in_profile_message(target: ClaimTarget, source: Path, destination: Path) -> str:
    lines = [
        f"'{target.name}' is already in the profile:",
        f"    {destination}",
        "",
        "  Nothing was moved. Edit it there — the next build copies it into the project.",
    ]
    if source.exists() and not _same_content(source, destination, is_directory=target.is_directory):
        lines += [
            "",
            f"  The project copy at {target.project_rel} differs from it. A claim never",
            "  overwrites profile material; reconcile the two yourself if the project",
            "  copy is the one you want to keep.",
        ]
    return "\n".join(lines)


def _escaping_symlinks(source: Path) -> list[str]:
    """Symlinks in ``source`` that a move into the profile would break.

    A profile must be self-contained to be reproducible, so
    :func:`~osprey.cli.build_profile_merge.refuse_inputs_outside_repository`
    refuses a convention directory holding a link that resolves outside the
    repository. A claim that moved such a link would report success and then
    fail *every* later build of that profile — with the project copy already
    gone.

    The artifact itself being a link is always fatal: it cannot resolve inside
    itself. Inside a directory artifact, a relative link pointing at a sibling
    within the same artifact survives the move unchanged, which is exactly what
    the build's own validation permits, so those are left alone.

    Returns:
        Artifact-relative posix paths of the offending links, sorted; ``["."]``
        when the artifact is itself a symlink.
    """
    if source.is_symlink():
        return ["."]
    if not source.is_dir():
        return []
    root = source.resolve()
    return sorted(
        path.relative_to(source).as_posix()
        for path in source.rglob("*")
        if path.is_symlink() and not path.resolve().is_relative_to(root)
    )


def _symlink_message(target: ClaimTarget, links: list[str]) -> str:
    """Explain why a symlinked artifact cannot be carried into the profile."""
    lines: list[str]
    if links == ["."]:
        lines = [f"{target.project_rel} is a symlink, not {target.entry_noun} content."]
    else:
        lines = [f"{target.project_rel} contains symlinks pointing outside it:"]
        lines += [f"    {target.project_rel}/{link}" for link in links[:5]]
        if len(links) > 5:
            lines.append(f"    … and {len(links) - 5} more")
    lines += [
        "  A profile must be self-contained to be reproducible, so a build refuses a",
        "  convention directory that symlinks out of the profile. Claiming this as it",
        "  stands would move the link and break every later build of the profile.",
        "",
        "  Replace the link with a copy of what it points at, then claim again.",
        "  Nothing was moved.",
    ]
    return "\n".join(lines)


def _nothing_to_claim_message(project_dir: Path, target: ClaimTarget) -> str:
    known = BuildArtifactCatalog.default().get(target.name) is not None
    lines = [
        f"Nothing to claim: {target.project_rel} does not exist in {project_dir}.",
    ]
    if known:
        lines.append(
            "  The framework knows this artifact but did not render it here — its "
            "config conditions are not met in this project."
        )
    lines.append(
        f"  A claim moves an existing artifact into the profile. To author a new "
        f"{target.entry_noun}, create it in the profile directly at "
        f"{target.profile_rel} and rebuild."
    )
    return "\n".join(lines)


def claim_into_profile(project_dir: Path, name: str) -> ClaimOutcome:
    """Move a project artifact into the profile convention slot that owns it.

    The whole of ``osprey scaffold claim``, callable: resolves the name to a
    project path and profile slot, resolves the profile the project was built
    from, and moves the artifact there — a file as a file, a skill or service as
    a whole directory. Registration is *not* performed here: the next build's
    convention scan derives ``scaffold.user_owned`` from what it copied, so
    writing it now would create the second source of truth the profile model
    removes.

    Every refusal is raised before anything is touched, and every one of them
    is a :class:`ScaffoldClaimError` carrying an operator-facing reason — a
    filesystem error reaching the caller as a bare ``OSError`` would be a
    traceback where a message belongs. The unacceptable outcome is a half-moved
    artifact, so the checks — name resolvable, profile resolvable and present,
    source present, the right shape, and self-contained rather than symlinked,
    destination free — all run first, and the move itself is a single
    :func:`shutil.move`, which copies before it unlinks.

    Args:
        project_dir: Root of the built project holding the artifact.
        name: Canonical artifact name (``rules/safety``, ``skills/orbit-check``).

    Returns:
        What was moved and where.

    Raises:
        ScaffoldClaimError: With an operator-facing reason. Nothing was moved.
    """
    target = resolve_claim_target(name)
    profile_root, is_delta = _project_profile_root(project_dir)

    source = project_dir / target.project_rel
    destination = profile_root / target.profile_rel

    # `exists()` follows symlinks, so a broken link occupying the slot would
    # read as absent and be silently replaced. Occupancy is about what is *at*
    # the path, not what resolves through it.
    if destination.exists() or destination.is_symlink():
        raise ScaffoldClaimError(_already_in_profile_message(target, source, destination))

    convention = _claimable_convention(target.name.split("/", 1)[0])
    if convention is not None and convention.pieces:
        _write_rule_piece(project_dir, target, source, destination)
        return ClaimOutcome(
            target=target,
            profile_path=destination,
            profile_root=profile_root,
            is_layer=is_delta,
        )

    if not source.exists():
        raise ScaffoldClaimError(_nothing_to_claim_message(project_dir, target))

    if target.is_directory and not source.is_dir():
        raise ScaffoldClaimError(
            f"{target.project_rel} is a file, but a {target.entry_noun} is a whole "
            f"directory. Nothing was moved."
        )
    if not target.is_directory and not source.is_file():
        raise ScaffoldClaimError(
            f"{target.project_rel} is not a file, but a {target.entry_noun} is a single "
            f"markdown file. Nothing was moved."
        )

    escaping = _escaping_symlinks(source)
    if escaping:
        raise ScaffoldClaimError(_symlink_message(target, escaping))

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ScaffoldClaimError(
            f"Could not create the profile directory {destination.parent}: {exc}\n"
            "  Nothing was moved. Clear whatever occupies that path — a file where a "
            "directory belongs, or a permission that denies writing it — then claim again."
        ) from exc

    try:
        shutil.move(str(source), str(destination))
    except OSError as exc:
        raise ScaffoldClaimError(
            f"Could not move {source} → {destination}: {exc}\n"
            "  Check both paths before retrying — the artifact is at one of them."
        ) from exc

    # A claimed skill, agent, rule, output style or hook renders only where its
    # path is named; it replaces OSPREY's wherever the profile and its apps
    # selected that by its bare name, as the claim always meant it to.
    from .init_revalidate import name_shipped_shadows

    name_shipped_shadows(profile_root)

    return ClaimOutcome(
        target=target,
        profile_path=destination,
        profile_root=profile_root,
        is_layer=is_delta,
    )


def _write_rule_piece(
    project_dir: Path, target: ClaimTarget, source: Path, destination: Path
) -> None:
    """Write a rule's piece form into its profile slot.

    A rule is an instruction piece, not a file of the render, so a claim takes
    its text as the render gives it — a rule file a render of an earlier
    release still holds, else OSPREY's piece rendered for this project — and
    writes it under ``based_on``, the base fact of the bundled source. A rule
    OSPREY does not ship is written as it is, and only from a file the render
    holds.

    Raises:
        ScaffoldClaimError: The name is no OSPREY rule and the render holds
            no file for it, or the profile slot cannot be written.
    """
    from osprey.cli.profile_conventions import bundled_rule
    from osprey.cli.templates.claude_code import bundled_base_fact, piece_form

    piece = bundled_rule(target.name.split("/", 1)[1])
    based_on = bundled_base_fact(piece) if piece is not None else None
    if source.is_file():
        text = source.read_text(encoding="utf-8")
    elif piece is not None:
        text = _rendered_piece(project_dir, piece)
    else:
        raise ScaffoldClaimError(
            f"OSPREY ships no {target.entry_noun} named '{target.name}', so there is "
            "nothing to claim.\n"
            f"  To author a new {target.entry_noun}, create it in the profile directly at "
            f"{target.profile_rel} and rebuild."
        )
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(piece_form(text, based_on), encoding="utf-8")
    except OSError as exc:
        raise ScaffoldClaimError(
            f"Could not write {destination}: {exc}\n"
            "  Nothing was claimed. Clear whatever occupies that path, then claim again."
        ) from exc
    if source.is_file():
        source.unlink()


def _rendered_piece(project_dir: Path, piece: Any) -> str:
    """The text *piece* gives in the render at *project_dir*, as its regen renders it."""
    from osprey.cli.templates.claude_code import build_claude_code_context, render_piece
    from osprey_connectors import yaml_loader
    from osprey_connectors.config import resolve_env_vars
    from osprey_connectors.workspace import repo_root_for_config

    config_file = project_dir / "config.yml"
    if not config_file.is_file():
        raise ScaffoldClaimError(
            f"No config.yml in {project_dir}, so the rule cannot be rendered for it.\n"
            f"  Run `{_REBUILD_HINT}` first."
        )
    config = resolve_env_vars(yaml_loader.safe_load(config_file.read_text(encoding="utf-8")) or {})
    manager = TemplateManager()
    ctx = build_claude_code_context(
        manager.template_root,
        manager.jinja_env,
        project_dir,
        config,
        project_root_override=repo_root_for_config(config_file.absolute()),
        runtime_venv_dir=project_dir,
    )
    return render_piece(manager.jinja_env, piece, ctx)


def profile_root_or_none(project_dir: Path) -> Path | None:
    """The profile root a project's artifacts are owned from, or ``None``.

    The read-only counterpart of :func:`_project_profile_root`: where that one
    refuses with a reason because it is about to write, this one answers the
    question "is a profile reachable from here?" and lets the caller branch.
    ``None`` covers every way the answer is no — no profile recorded, the
    recorded one missing, a package directory — because to a caller choosing a
    strategy they are the same answer.

    Two callers rely on that distinction being a *routine* one, not an error:
    ``osprey scaffold list``, since a project with no profile still has
    artifacts worth listing, and the Scaffold Gallery, which reads ``None`` in
    a deployed container (the manifest's ``profile_path_abs`` is a build-machine
    path that does not exist there) as the signal to use its durable volume
    instead of the profile.

    Args:
        project_dir: Root of a built project.

    Returns:
        The profile root directory, or ``None`` if none resolves.
    """
    try:
        return _project_profile_root(project_dir)[0]
    except ScaffoldClaimError:
        return None


def profile_slot_for(project_dir: Path, name: str) -> Path | None:
    """Where an artifact lives — or would live — in the project's profile.

    Pure resolution: nothing is read from the artifact, nothing is moved, and
    the returned path need not exist. This is the mapping
    :func:`claim_into_profile` moves *to*, published so that callers which must
    follow a claimed artifact — the Scaffold Gallery reading and saving the
    profile's copy rather than the project copy a claim removed — share this
    module's convention and suffix rules instead of keeping a second copy of
    them that can drift.

    Returns ``None`` rather than raising when no profile resolves, mirroring
    :func:`profile_root_or_none`: a caller asking where the slot *is* is
    choosing a strategy, and "there is no profile" is one of the answers. An
    unresolvable *name* still raises, because that is a caller error rather
    than a property of the project — the same contract, and the same message,
    :func:`claim_into_profile` would refuse with.

    Args:
        project_dir: Root of a built project.
        name: Canonical artifact name, in either spelling a claim accepts
            (``rules/safety``, ``hooks/cf-feedback-capture``,
            ``hooks/osprey_cf_feedback_capture.py``).

    Returns:
        Absolute path to the artifact's profile convention slot, or ``None``
        when the project has no resolvable profile.

    Raises:
        ScaffoldClaimError: If the name is malformed or names nothing
            claimable.
    """
    target = resolve_claim_target(name)
    profile_root = profile_root_or_none(project_dir)
    if profile_root is None:
        return None
    return profile_root / target.profile_rel


@click.group(name="scaffold", invoke_without_command=True)
@click.pass_context
def scaffold(ctx):
    """Emit generated files and manage artifact ownership.

    The ci verb regenerates the repo's pipeline and health check from the
    profile's deploy: block, and the systemd verb writes a unit that starts
    this deployment at boot. The tiers verb writes the login
    files a preset's web-terminal roster names, and the pull verb copies a
    preset's packaged content (its app template's data and the facility it
    names) into this repo. The other
    verbs cover build artifacts, which can be claimed per-facility: claiming
    moves the artifact out of the build zone and into the profile beside it,
    which is where you then edit it. Every build copies it back and marks it
    yours.

    Examples:

    \b
      osprey scaffold ci                          # Re-emit the CI files
      osprey scaffold systemd                     # Write the boot unit
      osprey scaffold tiers                       # Write the login files
      osprey scaffold pull demo --list # Show what a preset offers
      osprey scaffold list                        # Show all artifacts
      osprey scaffold claim agents/channel-finder # Move it into the profile
      osprey scaffold diff agents/channel-finder  # Compare yours vs framework
      osprey scaffold unclaim agents/channel-finder # Restore framework management
    """
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@scaffold.command(name="ci")
@repo_option
@click.option(
    "--force",
    is_flag=True,
    help="Replace an existing file that the scaffolder did not write.",
)
def ci(repo: Path | None, force: bool) -> None:
    """Emit this repo's CI pipeline and health check.

    Renders two files from the profile's 'deploy:' block: the CI pipeline at
    the repo root, and the post-deploy health check, verify.sh. Run
    it again whenever the block changes. Each emitted file says in its own
    header when it runs and what it needs.

    Re-running is safe. A file whose content already matches is left untouched,
    stamp included, so an OSPREY upgrade alone produces no diff. A file the
    scaffolder did not write is reported and left alone; --force replaces it.
    ops/ci-extra.yml is never touched: it is yours, and the pipeline includes
    it.

    Examples:

    \b
      $ osprey scaffold ci
      $ osprey scaffold ci --repo ~/deployments/als-exemplar
      $ osprey scaffold ci --force
    """
    from osprey.repo_retired import deployment_root

    # Imported here rather than at module scope: it pulls the whole
    # build-profile chain in behind it, and every other verb in this group
    # runs without any of it.
    from .deploy_scaffold import scaffold_deploy_files

    # Resolved before anything is emitted: standing outside a repo is a mistake
    # about where the command was run, not a scaffolding failure.
    repo_root = deployment_root(repo)

    try:
        emitted = scaffold_deploy_files(repo_root, force=force)
    except ConfigurationError as exc:
        raise click.ClickException(str(exc)) from None

    for result in emitted:
        shown = result.path.relative_to(repo_root)
        if result.refused:
            console.print(f"  [error]✗[/error] {shown} not written: {result.reason}")
        elif result.action == "unchanged":
            console.print(f"  [dim]= {shown} (unchanged)[/dim]")
        else:
            console.print(f"  [success]✓[/success] {shown} ({result.action})")

    if any(result.refused for result in emitted):
        # Non-zero, because an operator who asked for a re-emission did not get
        # one. The reason above already names the flag that overrides it.
        raise SystemExit(1)


def _scaffold_layer_files(repo: Path | None, from_preset: str | None, force: bool) -> None:
    """The body of ``scaffold tiers``."""
    from osprey.repo_retired import deployment_root

    # Imported here rather than at module scope: these pull the whole
    # build-profile chain in behind them, and every other verb in this group
    # runs without any of it.
    from .build_profile import resolve_build_profile
    from .build_profile_resolve import PROFILE_FILENAME
    from .profile_cmd import _resolve_preset_bundle
    from .scaffold_layers import plan_layer_files, unnamed_by_roster, write_layer_files

    word = "login"
    # Resolved before anything is emitted: standing outside a repo is a mistake
    # about where the command was run, not a scaffolding failure.
    repo_root = deployment_root(repo)

    try:
        profile, _profile_dir = resolve_build_profile(repo_root / PROFILE_FILENAME, None)
    except ConfigurationError as exc:
        raise click.ClickException(str(exc)) from None

    preset = from_preset or (profile.provenance.preset if profile.provenance else None)
    if not preset:
        # A repo materialized by osprey init records its preset; a hand-written
        # profile records nothing, and then only the operator knows.
        raise click.UsageError(
            "This profile does not record the preset it came from, so --from is required. "
            f"Pass --from PRESET to name the preset whose {word} files to emit."
        )

    # Shared with the init path rather than re-derived: an unknown preset is a
    # usage error there, listing every preset that exists, and it is the same
    # mistake here.
    preset_name, _bundle = _resolve_preset_bundle(preset)

    try:
        results, texts = plan_layer_files(repo_root, profile.name, preset_name, force=force)
    except ConfigurationError as exc:
        raise click.ClickException(str(exc)) from None

    if not results:
        raise click.ClickException(
            f"Preset {preset_name!r} names no {word} in its web-terminal roster, so there "
            f"is nothing to emit. Pass --from PRESET to name a preset that has one."
        )

    refused = [result for result in results if result.action == "refused"]
    if refused:
        for result in refused:
            console.print(
                f"  [error]✗[/error] {result.relative} not written: it exists and differs "
                f"from the bundled {word}; --force replaces it"
            )
        # Non-zero before a single byte is written: one refusal stops the whole
        # emission, so there is no half-replaced set for an operator to sort out.
        raise SystemExit(1)

    write_layer_files(repo_root, texts)
    for result in results:
        if result.action == "unchanged":
            console.print(f"  [dim]= {result.relative} (unchanged)[/dim]")
        else:
            console.print(f"  [success]✓[/success] {result.relative} ({result.action})")

    # Adopting another preset's files does not deploy them: until this repo's
    # roster names one, it sits unread, and an operator could take it for live.
    unnamed = unnamed_by_roster(profile, results)
    if unnamed:
        console.print(
            f"  [warning]⚠[/warning] not named by this repo's roster, so nothing deploys "
            f"them yet: {', '.join(unnamed)}"
        )


_FROM_HELP = "Preset whose {} to emit. Default: the preset this repo was created from."


@scaffold.command(name="tiers")
@repo_option
@click.option(
    "--from",
    "from_preset",
    metavar="PRESET",
    default=None,
    help=_FROM_HELP.format("login files"),
)
@click.option(
    "--force",
    is_flag=True,
    help="Replace a login file that exists and differs.",
)
def tiers(repo: Path | None, from_preset: str | None, force: bool) -> None:
    """Emit the login files a preset's web-terminal roster names.

    Writes tiers/<name>.yml for every login the preset's roster names, each
    person's tier and each shared login, exactly as osprey init does: the
    bundled login written out in full, with its comments and a provenance
    block. A file whose content already matches is left untouched. A file that
    differs is yours: it is reported, nothing is written, and --force replaces
    it.

    Examples:

    \b
      $ osprey scaffold tiers
      $ osprey scaffold tiers --from demo
      $ osprey scaffold tiers --force
    """
    _scaffold_layer_files(repo, from_preset, force)


@scaffold.command(name="apps", hidden=True, context_settings={"ignore_unknown_options": True})
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def apps(args: tuple[str, ...]) -> None:
    """Retired: logins live in tiers/, applications are made with `osprey app new`."""
    del args
    raise click.UsageError(
        "`osprey scaffold apps` is retired. Shared logins live in tiers/ now: "
        "`osprey scaffold tiers` writes them. To make an application, run "
        "`osprey app new`."
    )


@scaffold.command(name="pull")
@click.argument("spec", metavar="PRESET[:PATH]")
@repo_option
@click.option(
    "--list",
    "list_only",
    is_flag=True,
    help="Print every path the preset offers instead of copying anything.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite a file that is already in this repo.",
)
@click.option(
    "--with-content",
    is_flag=True,
    help="Include the knowledge base documents, not only its structure.",
)
def pull(spec: str, repo: Path | None, list_only: bool, force: bool, with_content: bool) -> None:
    """Copy a preset's packaged content into this repo.

    PRESET[:PATH] names what to copy: 'demo' is the whole app
    template with its facility under facility/,
    'demo:facility/knowledge' one subtree of it.
    Each file lands at the same path under this repo, where you edit it and
    commit it. Run --list first to see every path a preset offers.

    The knowledge base arrives as structure alone: the index.md files, and
    none of the example documents a facility writes for itself. Its indexes
    are rebuilt from what actually landed, so they name no example document.
    --with-content brings the documents too.

    A file that is already here stops the whole pull and nothing is written;
    --force overwrites it. A symlink on the way to a target is refused with or
    without --force.

    Examples:

    \b
      $ osprey scaffold pull demo --list
      $ osprey scaffold pull demo:facility/knowledge
      $ osprey scaffold pull demo:agent/context
      $ osprey scaffold pull hello-world:agent/mcp_servers/example_server --force
    """
    # Imported here for the same reason `ci` and `tiers` do it: the
    # build-profile chain behind a preset is not loaded for any of the
    # ownership verbs in this group.
    from .facility_cmd import facility_held_facts, stamp_new_facility
    from .profile_cmd import _preset_data, _resolve_preset_bundle
    from .scaffold_pull import (
        PullAction,
        apply_pull,
        list_pullable_paths,
        plan_pull,
        rebuilds_knowledge_indexes,
    )

    # Resolved before anything is read or written, --list included: the repo is
    # what a pull is relative to, so standing outside one is the first mistake
    # to report either way.
    repo_root = find_repo_root(repo)

    def shown(action: PullAction) -> str:
        """The repo-relative path a printed line names for ``action``."""
        return action.target.relative_to(repo_root).as_posix()

    preset, _, path = spec.partition(":")
    rel_path = path or None

    # Shared with the init path rather than re-derived: an unknown preset is a
    # usage error there, listing every preset that exists, and it is the same
    # mistake here.
    preset_name, _data_bundle = _resolve_preset_bundle(preset)
    try:
        source = _preset_data(TemplateManager(), preset_name)
    except ConfigurationError as exc:
        raise click.ClickException(str(exc)) from None

    if list_only:
        try:
            entries = list_pullable_paths(source, rel_path)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from None
        for entry in entries:
            console.print(entry)
        return

    try:
        actions = plan_pull(source, repo_root, rel_path, force=force, with_content=with_content)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None

    refused = [action for action in actions if action.action == "refused"]
    if refused:
        for action in refused:
            console.print(f"  [error]✗[/error] {shown(action)} not written: {action.reason}")
        # Non-zero before a single byte is written: one refusal stops the whole
        # pull, so there is no half-copied tree for an operator to sort out.
        # The reasons above name the flag that overrides each one.
        raise SystemExit(1)

    # The facility stamp is judged before the copy, so an unreadable one stops
    # the pull with nothing written; a tree the pull gives its first machine
    # facts is stamped at the format this release writes.
    held_facts = facility_held_facts(repo_root)
    applied = apply_pull(actions, repo_root=repo_root, with_content=with_content)
    stamp_new_facility(repo_root, held_facts=held_facts)

    for action in applied:
        if action.action == "updated":
            console.print(f"  [success]✓[/success] {shown(action)} (updated)")
        else:
            console.print(f"  [success]✓[/success] {shown(action)}")

    for action in actions:
        if action.action == "unchanged":
            console.print(f"  [dim]= {shown(action)} (unchanged)[/dim]")

    skipped = sum(1 for action in actions if action.action == "skipped")
    if skipped:
        # One line for the whole set. Naming each left-behind document would
        # bury the files that did land under a list of files nobody asked for.
        noun = "document" if skipped == 1 else "documents"
        console.print(f"  {skipped} knowledge {noun} skipped (use --with-content)")

    if rebuilds_knowledge_indexes(applied, repo_root=repo_root, with_content=with_content):
        console.print("  knowledge indexes rebuilt from the files that landed")


@scaffold.command(name="systemd")
@repo_option
@click.option(
    "--force",
    is_flag=True,
    help="Replace an existing file that the scaffolder did not write.",
)
def systemd(repo: Path | None, force: bool) -> None:
    """Emit a systemd unit that starts this deployment at boot.

    Writes two files into the repo and prints how to install them: the unit,
    ops/osprey.service, and the boot hook, ops/scripts/osprey-boot-hook.sh. The
    unit runs 'osprey up -d' from this repo and 'osprey down' on stop; both the
    repo and the osprey program are written into it as full paths, because
    systemd starts a unit with no working directory and a short PATH. The hook is for
    one situation only — a home directory that arrives after the user manager
    does — and this verb says so when it finds one. Run it on the machine that
    will run the deployment, and again after the repo moves or OSPREY is
    reinstalled somewhere else.

    Re-running is safe. A file whose content already matches is left untouched,
    stamp included, so an OSPREY upgrade alone produces no diff. A file the
    scaffolder did not write is reported and left alone; --force replaces it.

    Examples:

    \b
      $ osprey scaffold systemd
      $ osprey scaffold systemd --repo ~/deployments/als-exemplar
      $ osprey scaffold systemd --force
    """
    from osprey.repo_retired import deployment_root

    # Imported here for the same reason `ci` does it: the build-profile chain
    # behind these two verbs is not loaded for any of the ownership ones.
    from .deploy_scaffold import detect_network_home, scaffold_systemd_unit
    from .deploy_scaffold_templates import (
        BOOT_HOOK_MARKER,
        SYSTEMD_MARKER,
        SYSTEMD_UNIT_NAME,
    )

    repo_root = deployment_root(repo)

    try:
        emitted = scaffold_systemd_unit(repo_root, force=force)
    except ConfigurationError as exc:
        raise click.ClickException(str(exc)) from None
    except RuntimeError as exc:
        # `Path.home()` — the boot hook writes the account's home in as a
        # literal, and a host with no resolvable home has no account for a
        # user unit to belong to. Reported rather than traced for the same
        # reason as the missing program below: it is the host, not OSPREY.
        raise click.ClickException(
            f"cannot resolve this account's home directory: {exc}\n\n"
            "The boot hook names the home in full, and a systemd user unit "
            "belongs to an account. Set HOME, or run this on the account that "
            "will run the deployment."
        ) from None
    except FileNotFoundError as exc:
        # The unit names the program in full, so there is nothing to write
        # until one can be found. Reported as a refusal rather than a
        # traceback: on a deploy host this is a PATH that a login shell sets
        # and a scaffolding run did not inherit, which the operator fixes.
        raise click.ClickException(
            f"{exc}\n\n"
            "A systemd unit starts with a short PATH, so 'osprey up' has to be "
            "written into it as a full path, and no osprey program was found "
            "to name. Run 'command -v osprey' here: it has to answer before "
            "this unit can be written. If OSPREY lives in a virtual "
            "environment, activate it and re-run."
        ) from None

    for result in emitted:
        shown = result.path.relative_to(repo_root)
        if result.refused:
            console.print(f"  [error]✗[/error] {shown} not written: {result.reason}")
        elif result.action == "unchanged":
            console.print(f"  [dim]= {shown} (unchanged)[/dim]")
        else:
            console.print(f"  [success]✓[/success] {shown} ({result.action})")

    # Found by marker rather than by position: the emission order is the
    # engine's business, and the two files below are told apart by what they
    # are, not by where they happened to land in the list.
    unit = next(f for f in emitted if f.marker == SYSTEMD_MARKER)
    hook = next(f for f in emitted if f.marker == BOOT_HOOK_MARKER)

    # Gated on the unit alone. A hand-written boot hook already sitting in the
    # repo is refused, and rightly — but the unit beside it may have been
    # written perfectly, and an operator who just got one still needs to be
    # told how to install it and what a late-mounting home does to it.
    if not unit.refused:
        console.print()
        console.print("  Install it on this machine:")
        # The full path, not the one reported above: --repo and any subdirectory
        # both put the operator somewhere this line has to work from anyway. Soft
        # wrapped, so a deep repo path stays one line for whoever copies it.
        console.print(f"    cp {unit.path} ~/.config/systemd/user/", soft_wrap=True)
        console.print("    systemctl --user daemon-reload")
        console.print(f"    systemctl --user enable --now {SYSTEMD_UNIT_NAME}")
        console.print()
        console.print("  For it to start at boot, the account also needs:")
        console.print("    loginctl enable-linger $USER")

        home = Path.home()
        _warn_about_a_network_home(
            home, detect_network_home(home), hook.path, hook_written=not hook.refused
        )

    if any(result.refused for result in emitted):
        # Last, after everything above has been said. Non-zero for the same
        # reason `ci` exits non-zero on a refusal: the operator asked for a file
        # and did not get one. The reason printed above names the overriding
        # flag.
        raise SystemExit(1)


def _warn_about_a_network_home(
    home: Path, fstype: str | None, hook: Path, *, hook_written: bool
) -> None:
    """Say what linger does not cover when ``$HOME`` is a network mount.

    Printed after the install instructions rather than instead of them: those
    lines are still exactly what the operator has to run. What they do not do
    is survive a reboot on this host. When systemd manages the mount the fix
    needs root — a drop-in on ``user@<uid>.service`` ordering the user manager
    after the mount — so the drop-in is printed verbatim, for the operator to
    hand to whoever has root, and nothing here is refused or withheld. A home
    served by the autofs daemon has no mount unit for it to order against;
    ``findmnt`` reports ``autofs`` for a systemd automount too, so the two
    cannot be told apart here and the scope is stated rather than detected.

    Then the boot hook this verb already wrote, and the two crontab lines that
    run it — the only route on a daemon-managed autofs home, and the fallback
    for an operator who has nobody to hand the drop-in to. That is the only
    reason the hook exists, and this is the only place its path is named — an
    operator on a local home never needs it. OSPREY prints the lines rather
    than installing them; the crontab is the account's.

    Silent when *fstype* is ``None``, which covers both a local home and a host
    the detection could not read.

    Args:
        home: The home directory that was inspected, and the one the drop-in
            has to name.
        fstype: What :func:`~.deploy_scaffold.detect_network_home` reported.
        hook: Absolute path to the emitted boot hook, as the crontab line has
            to name it.
        hook_written: Whether this run wrote (or found unchanged) the hook at
            that path. When it refused — a hand-written file sits there — the
            crontab lines are withheld: printing them would wire cron to the
            operator's own script, which is most likely the very hook that
            "does nothing", and the sentence saying this run wrote one would
            be false.
    """
    if fstype is None:
        return

    # Local for the same reason the verb's own imports are.
    from .deploy_scaffold_templates import BOOT_HOOK_LOG, boot_hook_crontab_lines

    console.print()
    console.print(
        f"  [warning]\u26a0[/warning] $HOME is on an {fstype} mount, so linger alone will "
        "not survive a reboot:"
    )
    console.print(f"      {home}", soft_wrap=True)
    # Wrapped by hand: the console reflows a long line to column zero, which
    # would drop these out of the block they belong to.
    console.print("    A lingering user manager starts before that mount is there. It")
    console.print("    resolves its unit search path once, finds nothing, and does not")
    console.print("    look again, so after every reboot the unit reads as not-found")
    console.print("    until someone runs 'systemctl --user daemon-reload' by hand.")
    console.print()
    console.print("    When systemd manages the mount, from an fstab entry or a .mount or")
    console.print("    .automount unit, ordering the manager after it needs root. Whoever")
    console.print("    has it can write:")
    # markup=False for the whole drop-in: '[Unit]' is a systemd section header,
    # and Rich would read it as a style tag and swallow it. soft_wrap keeps a
    # long home path on one line for whoever copies it.
    console.print(
        f"      /etc/systemd/system/user@{os.getuid()}.service.d/network-home.conf",
        markup=False,
        soft_wrap=True,
    )
    console.print("    containing:")
    console.print("      [Unit]", markup=False)
    console.print(f"      RequiresMountsFor={home}", markup=False, soft_wrap=True)
    console.print("      After=remote-fs.target autofs.service", markup=False)
    console.print("    and then run:")
    console.print("      sudo systemctl daemon-reload")
    console.print()
    console.print("    A home served by the autofs daemon has no mount unit for that drop-in")
    console.print("    to order against, so there it changes nothing. For that host, and")
    if not hook_written:
        console.print("    for one where nobody has root, this verb writes a boot hook, but")
        console.print("    this run did not (see above): a file it did not write is already at")
        console.print(f"      {hook}", soft_wrap=True)
        console.print("    Re-run with --force to replace it; that run prints the crontab lines")
        console.print("    that wire it up. Do not wire the existing file up as it is.")
        return
    console.print("    for one where nobody has root, this run also wrote a boot hook:")
    console.print(f"      {hook}", soft_wrap=True)
    console.print("    It waits for the home, this deployment and the user manager to show")
    console.print("    up, then reloads the unit files and starts the unit. Run it once per")
    console.print("    boot from the account's own crontab, all of these lines pasted whole:")
    console.print("      crontab -e")
    # markup=False: the job holds `[ -x ... ]` tests that Rich would read as
    # style tags. soft_wrap keeps it one line for whoever pastes it.
    for line in boot_hook_crontab_lines(str(hook)):
        console.print(f"      {line}", markup=False, soft_wrap=True)
    console.print("    HOME=/ is what lets the job start at all: cron changes into the")
    console.print("    crontab's HOME before it runs a job, and on this host the home is")
    console.print("    not there yet. The script restores the real home itself; the job")
    console.print(f"    first notes in {BOOT_HOOK_LOG} that it fired, then waits for the")
    console.print("    script to be readable. Put these lines LAST in the crontab: every job")
    console.print("    below them runs from / with HOME=/ in its environment, so a job that")
    console.print("    expands $HOME breaks unless it starts with its own export HOME=... .")
    console.print("    Where the drop-in applies, the hook repairs each boot after the")
    console.print("    fact rather than ordering the manager correctly in the first place,")
    console.print("    so it is a fallback there, not a replacement.")


def _owned_row(profile_root: Path | None, name: str) -> tuple[str, str, str]:
    """Render one ``list`` user-owned row: ``(name, project path, origin)``.

    Ownership is derived, not declared: most entries are there because a build
    copied the artifact out of the profile's convention tree, and the honest
    thing to show is *which* \u2014 a name whose profile slot is filled says
    "profile", one without says "in project" (a framework artifact claimed in
    place by an older OSPREY, or one the framework auto-registers).

    The path shown is the convention destination whenever the name has one,
    and only otherwise the catalog's output path. The two disagree exactly
    where the ownership does: the catalog lists a skill by its ``SKILL.md``,
    but ``skills/<name>`` in ``user_owned`` owns the whole directory, and that
    is what the row has to say.
    """
    try:
        target: ClaimTarget | None = resolve_claim_target(name)
    except ScaffoldClaimError:
        target = None

    artifact = BuildArtifactCatalog.default().get(name)
    if target is not None:
        project_rel = target.project_rel
    elif artifact is not None:
        project_rel = artifact.output_path
    else:
        project_rel = "?"

    profile_rel = target.profile_rel if target is not None else None
    if profile_root is not None and profile_rel and (profile_root / profile_rel).exists():
        # The slot is not spelled out: it is the name, and the profile root is
        # printed once at the foot of the listing.
        origin = "from profile"
    else:
        origin = "in project"
    return name, project_rel, origin


@scaffold.command(name="list")
@repo_option
def list_artifacts(repo):
    """List all build artifacts and their ownership status."""
    project_dir = _build_zone(repo)

    try:
        config = _load_config(project_dir)
    except click.ClickException:
        config = {}

    user_owned = get_user_owned(config)
    registry = BuildArtifactCatalog.default()
    profile_root = profile_root_or_none(project_dir)

    framework_managed = [
        art for art in registry.all_artifacts() if art.canonical_name not in user_owned
    ]
    # Walk `user_owned` itself, not the catalog: convention-derived ownership
    # covers artifacts the framework never renders (a profile's own skill), and
    # a catalog-only walk would show them nowhere at all.
    owned = [_owned_row(profile_root, str(name)) for name in user_owned]

    console.print("\n[bold]Build Artifacts[/bold]\n")

    if framework_managed:
        console.print("  [dim]Framework-managed:[/dim]")
        for art in framework_managed:
            console.print(
                f"    [success]\u2713[/success] {art.canonical_name:<35s} {art.description}"
            )

    if owned:
        console.print("\n  [dim]User-owned:[/dim]")
        for name, project_rel, origin in owned:
            console.print(
                f"    [bold]\u2605[/bold] {name:<35s} {project_rel:<34s} [dim]{origin}[/dim]"
            )

    if profile_root is not None:
        console.print(f"\n  [dim]Profile:[/dim] [path]{profile_root}[/path]")

    console.print()


@scaffold.command(name="claim")
@click.argument("name")
@repo_option
def claim(name, repo):
    """Move an artifact from the build zone to the profile.

    The profile is the source of truth, so claiming an artifact means putting it
    where the profile keeps that kind of artifact — agent/rules/safety.md,
    agent/skills/orbit-check/, ops/services/postgresql/. A file moves as a file;
    skills and services move as whole directories. The next build copies it back
    into the build zone and registers it as user-owned, so a rebuild never
    overwrites it and prune never unlinks it. A rule is the exception: it is
    written as its text under a `based_on` line naming the OSPREY text it was
    taken from, and every build places it in place of OSPREY's.

    The built copy is *moved*, not copied: after a claim the artifact lives in
    one place only — the source zone, which is the tracked one — until the next
    build renders it again.

    Examples:

    \b
      osprey scaffold claim agents/channel-finder
      osprey scaffold claim rules/safety
      osprey scaffold claim skills/orbit-check
      osprey scaffold claim services/postgresql
    """
    project_dir = _build_zone(repo)

    try:
        outcome = claim_into_profile(project_dir, name)
    except ScaffoldClaimError as exc:
        raise click.ClickException(str(exc)) from exc

    convention = _claimable_convention(outcome.target.name.split("/", 1)[0])
    if convention is not None and convention.pieces:
        console.print(
            f"\n  [success]✓[/success] Wrote {outcome.target.entry_noun} "
            f"{outcome.target.name} → [path]{outcome.profile_path}[/path]\n"
            "\n  Edit its text there. Every build places it in place of OSPREY's; its "
            "`based_on` line names the OSPREY text it was taken from.\n"
            "  Render the build zone again with:\n"
            f"    {_REBUILD_HINT}\n"
        )
        return
    noun = "directory" if outcome.target.is_directory else "file"
    console.print(
        f"\n  [success]✓[/success] Moved {noun} {outcome.target.project_rel} "
        f"→ [path]{outcome.profile_path}[/path]"
    )
    if outcome.is_layer:
        console.print(
            "  [dim]This project builds a layer; convention directories live "
            "at the profile root, so every render built from it gets this "
            f"{outcome.target.entry_noun}.[/dim]"
        )
    console.print(
        "\n  Edit it in the profile. Every build registers "
        f"[bold]{outcome.target.name}[/bold] as user-owned when it copies it in.\n"
        "  Render it into the build zone again with:\n"
        f"    {_REBUILD_HINT}\n"
    )


@scaffold.command(name="diff")
@click.argument("name")
@repo_option
def diff(name, repo):
    """Show diff between a framework template and your file.

    Renders the current framework template and compares it against
    your file at the canonical output path using a unified diff.

    Examples:

    \b
      osprey scaffold diff agents/channel-finder
      osprey scaffold diff rules/facility
    """
    project_dir = _build_zone(repo)
    config = _load_config(project_dir)
    user_owned = get_user_owned(config)

    if name not in user_owned:
        # Deliberately not "run claim first": a claim moves the artifact out of
        # the project, so the file this command diffs would be gone until the
        # next build copies it back from the profile.
        raise click.ClickException(
            f"'{name}' is not user-owned in config.yml, so it is still the framework's "
            "render — there is nothing of yours to compare it against. An artifact "
            "becomes user-owned when a build copies it in from the profile "
            f"(`osprey scaffold claim {name}` puts it there)."
        )

    registry = BuildArtifactCatalog.default()
    artifact = registry.get(name)
    if artifact is None:
        raise click.ClickException(f"Unknown artifact '{name}'.")

    manager = TemplateManager()

    if artifact.is_directory:
        # Directory artifact: per-file unified diff of the packaged template
        # tree against the project copy \u2014 verbatim on both sides (the .j2
        # files inside are deploy-time templates, not build-time renders).
        template_dir = manager.template_root / artifact.template_root / artifact.template_path
        user_dir = project_dir / artifact.output_path
        if not user_dir.is_dir():
            raise click.ClickException(f"Directory not found: {artifact.output_path}")

        framework_files = {
            p.relative_to(template_dir).as_posix() for p in template_dir.rglob("*") if p.is_file()
        }
        user_files = {
            p.relative_to(user_dir).as_posix() for p in user_dir.rglob("*") if p.is_file()
        }

        output_parts = []
        for rel in sorted(framework_files | user_files):
            fw_file = template_dir / rel
            usr_file = user_dir / rel
            fw_lines = (
                fw_file.read_text(encoding="utf-8").splitlines(keepends=True)
                if rel in framework_files
                else []
            )
            usr_lines = (
                usr_file.read_text(encoding="utf-8").splitlines(keepends=True)
                if rel in user_files
                else []
            )
            output_parts.append(
                "".join(
                    difflib.unified_diff(
                        fw_lines,
                        usr_lines,
                        fromfile=f"framework:{artifact.template_path}/{rel}",
                        tofile=f"yours:{artifact.output_path}/{rel}",
                    )
                )
            )

        output = "".join(output_parts)
        if output:
            click.echo(output)
        else:
            console.print(
                "[success]\u2713[/success] Your directory matches the current framework "
                "template. There are no differences."
            )
        return

    # Read user's file from canonical output path
    user_file = project_dir / artifact.output_path
    if not user_file.exists():
        raise click.ClickException(f"File not found: {artifact.output_path}")
    user_lines = user_file.read_text(encoding="utf-8").splitlines(keepends=True)

    # Render framework template
    from osprey.cli.templates.claude_code import build_claude_code_context, framework_helper_text

    ctx = build_claude_code_context(manager.template_root, manager.jinja_env, project_dir, config)
    claude_code_dir = manager.template_root / "claude_code"
    template_file = claude_code_dir / artifact.template_path

    if template_file.suffix == ".j2":
        template_rel = f"claude_code/{artifact.template_path}"
        template = manager.jinja_env.get_template(template_rel)
        framework_content = framework_helper_text(
            project_dir, artifact.output_path, template.render(**ctx), manager.jinja_env, ctx
        )
    else:
        framework_content = template_file.read_text(encoding="utf-8")

    framework_lines = framework_content.splitlines(keepends=True)

    # Generate unified diff
    diff_lines = difflib.unified_diff(
        framework_lines,
        user_lines,
        fromfile=f"framework:{artifact.template_path}",
        tofile=f"yours:{artifact.output_path}",
    )

    output = "".join(diff_lines)
    if output:
        click.echo(output)
    else:
        console.print(
            "[success]\u2713[/success] Your file matches the current framework template. "
            "There are no differences."
        )


@scaffold.command(name="unclaim")
@click.argument("name")
@repo_option
def unclaim(name, repo):
    """Release ownership and restore framework management.

    Removes the artifact from the user_owned list in config.yml and
    .osprey-manifest.json. The next `osprey build` will
    overwrite the file with the framework template.

    Ownership that a build derived from the profile is re-registered by the
    next build, so releasing it here holds only until then — the profile is
    where such an artifact is given up, by removing it from its convention
    directory (or excluding it in a layer).

    Examples:

    \b
      osprey scaffold unclaim agents/channel-finder
      osprey scaffold unclaim rules/safety
    """
    project_dir = _build_zone(repo)
    config = _load_config(project_dir)
    user_owned = get_user_owned(config)

    if name not in user_owned:
        raise click.ClickException(f"'{name}' is not user-owned in config.yml.")

    # Remove from config.yml
    update_config_remove_user_owned(project_dir, name)

    # Remove from manifest
    update_manifest_remove_user_owned(project_dir, name)

    console.print(f"  [success]\u2713[/success] Released ownership of {name}")

    # Asked through the published resolver, not re-derived: where an artifact
    # lives in the profile is one mapping, and a second copy of it here could
    # stop naming the file a claim actually moved. An unclaimable name is not an
    # error on this path — ownership has already been released, and the only
    # question left is whether the profile still supplies the file.
    try:
        candidate = profile_slot_for(project_dir, name)
    except ScaffoldClaimError:
        candidate = None
    profile_slot = candidate if candidate is not None and candidate.exists() else None

    if profile_slot is not None:
        styled = f"[path]{profile_slot}[/path]"
        console.print(
            f"\n  [warning]\u26a0[/warning] {still_supplied_by_profile_message(styled)}\n"
        )
        return

    registry = BuildArtifactCatalog.default()
    artifact = registry.get(name)
    if artifact is not None and artifact.is_directory:
        console.print("\n  Next `osprey build` will refresh it from the framework template.\n")
    else:
        console.print("\n  Next `osprey build` will overwrite it with the framework template.\n")


@scaffold.group(name="web-terminals", invoke_without_command=True)
@click.pass_context
def web_terminals(ctx):
    """Validate and render the web_terminals stanza.

    Reads the stanza from the repo's built config.yml, which the profile's
    config: block produces. Point at a repo with --repo, or run from inside
    one.

    Examples:

    \b
      osprey scaffold web-terminals lint
      osprey scaffold web-terminals render --repo ~/deployments/demo -o deploy/
    """
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


#: The retired ``--config PATH`` surface. Deliberately untyped and without
#: ``exists=True``: the option no longer names anything the CLI can read, and
#: the refusal below has to fire for a path that does not exist just as much as
#: for one that does — a Click existence check would pre-empt it with a message
#: that says nothing about where the stanza moved to.
_web_terminals_retired_config_option = click.option(
    "--config",
    "config_path",
    default=None,
    help="Removed. The stanza comes from the repo's built config.yml; see --repo.",
)


def _reject_retired_config_option(config_path: str | None) -> None:
    """Refuse ``--config``, naming what replaced it.

    ``--config`` pointed at a standalone facility-config.yml, a second source of
    truth for facts the profile already owns. That file is gone: the
    ``modules.web_terminals`` stanza now reaches the build zone through the
    profile's ``config:`` block, and the deployment artifacts around it through
    ``osprey scaffold ci`` and the profile's ``deploy:`` block. The option is
    kept for one release so an operator running the old command line is told
    where each half went instead of meeting an unknown-option error.

    Args:
        config_path: Whatever ``--config`` received, or ``None`` if unused.

    Raises:
        SystemExit: Whenever ``--config`` was supplied at all — valid path,
            missing path, or empty string. A bare exit rather than an exception
            carrying the text, because the message has already been reported on
            the operator's error channel by the line above; raising a
            :class:`~osprey_connectors.errors.ConfigurationError` here printed the refusal
            and then a traceback on top of it, which reads as a crash rather
            than as the deliberate tombstone it is.
    """
    if config_path is None:
        return
    message = (
        "--config is no longer supported: there is no facility-config.yml. "
        "The modules.web_terminals stanza lives in the repo's built "
        "config.yml, emitted from the profile's `config:` block — run this verb "
        "with --repo DIR, or from inside the repo. Its deployment artifacts "
        "come from `osprey scaffold ci`, driven by the profile's `deploy:` "
        "block. " + setup_remedy("the setup writes the profile both blocks live in")
    )
    logger.error("%s", message)
    raise SystemExit(1)


def _print_web_terminals_lint_errors(errors: list[Any]) -> None:
    """Print the ``modules.web_terminals lint`` "Errors:" block.

    Shared by ``lint`` (as part of its full errors+warnings report) and
    ``render``'s pre-render lint gate. Takes a list of
    ``osprey.deployment.web_terminals.lint.Finding`` (not type-hinted as such
    here to keep this module's lazy-import convention for that package).
    """
    console.print("  [dim]Errors:[/dim]")
    for finding in errors:
        console.print(f"    [error]\u2717[/error] [{finding.code}] {finding.message}")


def _print_web_terminals_lint_warnings(warnings: list[Any]) -> None:
    """Print the ``modules.web_terminals lint`` "Warnings:" block.

    The sibling of :func:`_print_web_terminals_lint_errors`, and it exists
    because the render gate used to filter the findings to errors and drop the
    rest on the floor. Some of what it dropped is the only report an operator
    ever gets: a privileged terminal with no login wall (``auth.method: token``,
    the default, or ``none``) is deliberately not build-failing (it is the
    shipped loopback posture, not a mistake), so discarding it means the
    exposure is never named anywhere.
    Advisory, never fatal \u2014 the caller decides what blocks.
    """
    console.print("  [dim]Warnings:[/dim]")
    for finding in warnings:
        console.print(f"    [warning]\u26a0[/warning] [{finding.code}] {finding.message}")


@web_terminals.command(name="lint")
@repo_option
@_web_terminals_retired_config_option
def web_terminals_lint(repo, config_path):
    """Validate this repo's modules.web_terminals stanza.

    Checks port-family allocation, reserved service names, and duplicate
    users. Exits non-zero if any error-severity finding is reported;
    warnings (e.g. an enabled module with zero configured users) do not
    fail the check, so this is safe to wire into a CI gate.

    Examples:

    \b
      osprey scaffold web-terminals lint
      osprey scaffold web-terminals lint --repo ~/deployments/demo
    """
    from osprey.repo_retired import deployment_root

    _reject_retired_config_option(config_path)

    from osprey.deployment.web_terminals.lint import lint_web_terminals

    repo_root = deployment_root(repo)
    config = _load_config(repo_root / BUILD_OUTPUT_DIR)
    # The repo root, not the working directory: a catalog entry's
    # `project_path` is relative to the deployment repo — the same anchor
    # `write_web_terminal_artifacts` resolves it against — so a lint run from
    # anywhere else used to read no render `config.yml` at all and report
    # every render as unprivileged.
    findings = lint_web_terminals(config, project_root=repo_root)
    notes = [f for f in findings if f.severity == "info"]
    for finding in notes:
        console.print(f"[dim]\u2139 [{finding.code}] {finding.message}[/dim]")

    if len(notes) == len(findings):
        console.print("[success]\u2713[/success] modules.web_terminals: no issues found\n")
        return

    errors = [f for f in findings if f.severity == "error"]
    warnings = [f for f in findings if f.severity == "warn"]

    console.print("\n[bold]modules.web_terminals lint[/bold]\n")

    if errors:
        _print_web_terminals_lint_errors(errors)

    if warnings:
        console.print("\n  [dim]Warnings:[/dim]")
        for finding in warnings:
            console.print(f"    [warning]\u26a0[/warning] [{finding.code}] {finding.message}")

    console.print()

    if errors:
        raise SystemExit(1)


@web_terminals.command(name="render")
@repo_option
@_web_terminals_retired_config_option
@click.option(
    "--output",
    "-o",
    "output_dir",
    type=click.Path(file_okay=False, resolve_path=True),
    required=True,
    help="Directory to write the rendered deployment artifacts into.",
)
@click.option(
    "--no-lint",
    is_flag=True,
    default=False,
    help="Skip the lint pre-check (by default, lint errors abort the render).",
)
def web_terminals_render(repo, config_path, output_dir, no_lint):
    """Render this repo's modules.web_terminals deployment artifacts.

    Writes the docker-compose overlay, nginx routing fragment, and static landing
    page into --output, creating the directory (and its nginx/ subdirectory) as
    needed. By default the stanza is linted first and error-severity findings
    abort the render; pass --no-lint to render anyway.

    Examples:

    \b
      osprey scaffold web-terminals render -o deploy/
      osprey scaffold web-terminals render --repo ~/deployments/demo -o deploy/
    """
    from osprey.repo_retired import deployment_root

    _reject_retired_config_option(config_path)

    from osprey.deployment.web_terminals.render import render_web_terminals
    from osprey.deployment.web_terminals.roster import login_titles_in, render_stop_grace

    repo_root = deployment_root(repo)
    config = _load_config(repo_root / BUILD_OUTPUT_DIR)

    if not no_lint:
        from osprey.deployment.web_terminals.lint import lint_web_terminals

        # `project_root` for the same reason `lint` passes it: render
        # `project_path` values anchor on the deployment repo, and a gate that
        # cannot find a render's rendered config.yml passes every roster.
        findings = lint_web_terminals(config, project_root=repo_root)
        errors = [f for f in findings if f.severity == "error"]
        warnings = [f for f in findings if f.severity == "warn"]
        if errors or warnings:
            console.print("\n[bold]modules.web_terminals lint[/bold]\n")
        if errors:
            _print_web_terminals_lint_errors(errors)
        # Printed even when nothing blocks. These are advisory by design, not by
        # omission, so dropping them is how an exposure the lint DID find
        # reaches nobody at all.
        if warnings:
            _print_web_terminals_lint_warnings(warnings)
        if errors or warnings:
            console.print()
        if errors:
            raise click.ClickException(
                "modules.web_terminals has lint errors; fix them or pass --no-lint to render anyway."
            )

    # The preview names the facility by the project name, the name a build
    # with no authored identity records; each shared card is titled by its
    # tiers/<name>.yml `name:`, as the deploy titles it.
    try:
        # Not a credential, so this preview carries it: how long each service
        # gets to stop is a fact of the compose file an operator reads here,
        # read off the renders' rendered configs.
        artifacts = render_web_terminals(
            config,
            stop_grace_renders=render_stop_grace(config, repo_root),
            facility_name=str(config.get("project_name") or ""),
            shared_titles=login_titles_in(repo_root / TIERS_DIRNAME),
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    output_path = Path(output_dir)
    written = []
    for relative_path, content in artifacts.items():
        target = output_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written.append(target)

    console.print("\n[bold]modules.web_terminals render[/bold]\n")
    for target in written:
        console.print(f"  [success]\u2713[/success] {target}")
    console.print()
