"""The ``osprey validate`` verb — check a deployment's source without building.

Validation is the cheap half of a build: resolve the ``extends:`` chain, check
the convention directories, the facility tree, service templates, lifecycle
steps and env vars, then lint the web stack against the config a build would
render. Nothing is written and nothing is started, which is what makes this the
verb a CI pipeline runs first and an operator runs after every profile edit.

Zero-argument is the normal spelling: the repo enclosing the working directory
is the thing being validated, found by the same walk every repo-scoped command
uses. The optional path argument stays for the one profile that is not a repo
root — a login file under ``tiers/``, a profile in its own right with its own
way to be wrong.

``osprey profile validate`` is the same verb spelled as part of the ``profile``
noun group, and both spellings are documented surface. Only the INTERFACE
differs — a required TARGET there, an optional one plus ``--repo`` here — so the
check itself lives once, in :func:`check_profile_file`, and both commands
resolve a profile file and hand it over. The two used to be copy-pasted bodies
and had already drifted into two failure headers, two next-step lines and two
wordings of the same refusal.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from osprey_connectors.errors import BuildProfileError

from .output import note, report, section
from .repo_resolver import PROFILE_FILENAME, find_repo_root, repo_option
from .styles import Styles

if TYPE_CHECKING:
    from osprey.deployment.web_terminals.render_groups import RenderGroup

    from .build_profile_person import DeploymentApps


def profile_file_at(target: Path) -> Path:
    """Return the profile file *target* names, directly or as its directory.

    Both spellings are accepted because both are things an operator has on
    hand: a directory (the repo root, or any directory holding a
    ``profile.yml``) and an explicit path to a profile file (how logins
    are named, since each is a file beside its siblings, not a directory).

    Raises:
        click.UsageError: When *target* is a directory with no profile.yml.
    """
    if target.is_dir():
        candidate = target / PROFILE_FILENAME
        if not candidate.is_file():
            raise click.UsageError(
                f"No {PROFILE_FILENAME} in {target}. Pass the profile file directly, or "
                f"create a deployment repo with `osprey init {target} --preset <NAME>`."
            )
        return candidate.resolve()
    return target.resolve()


def _refuse_engine_declaration(build_profile: Any, machine: Path, root: Path) -> None:
    """Refuse what is statically wrong with the machine's engine declaration.

    Nothing is refused when the machine declares no engine package.

    Raises:
        FacilityBuildError: A malformed declaration or entry, or an unfit wheel.
        click.UsageError: A local ``dependencies`` entry registers an engine.
    """
    from osprey_facility.engine_packages import read_declaration

    from .build_environment import refuse_declared_engine_inputs

    declaration = read_declaration(machine)
    try:
        refuse_declared_engine_inputs(build_profile, declaration, root)
    except BuildProfileError as e:
        raise click.UsageError(str(e)) from e


def _reject_unknown_layer_keys(profile_file: Path) -> None:
    """Refuse a login file spelling a key not legal in its kind.

    Checked on the file's own document, before it is merged over the root
    profile, so a deployment key in a tier is named against the tier's key set
    rather than accepted by the root set the merged document is parsed with.
    A root profile is left to the parser.
    """
    from .build_profile_document import _read_profile_document
    from .build_profile_load import layer_file_label, reject_unknown_kind_keys
    from .profile_root import resolve_profile_root

    kind = resolve_profile_root(profile_file)[1]
    if not kind.is_layer or not profile_file.is_file():
        return
    raw = _read_profile_document(profile_file)
    if isinstance(raw, dict):
        reject_unknown_kind_keys(raw, kind, layer_file_label(profile_file))


def _inner_call_key_warnings(
    build_profile: Any, repo_root: Path, *, groups: Iterable[RenderGroup]
) -> list[str]:
    """One sentence per enabled feature whose own model call has no API key.

    Read from :mod:`osprey.models.inner_calls`, over the keys a build of this
    profile would render (its render *groups* included) and the ``.env`` the
    deployment keeps its secrets in. Advisory: a missing key never fails the
    check.
    """
    from osprey.models.inner_calls import missing_key_warnings
    from osprey_connectors.workspace import BUILD_DIR_NAME

    from .build_cmd import profile_model_call_view
    from .build_environment import credential_environ

    return missing_key_warnings(
        profile_model_call_view(build_profile, repo_root, groups=groups),
        environ=credential_environ(repo_root / BUILD_DIR_NAME, profile_dir=repo_root),
    )


def person_rule_inputs(
    repo_root: Path,
    level: str,
    overlays: tuple[Path, ...] = (),
    *,
    apps: DeploymentApps | None = None,
    render: str | None = None,
) -> tuple[Any, Any]:
    """What the person-layer rules read for one person's card, as the build reads it.

    Args:
        repo_root: The deployment root.
        level: The stem of the card's access level's ``tiers/`` file.
        overlays: The host-variant overlays the build applies.
        apps: The deployment's applications
            (:func:`~osprey.cli.build_profile_person.deployment_apps`); read from
            *repo_root* when ``None``.
        render: The render group the card is in; the access level's base
            group when ``None``.

    Returns:
        ``(tier_render, apps)``: the access level's resolved document
        (:func:`~osprey.cli.build_profile_person.access_level_profile`) and what
        the deployment's applications add to the card's render group
        (:func:`~osprey.cli.build_profile_person.access_level_apps`).

    Raises:
        BuildProfileError: When the access level's file does not resolve.
    """
    from .build_profile_person import access_level_apps, access_level_profile, deployment_apps
    from .profile_root import TIERS_DIRNAME

    tier_file = Path(repo_root) / TIERS_DIRNAME / f"{level}.yml"
    tier_render = access_level_profile(repo_root, tier_file, overlays)
    if apps is None:
        apps = deployment_apps(Path(repo_root))
    return tier_render, access_level_apps(apps, render if render is not None else level)


def _tier_refusals(repo_root: Path, overlays: tuple[Path, ...]) -> list[str]:
    """The refusal each ``tiers/`` file meets when the build merges it over the deployment.

    The merge step only — the step that refuses a login setting what the
    deployment alone decides — with the same host-variant *overlays*. Parsing
    the merged document is left out: before the build parses a login render it
    adds the applications' panels and tools, which this check does not stage.
    """
    from .build_profile_document import _read_profile_document
    from .build_profile_merge import resolve_profile_document
    from .build_profile_resolve import read_root_overlays
    from .profile_root import ProfileKind, layer_files

    root_overlays, root_overlay_paths = read_root_overlays(overlays)
    errors: list[str] = []
    for kind, layer in layer_files(repo_root):
        if kind is not ProfileKind.TIER:
            continue
        try:
            raw = _read_profile_document(layer)
            if isinstance(raw, dict):
                resolve_profile_document(
                    raw,
                    layer.resolve(),
                    warn=False,
                    root_overlays=root_overlays,
                    root_overlay_paths=root_overlay_paths,
                )
        except BuildProfileError as e:
            errors.append(str(e))
    return errors


def person_file_errors(
    repo_root: Path,
    config: Any,
    overlays: tuple[Path, ...] = (),
    *,
    files: dict[str, Path] | None = None,
    roster_errors: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Every refusal of the deployment's person files, in the words the build uses.

    Each file is bound, read and judged over its access level
    (:func:`~osprey.cli.build_profile_person.judge_person_files`) with the
    inputs :func:`person_rule_inputs` resolves.

    Args:
        repo_root: The deployment root.
        config: The deployment's resolved ``config:`` block.
        overlays: The host-variant overlays the build applies.
        files: ``{name: path}`` of the person files to judge; every file under
            ``users/`` when ``None``, and then the per-user text under
            ``agent/context/`` too.
        roster_errors: The refusals of the deployment's roster lint
            (:func:`roster_lint_errors`). A card that does not resolve to an
            access level is refused there, where the build stops, so it is not
            refused here a second time.
    """
    from .build_profile_emit import effective_web_terminals
    from .build_profile_person import deployment_apps, judge_person_files
    from .profile_root import ProfileKind, layer_files, person_files

    whole = files is None
    if files is None:
        try:
            files = person_files(repo_root)
        except BuildProfileError as e:
            return [str(e)]
    if not files and not whole:
        return []
    # Read only when a person file binds to a card, as the rules need it.
    apps = deployment_apps(Path(repo_root)) if files else None
    errors, _accepted = judge_person_files(
        files,
        effective_web_terminals(config),
        tier_stems={
            layer.stem for kind, layer in layer_files(repo_root) if kind is ProfileKind.TIER
        },
        card_render=apps.card_render if apps is not None else None,
        level_inputs=lambda level, render: person_rule_inputs(
            repo_root, level, overlays, apps=apps, render=render
        ),
        roster_refused=bool(roster_errors),
        # The per-user text is judged against every person file of the
        # deployment, so only a whole-deployment check judges it.
        repo_root=repo_root if whole else None,
    )
    return errors


def roster_lint_errors(
    build_profile: Any, profile_root: Path, *, groups: Iterable[RenderGroup]
) -> list[str]:
    """The web-stack lint's refusals of *build_profile*, as ``osprey build`` refuses with them.

    The one check a roster card that does not resolve meets first: the build
    stops on these before it reaches any person file. *groups* are the
    deployment's render groups
    (:func:`~osprey.cli.build_profile_deploy.deployment_render_groups`), the
    renders the lint judges the roster against.
    """
    from .build_profile_deploy import deploy_aware_config_errors, profile_dispatch_tier

    return deploy_aware_config_errors(
        build_profile.deploy,
        build_profile.config,
        groups=groups,
        profile_root=profile_root,
        project_name=build_profile.project_name,
        dispatch_tier=profile_dispatch_tier(build_profile),
        agent_record=build_profile.agent_record,
        mcp_servers=build_profile.mcp_servers,
    )


def check_person_file(person_file: Path) -> None:
    """Validate one ``users/<name>.yml`` against the deployment it sits in.

    The file is bound to its roster card and judged over its access level
    exactly as :func:`check_profile_file` judges every person file of a
    deployment; the deployment's other person files are not read. The
    deployment's roster lint runs first, as it does in the build, so a card
    that does not resolve is refused in that lint's words.

    Raises:
        UpgradeRefused: When the deployment needs ``osprey upgrade`` or a
            newer release first, before anything is read.
        click.UsageError: With every refusal, so the caller exits 2.
    """
    from osprey.upgrade.gate import refuse_pending_upgrade

    from .build_profile import resolve_build_profile
    from .profile_root import PROFILE_FILENAME as ROOT_PROFILE
    from .profile_root import person_name
    from .variant_selection import resolve_variant_selection

    person_file = person_file.resolve()
    name = person_name(person_file)
    assert name is not None
    repo_root = person_file.parent.parent
    if (repo_root / ROOT_PROFILE).is_file():
        refuse_pending_upgrade(repo_root)
    try:
        variant = resolve_variant_selection(repo_root)
        overlays = (variant.path,) if variant.path is not None else ()
        build_profile, _profile_dir = resolve_build_profile(
            repo_root / ROOT_PROFILE, None, overlays
        )
        roster_errors = roster_lint_errors(
            build_profile, repo_root, groups=_render_groups(repo_root, overlays)
        )
        errors = [
            *roster_errors,
            *person_file_errors(
                repo_root,
                build_profile.config,
                overlays,
                files={name: person_file},
                roster_errors=roster_errors,
            ),
        ]
    except BuildProfileError as e:
        raise click.UsageError(str(e)) from e
    if errors:
        raise click.UsageError("Profile validation failed:\n  - " + "\n  - ".join(errors))
    report(f"✓ Person file is valid: {person_file}", style=Styles.SUCCESS)


def _render_groups(repo_root: Path, overlays: tuple[Path, ...]) -> tuple[RenderGroup, ...]:
    """The render groups a build of *repo_root* makes, or the refusal that stops them.

    A tier file the build refuses cannot be grouped. That refusal is reported
    as every other tier refusal is, under the ``Profile validation failed``
    header and in the build's words, rather than as a bare error.

    Raises:
        click.UsageError: With the tier refusals, when a tier file is refused.
        BuildProfileError: Any other reason the groups cannot be derived.
    """
    from .build_profile_deploy import deployment_render_groups

    try:
        return tuple(deployment_render_groups(repo_root))
    except BuildProfileError:
        tier_errors = _tier_refusals(repo_root, overlays)
        if not tier_errors:
            raise
        raise click.UsageError(
            "Profile validation failed:\n  - " + "\n  - ".join(tier_errors)
        ) from None


def _deployment_around(profile_file: Path) -> Path | None:
    """The deployment *profile_file* belongs to, read off where it lies; None when there is none.

    A file in a layer directory (``tiers/``, ``apps/`` or a retired one)
    belongs to the directory above it, any other file to its own directory;
    that directory is a deployment when it holds the deployment's profile.
    """
    from osprey.utils.workspace import LAYER_DIR_KINDS, RETIRED_LAYER_DIRS

    parent = profile_file.resolve().parent
    in_layer_dir = parent.name in LAYER_DIR_KINDS or parent.name in RETIRED_LAYER_DIRS
    root_dir = parent.parent if in_layer_dir else parent
    return root_dir if (root_dir / PROFILE_FILENAME).is_file() else None


def check_profile_file(profile_file: Path) -> None:
    """Validate the profile at *profile_file* and print the verdict.

    The whole of what both spellings of the verb do once a profile file has been
    named: resolve the ``extends:`` chain, run the profile's own consistency
    check, lint the declared web stack against the config a build would render,
    say whether the preset a materialized profile came from has moved on, and
    report.

    The host-variant overlay is applied first, exactly as ``osprey build``
    applies it. Without that, this verb would judge a document no host builds:
    a repo whose ``.env.variant`` selects ``profiles/teststand.yml`` would be
    called valid on the strength of the tracked profile while the render the
    build produces is the merged one — and the operator would find out at build
    time, from the verb they ran validate to stay ahead of.

    Args:
        profile_file: An existing profile file — a repo's ``profile.yml`` or a
            login file.

    Raises:
        click.UsageError: With every accumulated problem, so the caller exits 2.
        FacilityBuildError: When ``machine:`` names no usable machine root, the
            same stop ``osprey build`` raises.
        UpgradeRefused: When the deployment the file belongs to needs
            ``osprey upgrade`` or a newer release first, the same stop
            ``osprey build`` raises, before the profile is read.
        RetiredRootRefused: When the deployment the file belongs to holds
            anything at a retired root path, the same stop ``osprey build``
            raises, before the profile is read.
        RetiredLayoutRefused: When the facility tree holds a source at a
            retired path, the same stop ``osprey build`` raises.
    """
    from osprey.deployment.web_terminals.auth_credentials import retired_password_default_errors
    from osprey.repo_retired import refuse_retired_layout
    from osprey.upgrade.gate import refuse_pending_upgrade

    from .build_profile import resolve_build_profile
    from .build_profile_canopy import (
        profile_home_screen_errors,
        profile_screen_set_warnings,
        repo_home_screen_errors,
        repo_screen_set_warnings,
    )
    from .build_profile_deploy import (
        deploy_aware_config_warnings,
        limits_block_errors,
        profile_dispatch_tier,
    )
    from .build_profile_document import refuse_layer_file_spellings
    from .build_profile_presets import bundled_layer_file_refusal
    from .build_profile_timezone import system_timezone_errors, system_timezone_reminders
    from .build_profile_updates import preset_update_note
    from .profile_root import resolve_profile_root
    from .variant_selection import VARIANT_DIRNAME, VariantSelection, resolve_variant_selection

    layer_refusal = bundled_layer_file_refusal(profile_file)
    if layer_refusal is not None:
        raise click.UsageError(layer_refusal)
    # A deployment whose stamp rows stop this release stops here, before the
    # retired-layout refusal and before any of its profiles is read.
    deployment_root = _deployment_around(profile_file)
    if deployment_root is not None:
        refuse_pending_upgrade(deployment_root)

    try:
        root_dir, kind = resolve_profile_root(profile_file)
    except BuildProfileError as e:
        # A deployment at a retired root layout gets that refusal first, as
        # every other command gives it: it is the wider stop.
        if deployment_root is not None:
            refuse_retired_layout(deployment_root)
        raise click.UsageError(str(e)) from e
    # The file belongs to a deployment when its profile root holds the
    # deployment's profile; a deployment holding anything at a retired path
    # stops here, before any of its profiles is read.
    deployment = (root_dir / PROFILE_FILENAME).is_file()
    if deployment:
        refuse_retired_layout(root_dir)

    variant = VariantSelection(name=None, path=None)
    try:
        # Only a deployment has a host variant, and it overlays the deployment's
        # profile.yml: a login file named directly is judged over the root its
        # render merges over, so the setting is read off that root, never off
        # the `tiers/` or `apps/` directory.
        if kind.is_layer or profile_file.name == PROFILE_FILENAME:
            variant = resolve_variant_selection(root_dir)
        _reject_unknown_layer_keys(profile_file)
        if deployment and not kind.is_layer:
            refuse_layer_file_spellings(root_dir)
        overlays = (variant.path,) if variant.path is not None else ()
        build_profile, profile_dir = resolve_build_profile(profile_file, None, overlays)
        # Named explicitly rather than left to resolution's internals: this
        # command exists to run exactly this check, so it must not become a
        # no-op if resolution ever stops validating on its own.
        build_profile.validate(profile_dir)
    except BuildProfileError as e:
        raise click.UsageError(str(e)) from e

    # Where the deployment reads its facility, checked exactly as the build
    # checks it: a `machine:` naming an empty submodule or overlapping the
    # facility tree, or a facility tree holding sources at retired paths, stops
    # here with the same facility stop the build would raise.
    facility_roots = build_profile.resolved_facility_roots(profile_dir)
    if deployment:
        refuse_retired_layout(root_dir, facility_roots)
    else:
        from osprey_facility.retired import refuse_retired

        refuse_retired(facility_roots.machine, facility_roots.content)

    # The engine packages the machine declares, judged as the build judges them
    # before it runs any engine: the declaration's own refusals, a declared wheel
    # the VA image cannot install, and a local dependency smuggling an engine into
    # the project image. Static only — no engine is called and no container started.
    _refuse_engine_declaration(build_profile, facility_roots.machine, root_dir)

    # The multi-user web stack the profile declares, judged on the config the
    # build would render — the `config:` block with the `deploy:` block's
    # contributions applied. Checked from the command rather than inside
    # `validate()`, which also runs during profile resolution — see
    # `lint_profile_config`.
    # The profile's own directory, not the working directory: the `tiers/` and
    # `apps/` files the web lint reads sit beside the profile. Passing it is what
    # makes `osprey validate --repo <path>`, and a run from any subdirectory,
    # read the same files a run from the repo root reads — without it the
    # render half of the lint silently sees nothing and reports the profile
    # valid.
    profile_root = profile_file.parent
    dispatch_tier = profile_dispatch_tier(build_profile)
    # The renders a build of this deployment makes, grouped as the build groups
    # them — this host's variant included — so the lint and the model-call view
    # judge the catalog the build writes. Only the deployment's own profile.yml
    # projects renders: a login file named directly is judged on its own, its
    # directory holding no tier files of its own.
    try:
        render_groups = (
            _render_groups(root_dir, overlays)
            if deployment and profile_file.name == PROFILE_FILENAME and profile_root == root_dir
            else ()
        )
    except BuildProfileError as e:
        raise click.UsageError(str(e)) from e
    roster_errors = roster_lint_errors(build_profile, profile_root, groups=render_groups)
    web_errors = list(roster_errors)
    # A sibling call, not a line inside `deploy_aware_config_errors`: that
    # function judges the multi-user web stack against the deploy block, and
    # `osprey build` runs it over the RENDERED config as well. A per-type
    # `limits_checking` block is neither web-stack business nor a render fact —
    # it is a claim the `config:` block makes about a posture, checked once,
    # here and in the build's own profile-side pass. Folded into the web lint it
    # would be asked twice during a build and refuse the same profile twice.
    web_errors = [
        *web_errors,
        *limits_block_errors(build_profile.config),
        *system_timezone_errors(build_profile.config),
        *retired_password_default_errors(build_profile.env.defaults),
    ]
    # The CANOPY home screen, as `osprey build` judges it: a repo's profile
    # together with every login file the build renders, a file named
    # directly on its own, against the library under the deployment's `web/`.
    try:
        if profile_file.name == PROFILE_FILENAME:
            web_errors.extend(repo_home_screen_errors(build_profile, profile_root, overlays))
            screen_set_warnings = repo_screen_set_warnings(build_profile, profile_root, overlays)
        else:
            web_errors.extend(profile_home_screen_errors(build_profile, profile_dir))
            screen_set_warnings = profile_screen_set_warnings(build_profile, profile_dir)
    except BuildProfileError as e:
        raise click.UsageError(str(e)) from e
    # Every access level and every person file, refused in the words the build
    # refuses them with: a deployment-scoped key in a `tiers/` file, and a
    # `users/` file that does not bind to its card or sets what a person may not.
    if deployment and profile_file.name == PROFILE_FILENAME:
        tier_errors = _tier_refusals(root_dir, overlays)
        web_errors.extend(tier_errors)
        web_errors.extend(
            error
            for error in person_file_errors(
                root_dir, build_profile.config, overlays, roster_errors=roster_errors
            )
            if error not in tier_errors
        )
    if web_errors:
        # "Profile validation failed", not "Build profile ...": the success line
        # below says "Profile is valid", and `BuildProfile.validate` already owns
        # the "Build profile validation failed" header for its own errors.
        raise click.UsageError("Profile validation failed:\n  - " + "\n  - ".join(web_errors))

    # Advisory findings are printed rather than raised: they name real exposures
    # (a privileged terminal with no login wall — `auth.method: token` or `none`) that are not
    # mistakes every deployment has made, so they must not fail a CI gate — but
    # a finding nobody prints is a finding nobody has.
    for warning in (
        *deploy_aware_config_warnings(
            build_profile.deploy,
            build_profile.config,
            groups=render_groups,
            profile_root=profile_root,
            project_name=build_profile.project_name,
            dispatch_tier=dispatch_tier,
            agent_record=build_profile.agent_record,
        ),
        # The same UTC reminder `osprey build` prints.
        *system_timezone_reminders(build_profile.config),
        # A declared screen set this machine does not hold, as the build says it.
        *screen_set_warnings,
        # The features that call a model themselves and have no API key: the
        # same sentences `osprey build` and `osprey web` print.
        *_inner_call_key_warnings(build_profile, root_dir, groups=render_groups),
    ):
        note(f"⚠ {warning}")

    # Whether the presets this repo took have changed since it last took them:
    # one line, never a refusal. The profile is the operator's to edit, and
    # applying what a preset changed is `osprey init --revalidate`'s job. The
    # real checks above are what refuse.
    try:
        update_note = preset_update_note(profile_file)
    except BuildProfileError as e:
        raise click.UsageError(str(e)) from e
    if update_note:
        note(update_note)

    # Before the verdict, and worded as `osprey build` words it: the reader has
    # to know WHICH document was judged before being told it is fine.
    if variant.selected:
        note(
            f"host variant {variant.name} "
            f"({VARIANT_DIRNAME}/{variant.name}.yml over {PROFILE_FILENAME})"
        )

    report(f"✓ Profile is valid: {profile_file}", style=Styles.SUCCESS)

    rows: list[tuple[str, object]] = [("Name", build_profile.name)]
    # Named separately because "valid" says nothing about whether the deploy
    # coordinates were read at all: a profile that omits the block and one whose
    # block checked out otherwise print the same line.
    if build_profile.deploy is not None:
        deploy = build_profile.deploy
        rows.append(("Deploy", f"{deploy.ci} CI → {deploy.host.user}@{deploy.host.name}"))
    section("", rows)

    report("")
    report("Next steps:")
    note("1. Render the deployment: osprey build")
    note("2. Re-run this command after editing the profile")


@click.command()
@click.argument("target", required=False, type=click.Path(exists=True, path_type=Path))
@repo_option
def validate(target: Path | None, repo: Path | None) -> None:
    """Check the deployment profile without building.

    With no argument, validates the deployment repo enclosing the working
    directory. TARGET names a different profile to check instead — a login file
    under tiers/, or a directory holding a profile.yml — or one person file under
    users/, checked against the deployment it sits in.

    A deployment's check covers every login file under tiers/ and every person
    file under users/, refused in the words osprey build refuses them with.

    Resolves extends: chains and runs the full consistency check — convention
    directories, the data: tree, service templates, lifecycle steps, env vars —
    then lints the declared web stack against the config a build would render.
    Every problem found is reported, not just the first.

    For a profile `osprey init` wrote, and each login file it copied, a note
    says when the bundled preset has changed since. Your own edits to the
    profile are never refused: it is yours to change.

    Judges what this host builds: when .env.variant selects an overlay under
    profiles/, that overlay is merged in first, and named in the output.

    Exits 0 when the profile is valid, 2 with the accumulated errors when it is
    not, so a CI job can gate on it.

    Examples:

    \b
      $ osprey validate
      $ osprey validate tiers/readonly.yml
      $ osprey validate users/alice.yml
      $ osprey validate --repo ~/my-assistant
    """
    if target is not None and repo is not None:
        raise click.UsageError(
            "--repo and TARGET both name what to validate. Drop one: --repo picks "
            "the deployment repo, TARGET picks a specific profile file."
        )

    if target is not None:
        from .profile_root import person_name

        # A person file is never a profile on its own: it is judged over its
        # access level, against the deployment two directories up.
        if target.is_file() and person_name(target) is not None:
            check_person_file(target)
            return
        profile_file = profile_file_at(target)
    else:
        # The resolver guarantees the marker is a file at the root it returns,
        # so there is no second existence check to make here.
        profile_file = find_repo_root(repo) / PROFILE_FILENAME

    check_profile_file(profile_file)
