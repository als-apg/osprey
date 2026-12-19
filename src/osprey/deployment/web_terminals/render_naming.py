"""The one spelling of a render's name and directory, and the projection of every render.

A deployment builds one project per render group: each tier file in ``tiers/``
renders its base group, and the cards whose applications differ from their
tier's base render the tier file again as a group of their own
(:mod:`~osprey.deployment.web_terminals.render_groups` decides the groups, not
the tier files alone). Each render is named after the deployment's
``project_name`` and the group's name — the tier file's stem for a base
group — and the same pair names its directory under ``build/``, its image tag
(``<project>:local``) and the ``project``/``project_path`` of its entry in the
render projection —
``modules.web_terminals.renders.<name>`` — the build writes into
``build/config.yml``. Every producer of those names — the build that renders a
login, the projection, the profile lint that runs before any render, and the
refusal that tells an operator where a render should be — derives them here, so
``project == basename(project_path)`` holds by construction.

A login is used one of two ways: as a person's tier, or as a shared card that
``modules.web_terminals.shared`` names. One file has one audience, so a name
used both ways is refused: :func:`render_kind_conflict` states the refusal and
:func:`render_project` raises it when told which names are used which way.

A card whose applications differ from its tier's renders on a group of its own.
:func:`group_render_name` spells that group's name from the tier and the
difference alone, and :func:`render_kind_conflict` refuses a group name that
another render already uses.

A person with a settings file of their own, ``users/<p>.yml``, gets a render of
their own as well, ``build/<project>-<p>``: their access level's login with
their card's applications and their file laid over it. Its catalog entry
(:func:`person_projection`) names the access level it is built from and
carries that login's knobs.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from osprey_connectors.workspace import BUILD_DIR_NAME

if TYPE_CHECKING:
    from osprey.deployment.web_terminals.render_groups import RenderGroup

__all__ = [
    "RENDERS_KEY",
    "RENDER_FILE_KNOBS",
    "GROUP_NAME_MAX",
    "RENDER_KIND_GROUP",
    "RENDER_KIND_PERSON",
    "RENDER_KIND_SHARED",
    "RENDER_KIND_TIER",
    "derived_renders",
    "group_render_name",
    "person_projection",
    "render_project",
    "render_kind_conflict",
    "render_projection",
]

#: The kind of a tier file's base render, and the use of a render as a
#: person's access level.
RENDER_KIND_TIER = "tier"

#: The use of a render as a shared card: ``modules.web_terminals.shared``
#: names it.
RENDER_KIND_SHARED = "shared"

#: The render of one person's settings file ``users/<p>.yml`` laid over their
#: access level's login.
RENDER_KIND_PERSON = "person"

#: The kind of a derived group: the render of the cards whose applications
#: differ from their tier's base render in the same way.
RENDER_KIND_GROUP = "group"

#: The longest group name; a longer one is cut and suffixed with a hash.
GROUP_NAME_MAX = 48

_GROUP_NAME_CUT = GROUP_NAME_MAX - 9  # 39 characters, then ``-<8 hex>``


def _hex(payload: Any, length: int) -> str:
    """The first *length* hex digits of the SHA-256 of *payload*'s canonical JSON."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def _access_text(access: Any) -> Any:
    """The authored access set in a canonical, hashable-as-JSON form."""
    if isinstance(access, (tuple, list)):
        return sorted(str(member) for member in access)
    return access


def _app_token(app: str, choice: Any, base: Any) -> str:
    """The token naming how *choice* differs from the base's *base* for *app*."""
    shown, panel_hidden, access = choice
    if not shown:
        return f"{app}-off"
    token = app
    if panel_hidden:
        token += "-hidden"
    if _access_text(access) != _access_text(base[2]):
        token += f"-a{_hex(_access_text(access), 4)}"
    return token


def group_render_name(tier: str, base: Any, result: Any) -> str:
    """The render name of the group whose cards share *result*.

    The base group — *result* equal to *base* in every application — is named
    after its tier, so a deployment that names no individual keeps every render
    name it had. Any other group is ``<tier>-`` and the sorted tokens of the
    applications where it differs from the base: ``<app>`` when shown, plus
    ``-hidden`` when its panel is hidden, plus ``-a<4 hex>`` when its authored
    access set differs; ``<app>-off`` when the base shows it and the group does
    not. A name longer than :data:`GROUP_NAME_MAX` is cut to 39 characters and
    suffixed ``-<8 hex>``.

    Only the tier and the applications' authored choices enter the name — never
    the audience, the shared cards or the writes word — so it is the same
    whichever other groups or logins the deployment has.

    Args:
        tier: The tier file's stem.
        base: The tier's base result (an
            :class:`~osprey.deployment.web_terminals.render_groups.EffectiveResult`).
        result: The group's result, of the same tier.

    Returns:
        The group's render name.
    """
    base_apps = dict(base.apps)
    own_apps = dict(result.apps)
    from osprey.deployment.web_terminals.render_groups import UNSHOWN

    pairs = (
        (app, tuple(own_apps.get(app, UNSHOWN)), tuple(base_apps.get(app, UNSHOWN)))
        for app in set(base_apps) | set(own_apps)
    )
    tokens = sorted(_app_token(app, own, theirs) for app, own, theirs in pairs if own != theirs)
    if not tokens:
        return tier
    name = "-".join([tier, *tokens])
    if len(name) <= GROUP_NAME_MAX:
        return name
    return f"{name[:_GROUP_NAME_CUT]}-{_hex([tier, tokens], 8)}"


def render_kind_conflict(
    name: str,
    kind: str,
    *,
    tiers: Collection[str] = (),
    shared: Collection[str] = (),
    groups: Collection[str] = (),
    worker_image: str | None = None,
) -> str | None:
    """Why *name* cannot be used as *kind*, or ``None`` when it can.

    A login is a person's tier or a shared card, never both: the two uses
    would share the render ``build/<project>-<name>``, and a shared card is
    sealed read-only for everyone on the roster, so there is no person's
    access level to build from the same file.

    Args:
    A derived group's name (:data:`RENDER_KIND_GROUP`) is refused when a tier,
    a shared card, the worker image or another group already uses it: two
    groups spelled alike (tier ``ops`` with app ``a-b``, tier ``ops-a`` with
    app ``b``) would share one render.

    Args:
        name: The render's name — a login file's stem, or a group's name.
        kind: :data:`RENDER_KIND_TIER`, :data:`RENDER_KIND_SHARED` or
            :data:`RENDER_KIND_GROUP`.
        tiers: The names the deployment uses as tiers.
        shared: The names the deployment lists under
            ``modules.web_terminals.shared``.
        groups: The names of the deployment's other derived groups (for a
            group, without itself).
        worker_image: The dispatch worker's render name, when it has one.

    Returns:
        The refusal, naming both uses, or ``None``.
    """
    if kind == RENDER_KIND_GROUP:
        if name in tiers:
            other = "the tier file tiers/" + f"{name}.yml"
        elif name in shared:
            other = "a shared login in modules.web_terminals.shared"
        elif worker_image is not None and name == worker_image:
            other = "the dispatch worker's render"
        elif name in groups:
            other = "another group, of different applications"
        else:
            return None
        return (
            f"the group render {name!r} has the same name as {other}; both would render "
            f"to build/<project>-{name}. Rename the tier file or the application whose "
            "name makes the two alike"
        )
    if kind in (RENDER_KIND_TIER, RENDER_KIND_SHARED) and name in groups:
        return (
            f"{name!r} is a login file's name and also a group render's name; both would "
            f"render to build/<project>-{name}. Rename the login file"
        )
    if kind == RENDER_KIND_TIER and name in shared:
        return (
            f"{name!r} is used as a tier but is also a shared login in "
            f"modules.web_terminals.shared; a login is a tier or a shared card, never "
            f"both (both would render to build/<project>-{name}). Point the tier "
            f"reference at another file in tiers/, or open the login from its shared card"
        )
    if kind == RENDER_KIND_SHARED and name in tiers:
        return (
            f"shared login {name!r} in modules.web_terminals.shared is also used as a "
            f"tier; a login is a tier or a shared card, never both (both would render to "
            f"build/<project>-{name}). Rename one of the two files"
        )
    return None


def render_project(
    project_name: str,
    render: str,
    *,
    kind: str | None = None,
    tiers: Collection[str] = (),
    shared: Collection[str] = (),
) -> tuple[str, str]:
    """The render name and repo-relative render directory of one login.

    Args:
        project_name: The deployment's ``project_name`` (already
            compose-normalized — the profile refuses any other spelling).
        render: The render's name: a login file's stem.
        kind: :data:`RENDER_KIND_TIER` or :data:`RENDER_KIND_SHARED` to have
            the name checked against *tiers* and *shared*; ``None`` names the
            render without the check.
        tiers: The names the deployment uses as tiers.
        shared: The names the deployment lists as shared logins.

    Returns:
        ``(project, project_path)`` — ``<project_name>-<render>`` and
        ``build/<project_name>-<render>``.

    Raises:
        ValueError: When *kind* is given and :func:`render_kind_conflict`
            refuses the name.
    """
    if kind is not None:
        problem = render_kind_conflict(render, kind, tiers=tiers, shared=shared)
        if problem is not None:
            raise ValueError(problem)
    project = f"{project_name}-{render}"
    return project, f"{BUILD_DIR_NAME}/{project}"


#: The rendered-config key the build projects every render under.
RENDERS_KEY = "modules.web_terminals.renders"

#: Top-level keys of a login file the projection carries, when set.
RENDER_FILE_KNOBS: tuple[str, ...] = ("extra_mounts", "seed_base", "image")


def render_projection(
    repo_root: Path, project_name: str, groups: Iterable[RenderGroup]
) -> dict[str, dict[str, Any]]:
    """Every render the build makes of *repo_root*, as the rendered config states it.

    One entry per render group
    (:func:`~osprey.deployment.web_terminals.render_groups.derive_render_groups`):
    ``kind`` (:data:`RENDER_KIND_TIER` for a tier file's base group,
    :data:`RENDER_KIND_GROUP` for a derived one), ``tier`` (the tier file the
    group renders from), ``cards`` (its member cards), ``build_profile`` (that
    file, relative to *repo_root*), ``project`` and ``project_path`` from
    :func:`render_project`, and ``extra_mounts``, ``seed_base`` and ``image``
    copied from the tier file's top level when it sets them. Values are copied
    verbatim; their well-formedness is lint's to judge. A file that does not
    parse as a mapping contributes no knob — the build that renders it names
    the problem.

    Args:
        repo_root: The deployment repo, the directory holding ``profile.yml``.
        project_name: The deployment's ``project_name``.
        groups: The deployment's render groups; none projects nothing.

    Returns:
        ``{name: {kind, tier, cards, build_profile, project, project_path, ...}}``
        in group order; empty when there is no group.

    Raises:
        BuildProfileError: When two layer files share a stem — the same login
            in ``tiers/`` and the retired layer directory — since both would
            render to one directory.
    """
    # Imported in-function: the deployment layer loads none of the CLI at
    # import time.
    from osprey.cli.profile_root import layer_files
    from osprey.utils.workspace import TIERS_DIRNAME
    from osprey_connectors.errors import BuildProfileError

    groups = tuple(groups)
    if not groups:
        return {}
    files: dict[str, Path] = {}
    for _kind, path in layer_files(repo_root):
        twin = files.setdefault(path.stem, path)
        if twin != path:
            raise BuildProfileError(
                f"{twin} and {path} are both the login {path.stem!r}; a render is "
                f"named by its file, so both would render to build/<project>-{path.stem}. "
                "Keep one of them"
            )
    projection: dict[str, dict[str, Any]] = {}
    for group in groups:
        layer = files.get(group.tier_file)
        project, project_path = render_project(project_name, group.name)
        entry: dict[str, Any] = {
            "kind": RENDER_KIND_TIER if group.base else RENDER_KIND_GROUP,
            "tier": group.tier_file,
            "cards": list(group.cards),
            "build_profile": (
                layer.relative_to(repo_root).as_posix()
                if layer is not None
                else f"{TIERS_DIRNAME}/{group.tier_file}.yml"
            ),
            "project": project,
            "project_path": project_path,
        }
        top = _layer_top_level(layer) if layer is not None else {}
        for knob in RENDER_FILE_KNOBS:
            if knob in top:
                entry[knob] = copy.deepcopy(top[knob])
        projection[group.name] = entry
    return projection


def person_projection(
    repo_root: Path, project_name: str, web_terminals: Any
) -> dict[str, dict[str, Any]]:
    """Every person render the build makes of *repo_root*, as the rendered config states it.

    One entry per person file the roster binds
    (:func:`~osprey.cli.build_profile_person_binding.person_access_levels`):
    ``kind`` (:data:`RENDER_KIND_PERSON`), ``project`` and ``project_path``
    from :func:`render_project` under the person's name, ``tier`` — the access
    level the render is built from — and the ``RENDER_FILE_KNOBS`` that
    access level's login file sets, copied verbatim. A person file cannot set
    a knob, so the person's render runs with their access level's.

    Args:
        repo_root: The deployment repo, the directory holding ``profile.yml``.
        project_name: The deployment's ``project_name``.
        web_terminals: The deployment's ``modules.web_terminals`` subtree.

    Returns:
        ``{person: {kind, project, project_path, tier, ...}}`` in name order;
        empty when the deployment has no person file or serves no web terminal.

    Raises:
        BuildProfileError: When ``users/`` holds an entry that is not a person
            file (:func:`~osprey.cli.profile_root.person_files`).
    """
    from osprey.cli.build_profile_person_binding import person_access_levels
    from osprey.cli.profile_root import ProfileKind, layer_files, person_files

    if not (isinstance(web_terminals, Mapping) and web_terminals.get("enabled")):
        return {}
    files = person_files(repo_root)
    if not files:
        return {}
    tiers = {path.stem: path for kind, path in layer_files(repo_root) if kind is ProfileKind.TIER}
    levels = person_access_levels(files, web_terminals, tier_stems=set(tiers), app_renders=())
    return {
        name: _render_entry(RENDER_KIND_PERSON, project_name, name, tiers[level], tier=level)
        for name, level in levels.items()
    }


def _render_entry(
    kind: str, project_name: str, name: str, login_file: Path, **fields: Any
) -> dict[str, Any]:
    """One catalog entry: *kind*, the project of render *name*, *fields*, then
    the ``RENDER_FILE_KNOBS`` *login_file* sets, copied verbatim."""
    project, project_path = render_project(project_name, name)
    entry: dict[str, Any] = {
        "kind": kind,
        "project": project,
        "project_path": project_path,
        **fields,
    }
    top = _layer_top_level(login_file)
    for knob in RENDER_FILE_KNOBS:
        if knob in top:
            entry[knob] = copy.deepcopy(top[knob])
    return entry


def reads_shared_base(login_file: Path) -> bool:
    """Whether the login *login_file* defines reads the shared web-terminal base text.

    It does unless the file sets ``seed_base: false`` at its top level; any
    other value reads as the default, as the roster resolves it.
    """
    return _layer_top_level(login_file).get("seed_base") is not False


def _layer_top_level(path: Path) -> Mapping[str, Any]:
    """The top-level mapping of one login file; empty when it has none."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return {}
    return document if isinstance(document, Mapping) else {}


def derived_renders(
    config: Mapping[str, Any],
    project_name: str,
    repo_root: Path | None,
    *,
    groups: Iterable[RenderGroup],
    dispatch_tier: str | None = None,
) -> dict[str, dict[str, Any]]:
    """The ``renders`` keys the build writes into the root render of *repo_root*.

    One dotted ``modules.web_terminals.renders.<name>`` key per render
    (:func:`render_projection`), laid over the profile's own ``config:``
    entries — the profile never spells one; validation refuses it. Written when
    *config* stands up a web-terminal stack of its own, or when the deployment's
    dispatch workers run at a tier, whose image is named from this projection
    whether or not a terminal is deployed beside them. Empty otherwise — a login
    render disables the module and is handed no dispatch tier, so a
    render never projects renders-of-a-render — and empty when there is no repo
    to enumerate or no group to project.

    Args:
        config: A profile's ``config:`` block, in any spelling the profile
            accepts (dotted, nested or mixed).
        project_name: The deployment's ``project_name``.
        repo_root: The deployment repo, or ``None`` when there is none.
        groups: The deployment's render groups
            (:func:`~osprey.deployment.web_terminals.render_groups.derive_render_groups`);
            ``()`` from a caller with no deployment to derive them from.
        dispatch_tier: The deployment's ``dispatch.tier``, or ``None`` when it
            sets none or *config* is a login's render.
    """
    from osprey.cli.build_profile_emit import effective_web_terminals

    serves_renders = bool(effective_web_terminals(config).get("enabled")) or bool(dispatch_tier)
    if repo_root is None or not serves_renders:
        return {}
    return {
        f"{RENDERS_KEY}.{name}": entry
        for name, entry in render_projection(Path(repo_root), project_name, groups).items()
    }
