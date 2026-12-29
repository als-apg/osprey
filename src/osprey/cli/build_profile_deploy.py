"""The ``deploy:`` block — where a profile's project is built, pushed, and run.

The profile directory is the single source of facility truth, so the coordinates
a deployment needs — which CI platform builds it, which registry holds the
images, which host runs them — live in the profile alongside everything else,
not in a second file with its own schema.

The block is deliberately narrow. It carries only what a pipeline consumes and
nothing a profile already answers: no LLM provider, no timezone, no control
system, no user roster. Those keys are *rejected by name* rather than ignored,
because a facility that writes them here has put a fact somewhere the build
will never read it. Deploy-scoped environment variables are named here but
declared through the profile's own ``env.required`` / ``env.defaults`` channel,
which is the one place a built project's ``.env`` template comes from.

Shapes, parsing and the block's rules are all here rather than split across the
loader modules: the block is closed and small, and the CI-scaffolding verbs that
consume it want exactly one import.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osprey_connectors.connection import ENV_NAME_RE
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import (
    CONTAINER,
    IN_PROCESS,
    LIMITS_CHECKING_LEAF,
    LIMITS_LEAVES,
    LIMITS_MODES,
    SERVING_KEY,
    SERVING_LEAF,
    SERVING_MODES,
    SET_CONTROL_SYSTEM_TYPES,
    STANDIN,
    TARGET_VA,
    VIRTUAL_ACCELERATOR,
    resolve_target,
    serving_value_error,
)

if TYPE_CHECKING:
    from osprey.agent_record.config import AgentRecordConfig
    from osprey.deployment.web_terminals.render_groups import RenderGroup

#: CI platforms with a shipped pipeline template. ``deploy.ci`` selects one of
#: these by name; the scaffolding verbs key their template lookup off the same
#: value, so a platform absent here has nothing to render and is refused at
#: validation rather than at scaffold time.
SUPPORTED_CI_PLATFORMS: tuple[str, ...] = ("gitlab",)

#: How the deploy host obtains its images. ``registry`` pulls what CI built;
#: ``local`` builds them on the host, which is what a facility with no CI or no
#: reachable registry does.
IMAGE_SOURCES: tuple[str, ...] = ("registry", "local")

#: Keys the profile already owns, mapped to where the fact actually goes. The
#: legacy facility-config file held these beside the deploy coordinates, so a
#: facility porting one will paste them in; naming the real home turns a
#: silently-ignored key into a one-line fix.
_PROFILE_OWNED_KEYS: dict[str, str] = {
    "llm": "the profile's own `provider:` and `model:` keys",
    "facility": "the profile's `name:` key, plus `config:` entries for the rest",
    "timezone": "the profile's `config:` key `system.timezone`",
    "control_system": "the profile's `config:` key `control_system.type`",
    "users": "the profile's `config:` key `modules.web_terminals.users`",
    "personas": (  # retired-spelling
        "one file per tier in `tiers/` and per app in `apps/` beside profile.yml"
    ),
    "default_persona": (  # retired-spelling
        "the profile's `config:` key `modules.web_terminals.default_tier`"
    ),
    "ci_image_prefix": (
        "the profile's `config:` key `images.base_registry`, the registry standing in for "
        "docker.io (it keeps Docker Hub's paths, so the jobs pull `library/python:3.12-slim` "
        "from it)"
    ),
}

#: Environment declarations have one channel for the whole profile, so the
#: deploy block names variables but never declares them.
_ENV_CHANNEL_KEYS: tuple[str, ...] = ("env", "environment")

#: The rendered config section a per-type limits posture lives in, and the
#: dotted spelling of the same path for a spelling-agnostic lookup. The block's
#: own key and the leaves that make it complete come from
#: :mod:`osprey_connectors.types`, which is where the resolvers read them: a
#: build that refused a different pair than the runtime answers with would be
#: refusing profiles the deployment can honour, or passing ones it cannot.
_CONTROL_SYSTEM_KEY = "control_system"
_CONNECTOR_SEGMENTS: tuple[str, ...] = (_CONTROL_SYSTEM_KEY, "connector")
_CONNECTOR_PREFIX = ".".join(_CONNECTOR_SEGMENTS)
#: The simulator settings only the simulator in process reads: one in a
#: container would be read by nothing.
IN_PROCESS_ONLY_LEAVES = ("evolve", "response_delay_ms")

#: The rendered-config subtree the multi-user web stack reads at deploy time.
#: ``deploy.image_source`` is propagated into it at build time, which is what
#: makes the deploy block the fact's only home in the profile.
WEB_TERMINALS_CONFIG_PATH = "modules.web_terminals"

#: The leaf inside it that ``deploy.image_source`` owns.
IMAGE_SOURCE_CONFIG_KEY = f"{WEB_TERMINALS_CONFIG_PATH}.image_source"

#: The top-level rendered key the web tier names its terminal images from. In
#: registry mode the build fills it from ``deploy.registry.url``, or from the
#: stack-wide ``images.registry``, when the profile's ``config:`` block names
#: none.
REGISTRY_URL_CONFIG_KEY = "registry.url"

#: The stack-wide registry axis every OSPREY-built service image is named
#: under. A registry-mode deploy block fills it from ``deploy.registry.url``.
IMAGES_REGISTRY_CONFIG_KEY = "images.registry"

#: The stack-wide tag axis. It is the one place a deployment states its tag:
#: the service images read it, and the web tier's
#: ``modules.web_terminals.image_tag`` is filled from it.
IMAGES_TAG_CONFIG_KEY = "images.tag"

#: The web tier's own tag leaf, a per-tier override of the stack-wide tag.
IMAGE_TAG_CONFIG_KEY = f"{WEB_TERMINALS_CONFIG_PATH}.image_tag"

#: The rendered switch the lifecycle reads before any image build. A
#: registry-mode deploy block turns it on: a host that pulls what CI built
#: builds nothing.
PREBUILT_IMAGES_CONFIG_KEY = "prebuilt_images"

#: The tag a registry-mode deployment pulls when its profile states none. It is
#: the tag the web tier has always defaulted to and the one the scaffolded
#: pipeline moves on the default branch, so the service images follow it
#: rather than the ``local`` tag a building host gives its own images.
REGISTRY_MODE_DEFAULT_TAG = "latest"

#: Where the build writes ``dispatch.tier`` in the rendered config
#: (``_inject_dispatch``), and so where the lint view carries it.
DISPATCH_TIER_CONFIG_KEY = "services.dispatch_worker.tier"

_KNOWN_DEPLOY_KEYS = frozenset({"ci", "registry", "host", "image_source", "external_projects"})
_KNOWN_REGISTRY_KEYS = frozenset({"url", "token_env_var"})
_KNOWN_HOST_KEYS = frozenset({"name", "fqdn", "user", "project_path"})
_KNOWN_EXTERNAL_PROJECT_KEYS = frozenset({"name", "url", "image", "token_env_var"})


@dataclass
class DeployRegistry:
    """Where CI pushes images and the deploy host pulls them from."""

    url: str
    """Registry URL including port and project path, without a scheme —
    ``git.example.org:5050/physics/production/facility-profiles``."""
    token_env_var: str | None = None
    """Name of the variable holding the registry credential. The value lives in
    the deployment's ``.env``; declare the variable under ``env.required``."""


@dataclass
class DeployHost:
    """The server the deployment runs on."""

    name: str
    """SSH-resolvable hostname — ``ssh <name>`` must work for the operator."""
    project_path: str
    """Absolute path to the facility repo's checkout on that server."""
    user: str
    """SSH user that owns the checkout and runs the containers."""
    fqdn: str | None = None
    """Fully-qualified name developers reach the host by, when the short name
    only resolves on the facility network."""


@dataclass
class ExternalProject:
    """Another project's image this deployment also pulls."""

    name: str
    url: str
    image: str
    token_env_var: str | None = None


@dataclass
class DeployConfig:
    """The parsed ``deploy:`` block."""

    ci: str
    host: DeployHost
    registry: DeployRegistry | None = None
    image_source: str = "registry"
    external_projects: list[ExternalProject] = field(default_factory=list)


def parse_deploy_block(raw: dict[str, Any]) -> DeployConfig | None:
    """Parse and validate a profile's ``deploy:`` block.

    Every problem in the block is reported at once rather than one per run: a
    facility filling this in for the first time is transcribing a handful of
    coordinates, and finding them wrong one round-trip at a time is the slowest
    possible way to learn the shape.

    Args:
        raw: The resolved raw profile dict.

    Returns:
        The parsed config, or ``None`` when the profile declares no ``deploy:``
        block — deployment coordinates are opt-in, and a profile that only ever
        builds locally needs none.

    Raises:
        BuildProfileError: If the block is not a mapping, names a key the
            profile owns elsewhere, or is missing/misshapen anywhere.
    """
    block = raw.get("deploy")
    if block is None:
        return None
    if not isinstance(block, dict):
        raise BuildProfileError(f"Profile 'deploy' must be a mapping (got {type(block).__name__})")

    problems: list[str] = []
    _reject_relocated_keys(block, problems)
    _reject_unknown_deploy_keys(block, problems)

    ci = _parse_ci(block, problems)
    image_source = _parse_image_source(block, problems)
    registry = _parse_registry(block, image_source, problems)
    host = _parse_host(block, problems)
    external_projects = _parse_external_projects(block, problems)
    _reject_duplicate_image_source(raw.get("config"), image_source, problems)

    if problems:
        raise BuildProfileError(
            "Profile 'deploy' block is invalid:\n  - " + "\n  - ".join(problems)
        )

    assert ci is not None and host is not None  # narrows: problems was empty
    return DeployConfig(
        ci=ci,
        host=host,
        registry=registry,
        image_source=image_source,
        external_projects=external_projects,
    )


# ---------------------------------------------------------------------------
# image_source: one home in the profile, one value in the rendered config
# ---------------------------------------------------------------------------


def config_image_source_spelling(config: Any) -> str | None:
    """How a profile's ``config:`` block spells ``image_source``, if it does.

    Two spellings reach the same rendered leaf, and both are in use: the dotted
    key ``modules.web_terminals.image_source``, and an ``image_source`` inside a
    ``modules.web_terminals`` subtree mapping. Callers need to know *which* one
    a profile wrote in order to name it back.

    Returns:
        The offending ``config:`` key, or ``None`` when the block spells it
        nowhere. A ``modules:`` mapping nested under ``config:`` is checked too
        — it is a discouraged spelling but a legal one, and a duplicate hiding
        there would defeat the whole point of looking.
    """
    if not isinstance(config, dict):
        return None
    if IMAGE_SOURCE_CONFIG_KEY in config:
        return IMAGE_SOURCE_CONFIG_KEY
    subtree = config.get(WEB_TERMINALS_CONFIG_PATH)
    if isinstance(subtree, dict) and "image_source" in subtree:
        return f"{WEB_TERMINALS_CONFIG_PATH}: image_source"
    modules = config.get("modules")
    if isinstance(modules, dict):
        nested = modules.get("web_terminals")
        if isinstance(nested, dict) and "image_source" in nested:
            return "modules: web_terminals: image_source"
    return None


def config_registry_url_spelling(config: Any) -> str | None:
    """How a profile's ``config:`` block spells ``registry.url``, if it does.

    Any spelling counts as the facility's own value, and that value wins over
    the deploy block's: it is kept, not refused. A ``registry:`` key whose value
    is not a mapping (``null`` or a scalar) is the facility's own statement
    about the whole section, so it counts too; a ``registry:`` mapping without
    ``url`` does not.

    Returns:
        The ``config:`` spelling that names the key, for a caller that reports
        it, or ``None`` when the block names it nowhere.
    """
    if not isinstance(config, dict):
        return None
    if REGISTRY_URL_CONFIG_KEY in config:
        return REGISTRY_URL_CONFIG_KEY
    if "registry" in config:
        section = config["registry"]
        if not isinstance(section, dict):
            return "registry"
        if "url" in section:
            return "registry: url"
    return None


def declares_web_terminals(config: Any) -> bool:
    """Whether a profile's ``config:`` block configures the web-terminal stack.

    The propagation target has to already exist: writing ``image_source`` into
    a config with no ``modules.web_terminals`` would invent a module the
    facility never asked for, and the deploy runtime reads the leaf only from
    inside that module.
    """
    if not isinstance(config, dict):
        return False
    for key, value in config.items():
        if not isinstance(key, str):
            continue
        if key == WEB_TERMINALS_CONFIG_PATH or key.startswith(f"{WEB_TERMINALS_CONFIG_PATH}."):
            return True
        if key == "modules" and isinstance(value, dict) and "web_terminals" in value:
            return True
    return False


def deploy_config_overrides(deploy: DeployConfig | None, config: Any) -> dict[str, Any]:
    """The ``config:`` entries the ``deploy:`` block contributes to the render.

    The deploy block is where a profile says how its host gets images, and
    ``image_source: registry`` is a statement about the whole host: it pulls
    what CI built and builds nothing. Every reader of that statement has its
    own rendered key, so the build writes each one from the block:

    - ``images.registry``, the registry every OSPREY-built service image is
      named under, from ``deploy.registry.url``;
    - ``images.tag``, the tag those images carry, as
      :data:`REGISTRY_MODE_DEFAULT_TAG` when the profile states none: a host
      that only pulls has no ``local`` image to start;
    - ``prebuilt_images: true``, the switch the lifecycle reads before any
      build;
    - ``registry.url``, the registry the web tier names its images from, when
      the profile configures the web-terminal stack.

    Each of those is written only where ``config:`` does not state the key in
    any spelling (:func:`~osprey.cli.build_profile_reach.spelled_values`,
    :func:`config_registry_url_spelling`). A stated key is the facility's own
    value for that reader and is kept: a web tier pointed at another registry,
    or ``prebuilt_images: false`` on a host that pulls its web tier and builds
    its services, stays what the profile wrote.

    ``image_source`` itself always goes in, in either mode, when the profile
    configures the web-terminal stack, which reads it from
    ``modules.web_terminals.image_source``; a ``config:`` spelling of it is
    refused at parse time. Without that stack the leaf has no rendered home
    and inventing one would add a module the facility never declared.

    Returns:
        Overrides to apply *after* the profile's own ``config:`` entries, so a
        leaf lands inside whatever subtree those wrote. Empty when there is
        nothing to contribute.
    """
    if deploy is None:
        return {}
    from .build_profile_reach import spelled_values

    overrides: dict[str, Any] = {}
    web_stack = declares_web_terminals(config)
    if web_stack:
        overrides[IMAGE_SOURCE_CONFIG_KEY] = deploy.image_source
    if deploy.image_source != "registry" or deploy.registry is None:
        return overrides
    fills: dict[str, Any] = {
        IMAGES_REGISTRY_CONFIG_KEY: deploy.registry.url,
        IMAGES_TAG_CONFIG_KEY: REGISTRY_MODE_DEFAULT_TAG,
        PREBUILT_IMAGES_CONFIG_KEY: True,
    }
    overrides.update(
        {key: value for key, value in fills.items() if not spelled_values(config, key)}
    )
    if web_stack and config_registry_url_spelling(config) is None:
        overrides[REGISTRY_URL_CONFIG_KEY] = deploy.registry.url
    return overrides


def web_image_axis_overrides(deploy: DeployConfig | None, config: Any) -> dict[str, Any]:
    """The web tier's registry and tag, filled from the stack-wide image axes.

    ``images.registry`` and ``images.tag`` are the one registry and the one tag
    a deployment states. The web tier reads its own keys, ``registry.url`` and
    ``modules.web_terminals.image_tag``, so the build writes those from the
    axes wherever ``config:`` leaves them unstated. A deployment then moves
    every image it pulls by editing one tag. The axes are read as the render
    will carry them: what ``config:`` states, with what the deploy block
    contributes (:func:`deploy_config_overrides`) laid over it.

    A stated web-tier key is a per-tier override and is kept, so a deployment
    that pulls its terminals from another registry, or at another tag, gets
    what it wrote. Nothing is filled in local mode, which reads neither key,
    nor for a profile that does not configure the web-terminal stack.

    The fill is made at build time from the profile. ``OSPREY_IMAGE_REGISTRY``
    and ``OSPREY_IMAGE_TAG`` move the service images for one shell and do not
    reach the web tier.

    Returns:
        Overrides to apply after the profile's ``config:`` entries and the
        deploy block's. Empty when there is nothing to contribute.
    """
    if not declares_web_terminals(config):
        return {}
    from osprey.deployment.compose_generator import _axis_config_value

    from .build_profile_load import _config_images_subtree
    from .build_profile_reach import spelled_values

    deploy_overrides = deploy_config_overrides(deploy, config)
    effective = {**config, **deploy_overrides}
    stated_sources = [
        value for _spelling, value in spelled_values(effective, IMAGE_SOURCE_CONFIG_KEY)
    ]
    if stated_sources and stated_sources[-1] == "local":
        return {}

    images = _config_images_subtree(effective)
    axes: dict[str, str] = {}
    for leaf in ("registry", "tag"):
        try:
            axes[leaf] = _axis_config_value(f"images.{leaf}", images.get(leaf)).strip()
        except ValueError:
            # A value no image reference can carry: the axis's own reader
            # refuses it by name, and the web tier is given nothing to follow.
            axes[leaf] = ""

    overrides: dict[str, Any] = {}
    registry = axes["registry"].rstrip("/")
    if registry and config_registry_url_spelling(effective) is None:
        overrides[REGISTRY_URL_CONFIG_KEY] = registry
    if axes["tag"] and not spelled_values(config, IMAGE_TAG_CONFIG_KEY):
        overrides[IMAGE_TAG_CONFIG_KEY] = axes["tag"]
    return overrides


def profile_dispatch_tier(profile: Any) -> str | None:
    """A resolved profile's ``dispatch.tier``, or ``None`` when it sets none.

    Read defensively, as the lint view's callers hand it on: a profile without
    a ``dispatch:`` block — or a stand-in that carries none — has no dispatch
    tier.
    """
    dispatch = getattr(profile, "dispatch", None)
    tier = getattr(dispatch, "tier", None)
    return tier if isinstance(tier, str) and tier else None


def deployment_render_groups(repo_root: Path) -> tuple[RenderGroup, ...]:
    """The render groups a build of *repo_root* makes, as every lint caller passes them.

    The deployment's profiles resolved as the build resolves them (this host's
    variant included,
    :func:`~osprey.deployment.web_terminals.render_groups.deployment_profiles`)
    and grouped by
    :func:`~osprey.deployment.web_terminals.render_groups.derive_render_groups`,
    so ``osprey validate`` and the build's own lint judge the catalog the build
    writes.

    Args:
        repo_root: The deployment root, the directory holding ``profile.yml``.

    Returns:
        The groups, base groups first per tier file.

    Raises:
        BuildProfileError: A profile does not resolve, or a line or a group
            name is refused.
    """
    from osprey.deployment.web_terminals.render_groups import (
        deployment_profiles,
        derive_render_groups,
    )

    host, tiers = deployment_profiles(repo_root)
    return derive_render_groups(host, tiers)


def build_lint_view(
    deploy: DeployConfig | None,
    config: Any,
    project_name: str | None,
    *,
    groups: Iterable[RenderGroup],
    profile_root: Path | None = None,
    dispatch_tier: str | None = None,
    provider: str | None = None,
    pipeline: str | None = None,
    ariel_server_on: bool = False,
    provider_catalog: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The config the profile lint judges: the ``config:`` block as the build renders it.

    This is the one mirror of what the build derives from a profile. The
    producer of every derived key is the build (the framework template
    ``templates/project/config.yml.j2`` and the injectors); a reader that has no
    render reads this view, and ``tests/cli/test_inner_call_key_warnings.py``
    renders the template and holds the template-written keys here to it.

    Six contributions over the profile's own entries, each one the build
    also writes into ``build/config.yml``:

    - what the ``deploy:`` block contributes (:func:`deploy_config_overrides`);
    - the web tier's registry and tag, where they follow the stack-wide image
      axes (:func:`web_image_axis_overrides`);
    - the render projection ``modules.web_terminals.renders`` — one entry per
      render group in *groups*, its ``project`` / ``project_path`` derived
      from ``project_name``
      (:func:`~osprey.deployment.web_terminals.render_naming.derived_renders`);
    - ``project_name`` itself, at the root, where the rendered config carries
      it — so the rules that compare a render's project with the deployment's
      own (the project-image shadow, the render collisions) judge real values
      before any render exists;
    - ``dispatch.tier`` as ``services.dispatch_worker.tier``, the key the build
      writes it under, so the lint names the dispatch tier among the renders
      the deployment serves by one key at both altitudes;
    - the keys that say which features call a model, laid in only when the
      caller hands over the profile fields the template writes them from:
      ``claude_code.provider`` from *provider*; with *ariel_server_on*,
      ``logbook.composition.provider`` and the ARIEL semantic processor's
      ``provider`` from the same field; ``channel_finder.pipeline_mode`` from
      *pipeline*; ``api.providers`` from *provider_catalog*. ``osprey validate``
      reads them through :func:`osprey.models.inner_calls.missing_key_warnings`;
      the web lint does not pass them and sees the view it always saw.

    It never lays in ``control_system.login_tiers``: the build stages that map
    only into the shared containers' configs, never into the ``config.yml`` this
    view stands for, so a view carrying it is a profile spelling it — refused
    by :func:`deploy_aware_config_errors`
    (:func:`~osprey.cli.build_profile_schema.login_tiers_key_errors`).

    Args:
        deploy: The profile's parsed ``deploy:`` block, or ``None``.
        config: The profile's ``config:`` block.
        project_name: The profile's top-level ``project_name:``, or ``None``
            when it states none (nothing is derived from an absent name).
        groups: The deployment's render groups (:func:`deployment_render_groups`),
            the renders the projection lists; ``()`` projects no render.
        profile_root: The deployment repo whose tier files the groups render
            from; ``None`` projects no render.
        dispatch_tier: The profile's ``dispatch.tier``, or ``None`` when it
            sets none (nothing is written then, as the build writes nothing).
        provider: The profile's ``provider:``.
        pipeline: The channel-finder paradigm the render names; ``None`` when
            it renders no ``channel_finder`` block.
        ariel_server_on: Whether the ARIEL server resolves enabled, the gate
            the template puts on its two ARIEL-dependent blocks.
        provider_catalog: The catalog the build renders as ``api.providers``.

    Returns:
        A flat bag of the profile's dotted keys with the derived ones laid over.
    """
    view: dict[str, Any] = {
        **config,
        **deploy_config_overrides(deploy, config),
        **web_image_axis_overrides(deploy, config),
    }
    if dispatch_tier is not None:
        view[DISPATCH_TIER_CONFIG_KEY] = dispatch_tier
    if project_name:
        from osprey.deployment.web_terminals.render_naming import derived_renders

        view.update(
            derived_renders(
                config, project_name, profile_root, groups=groups, dispatch_tier=dispatch_tier
            )
        )
        view["project_name"] = project_name
    if provider:
        view["claude_code.provider"] = provider
        if ariel_server_on:
            view["logbook.composition.provider"] = provider
            view["ariel.enhancement_modules.semantic_processor.provider"] = provider
    if pipeline:
        view["channel_finder.pipeline_mode"] = pipeline
    if provider_catalog is not None:
        view["api.providers"] = dict(provider_catalog)
    return view


def deploy_aware_config_errors(
    deploy: DeployConfig | None,
    config: Any,
    *,
    groups: Iterable[RenderGroup],
    profile_root: Path | None = None,
    project_name: str | None = None,
    dispatch_tier: str | None = None,
    agent_record: AgentRecordConfig | None = None,
    mcp_servers: Mapping[str, Any] | None = None,
) -> list[str]:
    """Lint a profile's web stack against the config the BUILD will render.

    The lint reads a ``config:`` block, but not every fact it checks is spelled
    there: ``image_source`` lives in the ``deploy:`` block and reaches the
    rendered config through :func:`deploy_config_overrides`. Linting the raw
    block therefore judges a profile on a view no deployment ever runs — a
    facility that correctly states ``image_source: local`` once, in the deploy
    block, would be told its (defaulted) ``registry`` mode is missing a
    ``registry.url`` it does not need. A registry-mode deploy block also
    supplies ``registry.url``, so a facility that names its registry once in
    ``deploy.registry.url`` is not told the URL is missing. The same holds for
    a facility that names it once as the stack-wide ``images.registry``, which
    the web tier follows (:func:`web_image_axis_overrides`).

    So the lint runs on the merged view, and this function is where the merge
    and the lint are paired. Both command surfaces that gate on the lint
    (``osprey profile validate`` and ``osprey build``'s pre-check) call THIS,
    not the two halves: a profile that validates must build, and one function is
    the only way to keep that true.

    A profile with no ``deploy:`` block and no stack-wide image axis is judged
    on its raw block: :func:`deploy_config_overrides` contributes nothing
    without the block, and :func:`web_image_axis_overrides` nothing without an
    axis or without the web-terminal stack.

    This stays out of ``BuildProfile.validate()``, which also runs during
    profile *resolution* — ``lint_profile_config``'s own docstring has the
    reason the engine belongs to the commands.

    Args:
        deploy: The profile's parsed ``deploy:`` block, or ``None``.
        config: The profile's ``config:`` block.
        groups: The deployment's render groups (:func:`deployment_render_groups`):
            the renders the projection lists, so a caller with a deployment
            that passes ``()`` gets a lint that sees no render. ``()`` only
            where there is no deployment to derive them from.
        profile_root: The directory the profile being linted lives in. Its
            ``tiers/`` and ``apps/`` are the files the renders are made from, so
            a caller that omits it gets a lint that sees no render — and would
            pass a roster the profile gate exists to refuse. Every command
            surface passes it.
        project_name: The profile's top-level ``project_name:``; see
            :func:`build_lint_view` for what is derived from it.
        dispatch_tier: The profile's ``dispatch.tier``; see
            :func:`build_lint_view`.
        agent_record: The profile's parsed ``agent_record:`` block. Its named
            readers are judged here, against the roster and the sign-in method
            of the merged view. ``None`` is a profile with no block, whose
            defaults name no reader.
        mcp_servers: The profile's loaded ``mcp_servers:`` map, which the
            ``config:`` block does not carry; the facility write lint
            (:func:`facility_write_errors`) reads it beside the
            ``claude_code.servers`` the block may persist.

    Returns:
        The lint messages that must fail the command, empty when it passes.
    """
    # Imported in-function: this module is on `BuildProfile`'s import chain, and
    # the lint engine pulls in the whole web-terminals package behind it.
    from osprey.agent_record.config import reader_errors
    from osprey.deployment.web_terminals.lint import _nest_dotted, profile_config_errors

    from .build_profile_schema import login_tiers_key_errors

    view = build_lint_view(
        deploy,
        config,
        project_name,
        groups=groups,
        profile_root=profile_root,
        dispatch_tier=dispatch_tier,
    )
    nested = _nest_dotted(view)
    return [
        # The view carries what the profile spells, so the key the build stages
        # is refused on the same view the lint judges.
        *login_tiers_key_errors(view),
        *profile_config_errors(view, profile_root=profile_root),
        *(reader_errors(agent_record, nested) if agent_record is not None else []),
        *facility_write_errors(nested, mcp_servers),
    ]


def deploy_aware_config_warnings(
    deploy: DeployConfig | None,
    config: Any,
    *,
    groups: Iterable[RenderGroup],
    profile_root: Path | None = None,
    project_name: str | None = None,
    dispatch_tier: str | None = None,
    agent_record: AgentRecordConfig | None = None,
) -> list[str]:
    """The advisory half of :func:`deploy_aware_config_errors`, on the same merged view.

    Paired with the errors here for the same reason the merge is: a profile that
    validates must build, and a profile that draws an advisory from one command
    must draw the same one from the other. Both command surfaces print these
    above their success line — an exposure nobody prints is an exposure nobody
    has, and the whole-deployment one (no login wall — ``auth.method: token`` or
    ``none`` — in front of a privileged terminal) is deliberately not an error,
    so printing is the only way it reaches an operator at all.
    """
    from osprey.agent_record.config import reader_warnings
    from osprey.deployment.web_terminals.lint import _nest_dotted, profile_config_warnings

    view = build_lint_view(
        deploy,
        config,
        project_name,
        groups=groups,
        profile_root=profile_root,
        dispatch_tier=dispatch_tier,
    )
    nested = _nest_dotted(view)
    return [
        *profile_config_warnings(view, profile_root=profile_root),
        *(reader_warnings(agent_record, nested) if agent_record is not None else []),
        *write_gateway_only_warnings(nested),
        *unknown_control_system_type_warnings(nested),
    ]


def unknown_control_system_type_warnings(config: Mapping[str, Any]) -> list[str]:
    """One warning when ``control_system.type`` names no registered connector.

    A warning and not a refusal, because an application of the deployment may
    register the name when it loads, which this process does not see. The known
    names are the connector registry's, read once its built-ins are in it; the
    built-ins import their optional drivers on connect, so none is needed here.

    Nothing is said of a dotted path, which the factory imports as a class; of
    an unset type, which the factory reports itself; or of a value that
    references the environment, which is no name until the config is loaded.
    Takes nested or dotted keys.
    """
    from osprey.deployment.web_terminals.lint import _nest_dotted
    from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors

    section = _nest_dotted(config).get(_CONTROL_SYSTEM_KEY)
    stated = section.get("type") if isinstance(section, dict) else None
    if not stated:
        return []
    name = str(stated)
    if "." in name or "$" in name:
        return []
    register_builtin_connectors()
    known = ConnectorFactory.list_control_systems()
    if name in known:
        return []
    return [
        f"control_system.type is {name!r}, which is not a connector OSPREY knows. That is "
        "fine if an application of this deployment registers it; otherwise set it to one "
        f"of the known names: {', '.join(sorted(known))}."
    ]


def write_gateway_only_warnings(config: Mapping[str, Any]) -> list[str]:
    """One warning per configured machine reached only through a write gateway.

    The write switch has two layers: every write is refused in software while
    it is off, and the network backs that by giving the run a read-only gateway
    to read through. A connector block whose ``gateways`` has a ``write_access``
    entry and no ``read_only`` one reads through its write gateway while off
    (that is the gateway role the connector selects for such a table), so only
    the software layer holds. That is a supported shape, not an error; the
    build says so and names the key that adds the second layer.

    Walks the connector blocks *config* spells — a machine type the profile does
    not configure has no gateways to judge. Takes nested or dotted keys.
    """
    from osprey.deployment.web_terminals.lint import _nest_dotted
    from osprey_connectors.ipc import ROLE_READ_ONLY, ROLE_WRITE_ACCESS

    control_system = _nest_dotted(config).get("control_system")
    connectors = control_system.get("connector") if isinstance(control_system, dict) else None
    if not isinstance(connectors, dict):
        return []
    warnings: list[str] = []
    for kind, block in connectors.items():
        gateways = block.get("gateways") if isinstance(block, dict) else None
        if not isinstance(gateways, dict):
            continue
        if not gateways.get(ROLE_WRITE_ACCESS) or gateways.get(ROLE_READ_ONLY):
            continue
        prefix = f"control_system.connector.{kind}.gateways"
        warnings.append(
            f"control_system.connector.{kind} has a write gateway and no read-only "
            "gateway: while writes are off it reads through the write gateway, so only "
            "the software refusal backs the write switch for this machine — the network "
            f"layer cannot. Add {prefix}.{ROLE_READ_ONLY} (address and port of a "
            f"read-only gateway) next to {prefix}.{ROLE_WRITE_ACCESS}."
        )
    return warnings


def facility_write_errors(
    config: Mapping[str, Any], mcp_servers: Mapping[str, Any] | None = None
) -> list[str]:
    """The facility write lint: undeclared write-looking tools.

    On a server that declares ``writes:``, a tool that asks for permission, or
    whose name carries a destructive marker, and that the list leaves out, is
    refused, naming the tool to add at the key path the server is spelled
    under. A server with no list is not judged: its ``hooks`` and
    ``permissions`` decide.

    Reads the profile's loaded *mcp_servers* (``McpServerDef`` or mappings) and
    the ``claude_code.servers`` specs *config* persists; a server named in both
    is judged once, from *mcp_servers*. Takes nested or dotted keys.
    """
    from osprey.deployment.web_terminals.lint import _nest_dotted

    nested = _nest_dotted(config)
    servers: dict[str, tuple[str, Any, Any]] = {}
    claude_code = nested.get("claude_code")
    persisted = claude_code.get("servers") if isinstance(claude_code, dict) else None
    if isinstance(persisted, dict):
        for name, spec in persisted.items():
            if isinstance(spec, dict) and spec.get("enabled", True) is not False:
                servers[str(name)] = (
                    f"config.claude_code.servers.{name}",
                    spec.get("permissions"),
                    spec.get("writes"),
                )
    for name, sdef in (mcp_servers or {}).items():
        where = f"mcp_servers.{name}"
        if isinstance(sdef, Mapping):
            servers[str(name)] = (where, sdef.get("permissions"), sdef.get("writes"))
        else:
            servers[str(name)] = (
                where,
                getattr(sdef, "permissions", None),
                getattr(sdef, "writes", None),
            )

    errors: list[str] = []
    for name, (where, perms, writes) in servers.items():
        errors.extend(_undeclared_write_tool_errors(name, perms, writes, where))
    return errors


def _undeclared_write_tool_errors(name: str, perms: Any, writes: Any, where: str) -> list[str]:
    """One error per write-looking tool a declaring server leaves out of ``writes:``.

    The tools are :func:`osprey.registry.mcp.undeclared_write_tools`, the classifier
    the registry gates by, so the lint names exactly the undeclared tools the
    render would gate.
    """
    from osprey.bluesky_tool_names import DESTRUCTIVE_MARKERS
    from osprey.registry.mcp import undeclared_write_tools

    if writes is None or not isinstance(writes, (list, tuple)):
        return []
    perms = perms if isinstance(perms, Mapping) else {}
    entries = {
        key: [e for e in perms.get(key) or [] if isinstance(e, str)] for key in ("ask", "allow")
    }
    declared = tuple(str(tool) for tool in writes)
    errors: list[str] = []
    for tool, asked in undeclared_write_tools(name, declared, entries):
        if asked:
            reason = "asks for permission (`permissions.ask`)"
        else:
            marker = next(m for m in DESTRUCTIVE_MARKERS if m in tool.lower())
            reason = f"has a destructive name (`{marker}`)"
        errors.append(
            f"{where}: tool `{tool}` {reason} but is not in its `writes:` "
            f"list. Add it to {where}.writes."
        )
    return errors


def limits_block_errors(config: Mapping[str, Any]) -> list[str]:
    """Refuse a profile whose per-type ``limits_checking`` block will not render.

    ``control_system.connector.<type>.limits_checking`` overrides the
    deployment-wide ``enabled`` / ``mode`` pair as a WHOLE
    block — there is no leaf inheritance — so a block stating one leaf has no
    posture to answer with, and every reader falls back to the failsafe
    validator. That is a deployment quietly stricter than the profile says.

    The other half of the check is about the render rather than the block. A
    ``config:`` entry reaches ``config.yml`` through
    :func:`osprey.utils.config_writer.config_update_fields`, which splits only
    the TOP-LEVEL key of each entry on dots and assigns the value verbatim at
    the leaf it lands on. Every dot below that key therefore stays inside a
    literal key name. So the flat leaf a preset writes
    (``control_system.connector.virtual_accelerator.limits_checking.enabled``)
    renders where it reads, while the same block written for a dotted custom
    type flattened into one key renders four levels too deep, and
    ``control_system.connector.<type>: {"limits_checking.enabled": true}``
    renders a key literally named ``limits_checking.enabled``. Both look right
    in the profile and are invisible afterwards; a custom type spelled as its
    own map key under a ``control_system.connector`` prefix is the spelling
    that works.

    Mixed spellings are otherwise legal and are not judged here: a profile is
    free to write a leaf flat, as a dotted prefix over a mapping, or fully
    nested (:func:`osprey.cli.build_profile_reach.spelled_values` reads all of
    them), and two dotted keys at different depths below ``control_system``
    merge at render. The one exception is a bare top-level ``control_system:``
    mapping beside flat ``control_system.*`` keys, which does not merge and
    leaves no way to attribute a limits leaf to one spelling or the other —
    :func:`_mixed_depth_control_system_errors` has the mechanism.

    Registry-free by construction: a per-type block is checked for every
    built-in connector type and for every type the profile itself names,
    whether or not the deployment selects it. A stray block is still a stated
    posture, and a deployment pointed at that type later would inherit it.

    Args:
        config: The profile's ``config:`` block, as merged — presets,
            overlays, ``--set`` edits and ``extends`` parents folded together.
            A non-mapping has nothing to refuse.

    Returns:
        One message per problem, empty when the profile's limits blocks are
        sound. Each message names the ``config:`` line(s) to fix:

        * a per-type ``limits_checking`` path that does not render as
          ``control_system.connector.<type>.limits_checking.<leaf>`` — the
          message names the entry as the profile wrote it, and the path it
          actually renders to;
        * a ``config:`` block addressing ``control_system`` at two depths — the
          message names the shallower key and every deeper key inside it;
        * a per-type block stating one of its two leaves — the message names
          the connector type, the leaf the profile did state, and the missing
          leaf;
        * a simulator ``serving`` value the deployment cannot run, or a
          connector block that leaves it no control target — see
          :func:`_control_system_value_errors`;
        * a limits block, deployment-wide or per type, writing a leaf other
          than ``enabled`` and ``mode``, or a ``mode`` that is not one of the
          two modes — the message names the entry and the two allowed values.
          The database path is not a profile leaf: the build names it, and
          :func:`osprey.cli.build_profile_load._check_limits_database_path`
          stops a profile that states it before this check runs.
    """
    if not isinstance(config, dict):
        return []

    # Imported in-function: this module sits on `BuildProfile`'s import chain,
    # and the reach registry behind `spelled_values` pulls the whole
    # service-resolution package in with it.
    from .build_profile_reach import spelled_values

    errors: list[str] = []
    named_types: set[str] = set()
    modes = " | ".join(LIMITS_MODES)
    mode_leaf = LIMITS_LEAVES[1]

    for written, rendered, value in _rendered_leaf_paths(config):
        leaf = _limits_block_leaf(rendered)
        if leaf is not None and leaf not in LIMITS_LEAVES:
            errors.append(
                f"The profile's config: block writes `{written}`, which is not a limits "
                f"leaf. A limits block states `{LIMITS_LEAVES[0]}` and "
                f"`{LIMITS_CHECKING_LEAF}.{mode_leaf}: {modes}`."
            )
        elif leaf == mode_leaf and value not in LIMITS_MODES:
            errors.append(
                f"The profile's config: block writes `{written}` as {value!r}. "
                f"`{LIMITS_CHECKING_LEAF}.{mode_leaf}` is {modes}."
            )
        if tuple(rendered[: len(_CONNECTOR_SEGMENTS)]) != _CONNECTOR_SEGMENTS:
            continue
        below = rendered[len(_CONNECTOR_SEGMENTS) :]
        if not any(LIMITS_CHECKING_LEAF in segment.split(".") for segment in below):
            continue
        # The one shape that renders where it reads: <type>, the block, a leaf.
        if len(below) == 3 and below[1] == LIMITS_CHECKING_LEAF:
            named_types.add(below[0])
            continue
        errors.append(
            f"The profile's config: block writes `{written}`, which renders as "
            f"`{'.'.join(rendered)}` — not a per-type limits block. A per-type posture is "
            f"exactly `control_system.connector.<type>.limits_checking.<leaf>`, and the build "
            f"splits only the top-level key of each config: entry on dots, so every dot below "
            f"it becomes part of a literal key name. Write a built-in type's leaves flat, and "
            f"a dotted custom type as its own map key:\n"
            f"  config:\n"
            f"    control_system.connector:\n"
            f"      mypkg.SiteConnector:\n"
            f"        limits_checking:\n"
            f"          enabled: true\n"
            f"          mode: exclusive"
        )

    errors.extend(_mixed_depth_control_system_errors(config))
    errors.extend(_control_system_value_errors(config))

    candidates = set(SET_CONTROL_SYSTEM_TYPES) | named_types
    for _spelling, value in spelled_values(config, _CONNECTOR_PREFIX):
        if isinstance(value, dict):
            candidates.update(key for key in value if isinstance(key, str))

    for connector_type in sorted(candidates):
        spelled = {
            leaf: spelled_values(
                config, f"{_CONNECTOR_PREFIX}.{connector_type}.{LIMITS_CHECKING_LEAF}.{leaf}"
            )
            for leaf in LIMITS_LEAVES
        }
        stated = [leaf for leaf in LIMITS_LEAVES if spelled[leaf]]
        if not stated or len(stated) == len(LIMITS_LEAVES):
            continue
        missing = [leaf for leaf in LIMITS_LEAVES if not spelled[leaf]]
        stated_spelling, _stated_value = spelled[stated[0]][0]
        errors.append(
            f"The per-type limits block for connector type {connector_type!r} is incomplete: "
            f"the profile's config: block writes `{stated_spelling}` but never "
            f"{', '.join(repr(leaf) for leaf in missing)}. A per-type block overrides the "
            f"deployment-wide `control_system.limits_checking` pair as a whole — no leaf is "
            f"inherited — so a block missing one has no posture to answer with, and every "
            f"reader falls back to blocking every write. State both "
            f"{', '.join(repr(leaf) for leaf in LIMITS_LEAVES)}, or remove the block "
            f"and let the deployment-wide pair answer for this type."
        )

    return errors


def _control_system_value_errors(config: Mapping[str, Any]) -> list[str]:
    """Refuse a ``serving`` value no reader accepts, and a section no target resolves on.

    Five refusals, each naming the line to change:

    * a ``serving`` value outside the two venues;
    * a ``serving`` leaf under the stand-in's connector block. The stand-in
      always runs in its container, so the leaf would be read by nothing;
    * ``evolve`` or ``response_delay_ms``, which the simulator in process
      alone reads, on a deployment whose stated type runs ``va`` in its
      container, or under the stand-in's block;
    * ``serving: in_process`` on a deployment whose stated type is another
      type. A host child for ``va`` on such a deployment states its own type,
      and the leaf would otherwise flip the container ``va`` names into the
      simulator in process;
    * a section :func:`~osprey_connectors.types.resolve_target` refuses for the
      simulator, the target every section otherwise has: such a deployment
      comes up with no control target at all.
    """
    from osprey.deployment.web_terminals.lint import _nest_dotted

    from .build_profile_reach import spelled_values

    errors: list[str] = []
    try:
        resolve_target(_nest_dotted(dict(config)).get(_CONTROL_SYSTEM_KEY), TARGET_VA)
    except ValueError as exc:
        errors.append(str(exc))
    types_stated = spelled_values(config, f"{_CONTROL_SYSTEM_KEY}.type")
    servings = spelled_values(config, SERVING_KEY)
    for spelling, value in servings:
        if value not in SERVING_MODES:
            errors.append(
                f"The profile's config: block writes `{spelling}` as {value!r}. "
                f"{serving_value_error(value)}"
            )
    standin_serving = f"{_CONNECTOR_PREFIX}.{STANDIN}.{SERVING_LEAF}"
    for spelling, _value in spelled_values(config, standin_serving):
        errors.append(
            f"The profile's config: block writes `{spelling}`. The stand-in always runs "
            f"in its container ({CONTAINER}); remove `{standin_serving}`."
        )
    in_process = any(value == IN_PROCESS for _spelling, value in servings)
    for leaf in IN_PROCESS_ONLY_LEAVES:
        if types_stated and not in_process:
            path = f"{_CONNECTOR_PREFIX}.{VIRTUAL_ACCELERATOR}.{leaf}"
            for spelling, _value in spelled_values(config, path):
                errors.append(
                    f"The profile's config: block writes `{spelling}`. `{path}` is read by "
                    f"the simulator in process only, and this deployment runs `va` in its "
                    f"container ({CONTAINER}); remove it, or write "
                    f"`{SERVING_KEY}: {IN_PROCESS}`."
                )
        path = f"{_CONNECTOR_PREFIX}.{STANDIN}.{leaf}"
        for spelling, _value in spelled_values(config, path):
            errors.append(
                f"The profile's config: block writes `{spelling}`. The stand-in always runs "
                f"in its container ({CONTAINER}), and `{leaf}` is read by the simulator in "
                f"process only; remove `{path}`."
            )
    foreign = sorted(
        {str(value) for _spelling, value in types_stated if value and value != VIRTUAL_ACCELERATOR}
    )
    if foreign and any(value == IN_PROCESS for _spelling, value in servings):
        errors.append(
            f"The profile's config: block writes `{SERVING_KEY}: {IN_PROCESS}` on a "
            f"deployment whose control_system.type is {', '.join(repr(t) for t in foreign)}: "
            f"the simulator runs in process only on a deployment whose own type is "
            f"`{VIRTUAL_ACCELERATOR}`; on this deployment `va` runs in its container."
        )
    return errors


def _limits_block_leaf(rendered: list[str]) -> str | None:
    """The limits leaf a rendered path names, or ``None`` when it names none.

    The two places a limits block renders where a reader finds it:
    ``control_system.limits_checking.<leaf>`` and
    ``control_system.connector.<type>.limits_checking.<leaf>``.
    """
    if rendered[:1] != [_CONTROL_SYSTEM_KEY]:
        return None
    below = rendered[1:]
    if len(below) >= 2 and below[0] == LIMITS_CHECKING_LEAF:
        return below[1]
    if len(below) >= 4 and below[0] == "connector" and below[2] == LIMITS_CHECKING_LEAF:
        return below[3]
    return None


def _rendered_leaf_paths(config: Mapping[str, Any]) -> list[tuple[str, list[str], Any]]:
    """Every leaf a ``config:`` block writes, with where the render will put it.

    Args:
        config: The profile's ``config:`` block.

    Returns:
        One entry per non-mapping value reachable in the block:
        ``(spelling, rendered path, value)``. The spelling is the chain of map
        keys as written, joined ``key: key`` the way
        :func:`osprey.cli.build_profile_reach.spelled_values` names a line.
        The rendered path is the top-level key split on dots followed by every
        deeper map key *unsplit* — which is what
        :func:`osprey.utils.config_writer.config_update_fields` produces.
    """
    found: list[tuple[str, list[str], Any]] = []
    for key, value in config.items():
        if isinstance(key, str):
            _collect_leaves([key], key.split("."), value, found)
    return found


def _collect_leaves(
    written: list[str],
    rendered: list[str],
    value: Any,
    found: list[tuple[str, list[str], Any]],
) -> None:
    """Descend *value*, appending one entry per leaf to *found*."""
    if isinstance(value, dict):
        for key, sub_value in value.items():
            if isinstance(key, str):
                _collect_leaves([*written, key], [*rendered, key], sub_value, found)
        return
    found.append((": ".join(written), rendered, value))


def _mixed_depth_control_system_errors(config: Mapping[str, Any]) -> list[str]:
    """Refuse a bare top-level ``control_system:`` key beside flat ``control_system.*`` ones.

    Exactly that pair, and no deeper one. A deeper pair —
    ``control_system.connector:`` holding one type's block beside
    ``control_system.connector.epics.gateways`` — renders correctly
    today: :func:`~osprey.utils.config_writer._set_dotted_anchored` walks
    INTO whatever an existing intermediate key holds rather than replacing it,
    and the two entries merge. Refusing those would refuse profiles the build
    already honours.

    The bare key is the one that does not merge. It is a top-level ``config:``
    entry with no dots to walk, so the render assigns its value verbatim at
    ``control_system`` and replaces the whole rendered section — the flat
    entries beside it land in a subtree that is then thrown away, or throw the
    bare one away, depending on key order. The reach helpers read both
    spellings and so cannot say which of the two a limits leaf belongs to,
    which is exactly the attribution :func:`limits_block_errors` needs before
    it can call a per-type block complete. ``claude_code`` is guarded against
    the same shape by
    :func:`osprey.cli.build_profile_load._reject_mixed_claude_code_spellings`.

    The bare key's value is not inspected: a nested mapping is what a profile
    writing this actually has, and a scalar there is no better.
    """
    if _CONTROL_SYSTEM_KEY not in config:
        return []
    flat = sorted(
        key for key in config if isinstance(key, str) and key.startswith(f"{_CONTROL_SYSTEM_KEY}.")
    )
    if not flat:
        return []
    return [
        f"The profile's config: block addresses {_CONTROL_SYSTEM_KEY!r} at two depths: the "
        f"bare key {_CONTROL_SYSTEM_KEY!r} itself, and the flat key(s) "
        f"{', '.join(repr(key) for key in flat)} beside it. Both survive the merge as "
        f"separate keys, and the bare key's value is written verbatim over the whole "
        f"rendered control_system section, so which of the two reaches config.yml depends "
        f"on key order — a limits posture, a write posture or a gateway among them. Keep "
        f"one spelling: fold the bare mapping's leaves into flat keys, or write every "
        f"control_system fact inside the nested mapping."
    ]


def _reject_duplicate_image_source(config: Any, image_source: str, problems: list[str]) -> None:
    """Refuse a profile that states ``image_source`` in both of its homes.

    The build propagates ``deploy.image_source`` into the rendered config, so a
    ``config:`` entry saying the same thing is not an override — it is a second
    home for one fact, and the two can disagree. Disagreeing is the dangerous
    case: it decides whether the deploy host builds its own images or pulls
    them, and a facility that meant ``local`` while the deploy block defaulted
    to ``registry`` would find out by watching a pull fail on the host.

    Rejected rather than overridden-with-a-warning, for the same reason the
    profile-owned keys above are: a warning leaves both spellings in the file,
    and the next reader still cannot tell which one the deployment runs on. The
    message carries the current value so moving it cannot silently change the
    mode.
    """
    spelling = config_image_source_spelling(config)
    if spelling is None:
        return
    problems.append(
        f"'image_source' is set both here and in the profile's `config:` block "
        f"({spelling}) — one fact, two homes, free to disagree. The deploy block "
        f"is the home: the build writes its value into "
        f"`{IMAGE_SOURCE_CONFIG_KEY}` for you. Delete the `config:` entry, and "
        f"make sure this block says what you meant (`image_source: "
        f"{image_source}` right now)."
    )


def _reject_relocated_keys(block: dict[str, Any], problems: list[str]) -> None:
    """Name the real home of every key that belongs to the profile proper."""
    for key, home in _PROFILE_OWNED_KEYS.items():
        if key in block:
            problems.append(
                f"'{key}' is not a deploy key — that fact belongs in {home}. "
                f"Remove it from the deploy block."
            )

    problems.extend(
        f"'{key}' is not a deploy key — a profile declares every variable "
        f"through `env.required` / `env.defaults`, including deploy-scoped "
        f"ones. The deploy block names variables (`registry.token_env_var`) "
        f"but never declares them."
        for key in _ENV_CHANNEL_KEYS
        if key in block
    )

    if "gitlab" in block:
        problems.append(
            "'gitlab' is not a deploy key — name the platform instead: "
            '`ci: "gitlab"`. Its coordinates come from the pipeline itself, so '
            "there is nothing else to carry over."
        )


def _reject_unknown_deploy_keys(block: dict[str, Any], problems: list[str]) -> None:
    """Reject anything the block does not define, naming the closest spelling."""
    already_named = set(_PROFILE_OWNED_KEYS) | set(_ENV_CHANNEL_KEYS) | {"gitlab"}
    unknown = sorted(set(block) - _KNOWN_DEPLOY_KEYS - already_named)
    if not unknown:
        return
    known = sorted(_KNOWN_DEPLOY_KEYS)
    for key in unknown:
        close = difflib.get_close_matches(str(key), known, n=1)
        suggestion = f" (did you mean '{close[0]}'?)" if close else ""
        problems.append(
            f"unknown key '{key}'{suggestion} — valid deploy keys are: {', '.join(known)}."
        )


def _parse_ci(block: dict[str, Any], problems: list[str]) -> str | None:
    """Read ``ci``, the platform name that selects the pipeline template."""
    supported = ", ".join(repr(name) for name in SUPPORTED_CI_PLATFORMS)
    ci = block.get("ci")
    if ci is None:
        problems.append(
            f"'ci' is required — it names the CI platform whose pipeline the "
            f"scaffolding renders. Supported: {supported}."
        )
        return None
    if isinstance(ci, dict):
        problems.append(
            f"'ci' names the platform as a string ({supported}), not a mapping. The "
            f"pipeline's own coordinates — project id, path, branch — come from the "
            f"CI environment at run time, so the profile carries only the name."
        )
        return None
    if not isinstance(ci, str):
        problems.append(f"'ci' must be a string (got {type(ci).__name__}).")
        return None
    if ci not in SUPPORTED_CI_PLATFORMS:
        problems.append(
            f"'ci' is {ci!r}, which has no pipeline template. Supported platforms: {supported}."
        )
        return None
    return ci


def _parse_image_source(block: dict[str, Any], problems: list[str]) -> str:
    """Read ``image_source``, defaulting to pulling what CI built."""
    value = block.get("image_source")
    if value is None:
        return "registry"
    if value not in IMAGE_SOURCES:
        problems.append(
            f"'image_source' is {value!r} — must be one of "
            f"{', '.join(repr(name) for name in IMAGE_SOURCES)}."
        )
        return "registry"
    return str(value)


def _parse_registry(
    block: dict[str, Any], image_source: str, problems: list[str]
) -> DeployRegistry | None:
    """Read the ``registry:`` sub-block, required only when images are pulled."""
    raw = block.get("registry")
    if raw is None:
        if image_source == "registry":
            problems.append(
                "'registry' is required when image_source is 'registry' — that is "
                "where the deploy host pulls images from. Set `image_source: local` "
                "for a host that builds its own."
            )
        return None
    if not isinstance(raw, dict):
        problems.append(f"'registry' must be a mapping (got {type(raw).__name__}).")
        return None

    _reject_unknown_subkeys(raw, _KNOWN_REGISTRY_KEYS, "registry", problems)

    url = raw.get("url")
    if not isinstance(url, str) or not url.strip():
        problems.append("'registry.url' is required and must be a non-empty string.")
        url = ""
    else:
        _reject_scheme(url, "registry.url", problems)

    token_env_var = _parse_env_var_name(
        raw.get("token_env_var"), "registry.token_env_var", problems
    )
    return DeployRegistry(url=url, token_env_var=token_env_var)


def _parse_host(block: dict[str, Any], problems: list[str]) -> DeployHost | None:
    """Read the ``host:`` sub-block — where the deployment actually runs."""
    raw = block.get("host")
    if raw is None:
        problems.append(
            "'host' is required — a deploy block describes a deployment, and a "
            "deployment runs somewhere. It needs `name`, `user` and `project_path`."
        )
        return None
    if not isinstance(raw, dict):
        problems.append(f"'host' must be a mapping (got {type(raw).__name__}).")
        return None

    _reject_unknown_subkeys(raw, _KNOWN_HOST_KEYS, "host", problems)

    values: dict[str, str] = {}
    for key in ("name", "user", "project_path"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"'host.{key}' is required and must be a non-empty string.")
            values[key] = ""
        else:
            values[key] = value

    project_path = values["project_path"]
    if project_path and not project_path.startswith("/"):
        problems.append(
            f"'host.project_path' must be absolute (got {project_path!r}) — it is "
            f"resolved on the deploy host, where the operator's working directory "
            f"is nobody's business but their own."
        )

    fqdn = raw.get("fqdn")
    if fqdn is not None and (not isinstance(fqdn, str) or not fqdn.strip()):
        problems.append("'host.fqdn' must be a non-empty string when present.")
        fqdn = None

    if not values["name"]:
        return None
    return DeployHost(
        name=values["name"],
        project_path=project_path,
        user=values["user"],
        fqdn=fqdn,
    )


def _parse_external_projects(block: dict[str, Any], problems: list[str]) -> list[ExternalProject]:
    """Read ``external_projects`` — other projects' images this deploy pulls."""
    raw = block.get("external_projects")
    if raw is None:
        return []
    if not isinstance(raw, list):
        problems.append(f"'external_projects' must be a list (got {type(raw).__name__}).")
        return []

    parsed: list[ExternalProject] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        label = f"external_projects[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"'{label}' must be a mapping (got {type(entry).__name__}).")
            continue
        _reject_unknown_subkeys(entry, _KNOWN_EXTERNAL_PROJECT_KEYS, label, problems)

        values: dict[str, str] = {}
        for key in ("name", "url", "image"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"'{label}.{key}' is required and must be a non-empty string.")
                values[key] = ""
            else:
                values[key] = value
        if values["url"]:
            _reject_scheme(values["url"], f"{label}.url", problems)

        name = values["name"]
        if name and name in seen:
            problems.append(
                f"'{label}.name' repeats {name!r} — each external project is pulled "
                f"under its own name, so two entries sharing one is ambiguous."
            )
        seen.add(name)

        token_env_var = _parse_env_var_name(
            entry.get("token_env_var"), f"{label}.token_env_var", problems
        )
        if name:
            parsed.append(
                ExternalProject(
                    name=name,
                    url=values["url"],
                    image=values["image"],
                    token_env_var=token_env_var,
                )
            )
    return parsed


def _reject_unknown_subkeys(
    block: dict[str, Any], known: frozenset[str], label: str, problems: list[str]
) -> None:
    """Reject unrecognized keys inside one of the block's sub-mappings."""
    unknown = sorted(set(block) - known)
    if unknown:
        problems.append(
            f"'{label}' has unknown key(s): {', '.join(repr(key) for key in unknown)} "
            f"— valid keys are: {', '.join(sorted(known))}."
        )


def _reject_scheme(url: str, label: str, problems: list[str]) -> None:
    """Refuse a registry coordinate written as a URL with a scheme.

    Registry references are host-and-path, never scheme-prefixed: an image ref
    built from ``https://host/path`` is unpullable, and the failure surfaces
    only on the deploy host at pull time.
    """
    if "://" in url:
        problems.append(
            f"'{label}' must not include a scheme (got {url!r}) — a registry "
            f"reference is host[:port]/path, as it appears in an image name."
        )


def _parse_env_var_name(value: Any, label: str, problems: list[str]) -> str | None:
    """Validate a variable *name* the deploy block points at."""
    if value is None:
        return None
    if not isinstance(value, str) or not ENV_NAME_RE.match(value):
        problems.append(
            f"'{label}' must be an environment variable NAME "
            f"(letters, digits and underscores, not starting with a digit), got {value!r}. "
            f"The value belongs in the deployment's .env; declare the name under `env.required`."
        )
        return None
    return value


def declared_engine_serving_errors(
    config: Mapping[str, Any], records: Any, declared: Mapping[str, str]
) -> list[str]:
    """Refuse a simulated model on a declared engine that the simulator runs in process.

    A declared engine runs only in the virtual accelerator's image, so a model
    on one cannot be served by the simulator in the agent's own Python. Each
    connector target the rendered ``control_system:`` section configures is
    built as the factory builds it (:func:`osprey_connectors.types.resolve_target`)
    and asked its transport (:func:`osprey_connectors.types.connector_transport`):
    a section stating no type is the simulator in process, and a target that
    selects the virtual accelerator is in process when its ``serving`` leaf
    says so.

    Args:
        config: The rendered ``config.yml``, as a mapping.
        records: The build's facility records
            (:class:`osprey_facility.records.FacilityRecords`).
        declared: Each declared engine name, with the distribution declaring it.

    Returns:
        One message per simulated model on a declared engine, when any target
        serves the simulator in process; empty otherwise.
    """
    from osprey_connectors.honesty import target_section
    from osprey_connectors.types import (
        TRANSPORT_IN_PROCESS,
        configured_targets,
        connector_transport,
        resolve_control_system_type,
        resolve_target,
    )
    from osprey_facility.engine_packages import DECLARATION_FILE
    from osprey_facility.simulated_models import resolve_simulated

    if not declared:
        return []
    section = config.get(_CONTROL_SYSTEM_KEY)
    section = section if isinstance(section, dict) else {}
    in_process: list[str] = []
    for target in configured_targets(section):
        try:
            connector_type = resolve_target(section, target)
        except ValueError:
            continue
        typed = (
            section
            if resolve_control_system_type(section) == connector_type
            else target_section(section, connector_type)
        )
        try:
            transport = connector_transport(typed, connector_type)
        except ValueError:
            continue
        if transport != TRANSPORT_IN_PROCESS:
            continue
        if not section.get("type"):
            in_process.append(f"`{target}` (control_system states no type)")
        else:
            in_process.append(f"`{target}` ({SERVING_KEY}: {IN_PROCESS})")
    if not in_process:
        return []

    served = set(resolve_simulated(config, records))
    errors: list[str] = []
    for model in records.of_kind("model"):
        name = str(model.get("id"))
        engine = model.get("engine")
        if name not in served or engine not in declared:
            continue
        errors.append(
            f"model {name!r} runs on engine {engine!r}, which {declared[engine]} declares in "
            f"{DECLARATION_FILE}, and control target {', '.join(in_process)} runs the simulator "
            "in process, in the agent's own Python, where a declared engine never runs.\n"
            "        Serve the virtual accelerator: deploy it (a `virtual_accelerator:` block) "
            f"and set `{SERVING_KEY}: {CONTAINER}`, or leave the model out of `simulation.models`."
        )
    return errors
